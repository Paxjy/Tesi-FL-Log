import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Personalized dataset for pytorch
class CyberSecurityDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

# Load the dataset from the CSV file
try:
    df = pd.read_csv('dataset_subset.csv')
except FileNotFoundError:
    logger.error("Error: The file 'dataset_subset.csv' was not found.")
    exit(1)

# Prepare input data and labels
input_texts = df['input'].tolist()
labels = df['output'].tolist()

# Split the dataset into training and test sets
train_texts, test_texts, train_labels, test_labels = train_test_split(
    input_texts, labels, test_size=0.2, random_state=42, stratify=labels
)

# Initialize the tokenizer and pre-trained BERT model
model_name = 'distilbert-base-uncased'
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    torch_dtype=torch.float32
)

# --- Device management ---
device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
logger.info(f"Using device: {device}")
model.to(device)

# Tokenize training and test texts
train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=128)

# Create PyTorch datasets
train_dataset = CyberSecurityDataset(train_encodings, train_labels)
test_dataset = CyberSecurityDataset(test_encodings, test_labels)

# --- Define the compute_metrics function ---
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
    acc = accuracy_score(labels, predictions)
    
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

# Set up training arguments
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    warmup_steps=500,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="no",
)

# Initialize the Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics, # Pass the compute_metrics function here
)

# Start training the model
logger.info("Starting BERT model training...")
trainer.train()
logger.info("Training completed.")

# --- Manually save the final model ---
output_model_dir = './results'
logger.info(f"Saving final model to {output_model_dir}")
trainer.save_model(output_model_dir)
tokenizer.save_pretrained(output_model_dir) # Good practice: also save the tokenizer with the model
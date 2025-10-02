import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from collections import OrderedDict
import flwr as fl
import logging
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

# --- 1. Configuration and Logging ---
NUM_CLIENTS = 5
NUM_ROUNDS = 5   # Number of federated rounds
LOCAL_EPOCHS = 1
BATCH_SIZE = 16
MODEL_NAME = 'distilbert-base-uncased'

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- 2. Dataset Class ---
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

# --- 3. Data Loading and Partitioning ---
def load_and_partition_data(num_clients):
    try:
        df = pd.read_csv('dataset_subset.csv')
    except FileNotFoundError:
        logger.error("Error: 'dataset_subset.csv' not found.")
        exit(1)

    input_texts = df['input'].tolist()
    labels = df['output'].tolist()

    # Train/test split
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        input_texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Tokenizer
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
    test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=128)

    # Full training dataset
    full_train_dataset = CyberSecurityDataset(train_encodings, train_labels)

    # Partition dataset across clients
    num_data_per_client = len(full_train_dataset) // num_clients
    client_datasets = []
    for i in range(num_clients):
        start = i * num_data_per_client
        end = (i + 1) * num_data_per_client
        subset_indices = list(range(start, end))
        client_datasets.append(Subset(full_train_dataset, subset_indices))

    # Global test dataset
    test_dataset = CyberSecurityDataset(test_encodings, test_labels)

    return client_datasets, test_dataset, tokenizer

# --- 4. Flower Client ---
class FlowerClient(fl.client.NumPyClient):
    def __init__(self, model, trainset, device):
        self.model = model.to(device)
        self.trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True)
        self.device = device

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()

        optimizer = AdamW(self.model.parameters(), lr=5e-5, weight_decay=0.01)
        num_training_steps = len(self.trainloader) * LOCAL_EPOCHS
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=500, num_training_steps=num_training_steps
        )

        for epoch in range(LOCAL_EPOCHS):
            for batch in self.trainloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                loss = outputs.loss

                loss.backward()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        logger.info(f"Client finished {LOCAL_EPOCHS} local epochs.")
        return self.get_parameters(config={}), len(self.trainloader.dataset), {}

# --- 5. Server-Side Evaluation ---
def get_evaluate_fn(model, test_dataset, device):
    testloader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    def evaluate(server_round, parameters, config):
        # Update model parameters
        params_dict = zip(model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        model.load_state_dict(state_dict, strict=True)
        model.to(device)

        model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for batch in testloader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                total_loss += outputs.loss.item()

                logits = outputs.logits
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                labels = batch['labels'].cpu().numpy()

                all_preds.extend(preds)
                all_labels.extend(labels)

        # Metrics
        loss = total_loss / len(testloader)
        accuracy = (np.array(all_preds) == np.array(all_labels)).mean()
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average="weighted", zero_division=0
        )

        logger.info(
            f"[Round {server_round}] Loss: {loss:.4f} | "
            f"Accuracy: {accuracy:.4f} | Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | F1: {f1:.4f}"
        )

        return loss, {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    return evaluate

# --- 6. Main Execution ---
if __name__ == "__main__":
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    logger.info(f"Using device: {device}")

    # Data
    client_datasets, test_dataset, tokenizer = load_and_partition_data(NUM_CLIENTS)

    # Client factory
    def client_fn(cid: str) -> FlowerClient:
        model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
        client_dataset = client_datasets[int(cid)]
        return FlowerClient(model, client_dataset, device)

    # Global model
    global_model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    # Strategy
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        evaluate_fn=get_evaluate_fn(global_model, test_dataset, device),
    )

    # Run simulation
    logger.info(f"Starting federated training for {NUM_ROUNDS} rounds with {NUM_CLIENTS} clients...")
    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
        client_resources={"num_cpus": 10, "num_gpus": 0.2}
    )
    logger.info("Federated training completed.")

    # Save global model
    output_dir = './results_federated'
    logger.info(f"Saving final federated model to {output_dir}")
    global_model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # --- 7. Print Final Metrics ---
    if history.metrics_centralized:
        last_round = max(history.metrics_centralized["accuracy"].keys())
        logger.info(f"📊 Final Results after round {last_round}:")
        logger.info(f"Accuracy:  {history.metrics_centralized['accuracy'][last_round]:.4f}")
        logger.info(f"Precision: {history.metrics_centralized['precision'][last_round]:.4f}")
        logger.info(f"Recall:    {history.metrics_centralized['recall'][last_round]:.4f}")
        logger.info(f"F1:        {history.metrics_centralized['f1'][last_round]:.4f}")
        logger.info(f"Loss:      {history.losses_centralized[last_round]:.4f}")

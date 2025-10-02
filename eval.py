import pandas as pd
import random
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
import os
import time  # Import the time module

# --- Configuration ---
N = 100000  # Number of random lines to sample
DATASET_PATH = 'dataset.csv'
MODEL_PATH_1 = 'results/'
MODEL_PATH_2 = 'results_federated/'
MODEL_CHECKPOINT = 'distilbert-base-uncased'
# Check for MPS (Apple Silicon) or CUDA (NVIDIA) or use CPU
if torch.backends.mps.is_available():
    DEVICE = 'mps'
    print("Using Apple Silicon MPS backend.")
elif torch.cuda.is_available():
    DEVICE = 'cuda'
    print("Using CUDA backend.")
else:
    DEVICE = 'cpu'
    print("Using CPU backend.")

# --- Load Models and Tokenizer ---
try:
    print("Loading models and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
    model1 = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH_1).to(DEVICE)
    model2 = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH_2).to(DEVICE)
    model1.eval()
    model2.eval()
    print("Models and tokenizer loaded successfully.")
except FileNotFoundError as e:
    print(f"Error: {e}. Please ensure the model files and the dataset.csv file exist in the same directory.")
    exit()

# --- Load and Sample Data ---
print(f"Loading and sampling {N} lines from the dataset...")
if not os.path.exists(DATASET_PATH):
    print(f"Error: Dataset file '{DATASET_PATH}' not found.")
    exit()

try:
    df = pd.read_csv(DATASET_PATH)
    if not all(col in df.columns for col in ['input', 'output']):
        print("Error: The CSV file must have 'input' and 'output' columns.")
        exit()

    sampled_data = df.sample(n=N, random_state=42)
    inputs = sampled_data['input'].tolist()
    expected_outputs = sampled_data['output'].tolist()
    print("Data sampled successfully.")
except Exception as e:
    print(f"An error occurred while processing the dataset: {e}")
    exit()

# --- Prediction and Comparison Function ---
def get_predictions(model, inputs_list):
    predicted_outputs = []
    with torch.no_grad():
        for text in inputs_list:
            encoded_input = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=512).to(DEVICE)
            outputs = model(**encoded_input)
            predictions = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            predicted_outputs.append(predictions[0])
    return predicted_outputs

# --- Evaluate Models with Time Measurement ---
print("Evaluating Model 1...")
start_time1 = time.time()  # Start timer
predictions1 = get_predictions(model1, inputs)
end_time1 = time.time()    # End timer
evaluation_time1 = end_time1 - start_time1

correct_predictions1 = sum(1 for pred, exp in zip(predictions1, expected_outputs) if pred == exp)
percentage_score1 = (correct_predictions1 / N) * 100

print("Evaluating Model 2...")
start_time2 = time.time()  # Start timer
predictions2 = get_predictions(model2, inputs)
end_time2 = time.time()    # End timer
evaluation_time2 = end_time2 - start_time2

correct_predictions2 = sum(1 for pred, exp in zip(predictions2, expected_outputs) if pred == exp)
percentage_score2 = (correct_predictions2 / N) * 100

# --- Calculate False Positives and False Negatives ---
false_positives1 = sum(1 for pred, exp in zip(predictions1, expected_outputs) if pred == 1 and exp == 0)
false_negatives1 = sum(1 for pred, exp in zip(predictions1, expected_outputs) if pred == 0 and exp == 1)

false_positives2 = sum(1 for pred, exp in zip(predictions2, expected_outputs) if pred == 1 and exp == 0)
false_negatives2 = sum(1 for pred, exp in zip(predictions2, expected_outputs) if pred == 0 and exp == 1)

total_malicious_samples = expected_outputs.count(1)
total_normal_samples = expected_outputs.count(0)

percentage_fp1 = (false_positives1 / total_normal_samples) * 100 if total_normal_samples > 0 else 0
percentage_fn1 = (false_negatives1 / total_malicious_samples) * 100 if total_malicious_samples > 0 else 0

percentage_fp2 = (false_positives2 / total_normal_samples) * 100 if total_normal_samples > 0 else 0
percentage_fn2 = (false_negatives2 / total_malicious_samples) * 100 if total_malicious_samples > 0 else 0

# --- Print Results ---
print("\n--- Comparison Results ---")
print(f"Model 1: Correct predictions = {correct_predictions1}/{N} ({percentage_score1:.2f}%) | Evaluation Time: {evaluation_time1:.2f}s")
print(f"Model 2: Correct predictions = {correct_predictions2}/{N} ({percentage_score2:.2f}%) | Evaluation Time: {evaluation_time2:.2f}s")

print("\n--- Detailed Error Analysis ---")
print("Model 1:")
print(f"  Not recognized attacks (False Negatives): {false_negatives1}/{total_malicious_samples} ({percentage_fn1:.2f}%)")
print(f"  False Positives: {false_positives1}/{total_normal_samples} ({percentage_fp1:.2f}%)")
print("\nModel 2:")
print(f"  Not recognized attacks (False Negatives): {false_negatives2}/{total_malicious_samples} ({percentage_fn2:.2f}%)")
print(f"  False Positives: {false_positives2}/{total_normal_samples} ({percentage_fp2:.2f}%)")

print("\n--- Final Conclusion ---")
if percentage_score1 > percentage_score2:
    print("Model 1 performs better on this sample.")
elif percentage_score2 > percentage_score1:
    print("Model 2 performs better on this sample.")
else:
    print("Both models have the same performance on this sample.")

# Clean up MPS memory
if DEVICE == 'mps':
    torch.mps.empty_cache()
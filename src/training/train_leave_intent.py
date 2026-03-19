"""
TinyBERT Leave Intent Classifier Training

Purpose: Improve routing accuracy for leave-related queries
Dataset: leave_intent_train.json
Model: TinyBERT (~14M params)

Note: This model is used ONLY for routing, not for conversation.
The actual leave conversation is handled by LeaveConversationHandler (FSM).
"""

import os
import json
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


# -------------------------------------------------------------------
# PATHS
# -------------------------------------------------------------------
PROJECT_ROOT = "/home/drive1/SLM-triage"
DATA_PATH = os.path.join(PROJECT_ROOT, "datasets/leave-requests/leave_intent_train.json")
MODEL_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "models/tinybert_leave_intent")


# -------------------------------------------------------------------
# DATA LOADING
# -------------------------------------------------------------------
def load_data(filepath):
    """Load training data from JSON."""
    if not os.path.exists(filepath):
        print(f"Warning: {filepath} not found. Using mock data.")
        return [
            {"text": "I want to request leave", "label": "leave_request_start"},
            {"text": "EMP001", "label": "employee_id_input"},
            {"text": "sick leave for 2 days", "label": "leave_reason"},
        ]
    
    with open(filepath, "r") as f:
        data = json.load(f)
    
    return data


def compute_metrics(eval_pred):
    """Compute evaluation metrics."""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted', zero_division=0
    )
    acc = accuracy_score(labels, predictions)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


def main():
    print("=" * 60)
    print("TinyBERT Leave Intent Classifier Training")
    print("=" * 60)
    
    print(f"\nLoading data from {DATA_PATH}...")
    data = load_data(DATA_PATH)
    print(f"Loaded {len(data)} samples")
    
    # Extract texts and labels
    texts = [item["text"] for item in data]
    labels = [item["label"] for item in data]
    
    # Label Encoding
    unique_labels = sorted(set(labels))
    label2id = {label: i for i, label in enumerate(unique_labels)}
    id2label = {i: label for label, i in label2id.items()}
    print(f"Number of labels: {len(unique_labels)}")
    print(f"Labels: {unique_labels}")
    
    # Convert labels to ids
    label_ids = [label2id[label] for label in labels]
    
    # Create DataFrame-like structure
    import pandas as pd
    df = pd.DataFrame({"text": texts, "labels": label_ids})
    
    # Split
    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["labels"]
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")
    
    # Create datasets
    train_dataset = Dataset.from_pandas(train_df)
    val_dataset = Dataset.from_pandas(val_df)
    
    # Tokenization
    model_name = "huawei-noah/TinyBERT_General_4L_312D"
    print(f"\nLoading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=64  # Shorter for simple intent phrases
        )
    
    print("Tokenizing datasets...")
    train_tokenized = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    val_tokenized = val_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    
    # Set format
    train_tokenized.set_format("torch")
    val_tokenized.set_format("torch")
    
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Model
    print(f"\nLoading model from {model_name}...")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(unique_labels),
        id2label=id2label,
        label2id=label2id
    )
    
    # Training config
    training_args = TrainingArguments(
        output_dir=MODEL_OUTPUT_DIR,
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_steps=5,
        report_to="none",
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=val_tokenized,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    trainer.train()
    
    print(f"\nSaving model to {MODEL_OUTPUT_DIR}")
    trainer.save_model()
    tokenizer.save_pretrained(MODEL_OUTPUT_DIR)
    
    # Save label mappings
    with open(os.path.join(MODEL_OUTPUT_DIR, "label_mappings.json"), "w") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f, indent=2)
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

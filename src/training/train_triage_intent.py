"""
TinyBERT Triage Intent Classifier Training

Purpose: Classify HR queries into intent categories
Dataset: HR MultiWOZ
Model: TinyBERT (~14M params) - trains in minutes
"""

import os
import ast
import pandas as pd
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
DATA_PATH = os.path.join(PROJECT_ROOT, "datasets/hr-multiwoz/hr_multiwoz_ultimate.csv")
MODEL_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "models/tinybert_triage")

# -------------------------------------------------------------------
# DATA LOADING & PREP
# -------------------------------------------------------------------
def load_data(filepath):
    if not os.path.exists(filepath):
        print(f"Warning: {filepath} not found. Using mock data.")
        return pd.DataFrame({
            "text": ["I need leave", "policy on harassment", "update my address", "performance review", "safety issue", "benefits?"],
            "label": ["leave_request", "policy_inquiry", "personal_details_update", "performance_review", "safety_incident_report", "benefits_inquiry"]
        })

    df = pd.read_csv(filepath)
    X, y = [], []

    for _, row in df.iterrows():
        try:
            services = ast.literal_eval(row["service"])
            utterances = ast.literal_eval(row["utterance"])
            speakers = ast.literal_eval(row["speaker"])

            intent = services[0] if services else None
            user_text = " ".join(
                u for i, u in enumerate(utterances) if speakers[i] == 1
            )
            
            if user_text and intent:
                 X.append(user_text)
                 y.append(intent)
        except:
             continue
    
    return pd.DataFrame({"text": X, "label": y})


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted', zero_division=0)
    acc = accuracy_score(labels, predictions)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


def main():
    print("=" * 60)
    print("TinyBERT Triage Intent Classifier Training")
    print("=" * 60)
    
    print(f"\nLoading data from {DATA_PATH}...")
    df = load_data(DATA_PATH)
    print(f"Loaded {len(df)} samples")
    
    # Label Encoding
    unique_labels = sorted(df["label"].unique())
    label2id = {label: i for i, label in enumerate(unique_labels)}
    id2label = {i: label for label, i in label2id.items()}
    print(f"Number of labels: {len(unique_labels)}")
    
    df["labels"] = df["label"].map(label2id)
    
    # Split - reset index to avoid __index_level_0__
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["labels"])
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")
    
    # Create datasets
    train_dataset = Dataset.from_pandas(train_df[["text", "labels"]])
    val_dataset = Dataset.from_pandas(val_df[["text", "labels"]])
    
    # Tokenization
    model_name = "huawei-noah/TinyBERT_General_4L_312D"
    print(f"\nLoading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)
        
    print("Tokenizing datasets...")
    train_tokenized = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    val_tokenized = val_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    
    # Set format for PyTorch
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
        learning_rate=2e-5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_steps=10,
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
    import json
    with open(os.path.join(MODEL_OUTPUT_DIR, "label_mappings.json"), "w") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f, indent=2)
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

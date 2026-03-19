"""
Training script for TinyBERT Admin Intent Binary Classifier

Purpose: Classify queries as admin_request vs non_admin
Datasets: HR MultiWOZ + Syncora (HR Policies QA)

Admin patterns include:
- System access requests
- Approval/authorization queries
- Administrative actions (update, modify, grant)
"""

import os
import ast
import json
import pandas as pd
import torch
import numpy as np
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

# -------------------------------------------------------------------
# PATHS
# -------------------------------------------------------------------
PROJECT_ROOT = "/home/drive1/SLM-triage"
HR_MULTIWOZ_PATH = os.path.join(PROJECT_ROOT, "datasets/hr-multiwoz/hr_multiwoz_ultimate.csv")
SYNCORA_PATH = os.path.join(PROJECT_ROOT, "datasets/hr-policies-qa/dataset.jsonl")
MODEL_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "models/tinybert_admin")

# Admin-related intents from HR MultiWOZ
ADMIN_INTENTS = {
    "access_request",
    "password_reset",
    "system_access",
    "update_records",
    "modify_data",
    "permission_request",
    "approval_request",
    "authorization",
}

# Keywords indicating admin nature
ADMIN_KEYWORDS = [
    "approve", "authorization", "grant access", "password",
    "system access", "update my", "modify", "permission",
    "reset", "unlock", "admin", "access request", "credentials"
]


# -------------------------------------------------------------------
# DATA LOADING
# -------------------------------------------------------------------
def load_hr_multiwoz(filepath: str) -> pd.DataFrame:
    """Load HR MultiWOZ and label as admin/non-admin based on intent."""
    if not os.path.exists(filepath):
        print(f"Warning: {filepath} not found.")
        return pd.DataFrame(columns=["text", "label"])
    
    df = pd.read_csv(filepath)
    texts, labels = [], []
    
    for _, row in df.iterrows():
        try:
            services = ast.literal_eval(row["service"])
            utterances = ast.literal_eval(row["utterance"])
            speakers = ast.literal_eval(row["speaker"])
            
            intent = services[0] if services else None
            # Extract user text only
            user_text = " ".join(
                u for i, u in enumerate(utterances) if speakers[i] == 1
            )
            
            if user_text and intent:
                # Label based on intent or keywords
                is_admin = (
                    intent in ADMIN_INTENTS or
                    any(kw in user_text.lower() for kw in ADMIN_KEYWORDS)
                )
                texts.append(user_text)
                labels.append(1 if is_admin else 0)
        except Exception:
            continue
    
    return pd.DataFrame({"text": texts, "label": labels})


def load_syncora(filepath: str) -> pd.DataFrame:
    """Load Syncora dataset - policy QA pairs are typically non-admin."""
    if not os.path.exists(filepath):
        print(f"Warning: {filepath} not found.")
        return pd.DataFrame(columns=["text", "label"])
    
    texts, labels = [], []
    
    with open(filepath, 'r') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                messages = data.get("messages", [])
                
                # Extract user question
                for msg in messages:
                    if msg.get("role") == "user":
                        user_text = msg.get("content", "")
                        if user_text:
                            # Policy questions are generally non-admin
                            # Check for admin keywords to be sure
                            is_admin = any(kw in user_text.lower() for kw in ADMIN_KEYWORDS)
                            texts.append(user_text)
                            labels.append(1 if is_admin else 0)
            except json.JSONDecodeError:
                continue
    
    return pd.DataFrame({"text": texts, "label": labels})


def load_combined_data():
    """Combine both datasets."""
    print("Loading HR MultiWOZ...")
    df1 = load_hr_multiwoz(HR_MULTIWOZ_PATH)
    print(f"  Loaded {len(df1)} examples from HR MultiWOZ")
    
    print("Loading Syncora (HR Policies QA)...")
    df2 = load_syncora(SYNCORA_PATH)
    print(f"  Loaded {len(df2)} examples from Syncora")
    
    combined = pd.concat([df1, df2], ignore_index=True)
    
    # Balance dataset if needed
    admin_count = (combined["label"] == 1).sum()
    non_admin_count = (combined["label"] == 0).sum()
    print(f"  Admin: {admin_count}, Non-admin: {non_admin_count}")
    
    return combined


# -------------------------------------------------------------------
# METRICS
# -------------------------------------------------------------------
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='binary', zero_division=0
    )
    acc = accuracy_score(labels, predictions)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


# -------------------------------------------------------------------
# MAIN TRAINING
# -------------------------------------------------------------------
def main():
    print("=" * 60)
    print("TinyBERT Admin Intent Classifier Training")
    print("=" * 60)
    
    # Load data
    df = load_combined_data()
    
    if len(df) < 10:
        print("Error: Not enough data. Using mock data.")
        df = pd.DataFrame({
            "text": [
                "Can you approve my leave request?",
                "I need access to the HR system",
                "Reset my password please",
                "What is the vacation policy?",
                "How many sick days do I have?",
                "Can you update my address?",
                "Grant me admin access",
                "What are the benefits?",
            ],
            "label": [1, 1, 1, 0, 0, 1, 1, 0]
        })
    
    # Label mapping
    label2id = {"non_admin": 0, "admin_request": 1}
    id2label = {0: "non_admin", 1: "admin_request"}
    
    # Split
    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    print(f"\nTrain: {len(train_df)}, Val: {len(val_df)}")
    
    # Rename label to labels for Trainer compatibility
    train_df = train_df.rename(columns={"label": "labels"})
    val_df = val_df.rename(columns={"label": "labels"})
    
    train_dataset = Dataset.from_pandas(train_df[["text", "labels"]])
    val_dataset = Dataset.from_pandas(val_df[["text", "labels"]])
    
    # Tokenization
    model_name = "huawei-noah/TinyBERT_General_4L_312D"
    print(f"\nLoading tokenizer from {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=128
        )
    
    train_tokenized = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    val_tokenized = val_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    train_tokenized.set_format("torch")
    val_tokenized.set_format("torch")
    
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Model
    print("Loading TinyBERT model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=id2label,
        label2id=label2id
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=MODEL_OUTPUT_DIR,
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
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
    
    print("\nStarting training...")
    trainer.train()
    
    print(f"\nSaving model to {MODEL_OUTPUT_DIR}")
    trainer.save_model()
    tokenizer.save_pretrained(MODEL_OUTPUT_DIR)
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()

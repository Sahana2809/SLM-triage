"""
TinyLlama HR Communicator Fine-tuning with LoRA

Purpose: Fine-tune TinyLlama for HR communication tasks
Dataset: HR MultiWOZ (converted to ChatML format)
"""

import os
import ast
import torch
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer

# ============================================================
# PATHS
# ============================================================
PROJECT_ROOT = "/home/drive1/SLM-triage"
HR_MULTIWOZ_PATH = f"{PROJECT_ROOT}/datasets/hr-multiwoz/hr_multiwoz_ultimate.csv"
BASE_MODEL_PATH = f"{PROJECT_ROOT}/models/TinyLlama-1.1B-Chat-v1.0"
OUTPUT_DIR = f"{PROJECT_ROOT}/models/tinyllama_hr_lora"


def load_hr_multiwoz_as_chatml(filepath: str) -> list:
    """Convert HR MultiWOZ conversations to ChatML format."""
    if not os.path.exists(filepath):
        print(f"Warning: {filepath} not found. Using mock data.")
        return [{"messages": [
            {"role": "system", "content": "You are an HR assistant."},
            {"role": "user", "content": "I need to apply for leave."},
            {"role": "assistant", "content": "Please use the HR portal."}
        ]}]
    
    df = pd.read_csv(filepath)
    conversations = []
    
    for _, row in df.iterrows():
        try:
            utterances = ast.literal_eval(row["utterance"])
            speakers = ast.literal_eval(row["speaker"])
            services = ast.literal_eval(row["service"])
            
            intent = services[0] if services else "general_inquiry"
            messages = [{"role": "system", "content": f"You are an HR assistant helping with {intent.replace('_', ' ')} requests."}]
            
            for utt, spk in zip(utterances, speakers):
                role = "assistant" if spk == 0 else "user"
                messages.append({"role": role, "content": utt})
            
            if len(messages) > 2:
                conversations.append({"messages": messages})
        except Exception:
            continue
    
    print(f"Loaded {len(conversations)} conversations")
    return conversations


# ChatML tags
SYS_TAG = "<" + "|system|" + ">"
USR_TAG = "<" + "|user|" + ">"
AST_TAG = "<" + "|assistant|" + ">"
EOS = "<" + "/s" + ">"


def format_chatml(example):
    """Convert messages to ChatML text."""
    text = ""
    for msg in example["messages"]:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            text += f"{SYS_TAG}\n{content}{EOS}\n"
        elif role == "user":
            text += f"{USR_TAG}\n{content}{EOS}\n"
        elif role == "assistant":
            text += f"{AST_TAG}\n{content}{EOS}\n"
    return text


def main():
    print("=" * 60)
    print("TinyLlama HR Communicator Fine-tuning")
    print("=" * 60)
    
    # Load data
    print("\nLoading HR MultiWOZ dataset...")
    conversations = load_hr_multiwoz_as_chatml(HR_MULTIWOZ_PATH)
    
    if not conversations:
        print("Error: No conversations loaded.")
        return
    
    # Split into train/val
    split_idx = int(len(conversations) * 0.9)
    train_data = conversations[:split_idx]
    val_data = conversations[split_idx:]
    
    print(f"Train: {len(train_data)}, Val: {len(val_data)}")
    
    train_dataset = Dataset.from_list(train_data)
    val_dataset = Dataset.from_list(val_data)
    
    # Quantization config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=False,
    )
    
    print(f"\nLoading base model from {BASE_MODEL_PATH}...")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        local_files_only=True,
        trust_remote_code=True,
    )
    
    model.config.use_cache = False
    model.config.pretraining_tp = 1
    model = prepare_model_for_kbit_training(model)
    
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_PATH,
        local_files_only=True,
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.model_max_length = 1024
    
    # LoRA config
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    
    # Training args
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=2,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=5e-5,
        bf16=True,
        fp16=False,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        warmup_ratio=0.03,
        lr_scheduler_type="constant",
        max_grad_norm=0.3,
        group_by_length=True,
        report_to="none",
    )
    
    # Trainer
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=training_args,
        peft_config=peft_config,
        formatting_func=format_chatml,
    )
    
    print("\nStarting TinyLlama HR fine-tuning...")
    trainer.train()
    
    print(f"\nSaving LoRA adapter to {OUTPUT_DIR}")
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()

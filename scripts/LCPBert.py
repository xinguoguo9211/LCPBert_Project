"""
LCPBert: Fine-tuning ProtBERT for TCR Sequence Classification
This script trains ProtBERT-based models on CDR3 sequences of varying lengths.
"""

import os
import pandas as pd
import numpy as np
import torch
import pickle
import random
import gc
import shutil
from transformers import (
    BertForSequenceClassification,
    BertTokenizer,
    TrainingArguments,
    Trainer,
    set_seed
)
from datasets import Dataset
from evaluate import load
import warnings
warnings.filterwarnings('ignore')

# Set environment variables for better compatibility
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

def set_seeds(seed=42):
    """Set random seeds for reproducibility"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    set_seed(seed)

def create_dataset(tokenizer, df, label_column, max_length):
    """
    Create tokenized dataset from CDR3 sequences

    Args:
        tokenizer: BERT tokenizer
        df: DataFrame containing CDR3 sequences
        label_column: Name of the label column
        max_length: Maximum sequence length

    Returns:
        tokenized Dataset object
    """
    seqs_df = df.copy()
    # Add spaces between amino acids for tokenization
    seqs_df['cdr3aa_input'] = seqs_df.apply(lambda row: " ".join(row["cdr3aa"]), axis=1)

    # Tokenize sequences
    tokenized = tokenizer(
        list(seqs_df['cdr3aa_input']),
        max_length=max_length + 2,
        padding=True,
        truncation=True,
        return_tensors='pt'
    )

    # Create HuggingFace Dataset
    dataset = Dataset.from_dict(tokenized)
    dataset = dataset.add_column("labels", list(seqs_df[label_column]))
    dataset = dataset.with_format("torch")

    return dataset

def compute_metrics(eval_pred, num_labels=2):
    """
    Compute evaluation metrics

    Args:
        eval_pred: Tuple of predictions and labels
        num_labels: Number of output labels (2 for binary classification)

    Returns:
        Dictionary of metrics
    """
    if num_labels > 1:  # Classification
        metric = load('accuracy')
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
    else:  # Regression
        metric = load('spearmanr')
        predictions, labels = eval_pred

    return metric.compute(predictions=predictions, references=labels)

def train_model_for_length(cdr3_length, data, model_output_dir, prot_bert_path, lr_set):
    """
    Train ProtBERT model for a specific CDR3 length

    Args:
        cdr3_length: Length of CDR3 sequences
        data: DataFrame containing all data
        model_output_dir: Base directory for saving models
        prot_bert_path: Path to pre-trained ProtBERT model
        lr_set: List of learning rates for each length
    """
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training model for CDR3 length {cdr3_length} on {device}")

    # Clear cache
    torch.cuda.empty_cache()
    gc.collect()

    # Set seeds
    set_seeds(42)

    # Load tokenizer and model
    tokenizer = BertTokenizer.from_pretrained(prot_bert_path)
    model = BertForSequenceClassification.from_pretrained(
        prot_bert_path,
        num_labels=2
    )
    model.to(device)

    # Filter data by length
    data_length = data[data["len"] == cdr3_length]
    train_data = data_length[data_length['dataset'] == 'train']
    valid_data = data_length[data_length['dataset'] == 'valid']

    # Create datasets
    train_dataset = create_dataset(tokenizer, train_data, 'label', cdr3_length)
    val_dataset = create_dataset(tokenizer, valid_data, 'label', cdr3_length)

    # Get learning rate for this length
    lr_index = cdr3_length - 11
    learning_rate = lr_set[lr_index] if lr_index < len(lr_set) else 1e-5

    # Create output directory for this length
    length_output_dir = os.path.join(model_output_dir, str(cdr3_length), 'Prot_bert_models_during_training')
    os.makedirs(length_output_dir, exist_ok=True)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=length_output_dir,
        evaluation_strategy='epoch',
        logging_strategy='epoch',
        save_strategy='epoch',
        learning_rate=learning_rate,
        lr_scheduler_type="linear",
        warmup_ratio=0.1,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=5,
        weight_decay=0.01,
        seed=42,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        gradient_accumulation_steps=1
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=lambda eval_pred: compute_metrics(eval_pred, num_labels=2)
    )

    # Train
    trainer.train()

    # Save final model
    model_save_path = os.path.join(length_output_dir, 'Prot_bert_finetuning')
    model.save_pretrained(model_save_path)

    # Save training history
    history_path = os.path.join(length_output_dir, 'Prot_bert_finetuning_train_history.pkl')
    with open(history_path, 'wb') as f:
        pickle.dump(trainer.state.log_history, f)

    # Clean up checkpoint directories
    for item in os.listdir(length_output_dir):
        item_path = os.path.join(length_output_dir, item)
        if os.path.isdir(item_path) and "checkpoint" in item:
            try:
                shutil.rmtree(item_path)
                print(f"Deleted checkpoint: {item_path}")
            except Exception as e:
                print(f"Failed to delete {item_path}: {e}")

    print(f"Model for length {cdr3_length} saved to {model_save_path}")
    return model_save_path

def main():
    """Main training function"""
    # Configuration
    DATA_PATH = "../data/Example.csv"
    PROT_BERT_PATH = "../Rostlab/prot_bert"
    MODEL_OUTPUT_DIR = "../models"

    # Learning rates for each length (11-20)
    LR_SET = [3e-5, 3e-5, 5e-6, 5e-6, 3e-7, 5e-6, 5e-6, 1e-5, 1e-5, 1e-6]

    # Load data
    print("Loading data...")
    data = pd.read_csv(DATA_PATH, sep=',', encoding="GBK")

    # Train models for each CDR3 length
    for cdr3_length in range(11, 21):
        print(f"\n{'='*50}")
        print(f"Training model for CDR3 length: {cdr3_length}")
        print(f"{'='*50}")

        try:
            model_path = train_model_for_length(
                cdr3_length=cdr3_length,
                data=data,
                model_output_dir=MODEL_OUTPUT_DIR,
                prot_bert_path=PROT_BERT_PATH,
                lr_set=LR_SET
            )
            print(f"Successfully trained model for length {cdr3_length}")
        except Exception as e:
            print(f"Error training model for length {cdr3_length}: {str(e)}")
            continue

    print("\nTraining completed!")

if __name__ == "__main__":
    main()
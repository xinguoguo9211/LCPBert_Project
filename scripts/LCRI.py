"""
LCPBert Prediction Script
This script loads trained models and calculates LCRI scores for TCR sequences.
"""

import os
import pandas as pd
import torch
import numpy as np
from transformers import BertForSequenceClassification, BertTokenizer
from torch.utils.data import DataLoader
from datasets import Dataset
from tqdm import tqdm

# Model paths for each CDR3 length
MODEL_PATHS = {
    11: 'path/models/11/Prot_bert_models_during_training/Prot_bert_finetuning',
    12: 'path/models/12/Prot_bert_models_during_training/Prot_bert_finetuning',
    13: 'path/models/13/Prot_bert_models_during_training/Prot_bert_finetuning',
    14: 'path/models/14/Prot_bert_models_during_training/Prot_bert_finetuning',
    15: 'path/models/15/Prot_bert_models_during_training/Prot_bert_finetuning',
    16: 'path/models/16/Prot_bert_models_during_training/Prot_bert_finetuning',
    17: 'path/models/17/Prot_bert_models_during_training/Prot_bert_finetuning',
    18: 'path/models/18/Prot_bert_models_during_training/Prot_bert_finetuning',
    19: 'path/models/19/Prot_bert_models_during_training/Prot_bert_finetuning',
    20: 'path/models/20/Prot_bert_models_during_training/Prot_bert_finetuning'
}

# Optimal cutoff values for each length
CUTOFF_VALUES = {
    11: 0.455,
    12: 0.209,
    13: 0.151,
    14: 0.392,
    15: 0.402,
    16: 0.449,
    17: 0.579,
    18: 0.537,
    19: 0.603,
    20: 0.632
}


def create_dataset(tokenizer, df, max_length):
    """
    Create tokenized dataset for prediction

    Args:
        tokenizer: BERT tokenizer
        df: DataFrame containing CDR3 sequences
        max_length: Maximum sequence length

    Returns:
        Tokenized Dataset object
    """
    seqs_df = df.copy()
    seqs_df['cdr3aa_input'] = seqs_df.apply(lambda row: " ".join(row["cdr3aa"]), axis=1)

    tokenized = tokenizer(
        list(seqs_df['cdr3aa_input']),
        max_length=max_length + 2,
        padding=True,
        truncation=True,
        return_tensors='pt'
    )

    dataset = Dataset.from_dict(tokenized)
    dataset = dataset.add_column("cdr3aa", seqs_df['cdr3aa'].tolist())
    dataset = dataset.add_column("len", seqs_df['len'].tolist())
    dataset = dataset.add_column("fre", seqs_df['fre'].tolist())
    dataset = dataset.with_format("torch")

    return dataset


def load_models(device, model_paths=MODEL_PATHS):
    """
    Load all trained models

    Args:
        device: torch device (cuda/cpu)
        model_paths: Dictionary mapping length to model path

    Returns:
        Dictionary of loaded models
    """
    models = {}
    print("Loading trained models...")

    for length, path in tqdm(model_paths.items(), desc="Loading models"):
        if os.path.exists(path):
            model = BertForSequenceClassification.from_pretrained(path, num_labels=2)
            model.to(device)
            model.eval()  # Set to evaluation mode
            models[length] = model
        else:
            print(f"Warning: Model for length {length} not found at {path}")

    return models


def calculate_lcri_for_file(file_path, models, tokenizer, device, min_count=40):
    """
    Calculate LCRI score for a single file

    Args:
        file_path: Path to the CSV file
        models: Dictionary of loaded models by length
        tokenizer: BERT tokenizer
        device: torch device
        min_count: Minimum TCR count threshold

    Returns:
        LCRI score and detailed predictions
    """
    # Load and preprocess data
    data = pd.read_csv(file_path, sep=',', encoding="GBK")

    # Calculate frequency
    data["fre"] = data["count"] / data["count"].sum()

    # Filter by count threshold
    data = data[data["count"] > min_count]

    # Calculate sequence length
    data['len'] = data['cdr3aa'].apply(len)

    # Filter to valid lengths (11-20)
    data_select = data[data["len"].isin(range(11, 21))]

    if data_select.empty:
        print(f"No valid sequences in {file_path}")
        return 0.0, pd.DataFrame()

    # Store predictions
    predictions = []

    # Process each length separately
    for cdr3_length in sorted(data_select['len'].unique()):
        if cdr3_length not in models:
            print(f"No model for length {cdr3_length}, skipping")
            continue

        # Filter data for this length
        test_dataset_len = data_select[data_select["len"] == cdr3_length]

        # Create dataset
        test_dataset = create_dataset(tokenizer, test_dataset_len, max_length=cdr3_length)
        test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        # Get model and cutoff
        model = models[cdr3_length]
        cutoff = CUTOFF_VALUES.get(cdr3_length, 0.5)

        # Make predictions
        with torch.no_grad():
            for batch in test_dataloader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                proba = torch.softmax(logits, dim=1)

                # Process each sample in the batch
                for i in range(proba.size(0)):
                    prob_lc = proba[i, 1].item()  # Probability of being lung cancer

                    if prob_lc > cutoff:
                        predictions.append({
                            'cdr3aa': batch['cdr3aa'][i],
                            'length': cdr3_length,
                            'probability': prob_lc,
                            'frequency': batch['fre'][i].item()
                        })

    # Create predictions DataFrame
    predictions_df = pd.DataFrame(predictions)

    # Calculate LCRI (sum of frequencies of predicted lung cancer TCRs)
    lcri_score = predictions_df['frequency'].sum() if not predictions_df.empty else 0.0

    return lcri_score, predictions_df


def process_all_files(test_files_dir, output_csv="predictions_results.csv"):
    """
    Process all test files and calculate LCRI scores

    Args:
        test_files_dir: Directory containing test files
        output_csv: Output CSV file path
    """
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load tokenizer
    tokenizer = BertTokenizer.from_pretrained('../Rostlab/prot_bert')

    # Load models
    models = load_models(device)

    if not models:
        print("No models loaded. Exiting.")
        return

    # Get list of test files
    test_files = [f for f in os.listdir(test_files_dir)
                  if f.endswith('.csv') and os.path.isfile(os.path.join(test_files_dir, f))]

    print(f"Found {len(test_files)} test files")

    # Process each file
    results = []

    for file_name in tqdm(test_files, desc="Processing files"):
        file_path = os.path.join(test_files_dir, file_name)

        try:
            lcri_score, predictions_df = calculate_lcri_for_file(
                file_path, models, tokenizer, device
            )

            # Save detailed predictions for this file
            if not predictions_df.empty:
                pred_file = f"detailed_predictions_{os.path.splitext(file_name)[0]}.csv"
                predictions_df.to_csv(os.path.join('results/predictions', pred_file), index=False)

            results.append({
                'File_name': file_name,
                'LCRI': lcri_score,
                'Num_predicted_TCRs': len(predictions_df),
                'Total_TCRs': predictions_df['count'].sum() if not predictions_df.empty else 0
            })

            print(f"Processed {file_name}: LCRI = {lcri_score:.4f}")

        except Exception as e:
            print(f"Error processing {file_name}: {str(e)}")
            results.append({
                'File_name': file_name,
                'LCRI': np.nan,
                'Num_predicted_TCRs': 0,
                'Total_TCRs': 0,
                'Error': str(e)
            })

    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_csv, index=False)
    print(f"\nResults saved to {output_csv}")

    return results_df


def main():
    """Main prediction function"""
    TEST_FILES_DIR = "../data/test_files"
    OUTPUT_DIR = "../results"

    # Create output directories
    os.makedirs(os.path.join(OUTPUT_DIR, 'predictions'), exist_ok=True)

    # Process files
    results = process_all_files(
        test_files_dir=TEST_FILES_DIR,
        output_csv=os.path.join(OUTPUT_DIR, 'lcri_predictions.csv')
    )

    # Print summary
    if results is not None:
        print("\n" + "=" * 50)
        print("PREDICTION SUMMARY")
        print("=" * 50)
        print(f"Total files processed: {len(results)}")
        print(f"Average LCRI: {results['LCRI'].mean():.4f}")
        print(f"Median LCRI: {results['LCRI'].median():.4f}")
        print(f"Min LCRI: {results['LCRI'].min():.4f}")
        print(f"Max LCRI: {results['LCRI'].max():.4f}")


if __name__ == "__main__":

    main()

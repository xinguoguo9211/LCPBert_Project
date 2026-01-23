# LCPBert: ProtBERT-based TCR Classifier for Lung Cancer Prediction
## Overview
LCPBert is a deep learning framework that fine-tunes the ProtBERT protein language model to classify T-cell receptor (TCR) sequences as lung cancer-associated or non-lung cancer. The model predicts Lung Cancer Repertoire Index (LCRI) scores for individual samples.

## Key Features
- Fine-tunes ProtBERT on CDR3 sequences of varying lengths (11-20 amino acids)
- Separate models for each sequence length with optimized hyperparameters
- Calculates LCRI scores based on predicted probabilities and TCR frequencies
- Includes comprehensive training and prediction pipelines


## LCPBert_Project/
├── data/

│ ├── Example.csv # Training/validation data

│ └── test_files/ # Test data

├── scripts/

│ ├── LCPBert.py # Main training script

│ └── LCRI.py # LCRI calculation script

├── requirements.txt # Python dependencies

└── README.md # This file

## Development environment:
Python 3.10.14

CUDA Version: 11.4

transformers version：4.24.0

torch version：1.12.1

## 1. Data Preparation
Prepare your data in CSV format with the following columns:

cdr3aa: CDR3 amino acid sequence

len: Sequence length (optional, auto-calculated)

label: Binary label (0: non-lung cancer, 1: lung cancer)

dataset: "train" or "valid"

Example format:

cdr3aa,len,label,dataset

CASSLGQGYEQYF,13,1,train

CASSQDRLGKNIQYF,15,0,valid

## 2. Model Training
Train models for all CDR3 lengths (11-20)
python scripts/train.py

## 3. Prediction
Calculate LCRI scores for test samples
python scripts/predict.py

Learning rates per length

Batch sizes

Number of epochs

Early stopping criteria

## 4. Output
The prediction script generates:

results/lcri_predictions.csv: Summary LCRI scores for all samples

results/predictions/detailed_predictions_*.csv: Detailed predictions per sample

Individual model checkpoints in models/{length}/

## Input Format
- CDR3 sequences must be 11-20 amino acids in length

- Training data should be balanced or weighted appropriately

- Test data requires count column for frequency calculation

## Pre-trained Models
The project uses ProtBERT (Rostlab/prot_bert) as the base model. Download it before training.








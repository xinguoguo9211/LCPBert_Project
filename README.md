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

├── models/ # Trained models (not tracked)

├── requirements.txt # Python dependencies

└── README.md # This file

## Development environment:
Python 3.10.14

CUDA Version: 11.4

transformers version：4.24.0

torch version：1.12.1

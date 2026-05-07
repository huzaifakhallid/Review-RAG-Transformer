# ***Review-RAG-Transformer***

**A Custom Transformer Pipeline for Amazon Review Classification and Explanation with RAG**

## Overview

This project implements a complete NLP pipeline for Amazon product review analysis, built entirely from scratch using PyTorch (no pre-trained models or `nn.TransformerEncoder`).

### Part A: Transformer Encoder for Multi-Task Classification
- **Custom Transformer Encoder** with manual multi-head self-attention, sinusoidal positional encoding, and pre-norm residual blocks
- **Multi-task learning**: Sentiment classification (Negative/Neutral/Positive) + Review length classification (Short/Medium/Long)
- **Weighted cross-entropy** to handle class imbalance
- Mixed-precision training (AMP) with DataParallel across 2× T4 GPUs

### Part B: Retrieval-Augmented Generation (RAG)
- **Cosine similarity retrieval** using encoder `<CLS>` embeddings
- **Transformer Decoder** with causal masking for autoregressive explanation generation
- **RAG vs No-RAG ablation**: Compares decoder performance with and without retrieved context
- Template-based weak supervision for explanation targets

### Bonus Features
- Attention weight visualization (correct vs incorrect predictions)
- Interactive `run_rag_pipeline()` function for end-to-end inference
- Hyperparameter tuning experiments with real runs

## Dataset

Amazon product reviews (36,000 samples) across 3 categories:
- Sports and Outdoors
- Cell Phones and Accessories  
- Home and Kitchen

Prepared using `make.py` from the raw Amazon 5-core JSON files.

## Project Structure

```
├── 23i-2508_NLP_Assignment2.ipynb    # Main notebook (all code + outputs)
├── 23i-2508_NLP_Assignment3_Report.pdf  # Final report
├── NLP_Assignment3.pdf               # Assignment specification
├── amazon_reviews_dataset.csv        # Processed dataset (36K reviews)
├── make.py                           # Dataset preparation script
├── models/
│   ├── encoder_best.pt               # Best encoder checkpoint
│   ├── decoder_rag.pt                # RAG decoder checkpoint
│   └── decoder_no_rag.pt             # No-RAG decoder checkpoint
└── results/
    ├── metrics.json                  # Encoder test metrics
    ├── decoder_metrics.json          # Decoder ablation metrics
    ├── data_distributions.png        # Dataset distribution plots
    ├── training_curves.png           # Loss and F1 curves
    ├── confusion_matrices.png        # Sentiment & length confusion matrices
    ├── rag_ablation.png              # RAG vs No-RAG comparison
    ├── attn_correct.png              # Attention heatmap (correct pred)
    ├── attn_incorrect.png            # Attention heatmap (incorrect pred)
    ├── retrieval_examples.csv        # Sample retrieval results
    ├── tuning_log.csv                # Hyperparameter search log
    ├── train_embeddings.pt           # Training set CLS embeddings
    ├── val_embeddings.pt             # Validation set CLS embeddings
    └── test_embeddings.pt            # Test set CLS embeddings
```

## Key Results

| Metric | Value |
|--------|-------|
| Sentiment Accuracy | 72.09% |
| Sentiment Macro-F1 | 0.4944 |
| Length Class Accuracy | 78.87% |
| Length Class Macro-F1 | 0.7416 |
| RAG Test Perplexity | 3.16 |
| No-RAG Test Perplexity | 3.10 |

## Requirements

- Python 3.10+
- PyTorch 2.x
- scikit-learn, pandas, numpy, matplotlib, seaborn

# Transformer Language Modeling

CSE 5525: Natural Language Processing | The Ohio State University

## Overview

This project explores the Transformer architecture through two character-level NLP tasks: letter counting and language modeling. The goal is to understand how self-attention captures contextual relationships, how positional information affects sequence modeling, and how causal attention enables next-character prediction.

## Tasks

### Part 1: Transformer for Letter Counting

Build a simplified Transformer encoder from scratch using PyTorch. Given a sequence of 20 characters, the model predicts a label for each character: `0`, `1`, or `2` (two or more occurrences).

Two task settings are supported by the provided driver:

- **BEFOREAFTER:** Count other occurrences of the current character throughout the sequence.
- **BEFORE:** Count occurrences of the current character preceding its current position.

The intended architecture consists of character embeddings, learnable positional embeddings, scaled dot-product self-attention, residual connections, feedforward layers, and a classification head. Attention maps are visualized to examine the patterns learned by different Transformer layers.

### Part 2: Transformer for Language Modeling

Build a character-level autoregressive language model that predicts the next character given its preceding context. The model uses a vocabulary of 27 characters (lowercase English letters and a space) and a causal attention mask to prevent access to future characters.

Performance is evaluated using log likelihood, perplexity, and probability normalization checks. The provided uniform language model serves as a baseline with a perplexity of 27.

## Dataset

Both tasks use subsets of the **text8** dataset, derived from Wikipedia text.

| Task | Training set | Development set |
| --- | ---: | ---: |
| Letter counting | 10,000 sequences | 1,000 sequences |
| Language modeling | 100,000 characters | 500 characters |

Each letter-counting sequence contains 20 characters. The archive also includes a separate 500-character language-modeling test file.

## Project Structure

```text
p3-distrib/
├── data/                 # Training, development, and test data
├── plots/                # Output directory for attention visualizations
├── letter_counting.py    # Letter-counting driver and evaluation
├── transformer.py        # Transformer encoder and classifier training
├── lm.py                 # Language-modeling driver and evaluation
├── transformer_lm.py     # Language model and training interface
└── utils.py              # Shared utility functions
```

## Installation

Use Python 3 and install the required packages:

```bash
pip install torch numpy matplotlib
```

Run the following commands from the project directory.

## Usage

### Letter Counting

```bash
# Count occurrences throughout the sequence
python letter_counting.py --task BEFOREAFTER

# Count preceding occurrences
python letter_counting.py --task BEFORE
```

Once the classifier is implemented, the driver reports training and development accuracy and saves attention maps to `plots/`.

### Language Modeling

```bash
# Evaluate the uniform baseline
python lm.py --model UNIFORM

# Train and evaluate the neural language model
python lm.py --model NEURAL
```

The language-modeling driver reports log probability, average log probability, perplexity, and sanity-check results. Evaluation results are saved to `output.json` by default.

## Evaluation

| Metric | Assignment target |
| --- | --- |
| Letter counting (BEFORE) development accuracy | Above 95% |
| Neural language model development perplexity | 7 or lower |
| Language model training time | Under 10 minutes |
| Probability normalization and sanity checks | Pass |

## Implementation Status

The supplied archive contains the assignment starter code. The Transformer encoder, classifier training loop, and neural language model still require implementation. The uniform baseline and evaluation drivers are provided. Neural-model results are not included in this version.

## Acknowledgments

This project is based on Assignment 3, *Transformer Language Modeling*, from CSE 5525 at The Ohio State University. The assignment framework and datasets were provided by the course.

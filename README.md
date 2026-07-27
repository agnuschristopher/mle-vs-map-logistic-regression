# MLE vs MAP Logistic Regression: L1 and L2 Regularization

## Overview

This project compares **Maximum Likelihood Estimation (MLE)** and **Maximum A Posteriori (MAP)** estimation using Logistic Regression.

Three models are trained and compared:
- **MLE Logistic Regression** (without regularization)
- **MAP Logistic Regression with L1 regularization**
- **MAP Logistic Regression with L2 regularization**

The objective is to study how regularization affects:
- Model accuracy
- Feature importance
- Coefficient values
The models are evaluated on the **Breast Cancer Wisconsin dataset** for binary classification.

---

## Problem Statement

Logistic Regression learns patterns from training data to classify samples. However, models can overfit by assigning very large importance to certain features.
Regularization helps control this by adding constraints on model parameters.
This project explores how:
- MLE learns directly from data
- L1 regularization performs feature selection
- L2 regularization reduces coefficient magnitude

---

## Dataset

The project uses the **Breast Cancer Wisconsin dataset** from Scikit-learn.

**Dataset details:**

- Samples: 569
- Features: 30
- Task: Binary classification

Classes:
- Malignant
- Benign

The features represent characteristics of cell nuclei such as radius, texture, perimeter, area, and smoothness.

---

## Models Compared

### 1. MLE Logistic Regression

- Uses only the training data
- No regularization applied
- Can produce larger feature coefficients

### 2. MAP with L1 Regularization

- Adds an L1 penalty
- Reduces unnecessary feature weights
- Can make some coefficients exactly zero
- Helps with feature selection

### 3. MAP with L2 Regularization

- Adds an L2 penalty
- Shrinks coefficient values
- Improves model stability
- Keeps all features in the model

---

## Workflow

1. Load the breast cancer dataset
2. Split data into training and testing sets
3. Standardize features
4. Train MLE, L1, and L2 Logistic Regression models
5. Compare model accuracy
6. Analyze feature coefficients
7. Visualize the effect of regularization

---

## Results Analysis

The project includes:

### Accuracy Comparison

Compares the prediction performance of:
- MLE
- MAP (L1)
- MAP (L2)

### Coefficient Comparison

Analyzes how different methods change feature importance.

Observations:
- MLE may assign larger weights to features
- L1 reduces less important feature weights and may remove some features
- L2 produces smaller and more stable coefficients

---

## Visualizations

The project generates:

1. **Accuracy comparison chart**
   - Shows performance differences between models

2. **Coefficient comparison chart**
   - Shows feature weights for each model

3. **Coefficient magnitude plot**
   - Compares the strength of feature contributions

---

## Technologies Used

- Python
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Machine Learning

---

## Project Structure

```
mle-vs-map-logistic-regression/
│
├── main.py
├── README.md
└── requirements.txt
```

---

## Key Concepts

- Logistic Regression
- Maximum Likelihood Estimation (MLE)
- Maximum A Posteriori (MAP)
- L1 Regularization (Lasso)
- L2 Regularization (Ridge)
- Feature Importance
- Model Generalization

---

## Future Improvements

- Hyperparameter tuning for regularization strength
- Cross-validation evaluation
- Confusion matrix and ROC analysis
- Comparison with other classification algorithms

---

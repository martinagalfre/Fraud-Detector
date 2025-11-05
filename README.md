# Fraud-Detector

Fraud detection using machine learning with performance evaluation.

## Overview

This project demonstrates a **fraud detection pipeline** using Python. It predicts fraudulent transactions from a dataset with numerical, categorical, and temporal features. Models used include **Random Forest** and **LightGBM**, with evaluation using **confusion matrices, classification reports, ROC-AUC, and Precision-Recall AUC**.

## Dataset

* Source: [Fraud Detection Transactions Dataset](https://www.kaggle.com/datasets/samayashar/fraud-detection-transactions-dataset)
* Records: 50,000
* Features: 21 columns including transaction amounts, account balances, card info, merchant categories, risk scores
* Target: `Fraud_Label` (0 = not fraud, 1 = fraud)

## Preprocessing

* Dropped irrelevant columns: `Transaction_ID`, `User_ID`, `Timestamp`
* Standardized numerical features
* One-hot encoded categorical features
* Train-test split: 80/20

## Models

### Random Forest

* `RandomForestClassifier` with `class_weight='balanced'`
* Evaluated with confusion matrix, classification report, ROC-AUC, and PR-AUC
* Top features: `Risk_Score`, `Transaction_Distance`

### LightGBM

* `LGBMClassifier` with `class_weight='balanced'`
* Same evaluation metrics as Random Forest
* Top features: `Transaction_Distance`, `Risk_Score`

## Key Notes

* The `Fraud_Label` is mildly imbalanced (~30:70 ratio)
* Precision-Recall AUC is highlighted for better evaluation of rare fraud cases
* A data leakage issue from `Failed_Transaction_Count_7d` was identified and removed

## Visualizations

* Confusion matrices
* Feature importance plots (top 10 features)
* Precision-Recall curves

## Requirements

```text
Python >= 3.8
pandas
numpy
matplotlib
seaborn
scikit-learn
lightgbm
kagglehub
```


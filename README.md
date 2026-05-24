# Breast Cancer Classification Using Naïve Bayes and Artificial Neural Networks

## Project Overview

This project applies supervised machine learning techniques to the Wisconsin Diagnostic Breast Cancer (WDBC) dataset to classify tumors as benign or malignant.

Two classification models were developed and compared:
- Gaussian Naïve Bayes (NB)
- Artificial Neural Network (ANN)

The goal of the project is to evaluate how different modeling assumptions influence classification performance in a medical diagnostic setting.

The analysis includes exploratory data analysis, preprocessing, model training, evaluation, and visual comparison of predictive performance.

---

# Research Objective

The primary objective of this project is to compare the effectiveness of probabilistic and neural network classification approaches on real medical diagnostic data.

The analysis specifically investigates:
- how correlated tumor features affect Naïve Bayes performance
- whether ANN improves classification accuracy through nonlinear modeling
- differences in sensitivity, specificity, and overall predictive reliability
- the relationship between feature structure and model behavior

---

# Dataset

The project uses the Wisconsin Diagnostic Breast Cancer (WDBC) dataset from the UCI Machine Learning Repository.

Dataset characteristics:
- 569 patient observations
- 10 numeric tumor measurement features
- Binary target variable:
  - Benign (B)
  - Malignant (M)

Examples of features include:
- Radius
- Texture
- Concavity
- Smoothness

---

# Methodology Overview

The workflow consists of four major stages:

## 1. Data Preparation
- data loading and inspection
- duplicate and missing-value verification
- feature exploration
- train/test split construction

## 2. Exploratory Data Analysis
- class distribution visualization
- feature comparison plots
- outlier inspection
- correlation analysis

## 3. Model Development
### Gaussian Naïve Bayes
- probabilistic classification using Bayes' Theorem
- Gaussian likelihood assumption for continuous variables

### Artificial Neural Network (ANN)
- feed-forward neural network
- standardized predictors
- hidden-layer tuning and regularization

## 4. Model Evaluation
- confusion matrices
- accuracy comparison
- sensitivity and specificity analysis
- interpretation of classification performance

---

# Project Structure

```text
breast_cancer_classification_ml/
│
├── README.md
│
├── data/
│
├── paper/
│
├── presentation/
│
├── scripts/
│
└── visualizations/
# Credit Card Fraud Detection

Real-time credit card fraud detection demo using scikit-learn and Streamlit.

Suggested short GitHub About: "Real-time credit card fraud detection using scikit-learn and Streamlit."

---

## About

This repository contains a compact end-to-end project that demonstrates how to build, evaluate, and serve a machine learning model for detecting fraudulent credit card transactions.

- Purpose: classify transactions as legitimate or fraudulent and expose predictions via a lightweight Streamlit interface.
- Audience: data scientists, ML learners, and engineers who want a concise example of preprocessing, imbalanced-class handling, model training, and simple deployment.

---

## Key Features

- Preprocessing pipeline: scaling + PCA-anonymized features (`V1`–`V28`)
- Imbalance handling: random undersampling used during training
- Model: Logistic Regression (interpretable baseline)
- Interactive UI: Streamlit app for manual transaction input and probability output
- Reproducible notebook: `notebook/credit-card-fraud-detection.ipynb`

---

## Quick Start

1. Activate the included virtual environment (Windows PowerShell):

```powershell
& "env\Scripts\Activate.ps1"
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the Streamlit demo:

```powershell
streamlit run app.py
```

If you prefer a fresh environment, create a new virtual environment and install packages there instead of using the bundled `env/` directory.

---

## Dataset

This project uses the Credit Card Fraud Detection dataset (Kaggle): https://www.kaggle.com/mlg-ulb/creditcardfraud

- The dataset is not included in this repository; download `creditcard.csv` from Kaggle and place it in the project root (or update the notebook paths).
- Important columns: `Time`, `V1`–`V28` (anonymized PCA components), `Amount`, `Class` (`0` = legitimate, `1` = fraud).

---

## Model & Evaluation

- Algorithm: Logistic Regression (baseline)
- Preprocessing: StandardScaler applied to features; PCA-anonymized columns are used as provided by the dataset
- Imbalance handling: random undersampling used in the training notebook
- Evaluation metrics to consider: precision, recall, F1-score, ROC-AUC (recall is critical for fraud detection)

---

## Repository Structure

- `app.py` — Streamlit application for serving the model
- `notebook/credit-card-fraud-detection.ipynb` — training and evaluation notebook
- `requirements.txt` — dependency list
- `env/` — included virtual environment (can be ignored or replaced)
- `.gitignore` — ignores `env/`, caches and dataset files

---

## Reproduce Training

1. Download `creditcard.csv` from Kaggle and place it in the project root.
2. Open `notebook/credit-card-fraud-detection.ipynb` and run the cells to preprocess, undersample, train, and evaluate the model.
3. Save the trained model (e.g., `model.joblib`) and update `app.py` to load that file for serving.

---

If you want, I can also:

- Add a script `export_model.py` to train and save a model artifact, or
- Commit the README update to git for you.


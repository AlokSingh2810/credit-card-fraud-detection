# Credit Card Fraud Detection System

## Overview

The **Credit Card Fraud Detection System** is an end-to-end Machine Learning project designed to accurately identify fraudulent credit card transactions. The project follows a production-oriented architecture and demonstrates the complete Machine Learning lifecycle, including data validation, feature engineering, preprocessing, model training, evaluation, prediction, testing, configuration management, logging, and deployment using Streamlit.

The primary objective of this project is to showcase a scalable, modular, and maintainable Machine Learning application that follows industry best practices while remaining suitable for portfolio, academic, and professional use.

---

# Key Features

## Data Validation

* Automatic dataset integrity checks
* Missing value detection
* Duplicate record detection and removal
* Target column validation
* Data type validation
* Configuration-driven validation pipeline

## Feature Engineering

* Time-based feature extraction
* Log transformation of transaction amount
* Transaction amount categorization
* Automated feature generation pipeline

## Data Preprocessing

* Train-test data splitting
* Feature scaling using StandardScaler
* ColumnTransformer-based preprocessing
* SMOTE for handling class imbalance
* Serialized preprocessing pipeline

## Machine Learning Models

The project trains and compares multiple supervised learning algorithms.

* Logistic Regression
* Random Forest
* XGBoost
* LightGBM

The best-performing model is automatically selected using the **F1 Score**.

## Model Evaluation

Performance is evaluated using multiple industry-standard metrics.

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC Score
* Precision-Recall AUC
* Confusion Matrix
* Classification Report
* ROC Curve
* Precision-Recall Curve

## Deployment

The trained model is deployed through a professional Streamlit dashboard supporting:

* Single transaction prediction
* Batch prediction using CSV upload
* Interactive dashboard
* Downloadable prediction results

---

# Project Structure

```text
Credit-Card-Fraud-Detection-System/
│
├── app/
│   └── streamlit_app.py
│
├── config/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   │   └── creditcard.csv
│   │
│   ├── processed/
│   │   ├── X_train.csv
│   │   ├── X_test.csv
│   │   ├── y_train.csv
│   │   └── y_test.csv
│   │
│   └── sample/
│       └── sample_transactions.csv
│
├── logs/
│
├── models/
│   ├── best_model.pkl
│   ├── preprocessor.pkl
│   ├── feature_engineering.pkl
│   └── training_results.json
│
├── notebooks/
│   └── EDA.ipynb
│
├── outputs/
│   ├── reports/
│   │   ├── classification_report.csv
│   │   ├── classification_report.json
│   │   ├── confusion_matrix.png
│   │   ├── metrics.json
│   │   ├── pr_curve.png
│   │   └── roc_curve.png
│   │
│   └── data_summary.csv
│
├── src/
│   ├── data/
│   ├── models/
│   ├── pipelines/
│   ├── tests/
│   └── utils/
│
├── tests/
│   └── test_model_save.py
│
├── requirements.txt
├── main.py
├── create_sample.py
└── README.md
```

---

# Technology Stack

| Category             | Technologies                    |
| -------------------- | ------------------------------- |
| Programming Language | Python 3.12                     |
| Machine Learning     | Scikit-learn, XGBoost, LightGBM |
| Data Processing      | Pandas, NumPy                   |
| Imbalanced Learning  | Imbalanced-learn (SMOTE)        |
| Visualization        | Matplotlib, Seaborn, Plotly     |
| Dashboard            | Streamlit                       |
| Model Serialization  | Joblib                          |
| Configuration        | YAML                            |
| Testing              | Pytest                          |
| Version Control      | Git                             |

---

# Model Performance

The best-performing model achieved the following performance on the test dataset.

| Metric    |      Score |
| --------- | ---------: |
| Accuracy  | **99.95%** |
| Precision | **83.84%** |
| Recall    | **84.69%** |
| F1 Score  | **84.26%** |
| ROC-AUC   | **95.69%** |
| PR-AUC    | **82.97%** |

---

# Installation

## Clone the Repository

```bash
git clone https://github.com/AlokSingh2810/Credit-Card-Fraud-Detection-System.git
```

## Navigate to the Project Directory

```bash
cd Credit-Card-Fraud-Detection-System
```

## Create a Virtual Environment

```bash
python -m venv .venv
```

### Windows

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
source .venv/bin/activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Usage

## Train the Model

```bash
python main.py
```

## Launch the Streamlit Dashboard

```bash
streamlit run app/streamlit_app.py
```

## Run the Prediction Module

```bash
python -m src.models.predict
```

## Execute Unit Tests

Run all tests:

```bash
pytest
```

Run a specific test:

```bash
pytest tests/test_model_save.py
```

---

# Dataset

This project uses the publicly available **Credit Card Fraud Detection Dataset** available on Kaggle.

### Dataset Characteristics

* 284,807 transactions
* 492 fraudulent transactions
* Highly imbalanced dataset
* PCA-transformed features (V1–V28)
* Transaction Time
* Transaction Amount
* Target variable (`Class`)

Dataset:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

---

# Sample Dataset

A lightweight dataset is included for testing the Streamlit application without uploading the complete dataset.

Location:

```text
data/sample/sample_transactions.csv
```

This sample dataset contains:

* 20 transactions
* Legitimate transactions
* Fraudulent transactions
* Same schema as the original dataset

---

# Streamlit Dashboard

The application includes an interactive dashboard with the following capabilities:

* Single transaction prediction
* Batch prediction through CSV upload
* Dataset preview
* Fraud prediction summary
* Prediction probability
* Fraud statistics
* Interactive visualizations
* Downloadable prediction results

---

# Configuration Management

Application settings are managed through a centralized YAML configuration file.

```text
config/config.yaml
```

The configuration includes:

* Dataset paths
* Feature definitions
* Model hyperparameters
* Preprocessing settings
* Evaluation settings
* Logging configuration
* Streamlit configuration

---

# Logging

A production-grade logging framework has been implemented with support for:

* Console logging
* Rotating file logging
* Exception tracking
* Timestamped log entries
* Duplicate handler prevention

Log files are automatically stored inside:

```text
logs/
```

---

# Testing

The project includes automated testing using **Pytest**.

Run all tests:

```bash
pytest
```

Run model persistence tests:

```bash
pytest tests/test_model_save.py
```

---

# Generated Outputs

After training and evaluation, the project automatically generates the following outputs.

## Reports

```text
outputs/reports/
├── classification_report.csv
├── classification_report.json
├── confusion_matrix.png
├── metrics.json
├── pr_curve.png
└── roc_curve.png
```

## Additional Outputs

```text
outputs/
└── data_summary.csv
```

---

# Future Enhancements

* Docker containerization
* CI/CD pipeline integration
* MLflow experiment tracking
* Hyperparameter optimization
* SHAP-based explainability
* FastAPI inference service
* Cloud deployment
* Real-time fraud detection API
* Model monitoring and drift detection

---

# Author

**Alok Singh**

Bachelor of Technology

Computer Science and Engineering (Data Science)

JSS Academy of Technical Education, Noida

---

# License

This project has been developed for educational, research, and portfolio purposes.

You are welcome to use, modify, and extend the project with appropriate attribution.

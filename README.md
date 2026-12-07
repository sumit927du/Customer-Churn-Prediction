# Customer Churn Prediction & Analytics

An Artificial Neural Network (ANN)-based machine learning project that predicts customer churn in the banking sector. The project includes data analysis, model training, and an interactive Streamlit dashboard to estimate customer churn risk.


## Dashboard Preview

![Customer Churn Analytics Dashboard](screenshots/dashboard.png)


## Project Overview

Customer churn occurs when customers stop using a company's products or services. Predicting churn helps businesses identify customers who may leave and take proactive steps to improve customer retention.

This project uses historical banking customer data to build a binary classification model that predicts whether a customer is likely to leave the bank.

## Features

- Exploratory Data Analysis (EDA)
- Data preprocessing and feature engineering
- Artificial Neural Network (ANN) model
- Handling class imbalance using class weights
- Churn prediction with a configurable decision threshold
- Interactive Streamlit dashboard
- Churn risk visualization and retention insights

## Technologies Used

- **Programming Language:** Python
- **Machine Learning:** TensorFlow, Keras, Scikit-learn
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Web Application:** Streamlit
- **Model Persistence:** Joblib

## Dataset

The project uses the **Churn Modelling** dataset containing 10,000 banking customer records.

Important features include:
- Credit Score
- Geography
- Gender
- Age
- Tenure
- Account Balance
- Number of Products
- Credit Card Status
- Active Membership
- Estimated Salary

**Target variable:** `Exited`

- `0` – Customer stayed
- `1` – Customer left

## Model Architecture

The project uses a feedforward Artificial Neural Network with the following architecture:

- Input layer: 12 features
- Hidden layer 1: 16 neurons (ReLU)
- Hidden layer 2: 8 neurons (ReLU)
- Output layer: 1 neuron (Sigmoid)

**Optimizer:** Adam  
**Loss Function:** Binary Crossentropy  
**Evaluation:** Precision, Recall, F1-score and Accuracy

## Model Performance

The final reported test-set results at a decision threshold of 0.60:

| Metric | Stayed (0) | Churned (1) |
|---|---:|---:|
| Precision | 0.92 | 0.52 |
| Recall | 0.84 | 0.70 |
| F1-score | 0.87 | 0.60 |

**Overall accuracy: 81%**

The model uses class weighting to address the imbalance between customers who stayed and customers who churned.

## Project Structure

```text
Customer-Churn-Prediction/
│
├── app.py
├── data/
│   └── Churn_Modelling.csv
├── models/
│   ├── customer_churn_model.keras
│   ├── feature_names.pkl
│   └── scaler.pkl
├── notebooks/
│   └── 01_EDA.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## Dashboard

The Streamlit dashboard allows users to:

- Enter customer details.
- Generate churn predictions.
- View churn and retention scores.
- Adjust the decision threshold
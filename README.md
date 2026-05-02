# 🚀 Customer Churn Prediction System

An end-to-end Machine Learning project that predicts customer churn, explains key drivers, and provides actionable business insights through an interactive dashboard.

---

## 📌 Project Overview

Customer churn refers to when a customer stops using a company's service.  
Predicting churn helps businesses retain customers, reduce revenue loss, and improve customer satisfaction.

This project builds a complete pipeline:

➡ Data → Processing → Model → Prediction → Dashboard

---

## 🎯 Objectives

- Predict whether a customer will churn
- Estimate churn probability
- Categorize customer risk level
- Provide retention strategies
- Visualize insights via dashboard

---

## 🧠 Machine Learning Approach

- Problem Type: Classification
- Model Used: Random Forest Classifier
- Evaluation Metrics:
  - Accuracy
  - Precision
  - Recall
  - F1 Score

---

## 🛠️ Tech Stack

| Category        | Tools Used |
|----------------|-----------|
| Programming     | Python |
| ML Libraries    | Scikit-learn, NumPy, Pandas |
| Model Saving    | Joblib |
| Visualization   | Streamlit |
| UI              | Custom CSS (Glassmorphism UI) |

---

## 📂 Project Structure
Customer-Churn-Prediction/
│
├── data/ # Dataset
├── models/ # Saved ML model
├── src/
│ ├── train.py # Model training script
│ ├── preprocess.py # Data cleaning
│ └── predict.py # Prediction logic
│
├── dashboard/
│ └── app.py # Streamlit UI
│
├── outputs/ # Predictions output
├── requirements.txt
└── README.md
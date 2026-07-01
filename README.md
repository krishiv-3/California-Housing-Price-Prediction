# 🏡 California Housing Price Prediction using Machine Learning

## 📌 Overview

This project predicts California housing prices using a Machine Learning pipeline built with **Scikit-Learn**.

The project demonstrates an end-to-end machine learning workflow including data preprocessing, feature engineering, model training, model persistence, and prediction on unseen data.

---

## 🚀 Features

- Stratified Train/Test Split
- Missing Value Imputation
- Feature Scaling
- One-Hot Encoding
- Data Preprocessing Pipeline
- Random Forest Regression
- Model Persistence using Joblib
- Batch Prediction on New Data

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Joblib

---

## 📂 Project Structure

```text
California-Housing-Price-Prediction/
│
├── data/
│   ├── housing.csv
│   ├── input.csv
│   └── output.csv
│
├── models/
│   ├── model.pkl
│   └── pipeline.pkl
│
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Machine Learning Workflow

1. Load California Housing Dataset
2. Create Stratified Train/Test Split
3. Build Data Preprocessing Pipeline
4. Train Random Forest Regressor
5. Save Model and Pipeline
6. Load Saved Model
7. Predict House Prices for New Data
8. Export Predictions to `output.csv`

---

## ▶️ Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/California-Housing-Price-Prediction.git
```

Move into the project directory

```bash
cd California-Housing-Price-Prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

```bash
python main.py
```

---

## 📊 Model

Algorithm Used:

- Random Forest Regressor

Preprocessing:

- Median Imputation
- Standard Scaling
- One-Hot Encoding

---

## 📁 Dataset

California Housing Dataset

Source:
https://www.kaggle.com/datasets/camnugent/california-housing-prices

Target Variable:

- median_house_value

---

## 🔮 Future Improvements

- Hyperparameter Tuning
- Feature Importance Visualization
- Streamlit Web App
- Model Deployment

---

## 👨‍💻 Author

**Krishiv Sharma**

Learning Machine Learning & Data Science
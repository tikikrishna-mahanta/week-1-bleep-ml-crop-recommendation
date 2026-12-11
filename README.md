# Smart Crop Recommendation System (ML-05)

**Internship Category:** Part A — Machine Learning (Week 1)  
**Domain:** Agriculture / Precision AgriTech  
**Dataset:** [Crop Recommendation Dataset (Kaggle)](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)

---

## 1. Problem Statement & Objectives
Selecting an optimal crop for a given plot of land traditionally relies on intuition rather than quantitative soil and climate analysis, often leading to suboptimal yields and resource wastage. 

**Objectives:**
* Analyze the relationship between soil macronutrients (`N`, `P`, `K`), soil `pH`, and climatic parameters (`temperature`, `humidity`, `rainfall`) across 22 crop classes.
* Build a leakage-free machine learning pipeline comparing four classification algorithms.
* Evaluate performance using weighted Accuracy, Precision, Recall, and F1-Score alongside confusion matrix and feature importance diagnostics.
* Deploy an interactive Streamlit web application for real-time crop prediction with confidence scores.

---

## 2. Technology Stack & Architecture
* **Language:** Python 3.15
* **Data Processing & Visualization:** `pandas`, `numpy`, `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn`, `xgboost`, `joblib`
* **Web Demonstration:** `streamlit`

### Workflow Pipeline
1. **Data Ingestion:** Load 2,200 labelled agricultural records (7 numerical features, 22 balanced crop classes).
2. **Stratified Split:** 80/20 train-test split (`1,760` training rows, `440` test rows) performed prior to feature scaling to prevent data leakage.
3. **Model Training & Comparison:** Train Logistic Regression (with `StandardScaler`), Decision Tree, Random Forest, and XGBoost classifiers.
4. **Artifact Persistence:** Serialize the highest-scoring model (`RandomForestClassifier`) and `LabelEncoder` via `joblib`.
5. **Inference Interface:** Streamlit web app accepting live soil/weather inputs and returning top-3 crop probabilities.

---

## 3. Repository Structure
```text
week1-crop-recommendation/
├── data/
│   └── Crop_recommendation.csv
├── models/
│   ├── crop_model.pkl
│   └── label_encoder.pkl
├── notebooks/
├── reports/
│   └── project_report.pdf
├── results/
│   ├── confusion_matrix.png
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   ├── model_comparison.csv
│   ├── smart crop ss 1.jpg
│   └── smart crop ss 2.jpg
├── src/
│   ├── app.py
│   └── train.py
├── tests/
├── .gitignore
├── README.md
└── requirements.txt
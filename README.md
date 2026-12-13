# 🏦 Loan Approval Prediction (Streamlit App)

Machine Learning Minor Project 1. Applicant ki information se predict karta hai ke loan approve hoga ya nahi.

## Features
- CSV upload karein → har row ki prediction + approval probability
- CSV mein `Loan_Approved` column ho to Precision / Accuracy / Recall / F1 + Confusion Matrix
- Single applicant form
- 5 models ka comparison (Logistic Regression, KNN, Naive Bayes, + feature engineering versions)

## Project structure
```
app.py             # Streamlit app
model_utils.py     # preprocessing pipeline + models + training
requirements.txt
data/
  loan_approval_data.csv   # training data
  sample_test.csv          # app mein upload karke test karne ke liye
```

## Local run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Method
1. `Applicant_ID` drop, missing target wali rows drop (target impute nahi hota)
2. Train/test split (80/20, stratified) **imputation se pehle** -> no data leakage
3. Pipeline: Imputer -> Encoder (Ordinal/OneHot) -> Scaler -> Model
4. 5-fold Stratified CV par **precision** se best model select

# ==========================================================
# Loan Approval Prediction - Improved Version
# ==========================================================

# importing libraries
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    LabelEncoder, OrdinalEncoder, OneHotEncoder,
    StandardScaler, PowerTransformer, FunctionTransformer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score, f1_score,
)


# ----------------------------------------------------------
# Load Dataset
# ----------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "loan_approval_data .csv")
# print(df.head())
# print(df.info())
# print(df.isnull().sum())
# print(df.describe())


# ----------------------------------------------------------
# Exploratory Data Analysis (aap ke results, comments mein)
# ----------------------------------------------------------
# Classes: 29.8% Yes, 70.2% No  -> data imbalanced hai
# Gender: Male 621, Female 379
# Education: Graduate 722, Not Graduate 278
# Applicant_Income: koi outliers nahi
# Credit_Score > 650 par loan zyada approve hota hai


# Applicant ID zaroori feature nahi, is liye hata dein
df = df.drop("Applicant_ID", axis=1)

# IMPROVEMENT: Target (Loan_Approved) ko impute karna galat hai.
# Jis row mein target missing ho, use hata dein.
df = df.dropna(subset=["Loan_Approved"])

# Target encoding: No -> 0, Yes -> 1
le = LabelEncoder()
y = le.fit_transform(df["Loan_Approved"])
x = df.drop("Loan_Approved", axis=1)


# ----------------------------------------------------------
# Train_Test_Split (IMPROVEMENT: imputation/encoding se PEHLE)
# ----------------------------------------------------------
# Pehle aap poore data par mean/mode nikal rahe the, jis se test data
# ki information training mein chali jati thi (data leakage).
# Ab split pehle hai, aur imputer sirf training data par fit hoga.
# stratify=y se train aur test mein Yes/No ka ratio same rahega.
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)


# ----------------------------------------------------------
# Preprocessing: Imputation + Encoding (ek jagah, Pipeline ke andar)
# ----------------------------------------------------------
ordinal_cols = ["Education_Level"]   # order hai -> OrdinalEncoder
ohe_cols = ["Employment_Status", "Marital_Status", "Loan_Purpose",
            "Property_Area", "Gender", "Employer_Category"]  # order nahi -> OneHot

# Saare numeric columns khud select ho jayenge (int aur float dono,
# aur feature engineering wale naye columns bhi)
num_selector = make_column_selector(dtype_include="number")


def make_preprocessor():
    """Har model ke liye naya preprocessor banata hai."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),            # mean imputation
    ])
    ord_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),   # mode imputation
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=-1)),
    ])
    ohe_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),   # mode imputation
        ("encoder", OneHotEncoder(drop="first", sparse_output=False,
                                  handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        [
            ("num", num_pipe, num_selector),
            ("ord", ord_pipe, ordinal_cols),
            ("ohe", ohe_pipe, ohe_cols),
        ],
        verbose_feature_names_out=False,
    )


# ----------------------------------------------------------
# Correlation Heatmap (sirf training data par)
# ----------------------------------------------------------
prep = make_preprocessor().set_output(transform="pandas")
x_train_enc = prep.fit_transform(x_train)
corr_df = x_train_enc.assign(Loan_Approved=y_train)

plt.figure(figsize=(14, 10))
sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap (Training Data)")
plt.tight_layout()
plt.show()


# ----------------------------------------------------------
# Evaluation function (IMPROVEMENT: Cross-Validation)
# ----------------------------------------------------------
# Test set sirf 200 rows ka hai, is liye ek split ka precision
# bharosemand nahi. 5-fold CV zyada stable result deta hai.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def evaluate(name, model):
    cv_prec = cross_val_score(model, x_train, y_train, cv=cv, scoring="precision")
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    print(f"\n========== {name} ==========")
    print(f"CV precision (5-fold): {cv_prec.mean():.3f} +/- {cv_prec.std():.3f}")
    print("Test precision:", precision_score(y_test, y_pred, zero_division=0))
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Recall score:", recall_score(y_test, y_pred))
    print("f1 score:", f1_score(y_test, y_pred))
    print("CM:\n", confusion_matrix(y_test, y_pred))
    return cv_prec.mean()


results = {}

# ----------------------------------------------------------
# Train and Evaluate Models (Pipeline: preprocessing -> scaling -> model)
# ----------------------------------------------------------

# Logistic Regression
results["Logistic Regression"] = evaluate("Logistic Regression", Pipeline([
    ("prep", make_preprocessor()),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000)),
]))

# KNN
results["KNN"] = evaluate("K-Nearest Neighbors", Pipeline([
    ("prep", make_preprocessor()),
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier(n_neighbors=5)),
]))

# Naive Bayes
results["Naive Bayes"] = evaluate("Naive Bayes", Pipeline([
    ("prep", make_preprocessor()),
    ("scaler", StandardScaler()),
    ("model", GaussianNB()),
]))


# ----------------------------------------------------------
# Feature Engineering (IMPROVED)
# ----------------------------------------------------------
# Pehle: original columns drop karke squared columns NB ko diye gaye.
# Masla: square se nayi information nahi aati, aur distribution skewed
# ho jati hai, jo GaussianNB ke "normal distribution" assumption ko
# tor deti hai -> precision kam hota tha.
#
# Ab:
# 1) Squared features ORIGINAL ke saath rakhe hain, aur Logistic
#    Regression par try kiye hain (linear model ko in se faida hota hai).
# 2) Naive Bayes ke liye PowerTransformer use kiya hai, jo data ko
#    zyada Gaussian (bell curve) bana deta hai.

def add_squared_features(data):
    data = data.copy()
    data["Credit_Score_sq"] = data["Credit_Score"] ** 2
    data["DTI_Ratio_sq"] = data["DTI_Ratio"] ** 2
    return data


# Logistic Regression + squared features
results["Logistic Regression + Squared"] = evaluate(
    "Logistic Regression + Squared Features", Pipeline([
        ("fe", FunctionTransformer(add_squared_features)),
        ("prep", make_preprocessor()),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ]))

# Naive Bayes + PowerTransformer (StandardScaler ki jagah)
results["Naive Bayes + PowerTransformer"] = evaluate(
    "Naive Bayes + PowerTransformer", Pipeline([
        ("prep", make_preprocessor()),
        ("power", PowerTransformer()),   # skew kam karta hai + standardize bhi
        ("model", GaussianNB()),
    ]))


# ----------------------------------------------------------
# Best model (CV precision ki base par)
# ----------------------------------------------------------
print("\n========== Summary (CV precision) ==========")
for name, score in sorted(results.items(), key=lambda kv: kv[1], reverse=True):
    print(f"{name:35s} {score:.3f}")

best = max(results, key=results.get)
print(f"\nBest model on the basis of precision => {best}")
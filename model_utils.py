"""Shared model code: preprocessing, model zoo, training, evaluation."""
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (OrdinalEncoder, OneHotEncoder, StandardScaler,
                                   PowerTransformer, FunctionTransformer)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score)

TARGET = "Loan_Approved"
ORDINAL_COLS = ["Education_Level"]
OHE_COLS = ["Employment_Status", "Marital_Status", "Loan_Purpose",
            "Property_Area", "Gender", "Employer_Category"]
FEATURES = ["Applicant_Income", "Coapplicant_Income", "Employment_Status", "Age",
            "Marital_Status", "Dependents", "Credit_Score", "Existing_Loans",
            "DTI_Ratio", "Savings", "Collateral_Value", "Loan_Amount", "Loan_Term",
            "Loan_Purpose", "Property_Area", "Education_Level", "Gender",
            "Employer_Category"]


def load_data(path):
    df = pd.read_csv(path)
    df = df.drop(columns=["Applicant_ID"], errors="ignore")
    return df


def prepare_xy(df):
    """Drop rows with missing target, map No->0 / Yes->1."""
    df = df.dropna(subset=[TARGET])
    y = df[TARGET].map({"No": 0, "Yes": 1}).astype(int)
    return df[FEATURES], y


def make_preprocessor():
    num = Pipeline([("imputer", SimpleImputer(strategy="mean"))])
    ordi = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                     ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                unknown_value=-1))])
    ohe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(drop="first", sparse_output=False,
                                              handle_unknown="ignore"))])
    return ColumnTransformer(
        [("num", num, make_column_selector(dtype_include="number")),
         ("ord", ordi, ORDINAL_COLS),
         ("ohe", ohe, OHE_COLS)],
        verbose_feature_names_out=False)


def add_squared_features(data):
    data = data.copy()
    data["Credit_Score_sq"] = data["Credit_Score"] ** 2
    data["DTI_Ratio_sq"] = data["DTI_Ratio"] ** 2
    return data


def model_zoo():
    return {
        "Logistic Regression": Pipeline([("prep", make_preprocessor()), ("scaler", StandardScaler()),
                                         ("model", LogisticRegression(max_iter=1000))]),
        "KNN": Pipeline([("prep", make_preprocessor()), ("scaler", StandardScaler()),
                         ("model", KNeighborsClassifier(n_neighbors=5))]),
        "Naive Bayes": Pipeline([("prep", make_preprocessor()), ("scaler", StandardScaler()),
                                 ("model", GaussianNB())]),
        "Logistic Regression + Squared": Pipeline([
            ("fe", FunctionTransformer(add_squared_features)), ("prep", make_preprocessor()),
            ("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000))]),
        "Naive Bayes + PowerTransformer": Pipeline([
            ("prep", make_preprocessor()), ("power", PowerTransformer()), ("model", GaussianNB())]),
    }


def metrics_dict(y_true, y_pred):
    return {"precision": precision_score(y_true, y_pred, zero_division=0),
            "accuracy": accuracy_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "cm": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()}


def train_all(csv_path):
    """Train every model, return (best_name, fitted_models, comparison_df)."""
    X, y = prepare_xy(load_data(csv_path))
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    rows, fitted = [], {}
    for name, pipe in model_zoo().items():
        cv_p = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="precision")
        pipe.fit(X_tr, y_tr)
        m = metrics_dict(y_te, pipe.predict(X_te))
        rows.append({"Model": name, "CV Precision": cv_p.mean(), "CV Std": cv_p.std(),
                     "Test Precision": m["precision"], "Accuracy": m["accuracy"],
                     "Recall": m["recall"], "F1": m["f1"]})
        fitted[name] = pipe
    comp = pd.DataFrame(rows).sort_values("CV Precision", ascending=False).reset_index(drop=True)
    return comp.iloc[0]["Model"], fitted, comp

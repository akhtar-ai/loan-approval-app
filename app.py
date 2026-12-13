import io
import pandas as pd
import streamlit as st
import plotly.express as px
from model_utils import (train_all, load_data, prepare_xy, metrics_dict, FEATURES, TARGET)

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="wide")
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA = BASE_DIR / "loan_approval_data.csv"


@st.cache_resource(show_spinner="Models train ho rahe hain...")
def get_models():
    return train_all(DATA)


best_name, models, comparison = get_models()

st.title("🏦 Loan Approval Prediction")
st.caption("Machine Learning Minor Project 1 · Logistic Regression, KNN, Naive Bayes")

with st.sidebar:
    st.header("Model")
    chosen = st.selectbox("Model select karein", list(models), index=list(models).index(best_name))
    st.success(f"Best (CV precision): {best_name}")
    st.write("Threshold (Yes ki probability)")
    thr = st.slider("Approve threshold", 0.1, 0.9, 0.5, 0.05,
                    help="Zyada threshold = zyada precision, kam recall")
model = models[chosen]

tab1, tab2, tab3 = st.tabs(["📂 CSV Upload & Predict", "🧍 Single Applicant", "📊 Model Comparison"])

# ---------------- Tab 1 ----------------
with tab1:
    st.subheader("Apni CSV upload karein")
    st.write("CSV mein ye columns hon: " + ", ".join(FEATURES) +
             f". Agar `{TARGET}` column bhi hai to accuracy/precision bhi nikal aayegi.")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        raw = pd.read_csv(up)
        missing = [c for c in FEATURES if c not in raw.columns]
        if missing:
            st.error(f"Ye columns missing hain: {missing}")
        else:
            proba = model.predict_proba(raw[FEATURES])[:, 1]
            out = raw.copy()
            out["Approval_Probability"] = proba.round(3)
            out["Prediction"] = pd.Series((proba >= thr).astype(int)).map({1: "Yes", 0: "No"})
            c1, c2, c3 = st.columns(3)
            c1.metric("Total rows", len(out))
            c2.metric("Predicted Approved", int((out.Prediction == "Yes").sum()))
            c3.metric("Predicted Rejected", int((out.Prediction == "No").sum()))

            if TARGET in raw.columns and raw[TARGET].notna().any():
                known = raw.dropna(subset=[TARGET])
                y_true = known[TARGET].map({"No": 0, "Yes": 1})
                y_pred = (proba[known.index] >= thr).astype(int)
                m = metrics_dict(y_true, y_pred)
                st.markdown("#### Results (aap ke labels ke muqable mein)")
                a, b, c, d = st.columns(4)
                a.metric("Precision", f"{m['precision']:.3f}")
                b.metric("Accuracy", f"{m['accuracy']:.3f}")
                c.metric("Recall", f"{m['recall']:.3f}")
                d.metric("F1", f"{m['f1']:.3f}")
                cm = pd.DataFrame(m["cm"], index=["Actual No", "Actual Yes"],
                                  columns=["Pred No", "Pred Yes"])
                st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                                          title="Confusion Matrix"), width="stretch")
                st.info("Note: agar ye wahi data hai jis par model train hua, to result "
                        "optimistic hoga. Naye data par check karein.")
            st.dataframe(out, width="stretch")
            st.download_button("⬇️ Predictions download karein", out.to_csv(index=False),
                               "predictions.csv", "text/csv")
            fig = px.histogram(out, x="Approval_Probability", color="Prediction", nbins=30,
                               title="Approval probability distribution")
            st.plotly_chart(fig, width="stretch")

# ---------------- Tab 2 ----------------
with tab2:
    st.subheader("Ek applicant ka result")
    with st.form("single"):
        c1, c2, c3 = st.columns(3)
        inc = c1.number_input("Applicant Income", 0, 100000, 10000)
        co = c1.number_input("Coapplicant Income", 0, 100000, 5000)
        age = c1.number_input("Age", 18, 80, 40)
        dep = c1.number_input("Dependents", 0, 10, 1)
        cs = c2.slider("Credit Score", 300, 850, 680)
        el = c2.number_input("Existing Loans", 0, 10, 2)
        dti = c2.slider("DTI Ratio", 0.0, 1.0, 0.35, 0.01)
        sav = c2.number_input("Savings", 0, 100000, 10000)
        col = c3.number_input("Collateral Value", 0, 200000, 25000)
        amt = c3.number_input("Loan Amount", 0, 200000, 20000)
        term = c3.selectbox("Loan Term (months)", [12, 24, 36, 48, 60, 72, 84], index=4)
        emp = c1.selectbox("Employment Status", ["Salaried", "Self-employed", "Contract", "Unemployed"])
        mar = c2.selectbox("Marital Status", ["Married", "Single"])
        pur = c3.selectbox("Loan Purpose", ["Personal", "Car", "Business", "Home", "Education"])
        area = c1.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
        edu = c2.selectbox("Education", ["Graduate", "Not Graduate"])
        gen = c3.selectbox("Gender", ["Male", "Female"])
        emc = c1.selectbox("Employer Category", ["Private", "Government", "MNC", "Business", "Unemployed"])
        go = st.form_submit_button("Predict")
    if go:
        row = pd.DataFrame([{
            "Applicant_Income": inc, "Coapplicant_Income": co, "Employment_Status": emp, "Age": age,
            "Marital_Status": mar, "Dependents": dep, "Credit_Score": cs, "Existing_Loans": el,
            "DTI_Ratio": dti, "Savings": sav, "Collateral_Value": col, "Loan_Amount": amt,
            "Loan_Term": term, "Loan_Purpose": pur, "Property_Area": area, "Education_Level": edu,
            "Gender": gen, "Employer_Category": emc}])[FEATURES]
        p = model.predict_proba(row)[0, 1]
        (st.success if p >= thr else st.error)(
            f"{'✅ Loan APPROVE' if p >= thr else '❌ Loan REJECT'}  —  approval probability {p:.1%}")
        st.progress(float(p))

# ---------------- Tab 3 ----------------
with tab3:
    st.subheader("Sab models ka muqabla (5-fold CV + 20% test set)")
    st.dataframe(comparison.style.format({c: "{:.3f}" for c in comparison.columns[1:]})
                 .highlight_max(subset=["CV Precision"], color="#c6f6d5"), width="stretch")
    st.plotly_chart(px.bar(comparison, x="Model", y=["CV Precision", "Test Precision", "Recall", "F1"],
                           barmode="group"), width="stretch")
    df = load_data(DATA)
    st.plotly_chart(px.pie(df.dropna(subset=[TARGET]), names=TARGET, title="Class balance"),
                    width="stretch")

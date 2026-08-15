import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Loan Approval Predictor", layout="centered")

@st.cache_resource
def load_artifacts():
    art = joblib.load("model_artifacts.pkl")
    explainer = shap.TreeExplainer(art["model"])
    return art, explainer

art, explainer = load_artifacts()
model = art["model"]
ohe = art["ohe"]
scaler = art["scaler"]
edu_order = art["edu_order"]
cat_cols = art["cat_cols"]
num_cols = art["num_cols"]
feature_names = art["feature_names"]


def build_features(X):
    cat_part = ohe.transform(X[cat_cols])
    num_part = scaler.transform(X[num_cols])
    return pd.DataFrame(
        np.hstack([num_part, cat_part]),
        columns=feature_names,
    )


st.title("Loan Approval Predictor")
st.write("Mission Inclusion - CIA 3, Machine Learning (Roll No: 2547132)")
st.write("Fill in an applicant's details below and get a live prediction from the trained XGBoost model, along with a SHAP explanation for that specific prediction.")

with st.form("applicant_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=20, max_value=90, value=29)
        gender = st.selectbox("Gender", ["female", "male"])
        education = st.selectbox("Education", list(edu_order.keys()), index=2)
        income = st.number_input("Annual income ($)", min_value=1000, value=52000, step=1000)
        emp_exp = st.number_input("Employment experience (years)", min_value=0, value=4)
        home_ownership = st.selectbox("Home ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
        credit_hist_len = st.number_input("Credit history length (years)", min_value=1, value=5)

    with col2:
        loan_amnt = st.number_input("Loan amount ($)", min_value=500, value=8000, step=500)
        loan_intent = st.selectbox(
            "Loan intent",
            ["EDUCATION", "MEDICAL", "PERSONAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"],
        )
        loan_int_rate = st.number_input("Loan interest rate (%)", min_value=1.0, value=11.5, step=0.1)
        loan_pct_income = st.slider("Loan as % of income", 0.0, 1.0, 0.15, step=0.01)
        credit_score = st.number_input("Credit score", min_value=300, max_value=850, value=650)
        prev_default = st.selectbox("Previous default on file", ["No", "Yes"])

    submitted = st.form_submit_button("Predict")

if submitted:
    applicant = pd.DataFrame([{
        "person_age": age,
        "person_gender": gender,
        "person_education": education,
        "person_income": income,
        "person_emp_exp": emp_exp,
        "person_home_ownership": home_ownership,
        "loan_amnt": loan_amnt,
        "loan_intent": loan_intent,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_pct_income,
        "cb_person_cred_hist_length": credit_hist_len,
        "credit_score": credit_score,
        "previous_loan_defaults_on_file": prev_default,
    }])

    applicant["credit_history_ratio"] = applicant["cb_person_cred_hist_length"] / applicant["person_age"]
    applicant["emp_exp_ratio"] = applicant["person_emp_exp"] / applicant["person_age"]
    applicant["person_education"] = applicant["person_education"].map(edu_order)

    final_df = build_features(applicant)

    pred = model.predict(final_df)[0]
    proba = model.predict_proba(final_df)[0][1]

    st.subheader("Prediction")
    if pred == 1:
        st.success(f"Approved - predicted probability {proba:.1%}")
    else:
        st.error(f"Not approved - predicted probability of approval {proba:.1%}")

    st.subheader("Why the model decided this (SHAP)")
    applicant_shap = explainer(final_df)

    fig = plt.figure()
    shap.plots.waterfall(applicant_shap[0], show=False)
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "This is a probability, not a certain decision. Borderline cases (close to 50%) "
        "should still go to a human loan officer for review, not get auto-rejected or auto-approved."
    )

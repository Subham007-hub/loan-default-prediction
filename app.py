
import streamlit as st
import pickle
import pandas as pd


model = pickle.load(open("loan_prediction_model.pkl", "rb"))
feature_cols = pickle.load(open("feature_cols.pkl", "rb"))


st.set_page_config(page_title="Loan Approval Predictor",layout="centered")
st.title(" Loan Approval Prediction System")
st.markdown("Fill in applicant details for instant prediction.")
st.divider()

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents",
                              ["0", "1", "2", "3+"])
    education = st.selectbox("Education",
                             ["Graduate", "Not Graduate"])
    self_emp = st.selectbox("Self Employed", ["No", "Yes"])
    property_area = st.selectbox("Property Area",
                                 ["Urban", "Semiurban",
                                  "Rural"])
    credit = st.selectbox(
        "Credit History", [1, 0],
        format_func=lambda x:
        "Good (1)" if x == 1 else "Bad (0)")

with col2:
    income = st.number_input(
        "Applicant Income (₹)",
        min_value=0, max_value=100000,
        value=5000, step=500)
    co_income = st.number_input(
        "Co-Applicant Income (₹)",
        min_value=0, max_value=100000,
        value=0, step=500)
    loan_amount = st.number_input(
        "Loan Amount (thousands)",
        min_value=1, max_value=1000,
        value=150, step=10)
    loan_term = st.number_input(
        "Loan Term (months)",
        min_value=1, max_value=480,
        value=360, step=12)

st.divider()


if st.button("Predict Loan Status",
             use_container_width=True):


    gender_enc  = 1 if gender == "Male" else 0
    married_enc = 1 if married == "Yes" else 0
    dep_enc     = {"0":0,"1":1,"2":2,"3+":3}[dependents]
    edu_enc     = 0 if education == "Graduate" else 1
    self_enc    = 1 if self_emp == "Yes" else 0
    area_enc    = {"Rural":0,"Semiurban":1,"Urban":2}[
                   property_area]


    emi               = loan_amount / loan_term
    total_income      = income + co_income
    income_loan_ratio = total_income / loan_amount


    input_data = pd.DataFrame([[
        gender_enc, married_enc, dep_enc,
        edu_enc, self_enc,
        income, co_income,
        loan_amount, loan_term,
        credit, area_enc,
        emi, total_income, income_loan_ratio
    ]], columns=feature_cols)


    prediction  = model.predict(input_data)
    probability = model.predict_proba(input_data)[0]

    st.divider()
    if prediction[0] == 1:
        st.success(" Loan Approved!")
        st.metric("Approval Confidence",
                  f"{probability[1]:.1%}")
    else:
        st.error(" Loan Rejected")
        st.metric("Rejection Confidence",
                  f"{probability[0]:.1%}")


    st.markdown("**Risk Level:**")
    st.progress(float(probability[1]))
    st.caption("Higher = lower default risk")

    st.divider()
    st.subheader(" Input Summary")
    st.dataframe(
        pd.DataFrame({
            'Feature': feature_cols,
            'Value'  : input_data.values[0]
        }),
        use_container_width=True)

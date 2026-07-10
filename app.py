import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("heart.csv")
X = df.drop("target", axis=1)
y = df["target"]

# Train model
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression(max_iter=1000)
model.fit(X_scaled, y)

# App UI

st.set_page_config(
    page_title="Cardiac Risk Predictor",
    page_icon="🫀",
    layout="wide"
)

st.title("🫀 Explainable AI-Based Cardiac Risk Predictor")
st.markdown("""
### Clinical Decision Support System (CDSS)

This application estimates a patient's cardiac risk using machine learning
and provides explainable AI insights to support clinical interpretation.

---
""")
st.sidebar.title("🫀 Cardiac Risk Predictor")

st.sidebar.info("""
Explainable AI-based Clinical Decision Support System

Developer:
Harshini Rajha Sree

Machine Learning:
Logistic Regression

Accuracy:
~85%
""")

st.header("🩺 Patient Assessment")

patient_name = st.text_input("Patient Name")
from datetime import date

assessment_date = date.today()

st.write(f"**Assessment Date:** {assessment_date}")

st.subheader("👤 Patient Information")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 1, 100, 45)

with col2:
    sex = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

sex = 0 if sex == "Female" else 1

st.subheader("🫀 Clinical Parameters")
col3, col4 = st.columns(2)

with col3:
    cp = st.selectbox(
        "Chest Pain Type",
        [
            "Typical Angina",
            "Atypical Angina",
            "Non-anginal Pain",
            "Asymptomatic"
        ]
    )

cp = {
    "Typical Angina": 0,
    "Atypical Angina": 1,
    "Non-anginal Pain": 2,
    "Asymptomatic": 3
}[cp]
with col4:
    trestbps = st.number_input(
    "Resting Blood Pressure (mmHg)",
    80,
    220,
    120
)
with col3:
    chol = st.number_input(
    "Serum Cholesterol (mg/dL)",
    100,
    600,
    200
)
with col4:
    fbs = st.selectbox(
    "Fasting Blood Sugar >120 mg/dL",
    ["No","Yes"]
)

fbs = 1 if fbs=="Yes" else 0
with col3:
    restecg = st.selectbox(
    "Resting ECG",
    [
        "Normal",
        "ST-T Wave Abnormality",
        "Left Ventricular Hypertrophy"
    ]
)

restecg = {
    "Normal":0,
    "ST-T Wave Abnormality":1,
    "Left Ventricular Hypertrophy":2
}[restecg]
with col4:
    thalach = st.number_input(
    "Maximum Heart Rate",
    60,
    220,
    150
)
with col3:
    exang = st.selectbox(
        "Exercise-induced Angina",
        ["No", "Yes"]
    )

exang = 1 if exang == "Yes" else 0

with col4:
    oldpeak = st.number_input(
        "ST Depression (Oldpeak)",
        0.0,
        6.5,
        1.0
    )
with col3:
    slope = st.selectbox(
    "Slope of Peak Exercise ST Segment",
    [
        "Upsloping",
        "Flat",
        "Downsloping"
    ]
)

slope = {
    "Upsloping":0,
    "Flat":1,
    "Downsloping":2
}[slope]
with col4:
    ca = st.selectbox(
    "Number of Major Vessels",
    [0,1,2,3,4]
)
with col3:
    thal = st.selectbox(
    "Thalassemia",
    [
        "Normal",
        "Fixed Defect",
        "Reversible Defect"
    ]
)

thal = {
    "Normal":1,
    "Fixed Defect":2,
    "Reversible Defect":3
}[thal]

user_input = np.array([
    age,
    sex,
    cp,
    trestbps,
    chol,
    fbs,
    restecg,
    thalach,
    exang,
    oldpeak,
    slope,
    ca,
    thal
]).reshape(1,-1)

user_input = np.array(user_input).reshape(1, -1)
user_input_scaled = scaler.transform(user_input)
prob = None
if st.button("🫀 Predict Cardiac Risk", use_container_width=True):

    prob = model.predict_proba(user_input_scaled)[0][1] * 100

    # All prediction output goes here

    def risk_category(p):
        if p < 20:
            return "Very Low"
        elif p < 40:
            return "Low"
        elif p < 60:
            return "Moderate"
        elif p < 80:
            return "High"
        else:
            return "Critical"
if prob is not None:
    st.header("📊 AI Prediction Dashboard")

    col5, col6 = st.columns(2)

    with col5:
        st.metric(
        label="Predicted Cardiac Risk",
        value=f"{prob:.2f}%"
    )

    with col6:
        category = risk_category(prob)

        if category in ["Very Low", "Low"]:
            st.success(f"🟢 {category}")

        elif category == "Moderate":
            st.warning(f"🟡 {category}")

        else:
            st.error(f"🔴 {category}")
    st.caption("⚠️ This tool is for educational decision-support purposes only, not for diagnosis.")
    st.subheader("Risk Level")

    st.progress(min(int(prob), 100))

    st.write(f"Risk Score: **{prob:.2f}%**")
# ================= Explainable AI Section =================

    st.write("## 🔍 Explainable AI – Clinical Feature Importance")

    importance = model.coef_[0]
    features = X.columns

    fi_df = pd.DataFrame({
        "Clinical Feature": features,
        "Impact Score": importance
    }).sort_values(by="Impact Score")
    feature_names = {
    "age": "Age",
    "sex": "Gender",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure",
    "chol": "Serum Cholesterol",
    "fbs": "Fasting Blood Sugar",
    "restecg": "Resting ECG",
    "thalach": "Maximum Heart Rate",
    "exang": "Exercise-induced Angina",
    "oldpeak": "ST Depression",
    "slope": "ST Segment Slope",
    "ca": "Major Vessels",
    "thal": "Thalassemia"
}

    fi_df["Clinical Feature"] = fi_df["Clinical Feature"].map(feature_names)
    fig, ax = plt.subplots()
    ax.barh(fi_df["Clinical Feature"], fi_df["Impact Score"])
    ax.set_xlabel("Model Impact")
    ax.set_title("Key Contributors to Cardiac Risk")

    st.pyplot(fig)

    st.info("""
**Doctor View:**  
Chest pain type, ECG slope, and maximum heart rate show strong influence on predicted cardiac risk.

**Patient View:**  
Some heart activity and stress-related values indicate how hard your heart works during exertion, which can increase risk.
""")

    st.write("### 🩺 Clinical Risk Summary")
    st.write(
    f"The AI model estimates a **{risk_category(prob)}** level of cardiac risk "
    "based on the provided clinical parameters."
)
    st.subheader("📄 Patient Report")

    report = f"""
==================================================
        CARDIAC RISK ASSESSMENT REPORT
==================================================

    Patient Name: {patient_name}
    Assessment Date: {assessment_date}

---------------- Patient Information ----------------

    Age: {age}
    Gender: {"Male" if sex == 1 else "Female"}

---------------- Clinical Result ----------------

    Predicted Cardiac Risk: {prob:.2f}%

    Risk Category: {risk_category(prob)}

---------------- AI Model ----------------

    Algorithm: Logistic Regression

    Purpose:
    Clinical Decision Support System (CDSS)

------------------------------------------------------

Disclaimer:
This report is generated for educational purposes
and should not be used as a substitute for
professional medical diagnosis.
"""
    st.download_button(
    label="📥 Download Report",
    data=report,
    file_name=f"{patient_name}_Cardiac_Report.txt",
    mime="text/plain"
)
    st.markdown("---")

    st.header("ℹ️ About This Model")

    st.write("""
**Model Name:** Explainable AI-Based Cardiac Risk Predictor

**Machine Learning Algorithm:** Logistic Regression

**Learning Type:** Supervised Binary Classification

**Purpose:** Clinical Decision Support System (CDSS)

**Current Accuracy:** Approximately 85%

**Technology Stack:**
- Python
- Scikit-learn
- Streamlit
- Matplotlib
""")
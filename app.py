import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Sleep Duration Predictor")

# Load saved models and the column list
@st.cache_resource
def load_models():
    return {
        "Multiple Linear Regression": joblib.load("linear_model.pkl"),
        "Decision Tree": joblib.load("decision_tree_model.pkl"),
        "Random Forest": joblib.load("random_forest_model.pkl"),
    }

models = load_models()
feature_columns = joblib.load("feature_columns.pkl")

st.title("Sleep Duration Predictor")
st.write("Enter lifestyle and health details to predict hours of sleep per night.")

# Inputs
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=90, value=35)
    gender = st.selectbox("Gender", ["Female", "Male"])
    occupation = st.selectbox(
        "Occupation",
        ["Accountant", "Doctor", "Engineer", "Lawyer", "Nurse", "Salesperson", "Teacher", "Others"],
    )
    bmi = st.selectbox("BMI Category", ["Normal", "Overweight", "Obese"])
    sleep_disorder = st.selectbox("Sleep Disorder", ["None", "Sleep Apnea", "Insomnia"])
    quality = st.slider("Quality of Sleep (1-10)", 1, 10, 7)

with col2:
    stress = st.slider("Stress Level (1-10)", 1, 10, 5)
    activity = st.number_input("Physical Activity (minutes/day)", min_value=0, max_value=300, value=60)
    steps = st.number_input("Daily Steps", min_value=0, max_value=30000, value=6000)
    heart_rate = st.number_input("Heart Rate (bpm)", min_value=40, max_value=150, value=70)
    systolic = st.number_input("Systolic BP (mmHg)", min_value=80, max_value=200, value=120)
    diastolic = st.number_input("Diastolic BP (mmHg)", min_value=50, max_value=130, value=80)

# Build one row with all 19 columns, starting from zeros
row = {col: 0 for col in feature_columns}

row["Age"] = age
row["Quality of Sleep"] = quality
row["Physical Activity Level"] = activity
row["Stress Level"] = stress
row["Heart Rate"] = heart_rate
row["Daily Steps"] = steps
row["MAP"] = (2 * diastolic + systolic) / 3

if gender == "Male":
    row["Gender_Male"] = 1

# Baseline categories (Accountant, Normal, Insomnia) have no column, so they stay all zeros
for prefix, choice in [
    ("Occupation_", occupation),
    ("BMI Category_", bmi),
    ("Sleep Disorder_", sleep_disorder),
]:
    col_name = prefix + choice
    if col_name in row:
        row[col_name] = 1

X_input = pd.DataFrame([row])[feature_columns]

# Predict with all three models
if st.button("Predict"):
    st.subheader("Predicted sleep duration")
    c1, c2, c3 = st.columns(3)
    for column, (name, model) in zip([c1, c2, c3], models.items()):
        pred = model.predict(X_input)[0]
        column.metric(name, f"{pred:.1f} hrs")

st.caption("Educational project. Not medical advice.")

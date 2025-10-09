import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')

# Load pre-trained model and encoders
model = tf.keras.models.load_model("Artifacts/diabetes_model.h5")

with open("Artifacts/label_encoder_gender.pkl", "rb") as file:
    label_encoder_gender = pickle.load(file)

with open("Artifacts/onehot_encoder_race.pkl", "rb") as file:
    onehot_encoder_race = pickle.load(file)

with open("Artifacts/onehot_encoder_smoking_history.pkl", "rb") as file:
    onehot_encoder_smoking_history = pickle.load(file)

with open("Artifacts/Standard_Scaler.pkl", "rb") as file:
    scaler = pickle.load(file)

# Page config
st.set_page_config(
    page_title="Patient Diabetic Prediction",
    page_icon="📊",
    layout="centered",
    initial_sidebar_state="auto"
)

# Title
st.title("Patient Diabetic Prediction")
st.info("Fill in the patient's details and click **Predict Diabetes**.")

# ================= FORM ==================
with st.form(key="patient_form"):
    st.subheader("Patient Information")

    # Inputs
    gender = st.selectbox('Gender', label_encoder_gender.classes_)
    race = st.selectbox('Race', onehot_encoder_race.categories_[0])
    smoking_history = st.selectbox('Smoking History', onehot_encoder_smoking_history.categories_[0])

    age = st.slider('Age', 1, 100, 30)
    hypertension = st.radio('Hypertension', ['No', 'Yes'])
    heart_disease = st.radio('Heart Disease', ['No', 'Yes'])
    bmi = st.slider('BMI', 10, 100, 30)
    hbA1c_level = st.slider('HbA1c Level', 3.0, 15.0, 5.5, step=0.1)
    blood_glucose_level = st.slider('Blood Glucose Level', 50.0, 300.0, 100.0, step=1.0)
    
    submit_button = st.form_submit_button("Predict Diabetes")

# ================= PREDICTION ==================
if submit_button:
    with st.spinner('Making prediction...'):
        hypertension = 0 if hypertension == 'No' else 1
        heart_disease = 0 if heart_disease == 'No' else 1
        # Encode categorical variables
        gender_encoded = label_encoder_gender.transform([gender])[0]
        race_encoded = onehot_encoder_race.transform([[race]]).toarray()
        smoking_encoded = onehot_encoder_smoking_history.transform([[smoking_history]]).toarray()

        # Combine features
        features = np.array([[gender_encoded, age, hypertension, heart_disease, bmi, hbA1c_level, blood_glucose_level]])
        features = np.concatenate([features, race_encoded, smoking_encoded], axis=1)

        # Scale features
        features_scaled = scaler.transform(features)

        # Prediction
        prediction = model.predict(features_scaled)[0][0]

        # Show results
        st.subheader("Prediction Result")
        st.write(f"### Diabetes Risk Probability: {prediction:.2f}")

        if prediction > 0.5:
            st.error("⚠️ High risk of diabetes")
        else:
            st.success("✅ Low risk of diabetes")

# ================= SIDEBAR INFO ==================
st.sidebar.title("About the Model")
st.sidebar.write("""
    This model predicts the likelihood of diabetes based on patient information.  
    **Features Used:**
    - Gender
    - Age
    - Hypertension
    - Heart Disease
    - Race
    - Smoking History
    - BMI
    - HbA1c Level
    - Blood Glucose Level
""")



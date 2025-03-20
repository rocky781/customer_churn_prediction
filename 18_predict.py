#!/usr/bin/env python3
"""
Make predictions on new customer data
"""

import pandas as pd
from tensorflow.keras.models import load_model

# Load saved model and data
model = load_model('churn_prediction_model.keras')

# Example: Predict for a new customer
# Features should match training data format (26 features after preprocessing)
sample_customer = pd.DataFrame({
    'gender': [1],
    'SeniorCitizen': [0],
    'Partner': [1],
    'Dependents': [0],
    'tenure': [0.5],
    'PhoneService': [1],
    'MultipleLines': [1],
    'OnlineSecurity': [0],
    'OnlineBackup': [1],
    'DeviceProtection': [0],
    'TechSupport': [0],
    'StreamingTV': [1],
    'StreamingMovies': [1],
    'PaperlessBilling': [1],
    'MonthlyCharges': [0.5],
    'TotalCharges': [0.3],
    'InternetService_DSL': [0],
    'InternetService_Fiber optic': [1],
    'InternetService_No': [0],
    'Contract_Month-to-month': [1],
    'Contract_One year': [0],
    'Contract_Two year': [0],
    'PaymentMethod_Bank transfer (automatic)': [0],
    'PaymentMethod_Credit card (automatic)': [1],
    'PaymentMethod_Electronic check': [0],
    'PaymentMethod_Mailed check': [0]
})

# Make prediction
prediction = model.predict(sample_customer)
churn_prob = prediction[0][0]

print(f"Churn Probability: {churn_prob:.2%}")
if churn_prob > 0.5:
    print("Prediction: Customer will CHURN")
else:
    print("Prediction: Customer will NOT churn")

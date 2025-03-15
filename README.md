# Customer Churn Prediction

Machine Learning project to predict customer churn for a telecom company using Artificial Neural Network.

## Dataset

- Source: Kaggle Telco Customer Churn
- 7043 customers with 21 features
- Target: Churn (Yes/No)

## Features

- Customer demographics (gender, SeniorCitizen, Partner, Dependents)
- Services (Phone, Internet, Streaming)
- Account info (tenure, MonthlyCharges, TotalCharges)

## Model

- Artificial Neural Network with TensorFlow/Keras
- 3-layer architecture (26 -> 15 -> 1 neurons)
- Accuracy: ~80%

## Files

- 1_data_loading.py - Load and explore data
- 2_data_cleaning.py - Clean missing values
- 3_data_visualization.py - Visualize churn patterns
- 4-7_preprocessing.py - Feature encoding
- 8_feature_scaling.py - Scale features
- 9_build_model.py - Build ANN
- 10_train_evaluate.py - Train and evaluate
- 11-16_improved_models.py - Improved versions

#!/usr/bin/env python3
"""
Step 6: Label Encoding
Convert Yes/No to 1/0 for binary columns
"""

import pandas as pd

# Load data with replaced values
df1 = pd.read_csv('customer_churn_replaced.csv')

# Convert Yes/No to 1/0
yes_no_columns = ['Partner', 'Dependents', 'PhoneService', 'MultipleLines', 
                  'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                  'TechSupport', 'StreamingTV', 'StreamingMovies', 'Churn']

for col in yes_no_columns:
    df1[col] = df1[col].map({'Yes': 1, 'No': 0})

# Convert gender to 0/1
df1['gender'] = df1['gender'].map({'Female': 1, 'Male': 0})

# Save the result
df1.to_csv('customer_churn_label_encoded.csv', index=False)
print("Label encoding complete!")
print(f"Shape: {df1.shape}")
print(f"Data types:\n{df1.dtypes}")

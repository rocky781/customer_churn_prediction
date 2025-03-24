#!/usr/bin/env python3
"""
Step 7: One-Hot Encoding
Apply one-hot encoding to columns with more than 2 categories
"""

import pandas as pd

# Load label-encoded data
df1 = pd.read_csv('customer_churn_label_encoded.csv')

# One-hot encoding for columns with more than 2 categories
df2 = pd.get_dummies(data=df1, columns=['InternetService', 'Contract', 'PaymentMethod'])

print(f"Shape after one-hot encoding: {df2.shape}")
print(f"Columns after encoding: {df2.columns.tolist()}")

# Convert all columns to float
df2 = df2.apply(pd.to_numeric, errors='coerce')
df2 = df2.fillna(0).astype(float)

# Save the result
df2.to_csv('customer_churn_encoded.csv', index=False)
print("One-hot encoding complete!")
print(f"Final data types: {df2.dtypes.unique()}")

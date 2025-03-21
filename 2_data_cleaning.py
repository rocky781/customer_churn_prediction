#!/usr/bin/env python3
"""
Step 2: Data Cleaning
Clean the dataset - handle TotalCharges, drop rows with missing values
"""

import pandas as pd

# Load the dataset
df = pd.read_csv('customer_churn.csv')

# Drop customerID as it's not useful for prediction
df.drop('customerID', axis=1, inplace=True)
print(f"After dropping customerID, shape: {df.shape}")

# Convert TotalCharges to numeric (it has some blank values)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Find rows with blank TotalCharges
print(f"\nNull values in TotalCharges: {df['TotalCharges'].isnull().sum()}")

# Display rows with null TotalCharges
null_rows = df[df['TotalCharges'].isnull()]
print(f"\nRows with null TotalCharges:\n{null_rows}")

# Drop rows with null TotalCharges
df1 = df[df['TotalCharges'].notna()]
print(f"\nShape after dropping null TotalCharges: {df1.shape}")

# Save cleaned data
df1.to_csv('customer_churn_cleaned.csv', index=False)
print("Saved cleaned data to customer_churn_cleaned.csv")

#!/usr/bin/env python3
"""
Step 8: Feature Scaling and Train-Test Split
Scale numerical features and split data into train/test sets
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Load encoded data
df2 = pd.read_csv('customer_churn_encoded.csv')

# Feature scaling using MinMaxScaler
scaler = MinMaxScaler()
df2[['tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.fit_transform(
    df2[['tenure', 'MonthlyCharges', 'TotalCharges']]
)

print("Feature scaling complete!")

# Split into X and y
X = df2.drop('Churn', axis=1)
y = df2['Churn']

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nX_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")

# Save the processed data
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False)

print("\nTrain-test split complete! Data saved.")

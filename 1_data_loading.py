#!/usr/bin/env python3
"""
Customer Churn Prediction using Artificial Neural Network
Step 1: Load and Explore Data
"""

import pandas as pd

# Load the dataset
print("Loading customer churn dataset...")
df = pd.read_csv('customer_churn.csv')
print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Display first few rows
print("\nFirst few rows of the dataset:")
print(df.head())

# Data Exploration
print("\n--- Data Exploration ---")
print(f"Data types:\n{df.dtypes}")

# Save the dataset info
with open('data_info.txt', 'w') as f:
    f.write(f"Dataset shape: {df.shape}\n")
    f.write(f"Columns: {df.columns.tolist()}\n")
    f.write(f"\nData types:\n{df.dtypes}\n")

print("Data exploration complete. Saved to data_info.txt")

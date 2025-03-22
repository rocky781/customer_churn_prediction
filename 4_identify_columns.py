#!/usr/bin/env python3
"""
Step 4: Identify Categorical Columns
Find all columns with categorical data
"""

import pandas as pd

# Load cleaned data
df1 = pd.read_csv('customer_churn_cleaned.csv')

# Find categorical columns with unique values
print("--- Identifying Categorical Columns ---")
for column in df1.columns:
    if df1[column].dtype == 'object':
        print(f"{column}: {df1[column].unique()}")

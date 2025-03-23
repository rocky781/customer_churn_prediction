#!/usr/bin/env python3
"""
Step 5: Replace Values
Replace 'No internet service' and 'No phone service' with 'No'
"""

import pandas as pd

# Load cleaned data
df1 = pd.read_csv('customer_churn_cleaned.csv')

# Replace 'No internet service' and 'No phone service' with 'No'
df1.replace('No internet service', 'No', inplace=True)
df1.replace('No phone service', 'No', inplace=True)

# Save the intermediate result
df1.to_csv('customer_churn_replaced.csv', index=False)
print("Replaced 'No internet service' and 'No phone service' with 'No'")
print("Saved to customer_churn_replaced.csv")

#!/usr/bin/env python3
"""
Step 3: Data Visualization
Visualize tenure and monthly charges vs churn
"""

import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned data
df1 = pd.read_csv('customer_churn_cleaned.csv')

# Data Visualization - Tenure vs Churn
print("--- Data Visualization ---")
tenure_churn_no = df1[df1['Churn'] == 'No']['tenure']
tenure_churn_yes = df1[df1['Churn'] == 'Yes']['tenure']

plt.figure(figsize=(10, 6))
plt.hist([tenure_churn_no, tenure_churn_yes], color=['green', 'red'], label=['No Churn', 'Churn'])
plt.xlabel('Tenure (months)')
plt.ylabel('Number of Customers')
plt.title('Customer Churn Prediction - Tenure Visualization')
plt.legend()
plt.savefig('tenure_vs_churn.png')
plt.close()
print("Saved tenure_vs_churn.png")

# Monthly Charges vs Churn
mc_churn_no = df1[df1['Churn'] == 'No']['MonthlyCharges']
mc_churn_yes = df1[df1['Churn'] == 'Yes']['MonthlyCharges']

plt.figure(figsize=(10, 6))
plt.hist([mc_churn_no, mc_churn_yes], color=['green', 'red'], label=['No Churn', 'Churn'])
plt.xlabel('Monthly Charges')
plt.ylabel('Number of Customers')
plt.title('Customer Churn Prediction - Monthly Charges Visualization')
plt.legend()
plt.savefig('monthly_charges_vs_churn.png')
plt.close()
print("Saved monthly_charges_vs_churn.png")

print("Visualization complete!")

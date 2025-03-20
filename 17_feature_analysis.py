#!/usr/bin/env python3
"""
Model Analysis - Check feature importance
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

# Load data
X_train = pd.read_csv('X_train.csv')
y_train = pd.read_csv('y_train.csv').values.ravel().astype(int)

# Feature engineering
X_train_fe = X_train.copy()
X_train_fe['tenure_monthly'] = X_train_fe['tenure'] * X_train_fe['MonthlyCharges']
X_train_fe['charges_per_tenure'] = X_train_fe['TotalCharges'] / (X_train_fe['tenure'] + 1)
X_train_fe['tenure_squared'] = X_train_fe['tenure'] ** 2

# Train model
gb = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)
gb.fit(X_train_fe, y_train)

# Feature importance
importance = pd.DataFrame({
    'feature': X_train_fe.columns,
    'importance': gb.feature_importances_
}).sort_values('importance', ascending=False)

print("Top 10 Most Important Features:")
print(importance.head(10))

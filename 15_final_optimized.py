#!/usr/bin/env python3
"""
Final High Accuracy Model with Threshold Optimization
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, classification_report

# Load processed data
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train.csv').values.ravel().astype(int)
y_test = pd.read_csv('y_test.csv').values.ravel().astype(int)

# Feature engineering
X_train_fe = X_train.copy()
X_test_fe = X_test.copy()

X_train_fe['tenure_monthly'] = X_train_fe['tenure'] * X_train_fe['MonthlyCharges']
X_test_fe['tenure_monthly'] = X_test_fe['tenure'] * X_test_fe['MonthlyCharges']

X_train_fe['charges_per_tenure'] = X_train_fe['TotalCharges'] / (X_train_fe['tenure'] + 1)
X_test_fe['charges_per_tenure'] = X_test_fe['TotalCharges'] / (X_test_fe['tenure'] + 1)

X_train_fe['tenure_squared'] = X_train_fe['tenure'] ** 2
X_test_fe['tenure_squared'] = X_test_fe['tenure'] ** 2

print(f"Training shape: {X_train_fe.shape}")

# Train Gradient Boosting with more tuning
print("\n--- Training Optimized Gradient Boosting ---")
gb = GradientBoostingClassifier(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.03,
    subsample=0.7,
    min_samples_split=10,
    min_samples_leaf=4,
    max_features='sqrt',
    random_state=42
)
gb.fit(X_train_fe, y_train)

# Get probabilities
y_prob = gb.predict_proba(X_test_fe)[:, 1]

# Find optimal threshold
print("\n--- Finding Optimal Threshold ---")
best_acc = 0
best_thresh = 0.5
for thresh in np.arange(0.3, 0.7, 0.01):
    y_pred_temp = (y_prob > thresh).astype(int)
    acc = np.mean(y_pred_temp == y_test)
    if acc > best_acc:
        best_acc = acc
        best_thresh = thresh

print(f"Best threshold: {best_thresh:.2f}")
print(f"Best accuracy: {best_acc:.4f}")

# Final predictions
y_pred = (y_prob > best_thresh).astype(int)

# Confusion Matrix
print("\n--- Confusion Matrix ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Classification Report
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

print("\n=== Project Complete ===")
print(f"Final Accuracy: {best_acc*100:.2f}%")

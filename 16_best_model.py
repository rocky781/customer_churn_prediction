#!/usr/bin/env python3
"""
Best Model - Using SMOTE for oversampling + Gradient Boosting
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE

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

print(f"Before SMOTE: {X_train_fe.shape}, Distribution: {np.bincount(y_train)}")

# Apply SMOTE
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_fe, y_train)
print(f"After SMOTE: {X_train_resampled.shape}, Distribution: {np.bincount(y_train_resampled)}")

# Train multiple models on resampled data
print("\n--- Training Models with SMOTE ---")

# Gradient Boosting
gb = GradientBoostingClassifier(n_estimators=400, max_depth=4, learning_rate=0.03,
                                subsample=0.7, random_state=42)
gb.fit(X_train_resampled, y_train_resampled)
gb_acc = gb.score(X_test_fe, y_test)
print(f"Gradient Boosting: {gb_acc:.4f}")

# Random Forest
rf = RandomForestClassifier(n_estimators=500, max_depth=12, random_state=42, n_jobs=-1)
rf.fit(X_train_resampled, y_train_resampled)
rf_acc = rf.score(X_test_fe, y_test)
print(f"Random Forest: {rf_acc:.4f}")

# Ensemble
gb_prob = gb.predict_proba(X_test_fe)[:, 1]
rf_prob = rf.predict_proba(X_test_fe)[:, 1]
ensemble_prob = (gb_prob + rf_prob) / 2
ensemble_pred = (ensemble_prob > 0.5).astype(int)
ensemble_acc = np.mean(ensemble_pred == y_test)
print(f"Ensemble: {ensemble_acc:.4f}")

# Choose best
best_acc = max(gb_acc, rf_acc, ensemble_acc)
if best_acc == gb_acc:
    y_pred = gb.predict(X_test_fe)
    print(f"\nBest: Gradient Boosting: {best_acc*100:.2f}%")
elif best_acc == rf_acc:
    y_pred = rf.predict(X_test_fe)
    print(f"\nBest: Random Forest: {best_acc*100:.2f}%")
else:
    y_pred = ensemble_pred
    print(f"\nBest: Ensemble: {best_acc*100:.2f}%")

# Confusion Matrix
print("\n--- Confusion Matrix ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Classification Report
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

print("\n=== Project Complete ===")
print(f"Final Accuracy: {best_acc*100:.2f}%")

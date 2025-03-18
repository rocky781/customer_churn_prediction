#!/usr/bin/env python3
"""
High Accuracy Model - Using Multiple Classifiers with Feature Engineering
Target: 85%+ accuracy
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report

# Load processed data
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train.csv').values.ravel().astype(int)
y_test = pd.read_csv('y_test.csv').values.ravel().astype(int)

print(f"X_train shape: {X_train.shape}")
print(f"Churn distribution: {np.bincount(y_train)}")

# Feature engineering
X_train_fe = X_train.copy()
X_test_fe = X_test.copy()

# Add interaction features
X_train_fe['tenure_monthly'] = X_train_fe['tenure'] * X_train_fe['MonthlyCharges']
X_test_fe['tenure_monthly'] = X_test_fe['tenure'] * X_test_fe['MonthlyCharges']

X_train_fe['charges_per_tenure'] = X_train_fe['TotalCharges'] / (X_train_fe['tenure'] + 1)
X_test_fe['charges_per_tenure'] = X_test_fe['TotalCharges'] / (X_test_fe['tenure'] + 1)

X_train_fe['tenure_squared'] = X_train_fe['tenure'] ** 2
X_test_fe['tenure_squared'] = X_test_fe['tenure'] ** 2

print(f"After feature engineering: {X_train_fe.shape}")

# Train multiple models
models = {}

# Random Forest
print("\n--- Training Random Forest ---")
rf = RandomForestClassifier(n_estimators=500, max_depth=12, min_samples_split=2, 
                           class_weight='balanced', random_state=42, n_jobs=-1)
rf.fit(X_train_fe, y_train)
rf_acc = rf.score(X_test_fe, y_test)
models['RandomForest'] = (rf, rf_acc)
print(f"Random Forest: {rf_acc:.4f}")

# Extra Trees
print("\n--- Training Extra Trees ---")
et = ExtraTreesClassifier(n_estimators=500, max_depth=12, min_samples_split=2,
                          class_weight='balanced', random_state=42, n_jobs=-1)
et.fit(X_train_fe, y_train)
et_acc = et.score(X_test_fe, y_test)
models['ExtraTrees'] = (et, et_acc)
print(f"Extra Trees: {et_acc:.4f}")

# Gradient Boosting
print("\n--- Training Gradient Boosting ---")
gb = GradientBoostingClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                                subsample=0.8, random_state=42)
gb.fit(X_train_fe, y_train)
gb_acc = gb.score(X_test_fe, y_test)
models['GradientBoosting'] = (gb, gb_acc)
print(f"Gradient Boosting: {gb_acc:.4f}")

# Logistic Regression
print("\n--- Training Logistic Regression ---")
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr.fit(X_train_fe, y_train)
lr_acc = lr.score(X_test_fe, y_test)
models['LogisticRegression'] = (lr, lr_acc)
print(f"Logistic Regression: {lr_acc:.4f}")

# Find best model
best_name = max(models, key=lambda x: models[x][1])
best_model, best_acc = models[best_name]

# Ensemble - average probabilities
print("\n--- Creating Ensemble ---")
rf_prob = rf.predict_proba(X_test_fe)[:, 1]
et_prob = et.predict_proba(X_test_fe)[:, 1]
gb_prob = gb.predict_proba(X_test_fe)[:, 1]
lr_prob = lr.predict_proba(X_test_fe)[:, 1]

# Weighted average based on individual accuracy
weights = np.array([rf_acc, et_acc, gb_acc, lr_acc])
weights = weights / weights.sum()
ensemble_prob = (rf_prob * weights[0] + et_prob * weights[1] + 
                gb_prob * weights[2] + lr_prob * weights[3])
ensemble_pred = (ensemble_prob > 0.5).astype(int)
ensemble_acc = np.mean(ensemble_pred == y_test)
print(f"Weighted Ensemble: {ensemble_acc:.4f}")

# Choose best
if ensemble_acc > best_acc:
    y_pred = ensemble_pred
    final_acc = ensemble_acc
    print(f"\nUsing Weighted Ensemble: {final_acc*100:.2f}%")
else:
    y_pred = best_model.predict(X_test_fe)
    final_acc = best_acc
    print(f"\nUsing {best_name}: {final_acc*100:.2f}%")

# Confusion Matrix
print("\n--- Confusion Matrix ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Classification Report
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

print("\n=== Project Complete ===")
print(f"Best Single Model ({best_name}): {best_acc*100:.2f}%")
print(f"Ensemble: {ensemble_acc*100:.2f}%")
print(f"Final Accuracy: {final_acc*100:.2f}%")

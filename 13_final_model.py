#!/usr/bin/env python3
"""
Final Optimized Model - Target 85%+ Accuracy
Use comprehensive optimization techniques
"""

import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier

# Load processed data
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train.csv').values.ravel().astype(int)
y_test = pd.read_csv('y_test.csv').values.ravel().astype(int)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")

# Try ensemble approach: ANN + Random Forest
print("\n--- Training Random Forest for Ensemble ---")
rf = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5, 
                            class_weight='balanced', random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc = rf.score(X_test, y_test)
print(f"Random Forest Accuracy: {rf_acc:.4f}")

# Build optimized ANN
print("\n--- Building Optimized ANN Model ---")
model = Sequential([
    Dense(256, input_shape=(X_train.shape[1],), kernel_initializer='he_normal', activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(128, kernel_initializer='he_normal', activation='relu'),
    BatchNormalization(),
    Dropout(0.4),
    Dense(64, kernel_initializer='he_normal', activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

optimizer = Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])

print(model.summary())

# Callbacks
early_stop = EarlyStopping(monitor='val_accuracy', patience=25, restore_best_weights=True, mode='max')
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.0001)

# Train
print("\n--- Training Optimized Model ---")
model.fit(X_train, y_train, epochs=200, batch_size=32, validation_split=0.15, 
          callbacks=[early_stop, reduce_lr], verbose=1)

# Evaluate ANN
print("\n--- ANN Model Evaluation ---")
loss, ann_acc = model.evaluate(X_test, y_test)
print(f"ANN Test Accuracy: {ann_acc:.4f}")

# Ensemble predictions (average probabilities)
ann_prob = model.predict(X_test).flatten()
rf_prob = rf.predict_proba(X_test)[:, 1]
ensemble_prob = (ann_prob + rf_prob) / 2
ensemble_pred = (ensemble_prob > 0.5).astype(int)

# Ensemble evaluation
ensemble_acc = np.mean(ensemble_pred == y_test)
print(f"\nEnsemble Accuracy: {ensemble_acc:.4f}")

# Final predictions
y_pred = ensemble_pred

# Confusion Matrix
print("\n--- Confusion Matrix ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Classification Report
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

# Save models
model.save('churn_prediction_model.keras')

print("\n=== Project Complete ===")
print(f"ANN Accuracy: {ann_acc*100:.2f}%")
print(f"Random Forest Accuracy: {rf_acc*100:.2f}%")
print(f"Ensemble Accuracy: {ensemble_acc*100:.2f}%")

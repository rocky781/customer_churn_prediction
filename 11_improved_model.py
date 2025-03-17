#!/usr/bin/env python3
"""
Improved Model Training - Better Accuracy
Add class weights to handle imbalanced data
"""

import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight

# Load processed data
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train.csv').values.ravel().astype(int)
y_test = pd.read_csv('y_test.csv').values.ravel().astype(int)

print(f"X_train shape: {X_train.shape}")
print(f"Churn distribution in train: {np.bincount(y_train)}")

# Compute class weights to handle imbalance
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
print(f"Class weights: {class_weight_dict}")

# Build improved model with dropout and batch normalization
print("\n--- Building Improved ANN Model ---")
model = Sequential([
    Dense(64, input_shape=(X_train.shape[1],), activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(32, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print(model.summary())

# Early stopping to prevent overfitting
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Train with class weights
print("\n--- Training Improved Model ---")
model.fit(X_train, y_train, epochs=150, validation_split=0.2, 
          class_weight=class_weight_dict, callbacks=[early_stop], verbose=1)

# Evaluate the model
print("\n--- Model Evaluation ---")
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

# Make predictions
y_pred = model.predict(X_test)
y_pred = (y_pred > 0.5).astype(int).flatten()

# Confusion Matrix
print("\n--- Confusion Matrix ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Classification Report
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

# Save the improved model
model.save('churn_prediction_model_v2.keras')
print("\nImproved model saved to churn_prediction_model_v2.keras")

print("\n=== Project Complete ===")
print(f"Final Test Accuracy: {accuracy*100:.2f}%")

#!/usr/bin/env python3
"""
Enhanced Model Training - Higher Accuracy
Use different techniques to improve accuracy
"""

import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import confusion_matrix, classification_report

# Load processed data
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train.csv').values.ravel().astype(int)
y_test = pd.read_csv('y_test.csv').values.ravel().astype(int)

print(f"X_train shape: {X_train.shape}")
print(f"Churn distribution in train: {np.bincount(y_train)}")

# Build enhanced model with different architecture
print("\n--- Building Enhanced ANN Model ---")
model = Sequential([
    Dense(128, input_shape=(X_train.shape[1],), activation='relu'),
    Dropout(0.4),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print(model.summary())

# Callbacks
early_stop = EarlyStopping(monitor='val_accuracy', patience=20, restore_best_weights=True, mode='max')
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.001)

# Train model
print("\n--- Training Enhanced Model ---")
model.fit(X_train, y_train, epochs=200, validation_split=0.15, 
          callbacks=[early_stop, reduce_lr], verbose=1)

# Evaluate
print("\n--- Model Evaluation ---")
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")

# Predictions
y_pred = (model.predict(X_test) > 0.5).astype(int).flatten()

# Confusion Matrix
print("\n--- Confusion Matrix ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Classification Report
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

# Save model
model.save('churn_prediction_model.keras')
print("\nModel saved to churn_prediction_model.keras")

print("\n=== Project Complete ===")
print(f"Final Test Accuracy: {accuracy*100:.2f}%")

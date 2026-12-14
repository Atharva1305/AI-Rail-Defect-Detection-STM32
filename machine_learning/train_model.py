
# Atharva Rajendra Bhagwat
# Roll No. 04
# AI-Based Acoustic Wave Monitoring System
# Random Forest Model Training

import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

print("Loading experimental feature dataset...")

df = pd.read_csv("rail_vibration_features_2s.csv")

# Select numerical features
metadata = ["recording", "label", "start_seconds", "end_seconds"]
feature_columns = [c for c in df.columns if c not in metadata]

X = df[feature_columns]
y = df["label"]

print("\nDataset shape:", df.shape)
print("\nClass distribution:")
print(y.value_counts())

# Check data
if X.isnull().any().any():
    raise ValueError("Missing feature values detected!")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Invalid numerical feature detected!")

# Build Random Forest pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# Train using all available experimental windows
print("\nTraining Random Forest model...")
model.fit(X, y)

# Save model and feature configuration
joblib.dump(model, "rail_health_model.pkl")
joblib.dump(feature_columns, "model_features.pkl")

print("\nModel training completed!")
print("Saved: rail_health_model.pkl")
print("Saved: model_features.pkl")

print("\nTraining-set classification report:")
predictions = model.predict(X)
print(classification_report(y, predictions, zero_division=0))

print("\nTraining-set confusion matrix:")
print(confusion_matrix(y, predictions, labels=model.classes_))

print("\nClasses:", model.classes_)
print("Number of features:", len(feature_columns))

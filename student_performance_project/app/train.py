"""
train.py - Student Performance Model Training Pipeline

Trains a LinearRegression model on student_scores.csv and saves
the model artifact as model/model.pkl for deployment.
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

# Paths (relative for reproducibility)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "student_scores.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")


def train():
    print("=" * 50)
    print("Student Performance - Model Training")
    print("=" * 50)

    # 1. Load data
    df = pd.read_csv(DATA_PATH)
    print(f"\nDataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")

    # 2. Feature selection
    features = ["StudyHours", "PreviousScore", "SleepHours"]
    target = "FinalScore"

    X = df[features]
    y = df[target]

    print(f"\nFeatures: {features}")
    print(f"Target: {target}")
    print(f"\nFeature statistics:")
    print(X.describe().round(2))

    # 3. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

    # 4. Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    print(f"\nModel coefficients:")
    for feat, coef in zip(features, model.coef_):
        print(f"  {feat}: {coef:.4f}")
    print(f"  Intercept: {model.intercept_:.4f}")

    # 5. Evaluate
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\nTest Metrics:")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  R2:   {r2:.4f}")

    # 6. Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")
    print("Training complete!")

    return model


if __name__ == "__main__":
    train()

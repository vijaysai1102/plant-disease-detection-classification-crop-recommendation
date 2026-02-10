"""
Train crop recommendation model from soil and weather features.
Uses Kaggle Crop Recommendation dataset: N, P, K, temperature, humidity, pH, rainfall -> crop.
Saves sklearn pipeline and label encoder to models/.
"""
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, f1_score, accuracy_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import (
    DATA_DIR,
    MODELS_DIR,
    CROP_RECOMMENDATION_CSV,
    CROP_RECOMMENDATION_MODEL_PATH,
    CROP_LABEL_ENCODER_PATH,
    RANDOM_STATE,
)

# Expected columns (Kaggle crop recommendation dataset)
FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COL = "label"  # some versions use "label", others "crop"

def main():
    print("Crop Recommendation Model Training")
    print("=" * 60)

    # Find CSV
    csv_path = CROP_RECOMMENDATION_CSV
    alt_paths = [
        DATA_DIR / "crop_recommendation" / "Crop_recommendation.csv",
        DATA_DIR / "crop_recommendation" / "Crop Recommendation.csv",
        DATA_DIR / "Crop_recommendation.csv",
    ]
    for p in [csv_path] + alt_paths:
        if p.exists():
            csv_path = p
            break
    else:
        print("ERROR: Crop recommendation CSV not found. Run scripts/download_datasets.py")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    # Normalize column names (strip, lower, replace spaces)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    # Map common Kaggle column names to our FEATURE_COLS / TARGET_COL
    col_map = {
        "nitrogen": "N", "phosphorus": "P", "potassium": "K",
        "n": "N", "p": "P", "k": "K",
        "ph_value": "ph", "rainfall": "rainfall", "crop": "label",
    }
    for old, new in col_map.items():
        if old in df.columns and new not in df.columns:
            df[new] = df[old]
    if "ph" not in df.columns and "ph_value" in df.columns:
        df["ph"] = df["ph_value"]
    if "label" not in df.columns and "crop" in df.columns:
        df["label"] = df["crop"]

    needed = [c for c in FEATURE_COLS if c in df.columns]
    if len(needed) < len(FEATURE_COLS):
        missing = set(FEATURE_COLS) - set(df.columns)
        print("Missing columns:", missing)
        print("Available:", list(df.columns))
        sys.exit(1)
    if TARGET_COL not in df.columns:
        print("Target column 'label' or 'crop' not found. Available:", list(df.columns))
        sys.exit(1)

    X = df[FEATURE_COLS].copy()
    y_raw = df[TARGET_COL].astype(str).str.strip()
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test F1 (weighted): {f1:.4f}")
    print("\nClassification report (sample):")
    print(classification_report(y_test, y_pred, target_names=le.classes_, digits=3, zero_division=0))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, CROP_RECOMMENDATION_MODEL_PATH)
    joblib.dump({"encoder": le, "feature_columns": FEATURE_COLS}, CROP_LABEL_ENCODER_PATH)
    print("\nSaved model to", CROP_RECOMMENDATION_MODEL_PATH)
    print("Saved encoder to", CROP_LABEL_ENCODER_PATH)

if __name__ == "__main__":
    main()

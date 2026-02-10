"""Configuration for Plant Disease Detection and Crop Recommendation System."""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
UPLOAD_DIR = BASE_DIR / "uploads"

# Dataset paths (after download)
PLANTVILLAGE_DIR = DATA_DIR / "plantvillage-dataset" / "color"  # or "PlantVillage" depending on Kaggle version
CROP_RECOMMENDATION_CSV = DATA_DIR / "crop_recommendation" / "Crop_recommendation.csv"

# Model paths
DISEASE_MODEL_PATH = MODELS_DIR / "disease_classifier.keras"
CROP_RECOMMENDATION_MODEL_PATH = MODELS_DIR / "crop_recommender.joblib"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
CROP_LABEL_ENCODER_PATH = MODELS_DIR / "crop_label_encoder.joblib"

# Image settings for CNN
IMG_SIZE = (224, 224)
IMG_SHAPE = (*IMG_SIZE, 3)
BATCH_SIZE = 32
EPOCHS = 20
VALIDATION_SPLIT = 0.2
RANDOM_STATE = 42

# Create directories
for d in (DATA_DIR, MODELS_DIR, UPLOAD_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Allowed upload extensions
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[-1].lower() in ALLOWED_EXTENSIONS

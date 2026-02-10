"""
Inference for disease classification (CNN) and crop recommendation (sklearn).
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

# Project root
ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from config import (
    IMG_SIZE,
    DISEASE_MODEL_PATH,
    CLASS_NAMES_PATH,
    CROP_RECOMMENDATION_MODEL_PATH,
    CROP_LABEL_ENCODER_PATH,
    ALLOWED_EXTENSIONS,
)

_disease_model = None
_class_names = None
_crop_model = None
_crop_encoder = None
_feature_columns = None
_disease_model_error = None
_tf = None


def _parse_class_name(name: str) -> tuple[str, str]:
    """Parse 'Crop___Disease' into (crop, disease)."""
    if "___" in name:
        crop, disease = name.split("___", 1)
        return crop.strip(), disease.strip()
    return name, "Unknown"


def load_disease_model():
    global _disease_model, _class_names, _disease_model_error, _tf
    if _disease_model is not None:
        return _disease_model, _class_names
    if not DISEASE_MODEL_PATH.exists():
        _disease_model_error = "Disease model file not found. Train the disease model first."
        return None, None
    try:
        import tensorflow as tf
        _tf = tf
    except Exception as e:
        _disease_model_error = f"TensorFlow import failed: {e.__class__.__name__}: {e}"
        return None, None
    try:
        _disease_model = tf.keras.models.load_model(DISEASE_MODEL_PATH)
    except Exception as e:
        _disease_model_error = f"Disease model load failed: {e.__class__.__name__}: {e}"
        return None, None
    _class_names = []
    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH) as f:
            _class_names = json.load(f)
    _disease_model_error = None
    return _disease_model, _class_names


def get_disease_model_error() -> str | None:
    """Return last disease model loading/runtime error."""
    return _disease_model_error


def load_crop_model():
    global _crop_model, _crop_encoder, _feature_columns
    if _crop_model is not None:
        return _crop_model, _crop_encoder, _feature_columns
    if not CROP_RECOMMENDATION_MODEL_PATH.exists():
        return None, None, None
    import joblib
    _crop_model = joblib.load(CROP_RECOMMENDATION_MODEL_PATH)
    data = joblib.load(CROP_LABEL_ENCODER_PATH)
    _crop_encoder = data["encoder"]
    _feature_columns = data.get("feature_columns", ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"])
    return _crop_model, _crop_encoder, _feature_columns


def predict_disease(image_path: str | Path, top_k: int = 5) -> dict | None:
    """Run CNN on a leaf image. Returns dict with class, crop, disease, confidence, top_k."""
    model, class_names = load_disease_model()
    if model is None or not class_names:
        return None
    path = Path(image_path)
    if not path.exists() or path.suffix.lower().lstrip(".") not in ALLOWED_EXTENSIONS:
        return None
    global _tf, _disease_model_error
    if _tf is None:
        try:
            import tensorflow as tf  # type: ignore
            _tf = tf
        except Exception as e:
            _disease_model_error = f"TensorFlow import failed during prediction: {e.__class__.__name__}: {e}"
            return None
    tf = _tf
    img = tf.io.read_file(str(path))
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    img = tf.expand_dims(img, 0)
    logits = model.predict(img, verbose=0)[0]
    prob = np.array(logits)
    top_indices = np.argsort(prob)[::-1][:top_k]
    top_k_list = [
        {
            "class": class_names[i],
            "crop": _parse_class_name(class_names[i])[0],
            "disease": _parse_class_name(class_names[i])[1],
            "confidence": float(prob[i]),
        }
        for i in top_indices
    ]
    best = top_k_list[0]
    return {
        "class": best["class"],
        "crop": best["crop"],
        "disease": best["disease"],
        "confidence": best["confidence"],
        "top_k": top_k_list,
    }


def recommend_crop(N: float, P: float, K: float, temperature: float, humidity: float, ph: float, rainfall: float) -> dict | None:
    """Recommend crop from soil and weather. All units as in Kaggle dataset."""
    model, encoder, cols = load_crop_model()
    if model is None or encoder is None:
        return None
    feature_cols = cols or ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    row = {
        "N": float(N),
        "P": float(P),
        "K": float(K),
        "temperature": float(temperature),
        "humidity": float(humidity),
        "ph": float(ph),
        "rainfall": float(rainfall),
    }
    X_df = pd.DataFrame([[row[c] for c in feature_cols]], columns=feature_cols)
    pred = model.predict(X_df)[0]
    proba = model.predict_proba(X_df)[0]
    crop_name = encoder.inverse_transform([pred])[0]
    idx = np.argsort(proba)[::-1]
    alternatives = [
        {"crop": encoder.classes_[i], "score": float(proba[i])}
        for i in idx[:5]
    ]
    return {
        "recommended_crop": crop_name,
        "alternatives": alternatives,
    }

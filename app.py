"""
Plant Disease Detection, Crop Classification and Crop Recommendation System.
Web app: upload leaf image for disease/crop prediction; form for crop recommendation.
"""
import os
from pathlib import Path
from flask import Flask, request, render_template, jsonify, redirect, url_for
from werkzeug.utils import secure_filename

from config import UPLOAD_DIR, MODELS_DIR, allowed_file
from inference import predict_disease, recommend_crop, get_disease_model_error

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-change-in-production")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/disease", methods=["GET", "POST"])
def disease():
    if request.method == "GET":
        return render_template("disease.html")
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    f = request.files["file"]
    if not f or f.filename == "":
        return jsonify({"error": "No selected file"}), 400
    if not allowed_file(f.filename):
        return jsonify({"error": "Allowed types: png, jpg, jpeg"}), 400
    filename = secure_filename(f.filename)
    filepath = Path(app.config["UPLOAD_FOLDER"]) / filename
    f.save(str(filepath))
    try:
        try:
            result = predict_disease(filepath)
        except Exception as e:
            return jsonify({"error": f"Disease prediction crashed: {e.__class__.__name__}: {e}"}), 500
        if result is None:
            details = get_disease_model_error()
            if details:
                return jsonify({"error": f"Disease prediction unavailable: {details}"}), 503
            return jsonify({"error": "Model not loaded. Train the disease model first (see README)."}), 503
        return jsonify(result)
    finally:
        try:
            filepath.unlink(missing_ok=True)
        except Exception:
            pass


@app.route("/recommend", methods=["GET", "POST"])
def recommend():
    if request.method == "GET":
        return render_template("recommend.html")
    data = request.get_json() or {}
    try:
        N = float(data.get("N", 0))
        P = float(data.get("P", 0))
        K = float(data.get("K", 0))
        temperature = float(data.get("temperature", 0))
        humidity = float(data.get("humidity", 0))
        ph = float(data.get("ph", 7))
        rainfall = float(data.get("rainfall", 0))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid numeric inputs"}), 400
    result = recommend_crop(N, P, K, temperature, humidity, ph, rainfall)
    if result is None:
        return jsonify({"error": "Crop recommendation model not loaded. Train it first (see README)."}), 503
    return jsonify(result)


@app.route("/api/health")
def health():
    disease_ok = (MODELS_DIR / "disease_classifier.keras").exists() if MODELS_DIR.exists() else False
    crop_ok = (MODELS_DIR / "crop_recommender.joblib").exists() if MODELS_DIR.exists() else False
    disease_error = get_disease_model_error()
    return jsonify({
        "status": "ok",
        "disease_model_loaded": disease_ok,
        "crop_model_loaded": crop_ok,
        "disease_model_error": disease_error,
    })


if __name__ == "__main__":
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    app.run(debug=True, host="0.0.0.0", port=5000)

# Plant Disease Detection, Crop Classification and Crop Recommendation System

Web-based plant phenotyping platform that uses **CNN-based image analysis** for automated disease detection and crop classification from leaf images, and a **crop recommendation** engine based on soil nutrients and weather.

## Features

- **Disease detection & crop classification**: Upload a leaf image; get crop type and disease (or healthy) with confidence. Trained on **PlantVillage** (38 classes, 50k+ images).
- **Crop recommendation**: Enter N, P, K, temperature, humidity, pH, and rainfall; get a recommended crop and alternatives. Trained on the **Crop Recommendation** dataset from Kaggle.

## Datasets (Kaggle)

1. **PlantVillage** — [PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)  
   - Leaf images, 38 classes (14 crops, 26 diseases/healthy).  
   - Alternative: [Plant Village Dataset (Updated)](https://www.kaggle.com/datasets/tushar5harma/plant-village-dataset-updated) — download and extract so that class-named folders (e.g. `Tomato___Bacterial_spot`) lie under `data/plantvillage-dataset/`.

2. **Crop recommendation** — [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)  
   - Columns: N, P, K, temperature, humidity, pH, rainfall → crop label.  
   - Place `Crop_recommendation.csv` in one of these supported locations:  
     - `data/crop_recommendation/Crop_recommendation.csv`  
     - `data/crop_recommendation/Crop Recommendation.csv`  
     - `data/Crop_recommendation.csv`

## Setup

### 1. Clone / open project and create environment

```bash
cd "Plant Disease Detection and Crop Recommendation System"
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### 2. Download datasets

**Option A — Kaggle API**  
Put your `kaggle.json` in `~/.kaggle/` (or set `KAGGLE_USERNAME` and `KAGGLE_KEY`), then:

```bash
python scripts/download_datasets.py
```

**Option B — Manual**  
- Download the two datasets from the Kaggle links above.  
- Extract PlantVillage so that either `data/plantvillage-dataset/` **or** `data/plantvillage dataset/` contains a folder (e.g. `color` or `PlantVillage`) whose subfolders are class names (e.g. `Tomato___Bacterial_spot`) with `.jpg`/`.png` inside.  
- Place the crop recommendation CSV in any supported path listed above.

### 3. Train models

```bash
# Train crop recommendation model (quick)
python scripts/train_crop_recommendation.py

# Train CNN for disease + crop (GPU recommended)
# Full: 20 epochs on all data (~30–60+ min with GPU, hours on CPU)
python scripts/train_disease_model.py

# Quick: 5 epochs on 15% data (~20 min on CPU) — good for testing
python scripts/train_disease_model.py --quick
```

Trained artifacts are saved under `models/`:
- `disease_classifier.keras` — CNN model  
- `class_names.json` — class list  
- `crop_recommender.joblib` — crop recommendation model  
- `crop_label_encoder.joblib` — label encoder and feature names  

### 4. Run the web app

```bash
python app.py
```

Open **http://127.0.0.1:5000**.  
- **Disease Detection**: upload a leaf image.  
- **Crop Recommendation**: submit N, P, K, temperature, humidity, pH, rainfall.

## Troubleshooting

- If disease upload returns `503` with a message like "Model not loaded", the UI upload is fine; the disease model is not saved yet.  
- Complete training (`python scripts/train_disease_model.py --quick` or full training), then ensure these files exist:
  - `models/disease_classifier.keras`
  - `models/class_names.json`
- Restart the app after training:
  - `python app.py`

## Project layout

```
├── app.py                 # Flask app
├── config.py             # Paths and settings
├── inference.py          # Load models and run predictions
├── requirements.txt
├── README.md
├── data/                 # Datasets (after download)
│   ├── plantvillage-dataset/
│   └── crop_recommendation/
├── models/               # Saved models (after training)
├── scripts/
│   ├── download_datasets.py
│   ├── train_disease_model.py
│   └── train_crop_recommendation.py
├── static/
│   └── style.css
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── disease.html
│   └── recommend.html
└── uploads/               # Temporary uploads (auto-cleaned)
```

## Model summary

- **Disease / crop**: Transfer learning with **MobileNetV2** (ImageNet), fine-tuned on PlantVillage. Target: high accuracy and F1 (~95–97% and ~94% F1 with sufficient data and tuning).
- **Crop recommendation**: **Random Forest** on N, P, K, temperature, humidity, pH, rainfall.

## Notes

- For best CNN accuracy, use a GPU and ensure the full PlantVillage dataset is present.  
- You can tune `EPOCHS`, `BATCH_SIZE`, and augmentation in `config.py` and `scripts/train_disease_model.py`.  
- Crop recommendation expects units as in the Kaggle dataset (e.g. N/P/K in kg/ha, temperature in °C, rainfall in mm).

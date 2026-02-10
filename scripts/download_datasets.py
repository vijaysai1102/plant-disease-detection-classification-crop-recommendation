"""
Download datasets from Kaggle for Plant Disease Detection and Crop Recommendation.
Requires Kaggle API: place kaggle.json in ~/.kaggle/ (or set KAGGLE_USERNAME, KAGGLE_KEY).
"""
import os
import shutil
import zipfile
from pathlib import Path

# Add project root
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_DIR

def run_kaggle_download(dataset: str, path: str) -> bool:
    """Download a dataset using Kaggle API."""
    try:
        import kaggle
        kaggle.api.dataset_download_files(dataset, path=path, unzip=True)
        return True
    except Exception as e:
        print(f"Kaggle API error: {e}")
        return False

def main():
    print("Plant Disease Detection & Crop Recommendation - Dataset Download")
    print("=" * 60)

    # 1) PlantVillage - leaf images, 38 classes, 54k+ images
    # Multiple versions exist; we use a widely used one with 'color' folder
    pv_dir = DATA_DIR / "plantvillage-dataset"
    pv_dir.mkdir(parents=True, exist_ok=True)
    if not (pv_dir / "color").exists() and not any(pv_dir.iterdir()):
        print("\n[1/2] Downloading PlantVillage dataset (leaf images, 38 classes)...")
        ok = run_kaggle_download("abdallahalidev/plantvillage-dataset", str(pv_dir))
        if ok:
            # Some versions have root as 'PlantVillage' or 'color' inside zip
            for name in ("color", "PlantVillage", "plantvillage-dataset"):
                sub = pv_dir / name
                if sub.exists():
                    print(f"  Found data in: {sub}")
                    break
        else:
            print("  Fallback: use 'Plant Village Dataset (Updated)' from Kaggle:")
            print("  https://www.kaggle.com/datasets/tushar5harma/plant-village-dataset-updated")
            print("  Download and extract into:", pv_dir)
    else:
        print("\n[1/2] PlantVillage data already present at", pv_dir)

    # 2) Crop recommendation - N, P, K, temp, humidity, pH, rainfall -> crop
    cr_dir = DATA_DIR / "crop_recommendation"
    cr_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cr_dir / "Crop_recommendation.csv"
    if not csv_path.exists():
        print("\n[2/2] Downloading Crop Recommendation dataset...")
        ok = run_kaggle_download("atharvaingle/crop-recommendation-dataset", str(cr_dir))
        if not ok:
            print("  Fallback: download from Kaggle and place Crop_recommendation.csv in:", cr_dir)
            print("  https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset")
    else:
        print("\n[2/2] Crop recommendation CSV already present at", csv_path)

    print("\nDone. Next: run training scripts (see README).")

if __name__ == "__main__":
    main()

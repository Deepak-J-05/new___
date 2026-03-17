"""
Step 1: Kaggle Setup & Dataset Download
Run this script after placing your kaggle.json credentials file.

Dataset used: "Sentinel-2 Forest Change Detection" by Kaggle user `brsdincer`
Kaggle URL: https://www.kaggle.com/datasets/brsdincer/sentinel2-forest-change-detection
"""

import subprocess
import sys
import os

def install_kaggle():
    subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle", "tensorflow"])

def download_dataset():
    # Create data directory
    os.makedirs("data/kaggle", exist_ok=True)
    
    print("\n--- Downloading Kaggle Dataset ---")
    print("Dataset: Sentinel-2 Forest Change Detection")
    print("Source: https://www.kaggle.com/datasets/brsdincer/sentinel2-forest-change-detection\n")
    
    # This calls the Kaggle API CLI
    subprocess.run([
        sys.executable, "-m", "kaggle", "datasets", "download",
        "-d", "brsdincer/sentinel2-forest-change-detection",
        "--unzip",
        "-p", "data/kaggle"
    ], check=True)
    
    print("\nDataset downloaded to data/kaggle/")

if __name__ == "__main__":
    install_kaggle()
    download_dataset()

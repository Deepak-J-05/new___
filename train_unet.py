"""
Local training script using Scikit-learn Random Forest Pixel Classifier.
Works on ANY machine without needing PyTorch or TensorFlow.

Usage:  python train_unet.py
Output: models/rf_model.pkl           - Trained model
        data/predictions/             - Prediction output images
"""

import os
import sys
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, jaccard_score

# Force UTF-8 output to avoid UnicodeEncodeError on Windows
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

IMG_SIZE   = 128
DATA_DIR   = "data/kaggle"
PRED_DIR   = "data/predictions"
MODEL_PATH = "models/rf_model.pkl"

os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs("models", exist_ok=True)

# ─── Feature Extraction ─────────────────────────────────────────────
def extract_pixel_features(past_bgr, present_bgr):
    """13 features per pixel: RGB past+present, abs diff, NDVI x2, Sobel texture x2"""
    past = past_bgr.astype(np.float32) / 255.0
    pres = present_bgr.astype(np.float32) / 255.0
    diff = np.abs(past - pres)

    def ndvi(img):
        g, r = img[:, :, 1], img[:, :, 2]
        return ((g - r) / (g + r + 1e-5))[..., np.newaxis]

    def texture(img):
        gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return (np.sqrt(sx**2 + sy**2) / 255.0)[..., np.newaxis]

    stacked = np.concatenate([past, pres, diff, ndvi(past), ndvi(pres), texture(past), texture(pres)], axis=-1)
    H, W, C = stacked.shape
    return stacked.reshape(H * W, C)

# ─── Data Loader ─────────────────────────────────────────────────────
def load_all_data(data_dir, limit=200):
    X_all, Y_all, raw_data = [], [], []

    before_dir = os.path.join(data_dir, "IMAGES", "BEFORE")
    after_dir  = os.path.join(data_dir, "IMAGES", "AFTER")
    mask_dir   = os.path.join(data_dir, "MASKS")

    pairs = []
    if os.path.exists(before_dir):
        for fname in sorted(os.listdir(before_dir))[:limit]:
            pairs.append((
                os.path.join(before_dir, fname),
                os.path.join(after_dir, fname),
                os.path.join(mask_dir, fname)
            ))

    if not pairs:
        print("WARNING: Kaggle data not found. Using synthetic images.\n")
        for i in range(10):
            past_p    = f"data/past_{i}.png"
            present_p = f"data/present_{i}.png"
            mask_p    = f"data/mask_{i}.png"
            if os.path.exists(past_p):
                pairs.append((past_p, present_p, mask_p))

    for past_p, present_p, mask_p in pairs:
        past_img    = cv2.resize(cv2.imread(past_p),    (IMG_SIZE, IMG_SIZE))
        present_img = cv2.resize(cv2.imread(present_p), (IMG_SIZE, IMG_SIZE))
        if past_img is None or present_img is None:
            continue

        if os.path.exists(mask_p):
            mask = cv2.resize(cv2.imread(mask_p, 0), (IMG_SIZE, IMG_SIZE))
        else:
            diff = np.abs(past_img.astype(np.float32) - present_img.astype(np.float32))
            mask = ((diff.mean(axis=-1)) > 25).astype(np.uint8) * 255

        X_all.append(extract_pixel_features(past_img, present_img))
        Y_all.append((mask.flatten() > 127).astype(int))
        raw_data.append((past_img, present_img, mask))

    return np.vstack(X_all), np.hstack(Y_all), raw_data

# ─── Training ────────────────────────────────────────────────────────
def train_model(X, Y):
    print("Training Random Forest Change Detector...")
    print(f"  Samples: {len(X):,}  |  Change pixels: {Y.sum():,} ({100*Y.mean():.1f}%)")
    model = RandomForestClassifier(
        n_estimators=150, max_depth=12, min_samples_leaf=5,
        class_weight="balanced", n_jobs=-1, random_state=42, verbose=0
    )
    model.fit(X, Y)
    print("Training complete.")
    return model

# ─── Visualize Output ────────────────────────────────────────────────
def save_prediction_figure(past, present, true_mask, pred_mask, idx):
    # Red overlay on present image for predicted changes
    overlay = cv2.cvtColor(present.copy(), cv2.COLOR_BGR2RGB)
    overlay[pred_mask > 0.5, 0] = np.clip(
        overlay[pred_mask > 0.5, 0].astype(int) + 180, 0, 255
    )

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle(f"Sample #{idx+1} - Forest Change Detection Output", fontsize=13, fontweight='bold')
    imgs   = [cv2.cvtColor(past, cv2.COLOR_BGR2RGB), cv2.cvtColor(present, cv2.COLOR_BGR2RGB), true_mask, overlay]
    titles = ["Past (Reference)", "Present", "Ground Truth Mask", "Model Prediction (Overlay)"]
    cmaps  = [None, None, "Reds", None]

    for ax, img, title, cmap in zip(axes, imgs, titles, cmaps):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    out = os.path.join(PRED_DIR, f"prediction_{idx+1}.png")
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved -> {out}")

# ─── Main ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Forest Change Detection - RF Pixel Classifier")
    print("=" * 55)

    X, Y, raw_data = load_all_data(DATA_DIR)
    if len(X) == 0:
        print("No data found. Run: python utils/data_gen.py")
        exit(1)

    # Train/val split by image
    n_imgs   = len(raw_data)
    n_train  = max(1, int(n_imgs * 0.8))
    pix      = IMG_SIZE * IMG_SIZE
    X_tr, Y_tr = X[:n_train * pix], Y[:n_train * pix]
    X_val, Y_val = X[n_train * pix:], Y[n_train * pix:]

    model = train_model(X_tr, Y_tr)

    if len(X_val) > 0:
        Y_pred_val = model.predict(X_val)
        iou = jaccard_score(Y_val, Y_pred_val, zero_division=0)
        print(f"\nValidation IoU (Jaccard Score): {iou:.4f}")
        print(classification_report(Y_val, Y_pred_val, target_names=["No Change", "Change"]))

    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    print(f"\nModel saved -> {MODEL_PATH}")

    print("\nGenerating prediction images...")
    for i, (past, present, true_mask) in enumerate(raw_data):
        feats     = extract_pixel_features(past, present)
        pred_flat = model.predict(feats)
        pred_mask = pred_flat.reshape(IMG_SIZE, IMG_SIZE).astype(np.float32)
        save_prediction_figure(past, present, true_mask, pred_mask, i)

    print(f"\nDone! Check data/predictions/ for output images.")

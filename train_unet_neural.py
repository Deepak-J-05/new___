"""
Neural U-Net training script using PyTorch.
Run this INSIDE the uv virtual environment:

    .venv\Scripts\python.exe train_unet_neural.py

Output:
    models/unet_neural.pth        - Trained model weights
    data/predictions/             - Output prediction images
"""

import os, sys
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ─── Config ─────────────────────────────────────────────────────────
IMG_SIZE   = 128
BATCH_SIZE = 4
EPOCHS     = 30
LR         = 1e-3
DATA_DIR   = "data/kaggle"
PRED_DIR   = "data/predictions"
MODEL_PATH = "models/unet_neural.pth"
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs("models", exist_ok=True)
print(f"Using device: {DEVICE}")

# ─── Dataset ─────────────────────────────────────────────────────────
class ChangeDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        past_p, present_p, mask_p = self.pairs[idx]
        past    = cv2.resize(cv2.imread(past_p),    (IMG_SIZE, IMG_SIZE)) / 255.0
        present = cv2.resize(cv2.imread(present_p), (IMG_SIZE, IMG_SIZE)) / 255.0

        if os.path.exists(mask_p):
            mask = cv2.resize(cv2.imread(mask_p, 0), (IMG_SIZE, IMG_SIZE))
        else:
            diff = np.abs(past - present)
            mask = ((diff.mean(axis=-1)) > 0.1).astype(np.uint8) * 255

        # Stack past + present -> 6 channel input
        x = np.concatenate([past, present], axis=-1).transpose(2, 0, 1)  # (6, H, W)
        y = (mask > 127).astype(np.float32)[np.newaxis]                  # (1, H, W)

        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def get_pairs(data_dir, limit=None):
    pairs = []
    
    # LEVIR-CD Kaggle structure
    base_dir = os.path.join(data_dir, "LEVIR CD", "train")
    if not os.path.exists(base_dir):
        print("WARNING: LEVIR-CD data not found - using synthetic images.")
        for i in range(10):
            p, q, m = f"data/past_{i}.png", f"data/present_{i}.png", f"data/mask_{i}.png"
            if os.path.exists(p):
                pairs.append((p, q, m))
        return pairs

    before_dir = os.path.join(base_dir, "A")
    after_dir  = os.path.join(base_dir, "B")
    mask_dir   = os.path.join(base_dir, "label")

    files = sorted(os.listdir(before_dir))
    if limit:
        files = files[:limit]

    for fname in files:
        # Some masks in LEVIR-CD have different extensions or exact names, but usually .png
        mask_name = fname
        pairs.append((
            os.path.join(before_dir, fname),
            os.path.join(after_dir,  fname),
            os.path.join(mask_dir,   mask_name)
        ))
    return pairs


# ─── U-Net Architecture ──────────────────────────────────────────────
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)

class UNet(nn.Module):
    def __init__(self, in_channels=6, out_channels=1):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 16)
        self.enc2 = DoubleConv(16, 32)
        self.enc3 = DoubleConv(32, 64)
        self.bottleneck = DoubleConv(64, 128)
        self.up3  = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec3 = DoubleConv(128, 64)
        self.up2  = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = DoubleConv(64, 32)
        self.up1  = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = DoubleConv(32, 16)
        self.out  = nn.Conv2d(16, out_channels, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b  = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.out(d1))

# ─── Losses ──────────────────────────────────────────────────────────
def dice_loss(pred, target, smooth=1e-5):
    pred_f   = pred.view(-1)
    target_f = target.view(-1)
    inter    = (pred_f * target_f).sum()
    return 1 - (2 * inter + smooth) / (pred_f.sum() + target_f.sum() + smooth)

def combined_loss(pred, target):
    return dice_loss(pred, target) + F.binary_cross_entropy(pred, target)

# ─── Visualization ───────────────────────────────────────────────────
def save_prediction_figure(past_t, present_t, true_mask_t, pred_t, idx):
    past  = (past_t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    pres  = (present_t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    gt    = true_mask_t.squeeze().numpy()
    pred  = pred_t.squeeze().numpy()

    overlay = pres.copy()
    overlay[pred > 0.5, 0] = np.clip(overlay[pred > 0.5, 0].astype(int) + 150, 0, 255)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle(f"Sample #{idx+1} - U-Net Change Detection", fontsize=13, fontweight='bold')
    for ax, img, title, cmap in zip(
        axes,
        [cv2.cvtColor(past, cv2.COLOR_BGR2RGB), cv2.cvtColor(pres, cv2.COLOR_BGR2RGB), gt, overlay],
        ["Past (Reference)", "Present", "Ground Truth", "U-Net Prediction"],
        [None, None, "Reds", None]
    ):
        ax.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
        ax.set_title(title, fontsize=10); ax.axis("off")

    plt.tight_layout()
    out = os.path.join(PRED_DIR, f"unet_prediction_{idx+1}.png")
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved -> {out}")

# ─── Main ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Forest Change Detection - Neural U-Net (PyTorch)")
    print("=" * 55)

    pairs = get_pairs(DATA_DIR, limit=200)
    if not pairs:
        print("No data found. Run: python utils/data_gen.py")
        sys.exit(1)

    split    = max(1, int(len(pairs) * 0.8))
    tr_pairs = pairs[:split]
    val_pairs = pairs[split:]

    train_ds = ChangeDataset(tr_pairs)
    val_ds   = ChangeDataset(val_pairs) if val_pairs else None
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl   = DataLoader(val_ds, batch_size=BATCH_SIZE) if val_ds else None

    print(f"Train: {len(train_ds)} | Val: {len(val_ds) if val_ds else 0}")

    model = UNet(in_channels=6, out_channels=1).to(DEVICE)
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, patience=3, factor=0.5)

    train_losses, val_losses = [], []
    best_loss = float('inf')

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        ep_loss = 0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x)
            loss = combined_loss(pred, y)
            optim.zero_grad(); loss.backward(); optim.step()
            ep_loss += loss.item()
        ep_loss /= len(train_dl)
        train_losses.append(ep_loss)

        # Validate
        val_loss_str = ""
        if val_dl:
            model.eval()
            vl = 0
            with torch.no_grad():
                for x, y in val_dl:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    vl += combined_loss(model(x), y).item()
            vl /= len(val_dl)
            val_losses.append(vl)
            sched.step(vl)
            val_loss_str = f"  Val: {vl:.4f}"
            if vl < best_loss:
                best_loss = vl
                torch.save(model.state_dict(), MODEL_PATH)

        print(f"Epoch {epoch:02d}/{EPOCHS}  Train: {ep_loss:.4f}{val_loss_str}")

    # Save model even if no val set
    if not val_dl:
        torch.save(model.state_dict(), MODEL_PATH)

    print(f"\nModel saved -> {MODEL_PATH}")

    # Training curves
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train Loss")
    if val_losses: plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training Curves"); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PRED_DIR, "unet_training_curves.png"), dpi=120)
    print(f"Training curves saved -> {PRED_DIR}/unet_training_curves.png")

    # Predict + visualize
    print("\nGenerating prediction images...")
    model.eval()
    all_ds = ChangeDataset(pairs[:5])
    with torch.no_grad():
        for i, (x, y) in enumerate(all_ds):
            pred = model(x.unsqueeze(0).to(DEVICE)).cpu().squeeze(0)
            save_prediction_figure(x[:3], x[3:], y, pred, i)

    print(f"\nDone! Check {PRED_DIR}/ for output images.")

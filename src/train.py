import os
import sys
import time
import json
import random
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler  # modern AMP

import platform
IS_WINDOWS = platform.system().lower().startswith("win")

# Make project modules importable when running as a script
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Guards
from src.utils.testset_guard import read_list as read_split_list, verify_test_hash, assert_no_overlap

# Data / model / losses / metrics
from src.data import LiverDataset
from src.models.unet import UNet
from src.losses import DiceBCELoss
from src.metrics import evaluate_batch

# Optional Albumentations
try:
    import albumentations as A
except Exception:
    A = None


# -----------------------------
# Repro (determinism-ish)
# -----------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For performance in conv nets we keep cudnn benchmark True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


# -----------------------------
# Transforms
# -----------------------------
def get_transforms(split: str):
    if A is None:
        return None
    if split == "train":
        return A.Compose([
            A.HorizontalFlip(p=0.5),

            # Kevyt ja nopea geometria (vain tuetut argit)
            A.Affine(
                scale=(0.98, 1.02),
                translate_percent=(-0.02, 0.02),
                rotate=(-8, 8),
                p=0.5,
            ),

            # Fotometriikka: nopeat ja vakaat
            A.RandomBrightnessContrast(brightness_limit=0.10, contrast_limit=0.10, p=0.30),
            A.GaussianBlur(blur_limit=(3, 5), p=0.20),         # korvaa GaussNoise → ei hitaita kutsuja
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.15),

            # Voi ottaa pois jos haluat maksimaalisen vakauden
            A.GridDistortion(num_steps=4, distort_limit=0.02, p=0.10),
        ])
    else:
        return None


# -----------------------------
# Data loaders
# -----------------------------
def make_loader(split_file: str, batch_size: int, shuffle: bool, transform=None, num_workers: int = None):
    if num_workers is None:
        num_workers = 0 if IS_WINDOWS else 2  # Windows: ei prosessointia -> ei spawn/KeyboardInterrupt
    ds = LiverDataset("data/Images", "data/Labels", split_file,
                      size=(512, 512), strict=True, transform=transform)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True)


# -----------------------------
# Train / Validate
# -----------------------------
def save_checkpoint(model: nn.Module, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"[CKPT] Saved: {path}")


def train_one_epoch(model, loader, optimizer, scaler, loss_fn, device) -> float:
    model.train()
    total_loss = 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits = model(images)
            loss = loss_fn(logits, masks)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, loss_fn, device, thr: float = 0.5) -> Tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    ious, pas = [], []
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        loss = loss_fn(logits, masks)
        total_loss += loss.item() * images.size(0)
        miou, mpa = evaluate_batch(logits, masks, thr=thr)
        ious.append(miou.item()); pas.append(mpa.item())
    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, float(sum(ious) / len(ious)), float(sum(pas) / len(pas))


# -----------------------------
# Main
# -----------------------------
def main():
    set_seed(42)

    # --- Guards ---
    train_l = read_split_list("data/splits/train.txt")
    val_l   = read_split_list("data/splits/val.txt")
    test_l  = read_split_list("data/splits/test.txt")
    assert_no_overlap(train_l, val_l, test_l)
    verify_test_hash("data/splits/test.txt", "data/splits/test.sha256")
    print("[OK] No split overlaps.")
    print("[OK] test.txt hash matches.")
    print("[INFO] Guards OK.")

    # --- Hyperparameters ---
    epochs       = 100
    batch_size   = 8
    lr           = 1e-4          # fine-tune LR
    weight_decay = 1e-2
    patience     = 8             # early stopping patience (on val mIoU)
    best_metric  = -1e9
    threshold    = 0.5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    # --- Dataloaders (with augs for train only) ---
    train_tf = get_transforms("train")
    val_tf   = get_transforms("val")
    train_loader = make_loader("data/splits/train.txt", batch_size, True,  transform=train_tf)
    val_loader   = make_loader("data/splits/val.txt",   batch_size, False, transform=val_tf)

    # --- Model / Loss / Optim / Sched ---
    model = UNet(in_ch=1, out_ch=1, base=64).to(device)

    # Fine-tune starting from best.pt (safe load)
    state = torch.load("runs/checkpoints/best.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)

    loss_fn = DiceBCELoss(dice_w=0.5, bce_w=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    scaler = GradScaler(device="cuda", enabled=(device.type == "cuda"))

    # --- Logs ---
    os.makedirs("runs/checkpoints", exist_ok=True)
    os.makedirs("runs/logs", exist_ok=True)
    log_path = "runs/logs/metrics.jsonl"
    open(log_path, "w").close()

    epochs_no_improve = 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, loss_fn, device)
        val_loss, val_miou, val_mpa = validate(model, val_loader, loss_fn, device, thr=threshold)

        # Step scheduler on val_loss
        scheduler.step(val_loss)

        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_mIoU": round(val_miou, 6),
            "val_mPA": round(val_mpa, 6),
            "lr": optimizer.param_groups[0]["lr"],
            "sec": round(time.time() - t0, 2)
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

        print(f"[E{epoch:03d}] train_loss={train_loss:.4f} | val_loss={val_loss:.4f} "
              f"| mIoU={val_miou:.4f} | mPA={val_mpa:.4f} | lr={optimizer.param_groups[0]['lr']:.2e}")

        # Early stopping on best val mIoU
        if val_miou > best_metric:
            best_metric = val_miou
            epochs_no_improve = 0
            save_checkpoint(model, "runs/checkpoints/best.pt")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[EARLY STOP] No improvement for {patience} epochs (best mIoU={best_metric:.4f}).")
                break

    print("[DONE] Training finished.")


if __name__ == "__main__":
    main()

"""
Train the wound-type classifier head on the Kaggle wound-classification dataset.

Dataset:  data/wound_classification/Wound_dataset copy/<class>/*.jpg
Output:   weights/wound_classifier.pth   (full state_dict — loadable as 'classifier')

Usage:
    python train_classifier.py                # smoke run (3 epochs, subset)
    python train_classifier.py --full         # full run (25 epochs, all data)
    python train_classifier.py --epochs 10
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "model"))
from wound_model import WoundAnalysisModel, WOUND_TYPES  # noqa: E402

DATA_DIR = ROOT / "data" / "wound_classification" / "Wound_dataset copy"
WEIGHTS_OUT = ROOT / "weights" / "wound_classifier.pth"


# ─── Dataset ─────────────────────────────────────────────────────────────────

class WoundClassificationDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def collect_samples(data_dir):
    """Walk the class folders and produce (path, label_idx) tuples."""
    samples = []
    class_to_idx = {c: i for i, c in enumerate(WOUND_TYPES)}
    missing_dirs = []
    for cls in WOUND_TYPES:
        cls_dir = data_dir / cls
        if not cls_dir.is_dir():
            missing_dirs.append(cls)
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG"):
            for p in cls_dir.glob(ext):
                samples.append((str(p), class_to_idx[cls]))
    if missing_dirs:
        print(f"[warn] missing class dirs: {missing_dirs}")
    return samples


# ─── Training ────────────────────────────────────────────────────────────────

def train(args):
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train_classifier] device={device}")

    # Augmentation: real-world wound photos vary in lighting/angle/zoom
    train_tf = transforms.Compose([
        transforms.Resize((240, 240)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    samples = collect_samples(DATA_DIR)
    print(f"[train_classifier] total samples: {len(samples)}")

    if args.subset:
        random.shuffle(samples)
        samples = samples[: args.subset]
        print(f"[train_classifier] using subset of {len(samples)}")

    # Stratified-ish split: 85/15
    random.shuffle(samples)
    n_val = max(1, int(len(samples) * 0.15))
    val_samples   = samples[:n_val]
    train_samples = samples[n_val:]

    train_ds = WoundClassificationDataset(train_samples, train_tf)
    val_ds   = WoundClassificationDataset(val_samples,   val_tf)
    print(f"[train_classifier] train={len(train_ds)} val={len(val_ds)}")

    # Class weights for imbalance (Pressure 602 vs Cut 100)
    class_counts = np.zeros(len(WOUND_TYPES))
    for _, lbl in train_samples:
        class_counts[lbl] += 1
    class_weights = torch.tensor(
        (class_counts.sum() / np.maximum(class_counts, 1)) ** 0.5,
        dtype=torch.float32,
    ).to(device)
    print(f"[train_classifier] class weights: {class_weights.cpu().numpy().round(2)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=False,
    )

    model = WoundAnalysisModel(pretrained_backbone=True).to(device)

    # Freeze first half of backbone for the smoke run — speeds CPU training
    if args.freeze_backbone:
        for name, p in model.features.named_parameters():
            # mobilenet_v3_small has 13 feature blocks (0..12)
            block_idx = int(name.split(".")[0]) if name.split(".")[0].isdigit() else -1
            if block_idx < 9:
                p.requires_grad = False
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        print(f"[train_classifier] trainable params: {n_train/1e6:.2f}M / {n_total/1e6:.2f}M")

    optim_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(optim_params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    best_val_acc = 0.0

    for epoch in range(args.epochs):
        # Train
        model.train()
        t0 = time.time()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for i, (imgs, labels) in enumerate(train_loader):
            imgs   = imgs.to(device)
            labels = labels.to(device)
            out    = model(imgs)
            logits = out["wound_type"]
            loss   = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(optim_params, 1.0)
            optimizer.step()

            train_loss    += loss.item() * imgs.size(0)
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_total   += imgs.size(0)

            if i % 10 == 0:
                print(
                    f"  epoch {epoch+1}/{args.epochs} batch {i+1}/{len(train_loader)} "
                    f"loss={loss.item():.3f}",
                    flush=True,
                )

        scheduler.step()

        # Validate
        model.eval()
        val_correct, val_total = 0, 0
        per_class_correct = np.zeros(len(WOUND_TYPES))
        per_class_total   = np.zeros(len(WOUND_TYPES))
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs   = imgs.to(device)
                labels = labels.to(device)
                preds  = model(imgs)["wound_type"].argmax(1)
                val_correct += (preds == labels).sum().item()
                val_total   += imgs.size(0)
                for c in range(len(WOUND_TYPES)):
                    mask = (labels == c)
                    per_class_total[c]   += mask.sum().item()
                    per_class_correct[c] += ((preds == labels) & mask).sum().item()

        train_acc = train_correct / max(train_total, 1)
        val_acc   = val_correct   / max(val_total, 1)
        elapsed   = time.time() - t0

        print(
            f"[epoch {epoch+1}/{args.epochs}] "
            f"train_loss={train_loss/max(train_total,1):.3f} "
            f"train_acc={train_acc*100:.1f}% "
            f"val_acc={val_acc*100:.1f}% "
            f"({elapsed:.0f}s)",
            flush=True,
        )
        for c, name in enumerate(WOUND_TYPES):
            if per_class_total[c] > 0:
                acc_c = per_class_correct[c] / per_class_total[c] * 100
                print(f"   {name:<20s} {acc_c:5.1f}% ({int(per_class_total[c])} samples)")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            WEIGHTS_OUT.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), WEIGHTS_OUT)
            print(f"   ↑ new best val_acc={val_acc*100:.1f}% — saved to {WEIGHTS_OUT}")

    print(f"\n[train_classifier] DONE. best val_acc={best_val_acc*100:.2f}%")
    print(f"[train_classifier] weights: {WEIGHTS_OUT}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3,
                   help="default 3 (smoke); pass --full for 25")
    p.add_argument("--full", action="store_true", help="full training run (25 epochs)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--subset", type=int, default=None,
                   help="optional: train on only N images (smoke)")
    p.add_argument("--freeze-backbone", action="store_true",
                   help="freeze first 9 backbone blocks (faster CPU training)")
    args = p.parse_args()
    if args.full:
        args.epochs = 25
    train(args)


if __name__ == "__main__":
    main()

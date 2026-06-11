"""
Train the wound segmentation decoder on the Kaggle wound-segmentation-images dataset.

Dataset: data/wound_segmentation/data_wound_seg/
  ├── train_images/  (2208)
  ├── train_masks/   (2208)
  ├── test_images/   (552)
  └── test_masks/    (552)

Output:  weights/wound_segmentation.pth   (loadable as 'segmentation')

Usage:
    python train_segmentation.py                # smoke (3 epochs)
    python train_segmentation.py --full         # full (20 epochs)
    python train_segmentation.py --epochs 5
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "model"))
from wound_model import WoundAnalysisModel  # noqa: E402

DATA_DIR    = ROOT / "data" / "wound_segmentation" / "data_wound_seg"
WEIGHTS_OUT = ROOT / "weights" / "wound_segmentation.pth"

IMG_SIZE = 224


# ─── Dataset ─────────────────────────────────────────────────────────────────

class WoundSegDataset(Dataset):
    def __init__(self, images_dir, masks_dir, augment=False):
        self.images_dir = Path(images_dir)
        self.masks_dir  = Path(masks_dir)
        self.augment    = augment

        # match by filename — they're named identically across image/mask folders
        img_files = sorted([p.name for p in self.images_dir.glob("*.png")])
        msk_files = set(p.name for p in self.masks_dir.glob("*.png"))
        self.files = [f for f in img_files if f in msk_files]

        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]
        img  = Image.open(self.images_dir / name).convert("RGB")
        msk  = Image.open(self.masks_dir / name).convert("L")

        # Joint resize (keeps spatial alignment)
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        msk = msk.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)

        if self.augment:
            # Joint random horizontal flip
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                msk = msk.transpose(Image.FLIP_LEFT_RIGHT)
            # Slight color jitter on image only
            if random.random() < 0.5:
                cj = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)
                img = cj(img)

        img_t = transforms.functional.to_tensor(img)
        img_t = self.normalize(img_t)

        msk_arr = np.array(msk, dtype=np.float32)
        msk_arr = (msk_arr > 127).astype(np.float32)  # binarize
        msk_t   = torch.from_numpy(msk_arr).unsqueeze(0)  # [1, H, W]

        return img_t, msk_t


# ─── Loss: BCE + Dice ────────────────────────────────────────────────────────

def dice_loss(logits, target, eps=1e-6):
    probs = torch.sigmoid(logits)
    num   = 2 * (probs * target).sum(dim=(1, 2, 3))
    den   = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return 1 - ((num + eps) / (den + eps)).mean()


def iou_score(logits, target, thresh=0.5, eps=1e-6):
    probs = torch.sigmoid(logits)
    pred  = (probs > thresh).float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = ((pred + target) - pred * target).sum(dim=(1, 2, 3))
    return ((inter + eps) / (union + eps)).mean().item()


def dice_score(logits, target, thresh=0.5, eps=1e-6):
    probs = torch.sigmoid(logits)
    pred  = (probs > thresh).float()
    num   = 2 * (pred * target).sum(dim=(1, 2, 3))
    den   = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((num + eps) / (den + eps)).mean().item()


# ─── Training ────────────────────────────────────────────────────────────────

def train(args):
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train_segmentation] device={device}")

    train_ds = WoundSegDataset(DATA_DIR / "train_images", DATA_DIR / "train_masks", augment=True)
    val_ds   = WoundSegDataset(DATA_DIR / "test_images",  DATA_DIR / "test_masks",  augment=False)

    if args.subset:
        train_ds.files = train_ds.files[: args.subset]
        val_ds.files   = val_ds.files[: max(1, args.subset // 5)]

    print(f"[train_segmentation] train={len(train_ds)} val={len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=False,
    )

    model = WoundAnalysisModel(pretrained_backbone=True).to(device)

    # If a classifier checkpoint exists, start from those backbone weights
    classifier_ckpt = ROOT / "weights" / "wound_classifier.pth"
    if classifier_ckpt.exists():
        try:
            state = torch.load(classifier_ckpt, map_location=device)
            model.load_state_dict(state, strict=False)
            print(f"[train_segmentation] initialized backbone from {classifier_ckpt}")
        except Exception as e:
            print(f"[train_segmentation] could not load classifier ckpt: {e}")

    # For seg smoke run, freeze classifier head + early backbone — train decoder
    if args.freeze_backbone:
        for name, p in model.features.named_parameters():
            block_idx = int(name.split(".")[0]) if name.split(".")[0].isdigit() else -1
            if block_idx < 9:
                p.requires_grad = False
        for p in model.head_wound_type.parameters():
            p.requires_grad = False
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        print(f"[train_segmentation] trainable params: {n_train/1e6:.2f}M / {n_total/1e6:.2f}M")

    optim_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(optim_params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    bce = nn.BCEWithLogitsLoss()

    best_iou = 0.0

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        train_loss, n = 0.0, 0
        for i, (imgs, masks) in enumerate(train_loader):
            imgs  = imgs.to(device)
            masks = masks.to(device)
            out   = model(imgs)
            logits = out["seg_logits"]
            loss   = bce(logits, masks) + dice_loss(logits, masks)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(optim_params, 1.0)
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            n          += imgs.size(0)

            if i % 10 == 0:
                print(
                    f"  epoch {epoch+1}/{args.epochs} batch {i+1}/{len(train_loader)} "
                    f"loss={loss.item():.3f}",
                    flush=True,
                )

        scheduler.step()

        # Validate
        model.eval()
        ious, dices = [], []
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs  = imgs.to(device)
                masks = masks.to(device)
                logits = model(imgs)["seg_logits"]
                ious.append(iou_score(logits, masks))
                dices.append(dice_score(logits, masks))

        iou_mean  = float(np.mean(ious))  if ious else 0.0
        dice_mean = float(np.mean(dices)) if dices else 0.0
        elapsed   = time.time() - t0

        print(
            f"[epoch {epoch+1}/{args.epochs}] "
            f"train_loss={train_loss/max(n,1):.3f} "
            f"val_iou={iou_mean:.3f} val_dice={dice_mean:.3f} "
            f"({elapsed:.0f}s)",
            flush=True,
        )

        if iou_mean > best_iou:
            best_iou = iou_mean
            WEIGHTS_OUT.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), WEIGHTS_OUT)
            print(f"   ↑ new best IoU={iou_mean:.3f} — saved to {WEIGHTS_OUT}")

    print(f"\n[train_segmentation] DONE. best val_iou={best_iou:.3f}")
    print(f"[train_segmentation] weights: {WEIGHTS_OUT}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3,
                   help="default 3 (smoke); --full bumps to 20")
    p.add_argument("--full", action="store_true", help="full training run (20 epochs)")
    p.add_argument("--batch-size", type=int, default=8,
                   help="seg uses big tensors — keep small on CPU")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--subset", type=int, default=None)
    p.add_argument("--freeze-backbone", action="store_true")
    args = p.parse_args()
    if args.full:
        args.epochs = 20
    train(args)


if __name__ == "__main__":
    main()

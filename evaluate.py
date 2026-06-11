"""
Evaluate the trained WoundAI model on held-out data.

Reports:
  - Classifier: overall accuracy, top-3 accuracy, per-class precision/recall/F1,
                confusion matrix, macro-averaged F1
  - Segmentation: per-image IoU and Dice, mean IoU/Dice, distribution buckets

Usage:
    python evaluate.py                # eval both heads, write evaluation_report.md
    python evaluate.py --classifier   # just classifier
    python evaluate.py --segmentation # just segmentation
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "model"))
from wound_model import WoundAnalysisModel, WOUND_TYPES  # noqa: E402

CLASS_DIR = ROOT / "data" / "wound_classification" / "Wound_dataset copy"
SEG_DIR   = ROOT / "data" / "wound_segmentation" / "data_wound_seg"
WEIGHTS   = ROOT / "weights" / "wound_classifier.pth"
SEG_WEIGHTS = ROOT / "weights" / "wound_segmentation.pth"
REPORT    = ROOT / "evaluation_report.md"

NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


# ─── Classifier eval ─────────────────────────────────────────────────────────

def eval_classifier(model, device, val_frac=0.15, seed=42):
    random.seed(seed)
    samples = []
    cls_to_idx = {c: i for i, c in enumerate(WOUND_TYPES)}
    for cls in WOUND_TYPES:
        d = CLASS_DIR / cls
        if not d.is_dir():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG"):
            for p in d.glob(ext):
                samples.append((str(p), cls_to_idx[cls]))

    random.shuffle(samples)
    n_val = max(1, int(len(samples) * val_frac))
    val_samples = samples[:n_val]
    print(f"[eval_classifier] using {len(val_samples)} val samples (split must match training seed)")

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        NORMALIZE,
    ])

    n_classes = len(WOUND_TYPES)
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    top3_correct = 0

    model.eval()
    with torch.no_grad():
        for i, (path, label) in enumerate(val_samples):
            img = Image.open(path).convert("RGB")
            x   = val_tf(img).unsqueeze(0).to(device)
            logits = model(x)["wound_type"]
            probs  = F.softmax(logits, dim=1).cpu().numpy()[0]
            pred   = int(np.argmax(probs))
            top3   = np.argsort(probs)[-3:][::-1]
            confusion[label, pred] += 1
            if label in top3:
                top3_correct += 1
            if (i + 1) % 50 == 0:
                print(f"  ...{i+1}/{len(val_samples)}", flush=True)

    n = confusion.sum()
    correct = np.trace(confusion)
    accuracy   = correct / n
    top3_acc   = top3_correct / n

    # Per-class metrics
    per_class = []
    for c in range(n_classes):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class.append({
            "class": WOUND_TYPES[c],
            "support": int(confusion[c, :].sum()),
            "precision": prec,
            "recall": rec,
            "f1": f1,
        })

    macro_f1 = np.mean([p["f1"] for p in per_class])

    return {
        "n":          int(n),
        "accuracy":   accuracy,
        "top3_acc":   top3_acc,
        "macro_f1":   macro_f1,
        "per_class":  per_class,
        "confusion":  confusion.tolist(),
    }


# ─── Segmentation eval ───────────────────────────────────────────────────────

def eval_segmentation(model, device):
    test_imgs  = SEG_DIR / "test_images"
    test_masks = SEG_DIR / "test_masks"
    files = sorted([p.name for p in test_imgs.glob("*.png")])
    files = [f for f in files if (test_masks / f).exists()]
    print(f"[eval_segmentation] using {len(files)} test pairs")

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        NORMALIZE,
    ])

    ious, dices = [], []

    model.eval()
    with torch.no_grad():
        for i, name in enumerate(files):
            img = Image.open(test_imgs / name).convert("RGB")
            msk = Image.open(test_masks / name).convert("L").resize((224, 224), Image.NEAREST)
            msk = (np.array(msk) > 127).astype(np.float32)

            x = val_tf(img).unsqueeze(0).to(device)
            logits = model(x)["seg_logits"]
            prob   = torch.sigmoid(logits).cpu().numpy()[0, 0]
            pred   = (prob > 0.5).astype(np.float32)

            inter = (pred * msk).sum()
            union = ((pred + msk) - pred * msk).sum()
            iou   = (inter + 1e-6) / (union + 1e-6)

            num   = 2 * inter
            den   = pred.sum() + msk.sum()
            dice  = (num + 1e-6) / (den + 1e-6)

            ious.append(float(iou))
            dices.append(float(dice))
            if (i + 1) % 50 == 0:
                print(f"  ...{i+1}/{len(files)}", flush=True)

    ious = np.array(ious)
    dices = np.array(dices)

    return {
        "n":          int(len(ious)),
        "iou_mean":   float(ious.mean()),
        "iou_median": float(np.median(ious)),
        "dice_mean":  float(dices.mean()),
        "dice_median":float(np.median(dices)),
        "iou_buckets": {
            "<0.3": int((ious < 0.3).sum()),
            "0.3-0.5": int(((ious >= 0.3) & (ious < 0.5)).sum()),
            "0.5-0.7": int(((ious >= 0.5) & (ious < 0.7)).sum()),
            ">=0.7": int((ious >= 0.7).sum()),
        }
    }


# ─── Report writer ───────────────────────────────────────────────────────────

def write_report(cls_res, seg_res, out_path):
    lines = ["# WoundAI Evaluation Report\n"]

    if cls_res:
        lines.append("## Wound Type Classifier (10 classes)\n")
        lines.append(f"- Validation set size: **{cls_res['n']}**\n")
        lines.append(f"- Top-1 accuracy: **{cls_res['accuracy']*100:.2f}%**\n")
        lines.append(f"- Top-3 accuracy: **{cls_res['top3_acc']*100:.2f}%**\n")
        lines.append(f"- Macro-averaged F1: **{cls_res['macro_f1']:.3f}**\n\n")

        lines.append("### Per-class metrics\n")
        lines.append("| Class | Support | Precision | Recall | F1 |\n")
        lines.append("|---|---:|---:|---:|---:|\n")
        for p in cls_res["per_class"]:
            lines.append(f"| {p['class']} | {p['support']} | {p['precision']*100:.1f}% | {p['recall']*100:.1f}% | {p['f1']:.3f} |\n")
        lines.append("\n")

        lines.append("### Confusion matrix (rows = true, cols = predicted)\n\n")
        lines.append("| | " + " | ".join(c[:4] for c in WOUND_TYPES) + " |\n")
        lines.append("|---|" + "|".join(["---:"] * len(WOUND_TYPES)) + "|\n")
        conf = cls_res["confusion"]
        for i, name in enumerate(WOUND_TYPES):
            row = [str(conf[i][j]) for j in range(len(WOUND_TYPES))]
            lines.append(f"| {name[:8]} | " + " | ".join(row) + " |\n")
        lines.append("\n")

    if seg_res:
        lines.append("## Wound Segmentation\n")
        lines.append(f"- Test set size: **{seg_res['n']}** image/mask pairs\n")
        lines.append(f"- Mean IoU: **{seg_res['iou_mean']:.3f}** (median {seg_res['iou_median']:.3f})\n")
        lines.append(f"- Mean Dice: **{seg_res['dice_mean']:.3f}** (median {seg_res['dice_median']:.3f})\n\n")
        lines.append("### IoU distribution\n")
        lines.append("| Bucket | Count |\n|---|---:|\n")
        for k, v in seg_res["iou_buckets"].items():
            lines.append(f"| IoU {k} | {v} |\n")
        lines.append("\n")

    lines.append("---\n")
    lines.append("*Generated by `evaluate.py`. Demo heads (Stage / Healing / Tissue% / Infection / Deterioration / Depth) are not evaluated — no public labelled data exists for those tasks.*\n")

    out_path.write_text("".join(lines))
    print(f"[evaluate] report written to {out_path}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--classifier",   action="store_true")
    p.add_argument("--segmentation", action="store_true")
    args = p.parse_args()

    do_cls = args.classifier or not (args.classifier or args.segmentation)
    do_seg = args.segmentation or not (args.classifier or args.segmentation)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = WoundAnalysisModel(pretrained_backbone=True).to(device)

    cls_res, seg_res = None, None

    if do_cls:
        if WEIGHTS.exists():
            state = torch.load(WEIGHTS, map_location=device)
            model.load_state_dict(state, strict=False)
            print(f"[evaluate] loaded classifier weights: {WEIGHTS}")
            cls_res = eval_classifier(model, device)
            print(f"[evaluate] classifier acc={cls_res['accuracy']*100:.2f}% "
                  f"top3={cls_res['top3_acc']*100:.2f}% macro_f1={cls_res['macro_f1']:.3f}")
        else:
            print(f"[evaluate] classifier weights not found at {WEIGHTS} — skipping")

    if do_seg:
        if SEG_WEIGHTS.exists():
            state = torch.load(SEG_WEIGHTS, map_location=device)
            model.load_state_dict(state, strict=False)
            print(f"[evaluate] loaded segmentation weights: {SEG_WEIGHTS}")
            seg_res = eval_segmentation(model, device)
            print(f"[evaluate] segmentation IoU={seg_res['iou_mean']:.3f} "
                  f"Dice={seg_res['dice_mean']:.3f}")
        else:
            print(f"[evaluate] segmentation weights not found at {SEG_WEIGHTS} — skipping")

    if cls_res or seg_res:
        write_report(cls_res, seg_res, REPORT)


if __name__ == "__main__":
    main()

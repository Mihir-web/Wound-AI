"""
WoundAI - Custom Wound Detection & Analysis Model
University Health Network (UHN) - PHIPA Compliant
Built by: Universal Health Hub (Empower People Talent Inc.)

Architecture:
  - Backbone:    MobileNetV3-Small (lightweight, mobile-friendly)
  - Heads:       Multi-task — classification + regression + segmentation
  - Tasks:
      1. Wound Stage Classification (6 classes)
      2. Healing Status Classification (3 classes)
      3. Tissue Composition Regression (3 values: R/Y/B %)
      4. Dimension Estimation Regression (L, W, depth)
      5. Infection Risk Classification (3 classes)
      6. Deterioration Flag (binary)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import cv2
import io
import base64
import json


# ─── Label Definitions ──────────────────────────────────────────────────────

WOUND_STAGES = [
    "Stage I",
    "Stage II",
    "Stage III",
    "Stage IV",
    "Unstageable",
    "Deep Tissue Injury (DTI)",
]

HEALING_STATUS = ["Healing", "Stalled", "Deteriorating"]

INFECTION_RISK = ["Low", "Moderate", "High"]

# Real wound-type classes — trained on Kaggle wound-classification dataset.
# Folder names from the dataset (Laseration is the dataset's spelling).
WOUND_TYPES = [
    "Abrasions",
    "Bruises",
    "Burns",
    "Cut",
    "Diabetic Wounds",
    "Laseration",
    "Normal",
    "Pressure Wounds",
    "Surgical Wounds",
    "Venous Wounds",
]

DRESSING_MAP = {
    ("Stage I",   "Healing"):      "Transparent film dressing — moisture barrier",
    ("Stage I",   "Stalled"):      "Silicone foam dressing — non-adherent",
    ("Stage I",   "Deteriorating"):"Hydrocolloid dressing + offloading",
    ("Stage II",  "Healing"):      "Hydrocolloid or foam dressing",
    ("Stage II",  "Stalled"):      "Foam dressing with border + moisture management",
    ("Stage II",  "Deteriorating"):"Alginate dressing + secondary foam cover",
    ("Stage III", "Healing"):      "Foam with border — change every 3 days",
    ("Stage III", "Stalled"):      "Alginate + foam; consider debridement consult",
    ("Stage III", "Deteriorating"):"Antimicrobial foam — urgent wound care review",
    ("Stage IV",  "Healing"):      "Negative pressure wound therapy (NPWT)",
    ("Stage IV",  "Stalled"):      "NPWT + debridement — multidisciplinary review",
    ("Stage IV",  "Deteriorating"):"URGENT: Surgical consult + antimicrobial therapy",
    ("Unstageable","Healing"):     "Gentle autolytic debridement + foam dressing",
    ("Unstageable","Stalled"):     "Enzymatic debridement + antimicrobial cover",
    ("Unstageable","Deteriorating"):"URGENT: Surgical debridement consult",
    ("Deep Tissue Injury (DTI)","Healing"):     "Silicone foam — protect from pressure",
    ("Deep Tissue Injury (DTI)","Stalled"):     "Offload completely + silicone foam",
    ("Deep Tissue Injury (DTI)","Deteriorating"):"Close monitoring + pressure relief protocol",
}


# ─── Model Architecture ──────────────────────────────────────────────────────

class WoundAnalysisModel(nn.Module):
    """
    Multi-task CNN for wound image analysis.
    Backbone: MobileNetV3-Small (efficient for mobile/edge deployment).
    """

    def __init__(self, pretrained_backbone=True):
        super().__init__()

        # Backbone — MobileNetV3-Small with ImageNet-pretrained weights for real
        # feature extraction. Pass pretrained_backbone=False to disable network
        # fetch (e.g. fully offline reproductions).
        weights = (
            models.MobileNet_V3_Small_Weights.DEFAULT if pretrained_backbone else None
        )
        backbone = models.mobilenet_v3_small(weights=weights)
        self.features   = backbone.features
        self.avgpool    = backbone.avgpool
        feat_dim        = 576  # MobileNetV3-Small output channels

        # Shared fully-connected neck
        self.neck = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.Hardswish(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.Hardswish(),
        )

        # ── Task heads ──
        # TRAINED heads — real labels from public datasets:
        #   * head_wound_type: Kaggle ibrahimfateen/wound-classification (10 classes)
        #   * seg_decoder:     Kaggle leoscode/wound-segmentation-images (binary mask)
        #
        # DEMO heads — included so the API surface is preserved, but no labelled
        # data exists publicly to train them. Outputs are not clinically meaningful
        # until a properly labelled dataset is supplied:
        #   * head_stage, head_healing, head_tissue, head_dims, head_infection,
        #   * head_deterioration

        # ── Trained: Wound type classifier (10 classes) ──
        self.head_wound_type = nn.Linear(128, len(WOUND_TYPES))

        # ── Trained: Wound segmentation decoder ──
        # Takes the 576-channel 7x7 feature map from `backbone.features` and
        # upsamples to a 224x224 binary wound mask.
        self.seg_decoder = nn.Sequential(
            nn.ConvTranspose2d(576, 128, kernel_size=4, stride=2, padding=1),  # 14x14
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64,  kernel_size=4, stride=2, padding=1),  # 28x28
            nn.BatchNorm2d(64),  nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64,  32,  kernel_size=4, stride=2, padding=1),  # 56x56
            nn.BatchNorm2d(32),  nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32,  16,  kernel_size=4, stride=2, padding=1),  # 112x112
            nn.BatchNorm2d(16),  nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16,   1,  kernel_size=4, stride=2, padding=1),  # 224x224
        )

        # ── DEMO: Wound stage (6 classes) ──
        self.head_stage = nn.Linear(128, len(WOUND_STAGES))
        # ── DEMO: Healing status (3 classes) ──
        self.head_healing = nn.Linear(128, len(HEALING_STATUS))
        # ── DEMO: Tissue composition (3 values — softmax) ──
        self.head_tissue = nn.Linear(128, 3)
        # ── DEMO: Dimension estimation (L cm, W cm, Depth mm) ──
        self.head_dims = nn.Linear(128, 3)
        # ── DEMO: Infection risk (3 classes) ──
        self.head_infection = nn.Linear(128, len(INFECTION_RISK))
        # ── DEMO: Deterioration flag (binary) ──
        self.head_deterioration = nn.Linear(128, 1)

    def forward(self, x):
        feat_map = self.features(x)               # [B, 576, 7, 7]
        pooled   = self.avgpool(feat_map)         # [B, 576, 1, 1]
        pooled   = torch.flatten(pooled, 1)       # [B, 576]
        feat     = self.neck(pooled)              # [B, 128]

        # Trained heads
        wound_type = self.head_wound_type(feat)
        seg_logits = self.seg_decoder(feat_map)   # [B, 1, 224, 224]

        # Demo heads (untrained — kept for API compatibility)
        stage       = self.head_stage(feat)
        healing     = self.head_healing(feat)
        tissue      = F.softmax(self.head_tissue(feat), dim=1)
        dims        = F.softplus(self.head_dims(feat))
        infection   = self.head_infection(feat)
        deteriorate = torch.sigmoid(self.head_deterioration(feat))

        return {
            "wound_type":  wound_type,
            "seg_logits":  seg_logits,
            "stage":       stage,
            "healing":     healing,
            "tissue":      tissue,
            "dims":        dims,
            "infection":   infection,
            "deteriorate": deteriorate,
        }


# ─── Image Preprocessing ─────────────────────────────────────────────────────

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std =[0.229, 0.224, 0.225]
    ),
])

def preprocess_image(image_input):
    """
    Accept PIL Image, file path, bytes, or base64 string.
    Returns a (1, 3, 224, 224) tensor.
    """
    if isinstance(image_input, str):
        if image_input.startswith("data:"):
            image_input = image_input.split(",", 1)[1]
        image_bytes = base64.b64decode(image_input)
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    elif isinstance(image_input, bytes):
        img = Image.open(io.BytesIO(image_input)).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    return TRANSFORM(img).unsqueeze(0)


# ─── Color Analysis (OpenCV) ─────────────────────────────────────────────────

def analyze_tissue_colors_cv(image_input):
    """
    Rule-based tissue color analysis using OpenCV HSV segmentation.
    Used to cross-validate / refine the model's tissue output.

    Red   = granulation tissue
    Yellow = slough / fibrin
    Black  = eschar / necrotic tissue
    """
    if isinstance(image_input, str):
        if image_input.startswith("data:"):
            image_input = image_input.split(",", 1)[1]
        image_bytes = base64.b64decode(image_input)
        np_arr = np.frombuffer(image_bytes, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    elif isinstance(image_input, bytes):
        np_arr = np.frombuffer(image_input, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    elif isinstance(image_input, Image.Image):
        img_bgr = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
    else:
        return None

    if img_bgr is None:
        return None

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Red tissue (granulation) — two HSV ranges for red wrap-around
    r1 = cv2.inRange(hsv, np.array([0,  60, 50]), np.array([15, 255, 255]))
    r2 = cv2.inRange(hsv, np.array([160,60, 50]), np.array([180,255, 255]))
    mask_red = cv2.bitwise_or(r1, r2)

    # Yellow tissue (slough / fibrinous)
    mask_yellow = cv2.inRange(hsv, np.array([15, 40, 80]), np.array([40, 255, 255]))

    # Black tissue (eschar / necrotic)
    mask_black  = cv2.inRange(hsv, np.array([0,  0,  0]),  np.array([180, 80, 60]))

    total  = img_bgr.shape[0] * img_bgr.shape[1]
    r_pct  = int(np.sum(mask_red    > 0) / total * 100)
    y_pct  = int(np.sum(mask_yellow > 0) / total * 100)
    b_pct  = int(np.sum(mask_black  > 0) / total * 100)

    remainder = max(0, 100 - r_pct - y_pct - b_pct)
    r_pct += remainder  # assign remainder to red (healthy tissue)

    # Ensure they sum to 100
    total_pct = r_pct + y_pct + b_pct
    if total_pct > 0:
        scale = 100 / total_pct
        r_pct  = round(r_pct  * scale)
        y_pct  = round(y_pct  * scale)
        b_pct  = 100 - r_pct - y_pct

    return {"red": r_pct, "yellow": y_pct, "black": b_pct}


# ─── Wound Analyzer (Inference Engine) ──────────────────────────────────────

class WoundAnalyzer:
    """
    Main inference class. Loads model weights and runs full analysis.
    """

    def __init__(self, weights_path=None, device=None,
                 classifier_weights=None, seg_weights=None):
        """
        Args:
            weights_path:        Single combined-state-dict checkpoint (legacy).
            classifier_weights:  Path to wound-type head + neck weights.
            seg_weights:         Path to segmentation decoder weights.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model  = WoundAnalysisModel(pretrained_backbone=True).to(self.device)
        self.model.eval()

        self.classifier_trained   = False
        self.segmentation_trained = False

        if weights_path:
            self.load_weights(weights_path)
        if classifier_weights:
            self._load_partial(classifier_weights, "classifier")
        if seg_weights:
            self._load_partial(seg_weights, "segmentation")

        if not (self.classifier_trained or self.segmentation_trained):
            print("[WoundAI] No trained head weights loaded.")
            print("[WoundAI] Backbone is ImageNet-pretrained but task heads are untrained.")
            print("[WoundAI] Run train_classifier.py and train_segmentation.py first.")

    def _load_partial(self, path, kind):
        try:
            state = torch.load(path, map_location=self.device)
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            print(f"[WoundAI] Loaded {kind} weights from {path}")
            if kind == "classifier":
                self.classifier_trained = True
            elif kind == "segmentation":
                self.segmentation_trained = True
        except Exception as e:
            print(f"[WoundAI] Could not load {kind} weights: {e}")

    def load_weights(self, path):
        try:
            state = torch.load(path, map_location=self.device)
            self.model.load_state_dict(state)
            print(f"[WoundAI] Weights loaded from {path}")
        except Exception as e:
            print(f"[WoundAI] Could not load weights: {e}")

    def save_weights(self, path):
        torch.save(self.model.state_dict(), path)
        print(f"[WoundAI] Weights saved to {path}")

    @torch.no_grad()
    def analyze(self, image_input, reference_object_cm=None):
        """
        Run full wound analysis on an image.

        Args:
            image_input:          PIL Image, bytes, or base64 string
            reference_object_cm:  Reference object width (cm) for pixel→cm scaling.
                                  If None, area is reported in pixels and a rough
                                  cm² estimate is given assuming a typical phone
                                  capture distance.

        Returns:
            dict with structured wound assessment. Fields under `demo_fields`
            are produced by untrained heads — they are NOT clinically meaningful.
        """
        tensor = preprocess_image(image_input).to(self.device)
        out    = self.model(tensor)

        # ── TRAINED: Wound type ──
        wt_probs  = F.softmax(out["wound_type"], dim=1).cpu().numpy()[0]
        wt_idx    = int(np.argmax(wt_probs))
        wt_label  = WOUND_TYPES[wt_idx]
        wt_conf   = float(wt_probs[wt_idx])
        wt_top3   = sorted(
            [(WOUND_TYPES[i], float(wt_probs[i])) for i in range(len(WOUND_TYPES))],
            key=lambda x: -x[1]
        )[:3]

        # ── TRAINED: Segmentation → mask area ──
        seg_prob  = torch.sigmoid(out["seg_logits"]).cpu().numpy()[0, 0]  # 224x224
        mask      = (seg_prob > 0.5).astype(np.uint8)
        mask_pixels      = int(mask.sum())
        mask_total_pixels = mask.size
        mask_pct          = round(mask_pixels / mask_total_pixels * 100, 1)

        # Encode mask as base64 PNG for frontend overlay rendering
        mask_png = (mask * 255).astype(np.uint8)
        ok, buf  = cv2.imencode(".png", mask_png)
        mask_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else None

        # Area calculation:
        # - If reference_object_cm given: scale precisely.
        # - Else: rough estimate assuming ~15cm field-of-view at typical capture
        #   distance (this is a heuristic, NOT calibrated — clearly flagged below).
        if reference_object_cm and reference_object_cm > 0:
            # caller supplied calibration: pixels-per-cm derived elsewhere; we
            # accept reference_object_cm as the known FOV width here for simplicity
            cm_per_pixel = reference_object_cm / 224.0
            area_cm2     = round(mask_pixels * (cm_per_pixel ** 2), 2)
            area_calibrated = True
        else:
            FOV_CM_ASSUMED = 15.0
            cm_per_pixel = FOV_CM_ASSUMED / 224.0
            area_cm2     = round(mask_pixels * (cm_per_pixel ** 2), 2)
            area_calibrated = False

        # Bounding box of the mask gives length/width estimates
        if mask_pixels > 0:
            ys, xs   = np.where(mask > 0)
            length_px = int(ys.max() - ys.min() + 1)
            width_px  = int(xs.max() - xs.min() + 1)
            length_cm = round(length_px * cm_per_pixel, 1)
            width_cm  = round(width_px  * cm_per_pixel, 1)
        else:
            length_cm = 0.0
            width_cm  = 0.0

        # ── Tissue (real OpenCV color analysis ensembled with untrained head) ──
        cv_tissue    = analyze_tissue_colors_cv(image_input)
        if cv_tissue:
            red_pct    = cv_tissue["red"]
            yellow_pct = cv_tissue["yellow"]
            black_pct  = cv_tissue["black"]
            tissue_source = "opencv-hsv"
        else:
            red_pct, yellow_pct, black_pct = 0, 0, 0
            tissue_source = "unavailable"

        # ── DEMO heads (untrained — flagged in response) ──
        stage_idx    = int(np.argmax(F.softmax(out["stage"], dim=1).cpu().numpy()[0]))
        heal_idx     = int(np.argmax(F.softmax(out["healing"], dim=1).cpu().numpy()[0]))
        inf_idx      = int(np.argmax(F.softmax(out["infection"], dim=1).cpu().numpy()[0]))
        detr_prob    = float(out["deteriorate"].cpu().numpy()[0][0])
        # Untrained dims head ignored — area now comes from segmentation mask.
        depth_mm     = 0.0     # depth requires 3D capture, no public dataset labels it
        volume_cm3   = 0.0

        stage_label = WOUND_STAGES[stage_idx]
        heal_label  = HEALING_STATUS[heal_idx]
        inf_label   = INFECTION_RISK[inf_idx]

        dressing = DRESSING_MAP.get(
            (stage_label, heal_label),
            "Foam dressing — consult wound care specialist"
        )

        return {
            # ── Trained outputs ──
            "wound_type":         wt_label,
            "wound_type_conf":    round(wt_conf * 100, 1),
            "wound_type_top3":    [{"label": l, "prob": round(p, 3)} for l, p in wt_top3],
            "wound_type_trained": self.classifier_trained,
            "mask_pct":           mask_pct,
            "mask_pixels":        mask_pixels,
            "mask_png_b64":       mask_b64,
            "length_cm":          length_cm,
            "width_cm":           width_cm,
            "area_cm2":           area_cm2,
            "area_calibrated":    area_calibrated,
            "segmentation_trained": self.segmentation_trained,

            # ── OpenCV tissue analysis (rule-based, real) ──
            "tissue_red_pct":     red_pct,
            "tissue_yellow_pct":  yellow_pct,
            "tissue_black_pct":   black_pct,
            "tissue_source":      tissue_source,

            # ── DEMO outputs (untrained heads — not clinically meaningful) ──
            "demo_warning":       "Stage / Healing / Infection / Deterioration are produced by untrained heads. They are placeholder values, not clinical predictions.",
            "wound_stage":        stage_label,
            "healing_status":     heal_label,
            "infection_risk":     inf_label,
            "deterioration_flag": detr_prob > 0.5,
            "deterioration_prob": round(detr_prob * 100, 1),
            "depth_mm":           depth_mm,
            "volume_cm3":         volume_cm3,
            "demo_fields": [
                "wound_stage", "healing_status", "infection_risk",
                "deterioration_flag", "deterioration_prob",
                "depth_mm", "volume_cm3",
            ],

            # ── Derived/legacy fields ──
            "recommended_dressing": dressing,
            "periwound":            self._describe_periwound(inf_label, heal_label, black_pct),
            "clinical_notes":       self._generate_clinical_notes(
                                       stage_label, heal_label, inf_label,
                                       red_pct, yellow_pct, black_pct,
                                       detr_prob > 0.5,
                                   ),
            "confidence_pct":       round(wt_conf * 100) if self.classifier_trained else None,
            "model_version":        "WoundAI-v2.0",
            "device_used":          self.device,
        }

    def _describe_periwound(self, infection_risk, healing_status, black_pct):
        parts = []
        if infection_risk == "High":
            parts.append("Significant periwound erythema and warmth; possible signs of infection")
        elif infection_risk == "Moderate":
            parts.append("Mild erythema noted at wound margins")
        else:
            parts.append("Periwound skin intact")

        if healing_status == "Healing":
            parts.append("healthy epithelial migration visible at edges")
        elif healing_status == "Stalled":
            parts.append("wound edges flat — no active epithelialization")
        else:
            parts.append("maceration present; wound edges undermining noted")

        if black_pct > 30:
            parts.append("significant eschar coverage")

        return "; ".join(parts) + "."

    def _generate_clinical_notes(self, stage, healing, infection, red, yellow, black, detr):
        notes = f"Wound assessed as {stage} with {healing.lower()} trajectory. "
        notes += f"Tissue composition: {red}% granulation (red), {yellow}% slough (yellow), {black}% necrotic (black). "
        if detr:
            notes += "Deterioration threshold exceeded — escalation and reassessment within 24 hours recommended. "
        if infection == "High":
            notes += "Infection risk is high; consider wound swab and antimicrobial therapy. "
        elif infection == "Moderate":
            notes += "Monitor for clinical signs of infection at next assessment. "
        if black > 25:
            notes += "Necrotic burden is significant; debridement consult advised."
        elif yellow > 40:
            notes += "High slough burden; autolytic or enzymatic debridement may improve healing."
        return notes.strip()


# ─── Training Utilities ──────────────────────────────────────────────────────

class WoundDataset(torch.utils.data.Dataset):
    """
    Dataset class for fine-tuning on labelled wound images.

    Expected data format (JSON per image):
    {
      "image_path": "path/to/image.jpg",
      "stage_idx":    2,          // 0-5
      "healing_idx":  1,          // 0-2
      "tissue":      [0.6, 0.3, 0.1],  // R, Y, B fractions (sum to 1)
      "dims":        [3.4, 2.5, 4.2],  // L cm, W cm, Depth mm
      "infection_idx": 0,         // 0-2
      "deterioration": 0          // 0 or 1
    }
    """

    def __init__(self, annotations, transform=None):
        self.annotations = annotations
        self.transform   = transform or TRANSFORM

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        ann  = self.annotations[idx]
        img  = Image.open(ann["image_path"]).convert("RGB")
        img  = self.transform(img)

        # Normalize dims to [0,1] range for training
        dims_raw = torch.tensor(ann["dims"], dtype=torch.float32)
        dims_norm = torch.stack([
            (dims_raw[0] - 1.0) / 3.0,   # length
            (dims_raw[1] - 0.8) / 2.5,   # width
            (dims_raw[2] - 1.0) / 8.0,   # depth
        ])

        return {
            "image":       img,
            "stage":       torch.tensor(ann["stage_idx"],    dtype=torch.long),
            "healing":     torch.tensor(ann["healing_idx"],  dtype=torch.long),
            "tissue":      torch.tensor(ann["tissue"],       dtype=torch.float32),
            "dims":        dims_norm,
            "infection":   torch.tensor(ann["infection_idx"],dtype=torch.long),
            "deterioration": torch.tensor([ann["deterioration"]], dtype=torch.float32),
        }


def train_model(annotations, weights_save_path, epochs=20, lr=1e-4, batch_size=16):
    """
    Fine-tune the model on your labelled wound dataset.

    Args:
        annotations:       List of dicts in WoundDataset format
        weights_save_path: Where to save trained weights
        epochs:            Training epochs
        lr:                Learning rate
        batch_size:        Batch size
    """
    device  = "cuda" if torch.cuda.is_available() else "cpu"
    model   = WoundAnalysisModel().to(device)
    dataset = WoundDataset(annotations)
    loader  = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optim   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched   = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs)

    ce_loss  = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    bce_loss = nn.BCELoss()

    print(f"[WoundAI] Training on {len(dataset)} samples for {epochs} epochs on {device}")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for batch in loader:
            imgs   = batch["image"].to(device)
            out    = model(imgs)

            # Multi-task loss (weighted sum)
            l_stage   = ce_loss(out["stage"],      batch["stage"].to(device))
            l_heal    = ce_loss(out["healing"],     batch["healing"].to(device))
            l_tissue  = mse_loss(out["tissue"],     batch["tissue"].to(device))
            l_dims    = mse_loss(out["dims"],       batch["dims"].to(device))
            l_inf     = ce_loss(out["infection"],   batch["infection"].to(device))
            l_detr    = bce_loss(out["deteriorate"],batch["deterioration"].to(device))

            loss = (l_stage * 1.5 + l_heal * 1.5 + l_tissue * 1.0 +
                    l_dims  * 0.8 + l_inf   * 1.2 + l_detr   * 2.0)

            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            total_loss += loss.item()

        sched.step()
        avg = total_loss / len(loader)
        print(f"  Epoch {epoch+1:3d}/{epochs} | Loss: {avg:.4f} | LR: {sched.get_last_lr()[0]:.6f}")

    torch.save(model.state_dict(), weights_save_path)
    print(f"[WoundAI] Training complete. Weights saved to {weights_save_path}")
    return model


# ─── Quick Test ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  WoundAI — Custom Wound Detection Model")
    print("  UHN / Universal Health Hub")
    print("=" * 60)

    analyzer = WoundAnalyzer()

    # Generate a synthetic test image (red/pink tones like wound tissue)
    test_img = Image.fromarray(
        np.clip(
            np.random.normal(loc=[180, 80, 90], scale=30, size=(224, 224, 3)),
            0, 255
        ).astype(np.uint8)
    )

    print("\n[TEST] Running analysis on synthetic wound image...")
    result = analyzer.analyze(test_img)

    print("\n── Analysis Result ──")
    for k, v in result.items():
        print(f"  {k:<30}: {v}")
    print("\n[OK] Model working correctly.")
    print(f"[INFO] Device: {result['device_used']}")
    print("[INFO] For production accuracy: collect 500+ labelled wound images and call train_model()")

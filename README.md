# WoundAI — Custom Wound Detection Platform
**Universal Health Hub (Empower People Talent Inc.) × University Health Network**

## What This Is
A 100% custom, locally-hosted AI system for wound assessment and documentation.
**No patient data ever leaves your server.** No external AI APIs. Fully PHIPA compliant.

## Model status (v2)

| Capability | Status | Trained on |
|---|---|---|
| **Wound type classification** (10 classes) | ✅ Trained | Kaggle `ibrahimfateen/wound-classification` (2,940 images) |
| **Wound segmentation** (binary mask → area) | ✅ Trained | Kaggle `leoscode/wound-segmentation-images` (2,760 image/mask pairs) |
| OpenCV HSV tissue color analysis | ✅ Live (rule-based) | — |
| NPUAP staging (Stage I–IV / Unstageable / DTI) | ⚠️ DEMO head | No public data — needs UHN clinical labels |
| Healing trajectory (Healing/Stalled/Deteriorating) | ⚠️ DEMO head | Requires longitudinal data |
| Infection risk | ⚠️ DEMO head | Requires paired image+swab data |
| Deterioration flag | ⚠️ DEMO head | Requires longitudinal data |
| Depth/volume | ⚠️ Not produced | Needs 3D capture or stereo |

The DEMO heads are present for API completeness but their outputs are explicitly
flagged as `demo_warning` in the API response and `DEMO` in the UI. They are not
clinically meaningful until trained on UHN data — see `UHN_DATA_REQUEST.md`.

For per-class metrics on the trained heads see `evaluation_report.md`.

## Capture sources

WoundAI accepts wound images from two sources, selectable on the New
Assessment screen:

| Source | What it sends | Analysis applied |
|---|---|---|
| **iPad / Mobile camera** | Single white-light wound photo | Wound-type classifier, segmentation/area, OpenCV tissue % |
| **MolecuLight i:X / DX** | White-light photo **+** fluorescence (FL) photo | All of the above, plus rule-based bacterial-fluorescence signal analysis on the FL image |

### MolecuLight integration — v2 status

**Architecture:**

```
MolecuLight i:X / DX  ──►  Epic EMR  ──►  WoundAI
   (capture WL+FL)        (DICOM-WADO         (FHIR fetch by
                          or DocumentRef       MRN + modality;
                          under Media Manager) local FL analysis)
```

MolecuLight devices send captures **directly to Epic** (the EMR), not to
third-party apps. WoundAI fetches the patient's most recent MolecuLight study
from Epic FHIR / DICOM rather than trying to talk to the device.

- **Primary flow**: `GET /api/emr/moleculight/{mrn}` returns the most recent
  paired WL + FL pair. v2 simulates this by synthesizing a deterministic
  response per MRN; production replaces the body with a real Epic FHIR query.
- **Manual upload fallback**: A collapsed "Offline mode" panel in the UI
  accepts hand-uploaded WL + FL JPG/PNG files for facilities without live
  Epic connectivity (or for back-office demos). This path does not carry the
  device provenance metadata that the EMR fetch does.
- **FL signal analysis** uses OpenCV HSV segmentation to estimate
  red porphyrin % (S. aureus and other porphyrin-producers) and cyan signal %
  (Pseudomonas aeruginosa). Burden tier follows the literature-suggested
  1% / 5% thresholds. This is **rule-based, not a vendor-validated model** —
  flagged in the API response (`method`, `note` fields) and in the UI panel.
- **WoundAI is not affiliated with MolecuLight Inc.** Live EMR integration
  requires UHN-side SMART-on-FHIR OAuth credentials and the Epic study/code
  mapping for MolecuLight modality.

---

## Architecture

```
┌─────────────────────────────────────────────┐
│              WoundAI System                 │
│                                             │
│  ┌──────────────┐    ┌────────────────────┐ │
│  │   Frontend   │───▶│   Flask REST API   │ │
│  │  (HTML/CSS/  │    │  localhost:5050    │ │
│  │   JS)        │◀───│                   │ │
│  └──────────────┘    └────────┬───────────┘ │
│                               │             │
│                    ┌──────────▼──────────┐  │
│                    │  WoundAI Model      │  │
│                    │  MobileNetV3-Small  │  │
│                    │  + OpenCV HSV       │  │
│                    │  Multi-task CNN     │  │
│                    └─────────────────────┘  │
│                                             │
│  All processing on-premise. Zero data sent. │
└─────────────────────────────────────────────┘
```

---

## Files

```
woundai/
├── model/
│   └── wound_model.py            ← PyTorch model + inference engine
├── api/
│   └── server.py                 ← Flask REST API (all endpoints)
├── frontend/
│   └── index.html                ← Clinical web UI
├── weights/
│   ├── wound_classifier.pth      ← Trained: 10-class wound type
│   └── wound_segmentation.pth    ← Trained: binary mask
├── data/                         ← Training datasets (not committed)
│   ├── wound_classification/     ← Kaggle ibrahimfateen
│   └── wound_segmentation/       ← Kaggle leoscode
├── train_classifier.py           ← Wound type training script
├── train_segmentation.py         ← Segmentation training script
├── evaluate.py                   ← Held-out evaluation, writes report
├── UHN_DATA_REQUEST.md           ← Data-access proposal for UHN
├── evaluation_report.md          ← Generated by evaluate.py
└── README.md
```

---

## Quick Start

```bash
# One-time setup
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install flask flask-cors "numpy<2" pillow "opencv-python<4.10" torch torchvision

# Run server
cd api && ../.venv/bin/python server.py
# Open http://localhost:5050
```

## Training

```bash
# Smoke run (3 epochs, frozen backbone, ~5 min CPU)
.venv/bin/python train_classifier.py --epochs 3 --freeze-backbone
.venv/bin/python train_segmentation.py --epochs 3 --freeze-backbone

# Full run (25 / 20 epochs, no freeze, ~6h CPU total)
.venv/bin/python train_classifier.py --full
.venv/bin/python train_segmentation.py --full

# Evaluate
.venv/bin/python evaluate.py    # writes evaluation_report.md
```

---

## Model Details

| Property         | Value                                   |
|------------------|-----------------------------------------|
| Architecture     | MobileNetV3-Small (multi-task)          |
| Input            | 224×224 RGB image                       |
| Backbone         | MobileNetV3-Small                       |
| Neck             | 2-layer FC (576→256→128)               |
| Task heads       | 6 (see below)                           |
| CV ensemble      | OpenCV HSV tissue color analysis        |
| Parameters       | ~2.5M (lightweight, mobile-ready)       |

### Output Heads
1. **Wound Stage** — Stage I/II/III/IV/Unstageable/DTI (6-class)
2. **Healing Status** — Healing / Stalled / Deteriorating (3-class)
3. **Tissue Composition** — Red%, Yellow%, Black% (regression, sums to 100)
4. **Dimensions** — Length cm, Width cm, Depth mm (regression)
5. **Infection Risk** — Low / Moderate / High (3-class)
6. **Deterioration Flag** — Binary (sigmoid)

### Tissue Analysis Ensemble
- **50% model output** (learned features)
- **50% OpenCV HSV** (rule-based color segmentation)
  - Red (granulation): HSV [0–15°, 160–180°] with saturation >60
  - Yellow (slough): HSV [15–40°]
  - Black (eschar): HSV value < 60

---

## API Endpoints

| Method | Endpoint                        | Description               |
|--------|---------------------------------|---------------------------|
| GET    | /api/health                     | System health check       |
| POST   | /api/analyze                    | Analyze wound image       |
| GET    | /api/history/{mrn}              | Patient wound history     |
| GET    | /api/alerts/{mrn}               | Get patient alerts        |
| POST   | /api/alerts/{id}/acknowledge    | Acknowledge alert         |
| POST   | /api/alerts/simulate            | Simulate a new alert      |
| POST   | /api/epic/push                  | Push data to Epic (FHIR)  |
| GET    | /api/export/csv                 | De-identified data export |

### Analyze Request
```json
POST /api/analyze
{
  "image": "<base64 image string>",
  "mrn": "MRN-847291",
  "wound_type": "Pressure Injury",
  "location": "Sacrum",
  "clinician_notes": "Optional notes"
}
```

---

## Training on Your Own Data

Collect labelled wound images and create annotations:

```python
annotations = [
  {
    "image_path": "data/wound001.jpg",
    "stage_idx": 2,           # Stage III = index 2
    "healing_idx": 1,         # Stalled = index 1
    "tissue": [0.6, 0.3, 0.1],# R, Y, B fractions
    "dims": [3.4, 2.5, 4.2],  # L cm, W cm, Depth mm
    "infection_idx": 0,       # Low = 0
    "deterioration": 0        # 0 or 1
  },
  # ... 500+ images recommended
]

from model.wound_model import train_model
train_model(annotations, "weights/wound_model.pth", epochs=30)
```

Reload trained weights:
```python
analyzer = WoundAnalyzer(weights_path="weights/wound_model.pth")
```

---

## PHIPA Compliance Notes

- ✅ No patient images stored to disk
- ✅ No data sent to external APIs
- ✅ MRN stored only in memory (replace with encrypted DB)
- ✅ Research export removes all PII
- ✅ Audit log uses hashed MRN only
- ✅ Deploy on AWS ca-central-1 for Canadian data residency

---

## Production Deployment (AWS ca-central-1)

```bash
# Docker
docker build -t woundai .
docker run -p 5050:5050 woundai

# Or on EC2 with Nginx + Gunicorn
gunicorn -w 4 -b 0.0.0.0:5050 "api.server:app"
```

---

## Epic Integration (Production)

Replace the simulated Epic push with real HL7 FHIR R4 calls:
1. Register app in Epic App Orchard
2. Obtain OAuth2 client credentials
3. Use SMART on FHIR launch sequence
4. POST Observation resources to Epic FHIR endpoint

---

Built by: **Universal Health Hub (Empower People Talent Inc.)**
For: **University Health Network RFI #2526-552**

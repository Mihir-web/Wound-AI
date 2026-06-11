# Data Access Request — WoundAI Clinical Validation

**Requestor:** Universal Health Hub (Empower People Talent Inc.)
**Project:** WoundAI — On-premise wound assessment platform for UHN
**Reference:** RFI #2526-552
**Status:** v2 model trained on public data; clinical labels needed to complete the model

---

## What we have today

A locally-hosted, PHIPA-compliant wound assessment system with two heads trained
on public Kaggle wound datasets:

| Capability | Training data | Status |
|---|---|---|
| **Wound type classification** (10 classes: Pressure, Diabetic, Venous, Surgical, Burn, etc.) | 2,940 images | Trained, evaluated |
| **Wound segmentation** (binary mask → area, length, width) | 2,760 image/mask pairs | Trained, evaluated |
| OpenCV HSV tissue colour analysis (granulation / slough / necrotic %) | Rule-based, no training needed | Live |

See `evaluation_report.md` for current metrics on a held-out test set.

---

## What we *cannot* train on public data

Five clinically critical capabilities have no labelled data in any public source we could find. They are present in the code as placeholder ("DEMO") heads and clearly flagged in the API and UI as untrained — they will not be presented as predictions:

| Capability | Why public data is insufficient | What UHN data would unlock |
|---|---|---|
| **NPUAP staging** (Stage I / II / III / IV / Unstageable / DTI) | Public datasets are not staged | A real wound-staging classifier |
| **Healing trajectory** (Healing / Stalled / Deteriorating) | Requires longitudinal follow-up of the same wound | Patient-trajectory prediction |
| **Tissue composition learned segmentation** (red / yellow / black per pixel) | Public data has binary masks only | Per-pixel tissue segmentation that goes beyond rule-based colour |
| **Infection risk** | Requires pairing of image + clinical signs / swab results | Image-derived infection-risk flag |
| **Deterioration alert** | Requires longitudinal image series + outcome | Early-warning system on serial photographs |

---

## What we are requesting

A research-purposes data extract from UHN's wound-care archive, **fully de-identified before transfer**. The dataset has to carry the labels that public data cannot provide.

### Minimum viable cohort (Phase 1)

- **~500 patient encounters** with wound photographs
- **NPUAP stage** recorded by certified wound-care nurse for each photograph
- **Wound location** (sacrum, heel, etc.) — already captured in flow sheets
- **Date of capture** (relative to admission, not absolute) — for deterioration head

### Preferred cohort (Phase 2, longitudinal)

- **~150 patients followed through ≥3 serial assessments**
- Per-assessment: NPUAP stage, healing-status nurse note, dressing protocol, area measurements when recorded
- Optional but ideal: any wound-swab results paired with photo (infection head)

### What we explicitly do NOT need

- MRN, name, DOB, address — strip before transfer
- Full chart, prescription history, billing data
- Faces or any non-wound body imagery
- Audio or voice notes

### De-identification protocol we propose

1. Photographs cropped to wound only, EXIF stripped, no faces or tattoos visible
2. MRN replaced with random study ID before extract leaves UHN systems
3. Dates shifted by patient-specific random offset (preserves time intervals between captures, removes admission date)
4. All processing of the extract happens **on UHN-controlled infrastructure** — model training runs on a UHN VM in `ca-central-1` or on-premise. No data leaves UHN's network boundary.
5. At project end, the extract is destroyed; only model weights remain.

---

## What we will deliver back

- Model weights for the previously-DEMO heads (Stage / Healing / Infection / Deterioration), retrained on UHN data
- An evaluation report on a held-out UHN test set with per-class metrics, confusion matrix, and calibration analysis
- Code stays on-premise — no third-party APIs, no data egress
- A re-validated v3 model where every output is honestly labelled "trained on UHN data"

---

## Timeline (estimate, contingent on data delivery)

| Phase | Duration | Output |
|---|---|---|
| Data access agreement + REB | 4–8 weeks | Signed agreements, secure transfer channel |
| Phase 1 training (Stage head) | 2 weeks | Stage classifier with UHN-validated metrics |
| Phase 2 training (longitudinal heads) | 3–4 weeks | Healing + Deterioration heads |
| Clinical validation pilot | 4 weeks | Inter-rater agreement vs. wound-care nurse |
| Total | ~3–4 months | Production-ready v3 model |

---

## Realistic accuracy expectations

We are not promising 99%. State-of-the-art published wound staging models on
similarly-sized clinical datasets report **80–90% top-1 accuracy** with substantial
class imbalance (Stage I and DTI are rare). Our delivery target:

- Stage head: **≥80% top-1, ≥95% top-2**
- Healing trajectory: **≥75%** vs. nurse note
- Inter-rater agreement (model vs. wound-care nurse): **κ ≥ 0.65**

If those targets are not hit on UHN data, the heads stay flagged DEMO and we return
to data collection rather than ship a model that misleads clinicians.

---

## Contact

Empower People Talent Inc. — research collaboration channel
For technical implementation questions: see `README.md` and `model/wound_model.py`

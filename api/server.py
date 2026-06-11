"""
WoundAI REST API
University Health Network — PHIPA Compliant Backend
All processing happens locally — no data leaves the server.
"""

import sys
import os
import json
import base64
import hashlib
import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "model"))

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from wound_model import WoundAnalyzer
from patients_data import (
    PATIENTS, by_mrn, by_wound_id, patient_summary, org_analytics,
    add_wound, add_wound_photo, BODY_POSITIONS,
)
import db as photo_db

# ─── App Setup ───────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="../frontend", static_url_path="")
CORS(app)

WEIGHTS_DIR        = Path(__file__).parent.parent / "weights"
LEGACY_WEIGHTS     = WEIGHTS_DIR / "wound_model.pth"
CLASSIFIER_WEIGHTS = WEIGHTS_DIR / "wound_classifier.pth"
SEG_WEIGHTS        = WEIGHTS_DIR / "wound_segmentation.pth"

analyzer = WoundAnalyzer(
    weights_path       = str(LEGACY_WEIGHTS)     if LEGACY_WEIGHTS.exists()     else None,
    classifier_weights = str(CLASSIFIER_WEIGHTS) if CLASSIFIER_WEIGHTS.exists() else None,
    seg_weights        = str(SEG_WEIGHTS)        if SEG_WEIGHTS.exists()        else None,
)

# In-memory assessment log (replace with DB in production)
assessment_log = []

# Simulated wound history per patient
patient_history = {
    "MRN-847291": [
        {"date": "2026-05-01", "area_cm2": 8.4, "depth_mm": 4.2, "tissue_red_pct": 60,
         "tissue_yellow_pct": 30, "tissue_black_pct": 10, "healing_status": "Stalled",
         "wound_stage": "Stage III", "location": "Sacrum"},
        {"date": "2026-04-24", "area_cm2": 9.1, "depth_mm": 4.8, "tissue_red_pct": 50,
         "tissue_yellow_pct": 35, "tissue_black_pct": 15, "healing_status": "Deteriorating",
         "wound_stage": "Stage III", "location": "Sacrum"},
        {"date": "2026-04-17", "area_cm2": 8.7, "depth_mm": 4.5, "tissue_red_pct": 55,
         "tissue_yellow_pct": 32, "tissue_black_pct": 13, "healing_status": "Stalled",
         "wound_stage": "Stage III", "location": "Sacrum"},
        {"date": "2026-04-10", "area_cm2": 10.2, "depth_mm": 5.5, "tissue_red_pct": 40,
         "tissue_yellow_pct": 42, "tissue_black_pct": 18, "healing_status": "Deteriorating",
         "wound_stage": "Stage III", "location": "Sacrum"},
        {"date": "2026-04-03", "area_cm2": 10.8, "depth_mm": 5.8, "tissue_red_pct": 35,
         "tissue_yellow_pct": 45, "tissue_black_pct": 20, "healing_status": "Deteriorating",
         "wound_stage": "Stage III", "location": "Sacrum"},
    ]
}

# Alerts store
alerts_store = [
    {"id": 1, "severity": "danger", "title": "Wound deterioration ≥5% detected",
     "detail": "Surface area increased from 8.4 to 9.1 cm² between Apr 24–May 1. Reassessment required.",
     "time": "Today 08:14", "role": "Wound Care Team", "acknowledged": False, "mrn": "MRN-847291"},
    {"id": 2, "severity": "warning", "title": "Healing stalled — 14 consecutive days",
     "detail": "No measurable improvement across 2 consecutive assessments. Protocol review recommended.",
     "time": "Apr 24 09:30", "role": "Attending Physician", "acknowledged": False, "mrn": "MRN-847291"},
    {"id": 3, "severity": "info", "title": "Dressing change due",
     "detail": "Foam dressing applied Apr 28. 72h change interval reached.",
     "time": "May 1 06:00", "role": "Bedside Nurse", "acknowledged": True, "mrn": "MRN-847291"},
]
next_alert_id = 4


# ─── Health Check ────────────────────────────────────────────────────────────

@app.route("/api/health")
def health():
    return jsonify({
        "status":    "online",
        "model":     "WoundAI-v2.0",
        "device":    analyzer.device,
        "phipa":     True,
        "classifier_trained":   analyzer.classifier_trained,
        "segmentation_trained": analyzer.segmentation_trained,
        "timestamp": datetime.datetime.now().isoformat(),
    })


# ─── Analyze Wound Image ─────────────────────────────────────────────────────

@app.route("/api/analyze", methods=["POST"])
def analyze():
    """
    POST /api/analyze
    Body (JSON):
    {
      "image":           "<base64 encoded image>",
      "thermal_image":   "<base64 encoded thermal image (optional)>",
      "mrn":             "MRN-847291",
      "wound_type":      "Pressure Injury",
      "location":        "Sacrum",
      "clinician_notes": "...",
      "clinician_role":  "bedside_nurse | wound_care_team | physician | cns",
      "deterioration_threshold_pct": 5
    }

    PHIPA note: image bytes are processed in memory only.
    No image data is written to disk or logged.
    """
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No image provided"}), 400

    image_data         = data["image"]
    thermal_data       = data.get("thermal_image")
    fluorescence_data  = data.get("fluorescence_image")
    capture_source     = data.get("capture_source", "camera")
    device_make        = data.get("device_make", "iPad/Mobile")
    mrn                = data.get("mrn", "UNKNOWN")
    clinician_role     = data.get("clinician_role", "unknown")
    threshold_pct      = float(data.get("deterioration_threshold_pct") or 5)

    try:
        result = analyzer.analyze(image_data)
    except Exception as e:
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500

    # Echo capture source so audit log + UI know where the image came from
    result["capture_source"] = capture_source
    result["device_make"]    = device_make

    # ── Optional thermal image hot-spot detection (rule-based) ──
    if thermal_data:
        try:
            result["thermal"] = _analyze_thermal(thermal_data)
        except Exception as e:
            result["thermal"] = {"error": f"Thermal analysis failed: {e}"}

    # ── Optional MolecuLight fluorescence-image bacterial signal ──
    if fluorescence_data:
        try:
            result["fluorescence"] = _analyze_fluorescence(fluorescence_data)
        except Exception as e:
            result["fluorescence"] = {"error": f"Fluorescence analysis failed: {e}"}

    # Echo thresholds + role used so the audit log captures it
    result["deterioration_threshold_pct"] = threshold_pct
    result["clinician_role"]              = clinician_role

    # Check deterioration against history using configured threshold
    history = patient_history.get(mrn, [])
    if history and result["area_cm2"]:
        last_area = history[0]["area_cm2"]
        if last_area > 0:
            change_pct = abs(result["area_cm2"] - last_area) / last_area * 100
            result["area_change_pct"] = round(change_pct, 1)
            if change_pct >= threshold_pct:
                result["deterioration_flag"] = True
                _create_auto_alert(mrn, change_pct, result, threshold_pct)

    # Store in assessment log (no image stored — PHIPA)
    log_entry = {
        "timestamp":   datetime.datetime.now().isoformat(),
        "mrn_hash":    hashlib.sha256(mrn.encode()).hexdigest()[:12],  # anonymized
        "wound_type":  data.get("wound_type", "Unknown"),
        "location":    data.get("location", "Unknown"),
        "area_cm2":    result["area_cm2"],
        "healing_status": result["healing_status"],
        "wound_stage": result["wound_stage"],
    }
    assessment_log.append(log_entry)

    # Add to history
    if mrn in patient_history:
        patient_history[mrn].insert(0, {
            "date":           datetime.date.today().isoformat(),
            "area_cm2":       result["area_cm2"],
            "depth_mm":       result["depth_mm"],
            "tissue_red_pct": result["tissue_red_pct"],
            "tissue_yellow_pct": result["tissue_yellow_pct"],
            "tissue_black_pct":  result["tissue_black_pct"],
            "healing_status": result["healing_status"],
            "wound_stage":    result["wound_stage"],
            "location":       data.get("location", "Unknown"),
        })

    return jsonify(result)


# ─── Patient History ──────────────────────────────────────────────────────────

@app.route("/api/history/<mrn>")
def get_history(mrn):
    history = patient_history.get(mrn, [])
    if not history:
        return jsonify({"error": "No history found"}), 404

    # Compute summary stats
    areas  = [h["area_cm2"]  for h in history if h.get("area_cm2")]
    depths = [h["depth_mm"]  for h in history if h.get("depth_mm")]
    area_change = round(
        (areas[-1] - areas[0]) / areas[-1] * 100, 1
    ) if len(areas) >= 2 else 0

    return jsonify({
        "mrn":        mrn,
        "history":    history,
        "summary": {
            "total_assessments": len(history),
            "days_monitored":    (datetime.date.today() - datetime.date.fromisoformat(history[-1]["date"])).days if history else 0,
            "area_change_pct":   area_change,
            "avg_depth_mm":      round(sum(depths) / len(depths), 1) if depths else 0,
            "latest_status":     history[0]["healing_status"] if history else "Unknown",
        }
    })


# ─── Alerts ──────────────────────────────────────────────────────────────────

@app.route("/api/alerts/<mrn>")
def get_alerts(mrn):
    """
    Optional query param: ?role=bedside_nurse|wound_care_team|physician|cns
    Filters alerts by recipient role. UHN req: "Are alerts role-based?"
    """
    role_param = request.args.get("role", "").strip().lower()
    role_map = {
        "bedside_nurse":   "Bedside Nurse",
        "wound_care_team": "Wound Care Team",
        "physician":       "Attending Physician",
        "cns":             "Wound Care Team",   # CNS sees wound-care alerts
    }
    target_role = role_map.get(role_param)

    mrn_alerts = [a for a in alerts_store if a.get("mrn") == mrn]
    if target_role:
        mrn_alerts = [a for a in mrn_alerts if a.get("role") == target_role]

    active = sum(1 for a in mrn_alerts if not a["acknowledged"])
    return jsonify({
        "alerts":       mrn_alerts,
        "active_count": active,
        "role_filter":  target_role or "all",
    })


@app.route("/api/alerts/<int:alert_id>/acknowledge", methods=["POST"])
def acknowledge_alert(alert_id):
    for a in alerts_store:
        if a["id"] == alert_id:
            a["acknowledged"] = True
            return jsonify({"ok": True})
    return jsonify({"error": "Alert not found"}), 404


@app.route("/api/alerts/simulate", methods=["POST"])
def simulate_alert():
    global next_alert_id
    data = request.get_json() or {}
    mrn  = data.get("mrn", "MRN-847291")

    templates = [
        {"severity": "warning", "title": "Infection signs detected", "detail": "Elevated yellow tissue (>40%) and increased exudate noted. Wound swab recommended.", "role": "Wound Care Team"},
        {"severity": "info",    "title": "Next assessment due",      "detail": "72-hour post-dressing change assessment due today.", "role": "Bedside Nurse"},
        {"severity": "warning", "title": "Pain score elevated",      "detail": "Patient reported pain score 7/10 at wound site. Review analgesic protocol.", "role": "Attending Physician"},
        {"severity": "danger",  "title": "Necrotic tissue increase",  "detail": "Black tissue increased >10% since last assessment. Surgical debridement consult recommended.", "role": "Wound Care Team"},
    ]
    import random
    template = random.choice(templates)
    alert = {
        "id":           next_alert_id,
        "severity":     template["severity"],
        "title":        template["title"],
        "detail":       template["detail"],
        "time":         "Just now",
        "role":         template["role"],
        "acknowledged": False,
        "mrn":          mrn,
    }
    alerts_store.insert(0, alert)
    next_alert_id += 1
    return jsonify(alert)


# ─── Epic Sync ────────────────────────────────────────────────────────────────

@app.route("/api/epic/push", methods=["POST"])
def epic_push():
    """
    SIMULATED Epic HL7 FHIR R4 push.
    In production: integrate with Epic FHIR R4 API using SMART-on-FHIR OAuth2.

    Accepts:
      mrn:             patient MRN
      clinician_role:  who is pushing
      overrides:       dict of fields the clinician edited from the AI output
      final_values:    merged AI + override (the values actually written to Epic)
    The audit log records overrides explicitly so any deviation from AI output is traceable.
    """
    data            = request.get_json() or {}
    mrn             = data.get("mrn", "MRN-847291")
    role            = data.get("clinician_role", "unknown")
    overrides       = data.get("overrides") or {}
    final           = data.get("final_values") or {}

    # Fall back to history if final_values were not supplied
    if not final:
        history = patient_history.get(mrn, [])
        final   = history[0] if history else {}

    fhir_resource = {
        "resourceType":      "Observation",
        "id":                f"wound-{mrn}-{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}",
        "status":            "final",
        "code":              {"text": "Wound Assessment"},
        "subject":           {"reference": f"Patient/{mrn}"},
        "effectiveDateTime": datetime.datetime.now().isoformat(),
        "performer":         [{"display": role}],
        "component": [
            {"code": {"text": "Wound Type"},            "valueString":    final.get("wound_type")},
            {"code": {"text": "Wound Area"},            "valueQuantity":  {"value": final.get("area_cm2"),    "unit": "cm2"}},
            {"code": {"text": "Wound Length"},          "valueQuantity":  {"value": final.get("length_cm"),   "unit": "cm"}},
            {"code": {"text": "Wound Width"},           "valueQuantity":  {"value": final.get("width_cm"),    "unit": "cm"}},
            {"code": {"text": "Wound Depth"},           "valueQuantity":  {"value": final.get("depth_mm"),    "unit": "mm"}},
            {"code": {"text": "Granulation Tissue %"},  "valueQuantity":  {"value": final.get("tissue_red_pct"),    "unit": "%"}},
            {"code": {"text": "Slough Tissue %"},       "valueQuantity":  {"value": final.get("tissue_yellow_pct"), "unit": "%"}},
            {"code": {"text": "Necrotic Tissue %"},     "valueQuantity":  {"value": final.get("tissue_black_pct"),  "unit": "%"}},
            {"code": {"text": "Wound Stage"},           "valueString":    final.get("wound_stage")},
            {"code": {"text": "Healing Status"},        "valueString":    final.get("healing_status")},
            {"code": {"text": "Infection Risk"},        "valueString":    final.get("infection_risk")},
            {"code": {"text": "Wound Temperature"},     "valueQuantity":  {"value": final.get("wound_temperature_c"), "unit": "Cel"}},
        ]
    }

    audit_entry = {
        "timestamp":      datetime.datetime.now().isoformat(),
        "mrn_hash":       hashlib.sha256(mrn.encode()).hexdigest()[:12],
        "clinician_role": role,
        "override_count": len(overrides),
        "overrides":      list(overrides.keys()),
        "fhir_id":        fhir_resource["id"],
        "simulated":      True,
    }
    assessment_log.append(audit_entry)

    return jsonify({
        "success":          True,
        "simulated":        True,
        "epic_endpoint":    "(Epic FHIR R4 OAuth not configured — this is a simulated push)",
        "fhir_resource_id": fhir_resource["id"],
        "fields_pushed":    len(fhir_resource["component"]),
        "override_count":   len(overrides),
        "overrides":        list(overrides.keys()),
        "clinician_role":   role,
        "timestamp":        datetime.datetime.now().isoformat(),
        "message":          "Simulated Epic flowsheet update — no live Epic connection.",
    })


# ─── Research Export ──────────────────────────────────────────────────────────

@app.route("/api/export/csv")
def export_csv():
    """De-identified data export for research — PHIPA compliant."""
    from flask import Response
    rows = ["date,area_cm2,depth_mm,red_pct,yellow_pct,black_pct,stage,healing_status"]
    for mrn_data in patient_history.values():
        for h in mrn_data:
            rows.append(
                f"{h['date']},{h.get('area_cm2','')},{h.get('depth_mm','')},{h.get('tissue_red_pct','')},{h.get('tissue_yellow_pct','')},{h.get('tissue_black_pct','')},{h.get('wound_stage','')},{h.get('healing_status','')}"
            )
    return Response(
        "\n".join(rows),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=wound_data_deidentified.csv"}
    )


# ─── Internal helpers ─────────────────────────────────────────────────────────

def _create_auto_alert(mrn, change_pct, result, threshold_pct=5):
    global next_alert_id
    alert = {
        "id":           next_alert_id,
        "severity":     "danger",
        "title":        f"Wound deterioration {round(change_pct, 1)}% detected",
        "detail":       (f"Wound area change of {round(change_pct,1)}% exceeds the configured "
                         f"{threshold_pct:.0f}% threshold. Wound type: {result.get('wound_type','?')}. "
                         f"Immediate reassessment and care team notification required."),
        "time":         datetime.datetime.now().strftime("%b %d %H:%M"),
        "role":         "Wound Care Team",
        "acknowledged": False,
        "mrn":          mrn,
        "threshold_pct": threshold_pct,
    }
    alerts_store.insert(0, alert)
    next_alert_id += 1


def _analyze_fluorescence(b64_data):
    """
    Rule-based bacterial-signal detection on a MolecuLight fluorescence image.

    The MolecuLight i:X / DX captures a violet-light induced fluorescence image:
      * Red signal (porphyrin)  → S. aureus, E. coli, Enterobacter, Klebsiella, etc.
      * Cyan/teal signal        → Pseudomonas aeruginosa
    Background tissue fluoresces green.

    We segment the image in HSV space and report the % area covered by each
    bacterial signal class. This is a *deterministic* visual analysis — it is
    not a clinical diagnosis. A trained MolecuLight-specific model would replace
    this in production with vendor-validated classification.

    NOTE: This implementation is for upload-and-analyze workflow only. WoundAI
    is not affiliated with MolecuLight Inc. Production deployments should use
    MolecuLight's authenticated DX cloud API to retrieve paired captures
    directly, with vendor-validated FL processing.
    """
    import base64 as _b64, io as _io
    from PIL import Image as _Image
    import numpy as _np
    import cv2 as _cv2

    payload = b64_data.split(",", 1)[1] if b64_data.startswith("data:") else b64_data
    img_bytes = _b64.b64decode(payload)
    arr = _np.frombuffer(img_bytes, _np.uint8)
    img_bgr = _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
    if img_bgr is None:
        return {"error": "Could not decode fluorescence image"}

    hsv = _cv2.cvtColor(img_bgr, _cv2.COLOR_BGR2HSV)
    total = img_bgr.shape[0] * img_bgr.shape[1]

    # Red porphyrin signal — wraps around the hue circle, requires high saturation
    red1 = _cv2.inRange(hsv, _np.array([0,   90, 70]),  _np.array([12, 255, 255]))
    red2 = _cv2.inRange(hsv, _np.array([165, 90, 70]),  _np.array([180, 255, 255]))
    red_mask = _cv2.bitwise_or(red1, red2)
    red_pct = round(float(red_mask.sum() > 0) and float((red_mask > 0).sum()) / total * 100, 2)

    # Cyan / teal Pseudomonas signal
    cyan_mask = _cv2.inRange(hsv, _np.array([80, 80, 70]),  _np.array([100, 255, 255]))
    cyan_pct = round(float((cyan_mask > 0).sum()) / total * 100, 2)

    # Healthy green tissue fluorescence — the rest of the FL image
    green_mask = _cv2.inRange(hsv, _np.array([40, 40, 40]), _np.array([80, 255, 255]))
    green_pct = round(float((green_mask > 0).sum()) / total * 100, 2)

    # Interpretation thresholds (literature-style heuristic, NOT validated)
    # Reference: MolecuLight publications suggest >5% red signal warrants
    # consideration of bacterial burden. Used here for demo guidance only.
    red_burden = "low"
    if   red_pct >= 5:  red_burden = "high"
    elif red_pct >= 1:  red_burden = "moderate"
    pseud_likely = cyan_pct >= 0.5

    interpretation = []
    if red_burden == "high":
        interpretation.append(f"Significant red fluorescence ({red_pct}% of image) — porphyrin-producing bacteria likely present.")
    elif red_burden == "moderate":
        interpretation.append(f"Moderate red fluorescence ({red_pct}%) — consider bacterial burden.")
    else:
        interpretation.append("No significant red fluorescence detected.")
    if pseud_likely:
        interpretation.append(f"Cyan signal ({cyan_pct}%) suggests Pseudomonas aeruginosa.")

    return {
        "device":            "MolecuLight (FL image, manual upload)",
        "red_signal_pct":    red_pct,
        "cyan_signal_pct":   cyan_pct,
        "green_tissue_pct":  green_pct,
        "red_bacterial_burden": red_burden,
        "pseudomonas_likely":   pseud_likely,
        "interpretation":    " ".join(interpretation),
        "method":            "rule-based HSV segmentation (not a vendor-validated model)",
        "note":              "Quantitative fluorescence signal estimate; not a clinical diagnosis.",
    }


def _analyze_thermal(b64_data):
    """
    Lightweight, rule-based hot-spot detection on an optional thermal image.
    No model is trained on thermal data publicly; this returns measurable
    metrics (mean luminance, hot-spot %, bounding box) that can be charted
    over time. Documented as estimate-only in the API response.
    """
    import base64 as _b64
    import io as _io
    from PIL import Image as _Image
    import numpy as _np

    payload = b64_data.split(",", 1)[1] if b64_data.startswith("data:") else b64_data
    img = _Image.open(_io.BytesIO(_b64.b64decode(payload))).convert("L")
    arr = _np.asarray(img.resize((224, 224)))

    mean_l = float(arr.mean())
    p95    = float(_np.percentile(arr, 95))
    # "Hot spots" = pixels above the 90th percentile of the image
    thresh = float(_np.percentile(arr, 90))
    hot    = (arr >= thresh).astype(_np.uint8)
    hot_pct = float(hot.sum()) / hot.size * 100

    # Heat differential heuristic — high p95 vs mean implies a localized warm region
    differential = round(p95 - mean_l, 1)

    return {
        "mean_luminance":       round(mean_l, 1),
        "p95_luminance":        round(p95, 1),
        "heat_differential":    differential,
        "hot_spot_pct":         round(hot_pct, 1),
        "interpretation":       (
            "Localized warm region detected — review for inflammation/infection."
            if differential > 30 else
            "No marked heat differential vs surrounding tissue."
        ),
        "method": "rule-based (no trained thermal model)",
        "note":   "Quantitative trend value; not a clinical infection diagnosis.",
    }


# ─── Patient Roster (Demo) ────────────────────────────────────────────────────

@app.route("/api/patients")
def list_patients():
    """List all patients with summary info, optionally filtered by ward / search query."""
    q     = (request.args.get("q") or "").lower().strip()
    ward  = (request.args.get("ward") or "").strip()
    summaries = [patient_summary(p) for p in PATIENTS]
    if q:
        summaries = [s for s in summaries
                     if q in s["first_name"].lower()
                     or q in s["last_name"].lower()
                     or q in s["mrn"].lower()]
    if ward:
        summaries = [s for s in summaries if s["ward"] == ward]
    wards = sorted(set(p["ward"] for p in PATIENTS))
    return jsonify({"patients": summaries, "wards": wards, "total": len(summaries)})


@app.route("/api/patients/<mrn>/full")
def patient_full(mrn):
    """Full patient detail including all wounds and their histories."""
    p = by_mrn(mrn)
    if not p:
        return jsonify({"error": "Patient not found"}), 404
    return jsonify(p)


@app.route("/api/wounds/<wound_id>")
def wound_detail(wound_id):
    """Single wound with full history (omits photo blobs — use /photos)."""
    p, w = by_wound_id(wound_id)
    if not w:
        return jsonify({"error": "Wound not found"}), 404
    # Strip photo b64 from main payload to keep it light; expose count + ids
    light_w = {k: v for k, v in w.items() if k != "photos"}
    light_w["photo_count"] = len(w["photos"])
    light_w["photo_ids"]   = [ph["id"] for ph in w["photos"]]
    return jsonify({
        "patient": {"mrn": p["mrn"], "name": f"{p['first_name']} {p['last_name']}", "age": p["age"], "sex": p["sex"]},
        "wound":   light_w,
    })


@app.route("/api/wounds/<wound_id>/photos")
def wound_photos(wound_id):
    """
    All photos saved for a wound, newest first.
    Merges seed thumbnails (in-memory) with user-captured photos (SQLite).
    """
    p, w = by_wound_id(wound_id)
    if not w:
        return jsonify({"error": "Wound not found"}), 404
    seed   = list(w.get("photos", []))               # synthetic thumbnails
    stored = photo_db.list_photos(wound_id)          # persisted captures
    merged = stored + seed
    merged.sort(key=lambda ph: ph["date"], reverse=True)
    return jsonify({"wound_id": wound_id, "photos": merged, "count": len(merged),
                    "seed_count": len(seed), "stored_count": len(stored)})


@app.route("/api/wounds/<wound_id>/photos", methods=["POST"])
def wound_photo_add(wound_id):
    """
    Save a new photo to the wound's gallery. Persisted to SQLite so it survives
    server restart. PHIPA note: data lives only on this server's local DB.
    """
    data = request.get_json() or {}
    img  = data.get("image")
    if not img:
        return jsonify({"error": "No image provided"}), 400
    p, w = by_wound_id(wound_id)
    if not w:
        return jsonify({"error": "Wound not found"}), 404
    photo = photo_db.save_photo(wound_id, img, data.get("meta"))
    return jsonify({"ok": True, "photo": {"id": photo["id"], "date": photo["date"]}})


@app.route("/api/patients/<mrn>/wounds", methods=["POST"])
def patient_add_wound(mrn):
    """
    Create a brand-new wound for a patient. Body: {type, location, stage?}.
    Returns the new wound dict.
    """
    data = request.get_json() or {}
    wtype    = data.get("type", "Pressure Wounds")
    location = data.get("location")
    if not location:
        return jsonify({"error": "location required"}), 400
    try:
        w = add_wound(mrn, wtype, location, stage=data.get("stage", "Stage I"))
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    return jsonify({"ok": True, "wound": w})


@app.route("/api/body-positions")
def body_positions():
    """Return the canonical anatomical positions used by the body diagram."""
    return jsonify(BODY_POSITIONS)


@app.route("/api/emr/moleculight/<mrn>")
def emr_fetch_moleculight(mrn):
    """
    Fetch the most recent MolecuLight capture for this patient from the EMR.

    Production architecture:
        MolecuLight i:X / DX captures WL + FL pair → device exports to Epic
        via DICOM-WADO (modality code XC, custom MolecuLight tags) or via
        DocumentReference under Epic Media Manager. WoundAI queries Epic FHIR
        for the latest matching study and pulls both images for analysis.

    v2 status (this endpoint):
        Returns a *simulated* MolecuLight WL + FL pair for the requested
        patient. Real EMR fetch requires:
          1. SMART-on-FHIR OAuth credentials (UHN side)
          2. Epic FHIR DocumentReference query by patient + modality
          3. Vendor-supplied DICOM tags / custom Epic flowsheet codes for
             MolecuLight images
    """
    p = by_mrn(mrn)
    if not p:
        return jsonify({"error": "Patient not found"}), 404

    import base64 as _b64, io as _io
    from PIL import Image as _Image, ImageDraw as _ImageDraw
    import random as _r
    _r.seed(hash(mrn) & 0xFFFFFFFF)

    # ── Synthesize a white-light wound photo ──
    wl = _Image.new("RGB", (320, 320), (220, 200, 195))
    d  = _ImageDraw.Draw(wl)
    for y in range(320):
        d.line([(0, y), (320, y)], fill=(228 - y // 10, 205 - y // 10, 200 - y // 12))
    # Simulated wound shape
    cx, cy = 160 + _r.randint(-10, 10), 160 + _r.randint(-10, 10)
    rx, ry = 60 + _r.randint(-10, 10), 50 + _r.randint(-10, 10)
    d.ellipse([cx-rx-4, cy-ry-4, cx+rx+4, cy+ry+4], fill=(50, 30, 30))
    d.ellipse([cx-rx,   cy-ry,   cx+rx,   cy+ry],   fill=(170, 120, 60))
    d.ellipse([cx-rx//2, cy-ry//2, cx+rx//2, cy+ry//2], fill=(160, 50, 45))
    wl_buf = _io.BytesIO(); wl.save(wl_buf, "JPEG", quality=82)
    wl_b64 = _b64.b64encode(wl_buf.getvalue()).decode("ascii")

    # ── Synthesize a matching fluorescence image (violet light, green tissue,
    # red porphyrin blob, optional cyan Pseudomonas patch) ──
    fl = _Image.new("RGB", (320, 320), (35, 95, 55))   # green tissue base
    d  = _ImageDraw.Draw(fl)
    for y in range(320):
        d.line([(0, y), (320, y)], fill=(30 + y // 18, 95 + y // 22, 55 + y // 30))
    # Red porphyrin signal — varying intensity per patient (deterministic by mrn)
    has_red = _r.random() > 0.25
    if has_red:
        red_radius = _r.randint(18, 38)
        d.ellipse([cx - red_radius, cy - red_radius, cx + red_radius, cy + red_radius],
                  fill=(190, 35, 35))
    has_cyan = _r.random() > 0.6
    if has_cyan:
        cx2, cy2 = cx - _r.randint(20, 50), cy - _r.randint(20, 50)
        d.ellipse([cx2 - 12, cy2 - 12, cx2 + 12, cy2 + 12], fill=(40, 200, 200))
    fl_buf = _io.BytesIO(); fl.save(fl_buf, "JPEG", quality=82)
    fl_b64 = _b64.b64encode(fl_buf.getvalue()).decode("ascii")

    captured_at = (datetime.datetime.now() -
                   datetime.timedelta(hours=_r.randint(1, 18))).isoformat()

    return jsonify({
        "ok":             True,
        "mrn":            mrn,
        "wl_image_b64":   "data:image/jpeg;base64," + wl_b64,
        "fl_image_b64":   "data:image/jpeg;base64," + fl_b64,
        "captured_at":    captured_at,
        "device_make":    "MolecuLight",
        "device_model":   "i:X DX",
        "device_id":      f"MOLE-DX-{abs(hash(mrn)) % 10000:04d}",
        "study_uid":      f"1.2.840.113619.2.55.{abs(hash(mrn)) % 1_000_000:06d}",
        "source":         "EMR (Epic FHIR DocumentReference)",
        "simulated":      True,
        "note":           ("Simulated MolecuLight fetch. Production deployments "
                           "use SMART-on-FHIR OAuth to query Epic for the most recent "
                           "MolecuLight study (DICOM-WADO or DocumentReference)."),
    })


@app.route("/api/analytics/dashboard")
def analytics_dashboard():
    """Org-level analytics for the Dashboard page."""
    return jsonify(org_analytics())


# ─── Serve Frontend ──────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("../frontend", "index.html")


if __name__ == "__main__":
    print("=" * 55)
    print("  WoundAI API Server")
    print("  http://localhost:5050")
    print("  PHIPA Compliant — All processing local")
    print("=" * 55)
    app.run(host="0.0.0.0", port=5050, debug=False)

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

# ─── App Setup ───────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="../frontend", static_url_path="")
CORS(app)

WEIGHTS_PATH = Path(__file__).parent.parent / "weights" / "wound_model.pth"
analyzer = WoundAnalyzer(
    weights_path=str(WEIGHTS_PATH) if WEIGHTS_PATH.exists() else None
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
        "model":     "WoundAI-v1.0",
        "device":    analyzer.device,
        "phipa":     True,
        "timestamp": datetime.datetime.now().isoformat(),
    })


# ─── Analyze Wound Image ─────────────────────────────────────────────────────

@app.route("/api/analyze", methods=["POST"])
def analyze():
    """
    POST /api/analyze
    Body (JSON):
    {
      "image":    "<base64 encoded image>",
      "mrn":      "MRN-847291",
      "wound_type":    "Pressure Injury",
      "location":      "Sacrum",
      "clinician_notes": "..."
    }

    PHIPA note: image bytes are processed in memory only.
    No image data is written to disk or logged.
    """
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No image provided"}), 400

    image_data = data["image"]
    mrn        = data.get("mrn", "UNKNOWN")

    try:
        result = analyzer.analyze(image_data)
    except Exception as e:
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500

    # Check deterioration against history
    history = patient_history.get(mrn, [])
    if history and result["area_cm2"]:
        last_area = history[0]["area_cm2"]
        if last_area > 0:
            change_pct = abs(result["area_cm2"] - last_area) / last_area * 100
            if change_pct >= 5:
                result["deterioration_flag"] = True
                result["area_change_pct"] = round(change_pct, 1)
                _create_auto_alert(mrn, change_pct, result)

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
    mrn_alerts = [a for a in alerts_store if a.get("mrn") == mrn]
    active = sum(1 for a in mrn_alerts if not a["acknowledged"])
    return jsonify({"alerts": mrn_alerts, "active_count": active})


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
    Simulate Epic HL7 FHIR push.
    In production: integrate with Epic FHIR R4 API using OAuth2.
    """
    data = request.get_json() or {}
    mrn  = data.get("mrn", "MRN-847291")

    history = patient_history.get(mrn, [])
    latest  = history[0] if history else {}

    fhir_resource = {
        "resourceType":    "Observation",
        "id":              f"wound-{mrn}-{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}",
        "status":          "final",
        "code":            {"text": "Wound Assessment"},
        "subject":         {"reference": f"Patient/{mrn}"},
        "effectiveDateTime": datetime.datetime.now().isoformat(),
        "component": [
            {"code": {"text": "Wound Area"},           "valueQuantity": {"value": latest.get("area_cm2"),    "unit": "cm2"}},
            {"code": {"text": "Wound Depth"},           "valueQuantity": {"value": latest.get("depth_mm"),   "unit": "mm"}},
            {"code": {"text": "Granulation Tissue %"},  "valueQuantity": {"value": latest.get("tissue_red_pct"),    "unit": "%"}},
            {"code": {"text": "Slough Tissue %"},       "valueQuantity": {"value": latest.get("tissue_yellow_pct"), "unit": "%"}},
            {"code": {"text": "Necrotic Tissue %"},     "valueQuantity": {"value": latest.get("tissue_black_pct"),  "unit": "%"}},
            {"code": {"text": "Wound Stage"},           "valueString":   latest.get("wound_stage")},
            {"code": {"text": "Healing Status"},        "valueString":   latest.get("healing_status")},
        ]
    }

    return jsonify({
        "success": True,
        "fhir_resource_id":  fhir_resource["id"],
        "fields_pushed":     len(fhir_resource["component"]),
        "timestamp":         datetime.datetime.now().isoformat(),
        "message":           "Wound flowsheet updated successfully in Epic.",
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

def _create_auto_alert(mrn, change_pct, result):
    global next_alert_id
    alert = {
        "id":           next_alert_id,
        "severity":     "danger",
        "title":        f"Wound deterioration {round(change_pct, 1)}% detected",
        "detail":       f"Wound area change of {round(change_pct,1)}% exceeds the 5% threshold. Stage: {result['wound_stage']}. Immediate reassessment and care team notification required.",
        "time":         datetime.datetime.now().strftime("%b %d %H:%M"),
        "role":         "Wound Care Team",
        "acknowledged": False,
        "mrn":          mrn,
    }
    alerts_store.insert(0, alert)
    next_alert_id += 1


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

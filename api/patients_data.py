"""
Simulated patient roster for WoundAI demo.

This file contains fake but realistic patient data — names, MRNs, wounds,
longitudinal histories — for UI demonstration. In production, this is replaced
by Epic FHIR Patient + Observation resources fetched at runtime.

DEMO DATA. No real PHI.
"""

from datetime import date, timedelta


# Anatomical position presets — coordinates on the 200x420 body SVG
# (anterior view = left half, posterior view = right half)
BODY_POSITIONS = {
    # Anterior (front)
    "Forehead":       {"view": "anterior", "x": 100, "y": 28},
    "Left Shoulder":  {"view": "anterior", "x": 75,  "y": 90},
    "Right Shoulder": {"view": "anterior", "x": 125, "y": 90},
    "Chest":          {"view": "anterior", "x": 100, "y": 135},
    "Abdomen":        {"view": "anterior", "x": 100, "y": 175},
    "Left Hip":       {"view": "anterior", "x": 82,  "y": 215},
    "Right Hip":      {"view": "anterior", "x": 118, "y": 215},
    "Left Forearm":   {"view": "anterior", "x": 53,  "y": 195},
    "Right Forearm":  {"view": "anterior", "x": 147, "y": 195},
    "Left Knee":      {"view": "anterior", "x": 86,  "y": 305},
    "Right Knee":     {"view": "anterior", "x": 114, "y": 305},
    "Left Ankle":     {"view": "anterior", "x": 86,  "y": 380},
    "Right Ankle":    {"view": "anterior", "x": 114, "y": 380},
    "Left Foot":      {"view": "anterior", "x": 86,  "y": 405},
    "Right Foot":     {"view": "anterior", "x": 114, "y": 405},
    # Posterior (back)
    "Upper Back":     {"view": "posterior", "x": 100, "y": 110},
    "Lower Back":     {"view": "posterior", "x": 100, "y": 180},
    "Sacrum / Coccyx":{"view": "posterior", "x": 100, "y": 230},
    "Left Buttock":   {"view": "posterior", "x": 84,  "y": 245},
    "Right Buttock":  {"view": "posterior", "x": 116, "y": 245},
    "Left Heel":      {"view": "posterior", "x": 86,  "y": 405},
    "Right Heel":     {"view": "posterior", "x": 114, "y": 405},
    "Left Calf":      {"view": "posterior", "x": 86,  "y": 340},
    "Right Calf":     {"view": "posterior", "x": 114, "y": 340},
}


def _hist(start_area, days_back, trend, depth_start=4.0, last_red=55, last_yellow=30, last_black=15):
    """
    Generate a simulated assessment history over `days_back` days.
    trend: 'healing' | 'stalled' | 'deteriorating'
    Returns list of dicts ordered newest-first.
    """
    out = []
    today = date.today()
    n_assessments = max(3, days_back // 7)
    for i in range(n_assessments):
        d = today - timedelta(days=i * 7)
        # Linear progression from start to current
        progress = i / max(n_assessments - 1, 1)  # 1.0 = oldest
        if trend == "healing":
            area = start_area * (0.55 + 0.45 * progress)
            depth = depth_start * (0.50 + 0.50 * progress)
            red = min(85, last_red + 25 * progress)
            yellow = max(5, last_yellow - 15 * progress)
            black = max(0, last_black - 12 * progress)
            heal_status = "Healing"
        elif trend == "stalled":
            area = start_area * (0.95 + 0.10 * progress)
            depth = depth_start * (0.95 + 0.10 * progress)
            red = last_red
            yellow = last_yellow
            black = last_black
            heal_status = "Stalled"
        else:  # deteriorating
            area = start_area * (1.30 - 0.30 * progress)
            depth = depth_start * (1.20 - 0.20 * progress)
            red = max(20, last_red - 15 * progress)
            yellow = min(60, last_yellow + 10 * progress)
            black = min(40, last_black + 12 * progress)
            heal_status = "Deteriorating"

        out.append({
            "date":              d.isoformat(),
            "area_cm2":          round(area, 2),
            "depth_mm":          round(depth, 1),
            "volume_cm3":        round(area * (depth / 10) * 0.5, 2),
            "tissue_red_pct":    int(red),
            "tissue_yellow_pct": int(yellow),
            "tissue_black_pct":  max(0, 100 - int(red) - int(yellow)),
            "healing_status":    heal_status,
        })
    return out


def _wound(wid, wtype, location, stage, trend, start_area, days_back=42, **kwargs):
    pos = BODY_POSITIONS.get(location, {"view": "anterior", "x": 100, "y": 100})
    history = _hist(start_area, days_back, trend, **kwargs)
    today_record = history[0]
    return {
        "id":              wid,
        "type":            wtype,
        "location":        location,
        "body_view":       pos["view"],
        "body_x":          pos["x"],
        "body_y":          pos["y"],
        "stage":           stage,
        "healing_status":  today_record["healing_status"],
        "first_seen":      (date.today() - timedelta(days=days_back)).isoformat(),
        "current_area":    today_record["area_cm2"],
        "current_depth":   today_record["depth_mm"],
        "tissue_red_pct":    today_record["tissue_red_pct"],
        "tissue_yellow_pct": today_record["tissue_yellow_pct"],
        "tissue_black_pct":  today_record["tissue_black_pct"],
        "history":         history,
        "photos":          [],   # populated by /api/wounds/{id}/photo
        "infection_risk":  "High" if trend == "deteriorating" else ("Moderate" if trend == "stalled" else "Low"),
    }


def add_wound(mrn, wtype, location, stage="Stage I", initial_area=None,
              initial_depth=None):
    """Create and append a brand-new wound to a patient. Returns the wound dict."""
    p = by_mrn(mrn)
    if not p:
        raise ValueError(f"Patient {mrn} not found")

    pos = BODY_POSITIONS.get(location, {"view": "anterior", "x": 100, "y": 100})
    new_id = f"W-{1100 + sum(len(pp['wounds']) for pp in PATIENTS) + 1:04d}"
    today = date.today()
    history_entry = {
        "date":              today.isoformat(),
        "area_cm2":          float(initial_area) if initial_area else 0.0,
        "depth_mm":          float(initial_depth) if initial_depth else 0.0,
        "volume_cm3":        0.0,
        "tissue_red_pct":    50, "tissue_yellow_pct": 30, "tissue_black_pct": 20,
        "healing_status":    "Stalled",
    }
    wound = {
        "id":               new_id,
        "type":             wtype,
        "location":         location,
        "body_view":        pos["view"],
        "body_x":           pos["x"],
        "body_y":           pos["y"],
        "stage":            stage,
        "healing_status":   "Stalled",
        "first_seen":       today.isoformat(),
        "current_area":     history_entry["area_cm2"],
        "current_depth":    history_entry["depth_mm"],
        "tissue_red_pct":   50, "tissue_yellow_pct": 30, "tissue_black_pct": 20,
        "history":          [history_entry],
        "photos":           [],
        "infection_risk":   "Low",
    }
    p["wounds"].append(wound)
    return wound


def add_wound_photo(wound_id, base64_data, capture_meta=None):
    """Append a photo to a wound's `photos` list. Returns the saved photo dict."""
    p, w = by_wound_id(wound_id)
    if not w:
        raise ValueError(f"Wound {wound_id} not found")
    photo = {
        "id":          f"P-{wound_id}-{len(w['photos']) + 1:03d}",
        "date":        date.today().isoformat(),
        "image_b64":   base64_data,
        "meta":        capture_meta or {},
    }
    w["photos"].append(photo)
    return photo


PATIENTS = [
    {
        "mrn": "MRN-847291",
        "first_name": "John",  "last_name": "Doe",
        "age": 67, "sex": "M", "dob": "1958-07-21",
        "ward": "Rehab 4B", "bed": "12",
        "attending": "Dr. S. Zoldberg", "admitting_dx": "Post-stroke immobility",
        "admit_date": "2026-04-12",
        "braden_score": 14, "pain_score": 5,
        "allergies": ["NKDA"],
        "wounds": [
            _wound("W-1001", "Pressure Wounds", "Sacrum / Coccyx", "Stage III",
                   "stalled", start_area=8.4, depth_start=4.2, days_back=49,
                   last_red=55, last_yellow=30, last_black=15),
            _wound("W-1002", "Pressure Wounds", "Right Heel", "Stage II",
                   "healing", start_area=2.8, depth_start=2.0, days_back=21,
                   last_red=70, last_yellow=20, last_black=10),
        ],
    },
    {
        "mrn": "MRN-902415",
        "first_name": "Margaret", "last_name": "Chen",
        "age": 74, "sex": "F", "dob": "1951-11-04",
        "ward": "Complex Continuing 6A", "bed": "08",
        "attending": "Dr. A. Patel", "admitting_dx": "Diabetic foot ulcer with osteomyelitis",
        "admit_date": "2026-03-28",
        "braden_score": 11, "pain_score": 7,
        "allergies": ["Penicillin"],
        "wounds": [
            _wound("W-1003", "Diabetic Wounds", "Right Foot", "Unstageable",
                   "deteriorating", start_area=12.5, depth_start=8.5, days_back=63,
                   last_red=25, last_yellow=45, last_black=30),
        ],
    },
    {
        "mrn": "MRN-103847",
        "first_name": "Robert", "last_name": "Williams",
        "age": 58, "sex": "M", "dob": "1968-02-15",
        "ward": "Surgical 3C", "bed": "03",
        "attending": "Dr. K. Nguyen", "admitting_dx": "Post-op CABG",
        "admit_date": "2026-04-30",
        "braden_score": 17, "pain_score": 4,
        "allergies": ["Sulfa"],
        "wounds": [
            _wound("W-1004", "Surgical Wounds", "Chest", "Stage II",
                   "healing", start_area=15.2, depth_start=3.5, days_back=14,
                   last_red=78, last_yellow=18, last_black=4),
        ],
    },
    {
        "mrn": "MRN-558721",
        "first_name": "Patricia", "last_name": "O'Brien",
        "age": 81, "sex": "F", "dob": "1944-09-30",
        "ward": "Long-term Care 2D", "bed": "15",
        "attending": "Dr. M. Singh", "admitting_dx": "End-stage CHF, immobile",
        "admit_date": "2026-01-08",
        "braden_score": 9, "pain_score": 6,
        "allergies": ["NKDA"],
        "wounds": [
            _wound("W-1005", "Pressure Wounds", "Sacrum / Coccyx", "Stage IV",
                   "deteriorating", start_area=18.6, depth_start=12.0, days_back=120,
                   last_red=20, last_yellow=35, last_black=45),
            _wound("W-1006", "Pressure Wounds", "Left Heel", "Stage III",
                   "stalled", start_area=4.8, depth_start=5.0, days_back=90,
                   last_red=45, last_yellow=35, last_black=20),
            _wound("W-1007", "Pressure Wounds", "Right Hip", "Stage II",
                   "stalled", start_area=3.2, depth_start=2.8, days_back=70),
        ],
    },
    {
        "mrn": "MRN-446102",
        "first_name": "Alan", "last_name": "Thompson",
        "age": 62, "sex": "M", "dob": "1963-05-12",
        "ward": "Vascular 5B", "bed": "07",
        "attending": "Dr. L. Wong", "admitting_dx": "Venous insufficiency, leg ulcer",
        "admit_date": "2026-04-05",
        "braden_score": 18, "pain_score": 3,
        "allergies": ["NKDA"],
        "wounds": [
            _wound("W-1008", "Venous Wounds", "Left Calf", "Stage II",
                   "healing", start_area=6.4, depth_start=2.5, days_back=35,
                   last_red=72, last_yellow=22, last_black=6),
        ],
    },
    {
        "mrn": "MRN-219384",
        "first_name": "Linda", "last_name": "Martinez",
        "age": 70, "sex": "F", "dob": "1955-08-18",
        "ward": "Rehab 4B", "bed": "06",
        "attending": "Dr. S. Zoldberg", "admitting_dx": "Post-hip-replacement, pressure injury risk",
        "admit_date": "2026-04-22",
        "braden_score": 13, "pain_score": 5,
        "allergies": ["Latex"],
        "wounds": [
            _wound("W-1009", "Pressure Wounds", "Right Hip", "Stage I",
                   "healing", start_area=2.1, depth_start=1.0, days_back=14,
                   last_red=82, last_yellow=15, last_black=3),
        ],
    },
    {
        "mrn": "MRN-674829",
        "first_name": "James", "last_name": "Kim",
        "age": 49, "sex": "M", "dob": "1976-01-25",
        "ward": "Burn Unit 7A", "bed": "02",
        "attending": "Dr. R. Anderson", "admitting_dx": "Workplace thermal burn",
        "admit_date": "2026-04-25",
        "braden_score": 16, "pain_score": 8,
        "allergies": ["NKDA"],
        "wounds": [
            _wound("W-1010", "Burns", "Right Forearm", "Stage III",
                   "healing", start_area=24.0, depth_start=2.5, days_back=21,
                   last_red=60, last_yellow=28, last_black=12),
            _wound("W-1011", "Burns", "Chest", "Stage II",
                   "healing", start_area=18.5, depth_start=1.8, days_back=21,
                   last_red=65, last_yellow=25, last_black=10),
        ],
    },
    {
        "mrn": "MRN-385019",
        "first_name": "Susan", "last_name": "Jackson",
        "age": 78, "sex": "F", "dob": "1947-12-03",
        "ward": "Long-term Care 2D", "bed": "11",
        "attending": "Dr. M. Singh", "admitting_dx": "Diabetic neuropathy, foot ulcer",
        "admit_date": "2026-02-19",
        "braden_score": 12, "pain_score": 4,
        "allergies": ["Iodine"],
        "wounds": [
            _wound("W-1012", "Diabetic Wounds", "Left Foot", "Stage III",
                   "stalled", start_area=5.8, depth_start=4.5, days_back=78,
                   last_red=42, last_yellow=38, last_black=20),
        ],
    },
    {
        "mrn": "MRN-718264",
        "first_name": "David", "last_name": "Brown",
        "age": 55, "sex": "M", "dob": "1970-06-09",
        "ward": "Surgical 3C", "bed": "10",
        "attending": "Dr. K. Nguyen", "admitting_dx": "Post-op abdominal hernia repair",
        "admit_date": "2026-05-02",
        "braden_score": 19, "pain_score": 3,
        "allergies": ["NKDA"],
        "wounds": [
            _wound("W-1013", "Surgical Wounds", "Abdomen", "Stage I",
                   "healing", start_area=8.0, depth_start=1.5, days_back=10,
                   last_red=80, last_yellow=15, last_black=5),
        ],
    },
    {
        "mrn": "MRN-942103",
        "first_name": "Helen", "last_name": "Garcia",
        "age": 86, "sex": "F", "dob": "1939-03-14",
        "ward": "Long-term Care 2D", "bed": "04",
        "attending": "Dr. M. Singh", "admitting_dx": "Dementia, immobile",
        "admit_date": "2025-11-20",
        "braden_score": 8, "pain_score": 5,
        "allergies": ["NKDA"],
        "wounds": [
            _wound("W-1014", "Pressure Wounds", "Sacrum / Coccyx", "Stage IV",
                   "stalled", start_area=14.5, depth_start=10.0, days_back=180,
                   last_red=30, last_yellow=40, last_black=30),
            _wound("W-1015", "Pressure Wounds", "Left Heel", "Unstageable",
                   "deteriorating", start_area=6.2, depth_start=8.0, days_back=120),
            _wound("W-1016", "Pressure Wounds", "Right Hip", "Stage II",
                   "healing", start_area=2.5, depth_start=2.0, days_back=42),
        ],
    },
    {
        "mrn": "MRN-301847",
        "first_name": "Michael", "last_name": "Anderson",
        "age": 64, "sex": "M", "dob": "1961-10-07",
        "ward": "Vascular 5B", "bed": "13",
        "attending": "Dr. L. Wong", "admitting_dx": "Peripheral arterial disease",
        "admit_date": "2026-04-15",
        "braden_score": 15, "pain_score": 7,
        "allergies": ["Aspirin"],
        "wounds": [
            _wound("W-1017", "Venous Wounds", "Right Calf", "Stage III",
                   "deteriorating", start_area=9.6, depth_start=4.0, days_back=42,
                   last_red=35, last_yellow=40, last_black=25),
        ],
    },
    {
        "mrn": "MRN-485712",
        "first_name": "Jennifer", "last_name": "Taylor",
        "age": 52, "sex": "F", "dob": "1973-07-22",
        "ward": "Surgical 3C", "bed": "01",
        "attending": "Dr. K. Nguyen", "admitting_dx": "Post-mastectomy",
        "admit_date": "2026-04-28",
        "braden_score": 18, "pain_score": 4,
        "allergies": ["Codeine"],
        "wounds": [
            _wound("W-1018", "Surgical Wounds", "Right Shoulder", "Stage II",
                   "healing", start_area=12.0, depth_start=2.0, days_back=12,
                   last_red=75, last_yellow=20, last_black=5),
        ],
    },
    {
        "mrn": "MRN-619027",
        "first_name": "Charles", "last_name": "Lee",
        "age": 71, "sex": "M", "dob": "1954-04-30",
        "ward": "Complex Continuing 6A", "bed": "12",
        "attending": "Dr. A. Patel", "admitting_dx": "Multiple comorbidities, abrasion",
        "admit_date": "2026-04-08",
        "braden_score": 14, "pain_score": 4,
        "allergies": ["NKDA"],
        "wounds": [
            _wound("W-1019", "Abrasions", "Left Forearm", "Stage I",
                   "healing", start_area=4.5, depth_start=0.8, days_back=14,
                   last_red=85, last_yellow=12, last_black=3),
            _wound("W-1020", "Bruises", "Left Hip", "Stage I",
                   "healing", start_area=12.8, depth_start=0.0, days_back=10),
        ],
    },
]


def _seed_photos():
    """
    Synthesize small placeholder photo thumbnails for each existing wound's
    history so the timeline view has something to show in demo mode.
    """
    import base64 as _b64, io as _io
    from PIL import Image as _Image, ImageDraw as _ImageDraw
    import random as _r
    _r.seed(42)

    for p in PATIENTS:
        for w in p["wounds"]:
            for h in w["history"][:6]:  # last 6 timepoints get a thumbnail
                size = 240
                img = _Image.new("RGB", (size, size), (220, 200, 195))
                d = _ImageDraw.Draw(img)
                # Background skin-tone gradient
                for y in range(size):
                    g = 200 - int(y * 30 / size)
                    d.line([(0, y), (size, y)], fill=(225 - y // 8, 200 - y // 8, 195 - y // 8))

                # Wound shape — colored ellipse based on tissue distribution
                cx, cy = size // 2 + _r.randint(-8, 8), size // 2 + _r.randint(-8, 8)
                rx = int(size * 0.18 + h["area_cm2"] * 1.2)
                ry = int(rx * (0.7 + _r.random() * 0.3))

                # Outer wound (necrotic / black)
                if h["tissue_black_pct"] > 5:
                    d.ellipse([cx-rx-3, cy-ry-3, cx+rx+3, cy+ry+3], fill=(40, 30, 30))
                # Yellow slough
                d.ellipse([cx-rx, cy-ry, cx+rx, cy+ry], fill=(165, 130, 60))
                # Red granulation (inner)
                ir = int(rx * (h["tissue_red_pct"] / 110))
                jr = int(ry * (h["tissue_red_pct"] / 110))
                d.ellipse([cx-ir, cy-jr, cx+ir, cy+jr], fill=(155, 50, 45))

                # JPEG compress
                buf = _io.BytesIO()
                img.save(buf, "JPEG", quality=70)
                b64 = _b64.b64encode(buf.getvalue()).decode("ascii")
                w["photos"].append({
                    "id":        f"P-{w['id']}-{len(w['photos']) + 1:03d}",
                    "date":      h["date"],
                    "image_b64": b64,
                    "meta":      {"synthetic": True, "area_cm2": h["area_cm2"]},
                })

_seed_photos()


def by_mrn(mrn):
    for p in PATIENTS:
        if p["mrn"] == mrn:
            return p
    return None


def by_wound_id(wound_id):
    for p in PATIENTS:
        for w in p["wounds"]:
            if w["id"] == wound_id:
                return (p, w)
    return (None, None)


def patient_summary(p):
    """Compact summary for list views."""
    wounds = p["wounds"]
    severity = "low"
    if any(w["healing_status"] == "Deteriorating" for w in wounds):
        severity = "high"
    elif any(w["healing_status"] == "Stalled" for w in wounds):
        severity = "medium"

    return {
        "mrn":          p["mrn"],
        "first_name":   p["first_name"],
        "last_name":    p["last_name"],
        "age":          p["age"],
        "sex":          p["sex"],
        "ward":         p["ward"],
        "bed":          p["bed"],
        "attending":    p["attending"],
        "wound_count":  len(wounds),
        "max_stage":    max((w["stage"] for w in wounds), key=_stage_severity, default="—"),
        "severity":     severity,
        "braden_score": p["braden_score"],
        "primary_wound_type": wounds[0]["type"] if wounds else "—",
    }


def _stage_severity(s):
    order = ["Stage I", "Stage II", "Stage III", "Stage IV", "Unstageable", "Deep Tissue Injury (DTI)"]
    try:
        return order.index(s)
    except ValueError:
        return -1


def org_analytics():
    """Aggregate metrics for the Analytics Dashboard."""
    total_patients = len(PATIENTS)
    total_wounds = sum(len(p["wounds"]) for p in PATIENTS)

    # Wound type distribution
    type_counts = {}
    for p in PATIENTS:
        for w in p["wounds"]:
            type_counts[w["type"]] = type_counts.get(w["type"], 0) + 1

    # Healing status distribution
    healing = {"Healing": 0, "Stalled": 0, "Deteriorating": 0}
    for p in PATIENTS:
        for w in p["wounds"]:
            healing[w["healing_status"]] = healing.get(w["healing_status"], 0) + 1

    # Stage distribution
    stage_counts = {}
    for p in PATIENTS:
        for w in p["wounds"]:
            stage_counts[w["stage"]] = stage_counts.get(w["stage"], 0) + 1

    # Per-ward distribution
    ward_counts = {}
    for p in PATIENTS:
        ward_counts[p["ward"]] = ward_counts.get(p["ward"], 0) + len(p["wounds"])

    # Daily new assessments — last 30 days, derived from history dates
    today = date.today()
    daily = {(today - timedelta(days=i)).isoformat(): 0 for i in range(30)}
    for p in PATIENTS:
        for w in p["wounds"]:
            for h in w["history"]:
                if h["date"] in daily:
                    daily[h["date"]] += 1

    # Time-to-heal distribution buckets (days since first_seen for healing wounds)
    healing_durations = []
    for p in PATIENTS:
        for w in p["wounds"]:
            if w["healing_status"] == "Healing":
                first = date.fromisoformat(w["first_seen"])
                healing_durations.append((today - first).days)

    # Average area change (per wound)
    deteriorating_count = healing["Deteriorating"]
    avg_braden = round(sum(p["braden_score"] for p in PATIENTS) / total_patients, 1)
    high_risk_count = sum(1 for p in PATIENTS if p["braden_score"] <= 12)

    return {
        "total_patients":        total_patients,
        "total_wounds":          total_wounds,
        "deteriorating_count":   deteriorating_count,
        "high_risk_braden":      high_risk_count,
        "avg_braden":            avg_braden,
        "type_distribution":     type_counts,
        "healing_distribution":  healing,
        "stage_distribution":    stage_counts,
        "ward_distribution":     ward_counts,
        "daily_assessments":     dict(sorted(daily.items())),
        "healing_durations_days": healing_durations,
    }

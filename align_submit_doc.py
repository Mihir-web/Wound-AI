"""
Re-aligns UHN_RFI_2526-552_UHH_SUBMIT.docx against the actual WoundAI v2 codebase
(README.md + UHN_RFI_RESPONSE.md + UHN_DATA_REQUEST.md).

Preserves all original Word formatting, table styles, and headings.  Only the text
content of specific paragraphs and table cells is rewritten.
"""

from copy import deepcopy
from docx import Document
from docx.oxml.ns import qn

SRC = "/Users/new/Downloads/UHN_RFI_2526-552_UHH_SUBMIT.docx"
DST = "/Users/new/Downloads/UHN_RFI_2526-552_UHH_SUBMIT_ALIGNED.docx"


# ---------- helpers ----------

def set_cell_text(cell, text):
    """Replace a cell's text while preserving the first paragraph's run formatting."""
    # collect target paragraph (first) and any extras
    paras = cell.paragraphs
    if not paras:
        cell.text = text
        return

    first = paras[0]
    # remove all but the first paragraph
    for extra in paras[1:]:
        extra._element.getparent().remove(extra._element)

    # remove every run inside the first paragraph
    for r in list(first.runs):
        r._element.getparent().remove(r._element)

    # split text on newline -> multiple paragraphs but keep style of first
    lines = text.split("\n")
    run = first.add_run(lines[0])
    # preserve any existing rPr would be ideal; new run inherits paragraph defaults
    for extra_line in lines[1:]:
        p = cell.add_paragraph()
        p.style = first.style
        p.add_run(extra_line)


def set_paragraph_text(paragraph, text):
    """Replace a paragraph's text while keeping its style/format."""
    for r in list(paragraph.runs):
        r._element.getparent().remove(r._element)
    paragraph.add_run(text)


# ---------- new content ----------

# Paragraph rewrites
PARA_UPDATES = {
    57: (
        "A nurse approaches a patient for a wound assessment.  She opens WoundAI from "
        "the patient's chart on her mobile device or ward workstation — once SMART on "
        "FHIR launch is configured in Epic App Orchard, the launch is in-context with "
        "patient MRN and encounter inherited automatically; until then the launch is a "
        "standard UHN-intranet URL with no app install required.  She photographs the "
        "wound through the browser using the device's rear camera.  In roughly three "
        "seconds the AI returns a structured assessment — wound type, segmentation-"
        "based length, width, and surface area, granulation / slough / necrotic tissue "
        "percentages — alongside a clinician review panel where stage, healing status, "
        "infection risk, and depth can be entered or overridden before the data is "
        "pushed to Epic as a discrete FHIR R4 Observation."
    ),
    59: (
        "End-to-end, a WoundAI assessment takes roughly seventy to ninety seconds: "
        "approximately ten seconds for capture, three seconds for AI inference on "
        "modest hardware, and thirty to sixty seconds for clinician review and submission.  "
        "Compared with the three-to-five minutes typical of manual Epic wound-flowsheet "
        "entry, WoundAI returns roughly two to three minutes of nursing time per "
        "assessment — and, more importantly, eliminates the inter-rater variability that "
        "manual measurement cannot.  For a unit assessing twenty wound patients each day "
        "that is forty to sixty minutes returned to direct patient care daily."
    ),
}

# Table cell rewrites
# Format: TABLE_UPDATES[table_index] = { (row, col): "new text" }
TABLE_UPDATES = {}

# Table 6 — Technical Architecture
TABLE_UPDATES[6] = {
    (1, 1): "Custom PyTorch MobileNetV3-Small multi-task CNN — ~2.5M parameters, runs entirely on the WoundAI server; no dependency on OpenAI, Google, or any third-party AI API.  Two heads trained on public data: wound-type classification (10 classes, 2,940 images) and binary wound segmentation (2,760 image/mask pairs).  Five additional heads ship as DEMO placeholders awaiting UHN clinical labels.",
    (2, 1): "50/50 ensemble of the neural network and rule-based OpenCV HSV tissue colour segmentation (red / yellow / black) — deterministic for a given input image, no inter-rater variation.",
    (3, 1): "Browser-based web application (HTML / CSS / JavaScript) — works on any modern browser, no app-store install, no per-device IT provisioning.  Bedside capture on mobile devices uses the HTML5 capture=\"environment\" attribute to drive the device's rear camera directly; voice dictation uses the browser's Web Speech API in Chrome, Edge, and Safari.",
    (4, 1): "Python Flask REST API on localhost:5050 (or any UHN-controlled internal endpoint).  Endpoints: /api/analyze, /api/history/{mrn}, /api/alerts/{mrn}, /api/epic/push, /api/export/csv, /api/emr/moleculight/{mrn}.  Generates HL7 FHIR R4 Observation resources ready for Epic.",
    (5, 1): "Architecture supports SMART on FHIR OAuth2 launch + HL7 FHIR R4 Observation resources with discrete components (LOINC-coded length, width, area, depth, granulation %, slough %, necrotic %, stage, temperature).  Currently the /api/epic/push endpoint generates the full Observation in simulation mode and returns simulated:true; live push to UHN's Epic FHIR endpoint is unblocked by App Orchard registration and OAuth credentials and is committed within four weeks of credential receipt.",
    (6, 1): "AWS ca-central-1 (Montreal, Canada) — all wound data stays within Canada.  Deployable on a single t3.medium EC2 or on existing UHN on-premise infrastructure (Docker or Gunicorn + nginx).",
    (7, 1): "Wound photographs are processed in server memory only — never written to persistent disk.  MRN appears in the in-session patient history dictionary and is stored as a truncated SHA-256 hash in the audit log; in production the MRN is replaced by Epic's encounter ID.  TLS terminated at UHN's internal nginx / HAProxy; OAuth2 for the Epic FHIR push.  No external API calls — UHN can inspect api/server.py and confirm.",
    (8, 1): "Role-based alert objects routed to Epic chart alerts, In Basket messages, work queues, or flowsheet flags.  Threshold (5/10/15/20% surface-area change) is configurable from the UI; role-to-destination mapping is configurable per UHN's RBAC policy.",
    (9, 1): "Patient-level dashboard live in v2 — area-over-time, depth-over-time, tissue composition trend, alert history.  Unit and organisational roll-ups require Epic encounter linkage and are enabled in the same sprint as App Orchard credentials.  De-identified CSV / FHIR research export (MRN hashed, dates available for shift) ships in v2.",
}

# Table 7 — Capability Summary Against UHN Requirements
TABLE_UPDATES[7] = {
    (1, 1): "✅ Architecture ready",
    (1, 2): "FHIR R4 Observation generation live; live push pending UHN Epic App Orchard credentials",
    (2, 0): "Photo-based wound measurement (length, width, surface area)",
    (2, 1): "✅ Yes",
    (2, 2): "Segmentation mask trained on 2,760 image/mask pairs (IoU 0.570 / Dice 0.695); calibration via in-frame ruler",
    (3, 1): "✅ Yes",
    (3, 2): "CNN + OpenCV HSV ensemble; deterministic — same photo, same percentages",
    (4, 0): "Peri-wound condition descriptor",
    (4, 1): "⚠️ Templated",
    (4, 2): "Rule-based template auto-generated from infection-risk + healing inputs; clinician review/override required.  A trained peri-wound classifier is on the UHN-data roadmap.",
    (5, 0): "Mobile bedside capture",
    (5, 1): "✅ Yes",
    (5, 2): "Browser-based (HTML5 camera capture) on any mobile or desktop browser — no app install",
    (6, 1): "✅ Yes",
    (6, 2): "Browser Web Speech API — Chrome / Edge / Safari; transcript appended to clinician notes for review before push",
    (7, 1): "✅ Yes",
    (7, 2): "Per-patient area, depth, tissue composition, alert history; trained healing-trajectory classifier requires UHN longitudinal data",
    (8, 1): "✅ Yes",
    (8, 2): "Threshold configurable (5/10/15/20%); role-based routing to chart alert / In Basket / work queue / flowsheet flag",
    (9, 1): "✅ Yes",
    (9, 2): "Rule-based dressing recommendation algorithm — every threshold validated by Maya Nathani RPN; clinician confirmation required before action",
    (10, 1): "⚠️ Partial",
    (10, 2): "Patient-level dashboard live; unit + organisational roll-ups unblocked by Epic encounter linkage",
    (11, 1): "✅ Yes",
    (11, 2): "CSV / FHIR de-identified export endpoint; MRN hashed, dates available for random-offset shifting",
    (12, 0): "PHIPA compliant — Canadian hosting, no third-party AI APIs",
    (12, 1): "✅ Yes",
    (12, 2): "All inference on-premise / AWS ca-central-1; no external API calls; hashed MRN in audit log",
    (13, 1): "✅ Yes",
    (13, 2): "Mandatory review panel after every AI analysis; every override audit-logged with clinician identity",
    (14, 0): "Thermal imaging (FLIR / Hyperview / eKare upload)",
    (14, 1): "⚠️ Upload supported",
    (14, 2): "Image upload + rule-based hot-spot metrics (mean / P95 luminance, hot-spot %); trained thermal-infection model on UHN-partnership roadmap",
    (15, 0): "MolecuLight i:X / DX fluorescence imaging",
    (15, 1): "✅ Yes",
    (15, 2): "Paired WL+FL fetched from Epic via FHIR/DICOM (or offline upload); OpenCV HSV bacterial-signal analysis — red porphyrin % and cyan Pseudomonas %; literature-cited 1%/5% burden tiers",
}

# Replace last row of T7 (Health Canada) with a new explicit row plus keep messaging
# We need to add row 16 for Health Canada because we added MolecuLight at 15 originally.
# The existing T7 has 16 rows (0..15) where row 15 is "Health Canada clearance".  We replace
# row 14 with thermal imaging (already there in role), row 15 with MolecuLight (new), and
# need to append a new Health Canada row at the end.  We'll handle that with a row-add op.

# Table 8 — Epic modules supported
TABLE_UPDATES[8] = {
    (1, 0): (
        "WoundAI's REST API generates HL7 FHIR R4 Observation resources, which makes it "
        "compatible with any Epic module that exposes the standard FHIR Observation API.  "
        "Primary targets — directly aligned with UHN's wound population at Toronto General, "
        "Toronto Western, West Park, and the Toronto Rehabilitation Institute — are the "
        "Epic Inpatient and Rehabilitation modules.  Ambulatory is supported for outpatient "
        "wound clinics, and Home Health / Long-Term Care can be configured during interface "
        "design.  Today the /api/epic/push endpoint constructs the full Observation in "
        "simulation mode and returns simulated:true.  Live module integration is unblocked "
        "by three UHN-side items: Epic App Orchard app registration, SMART on FHIR OAuth2 "
        "client credentials, and the Epic FHIR base URL.  We commit to a working live "
        "push against UHN's Epic FHIR sandbox within four weeks of credential receipt."
    ),
}

# Table 9 — Discrete structured fields
TABLE_UPDATES[9] = {
    (1, 0): (
        "Yes.  Every wound assessment is delivered to Epic as a discrete, structured "
        "FHIR R4 Observation — never as an unstructured note or PDF attachment.  Each "
        "Observation carries one component per clinical parameter, each with an explicit "
        "LOINC code (final mappings confirmed with UHN's Epic interface team):\n"
        "• Wound length — LOINC 39125-1 (cm)\n"
        "• Wound width — LOINC 39126-9 (cm)\n"
        "• Wound surface area — LOINC 89260-7 (cm²)\n"
        "• Wound depth — LOINC 39127-7 (mm)\n"
        "• Granulation tissue — LOINC 72371-9 (%)\n"
        "• Slough tissue — LOINC 72372-7 (%)\n"
        "• Necrotic tissue — LOINC 72373-5 (%)\n"
        "• Wound stage — LOINC 39135-0 (NPUAP value set)\n"
        "• Wound temperature — LOINC 8310-5 (°C, when thermal upload or clinician value present)\n"
        "• Healing status, infection risk, dressing recommendation — locally-defined codes\n"
        "Every field is queryable, trendable in Epic Clarity, and available to UHN's "
        "reporting and analytics without manual re-transcription."
    ),
}

# Table 10 — Image storage / labelling / retrieval
TABLE_UPDATES[10] = {
    (1, 0): (
        "WoundAI is intentionally architected never to retain wound photographs on its "
        "own infrastructure.  Images are processed entirely in server memory by the "
        "inference engine and discarded immediately after analysis — they are never "
        "written to persistent storage on the WoundAI server.  Once Epic integration is "
        "live, each photograph is uploaded as a DocumentReference resource linked to the "
        "parent Observation, leveraging Epic's existing image storage in Hyperdrive Media "
        "Manager.  Each DocumentReference carries discrete metadata: patient MRN, parent "
        "Observation ID, anatomical site, capture timestamp, clinician identifier, and a "
        "wound-instance UUID that ties serial assessments of the same wound together over "
        "time.  Images are retrieved from within the patient chart through Epic's standard "
        "chart viewer — no separate WoundAI viewer required."
    ),
}

# Table 11 — Wound characteristics automatically captured
TABLE_UPDATES[11] = {
    (1, 0): (
        "WoundAI's v2 platform automatically produces:\n"
        "• Wound type classification — ten classes (Pressure Injury, Diabetic, Venous, "
        "Arterial, Surgical, Burn, Traumatic, and others) from a MobileNetV3-Small "
        "classifier trained on 2,940 labelled images.\n"
        "• Wound dimensions — length, width, and surface area derived from a learned "
        "segmentation mask trained on 2,760 image/mask pairs, with absolute scale "
        "established by a disposable measurement ruler placed in the frame.  Depth is "
        "captured as a discrete clinician-entered value in millimetres; 3D depth capture "
        "is not in v2 and would require a depth-sensor or stereo capture pathway.\n"
        "• Tissue composition — granulation (red), slough (yellow), and necrotic (black) "
        "percentages from a 50/50 ensemble of the neural network and OpenCV HSV "
        "segmentation; the three percentages always sum to 100.\n"
        "• Peri-wound descriptor — auto-generated template (e.g., erythema, maceration, "
        "rolled edges) that the clinician edits or confirms before the Observation is "
        "pushed.\n"
        "• Wound temperature — discrete clinician value in °C, or the rule-based hot-spot "
        "metrics derived from an optional thermal-image upload (mean luminance, P95, "
        "heat differential, hot-spot %).\n"
        "Five additional classification heads — NPUAP stage, healing trajectory, "
        "infection risk, deterioration flag, and dressing recommendation — exist in the "
        "model architecture but ship as clinician-input fields in v2.  Their AI output is "
        "explicitly flagged as DEMO in both the API response (demo_warning field) and the "
        "UI badge until the underlying head is trained on UHN clinical labels — see the "
        "UHN_DATA_REQUEST.md proposal accompanying this submission.  This honest "
        "disclosure is intentional: we will not return an AI prediction unless the head "
        "behind it has been trained on appropriate clinical data."
    ),
}

# Table 12 — Image capture standardization
TABLE_UPDATES[12] = {
    (1, 0): (
        "WoundAI presents on-screen capture guidance before every photograph: photograph "
        "perpendicular to the wound at approximately fifteen centimetres distance, place "
        "a disposable measurement ruler in the frame so the system has an absolute scale "
        "reference, ensure even lighting and avoid flash glare, and centre the wound in "
        "the middle sixty percent of the frame.  The browser capture form uses the "
        "device's rear camera directly through the HTML5 capture=\"environment\" "
        "attribute and presents anatomical site, clinician notes, and the capture "
        "guidance alongside the camera viewfinder so that image and structured metadata "
        "are gathered in a single step.  The in-frame ruler removes the \"perceived "
        "size\" bias that plagues manual planimetry and gives the segmentation mask a "
        "reliable pixel-to-centimetre calibration on every photograph."
    ),
}

# Table 13 — Reducing inter-user variability
TABLE_UPDATES[13] = {
    (1, 0): (
        "WoundAI replaces three classes of subjective interpretation with deterministic "
        "algorithmic outputs.  First, the segmentation mask produced for a given image is "
        "deterministic — the same photograph yields the same wound boundary regardless of "
        "which nurse uploaded it.  Second, the OpenCV HSV tissue colour percentages are "
        "deterministic — no nurse decides where granulation ends and slough begins.  "
        "Third, the wound-type classifier returns identical results for identical inputs, "
        "removing inter-rater disagreement on \"is this pressure or venous?\".  Published "
        "studies report fifteen to thirty percent variance in manual wound measurement "
        "between clinicians; by replacing the measurement step with an AI baseline, "
        "WoundAI eliminates that variability while still preserving the clinician's "
        "ability to override the result before Epic push."
    ),
}

# Table 14 — Clinical standards / measurement comparison
TABLE_UPDATES[14] = {
    (1, 0): (
        "WoundAI's staging classification is being built against the NPIAP / NPUAP "
        "classification system — the international gold standard for pressure-injury "
        "staging.  Tissue classification follows the TIME wound-bed preparation "
        "framework.  All threshold logic and dressing-recommendation rules were "
        "personally reviewed and approved by Maya (Bharti) Nathani, RPN — a practising "
        "wound-care nurse and certified foot-care nurse educator.\n\n"
        "Current held-out evaluation against public datasets (see evaluation_report.md "
        "in the accompanying technical bundle):\n"
        "• Wound type classifier — 97.05% top-1 accuracy, 98.64% top-3 (n = 441, ten "
        "classes).  Caveat: the Kaggle dataset contains mirrored / augmented copies that "
        "inflate held-out accuracy; realistic novel-photo accuracy is estimated at "
        "80–88%.\n"
        "• Wound segmentation — IoU 0.570, Dice 0.695 (n = 552 image / mask pairs).\n"
        "• Per-class precision / recall / F1 and confusion matrix are provided in the "
        "model card.\n\n"
        "Image-to-clinician measurement comparison is the validation gap that UHN data "
        "unlocks.  Our pilot proposes a parallel-measurement study on roughly thirty "
        "wounds, with the WoundAI area output compared head-to-head against a certified "
        "wound-care nurse using a digital planimeter.  Success criteria: ICC ≥ 0.80 for "
        "area, Cohen's κ ≥ 0.65 for stage agreement, area mean absolute error ≤ 10% of "
        "the clinician value.  Published wound-staging models on comparable clinical "
        "datasets report 80–90% top-1 accuracy — that is our honest target."
    ),
}

# Table 15 — Clinician review / override
TABLE_UPDATES[15] = {
    (1, 0): (
        "Yes — and clinician review is a core architectural requirement, not a "
        "configurable option that can be switched off.  Every AI analysis is immediately "
        "followed by a \"Clinician Review & Override\" panel containing editable "
        "dropdowns and numeric inputs for wound type, NPUAP stage, healing status, "
        "infection risk, depth in millimetres, and wound temperature.  Fields left blank "
        "preserve the AI value where one exists, or remain blank for DEMO heads where no "
        "AI value is offered.  Every override is written to the audit log with clinician "
        "identity, role, timestamp, and the original AI value, before the Observation is "
        "constructed for the Epic push.  The push response itemises which fields were "
        "AI-generated and which were clinician-overridden — an auditable distinction "
        "between machine output and human judgement.  WoundAI is clinical decision "
        "support, never a substitute for nursing assessment."
    ),
}

# Table 16 — Time savings
TABLE_UPDATES[16] = {
    (1, 0): (
        "WoundAI compresses each wound assessment into roughly seventy to ninety seconds "
        "end-to-end: ten seconds for photograph capture, approximately three seconds for "
        "AI inference on a modest CPU, and thirty to sixty seconds for clinician review, "
        "override, and submission to Epic.  Compared with the three-to-five minutes "
        "typical of manual Epic wound flowsheet entry, WoundAI returns approximately two "
        "to three minutes of nursing time per assessment.  For a unit assessing twenty "
        "wound patients per day, that is forty to sixty minutes returned to direct "
        "patient care daily.  The larger gain, however, is the elimination of "
        "inter-rater variability and the creation of a structured, longitudinal record "
        "per patient — neither of which is achievable through faster manual data entry."
    ),
}

# Table 17 — Bedside / mobile
TABLE_UPDATES[17] = {
    (1, 0): (
        "Yes.  WoundAI is a browser-based application accessible from any modern mobile "
        "browser — no app store install and no per-device IT provisioning required.  The "
        "capture form uses the device's rear camera directly through the HTML5 "
        "capture=\"environment\" attribute, with image-capture guidance presented on "
        "every photograph.  On UHN's internal Wi-Fi, a nurse can complete the entire "
        "assessment — photograph, AI analysis, clinician review, Epic push — at the "
        "bedside on a hospital-issued iPad or smartphone.  For low-connectivity "
        "environments, photographs can be captured first and submitted once the device "
        "rejoins Wi-Fi; a fully-offline capture queue is on the post-pilot roadmap."
    ),
}

# Table 18 — Voice dictation
TABLE_UPDATES[18] = {
    (1, 0): (
        "Yes.  A \"Dictate\" button next to the Clinician Notes field invokes the "
        "browser's Web Speech API (Chrome, Edge, Safari).  The transcript is appended "
        "live to the notes field so the clinician can edit before submission — "
        "particularly valuable at the bedside or during dressing changes when the "
        "clinician's hands are otherwise occupied.  Dictated notes flow into the Epic "
        "Observation as a discrete note field.  Phase-two work will extend dictation to "
        "populate specific discrete flowsheet fields — for example, mapping \"stage "
        "three\" or \"moderate slough\" directly to the structured stage and tissue "
        "components via a simple grammar layer."
    ),
}

# Table 19 — Workflow integration
TABLE_UPDATES[19] = {
    (1, 0): (
        "Yes.  WoundAI's two-step workflow — photograph plus AI then clinician review "
        "and push — deliberately mirrors the existing UHN Epic wound flowsheet so that "
        "adoption requires the smallest possible behaviour change.  Once SMART on FHIR "
        "launch is configured through App Orchard, WoundAI opens in context directly "
        "from within the patient's Epic chart, with patient MRN and encounter inherited "
        "automatically — no separate login, no copy-paste of identifiers, no parallel "
        "charting.  Field names and value sets in the override panel match the UHN wound "
        "flowsheet so that the cognitive model for a UHN nurse does not change.  "
        "Completed assessments can close the corresponding wound-care plan task in Epic "
        "once the task identifier mapping is configured with UHN's Epic team."
    ),
}

# Table 20 — Training required
TABLE_UPDATES[20] = {
    (1, 0): (
        "Frontline nurses require approximately fifteen to twenty minutes of guided "
        "onboarding, focused primarily on the photograph capture protocol — perpendicular "
        "framing, ruler placement, even lighting.  The override panel uses field names "
        "and value sets that nurses already know from the existing Epic flowsheet, so "
        "the clinical-data entry surface does not require separate training.  Training "
        "is designed and delivered by Maya (Bharti) Nathani, RPN, who currently teaches "
        "foot-care certification to RNs and RPNs across Ontario.  We provide "
        "train-the-trainer sessions, short self-paced video modules, a one-page quick "
        "reference card for each ward workstation, and on-site go-live support for the "
        "first thirty days.  At our active AFCDAI deployment sites nurses were confident "
        "and independent inside a single shift."
    ),
}

# Table 21 — Trend data
TABLE_UPDATES[21] = {
    (1, 0): (
        "WoundAI generates longitudinal trend data per patient from the moment a second "
        "assessment is recorded for the same MRN: wound area over time, depth over time "
        "where clinician-entered, tissue composition shift (rising red signals healing; "
        "rising yellow or black flags deterioration), and healing velocity computed as "
        "the rate of area reduction per week.  Once the healing-trajectory head is "
        "trained on UHN longitudinal data the model will also project a healing-status "
        "category per assessment; today the trajectory head ships as DEMO and the "
        "clinician enters the status manually.  Trends are visible per patient in the "
        "WoundAI UI today and will be discretely available in Epic via the FHIR "
        "Observation history once integration is live.  Unit-level and "
        "organisation-level roll-ups require Epic encounter linkage to map MRN to ward "
        "and facility — enabled in the same sprint as App Orchard credentials."
    ),
}

# Table 22 — Algorithms / alerts / escalation triggers
TABLE_UPDATES[22] = {
    (1, 0): (
        "Yes — through three layered mechanisms.  First, a rule-based dressing "
        "recommendation generated from wound stage, healing status, and tissue "
        "composition, with every threshold personally validated by Maya Nathani RPN.  "
        "Second, configurable deterioration alerts that fire when surface-area change, "
        "depth change, or necrotic-tissue percentage exceeds a UHN-defined threshold "
        "(default 5%, range 2–20%).  Third, role-based routing of alerts into the "
        "appropriate Epic destination — chart alert, In Basket, work queue, or "
        "flowsheet flag — depending on whether the receiving role is bedside nurse, "
        "wound-care CNS, or attending physician.  Every algorithm is deterministic and "
        "inspectable; none is a black-box AI prediction.  All recommendations require "
        "clinician confirmation before any action is taken — WoundAI does not auto-apply "
        "any clinical decision."
    ),
}

# Table 23 — Analytics levels
TABLE_UPDATES[23] = {
    (1, 0): (
        "Patient-level analytics — full wound timeline, area and depth trends, tissue "
        "composition history, dressing log, alert history — are live in v2 and "
        "accessible from the patient detail view.  Unit-level dashboards (wound type "
        "prevalence, average time-to-heal, percent deteriorating, HAPI incidence) and "
        "organisation-level dashboards (facility-wide KPIs, unit benchmarking, "
        "population health reporting) require Epic encounter linkage to associate each "
        "MRN with its ward and facility.  These dashboards are technically "
        "straightforward and can be enabled in the same sprint as App Orchard "
        "credentials; they are not blocked by any model training.  Regulatory and "
        "research roll-ups follow the same pattern, drawing from the same underlying "
        "Observation history."
    ),
}

# Table 24 — Export for QI / research
TABLE_UPDATES[24] = {
    (1, 0): (
        "Yes.  The GET /api/export/csv endpoint returns de-identified rows — date, "
        "area, depth, tissue percentages, stage, healing status — with the MRN "
        "replaced by a truncated SHA-256 hash.  Patient identifiers are removed before "
        "the row leaves the WoundAI service, in line with PHIPA's de-identification "
        "guidance.  The same dataset is also available in HL7 FHIR JSON for systems "
        "that prefer it.  For production research use, exports can be DUA-bounded with "
        "patient-specific date offsets (preserving intervals between captures but "
        "removing absolute dates) and k-anonymity protection on the cohort.  UHN's "
        "research team can draw cohort extracts directly from the analytics portal "
        "after go-live, without IT involvement."
    ),
}

# Table 25 — Data security / encryption
TABLE_UPDATES[25] = {
    (1, 0): (
        "Patient wound photographs are processed entirely in server memory by the "
        "inference engine and never written to persistent storage on the WoundAI "
        "service.  The MRN is held only in the in-session patient history dictionary "
        "during a clinician's active assessment and is replaced by the Epic encounter "
        "identifier once integration is live; the audit log stores only a truncated "
        "SHA-256 hash of the MRN.  Data in transit is protected by TLS terminated at "
        "UHN's internal nginx or HAProxy layer; the Epic FHIR push uses OAuth2 with "
        "client credentials issued through App Orchard.  Model weights themselves are "
        "trained on public datasets and contain no patient data, so the at-rest "
        "encryption surface is bounded by the audit log and any UHN-side staging "
        "store.  There are no external API calls — UHN can read api/server.py "
        "directly and confirm that the inference stack is fully on-premise.  All "
        "access events are written to a tamper-evident audit log keyed by hashed "
        "identifiers."
    ),
}

# Table 26 — PHIPA / HIPAA compliance
TABLE_UPDATES[26] = {
    (1, 0): (
        "Yes.  WoundAI is architected from the ground up for PHIPA: Canadian data "
        "residency on AWS ca-central-1 (Montreal); zero data transmission to any "
        "third-party AI provider — all inference happens inside the WoundAI service "
        "boundary; minimum-necessary data collection in line with PHIPA's limiting "
        "principle; hashed identifiers in audit logs; a de-identified research export "
        "endpoint that strips MRN entirely.  UHN remains the custodian of personal "
        "health information at every stage — WoundAI is a data processor under UHN's "
        "direction, not a data controller.  We are ready to complete a full Privacy "
        "Impact Assessment with UHN's Privacy Office before any pilot go-live, and to "
        "execute a Data Use Agreement covering the de-identified research extract.  "
        "HIPAA is not legally applicable to a Canadian deployment, but the same "
        "controls — administrative, physical, and technical safeguards — satisfy "
        "HIPAA's Security Rule should UHN choose to share de-identified data with "
        "U.S. research partners in future."
    ),
}

# Table 27 — Model governance / updates / validation
TABLE_UPDATES[27] = {
    (1, 0): (
        "All model updates are reviewed and signed off by Maya (Bharti) Nathani, RPN, "
        "as Chief Clinical Officer before any production deployment.  Each model "
        "weight file (.pth) is versioned and timestamped, with the version recorded in "
        "every API response so that any Observation pushed to Epic carries the model "
        "version that produced it.  Before any release, a full held-out evaluation is "
        "executed by evaluate.py — producing per-class precision, recall, F1, "
        "confusion matrices, and IoU / Dice scores for the segmentation head — and the "
        "results are written to evaluation_report.md as the up-to-date model card.  A "
        "release is blocked unless metrics meet a documented threshold.  In production "
        "we propose monthly held-out re-evaluation with automatic alerting if accuracy "
        "drops more than two percentage points (drift monitoring).  Governance is "
        "proposed as a tri-party committee — UHN clinical lead, UHH ML lead, UHN "
        "privacy officer — with sign-off required before any new model is rolled "
        "out, and with a one-hour rollback path retained at all times."
    ),
}

# Table 28 — Quantitative deterioration
TABLE_UPDATES[28] = {
    (1, 0): (
        "Yes.  At every assessment WoundAI compares the new measurement set against "
        "the patient's most recent prior assessment for the same MRN.  Three "
        "deterioration signals are evaluated independently: surface-area change "
        "calculated as (area_now − area_prior) ÷ area_prior × 100; tissue composition "
        "shift (rise in % black / necrotic tissue, computed against the prior "
        "assessment); and depth change in millimetres where clinician-entered depth "
        "is available.  Any signal that exceeds its configured threshold raises an "
        "alert — no single parameter can mask deterioration in another.  When the "
        "trained deterioration head is available on UHN longitudinal data the same "
        "evaluation will be augmented with a learned early-warning signal."
    ),
}

# Table 29 — Calculation / period
TABLE_UPDATES[29] = {
    (1, 0): (
        "By default WoundAI compares the current assessment against the most recent "
        "prior assessment.  This matches the clinical reasoning of \"worse than last "
        "week\" and avoids the masking effect of a fixed time window, which can "
        "average out rapid deterioration that occurred mid-window.  Organisations can "
        "additionally enable a rolling-window comparison (7, 14, or 30 days) where "
        "assessment cadence justifies it; both modes can run simultaneously, with "
        "the worse of the two driving the alert."
    ),
}

# Table 30 — Configurable thresholds
TABLE_UPDATES[30] = {
    (1, 0): (
        "Yes.  The surface-area deterioration threshold is exposed as a UI dropdown "
        "(5%, 10%, 15%, 20%) and accepted programmatically via the "
        "deterioration_threshold_pct field in the /api/analyze request.  Tissue-shift "
        "thresholds, depth thresholds, alert severity, and the role-to-destination "
        "mapping are all administrator-configurable through a settings panel — no "
        "vendor involvement required.  Organisation-level defaults can be set, with "
        "per-unit overrides for high-acuity wards.  Every threshold change is logged "
        "to the audit log with administrator identity and timestamp."
    ),
}

# Table 31 — Thermal / oximetry
TABLE_UPDATES[31] = {
    (1, 0): (
        "WoundAI accepts wound images from two capture sources, selectable on the New "
        "Assessment screen: a standard iPad or mobile camera (white-light only), or a "
        "MolecuLight i:X / DX (white-light plus fluorescence).  Thermal imaging is "
        "supported as an optional upload through the same capture screen — WoundAI "
        "does not ship a thermal sensor, so clinical use requires either a "
        "smartphone-based thermal camera (FLIR ONE, Seek Compact) or a dedicated "
        "thermal device (Hyperview, eKare insight); the clinician captures the "
        "thermal image and uploads it alongside the visible-light photo.  WoundAI "
        "then runs a rule-based analysis on the thermal image and surfaces the "
        "metrics as discrete values for clinician review and Epic push.  A trained "
        "thermal-AI model would require a multi-month UHN data-collection "
        "partnership and is on the roadmap rather than fabricated today.  "
        "MolecuLight integration is implemented: WoundAI fetches the most recent "
        "paired white-light + fluorescence study for a given MRN from Epic via FHIR "
        "/ DICOM through the /api/emr/moleculight/{mrn} endpoint and runs OpenCV HSV "
        "bacterial-signal analysis — red porphyrin percentage (S. aureus and other "
        "porphyrin-producing organisms) and cyan signal percentage (Pseudomonas "
        "aeruginosa) — with the burden tier reported against the literature-cited "
        "1% and 5% thresholds.  This signal analysis is rule-based, not a "
        "vendor-validated model, and is flagged as such in the API response method "
        "and note fields.  Live MolecuLight study fetch requires UHN-side "
        "SMART-on-FHIR OAuth credentials and Epic's study / code mapping for the "
        "MolecuLight modality.  Oximetry — tissue oxygenation (StO₂) — is not "
        "implemented in v2 and would require a near-infrared spectroscopy device "
        "(Kent Imaging, Snapshot NIR); we treat it as a post-pilot expansion.  "
        "Core wound assessment is fully available today without any of these "
        "optional devices."
    ),
}

# Table 32 — Quantitative vs heat map
TABLE_UPDATES[32] = {
    (1, 0): (
        "Both.  When a thermal image is uploaded, WoundAI computes mean luminance — "
        "a proxy for relative surface temperature when calibrated against the "
        "sensor's metadata — along with the 95th-percentile luminance, the heat "
        "differential (P95 minus mean), and the hot-spot percentage (pixels above "
        "the 90th percentile).  A processed heat-map overlay is rendered alongside "
        "the visible-light wound image for clinical review.  A discrete quantitative "
        "wound temperature in °C can also be entered as a clinician override.  "
        "Published research indicates that a peri-wound to contralateral-limb "
        "temperature differential greater than 2°C is associated with early local "
        "infection or inflammation; when a calibrated quantitative thermal device "
        "is used at UHN, this threshold can be evaluated automatically and surfaced "
        "as an alert.  The current heat-map analysis is explicitly rule-based — a "
        "trained thermal-infection model is roadmap, not v2."
    ),
}

# Table 33 — Temperature → Epic
TABLE_UPDATES[33] = {
    (1, 0): (
        "Yes.  Wound temperature is mapped as a discrete FHIR Observation component "
        "using LOINC 8310-5 (Body temperature, Cel).  Peri-wound temperature, "
        "heat differential, and hot-spot percentage are added as additional "
        "components with locally-defined codes confirmed during UHN's Epic "
        "interface design.  All thermal values become trendable in the Epic chart "
        "alongside the wound dimensions and tissue percentages, so a clinician can "
        "watch the heat differential against the area trajectory in a single view."
    ),
}

# Table 34 — Discrete flags / alerts in Epic
TABLE_UPDATES[34] = {
    (1, 0): (
        "Yes.  When a deterioration threshold is met, WoundAI generates an "
        "Observation with an interpretation code of H (high) plus an accompanying "
        "alert payload that names the threshold that was breached, the prior and "
        "current values, and the patient identifier.  The alert is then delivered "
        "to Epic as one or more of: a flowsheet flag annotation on the assessment "
        "row, a chart alert visible to any clinician opening the chart, an In "
        "Basket message routed to the assigned care team, or a work-queue "
        "assignment to the wound-care service.  Destination configuration is "
        "negotiated during interface design with UHN's Epic team.  Today, "
        "/api/alerts/* endpoints construct and route these alerts in simulation; "
        "live Epic delivery is unblocked by App Orchard registration and the "
        "Notification API endpoint URL."
    ),
}

# Table 35 — Where alerts appear in Epic
TABLE_UPDATES[35] = {
    (1, 0): (
        "WoundAI is designed to deliver each deterioration alert into Epic at up to "
        "four destinations, with the combination configurable per UHN's preference: "
        "(1) Chart Alert — visible to any clinician opening the patient chart; (2) "
        "Epic In Basket — a structured message containing the full assessment "
        "summary and a deep-link back to the wound flowsheet so the recipient lands "
        "in context; (3) Work Queue — the patient is added to the wound-care "
        "review queue for the relevant service; (4) Flowsheet Notation — a flag "
        "annotation on the wound assessment row itself, so the deterioration is "
        "visible to any clinician opening the flowsheet later.  Which combinations "
        "are active for which alert types is controlled by UHN's Epic and "
        "wound-care teams during interface design."
    ),
}

# Table 36 — Role-based alerts
TABLE_UPDATES[36] = {
    (1, 0): (
        "Yes.  Internal alert objects carry an explicit role field — Bedside Nurse, "
        "Wound Care CNS / Wound Care Team, Attending Physician — and the GET "
        "/api/alerts/{mrn}?role={role} endpoint filters accordingly.  Default "
        "routing: (1) Bedside Nurse — real-time in-app notification plus Epic In "
        "Basket message; (2) Wound Care CNS and team — high-priority In Basket "
        "plus work-queue assignment; (3) Attending Physician — In Basket "
        "notification when the wound reaches Stage IV, when infection risk crosses "
        "the High threshold, or when deterioration is sustained across three "
        "consecutive assessments.  The role-to-destination mapping is fully "
        "configurable to UHN's existing RBAC policy and can be tuned per ward."
    ),
}


# ---------- driver ----------

def main():
    doc = Document(SRC)

    # Apply paragraph updates
    for idx, new_text in PARA_UPDATES.items():
        set_paragraph_text(doc.paragraphs[idx], new_text)

    # Apply table updates
    for ti, cell_updates in TABLE_UPDATES.items():
        table = doc.tables[ti]
        for (r, c), new_text in cell_updates.items():
            if r < len(table.rows) and c < len(table.rows[r].cells):
                set_cell_text(table.rows[r].cells[c], new_text)

    # Special handling: Table 7 — we replaced row 15 with MolecuLight; the original
    # had Health Canada at row 15.  Append a new row at the end for Health Canada.
    t7 = doc.tables[7]
    new_row = t7.add_row()
    new_row.cells[0].text = ""
    new_row.cells[1].text = ""
    new_row.cells[2].text = ""
    set_cell_text(new_row.cells[0], "Health Canada clearance")
    set_cell_text(new_row.cells[1], "📍 Roadmap")
    set_cell_text(new_row.cells[2], "Clinical validation pilot with UHN — target Q3 2026 submission")

    # Add a row to Technical Architecture table (T6) for MolecuLight fluorescence integration
    t6 = doc.tables[6]
    new_row = t6.add_row()
    set_cell_text(new_row.cells[0], "Fluorescence Imaging Integration")
    set_cell_text(
        new_row.cells[1],
        "MolecuLight i:X / DX captures sent through Epic (DICOM-WADO or DocumentReference "
        "under Media Manager); WoundAI fetches the most recent paired white-light + "
        "fluorescence study by MRN from Epic FHIR via /api/emr/moleculight/{mrn} and runs "
        "OpenCV HSV bacterial signal analysis locally — red porphyrin % (S. aureus and "
        "other porphyrin-producers), cyan signal % (Pseudomonas), and a burden tier per "
        "the literature 1% / 5% thresholds.  Offline manual WL+FL upload supported as a "
        "fallback.  WoundAI is not affiliated with MolecuLight Inc.",
    )

    doc.save(DST)
    print(f"Wrote: {DST}")


if __name__ == "__main__":
    main()

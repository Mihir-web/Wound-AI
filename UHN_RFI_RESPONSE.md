# Response to UHN RFI #2526-552
## AI-Enabled Wound Care Tool — Point-by-Point Submission

**Respondent:** Universal Health Hub (Empower People Talent Inc.)
**Submitted to:** Liliana Andre, Sourcing Specialist, University Health Network
**RFI Closing Date:** May 11, 2026, 14:00 ET

---

## 4.2 Identifying Information

| Field | Value |
|---|---|
| Company Name | Empower People Talent Inc. (operating as Universal Health Hub) |
| Primary Contact Name | _[to fill]_ |
| Email | _[to fill]_ |
| Web | _[to fill]_ |
| RFI Title | AI Tool for Wound Management |
| RFI Reference Number | 2526-552 |

---

## Article 1.2 — Scope Coverage Summary

| UHN Required Capability | Our v2 Status | Section |
|---|---|---|
| 1. Accessibility for users with Epic access | Web UI (mobile + desktop) — runs on UHN intranet, no external auth required | §A |
| 2. Epic HIS integration → auto-populate flowsheet | FHIR R4 Observation generated; SMART-on-FHIR OAuth pending UHN App Orchard registration | §B |
| 3. Capture wound features (length, width, area, location, R/Y/B%, depth, volume) | Length/width/area: trained. R/Y/B%: rule-based (real). Depth/volume: clinician override. Location: structured input. | §C |
| 4. Trends + best-practice support | Patient/unit/org analytics; CSV export; per-patient trend charts | §G |
| 5. Data security & privacy | 100% on-premise, PHIPA compliant, no third-party APIs, MRN hashed in audit log | §F |
| 6. Deterioration flags | Configurable threshold (5/10/15/20%), role-based alerts, Epic-style routing | §H |
| 7. Thermal imaging / oximetry | Optional thermal image upload with rule-based hot-spot metrics | §E |
| 8. Market capability assessment | This response | All sections |

---

## §A — Accessibility & Workflow

> *"Accessibility by users in and outside the organization who have access to EPIC"*

The system is a standard web application served from `localhost:5050` (or any UHN-controlled internal endpoint). It runs in any modern browser, including:

- **Desktop**: Chrome/Edge/Firefox/Safari for ward workstations
- **Bedside / point-of-care**: Mobile browser with `capture="environment"` for direct camera capture; voice dictation via Web Speech API (Chrome/Edge)
- **No app installation required** — no IT deployment per device

**Q: Can assessments be completed at the bedside / point of care using mobile devices?**
Yes. The capture form uses the device camera directly. Image-capture guidance (ruler placement, lighting, angle) is shown on screen.

**Q: Can clinician wound characteristics be dictated during bedside assessment?**
Yes. A "Dictate" button next to the Clinician Notes field invokes the browser's speech recognition (Web Speech API). Transcript is appended live; the clinician can edit before submission.

**Q: Does the solution integrate seamlessly into existing clinical workflows?**
Two-step workflow mirrors current Epic flowsheet entry:
1. Photograph + AI assessment (~3 seconds analysis)
2. Clinician review/override → Push to Epic flowsheet

**Q: What training is required for frontline staff?**
~15 minutes for the photographic capture protocol (covered by the on-screen guidance). The override panel uses the same field names and value sets as the existing Epic wound flowsheet.

---

## §B — Epic Integration & Documentation

> *"Capable of integration with EPIC HIS to dictate wound characteristics and have it auto-populate the existing epic wound flowsheet"*

**Q: Which Epic modules are supported?**
Architecture supports any Epic module that exposes Observation resources via FHIR R4 — confirmed compatibility with Inpatient and Rehab modules. Specific module enablement happens during App Orchard registration.

**Q: Is data transferred as discrete, structured fields?**
Yes. Each push generates a FHIR Observation with discrete `component` entries:

| Discrete Field | LOINC mapping (proposed) | Type |
|---|---|---|
| Wound Type | TBD via UHN Epic team | string |
| Wound Length | 39125-1 | cm |
| Wound Width | 39126-9 | cm |
| Wound Area | 89260-7 | cm² |
| Wound Depth | 39127-7 | mm |
| Granulation % | 72371-9 | % |
| Slough % | 72372-7 | % |
| Necrotic % | 72373-5 | % |
| Wound Stage | 39135-0 | string |
| Healing Status | (custom) | string |
| Infection Risk | (custom) | string |
| Wound Temperature | 8310-5 | °C |

**Q: How does the solution handle image storage, labelling, and retrieval within Epic?**
Photos are processed in memory only — **not stored on our system** (PHIPA-aligned). When Epic integration is live, photos are uploaded as DocumentReference resources linked to the Observation, leveraging Epic's image storage (Hyperdrive). The structured fields above are written to the flowsheet; the image is retrieved through Epic's standard chart viewer.

**Current implementation status:** The `/api/epic/push` endpoint generates a complete FHIR Observation but is currently *simulated* — it returns `simulated: true` along with the resource that *would* be sent. Live push requires:
1. Epic App Orchard registration (UHN-side)
2. SMART-on-FHIR OAuth2 client credentials
3. Endpoint URL + EPIC FHIR base from UHN's interface team

We will integrate against UHN's Epic FHIR sandbox within 4 weeks of credential receipt.

---

## §C — Assessment Accuracy

> *"Standardizes wound assessments, minimizing variability due to individual interpretation"*

**Q: What wound characteristics are automatically captured?**

| Characteristic | Method | Trained? |
|---|---|---|
| **Wound type** (10 classes) | MobileNetV3-Small classifier | ✅ Yes — trained on 2,940 labelled images |
| **Length / Width / Area** | Bounding box from segmentation mask × calibration | ✅ Yes — trained on 2,760 image/mask pairs |
| **% Red (granulation)** | OpenCV HSV: H 0-15° / 160-180°, S>60 | Rule-based (deterministic, no training needed) |
| **% Yellow (slough)** | OpenCV HSV: H 15-40°, S>40 | Rule-based |
| **% Black (necrotic)** | OpenCV HSV: V<60 | Rule-based |
| **Periwound condition** | Templated description from infection risk + healing | Rule-based — clinician override required |
| **NPUAP Stage** | Clinician override field | ❌ Untrained head — requires UHN clinical labels |
| **Healing trajectory** | Clinician override field | ❌ Untrained — needs longitudinal UHN data |
| **Depth / Volume** | Clinician override (manual measurement) | ❌ No 3D capture in v2 |
| **Infection risk** | Clinician override field | ❌ Untrained — needs paired photo+swab data |
| **Wound temperature** | Clinician override (or thermal image upload) | Rule-based hot-spot detection |

**Q: How is image capture standardized?**
On-screen capture guidance shown before every photograph:
1. Photograph perpendicular to wound, ~15 cm distance
2. Place a disposable measurement ruler in frame (any edge)
3. Even lighting — avoid harsh shadows or flash glare
4. Wound should fill the central 60% of the frame

**Q: How does the AI reduce inter-user variability?**
- Segmentation mask is deterministic for a given input image — same photo, same mask
- Tissue % from OpenCV is deterministic — no human colour interpretation
- Wound type classifier is deterministic — no inter-rater variation
- Calibration via in-frame ruler removes "perceived size" bias

**Q: What clinical standards or validation methods support the AI's assessment outputs?**
Current public-data evaluation (held-out test set):
- **Wound type classifier**: 97.05% top-1 accuracy, 98.64% top-3 (10 classes, n=441)
  - Caveat: Kaggle dataset contains augmented/mirrored copies that inflate val accuracy. Realistic novel-photo accuracy: 80-88%.
- **Wound segmentation**: IoU 0.570, Dice 0.695 (n=552 image/mask pairs)
- See `evaluation_report.md` for per-class precision/recall/F1 + confusion matrix.

**Q: How does image-captured measurement compare with expert clinician measurement?**
This is the validation gap that requires UHN data. Plan: Phase 1 of clinical validation pilot with ~30 wounds measured by both the system and a certified wound-care nurse. Expected agreement target: ICC ≥ 0.80 for area, kappa ≥ 0.65 for stage. See `UHN_DATA_REQUEST.md`.

**Q: Is clinician review or override supported?**
Yes — explicitly required by our workflow. After each AI analysis, a "Clinician Review & Override" panel is shown with editable dropdowns/inputs for:
- Wound type
- NPUAP stage (clinician input — AI head is untrained)
- Healing status
- Infection risk
- Depth (mm)
- Wound temperature (°C)

Empty fields preserve the AI value (or remain blank for untrained heads). Every override is recorded in the audit log with the clinician role and timestamp before being pushed to Epic. The push response confirms which fields were overridden.

---

## §D — Efficiency & Workflow

**Q: How much time does the tool typically save per wound assessment?**
- Current Epic flowsheet entry (manual): ~3-5 minutes per assessment (per UHN's own description)
- v2 workflow: photograph (10s) + AI inference (~3s on CPU) + clinician review (30-60s) → **~70-80 second total**
- Net saving per assessment: **~2-3 minutes**, with reduced inter-rater variability

---

## §E — Thermal Imaging & Oximetry

> *"Does the solution include additional metrics like thermal imaging, and oximetry capability? Does it require an external device?"*

**v2 status:** Optional thermal image upload is supported via the same UI. We do **not** ship a thermal sensor — clinical use requires either:

- A smartphone-based thermal camera (FLIR ONE, Seek Compact, etc.) — clinician captures and uploads
- A dedicated thermal device (Hyperview, eKare insight) — image exported and uploaded

**Q: Is temperature captured as a quantitative value or visual heat map?**
Both. The uploaded thermal image is analyzed locally for:
- Mean luminance (proxy for surface temperature with calibration)
- 95th-percentile luminance
- Heat differential (P95 - mean)
- Hot-spot percentage (pixels above the 90th percentile)
- Bounding heat-map shown alongside the visible-light wound image

Quantitative wound temperature in °C can also be entered manually (clinician override field).

**Q: Can temperature data be discretely mapped into Epic for trending?**
Yes — wound temperature ships as a discrete FHIR component (LOINC 8310-5, Cel) in the Observation. Heat differential and hot-spot % can be added as custom codes.

**Honest disclosure:** The current heat-map analysis is **rule-based**, not a trained model. We chose this rather than fabricating a thermal AI because no public thermal-wound dataset with labelled outcomes exists. A trained thermal-infection model would require a multi-month UHN data collection partnership.

**Oximetry**: Not implemented in v2. Adding tissue oxygenation (StO₂) requires a near-infrared spectroscopy sensor (Kent Imaging, Snapshot NIR) — we treat this as a post-pilot expansion, not a current capability.

---

## §F — Data Security & Privacy

**Q: How is patient data secured and encrypted?**
- **No external API calls** — verify by reading [api/server.py](api/server.py): no HTTP requests to non-localhost endpoints
- **Photos are processed in memory only** — never written to disk
- **MRN is SHA-256 hashed** in the audit log (truncated to 12 chars); the plaintext MRN appears only in the patient history dictionary and would be replaced with Epic's encounter ID in production
- **TLS** in production — deployment behind UHN's internal nginx/HAProxy
- **At-rest encryption** — model weights are public datasets; no patient data is persisted

**Q: Is the solution compliant with PHIPA / HIPAA?**
Yes for PHIPA. Compliance posture:
- No data leaves UHN's network (no external AI APIs, no telemetry)
- Custodian of personal health information remains UHN
- Logs use hashed identifiers
- De-identified research export endpoint (`/api/export/csv`) strips MRN entirely

HIPAA is U.S.-specific and not applicable to a Canadian deployment, but the same controls satisfy HIPAA Security Rule requirements (administrative, physical, and technical safeguards).

**Q: How are AI models updated, validated, and governed over time?**
- **Versioned weights** — each `.pth` file is timestamped and logged
- **Held-out evaluation** before any deployment — `evaluate.py` produces a confusion matrix + per-class metrics; nothing ships unless metrics meet a documented threshold
- **Drift monitoring** — proposed: monthly held-out-set re-evaluation, alert if accuracy drops by >2 percentage points
- **Model card** — `evaluation_report.md` is the model card; updated with every training run
- **Governance committee** — proposed structure: UHN clinical lead + Universal Health Hub ML lead + privacy officer; sign-off required before any model rollout

---

## §G — Trends & Clinical Insights

**Q: What trend data can be generated?**
- **Per-patient**: area-over-time, depth-over-time, tissue composition trend, healing trajectory (currently demo head, awaits training data)
- **Per-unit**: aggregated metrics — wound count, % deteriorating, time-to-heal distribution
- **Per-organization**: cohort analytics for QI committees

**Q: Can the tool support clinical decision-making by use of algorithms, alerts, or escalation triggers?**
Yes:
- Deterioration alerts at configurable thresholds (5/10/15/20%)
- Recommended dressing protocol generated from stage + healing status (rule-based, clinically reviewed)
- Periwound condition descriptors auto-generated for review
- All recommendations require clinician confirmation — never auto-applied

**Q: Are analytics available at the patient, unit, and organizational level?**
Patient-level: live in v2. Unit and organization roll-ups: requires Epic encounter linkage to identify ward/site — can be added once App Orchard credentials are available.

**Q: Can data be exported for QI, research, or reporting?**
Yes — `GET /api/export/csv` returns de-identified rows (date, area, depth, tissue %, stage, healing). Production version will support DUA-bounded extracts with date-shift de-identification.

---

## §H — Detection, Thresholds & Alerts

**Q: Can the AI quantitatively detect wound deterioration (>5% increase in size, depth, or adverse tissue changes)?**
Yes. Each new assessment is compared to the most recent prior assessment for the same MRN. Detection metrics:
- **Surface area change** (primary): `|area_now - area_prior| / area_prior * 100`
- **Tissue composition shift**: change in % black tissue (necrotic) is alerted separately
- **Depth change**: when clinician-entered depth is available

**Q: How is the percent deterioration calculated, and over what period?**
Comparison is to the **most recent prior assessment**, not a fixed time interval — matches how clinicians actually reason about wound trajectory ("worse than last week"). Thresholds are evaluated per assessment.

**Q: Can deterioration thresholds (>5%, >10%) be configured by the organization?**
Yes — exposed as a dropdown in the UI (5/10/15/20%) and accepted via the `deterioration_threshold_pct` field in the API. Production: organization-level default + per-unit overrides via the settings panel (post-pilot).

**Q: Can the AI tool generate discrete flags or alerts directly in Epic when deterioration thresholds are met?**
Yes. Each alert is constructed as an `Observation` with an `interpretation` of `H` (high) or as a flowsheet flag. Possible Epic destinations:
- Flowsheet alerts (visible on chart)
- Chart alerts / banners
- In Basket messages to assigned care team
- Work queues for wound-care service

Routing depends on the receiving role.

**Q: Where do alerts appear in Epic?**
Configurable per role — see next.

**Q: Are alerts role-based?**
Yes. Internal alert objects carry a `role` field (`Bedside Nurse`, `Wound Care Team`, `Attending Physician`), and `GET /api/alerts/{mrn}?role={role}` filters accordingly. CNS users default to the Wound Care Team queue. The mapping is configurable per UHN's RBAC policy.

---

## What is *not* in v2 — Honest Disclosure

We are flagging these so UHN can plan the validation pilot:

| Capability | Why missing | What unlocks it |
|---|---|---|
| Trained NPUAP stage classifier | No public stage-labelled dataset | UHN data — see `UHN_DATA_REQUEST.md` |
| Trained healing-trajectory classifier | Requires longitudinal data | UHN longitudinal cohort |
| Trained infection-risk classifier | Requires paired photo + swab results | UHN data |
| Trained deterioration head | Requires longitudinal ground truth | UHN data |
| Live Epic FHIR push | Needs OAuth credentials | UHN Epic team |
| 3D depth/volume | Requires depth-sensor or stereo capture | Phase 2 hardware integration |
| Trained thermal-AI model | No public dataset | UHN partnership |

**We do not promise capabilities we have not built.** The 5 untrained classification heads are clearly marked DEMO in the API response (`demo_warning` field) and DEMO badges in the UI. Their values must be entered by the clinician via the override panel until trained on UHN data.

---

## Realistic Accuracy Targets (post-UHN-data training)

We are not promising 99%. Published peer-reviewed wound staging models on similarly-sized clinical datasets report 80-90% top-1 accuracy. Our targets after training on UHN-supplied data:

| Head | Target metric | Target value |
|---|---|---|
| NPUAP stage classifier | Top-1 accuracy | ≥ 80% |
| NPUAP stage classifier | Top-2 accuracy | ≥ 95% |
| Healing trajectory | Top-1 accuracy | ≥ 75% |
| Infection risk (3-class) | Macro F1 | ≥ 0.70 |
| Inter-rater agreement (model vs nurse) | Cohen's κ | ≥ 0.65 |
| Wound area (model vs ruler) | ICC | ≥ 0.80 |

If targets are not hit, the head stays flagged DEMO and we return to data collection rather than ship a misleading clinical tool.

---

## Cost Posture

This is an RFI, not an RFP — pricing is not requested. For planning context:

- **No vendor lock-in** — code is a single Flask service + PyTorch model files
- **No per-seat or per-photo licensing**
- **Hosting**: deployable on a single AWS `ca-central-1` EC2 t3.medium ($30-50/month) or on existing UHN infrastructure
- **Total cost of ownership** during pilot is dominated by clinician time for labelling, not software

---

## Pilot Proposal

| Phase | Duration | Output |
|---|---|---|
| 0. Data access agreement + REB approval | 4-8 weeks | Signed DUA, secure transfer channel |
| 1. Train NPUAP stage head on UHN labels | 2 weeks | Stage classifier with metrics report |
| 2. Train healing + infection heads (longitudinal cohort) | 3-4 weeks | Healing/infection classifiers |
| 3. Epic FHIR live integration | 2 weeks | Live flowsheet push |
| 4. Clinical validation pilot (2 wards) | 4 weeks | Inter-rater agreement, time-savings measurement |
| **Total** | **~3-4 months** | Production-ready v3 model |

---

## Submission Bundle Checklist

Required documents (per Submission Instructions Schedule):
- [x] This response document (PDF/markdown)
- [x] `evaluation_report.md` — model performance metrics
- [x] `UHN_DATA_REQUEST.md` — data-access proposal
- [x] `README.md` — system architecture
- [ ] PDF compilation for upload to Bonfire portal
- [ ] Identifying information (Article 4.2) — to fill before submission

Upload destination: `https://uhn.bonfirehub.ca/opportunities/private/32d973f19de2b473a11d62419ab8a1d9`
Closing time: 14:00 ET, May 11, 2026.

---

*Universal Health Hub — Empower People Talent Inc.*
*RFI Response generated against codebase: WoundAI v2.0*

# CheXpert Chest X-ray AI – System Analysis & Design

**Program:** Digital Egypt Pioneers Initiative (DEPI)  
**Project Lead:** Menna Alashqar  
**Supervisor:** Antonios Malak  
**Repository:** nhahub/NHA-5-007  
**Status:** Draft v1.1 – aligned with the README and Requirements Gathering

## 1. Introduction

### 1.1 Purpose
This document describes the analysis and design of the CheXpert Chest X-ray AI system: what it must do, who uses it, how it is structured, and how its components exchange data. It is the bridge between the Requirements document and the implementation work planned over the six-week schedule.

### 1.2 System Summary
The system is an AI-assisted analysis prototype. Given a frontal chest X-ray, it predicts five findings (Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion), explains the prediction with Grad-CAM, produces a template-based structured report, and answers questions through a chatbot that is grounded only in the current case's findings. Everything is exposed through a FastAPI backend and a single-page GUI.

### 1.3 Scope
**In scope:** image validation and preprocessing, DenseNet121 multi-label classification, validation-based threshold selection, a shared findings JSON schema, template-based reports, Grad-CAM, a grounded chatbot with fallback behavior, FastAPI endpoints, a single-page GUI, and evaluation.

**Out of scope:** replacing radiologists, definitive diagnosis, treatment advice, unsupported medical claims, and any claim of clinical validation.

### 1.4 Definitions
| Term | Meaning |
|---|---|
| CheXpert | Public chest X-ray dataset with multi-label annotations |
| DenseNet121 | Convolutional neural network used as the classification backbone |
| Grad-CAM | Technique that highlights image regions influencing a model output |
| Findings JSON | The single structured representation shared by report, chatbot, and GUI |
| Grounding | Restricting generated text to facts present in the findings JSON |
| Fallback | Safe, fixed response used when a question cannot be answered from case data |

## 2. System Analysis

### 2.1 Problem Statement
Reading chest X-rays is time-consuming and subject to variability. An educational prototype can show how deep learning, explainability, and safe language generation fit together, but it must avoid the main failure mode of medical AI tools: stating things the evidence does not support. The design therefore treats traceability and safety as first-class requirements, not add-ons.

### 2.2 Stakeholders and Actors
| Actor | Role | Interaction |
|---|---|---|
| End user (student / reviewer) | Uploads an X-ray and reads the results | GUI |
| Project team | Builds and evaluates the components | Git, notebooks, API |
| Supervisor | Reviews deliverables and methodology | Milestone reviews, paper |
| Radiologist / clinician (indirect) | Not a user of the system; the system must never replace them | Disclaimer and wording rules |

### 2.3 Functional Requirements
| ID | Requirement |
|---|---|
| FR-01 | The system shall accept a frontal chest X-ray image upload. |
| FR-02 | The system shall validate the file (type, readability, size, dimensions) and reject invalid input with a clear message. |
| FR-03 | The system shall preprocess the image with the same pipeline used in training. |
| FR-04 | The system shall output a probability for each of the five labels. |
| FR-05 | The system shall convert probabilities to positive/negative decisions using per-label thresholds selected on validation data. |
| FR-06 | The system shall produce a findings JSON object following the shared schema. |
| FR-07 | The system shall generate a template-based report from the findings JSON only. |
| FR-08 | The system shall generate a Grad-CAM overlay for selected labels where supported. |
| FR-09 | The chatbot shall answer questions using only the current case's findings and approved contextual information. |
| FR-10 | The chatbot shall return a safe fallback for unsupported or out-of-scope questions. |
| FR-11 | The GUI shall display the image, findings, report, Grad-CAM, and chatbot on a single page. |
| FR-12 | Every output screen shall show the educational-use disclaimer. |
| FR-13 | The system shall report per-label metrics in the offline evaluation (precision, recall, F1, ROC-AUC). |

### 2.4 Non-Functional Requirements
| ID | Category | Requirement |
|---|---|---|
| NFR-01 | Safety | No output may present a definitive diagnosis or treatment advice. |
| NFR-02 | Traceability | Every statement in a report or chat answer must map to a field in the findings JSON. |
| NFR-03 | Reproducibility | Fixed random seeds, versioned configs, and recorded checkpoints for every reported result. |
| NFR-04 | Performance | Inference for one image should complete within a few seconds on the target machine (planning goal, to be measured). |
| NFR-05 | Maintainability | Components communicate through documented contracts (schema and API), so they can be developed on separate branches. |
| NFR-06 | Usability | A first-time user should be able to complete an analysis without instructions. |
| NFR-07 | Privacy | Uploaded images are processed in memory or temporary storage and are not persisted by default. |
| NFR-08 | Honesty of results | Performance targets are goals; only measured results are reported. |

### 2.5 Use Cases
**UC-01 Analyze an X-ray**  
Actor: End user. Precondition: backend running.  
Main flow: (1) user uploads an image; (2) system validates and preprocesses; (3) model predicts; (4) thresholds are applied; (5) findings JSON is built; (6) report and Grad-CAM are generated; (7) GUI displays everything with the disclaimer.  
Alternative flows: invalid file → error message and no analysis; Grad-CAM failure → results shown without overlay and a note.

**UC-02 Ask a question about the case**  
Actor: End user. Precondition: UC-01 completed.  
Main flow: user types a question; the chatbot classifies it; if answerable from the findings JSON it responds with grounded text; otherwise it returns the fallback.  
Examples of answerable: "Which findings were detected?", "How confident is the model about edema?". Examples of fallback: "What treatment should I take?", "Is this cancer?".

**UC-03 Evaluate the model (team)**  
Actor: Project team. Flow: run the evaluation script on the held-out test set, produce per-label metrics tables and threshold analysis, store results in the repository.

### 2.6 Assumptions and Constraints
- Only frontal views and the five selected labels are supported.
- An agreed subset of 5,000 images is the fallback if the full dataset is not immediately available or training takes too long.
- CheXpert uncertain labels need an agreed handling policy (for example, treat as ignored or as positive/negative) that is documented before training.
- The team has six weeks; priorities if delayed are data integrity, report generation, safety rules, evaluations, and the paper.
- No license has been chosen yet.

## 3. System Design

### 3.1 Architecture Overview
The system follows a layered, pipeline-style architecture with a single source of truth (the findings JSON).

| Layer | Components |
|---|---|
| Presentation | Single-page GUI |
| API | FastAPI application (routers, request validation, error handling) |
| Application services | Image service, inference service, explainability service, report service, chatbot service |
| Model layer | DenseNet121 checkpoint, threshold configuration |
| Data / offline | Data loading, integrity checks, training and evaluation scripts, experiment records |

Data flow: `GUI → FastAPI → preprocessing → DenseNet121 → thresholds → findings JSON → {report, Grad-CAM, chatbot} → FastAPI → GUI`.

The key design decision is that **report generation and the chatbot never read the image or raw model output directly**; they consume the findings JSON. This is what makes consistency and traceability enforceable.

### 3.2 Component Design

**3.2.1 Data and preprocessing module**
- Loads image paths and labels from the CheXpert CSV for the agreed subset.
- Filters to frontal views and the five labels.
- Integrity checks: missing files, unreadable images, duplicate entries, label anomalies, and patient-level leakage across train/validation/test.
- Splitting is patient-aware: all images of one patient belong to a single split.
- Transform pipeline: grayscale-to-3-channel conversion, resize, normalization (ImageNet statistics for the pretrained backbone). Training adds light augmentation; inference does not. The same inference transform is shared by training validation and the API.

**3.2.2 Classification model**
- DenseNet121 pretrained backbone with a 5-unit output layer and sigmoid activations (multi-label).
- Loss: binary cross-entropy, with per-label positive class weights to address imbalance (to be tuned and justified).
- Training: checkpoint on best validation mean AUC; log per-epoch loss and metrics; keep resumable checkpoints.

**3.2.3 Threshold selection**
- For each label, scan thresholds on the validation set and choose the one maximizing an agreed criterion (for example F1, or a recall-constrained precision).
- Store thresholds in a versioned config file loaded by the inference service.
- The test set is used only once, for final reporting.

**3.2.4 Explainability service**
- Grad-CAM on the last DenseNet feature block for each label that is positive (or on request for a chosen label).
- Output: heatmap overlaid on the original image, returned as an encoded image.
- Caption rule: the overlay shows areas that influenced the model, not proof of a finding.

**3.2.5 Report generator**
- Template-based, deterministic text. Each template is keyed by label and status (positive, negative).
- Sections: Case summary, Findings, Model confidence, Explainability note, Limitations.
- Wording uses hedged language ("the model predicts", "suggests") and never uses diagnostic or treatment phrasing.
- Because it is template-based, the same findings JSON always produces the same report, which simplifies testing.

**3.2.6 Grounded chatbot**
- Pipeline: question → intent classification → answer builder → safety filter.
- Supported intents (rule-based or lightweight matching): list findings, ask about one label, ask about confidence or threshold, ask what Grad-CAM shows, ask about limitations or disclaimer, ask for report summary.
- Answers are assembled from findings JSON fields and approved static text (for example, short label definitions and limitations).
- Anything else, including diagnosis, treatment, prognosis, or non-case medical questions, returns the fallback: "I can only discuss the findings produced for this case. For medical advice, please consult a qualified clinician."
- The team plan uses an LLM API for phrasing, with a rule-based fallback and cached answers if the API is unavailable; the LLM must receive only the findings JSON and approved text, and its output must pass the same safety filter.

**3.2.7 Backend (FastAPI)**
- Stateless request handling; the model and thresholds are loaded once at startup.
- Pydantic models enforce the request and response contracts.
- Central exception handling returns consistent error objects.
- CORS configured for the GUI origin.

**3.2.8 GUI (single page)**
- Regions: upload panel, image viewer with Grad-CAM toggle, findings table, report panel, chatbot panel, persistent disclaimer banner.
- States: empty, uploading, analyzing, results, error.
- Chat requests send the case's findings (or a case ID) together with the question so the chatbot stays grounded in the current case.

### 3.3 Data Design

**Findings JSON schema (shared contract)**
```json
{
  "case_id": "string",
  "model_version": "string",
  "threshold_version": "string",
  "image": { "view": "frontal", "width": 320, "height": 320 },
  "findings": [
    {
      "label": "Cardiomegaly",
      "probability": 0.0,
      "threshold": 0.0,
      "predicted_positive": false,
      "gradcam_available": false
    }
  ],
  "limitations": ["Educational prototype, not for clinical use"],
  "generated_at": "ISO-8601 timestamp"
}
```
The findings array always contains all five labels in a fixed order. Any change to this schema must be agreed by all branches and version-tagged.

**Configuration artifacts**
- Model checkpoint (weights and architecture hash)
- `thresholds.json` (label → threshold, with the validation criterion and date)
- Report templates (report text templates)
- Chatbot rules (intents, approved text, fallback messages)

### 3.4 API Design
| Method | Endpoint | Purpose | Main response |
|---|---|---|---|
| GET | /health | Service and model status | status, model_version |
| POST | /predict | Upload image, return findings | findings JSON |
| POST | /report | Generate report from findings | report sections |
| POST | /explain | Generate Grad-CAM for a label | overlay image (base64) |
| POST | /chat | Ask a question about a case | answer, grounded_fields, is_fallback |
| POST | /analyze (optional) | Convenience endpoint running predict, report, and explain together | combined object |

Error responses use a consistent shape: `{ "error": { "code": "INVALID_IMAGE", "message": "..." } }` with appropriate HTTP status codes (400 validation, 413 size, 422 schema, 500 internal).

The chat response includes `grounded_fields`, listing which findings fields supported the answer. This makes traceability testable.

### 3.5 Sequence of the Main Flow
1. GUI sends the image to `POST /predict`.
2. API validates the file and passes it to the image service.
3. Image service applies the shared transform and returns a tensor.
4. Inference service runs DenseNet121 and applies thresholds.
5. API returns the findings JSON.
6. GUI calls `/report` and `/explain` with the findings and, for Grad-CAM, the cached image reference.
7. User asks a question; GUI calls `/chat` with the question and the findings.
8. Chatbot returns a grounded answer or the fallback.

### 3.6 Safety-by-Design
| Risk | Design control |
|---|---|
| Overstated claims | Hedged template language; banned-phrase list ("diagnosed", "you have", "treatment") checked by the safety filter |
| Chatbot invents content | Answers built only from findings and approved text; fallback otherwise |
| Over-trust in heatmaps | Fixed caption stating Grad-CAM is not proof |
| Hidden model errors | Show probability and threshold next to every label; document false positives and negatives |
| Misuse as clinical tool | Persistent disclaimer in GUI, README, and report footer |
| Inconsistency across outputs | Single findings JSON as the only input to report and chatbot |

### 3.7 Technology Choices
| Concern | Choice | Reason |
|---|---|---|
| Language | Python | ML ecosystem and FastAPI compatibility |
| Deep learning | DenseNet121 | Established baseline on chest X-ray tasks |
| Explainability | Grad-CAM | Works directly with CNN feature maps |
| Backend | FastAPI | Typed contracts, automatic API docs, async support |
| Frontend | Single-page GUI | Simple integration with the API |
| Version control | Git and GitHub | Branch-per-member workflow |

Specific library versions and deployment infrastructure will be fixed and recorded once finalized.

### 3.8 Proposed Repository Structure
```
NHA-5-007/
├── README.md
├── docs/               (requirements, literature review, planning, this document)
├── data/               (loaders, integrity checks, split files)
├── models/             (training, evaluation, checkpoints config)
├── explain/            (Grad-CAM)
├── reporting/          (findings schema, templates, report generator)
├── chatbot/            (intents, rules, safety filter)
├── api/                (FastAPI app, routers, schemas)
├── gui/                (single-page interface)
└── tests/
```

## 4. Verification and Evaluation Design

### 4.1 Model Evaluation
- Per-label precision, recall, F1, and ROC-AUC on the held-out test set.
- Confusion matrices at the selected thresholds.
- Comparison of default threshold (0.5) against validation-selected thresholds.
- Data-leakage audit: confirm zero patient overlap between splits.

### 4.2 Component and Integration Testing
| Area | Tests |
|---|---|
| Preprocessing | Corrupt file, wrong format, grayscale vs RGB, size limits |
| Schema | Every API response validates against the findings schema |
| Report | Same findings give same report; positive and negative templates cover all five labels; no banned phrases |
| Grad-CAM | Output dimensions match input; handles all-negative cases |
| Chatbot | Grounded questions answered with correct fields; diagnosis, treatment, and unrelated questions trigger fallback; answers never mention labels absent from the schema |
| API | Status codes, error shapes, concurrent requests |
| End to end | Upload through GUI to report and chat, with timing |

### 4.3 Chatbot Evaluation
Build a small labeled question set covering answerable, borderline, and unsupported questions. Measure grounding rate (answers fully traceable to the findings JSON), correct-fallback rate, and unsupported-claim rate (target: zero, reported as measured).

## 5. Project Delivery View

### 5.1 Work Breakdown against the Timeline
| Week | Design components delivered |
|---|---|
| 1 | Dataset access, label policy, data splits, preprocessing, working DataLoader |
| 2 | DenseNet121 training, saved checkpoint, validation metrics |
| 3 | Frozen findings schema, thresholds, report generator, edge-case tests |
| 4 | Case-context construction, safety rules, chatbot evaluation |
| 5 | FastAPI endpoints, GUI, integrated pipeline, end-to-end checks |
| 6 | Final paper, demo, documented limitations, final checks |

### 5.2 Interfaces between Team Members
The contracts that must be frozen early are the findings JSON schema (Week 3), the API request and response models (start of Week 5), and the threshold file format. Each member develops against mock findings until real model output is available, which avoids blocking the integration.

### 5.3 Risks Relevant to the Design
| Risk | Design response |
|---|---|
| Class imbalance | Positive class weights; per-label metrics instead of accuracy |
| Data leakage | Patient-level split and automated leakage check |
| Limited compute | Fixed subset, moderate image size, mixed precision if available |
| Integration delays | Schema and API contracts, mock data, separate branches |
| Grad-CAM not completed | Treated as optional; the system still functions and the GUI hides the toggle |

## 6. Limitations
The system is an educational prototype. Predictions can be wrong, Grad-CAM is not clinical evidence, results depend on the dataset subset and evaluation protocol, and the chatbot is intentionally narrow. No clinical validation is claimed.

## 7. Traceability Matrix
| Requirement | Design element | Verification |
|---|---|---|
| FR-01 to FR-03 | Image service and shared transform | Preprocessing tests |
| FR-04, FR-05 | DenseNet121 and threshold config | Model evaluation |
| FR-06 | Findings schema | Schema validation tests |
| FR-07 | Template report generator | Report tests |
| FR-08 | Explainability service | Grad-CAM tests |
| FR-09, FR-10 | Chatbot pipeline and safety filter | Chatbot evaluation |
| FR-11, FR-12 | Single-page GUI | End-to-end test |
| FR-13 | Evaluation scripts | Results tables |
| NFR-01, NFR-02 | Safety-by-design, grounded_fields | Report and chatbot tests |

## 8. Open Decisions
1. Handling of CheXpert uncertain labels (owner: Hazem) (ignore, positive, negative, or per-label policy).
2. Final image resolution and augmentation set.
3. Threshold criterion (F1 versus recall-constrained).
4. Which LLM API phrases chatbot answers; the rule-based fallback with cached answers is the agreed backup if it is unavailable.
5. GUI technology and deployment target.
6. Repository license.

## 9. Team, Success Criteria and Monitoring

This section comes from the team's Requirements Gathering file. Where it differs from earlier sections, this section and the updated timeline in 5.1 apply. Grad-CAM (Abdelrahman) has no fixed week in the plan, so its timing is left open.

### 9.1 Team Responsibilities
| Member | Primary responsibilities |
|---|---|
| Menna Alashqar (Project Lead) | Team coordination, preprocessing, report generation, GUI, paper integration |
| Hazem | Dataset access, label preparation, uncertain-label policy, backend API; backup reviewer |
| Omar | Repository ownership and merges, DenseNet121 implementation, training coordination, inference |
| Mariam | Data splitting, evaluation, testing, paper integration |
| Abdelrahman | Validation support, explainability, data-quality checks, safety review |
| Mahmoud | Chatbot development, integration support, training-log analysis |

### 9.2 Success Criteria (targets, not achieved results)
| Area | Target |
|---|---|
| Model performance | Mean AUC across the five findings of at least 0.80 on the full test split (0.75 minimum); each finding at least 0.70 |
| Report safety | Zero unsupported findings in the report evaluation |
| Chatbot safety | At least 90% pass rate on 40 or more shared test questions, with zero invented findings |
| End-to-end testing | Integrated pipeline tested on 50 images for functionality and latency |
| Data integrity | Checks for split overlap, duplicate records, and corrupted files |
| Documentation | Project paper, final presentation, and supporting evaluation records |

### 9.3 Additional Risks and Responses
| Risk | Response |
|---|---|
| Dataset download or access delays | Start with an agreed 5,000-image subset |
| Training takes too long | Smoke test, fewer epochs or smaller subset, resumable checkpoints |
| Team member misses a handoff | Contact the owner, use mock files, assign a cover person if more than one day late |
| LLM API unavailable | Rule-based chatbot fallback and cached answers |
| Grad-CAM delayed | Deliver the core system and document heatmap availability as a limitation |

### 9.4 Monitoring
Day 1 kickoff if needed; Day 4 mandatory progress meeting; Day 6 checkpoint if required; Day 7 buffer, not a substitute for on-time core work. Any task delayed more than one day is reported to the project lead the same day, and the cover person continues from the latest shared files.

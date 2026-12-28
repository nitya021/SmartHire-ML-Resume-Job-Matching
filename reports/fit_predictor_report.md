# SmartHire — Candidate–Job Fit Predictor Report

Executed from [`notebooks/05_fit_predictor.ipynb`](../notebooks/05_fit_predictor.ipynb) using [`src/features/match_features.py`](../src/features/match_features.py) and [`src/models/fit_predictor.py`](../src/models/fit_predictor.py).

## 1. Ground-Truth Label Audit

- **Real shortlisted/rejected/hired labels present:** **NO** (`NONE` found across processed or interim schemas).
- **Synthetic labels fabricated:** **NO**.
- **Supervised metrics (Accuracy / Precision / Recall / F1 / ROC-AUC / Confusion Matrix):** **NOT COMPUTED** (no valid targets exist).
- **`models/fit_predictor.pkl` created:** **NO** (no dummy artifact saved).
- **`xgboost` installed in `.venv`:** `False`.

## 2. Engineered Match Feature Availability (`n=3,320` real pairs)

| Market | `skill_overlap` | `experience_match` | `education_match` | `text_similarity` |
| --- | ---: | ---: | ---: | ---: |
| naukri | 100.00% | 38.55% | 91.57% | 100.00% |
| linkedin | 100.00% | 26.99% | 82.41% | 100.00% |

## 3. Transparent Alternative: `TransparentFitScorer` (Heuristic, Not ML Probability)

- Base weights: `{'skill_overlap': 0.4, 'experience_match': 0.25, 'education_match': 0.15, 'text_similarity': 0.2}` (re-normalized across non-`NaN` features per pair; zero imputation/fabrication).

| Pool Group | Source | n | Mean `skill_overlap` | Mean `experience_match` | Mean `education_match` | Mean `text_similarity` | Mean `heuristic_fit_score` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Job | linkedin | 20 | 0.1426 | 0.7333 | 0.9778 | 0.0270 | **0.3084** |
| Random Job | naukri | 20 | 0.1049 | 0.3600 | 0.4200 | 0.0354 | **0.1737** |
| Top-5 Retrieved | linkedin | 20 | 0.3616 | 0.3333 | 0.9273 | 0.1784 | **0.3736** |
| Top-5 Retrieved | naukri | 20 | 0.6068 | 0.8250 | 0.4800 | 0.1939 | **0.5079** |

## 4. Required Labeled Data for Supervised Training (`Logistic Regression` vs. `XGBoost`)

| Column | Required | Type | Description |
| --- | :---: | --- | --- |
| `resume_id` | Yes | `str` | Unique candidate/resume identifier (used for GroupKFold to prevent leakage). |
| `job_id` | Yes | `str` | Unique job posting identifier (prefixed with source market). |
| `source` | Yes | `str` | Market source ('naukri' or 'linkedin'). |
| `label` | Yes | `int {0, 1}` | Real recruiter decision: 1 = shortlisted/interviewed/hired, 0 = rejected/not shortlisted. |
| `stage` | Optional | `str` | Pipeline stage (screened, interviewed, offered, hired, rejected). |
| `decision_timestamp` | Optional | `datetime` | Enables temporal train/test split to simulate production. |
| `reviewer_id` | Optional | `str` | Allows inter-annotator agreement checks and bias auditing. |

Recommend at least 1,000+ labeled pairs across 100+ distinct candidates and 100+ distinct jobs, with both positive and negative outcomes per job family, evaluated using StratifiedGroupKFold by resume_id (or time-based split if timestamps are present).

## 5. Limitations

- No ground-truth shortlisted/rejected/hired (resume, job) labels exist; supervised Accuracy/Precision/Recall/F1/ROC-AUC cannot be measured.
- xgboost is not currently installed in .venv; build_xgboost_pipeline() raises a clear ImportError rather than substituting another algorithm.
- heuristic_fit_score weights (0.40/0.25/0.15/0.20) are domain-chosen transparent defaults, NOT empirically learned or calibrated probabilities.
- Skill, experience, and education features rely on lexical regexes; processed CSVs omit Naukri's raw `education` column, so education uses description text.
- LinkedIn categorical experience tiers map to approximate year ranges (documented heuristic), introducing uncertainty vs. exact numeric requirements.

## 6. Generated Figures (`reports/figures/`)

- `20_fit_feature_availability.png`
- `21_fit_feature_distributions.png`
- `22_fit_sample_contributions.png`

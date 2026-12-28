# SmartHire – Resume-to-Job Matching & Career Guidance Engine

An industrial Machine Learning & NLP project that parses candidate resumes, predicts job categories, recommends relevant postings across distinct job markets, highlights skill gaps against target roles/clusters, surfaces transparent heuristic match breakdowns, and presents unsupervised job-market structure via clustering and topic modeling — delivered through an interactive **Streamlit** portal.

Built strictly with classical ML and NLP (no LLMs, no generative AI, and no live job-site scraping).

---

## Table of Contents

1. [Overview](#1-overview)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [Features and Modules](#4-features-and-modules)
5. [Technologies Used](#5-technologies-used)
6. [Datasets & Sources](#6-datasets--sources)
7. [Project Directory Structure](#7-project-directory-structure)
8. [Windows Installation & Virtual Environment Setup](#8-windows-installation--virtual-environment-setup)
9. [How to Run Preprocessing, Notebooks & Tests](#9-how-to-run-preprocessing-notebooks--tests)
10. [How to Launch the Streamlit Application](#10-how-to-launch-the-streamlit-application)
11. [Models & Algorithms](#11-models--algorithms)
12. [Evaluation Results (Actual Saved Reports)](#12-evaluation-results-actual-saved-reports)
13. [Screenshots & Visual Previews](#13-screenshots--visual-previews)
14. [Limitations & Honest Disclosures](#14-limitations--honest-disclosures)
15. [Future Enhancements](#15-future-enhancements)
16. [Project Deliverables](#16-project-deliverables)

---

## 1. Overview

SmartHire processes unstructured resumes (**PDF**, **DOCX**, **TXT**) and two large real-world job datasets (**Naukri India** and **LinkedIn US**), standardizes them into a common 6-column job corpus (`title`, `company`, `location`, `skills`, `description`, `experience`), and executes five core analytical workflows:

- **Resume Category Classification** (`25` job categories)
- **Content-Based Job Recommendation** (`140,952` valid processed postings)
- **Job Clustering & Topic Modeling** (`K-Means`, `Ward Hierarchical`, `LDA`, `NMF`)
- **Lexicon-Based Skill-Gap Analysis** (transparent, auditable regex matching)
- **Candidate–Job Fit Scoring** (supervised pipelines implemented and ready; **transparent heuristic fallback** active because real shortlisted/rejected labels are unavailable)

---

## 2. Problem Statement

Job seekers often struggle to identify which roles match their profile, which market skills they appear to lack, and how their resume aligns with noisy, inconsistently formatted job postings across different platforms. Meanwhile, recruiters face high volumes of heterogeneous resume formats (`PDF`, `DOCX`, `TXT`) and sparse or inconsistent job metadata (missing skills fields, differing experience scales, undisclosed salaries).

SmartHire addresses this gap using an **end-to-end, reproducible, leakage-free classical ML/NLP pipeline** that keeps data limitations, market differences, and missing ground-truth labels explicitly visible.

---

## 3. Project Objectives

1. Inspect and clean raw resume and job datasets without modifying original files or fabricating missing values.
2. Harmonize Naukri and LinkedIn job postings into a common 6-column schema while keeping market sources distinguishable and avoiding cross-currency salary pooling.
3. Build a leakage-free multi-class resume classifier evaluated with stratified cross-validation on deduplicated data.
4. Build a scalable TF-IDF + cosine-similarity job recommender supporting per-market (`Naukri`, `LinkedIn`) and combined Top-N retrieval.
5. Discover job-market structure via clustering (`K-Means`, `Hierarchical`), dimensionality reduction (`PCA`, `t-SNE`), and topic modeling (`LDA`, `NMF`).
6. Provide transparent lexicon-based skill-gap analysis comparing resume mentions against target roles/clusters.
7. Engineer four interpretable resume–job match features (`skill_overlap`, `experience_match`, `education_match`, `text_similarity`) and avoid fabricating labels or misleading metrics when ground-truth outcomes do not exist.
8. Integrate all working components into a user-friendly Streamlit portal with safe file parsing, caching, and graceful error handling.

---

## 4. Features and Modules

| Module / File | Purpose | Status |
| --- | --- | --- |
| `src/config.py` | Centralized project-root relative paths, common schema, and artifact/report locations | Implemented |
| `src/data/load_data.py` | Reusable CSV loaders with encoding fallback, chunked/subset reading, and raw dataset inspection report generator | Implemented |
| `src/data/preprocess.py` | Text cleaning (HTML, URLs, stdlib mojibake repair, NFKC), location normalization, experience standardization, label-conflict checks, and composite-key deduplication | Implemented |
| `src/parsing/resume_parser.py` | PDF, DOCX, and TXT extraction (`pypdf` / `python-docx` preferred with safe stdlib OOXML & basic PDF stream fallbacks), preserving `raw_text`, safe error hierarchy | Implemented |
| `src/features/text_features.py` | Reusable TF-IDF / Count vectorizers, auditable `SKILL_LEXICON` regex extraction, and cluster/role skill-gap analysis | Implemented |
| `src/features/match_features.py` | Four pair-level match features: `skill_overlap`, `experience_match`, `education_match`, `text_similarity` (`NaN`-preserving, zero fabrication) | Implemented |
| `src/models/classifier.py` | Placeholder file (training/CV/selection workflow is executed in `notebooks/02_resume_classifier.ipynb`) | Placeholder |
| `src/models/recommender.py` | `JobRecommender` (shared TF-IDF, cached per-market CSR matrices, `recommend()`, `recommend_by_market()`, `explain_match()`) and title-keyword proxy `Precision@K` | Implemented |
| `src/models/clustering.py` | K-Means sweep (Elbow/Silhouette), Ward Hierarchical clustering, `TruncatedSVD` + `PCA`/`t-SNE`, prototype job extraction, `LDA` & `NMF` topic modeling | Implemented |
| `src/models/fit_predictor.py` | Leakage-free `LogisticRegression` & optional `XGBoost` supervised pipelines (`StratifiedGroupKFold`) + non-learned `TransparentFitScorer` fallback | Implemented (unsupervised fallback active) |
| `src/evaluate.py` | Reusable evaluation functions (classification + OvR ROC-AUC, `Precision@K`, clustering, fit predictor, salary regression) and consolidated report generator | Implemented |
| `app/streamlit_app.py` | Interactive Streamlit portal integrating upload, classification, recommendations, skill gaps, heuristic fit breakdown, and precomputed cluster/topic insights | Implemented |
| `tests/test_features.py` | 20 unit tests (`unittest`) covering resume parsing, preprocessing, skill/match features, and evaluation metrics | Implemented (20/20 passing) |

---

## 5. Technologies Used

Verified inside the project virtual environment (`.venv`, **Python 3.13.2**):

- **Data & Scientific Computing:** `pandas 3.1.2`, `numpy 2.5.5`, `scipy 1.18.1`
- **Machine Learning & NLP:** `scikit-learn 1.10.0`, `joblib >=1.4`
- **Visualization:** `matplotlib 3.11.2`, `seaborn 0.13.2`, `pillow >=10.0`
- **Document Parsing:** `pypdf 7.4.2`, `python-docx 1.2.0` (with built-in stdlib fallbacks for OOXML `.docx` and simple unencrypted `.pdf` streams)
- **Web Interface:** `streamlit 1.69.0`
- **Notebooks:** `jupyter`, `ipykernel`, `nbformat`, `nbconvert`
- **Testing:** Python standard library `unittest` (pytest-compatible)
- **Optional (not installed in `.venv`):** `xgboost` (only required if real labeled fit-prediction data becomes available), `pytest`

---

## 6. Datasets & Sources

> **GitHub Note:** Per [`.gitignore`](.gitignore), **raw, interim, and processed datasets (`data/raw/*`, `data/interim/*`, `data/processed/*`) and generated model artifacts (`models/*.pkl`) are NOT tracked in GitHub.** Place the raw CSV files under the exact paths below before running preprocessing.

| Dataset | Local Raw Path | Size | Raw Shape | Cleaned / Processed Shape | Market & Period |
| --- | --- | ---: | --- | --- | --- |
| Resume Dataset | `data/raw/resume_dataset/UpdatedResumeDataSet.csv` | 2.96 MB | 962 × 2 | **166 × 2** (`resumes_clean.csv`) | Public resume dataset (25 categories; 82.74% exact duplicates removed) |
| Naukri Job Sample | `data/raw/naukri_jobs/naukri_com-job_sample.csv` | 49.84 MB | 22,000 × 14 | **21,906 × 6** (`jobs_naukri_clean.csv`) | India (`2015-01-24` to `2017-01-11`; 94 composite duplicates removed) |
| LinkedIn Job Postings | `data/raw/linkedin_jobs/postings.csv` | 492.90 MB | 123,849 × 31 | **119,064 × 6** (`jobs_linkedin_clean.csv`) | Predominantly US (`Dec 2023` – `Apr 2024`; 4,785 composite duplicates removed) |

### Key Dataset Findings

- **Resume filename casing:** On disk the resume CSV uses capital `R` (`UpdatedResumeDataSet.csv`), which matters on case-sensitive Linux/macOS filesystems.
- **Resume duplication & leakage:** `796 / 962` rows were exact duplicates, leaving only **166 unique resumes** (`3` in `PMO` up to `13` in `Java Developer`; `0` conflicting labels). Deduplication occurred **before** any train/test split.
- **Job deduplication key:** Composite key `(title, company, location, description)` was used instead of description alone, preserving cross-location postings (`56` Naukri, `8,116` LinkedIn).
- **Common processed job schema (6 columns):** `title`, `company`, `location`, `skills`, `description`, `experience`.
- **Missing descriptions excluded during recommendation/clustering:** `4` Naukri + `14` LinkedIn missing descriptions (`18` total) excluded before TF-IDF indexing (`140,952` indexed); `25` additional ultra-short (`<20` chars) LinkedIn descriptions excluded before clustering (`140,927` valid).
- **Skills sparsity:** Naukri `skills` contains only `45` broad functional-area labels (not granular technical skills); LinkedIn `skills_desc` is **98.17% missing** prose paragraphs after dedup.
- **Salary separation:** Naukri INR `payrate` (`72.36%` `"Not Disclosed by Recruiter"`, free-text) and LinkedIn `normalized_salary` (`70.87%` missing, predominantly USD with outliers up to `$535.6M` and `14` zero/negative values) are kept strictly separate in `data/interim/` and **never pooled across currencies**.
- **LinkedIn companion tables observed locally (not merged):** `data/raw/linkedin_jobs/companies/`, `jobs/` (including `job_skills.csv`, `job_industries.csv`, `salaries.csv`, `benefits.csv`), and `mappings/`.

---

## 7. Project Directory Structure

```text
SmartHire/
├── README.md
├── requirements.txt
├── .gitignore
├── app/
│   └── streamlit_app.py
├── data/                                    # Excluded from Git via .gitignore
│   ├── raw/
│   │   ├── resume_dataset/UpdatedResumeDataSet.csv
│   │   ├── naukri_jobs/naukri_com-job_sample.csv
│   │   └── linkedin_jobs/
│   │       ├── postings.csv
│   │       ├── companies/
│   │       ├── jobs/
│   │       └── mappings/
│   ├── interim/
│   │   ├── resumes_cleaned.csv
│   │   ├── naukri_standardized.csv
│   │   └── linkedin_standardized.csv
│   └── processed/
│       ├── resumes_clean.csv
│       ├── jobs_naukri_clean.csv
│       └── jobs_linkedin_clean.csv
├── models/                                  # Excluded from Git via .gitignore
│   ├── classifier.pkl                       # Saved Logistic Regression model
│   └── tfidf_vectorizer.pkl                 # Saved TF-IDF vectorizer (40,620 features)
│       # (fit_predictor.pkl intentionally not created — no real labeled data)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_resume_classifier.ipynb
│   ├── 03_recommender.ipynb
│   ├── 04_clustering_topics.ipynb
│   └── 05_fit_predictor.ipynb
├── reports/
│   ├── data_inspection_report.md / .json
│   ├── preprocessing_report.md / .json
│   ├── eda_summary.md
│   ├── resume_classifier_report.md / .json
│   ├── recommender_report.md / .json
│   ├── clustering_topics_report.md / .json
│   ├── fit_predictor_report.md / .json
│   ├── evaluation_summary.md / .json
│   └── figures/                             # 22 generated PNG figures (01–22)
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── evaluate.py
│   ├── data/
│   │   ├── load_data.py
│   │   └── preprocess.py
│   ├── features/
│   │   ├── text_features.py
│   │   └── match_features.py
│   ├── models/
│   │   ├── classifier.py                    # Placeholder (training runs in notebook 02)
│   │   ├── recommender.py
│   │   ├── clustering.py
│   │   └── fit_predictor.py
│   └── parsing/
│       └── resume_parser.py
└── tests/
    └── test_features.py
```

---

## 8. Windows Installation & Virtual Environment Setup

Open **PowerShell** in the project root (`F:\SmartHire`):

```powershell
# 1. Create a virtual environment (if not already present)
python -m venv .venv

# 2. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip and install dependencies
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Optional (only if you obtain real labeled `(resume, job, label)` data for supervised XGBoost fit prediction):

```powershell
.\.venv\Scripts\python.exe -m pip install xgboost
```

---

## 9. How to Run Preprocessing, Notebooks & Tests

Run all commands from the project root (`F:\SmartHire`):

```powershell
# 1. Raw data inspection (read-only; writes reports/data_inspection_report.*)
.\.venv\Scripts\python.exe -m src.data.load_data

# 2. Preprocessing (writes data/interim/, data/processed/, reports/preprocessing_report.*)
.\.venv\Scripts\python.exe -m src.data.preprocess

# 3. Execute notebooks (all 5 are already executed and saved with outputs)
.\.venv\Scripts\python.exe -m jupyter notebook
# Or execute individually via nbconvert:
# .\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
# (Repeat in order: 02_resume_classifier.ipynb, 03_recommender.ipynb, 04_clustering_topics.ipynb, 05_fit_predictor.ipynb)

# 4. Run consolidated evaluation (writes reports/evaluation_summary.*)
.\.venv\Scripts\python.exe -m src.evaluate

# 5. Run all 20 unit tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Latest verified test result inside `.venv`: **`Ran 20 tests in 0.464s — OK`**.

---

## 10. How to Launch the Streamlit Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

By default, Streamlit opens at `http://localhost:8501`.

**What the portal provides:**
1. **Upload Resume:** PDF, DOCX, or TXT parsing with backend/warning display and extracted text preview.
2. **Resume Category Classification:** Predicted category + Top-5 confidence scores from the saved `LogisticRegression.predict_proba()`.
3. **Job Recommendations:** Market selector (`Naukri (India)`, `LinkedIn (US)`, or `All Markets (Source-Tagged)`), Top-N slider (`3–20`), description previews, and overlapping TF-IDF terms.
4. **Skill-Gap Analysis:** Detected candidate skills compared against target-role postings or saved cluster benchmarks (clearly flagged as unverified lexical mentions).
5. **Fit / Shortlisting Score:** Transparent `TransparentFitScorer` heuristic breakdown across `skill_overlap`, `experience_match`, `education_match`, and `text_similarity` (explicitly marked as **not** a trained ML probability).
6. **Job Clustering & Topic Insights:** Cached read-only display of precomputed K-Means clusters, LDA vs. NMF topics, and saved figures.

---

## 11. Models & Algorithms

| Component | Algorithm(s) | Key Design Details |
| --- | --- | --- |
| Resume Classifier | **Logistic Regression** (selected), LinearSVC, Random Forest | `TfidfVectorizer` (`ngram_range=(1,2)`, `sublinear_tf=True`, `min_df=1`, `max_df=0.95`, technical token pattern preserving `C++`, `C#`, `.NET`) inside `sklearn.pipeline.Pipeline`; `class_weight="balanced"`; `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` |
| Job Recommender | TF-IDF + Cosine Similarity (`linear_kernel`) | Shared unigram vocabulary (`100,000` features, `min_df=2`, `max_df=0.90`, `sublinear_tf=True`, `float32`); cached per-market CSR matrices |
| Job Clustering | **K-Means** & **Agglomerative (Ward)** | Elbow & cosine Silhouette sweep (`k=2..12`) on `n=8,000` stratified sample; Ward clustering + `PCA(2D)` + `t-SNE(2D)` on `TruncatedSVD(50)` embeddings (`n=2,500` stratified sub-sample) |
| Topic Modeling | **LDA** (`CountVectorizer`) & **NMF** (`nndsvda`, TF-IDF) | `n_topics=8`, `n=8,000` stratified sample, `14,203`-term vocabulary |
| Skill-Gap Analysis | Lexicon-based regex matching (`SKILL_LEXICON`) | Word-boundary matching + target cluster/role document-frequency ranking; no fabrication or competency verification claims |
| Fit Predictor (Supervised) | `LogisticRegression` & optional `XGBClassifier` | Ready in `src/models/fit_predictor.py` using `SimpleImputer(median)` + `StratifiedGroupKFold` by `resume_id` (**not trained — no real labels**) |
| Fit Scorer (Active Fallback) | `TransparentFitScorer` (non-learned heuristic) | Base weights `0.40` skill / `0.25` experience / `0.15` education / `0.20` text similarity, re-normalized across non-`NaN` features per pair |

---

## 12. Evaluation Results (Actual Saved Reports)

All figures below are copied verbatim from [`reports/evaluation_summary.md`](reports/evaluation_summary.md), [`reports/resume_classifier_report.md`](reports/resume_classifier_report.md), [`reports/recommender_report.md`](reports/recommender_report.md), [`reports/clustering_topics_report.md`](reports/clustering_topics_report.md), and [`reports/fit_predictor_report.md`](reports/fit_predictor_report.md).

### A. Resume Classifier (3-Fold Stratified CV, Out-of-Fold, `n=166`, 25 Classes)

| Model (`class_weight="balanced"`) | OOF Accuracy | Macro Precision | Macro Recall | OOF Macro-F1 | Weighted-F1 | Fold Acc (mean ± std) | Fold Macro-F1 (mean ± std) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Logistic Regression (selected)** | **0.8735** | **0.8662** | **0.8552** | **0.8398** | **0.8559** | 0.8738 ± 0.0378 | 0.8325 ± 0.0558 |
| SVM (`LinearSVC`) | 0.8554 | 0.8554 | 0.8272 | 0.8196 | 0.8391 | 0.8556 ± 0.0284 | 0.7997 ± 0.0340 |
| Random Forest (`300` trees) | 0.7590 | 0.8073 | 0.7211 | 0.7319 | 0.7481 | 0.7596 ± 0.0871 | 0.6946 ± 0.1046 |

- **Selected model:** `Logistic Regression (alpha=1.0, class_weight="balanced")` — `21 / 166` misclassified (`12.7%`).
- **Multi-class OvR ROC-AUC (OOF probabilities, `src/evaluate.py`):** Macro **`0.9869`**, Weighted **`0.9889`**.
- **Class-weighting impact (Macro-F1, unweighted → balanced):** Logistic Regression `0.1770 → 0.8398` (`+0.6628`), Random Forest `0.5627 → 0.7319` (`+0.1692`), LinearSVC `0.7712 → 0.8196` (`+0.0484`).
- **Weakest classes:** `Web Designing` (`n=4`, F1 `0.00`), `Testing` (`n=7`, F1 `0.44`), `DevOps Engineer` (`n=7`, F1 `0.60`). Six classes reached `1.00` F1 (`Advocate`, `Civil Engineer`, `HR`, `Hadoop`, `Health and fitness`, `Sales`).

### B. Job Recommendation (`140,952` Indexed Jobs)

- **Ground-truth `Precision@K`:** **UNAVAILABLE** (no human-annotated `(resume, job)` relevance labels exist).
- **Title-Keyword Proxy `Precision@K`** (deterministic word-boundary regex heuristic — **not** ground truth):

| Market | Pool Size | Mean Top-1 Sim | Median Top-1 Sim | Proxy P@5 | Proxy P@10 | Unique Jobs in Top-5 | Top-5 Coverage % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naukri (`naukri`) | 21,902 | 0.2391 | 0.2249 | 0.4940 | 0.4771 | 595 | 2.717% |
| LinkedIn (`linkedin`) | 119,050 | 0.2237 | 0.2172 | 0.4771 | 0.4988 | 552 | 0.464% |
| Combined (`combined`) | 140,952 | 0.2532 | 0.2434 | 0.4783 | 0.4880 | 593 | 0.421% |

- **Combined Top-10 market mix across 166 resumes:** Naukri `1,080` (`65.06%`) vs. LinkedIn `580` (`34.94%`).

### C. Job Clustering & Topic Modeling (`n=8,000` main sample; `n=2,500` comparison subset)

- **K-Means Elbow sweep (`k=2..12`):** Inertia declined from `7,356.07` (`k=2`) to `7,113.29` (`k=12`); selected **`k=10`** (`inertia = 7,142.75`, cosine Silhouette `0.0208`).
- **Apples-to-apples (`n=2,500`, `k=10`):** K-Means Silhouette **`0.0222`** vs. Ward Hierarchical Silhouette **`0.0133`** (`ARI = 0.2935`).
- **Platform separation finding:** Clusters `2` (`587` jobs) and `3` (`19,932` jobs) are **100.0% Naukri** (academic/IIT pay-band ads & Naukri template footers), while Clusters `0, 1, 4–9` are **94.5%–100.0% LinkedIn**.
- **Topic Modeling (`k=8`):**
  - **LDA** (raw counts, `14,203` vocab): `82.33s`, perplexity `1,935.71`, topic diversity **`0.7396`**.
  - **NMF (`nndsvda`)** (TF-IDF, `14,203` vocab): `1.77s`, reconstruction error `83.91`, topic diversity **`0.9688`**.

### D. Match Feature Availability & Heuristic Fit Breakdown (No Ground-Truth Labels)

- **Supervised Fit Predictor (`Logistic Regression` / `XGBoost`):** **UNAVAILABLE** — no genuine shortlisted/rejected/hired labels exist (`models/fit_predictor.pkl` intentionally not created; `xgboost` not installed). Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix are **not computed**.
- **Feature availability across `3,320` real pairs (`166` resumes × `20` jobs):**

| Market | `skill_overlap` | `experience_match` | `education_match` | `text_similarity` |
| --- | ---: | ---: | ---: | ---: |
| Naukri (`n=1,660`) | 100.00% | 38.55% | 91.57% | 100.00% |
| LinkedIn (`n=1,660`) | 100.00% | 26.99% | 82.41% | 100.00% |

- **Descriptive `TransparentFitScorer` means (heuristic score in `[0, 1]`, NOT an ML probability):**
  - `Top-5 Retrieved`: Naukri **`0.5079`** (`n=20`), LinkedIn **`0.3736`** (`n=20`).
  - `Random Job`: Naukri **`0.1737`** (`n=20`), LinkedIn **`0.3084`** (`n=20`).

### E. Salary Regression

- **Status:** **UNAVAILABLE** — no salary regression model has been trained, and Naukri INR (`72.4%` undisclosed free-text) cannot be pooled with LinkedIn USD (`70.9%` missing, outliers up to `$535.6M`). **MAE, RMSE, and R² are intentionally not computed.**

---

## 13. Screenshots & Visual Previews

### Saved Analysis Figures (`reports/figures/`)

22 figures are generated in `reports/figures/` covering EDA (`01–08`), classifier evaluation (`09–11`), recommender evaluation (`12–13`), clustering/skill-gap/topics (`14–19`), and fit feature diagnostics (`20–22`). Key highlights:

- **Classifier Confusion Matrix:** [`reports/figures/10_classifier_confusion_matrix.png`](reports/figures/10_classifier_confusion_matrix.png)
- **Recommender Proxy P@5:** [`reports/figures/13_recommender_proxy_precision_at_k.png`](reports/figures/13_recommender_proxy_precision_at_k.png)
- **t-SNE Cluster vs. Market Source:** [`reports/figures/16_clustering_tsne_comparison.png`](reports/figures/16_clustering_tsne_comparison.png)
- **LDA vs. NMF Topics:** [`reports/figures/19_topic_modeling_lda_vs_nmf.png`](reports/figures/19_topic_modeling_lda_vs_nmf.png)
- **Fit Feature Contributions:** [`reports/figures/22_fit_sample_contributions.png`](reports/figures/22_fit_sample_contributions.png)

### Streamlit Portal Screenshots (Placeholders)

> Replace these placeholders with captured screenshots after launching `app/streamlit_app.py`:

- _[Placeholder: Home page & Resume Upload preview]_
- _[Placeholder: Resume Category Classification & Top-5 Confidence Chart]_
- _[Placeholder: Job Recommendations (Naukri vs. LinkedIn) & TF-IDF Term Overlap]_
- _[Placeholder: Skill-Gap Analysis (Matched vs. Missing Skills)]_
- _[Placeholder: Heuristic Fit Score & Feature Contributions Breakdown]_
- _[Placeholder: Precomputed Clustering & Topic Modeling Insights Tab]_

---

## 14. Limitations & Honest Disclosures

1. **Small unique resume corpus:** Only **166 unique resumes** remain after deduplicating `82.74%` exact duplicates; `PMO` has just `3` samples, capping stratified CV at `3` folds. Single-sample errors shift per-class and macro-F1 meaningfully, and the high OvR ROC-AUC (`0.9869`) may be optimistic on unseen resume styles.
2. **No ground-truth recommendation or fit labels:** Neither Naukri nor LinkedIn provides human-judged `(resume, job)` relevance or shortlisted/rejected outcomes. Recommender `Precision@K` values are strictly **title-keyword proxy metrics**, and `TransparentFitScorer` outputs a **non-learned heuristic score**, **not** a trained ML probability.
3. **No salary regression model:** INR and USD salaries cannot be pooled directly and both fields are >70% missing/undisclosed; MAE, RMSE, and R² are unavailable.
4. **Platform boilerplate & market mismatch:** Naukri (`India, 2015–2017`) and LinkedIn (`US, 2023–2024`) contain distinct boilerplate (`doctorate/ppt/photo` vs. EEO clauses) that drives unsupervised clustering separation (`Clusters 2 & 3` = 100% Naukri), causing low cosine Silhouette scores and skewed cross-market cluster skill gaps.
5. **Lexical matching limits:** Bag-of-words / TF-IDF cannot capture semantic synonyms and can match typos present across corpora (e.g., `"exprience"`). `SKILL_LEXICON` detects exact text mentions only and cannot verify candidate proficiency.
6. **Sparse structured metadata:** `experience_match` is extractable on only `38.55%` (Naukri) / `26.99%` (LinkedIn) of audited pairs; LinkedIn categorical experience tiers map to approximate year ranges.
7. **Scanned PDFs & OCR:** Image-only PDFs contain no text layer and safely raise `EmptyResumeError` (OCR is out of scope).
8. **`xgboost` not installed:** Optional XGBoost training is implemented in `src/models/fit_predictor.py` (`ImportError` if invoked without installing `xgboost`).

---

## 15. Future Enhancements

- Collect **genuine labeled `(resume_id, job_id, source, shortlisted_label)`** outcomes (recommended `1,000+` pairs across `100+` candidates/jobs) to train and compare `LogisticRegression` vs. `XGBoost` with `StratifiedGroupKFold`.
- Remove platform-specific boilerplate (`doctorate/ppt/photo`, EEO clauses) and run **per-market clustering** so Naukri and LinkedIn job families cluster cleanly without mixing unrelated roles.
- Join LinkedIn's companion `jobs/job_skills.csv` + `mappings/skills.csv` and extract structured technical skills from descriptions.
- Expand the labeled resume dataset with diverse modern formats and re-evaluate `Web Designing`, `Testing`, and `DevOps Engineer`.
- Train separate **per-currency** salary regression models (`INR` vs. `USD`) after robust outlier filtering and evaluate with MAE, RMSE, and R².
- Add OCR support only if scanned image-only PDFs are required in scope.

---

## 16. Project Deliverables

- [x] Project scaffold matching specification (`README.md`, `requirements.txt`, `.gitignore`, `data/`, `notebooks/`, `src/`, `models/`, `app/`, `reports/`, `tests/`)
- [x] Read-only raw data inspection (`src/data/load_data.py`, `reports/data_inspection_report.md`)
- [x] Preprocessing pipeline & standardized datasets (`src/data/preprocess.py`, `reports/preprocessing_report.md`)
- [x] Executed notebooks:
  - [x] `notebooks/01_eda.ipynb`
  - [x] `notebooks/02_resume_classifier.ipynb`
  - [x] `notebooks/03_recommender.ipynb`
  - [x] `notebooks/04_clustering_topics.ipynb`
  - [x] `notebooks/05_fit_predictor.ipynb`
- [x] Reusable source modules (`config.py`, `load_data.py`, `preprocess.py`, `text_features.py`, `match_features.py`, `recommender.py`, `clustering.py`, `fit_predictor.py`, `resume_parser.py`, `evaluate.py`)
- [x] Saved classifier artifacts (`models/classifier.pkl`, `models/tfidf_vectorizer.pkl`)
- [x] Consolidated evaluation report (`reports/evaluation_summary.md` & `.json`) and 22 PNG figures (`reports/figures/01–22`)
- [x] Interactive Streamlit portal (`app/streamlit_app.py`)
- [x] Automated unit tests (`tests/test_features.py` — 20/20 passing)
- [ ] `models/fit_predictor.pkl` — _intentionally omitted (no real shortlisted/rejected labels exist)_
- [ ] `reports/final_report.pdf` — _not yet generated_


# SmartHire — Exploratory Data Analysis Summary

Generated from executed notebook [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb) using `data/interim/` and `data/processed/`.
No raw files were modified, no models were trained, and INR/USD salaries were kept strictly separate.

## Key Metrics

- **Resumes:** 962 raw → **166 unique** across **25 categories** (82.7% duplicate rate).
  - Unique resumes per category: min **3** (`PMO`), median **6.0**, max **13** (`Java Developer`).
  - Word count (unique): median **330**, p95 **1128**, max **2,113**.
- **Naukri Jobs (`jobs_naukri_clean.csv`):** **21,906** rows (from 22,000 raw), India (2015–2017).
  - Description words: median **224**, p95 **619**, max **3,160**.
  - `skills`: 45 broad functional-area labels (2.41% missing).
  - `salary_raw_inr`: 15,783 `Not Disclosed by Recruiter` (72.4% of non-null); 5,236 contain digits.
- **LinkedIn Jobs (`jobs_linkedin_clean.csv`):** **119,064** rows (from 123,849 raw), predominantly US (Dec 2023 – Apr 2024).
  - Description words: median **478**, p95 **1077**, max **3,399** (roughly 2× longer than Naukri).
  - `skills`: 98.17% missing prose paragraphs.
  - `normalized_salary` (USD, plausible `$10k–$500k`): n=**34,777** (median **$82,500**, IQR **$52,468–$125,000**); 498 USD outliers excluded.

## Figures Generated (`reports/figures/`)

1. `01_missing_values_comparison.png` — Missing value percentages across the 6 common schema columns.
2. `02_resume_category_counts.png` — Raw vs. deduplicated resume counts across all 25 categories.
3. `03_resume_word_count_dist.png` — Word count histogram for unique resumes.
4. `04_top_job_titles.png` — Top 15 titles in Naukri vs. LinkedIn.
5. `05_top_locations.png` — Top 15 locations (India vs. US split).
6. `06_experience_distributions.png` — Naukri year ranges vs. LinkedIn categorical experience tiers.
7. `07a_naukri_desc_word_count.png` & `07b_linkedin_desc_word_count.png` — Description length distributions.
8. `08_linkedin_usd_salary_dist.png` — LinkedIn USD normalized annual salary distribution (`$10k–$500k`).

## Modeling Implications

- **Classifier (`02_resume_classifier.ipynb`):** Deduplicate before splitting; use `StratifiedKFold(n_splits=3)` (limited by `PMO` having 3 unique samples) and report macro-F1 alongside accuracy.
- **Recommender (`03_recommender.ipynb`):** Keep source/region metadata explicit; extract granular skills from text (or join `jobs/job_skills.csv` when approved).
- **Clustering/Topics (`04_clustering_topics.ipynb`):** Filter missing and `<20` char LinkedIn descriptions (25 rows) before topic modeling.
- **Fit Predictor (`05_fit_predictor.ipynb`):** No ground-truth hire/match labels exist; define labeling methodology carefully to avoid leakage.

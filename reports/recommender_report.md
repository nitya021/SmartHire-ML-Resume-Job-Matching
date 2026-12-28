# SmartHire — Content-Based Job Recommender Report

Executed from [`notebooks/03_recommender.ipynb`](../notebooks/03_recommender.ipynb) using reusable components in [`src/models/recommender.py`](../src/models/recommender.py).

## 1. Corpus & Missing-Description Handling

| Source | Rows Loaded | Missing/Blank Desc Excluded | Rows Indexed |
| --- | ---: | ---: | ---: |
| Naukri (India) | 21,906 | 4 | 21,902 |
| LinkedIn (US) | 119,064 | 14 | 119,050 |
| **Total** | **140,970** | **18** | **140,952** |

- Shared TF-IDF vocabulary: **`100,000`** features (fit time: `73.91s`).
- Combined Top-10 market mix across 166 resumes: Naukri **`1,080`** (65.06%), LinkedIn **`580`** (34.94%).

## 2. Evaluation Summary

> **Important:** No human-judged `(resume, job)` relevance labels exist in the datasets. `Precision@K` values below are **Title-Keyword Proxy metrics** computed from auditable word-boundary regex patterns (`CATEGORY_TITLE_PATTERNS`), **not** ground-truth human relevance.

| Market | Pool Size | Mean Top-1 Sim | Median Top-1 Sim | Proxy P@5 | Proxy P@10 | Unique Jobs in Top-5 | Top-5 Coverage % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| naukri | 21,902 | 0.2391 | 0.2249 | **0.4940** | **0.4771** | 595 | 2.717% |
| linkedin | 119,050 | 0.2237 | 0.2172 | **0.4771** | **0.4988** | 552 | 0.464% |
| combined | 140,952 | 0.2532 | 0.2434 | **0.4783** | **0.4880** | 593 | 0.421% |

## 3. Per-Category Title-Keyword Proxy Metrics

| Category | n | Naukri Proxy P@5 | Naukri Proxy P@10 | LinkedIn Proxy P@5 | LinkedIn Proxy P@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hadoop | 7 | 1.000 | 0.943 | 0.514 | 0.600 |
| Automation Testing | 7 | 0.857 | 0.829 | 0.657 | 0.771 |
| Java Developer | 13 | 0.769 | 0.769 | 0.431 | 0.492 |
| Database | 11 | 0.764 | 0.836 | 0.891 | 0.936 |
| SAP Developer | 6 | 0.733 | 0.700 | 0.933 | 0.850 |
| ETL Developer | 5 | 0.680 | 0.580 | 0.840 | 0.760 |
| Network Security Engineer | 5 | 0.680 | 0.560 | 0.840 | 0.820 |
| Civil Engineer | 6 | 0.667 | 0.683 | 0.633 | 0.600 |
| Health and fitness | 6 | 0.600 | 0.450 | 0.567 | 0.517 |
| Sales | 5 | 0.520 | 0.560 | 0.600 | 0.640 |
| Data Science | 10 | 0.520 | 0.530 | 0.400 | 0.510 |
| Web Designing | 4 | 0.500 | 0.475 | 0.400 | 0.300 |
| PMO | 3 | 0.467 | 0.367 | 0.333 | 0.433 |
| DotNet Developer | 7 | 0.457 | 0.414 | 0.543 | 0.671 |
| Electrical Engineering | 5 | 0.400 | 0.420 | 0.640 | 0.680 |
| Advocate | 10 | 0.400 | 0.410 | 0.500 | 0.500 |
| Python Developer | 6 | 0.333 | 0.367 | 0.333 | 0.433 |
| Testing | 7 | 0.314 | 0.257 | 0.229 | 0.243 |
| Business Analyst | 6 | 0.300 | 0.250 | 0.300 | 0.267 |
| Mechanical Engineer | 5 | 0.280 | 0.240 | 0.480 | 0.420 |
| HR | 10 | 0.220 | 0.230 | 0.200 | 0.190 |
| Arts | 6 | 0.200 | 0.133 | 0.067 | 0.050 |
| DevOps Engineer | 7 | 0.057 | 0.057 | 0.200 | 0.171 |
| Operations Manager | 4 | 0.050 | 0.075 | 0.000 | 0.025 |
| Blockchain | 5 | 0.000 | 0.040 | 0.240 | 0.280 |

## 4. Saved Artifacts

- `src/models/recommender.py` — reusable TF-IDF + cosine similarity recommender module
- `notebooks/03_recommender.ipynb` — executed notebook
- `reports/figures/12_recommender_similarity_dist.png`
- `reports/figures/13_recommender_proxy_precision_at_k.png`
- `reports/recommender_results.json`

## 5. Limitations

- Pure TF-IDF lexical matching cannot capture synonyms or semantic equivalence (e.g., *ML* vs. *Machine Learning* when terms do not co-occur).
- Naukri (India, 2015–2017) and LinkedIn (US, 2023–2024) cover different labor markets and eras; recommendations must remain source-tagged and filterable by market.
- LinkedIn `skills` is 98.2% missing and Naukri `skills` reflects 45 broad functional areas; matching relies primarily on `description`.
- Title-keyword proxy `Precision@K` is not a substitute for human recruiter evaluation or real click/hire feedback.

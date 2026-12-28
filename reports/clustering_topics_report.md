# SmartHire — Job Clustering, Skill-Gap & Topic Modeling Report

Executed from [`notebooks/04_clustering_topics.ipynb`](../notebooks/04_clustering_topics.ipynb) using [`src/models/clustering.py`](../src/models/clustering.py) and [`src/features/text_features.py`](../src/features/text_features.py).

## 1. Corpus & Sampling Summary

- **Valid processed jobs (`>=20` chars):** **140,927** (dropped 18 missing + 25 ultra-short descriptions)
- **Main stratified sample:** `8,000` jobs (`{'linkedin': 6757, 'naukri': 1243}`)
- **Sub-sample (Hierarchical / PCA / t-SNE):** `2,500` jobs (`{'linkedin': 2112, 'naukri': 388}`)
- **TF-IDF vocabulary:** `14,203` unigrams (`min_df=5`, `max_df=0.85`, `sublinear_tf=True`)

## 2. Clustering Evaluation (Elbow & Silhouette)

| k | Inertia | Cosine Silhouette |
| ---: | ---: | ---: |
| 2 | 7,356.07 | 0.0406 |
| 3 | 7,303.17 | 0.0298 |
| 4 | 7,263.07 | 0.0300 |
| 5 | 7,231.99 | 0.0253 |
| 6 | 7,210.02 | 0.0205 |
| 7 | 7,193.39 | 0.0125 |
| 8 | 7,176.36 | 0.0206 |
| 9 | 7,156.08 | 0.0145 |
| 10 **(selected)** | 7,142.75 | 0.0208 |
| 11 | 7,123.11 | 0.0165 |
| 12 | 7,113.29 | 0.0121 |

### Apples-to-Apples Comparison (`n=2,500`, `k=10`)

- **K-Means Cosine Silhouette:** `0.0222`
- **Hierarchical (Ward on SVD-50) Cosine Silhouette:** `0.0133`
- **Adjusted Rand Index (K-Means vs. Hierarchical):** `0.2935`
- **SVD(50) variance explained:** `0.1603` | **PCA(2D):** `[0.1265, 0.0747]`

### Full-Corpus K-Means Clusters & Market Composition

| Cluster | Total Jobs | Naukri % | LinkedIn % | Top Centroid Terms |
| ---: | ---: | ---: | ---: | --- |
| 0 | 20,838 | 0.7% | 99.3% | experience, work, team, s, time, skills, sales |
| 1 | 18,480 | 0.0% | 100.0% | equipment, work, safety, duties, required, perform, job |
| 2 | 587 | 100.0% | 0.0% | rs, band, advertisement, teaching, ph, academic, bombay |
| 3 | 19,932 | 100.0% | 0.0% | doctorate, profile, specialization, description, ppt, photo, send |
| 4 | 15,935 | 0.1% | 99.9% | care, patient, patients, nursing, nurse, healthcare, health |
| 5 | 18,816 | 2.5% | 97.5% | project, management, experience, business, team, skills, projects |
| 6 | 22,033 | 0.0% | 100.0% | status, s, work, business, benefits, experience, gender |
| 7 | 8,875 | 0.1% | 99.9% | store, sales, customers, customer, merchandise, retail, service |
| 8 | 4,383 | 2.9% | 97.1% | accounting, financial, finance, tax, reporting, accountant, statements |
| 9 | 11,048 | 5.5% | 94.5% | experience, design, software, cloud, data, technical, systems |

## 3. Sample Skill-Gap Reports (`SKILL_LEXICON`)

> **Disclaimer:** Detected skills are lexical text mentions only, **not** verified candidate competencies.

| Resume Category | Target Cluster | Centroid Sim | Coverage % | Matched Skills | Missing Top Skills |
| --- | ---: | ---: | ---: | --- | --- |
| Data Science | 9 | 0.2136 | **26.7%** | sql, python, java, javascript | communication, agile, aws, legal, azure, networking, leadership, compliance, linux, rest api, ci/cd |
| Java Developer | 3 | 0.1394 | **20.0%** | communication, java, javascript | sales, marketing, recruitment, business development, customer service, sql, html, healthcare, linux, networking, oracle, leadership |
| HR | 3 | 0.0830 | **0.0%** | None | communication, sales, marketing, recruitment, business development, java, customer service, sql, javascript, html, healthcare, linux, networking, oracle, leadership |

## 4. Topic Modeling Comparison (LDA vs. NMF, `k=8`)

| Method | Input | Fit Time (s) | Metric | Topic Diversity |
| --- | --- | ---: | --- | ---: |
| LDA | Raw counts (`14,203` vocab) | 82.33 | Perplexity: `1,935.71` | **0.7396** |
| NMF (`nndsvda`) | TF-IDF (`14,203` vocab) | 1.77 | Recon error: `83.91` | **0.9688** |

### LDA Top Terms

- **Topic 0** (814 docs): work, equipment, required, ability, job, safety, duties, perform, maintenance, experience
- **Topic 1** (27 docs): o, guest, hotel, guests, n, hospitality, la, y, s, en
- **Topic 2** (822 docs): care, patient, health, medical, patients, clinical, healthcare, nursing, services, s
- **Topic 3** (1,243 docs): s, status, work, employment, benefits, experience, position, information, disability, employees
- **Topic 4** (1,182 docs): experience, data, design, technical, engineering, project, work, systems, team, development
- **Topic 5** (1,901 docs): business, management, team, experience, skills, s, work, ability, sales, financial
- **Topic 6** (996 docs): job, profile, doctorate, description, role, software, specialization, company, required, like
- **Topic 7** (1,015 docs): customer, work, customers, s, team, sales, store, company, service, time

### NMF Top Terms

- **Topic 0** (648 docs): sales, marketing, business, customer, market, relationships, product, growth, new, customers
- **Topic 1** (1,076 docs): doctorate, profile, specialization, description, ppt, send, photo, download, ug, jobs
- **Topic 2** (734 docs): care, patient, patients, nursing, nurse, healthcare, clinical, rn, registered, health
- **Topic 3** (1,312 docs): accounting, management, project, financial, compliance, projects, related, reporting, reports, skills
- **Topic 4** (1,188 docs): store, equipment, customer, duties, safety, customers, perform, lift, service, ability
- **Topic 5** (1,007 docs): design, software, technical, engineering, experience, technologies, systems, solutions, programming, data
- **Topic 6** (673 docs): status, gender, protected, employment, sexual, race, origin, national, religion, veteran
- **Topic 7** (1,362 docs): benefits, paid, insurance, life, career, dental, k, time, pay, vision

## 5. Limitations

- Hierarchical clustering (Ward), t-SNE, and pairwise Silhouette ran on stratified sub-samples (n=2,500) because full 140,927x140,927 distance matrices exceed practical memory.
- TF-IDF + bag-of-words clustering captures lexical overlap and can partially separate LinkedIn corporate boilerplate from shorter Naukri listings.
- Lexicon-based skill extraction (SKILL_LEXICON) detects exact text mentions only; it cannot verify candidate proficiency or catch unlisted synonyms/emerging tools.
- LDA perplexity and NMF reconstruction error measure different objectives and are not directly comparable numbers — inspect topic diversity and top-term interpretability alongside them.

## 6. Generated Figures (`reports/figures/`)

- `14_clustering_elbow_silhouette.png`
- `15_clustering_pca_comparison.png`
- `16_clustering_tsne_comparison.png`
- `17_cluster_source_distribution.png`
- `18_skill_gap_sample_reports.png`
- `19_topic_modeling_lda_vs_nmf.png`

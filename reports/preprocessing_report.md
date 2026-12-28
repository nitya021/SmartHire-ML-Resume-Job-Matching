# SmartHire — Preprocessing Report

Raw CSV files were read strictly via `src/data/load_data.py` and preserved unchanged.
No ML models were trained and no salary values were merged across currencies.

## 1. Row Counts Before vs. After Cleaning & Deduplication

| Dataset | Rows Before | Rows After Dedup | Removed Duplicates | Dedup Key |
| --- | ---: | ---: | ---: | --- |
| Resumes | 962 | 166 | 796 | `(Category, Resume)` exact |
| Naukri Jobs | 22,000 | 21,906 | 94 | `(title, company, location, description)` |
| LinkedIn Jobs | 123,849 | 119,064 | 4,785 | `(title, company, location, description)` |

## 2. Output Files

| Stage | File | Purpose |
| --- | --- | --- |
| interim | `data/interim/resumes_cleaned.csv` | Cleaned resumes (all rows preserved with `is_exact_duplicate` flag) |
| interim | `data/interim/naukri_standardized.csv` | Standardized Naukri jobs with provenance, duplicate flag, and separate raw INR salary |
| interim | `data/interim/linkedin_standardized.csv` | Standardized LinkedIn jobs with provenance, duplicate flag, and separate salary/currency columns |
| processed | `data/processed/resumes_clean.csv` | Cleaned & exact-deduplicated resumes ready for modeling/splitting |
| processed | `data/processed/jobs_naukri_clean.csv` | Cleaned & composite-deduplicated Naukri jobs (common 6-column schema) |
| processed | `data/processed/jobs_linkedin_clean.csv` | Cleaned & composite-deduplicated LinkedIn jobs (common 6-column schema) |

## 3. Resumes

- **Raw exact duplicate rows:** 796
- **Cleaned exact duplicate rows:** 796 (new duplicates introduced by cleaning: 0)
- **Conflicting labels (raw):** 0
- **Conflicting labels (cleaned):** 0
- **Category labels unchanged:** True

### Missing Values After Cleaning

| Column | Missing Count | Missing % |
| --- | ---: | ---: |
| `Category` | 0 | 0.00% |
| `Resume` | 0 | 0.00% |

### Category Counts Before vs. After Deduplication

| Category | Before | After | Removed Duplicates |
| --- | ---: | ---: | ---: |
| Java Developer | 84 | 13 | 71 |
| Testing | 70 | 7 | 63 |
| DevOps Engineer | 55 | 7 | 48 |
| Python Developer | 48 | 6 | 42 |
| Web Designing | 45 | 4 | 41 |
| HR | 44 | 10 | 34 |
| Hadoop | 42 | 7 | 35 |
| Sales | 40 | 5 | 35 |
| Data Science | 40 | 10 | 30 |
| Mechanical Engineer | 40 | 5 | 35 |
| ETL Developer | 40 | 5 | 35 |
| Blockchain | 40 | 5 | 35 |
| Operations Manager | 40 | 4 | 36 |
| Arts | 36 | 6 | 30 |
| Database | 33 | 11 | 22 |
| Health and fitness | 30 | 6 | 24 |
| PMO | 30 | 3 | 27 |
| Electrical Engineering | 30 | 5 | 25 |
| Business Analyst | 28 | 6 | 22 |
| DotNet Developer | 28 | 7 | 21 |
| Automation Testing | 26 | 7 | 19 |
| Network Security Engineer | 25 | 5 | 20 |
| Civil Engineer | 24 | 6 | 18 |
| SAP Developer | 24 | 6 | 18 |
| Advocate | 20 | 10 | 10 |

## 4. Naukri Jobs

### Duplicate Investigation

- Exact raw rows: 0
- Duplicate `uniq_id`: 0
- Duplicate `jobid`: 90
- Duplicate `description` only (**not** removed): 940
- Duplicate `(title, company, description)`: 150
- Duplicate `(title, company, location, description)` (removed): 94
- Same `(title, company, description)` across different locations (preserved): 56

### Experience Standardization

- Status counts: {'standardized': 21884, 'preserved_unparseable': 112, 'missing': 4}
- Preserved unparseable examples: {'Not Mentioned': 111, '3 - -1 yrs': 1}

### Missing Values After Cleaning (Common Schema)

| Column | Missing Count | Missing % |
| --- | ---: | ---: |
| `title` | 0 | 0.00% |
| `company` | 4 | 0.02% |
| `location` | 501 | 2.29% |
| `skills` | 527 | 2.41% |
| `description` | 4 | 0.02% |
| `experience` | 4 | 0.02% |

- Short descriptions (< 20 chars, preserved for review): 0
- Salary handling: Kept separate as `salary_raw_inr` in interim file only; not merged with USD.
- Skills note: Raw Naukri `skills` contains 45 functional-area labels; preserved as-is without fabrication.

## 5. LinkedIn Jobs

### Duplicate Investigation

- Duplicate `job_id`: 0
- Duplicate `description` only (**not** removed): 16,310
- Duplicate `(title, company, description)`: 12,901
- Duplicate `(title, company, location, description)` (removed): 4,785
- Same `(title, company, description)` across different locations (preserved): 8,116

### Experience Standardization

- Status counts: {'preserved_categorical': 94440, 'missing': 29409}
- Label counts (after dedup): {'Mid-Senior level': 39805, 'Entry level': 34698, 'Associate': 9460, 'Director': 3600, 'Internship': 1373, 'Executive': 1186}

### Missing Values After Cleaning (Common Schema)

| Column | Missing Count | Missing % |
| --- | ---: | ---: |
| `title` | 0 | 0.00% |
| `company` | 1,712 | 1.44% |
| `location` | 0 | 0.00% |
| `skills` | 116,888 | 98.17% |
| `description` | 14 | 0.01% |
| `experience` | 28,942 | 24.31% |

- Short descriptions (< 20 chars, preserved for review): 25
- Salary handling: Kept separate with original `currency` and `pay_period` in interim file only; not merged with INR.
- Skills note: Raw LinkedIn `skills_desc` is 98.03% missing; missing values preserved without fabrication. Companion `jobs/job_skills.csv` was not joined in this step.

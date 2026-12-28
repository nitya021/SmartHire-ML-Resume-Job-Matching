# SmartHire — Raw Data Inspection Report

Read-only inspection of the three raw datasets. No raw files were modified, merged, or overwritten, and no models were trained.

## 1. Overview

| Dataset | Path | Size (MB) | Encoding | Rows | Columns | Exact Dup Rows | Dup % | Load Time (s) | Memory (MB) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Resume | `data/raw/resume_dataset/UpdatedResumeDataSet.csv` | 2.96 | `utf-8` | 962 | 2 | 796 | 82.74% | 0.07 | 5.66 |
| Naukri Jobs | `data/raw/naukri_jobs/naukri_com-job_sample.csv` | 49.84 | `utf-8` | 22,000 | 14 | 0 | 0.00% | 1.34 | 64.23 |
| LinkedIn Postings | `data/raw/linkedin_jobs/postings.csv` | 492.9 | `utf-8` | 123,849 | 31 | 0 | 0.00% | 29.77 | 928.2 |

> **Filename note:** On disk the resume file is named `UpdatedResumeDataSet.csv` (capital `R`). Windows resolves case-insensitively, while Linux/macOS paths are case-sensitive.

## 2. Resume Dataset (`UpdatedResumeDataSet.csv`)

### Schema & Missing Values

| Column | Dtype | Missing | Missing % | Blank Strings | Unique (non-null) |
| --- | --- | ---: | ---: | ---: | ---: |
| `Category` | `object` | 0 | 0.00% | 0 | 25 |
| `Resume` | `object` | 0 | 0.00% | 0 | 166 |

### Categories & Uniqueness

- **Distinct categories:** 25 (imbalanced: raw range 20–84; **unique range 3–13**)
- **Unique exact resumes:** 166 / 962
- **Duplicate resume texts (exact):** 796
- **Duplicate resume texts (whitespace-normalized):** 796
- **Identical resume texts assigned to multiple categories:** 0

| Category | Total Rows | Unique Resumes | Duplicate Rows |
| --- | ---: | ---: | ---: |
| Java Developer | 84 | 13 | 71 |
| Testing | 70 | 7 | 63 |
| DevOps Engineer | 55 | 7 | 48 |
| Python Developer | 48 | 6 | 42 |
| Web Designing | 45 | 4 | 41 |
| HR | 44 | 10 | 34 |
| Hadoop | 42 | 7 | 35 |
| Data Science | 40 | 10 | 30 |
| Blockchain | 40 | 5 | 35 |
| Sales | 40 | 5 | 35 |
| Operations Manager | 40 | 4 | 36 |
| Mechanical Engineer | 40 | 5 | 35 |
| ETL Developer | 40 | 5 | 35 |
| Arts | 36 | 6 | 30 |
| Database | 33 | 11 | 22 |
| Electrical Engineering | 30 | 5 | 25 |
| Health and fitness | 30 | 6 | 24 |
| PMO | 30 | 3 | 27 |
| DotNet Developer | 28 | 7 | 21 |
| Business Analyst | 28 | 6 | 22 |
| Automation Testing | 26 | 7 | 19 |
| Network Security Engineer | 25 | 5 | 20 |
| Civil Engineer | 24 | 6 | 18 |
| SAP Developer | 24 | 6 | 18 |
| Advocate | 20 | 10 | 10 |

### Resume Text Quality

- Length (chars): min=142, median=2,355, mean=3,160.4, p95=8,527, max=14,816
- Word count: min=19, median=329, max=2,209
- Rows with HTML tags: 0.42%
- Rows with URLs: 2.91%
- Rows with non-ASCII characters: 76.61%
- Rows with mojibake / replacement chars: 3.64%

## 3. Naukri Job Dataset (`naukri_com-job_sample.csv`)

### Schema & Missing Values

| Column | Dtype | Missing | Missing % | Blank Strings | Unique (non-null) |
| --- | --- | ---: | ---: | ---: | ---: |
| `company` | `object` | 4 | 0.02% | 0 | 8,469 |
| `education` | `object` | 1,996 | 9.07% | 0 | 2,355 |
| `experience` | `object` | 4 | 0.02% | 0 | 147 |
| `industry` | `object` | 5 | 0.02% | 0 | 63 |
| `jobdescription` | `object` | 4 | 0.02% | 0 | 21,063 |
| `jobid` | `int64` | 0 | 0.00% | 0 | 21,910 |
| `joblocation_address` | `object` | 501 | 2.28% | 0 | 2,329 |
| `jobtitle` | `object` | 0 | 0.00% | 0 | 17,564 |
| `numberofpositions` | `float64` | 17,536 | 79.71% | 0 | 84 |
| `payrate` | `object` | 97 | 0.44% | 0 | 1,848 |
| `postdate` | `object` | 23 | 0.10% | 0 | 4,203 |
| `site_name` | `object` | 18,013 | 81.88% | 0 | 1 |
| `skills` | `object` | 528 | 2.40% | 0 | 45 |
| `uniq_id` | `object` | 0 | 0.00% | 0 | 22,000 |

### Duplicate Checks

- Exact full-row duplicates: 0 (0.00%)
- Duplicate `uniq_id`: 0
- Duplicate `jobid`: 90
- Duplicate `(jobtitle, company, jobdescription)`: 148
- Duplicate `jobdescription`: 936

### Field Inspection

- **Job titles:** 17,564 unique non-null values
- **Companies:** 8,469 unique non-null values
- **Experience:** 147 unique values; 99.49% match `<min> - <max> yrs`
- **Skills:** 45 unique values; contains `|`=0.00%, `,`=0.00%, ` - `=41.78%
- **Payrate:** 1,848 unique values; `Not Disclosed`=15,849 (72.36% of non-null); contains digits (excl. undisclosed)=5,262 (24.02%)
- **Locations (`joblocation_address`):** 2,329 unique values; multi-location (comma-separated)=7,616 (35.42%)
- **Postdate:** 21,977 parseable, 0 unparseable; range `2015-01-24 19:48:31+00:00` to `2017-01-11 21:00:00+00:00`
- **Descriptions:** char len median=1,619, max=22,089; HTML=0.22%, URLs=12.50%, non-ASCII=100.00%, mojibake=0.55%
- **Top job titles:** Business Development Executive (93), Business Development Manager (92), Software Engineer (81), Project Manager (67), Android Developer (65)
- **Top experience ranges:** `2 - 7 yrs` (1,712), `2 - 5 yrs` (1,231), `3 - 8 yrs` (1,192), `3 - 5 yrs` (1,181), `5 - 10 yrs` (1,084); anomalies: `Not Mentioned` (111), `3 - -1 yrs` (1)
- **Top `skills` values (actually functional areas, 45 unique):** `IT Software - Application Programming` (5,989), `Sales` (2,893), `ITES` (1,640), `Teaching` (1,091), `HR` (928)
- **Top `payrate` values:** `Not Disclosed by Recruiter` (15,849), `Pay Band: PB4 (Rs.3740067000)...` (121), `Best in the Industry` (87), `2,00,000 - 4,00,000 P.A` (66)
- **Top locations:** `Bengaluru/Bangalore` (3,775), `Mumbai` (2,348), `Bengaluru` (1,453), `Hyderabad / Secunderabad` (1,246), `Chennai` (1,204); duplicate artifact `Mumbai , Mumbai` (514)
- **Constant / near-empty columns:** `site_name` (81.88% missing, single value `www.naukri.com`), `numberofpositions` (79.71% missing)

## 4. LinkedIn Job Dataset (`postings.csv`)

### Schema & Missing Values

| Column | Dtype | Missing | Missing % | Blank Strings | Unique (non-null) |
| --- | --- | ---: | ---: | ---: | ---: |
| `job_id` | `int64` | 0 | 0.00% | 0 | 123,849 |
| `company_name` | `object` | 1,719 | 1.39% | 0 | 24,428 |
| `title` | `object` | 0 | 0.00% | 0 | 72,521 |
| `description` | `object` | 7 | 0.01% | 0 | 107,827 |
| `max_salary` | `float64` | 94,056 | 75.94% | 0 | 5,321 |
| `pay_period` | `object` | 87,776 | 70.87% | 0 | 5 |
| `location` | `object` | 0 | 0.00% | 0 | 8,526 |
| `company_id` | `float64` | 1,717 | 1.39% | 0 | 24,474 |
| `views` | `float64` | 1,689 | 1.36% | 0 | 684 |
| `med_salary` | `float64` | 117,569 | 94.93% | 0 | 1,417 |
| `min_salary` | `float64` | 94,056 | 75.94% | 0 | 4,612 |
| `formatted_work_type` | `object` | 0 | 0.00% | 0 | 7 |
| `applies` | `float64` | 100,529 | 81.17% | 0 | 274 |
| `original_listed_time` | `float64` | 0 | 0.00% | 0 | 65,036 |
| `remote_allowed` | `float64` | 108,603 | 87.69% | 0 | 1 |
| `job_posting_url` | `object` | 0 | 0.00% | 0 | 123,849 |
| `application_url` | `object` | 36,665 | 29.60% | 0 | 84,800 |
| `application_type` | `object` | 0 | 0.00% | 0 | 4 |
| `expiry` | `float64` | 0 | 0.00% | 0 | 54,851 |
| `closed_time` | `float64` | 122,776 | 99.13% | 0 | 698 |
| `formatted_experience_level` | `object` | 29,409 | 23.75% | 0 | 6 |
| `skills_desc` | `object` | 121,410 | 98.03% | 0 | 2,212 |
| `listed_time` | `float64` | 0 | 0.00% | 0 | 53,231 |
| `posting_domain` | `object` | 39,968 | 32.27% | 0 | 4,443 |
| `sponsored` | `int64` | 0 | 0.00% | 0 | 1 |
| `work_type` | `object` | 0 | 0.00% | 0 | 7 |
| `currency` | `object` | 87,776 | 70.87% | 0 | 6 |
| `compensation_type` | `object` | 87,776 | 70.87% | 0 | 1 |
| `normalized_salary` | `float64` | 87,776 | 70.87% | 0 | 7,259 |
| `zip_code` | `float64` | 20,872 | 16.85% | 0 | 6,989 |
| `fips` | `float64` | 27,415 | 22.14% | 0 | 2,270 |

### Duplicate Checks

- Exact full-row duplicates: 0 (0.00%)
- Duplicate `job_id`: 0
- Duplicate `(title, company_name, description)`: 12,650
- Duplicate `description`: 16,021

### Field Inspection

- **Titles:** 72,521 unique non-null values
- **Companies:** 24,428 unique non-null values
- **Experience (`formatted_experience_level`):** 6 unique values
- **Skills (`skills_desc`):** 2,439 non-null (98.03% missing)
- **Salaries:** 36,073 rows (29.13%) have at least one salary field
- **Locations:** 8,526 unique non-null values
- **Descriptions:** char len median=3,435, max=23,201; HTML=0.05%, URLs=17.22%, non-ASCII=71.97%, mojibake=0.12%; min length is 2 chars
- **Top titles:** Sales Manager (673), Customer Service Representative (373), Project Manager (354), Administrative Assistant (254), Senior Accountant (238)
- **Experience level distribution (`formatted_experience_level`):** Mid-Senior level (41,489), Entry level (36,708), Associate (9,826), Director (3,746), Internship (1,449), Executive (1,222); missing: 29,409 (23.75%)
- **Salary breakdown:** Currencies: USD (36,058), EUR (6), CAD (3), BBD (2), AUD (2), GBP (2); Pay periods: YEARLY (20,628), HOURLY (14,741), MONTHLY (518), WEEKLY (177), BIWEEKLY (9); `normalized_salary` median=81,500, p25=52,000, p75=125,000, min=0, max=535,600,000 (14 zero/negative values)
- **Top locations:** `United States` (8,125), `New York, NY` (2,756), `Chicago, IL` (1,834), `Houston, TX` (1,762), `Dallas, TX` (1,383)
- **Work types (`formatted_work_type`):** Full-time (98,814), Contract (12,117), Part-time (9,696), Temporary (1,190), Internship (983), Volunteer (562), Other (487)
- **Timestamps (UTC):** `listed_time` 2024-03-24 to 2024-04-20; `original_listed_time` 2023-12-05 to 2024-04-20; `expiry` 2024-04-12 to 2024-10-17; `closed_time` 2024-04-05 to 2024-04-19 (99.13% missing)
- **Constant / flag columns:** `sponsored` (always `0`), `compensation_type` (always `BASE_SALARY` when present), `remote_allowed` (87.69% missing, always `1.0` when present)
- **Dtype note:** `zip_code` and `fips` loaded as `float64` due to missing values (loses leading zeros unless read as `str`).
- **Companion files observed (not loaded in this task):** `companies/` (`companies.csv`, `company_industries.csv`, `company_specialities.csv`, `employee_counts.csv`), `jobs/` (`benefits.csv`, `job_industries.csv`, `job_skills.csv`, `salaries.csv`), `mappings/` (`industries.csv`, `skills.csv`).

### Read Efficiency Benchmark

| Strategy | Elapsed (s) | Memory (MB) | Notes |
| --- | ---: | ---: | --- |
| Full CSV read (`low_memory=False`) | 29.77 | 928.2 | Loads all 31 columns |
| Core columns only (`usecols`, 16/31 cols) | 22.11 | 868.56 | Recommended for modeling/matching |
| Chunked read (`chunksize=25,000`) | 27.85 | 197.47 (peak/chunk) | 5 chunks processed |

## 5. Common Fields: Naukri vs. LinkedIn

| Concept | Naukri Field | LinkedIn Field | Harmonization Notes |
| --- | --- | --- | --- |
| Job Identifier | `jobid / uniq_id` | `job_id` | Different ID spaces; requires source prefix when combined. |
| Job Title | `jobtitle` | `title` | Direct semantic match; needs casing/whitespace normalization. |
| Company Name | `company` | `company_name` | Direct semantic match; LinkedIn also provides company_id. |
| Job Description | `jobdescription` | `description` | Direct semantic match; free text requiring cleaning. |
| Skills | `skills` | `skills_desc (mostly missing; companion jobs/job_skills.csv exists)` | Naukri stores delimited text; LinkedIn postings.csv rarely populates skills_desc. |
| Experience | `experience (numeric year ranges, e.g., '2 - 5 yrs')` | `formatted_experience_level (categorical, e.g., 'Mid-Senior level')` | Different representations; needs schema harmonization/mapping. |
| Salary / Compensation | `payrate (free-text INR string or 'Not Disclosed')` | `min_salary, med_salary, max_salary, normalized_salary, pay_period, currency, compensation_type` | Different currencies/formats; LinkedIn separates numeric fields and units. |
| Location | `joblocation_address (often multi-city Indian locations)` | `location (mostly US city/state or 'United States'; plus zip_code, fips)` | Different geographic scopes and formatting. |
| Posting Date / Time | `postdate (timestamp string)` | `listed_time, original_listed_time (Unix epoch milliseconds)` | Requires unified UTC datetime conversion. |
| Industry | `industry` | `Not in postings.csv (companion jobs/job_industries.csv + mappings/industries.csv exist)` | LinkedIn requires joining companion tables if industry is needed. |

## 6. Data-Quality Issues & Preprocessing Requirements

1. **Critical duplication & leakage risk (Resume dataset):** 796 / 962 rows (82.74%) are exact duplicates, leaving only **166 unique resumes** (as few as 3 unique resumes in `PMO`, 4 in `Web Designing` and `Operations Manager`). Deduplication **must** happen before any train/test split; consider data augmentation, external/additional resumes, or careful stratified/grouped evaluation.
2. **Duplicate job postings (Naukri & LinkedIn):**
   - Naukri: 90 duplicate `jobid`s, 148 duplicate `(jobtitle, company, jobdescription)`, 936 duplicate descriptions.
   - LinkedIn: 12,650 duplicate `(title, company_name, description)` (10.21%), 16,021 duplicate descriptions (12.94%). Deduplicate on composite text keys before indexing/recommendation to avoid redundant results.
3. **Misleading / sparse `skills` fields:**
   - Naukri `skills` contains only 45 broad functional-area labels (not granular technical skills).
   - LinkedIn `skills_desc` is 98.03% missing and holds prose paragraphs when present. Extract structured skills from job descriptions (and optionally join `jobs/job_skills.csv` + `mappings/skills.csv` in a later stage).
4. **Inconsistent & malformed experience values:**
   - Naukri has `Not Mentioned` (111) and `3 - -1 yrs` (1) requiring regex validation and bounds checking.
   - LinkedIn uses 6 categorical levels (23.75% missing), requiring a clear mapping if harmonized with numeric year ranges.
5. **Salary sparsity, mixed formats, and extreme outliers:**
   - Naukri `payrate` is 72.36% `"Not Disclosed by Recruiter"`, mixes free-text phrases (`"Best in the Industry"`), missing hyphens (`Rs.3740067000`), and OCR typos (`Rs.I5600-39100`).
   - LinkedIn has 70.87% missing `normalized_salary`, 6 currencies, 5 pay periods, 14 zero/negative values, and extreme outliers (`max_salary` up to 120M, `normalized_salary` up to 535.6M). Filter/cap implausible values and normalize currency + pay period before modeling.
6. **Location formatting & geographic/temporal mismatch:**
   - Naukri covers India (2015–2017) with synonym variants (`Bengaluru/Bangalore` vs `Bengaluru`), multi-city strings (35.42%), and duplicated tokens (`Mumbai , Mumbai`).
   - LinkedIn covers predominantly the US (Dec 2023 – Apr 2024) with `zip_code`/`fips` parsed as `float64`. Keep source/region metadata explicit when harmonizing.
7. **Text encoding & noise:**
   - Resume: 76.61% non-ASCII, 3.64% mojibake/replacement chars, 2.91% URLs, 0.42% HTML.
   - Naukri descriptions: 100.00% non-ASCII, 12.50% URLs, 0.55% mojibake, 0.22% HTML.
   - LinkedIn descriptions: 71.97% non-ASCII, 17.22% URLs, 0.12% mojibake, 0.05% HTML, 7 nulls, and min length of 2 chars. Apply Unicode normalization (e.g., NFKC), mojibake cleanup, HTML/URL stripping, and minimum-length filtering.
8. **Constant & high-missingness columns:** Drop or exclude `site_name` (Naukri), `sponsored` (LinkedIn), `compensation_type` (LinkedIn), and review `numberofpositions` (79.71% missing), `closed_time` (99.13% missing), `applies` (81.17% missing). Treat `remote_allowed` as a boolean flag.
9. **Memory / I/O efficiency for LinkedIn:** Prefer `chunksize=25,000` (197.47 MB peak RAM/chunk) or `usecols` (22.11s) and consider saving cleaned subsets to Parquet during preprocessing.

## 7. Errors Encountered

None.

"""Data preprocessing pipeline for SmartHire.

Loads raw datasets via ``src.data.load_data``, preserves all raw CSVs untouched,
cleans text fields, checks resume label conflicts before deduplication,
standardizes Naukri and LinkedIn postings to the common job corpus schema,
and writes interim/processed outputs plus a preprocessing summary report.
"""

from __future__ import annotations

import html
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    COMMON_JOB_COLUMNS,
    INTERIM_LINKEDIN_PATH,
    INTERIM_NAUKRI_PATH,
    INTERIM_RESUMES_PATH,
    LINKEDIN_POSTINGS_PATH,
    NAUKRI_JOBS_PATH,
    PREPROCESSING_REPORT_JSON,
    PREPROCESSING_REPORT_MD,
    PROCESSED_LINKEDIN_PATH,
    PROCESSED_NAUKRI_PATH,
    PROCESSED_RESUMES_PATH,
    PROJECT_ROOT,
    RESUME_DATASET_PATH,
)
from src.data.load_data import (
    load_linkedin_postings,
    load_naukri_dataset,
    load_resume_dataset,
)

# Regex patterns (compiled once for performance)
HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", re.IGNORECASE)
NON_ASCII_RUN_RE = re.compile(r"[^\x00-\x7F]+")
MOJIBAKE_HINT_RE = re.compile(r"[âÃÂïð]|[\x80-\x9f]")
CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\ufffd]")
WHITESPACE_RE = re.compile(r"\s+")
EXPERIENCE_RANGE_RE = re.compile(r"^(\d+)\s*-\s*(\d+)\s*yrs$", re.IGNORECASE)

# LinkedIn columns needed for standardization + preserving salary metadata separately
LINKEDIN_LOAD_COLUMNS: list[str] = [
    "job_id",
    "title",
    "company_name",
    "location",
    "skills_desc",
    "description",
    "formatted_experience_level",
    "min_salary",
    "med_salary",
    "max_salary",
    "normalized_salary",
    "pay_period",
    "currency",
]

# Punctuation/bullet translation table applied after mojibake repair
CHAR_TRANSLATION = str.maketrans(
    {
        "\xa0": " ",
        "\u200b": "",
        "\u200c": "",
        "\u200d": "",
        "\ufeff": "",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2022": " ",
        "\u2023": " ",
        "\u25aa": " ",
        "\u25cf": " ",
        "\u25e6": " ",
        "\u00b7": " ",
        "\uf0b7": " ",
        "\uf0a7": " ",
    }
)


def _relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _repair_mojibake(text: str) -> str:
    """Repair common UTF-8-as-latin1/cp1252 mojibake using stdlib encodings only."""
    if not MOJIBAKE_HINT_RE.search(text):
        return text

    def _fix_segment(match: re.Match[str]) -> str:
        seg = match.group(0)
        try:
            return seg.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            try:
                return seg.encode("cp1252").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                return seg

    return NON_ASCII_RUN_RE.sub(_fix_segment, text)


def clean_text(value: Any, *, remove_urls: bool = True) -> Any:
    """Clean free text while preserving meaningful technical symbols (e.g., C++, C#, .NET).

    Returns ``pd.NA`` for missing or empty-after-cleaning values without fabricating text.
    """
    if pd.isna(value):
        return pd.NA

    text = str(value)
    text = html.unescape(text)
    text = _repair_mojibake(text)
    text = HTML_TAG_RE.sub(" ", text)
    if remove_urls:
        text = URL_RE.sub(" ", text)
    text = text.translate(CHAR_TRANSLATION)
    text = unicodedata.normalize("NFKC", text)
    text = CONTROL_CHAR_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()

    if not text:
        return pd.NA
    return text


def clean_location(value: Any, *, dedupe_comma_tokens: bool = False) -> Any:
    """Clean a location string; optionally drop exact repeated comma-separated tokens."""
    cleaned = clean_text(value, remove_urls=True)
    if pd.isna(cleaned):
        return pd.NA

    # Normalize spacing around commas and slashes
    text = re.sub(r"\s*,\s*", ", ", str(cleaned))
    text = re.sub(r"\s*/\s*", " / ", text)
    text = WHITESPACE_RE.sub(" ", text).strip(" ,")

    if dedupe_comma_tokens and "," in text:
        seen: set[str] = set()
        tokens: list[str] = []
        for token in text.split(","):
            tok = token.strip()
            key = tok.lower()
            if tok and key not in seen:
                seen.add(key)
                tokens.append(tok)
        text = ", ".join(tokens)

    return text if text else pd.NA


def standardize_naukri_experience(value: Any) -> tuple[Any, str]:
    """Standardize Naukri experience strings where reliably parseable.

    Returns (standardized_value, status) where status is one of:
    'missing', 'standardized', 'preserved_unparseable'.
    """
    if pd.isna(value):
        return pd.NA, "missing"

    text = clean_text(value, remove_urls=False)
    if pd.isna(text):
        return pd.NA, "missing"

    text_str = str(text)
    match = EXPERIENCE_RANGE_RE.match(text_str)
    if match:
        low, high = int(match.group(1)), int(match.group(2))
        if 0 <= low <= high <= 50:
            return f"{low}-{high} yrs", "standardized"

    # Preserve values like "Not Mentioned" or "3 - -1 yrs" without fabricating replacements
    return text_str, "preserved_unparseable"


def standardize_linkedin_experience(value: Any) -> tuple[Any, str]:
    """Clean LinkedIn categorical experience labels without fabricating year ranges."""
    if pd.isna(value):
        return pd.NA, "missing"

    text = clean_text(value, remove_urls=False)
    if pd.isna(text):
        return pd.NA, "missing"

    return str(text), "preserved_categorical"


def _missing_summary(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    rows = len(df)
    summary: dict[str, dict[str, Any]] = {}
    for col in df.columns:
        miss = int(df[col].isna().sum())
        summary[col] = {
            "missing_count": miss,
            "missing_pct": round(100.0 * miss / rows, 2) if rows else 0.0,
        }
    return summary


def _composite_dup_key(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Create a case/whitespace-normalized temporary key DataFrame for duplicate checks."""
    key_df = pd.DataFrame(index=df.index)
    for col in cols:
        key_df[col] = df[col].fillna("").astype(str).str.lower().str.strip()
    return key_df


def preprocess_resumes(path: Path = RESUME_DATASET_PATH) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Clean resume text, check conflicting labels, and deduplicate for processed training set."""
    raw_df = load_resume_dataset(path)
    rows_before = int(len(raw_df))

    # Preserve exact Category labels unchanged
    cleaned_df = raw_df.copy()
    cleaned_df["Resume"] = raw_df["Resume"].map(lambda x: clean_text(x, remove_urls=True))

    # Check exact duplicate counts BEFORE deduplication (raw & cleaned)
    raw_exact_dups = int(raw_df.duplicated(subset=["Category", "Resume"]).sum())
    raw_text_dups = int(raw_df["Resume"].duplicated().sum())
    cleaned_exact_dups = int(cleaned_df.duplicated(subset=["Category", "Resume"]).sum())
    cleaned_text_dups = int(cleaned_df["Resume"].duplicated().sum())

    # Check for conflicting labels assigned to identical resume texts
    raw_conflicts_series = raw_df.groupby("Resume", dropna=True)["Category"].nunique()
    raw_conflict_texts = raw_conflicts_series[raw_conflicts_series > 1].index.tolist()

    cleaned_conflicts_series = cleaned_df.groupby("Resume", dropna=True)["Category"].nunique()
    cleaned_conflict_texts = cleaned_conflicts_series[cleaned_conflicts_series > 1].index.tolist()

    conflict_details: list[dict[str, Any]] = []
    for text in cleaned_conflict_texts[:10]:
        cats = sorted(cleaned_df.loc[cleaned_df["Resume"] == text, "Category"].dropna().unique().tolist())
        conflict_details.append({"categories": cats, "text_preview": str(text)[:120]})

    # Flag duplicates in interim dataset without removing them
    interim_df = cleaned_df.copy()
    interim_df["is_exact_duplicate"] = cleaned_df.duplicated(subset=["Category", "Resume"], keep="first")

    # Processed training dataset: remove exact duplicate (Category, Resume) records
    # Only drop rows with conflicting labels? No: keep them flagged and report explicitly.
    processed_df = cleaned_df.drop_duplicates(subset=["Category", "Resume"], keep="first").reset_index(drop=True)
    rows_after = int(len(processed_df))

    # Also capture category counts before & after deduplication
    cat_before = raw_df["Category"].value_counts().to_dict()
    cat_after = processed_df["Category"].value_counts().to_dict()
    category_counts = [
        {
            "category": cat,
            "before": int(cat_before.get(cat, 0)),
            "after": int(cat_after.get(cat, 0)),
            "removed_duplicates": int(cat_before.get(cat, 0) - cat_after.get(cat, 0)),
        }
        for cat in sorted(cat_before.keys(), key=lambda c: -cat_before[c])
    ]

    # Verify categories are strictly unchanged
    categories_unchanged = set(raw_df["Category"].dropna().unique()) == set(
        processed_df["Category"].dropna().unique()
    )

    stats: dict[str, Any] = {
        "rows_before": rows_before,
        "rows_after_dedup": rows_after,
        "removed_exact_duplicates": rows_before - rows_after,
        "raw_exact_row_duplicates": raw_exact_dups,
        "raw_resume_text_duplicates": raw_text_dups,
        "cleaned_exact_row_duplicates": cleaned_exact_dups,
        "cleaned_resume_text_duplicates": cleaned_text_dups,
        "new_duplicates_introduced_by_cleaning": cleaned_exact_dups - raw_exact_dups,
        "conflicting_labels_raw_count": len(raw_conflict_texts),
        "conflicting_labels_cleaned_count": len(cleaned_conflict_texts),
        "conflicting_label_examples": conflict_details,
        "categories_unchanged": categories_unchanged,
        "missing_before": _missing_summary(raw_df),
        "missing_after": _missing_summary(processed_df),
        "category_counts": category_counts,
    }
    return interim_df, processed_df, stats


def preprocess_naukri(path: Path = NAUKRI_JOBS_PATH) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Clean and standardize Naukri jobs into the common job corpus schema."""
    raw_df = load_naukri_dataset(path)
    rows_before = int(len(raw_df))

    exp_results = raw_df["experience"].map(standardize_naukri_experience)
    exp_values = exp_results.map(lambda t: t[0])
    exp_statuses = exp_results.map(lambda t: t[1])

    std_df = pd.DataFrame(
        {
            "title": raw_df["jobtitle"].map(lambda x: clean_text(x, remove_urls=True)),
            "company": raw_df["company"].map(lambda x: clean_text(x, remove_urls=False)),
            "location": raw_df["joblocation_address"].map(lambda x: clean_location(x, dedupe_comma_tokens=True)),
            "skills": raw_df["skills"].map(lambda x: clean_text(x, remove_urls=False)),
            "description": raw_df["jobdescription"].map(lambda x: clean_text(x, remove_urls=True)),
            "experience": exp_values,
        }
    )

    # Interim preserves provenance and unmerged raw INR salary field distinctly
    interim_df = pd.concat(
        [
            pd.Series("naukri", index=std_df.index, name="source"),
            raw_df["uniq_id"].rename("source_uniq_id"),
            raw_df["jobid"].rename("source_job_id"),
            std_df,
            raw_df["payrate"].rename("salary_raw_inr"),
            raw_df["industry"].map(lambda x: clean_text(x, remove_urls=False)).rename("industry"),
            raw_df["education"].map(lambda x: clean_text(x, remove_urls=False)).rename("education"),
            raw_df["postdate"].rename("postdate_raw"),
        ],
        axis=1,
    )

    # Investigate duplicates using multiple keys (never description alone!)
    desc_only_dups = int(std_df["description"].dropna().duplicated().sum())
    jobid_dups = int(raw_df["jobid"].duplicated().sum())
    uniq_id_dups = int(raw_df["uniq_id"].duplicated().sum())

    tcd_key = _composite_dup_key(std_df, ["title", "company", "description"])
    tcd_dups = int(tcd_key.duplicated().sum())

    tcld_key = _composite_dup_key(std_df, ["title", "company", "location", "description"])
    tcld_dup_mask = tcld_key.duplicated(keep="first")
    tcld_dups = int(tcld_dup_mask.sum())

    interim_df["is_composite_duplicate"] = tcld_dup_mask

    # Processed dataset uses exact common schema and drops only full composite duplicates
    processed_df = std_df.loc[~tcld_dup_mask, COMMON_JOB_COLUMNS].reset_index(drop=True)
    rows_after = int(len(processed_df))

    exp_status_counts = exp_statuses.value_counts().to_dict()
    preserved_examples = (
        std_df.loc[exp_statuses == "preserved_unparseable", "experience"]
        .value_counts()
        .head(10)
        .to_dict()
    )

    # Track short descriptions (< 20 chars) without dropping them
    desc_len = processed_df["description"].dropna().astype(str).str.len()
    short_desc_count = int((desc_len < 20).sum())

    stats: dict[str, Any] = {
        "rows_before": rows_before,
        "rows_after_dedup": rows_after,
        "removed_composite_duplicates": tcld_dups,
        "dedup_key": ["title", "company", "location", "description"],
        "duplicate_investigation": {
            "exact_raw_rows": int(raw_df.duplicated().sum()),
            "uniq_id_duplicates": uniq_id_dups,
            "jobid_duplicates": jobid_dups,
            "description_only_duplicates_not_removed": desc_only_dups,
            "title_company_description_duplicates": tcd_dups,
            "title_company_location_description_duplicates": tcld_dups,
            "cross_location_same_title_company_desc": tcd_dups - tcld_dups,
        },
        "experience_standardization": {
            "status_counts": {str(k): int(v) for k, v in exp_status_counts.items()},
            "preserved_unparseable_examples": {str(k): int(v) for k, v in preserved_examples.items()},
        },
        "short_descriptions_under_20_chars": short_desc_count,
        "missing_before_mapped": _missing_summary(
            raw_df[["jobtitle", "company", "joblocation_address", "skills", "jobdescription", "experience"]]
        ),
        "missing_after": _missing_summary(processed_df),
        "salary_handling": "Kept separate as `salary_raw_inr` in interim file only; not merged with USD.",
        "skills_note": "Raw Naukri `skills` contains 45 functional-area labels; preserved as-is without fabrication.",
    }
    return interim_df, processed_df, stats


def preprocess_linkedin(path: Path = LINKEDIN_POSTINGS_PATH) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Clean and standardize LinkedIn postings into the common job corpus schema."""
    raw_df = load_linkedin_postings(path=path, usecols=LINKEDIN_LOAD_COLUMNS, low_memory=False)
    rows_before = int(len(raw_df))

    exp_results = raw_df["formatted_experience_level"].map(standardize_linkedin_experience)
    exp_values = exp_results.map(lambda t: t[0])
    exp_statuses = exp_results.map(lambda t: t[1])

    std_df = pd.DataFrame(
        {
            "title": raw_df["title"].map(lambda x: clean_text(x, remove_urls=True)),
            "company": raw_df["company_name"].map(lambda x: clean_text(x, remove_urls=False)),
            "location": raw_df["location"].map(lambda x: clean_location(x, dedupe_comma_tokens=False)),
            "skills": raw_df["skills_desc"].map(lambda x: clean_text(x, remove_urls=True)),
            "description": raw_df["description"].map(lambda x: clean_text(x, remove_urls=True)),
            "experience": exp_values,
        }
    )

    # Interim preserves provenance and unmerged salary fields separately
    interim_df = pd.concat(
        [
            pd.Series("linkedin", index=std_df.index, name="source"),
            raw_df["job_id"].rename("source_job_id"),
            std_df,
            raw_df[
                [
                    "min_salary",
                    "med_salary",
                    "max_salary",
                    "normalized_salary",
                    "pay_period",
                    "currency",
                ]
            ],
        ],
        axis=1,
    )

    # Investigate duplicates using multiple keys (never description alone!)
    desc_only_dups = int(std_df["description"].dropna().duplicated().sum())
    job_id_dups = int(raw_df["job_id"].duplicated().sum())

    tcd_key = _composite_dup_key(std_df, ["title", "company", "description"])
    tcd_dups = int(tcd_key.duplicated().sum())

    tcld_key = _composite_dup_key(std_df, ["title", "company", "location", "description"])
    tcld_dup_mask = tcld_key.duplicated(keep="first")
    tcld_dups = int(tcld_dup_mask.sum())

    interim_df["is_composite_duplicate"] = tcld_dup_mask

    # Processed dataset uses exact common schema and drops only full composite duplicates
    processed_df = std_df.loc[~tcld_dup_mask, COMMON_JOB_COLUMNS].reset_index(drop=True)
    rows_after = int(len(processed_df))

    exp_status_counts = exp_statuses.value_counts().to_dict()
    exp_level_counts = processed_df["experience"].value_counts(dropna=True).to_dict()

    desc_len = processed_df["description"].dropna().astype(str).str.len()
    short_desc_count = int((desc_len < 20).sum())

    stats: dict[str, Any] = {
        "rows_before": rows_before,
        "rows_after_dedup": rows_after,
        "removed_composite_duplicates": tcld_dups,
        "dedup_key": ["title", "company", "location", "description"],
        "duplicate_investigation": {
            "job_id_duplicates": job_id_dups,
            "description_only_duplicates_not_removed": desc_only_dups,
            "title_company_description_duplicates": tcd_dups,
            "title_company_location_description_duplicates": tcld_dups,
            "cross_location_same_title_company_desc": tcd_dups - tcld_dups,
        },
        "experience_standardization": {
            "status_counts": {str(k): int(v) for k, v in exp_status_counts.items()},
            "label_counts_after_dedup": {str(k): int(v) for k, v in exp_level_counts.items()},
        },
        "short_descriptions_under_20_chars": short_desc_count,
        "missing_before_mapped": _missing_summary(
            raw_df[
                [
                    "title",
                    "company_name",
                    "location",
                    "skills_desc",
                    "description",
                    "formatted_experience_level",
                ]
            ]
        ),
        "missing_after": _missing_summary(processed_df),
        "salary_handling": (
            "Kept separate with original `currency` and `pay_period` in interim file only; "
            "not merged with INR."
        ),
        "skills_note": (
            "Raw LinkedIn `skills_desc` is 98.03% missing; missing values preserved without "
            "fabrication. Companion `jobs/job_skills.csv` was not joined in this step."
        ),
    }
    return interim_df, processed_df, stats


def _format_missing_table(missing: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| Column | Missing Count | Missing % |",
        "| --- | ---: | ---: |",
    ]
    for col, info in missing.items():
        lines.append(f"| `{col}` | {info['missing_count']:,} | {info['missing_pct']:.2f}% |")
    return "\n".join(lines)


def _format_preprocessing_markdown(report: dict[str, Any]) -> str:
    r = report["resumes"]
    n = report["naukri"]
    li = report["linkedin"]

    parts = [
        "# SmartHire — Preprocessing Report",
        "",
        "Raw CSV files were read strictly via `src/data/load_data.py` and preserved unchanged.",
        "No ML models were trained and no salary values were merged across currencies.",
        "",
        "## 1. Row Counts Before vs. After Cleaning & Deduplication",
        "",
        "| Dataset | Rows Before | Rows After Dedup | Removed Duplicates | Dedup Key |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| Resumes | {r['rows_before']:,} | {r['rows_after_dedup']:,} | {r['removed_exact_duplicates']:,} | `(Category, Resume)` exact |",
        f"| Naukri Jobs | {n['rows_before']:,} | {n['rows_after_dedup']:,} | {n['removed_composite_duplicates']:,} | `(title, company, location, description)` |",
        f"| LinkedIn Jobs | {li['rows_before']:,} | {li['rows_after_dedup']:,} | {li['removed_composite_duplicates']:,} | `(title, company, location, description)` |",
        "",
        "## 2. Output Files",
        "",
        "| Stage | File | Purpose |",
        "| --- | --- | --- |",
    ]
    for item in report["outputs"]:
        parts.append(f"| {item['stage']} | `{item['path']}` | {item['purpose']} |")

    parts.extend(
        [
            "",
            "## 3. Resumes",
            "",
            f"- **Raw exact duplicate rows:** {r['raw_exact_row_duplicates']:,}",
            f"- **Cleaned exact duplicate rows:** {r['cleaned_exact_row_duplicates']:,} (new duplicates introduced by cleaning: {r['new_duplicates_introduced_by_cleaning']:,})",
            f"- **Conflicting labels (raw):** {r['conflicting_labels_raw_count']:,}",
            f"- **Conflicting labels (cleaned):** {r['conflicting_labels_cleaned_count']:,}",
            f"- **Category labels unchanged:** {r['categories_unchanged']}",
            "",
            "### Missing Values After Cleaning",
            "",
            _format_missing_table(r["missing_after"]),
            "",
            "### Category Counts Before vs. After Deduplication",
            "",
            "| Category | Before | After | Removed Duplicates |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for c in r["category_counts"]:
        parts.append(f"| {c['category']} | {c['before']:,} | {c['after']:,} | {c['removed_duplicates']:,} |")

    parts.extend(
        [
            "",
            "## 4. Naukri Jobs",
            "",
            "### Duplicate Investigation",
            "",
            f"- Exact raw rows: {n['duplicate_investigation']['exact_raw_rows']:,}",
            f"- Duplicate `uniq_id`: {n['duplicate_investigation']['uniq_id_duplicates']:,}",
            f"- Duplicate `jobid`: {n['duplicate_investigation']['jobid_duplicates']:,}",
            f"- Duplicate `description` only (**not** removed): {n['duplicate_investigation']['description_only_duplicates_not_removed']:,}",
            f"- Duplicate `(title, company, description)`: {n['duplicate_investigation']['title_company_description_duplicates']:,}",
            f"- Duplicate `(title, company, location, description)` (removed): {n['duplicate_investigation']['title_company_location_description_duplicates']:,}",
            f"- Same `(title, company, description)` across different locations (preserved): {n['duplicate_investigation']['cross_location_same_title_company_desc']:,}",
            "",
            "### Experience Standardization",
            "",
            f"- Status counts: {n['experience_standardization']['status_counts']}",
            f"- Preserved unparseable examples: {n['experience_standardization']['preserved_unparseable_examples']}",
            "",
            "### Missing Values After Cleaning (Common Schema)",
            "",
            _format_missing_table(n["missing_after"]),
            "",
            f"- Short descriptions (< 20 chars, preserved for review): {n['short_descriptions_under_20_chars']:,}",
            f"- Salary handling: {n['salary_handling']}",
            f"- Skills note: {n['skills_note']}",
            "",
            "## 5. LinkedIn Jobs",
            "",
            "### Duplicate Investigation",
            "",
            f"- Duplicate `job_id`: {li['duplicate_investigation']['job_id_duplicates']:,}",
            f"- Duplicate `description` only (**not** removed): {li['duplicate_investigation']['description_only_duplicates_not_removed']:,}",
            f"- Duplicate `(title, company, description)`: {li['duplicate_investigation']['title_company_description_duplicates']:,}",
            f"- Duplicate `(title, company, location, description)` (removed): {li['duplicate_investigation']['title_company_location_description_duplicates']:,}",
            f"- Same `(title, company, description)` across different locations (preserved): {li['duplicate_investigation']['cross_location_same_title_company_desc']:,}",
            "",
            "### Experience Standardization",
            "",
            f"- Status counts: {li['experience_standardization']['status_counts']}",
            f"- Label counts (after dedup): {li['experience_standardization']['label_counts_after_dedup']}",
            "",
            "### Missing Values After Cleaning (Common Schema)",
            "",
            _format_missing_table(li["missing_after"]),
            "",
            f"- Short descriptions (< 20 chars, preserved for review): {li['short_descriptions_under_20_chars']:,}",
            f"- Salary handling: {li['salary_handling']}",
            f"- Skills note: {li['skills_note']}",
            "",
        ]
    )
    return "\n".join(parts)


def run_preprocessing() -> dict[str, Any]:
    """Execute the full preprocessing pipeline and save interim/processed artifacts."""
    for out_path in [
        INTERIM_RESUMES_PATH,
        INTERIM_NAUKRI_PATH,
        INTERIM_LINKEDIN_PATH,
        PROCESSED_RESUMES_PATH,
        PROCESSED_NAUKRI_PATH,
        PROCESSED_LINKEDIN_PATH,
        PREPROCESSING_REPORT_MD,
        PREPROCESSING_REPORT_JSON,
    ]:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Preprocessing Resume dataset...")
    resumes_interim, resumes_processed, resume_stats = preprocess_resumes()
    resumes_interim.to_csv(INTERIM_RESUMES_PATH, index=False, encoding="utf-8")
    resumes_processed.to_csv(PROCESSED_RESUMES_PATH, index=False, encoding="utf-8")
    print(
        f"  Resumes: {resume_stats['rows_before']:,} -> {resume_stats['rows_after_dedup']:,} "
        f"(removed {resume_stats['removed_exact_duplicates']:,} exact duplicates; "
        f"label conflicts={resume_stats['conflicting_labels_cleaned_count']})"
    )

    print("Preprocessing Naukri job dataset...")
    naukri_interim, naukri_processed, naukri_stats = preprocess_naukri()
    naukri_interim.to_csv(INTERIM_NAUKRI_PATH, index=False, encoding="utf-8")
    naukri_processed.to_csv(PROCESSED_NAUKRI_PATH, index=False, encoding="utf-8")
    print(
        f"  Naukri: {naukri_stats['rows_before']:,} -> {naukri_stats['rows_after_dedup']:,} "
        f"(removed {naukri_stats['removed_composite_duplicates']:,} composite duplicates)"
    )

    print("Preprocessing LinkedIn postings dataset...")
    linkedin_interim, linkedin_processed, linkedin_stats = preprocess_linkedin()
    linkedin_interim.to_csv(INTERIM_LINKEDIN_PATH, index=False, encoding="utf-8")
    linkedin_processed.to_csv(PROCESSED_LINKEDIN_PATH, index=False, encoding="utf-8")
    print(
        f"  LinkedIn: {linkedin_stats['rows_before']:,} -> {linkedin_stats['rows_after_dedup']:,} "
        f"(removed {linkedin_stats['removed_composite_duplicates']:,} composite duplicates)"
    )

    report: dict[str, Any] = {
        "common_job_schema": COMMON_JOB_COLUMNS,
        "outputs": [
            {
                "stage": "interim",
                "path": _relative_path(INTERIM_RESUMES_PATH),
                "purpose": "Cleaned resumes (all rows preserved with `is_exact_duplicate` flag)",
            },
            {
                "stage": "interim",
                "path": _relative_path(INTERIM_NAUKRI_PATH),
                "purpose": "Standardized Naukri jobs with provenance, duplicate flag, and separate raw INR salary",
            },
            {
                "stage": "interim",
                "path": _relative_path(INTERIM_LINKEDIN_PATH),
                "purpose": "Standardized LinkedIn jobs with provenance, duplicate flag, and separate salary/currency columns",
            },
            {
                "stage": "processed",
                "path": _relative_path(PROCESSED_RESUMES_PATH),
                "purpose": "Cleaned & exact-deduplicated resumes ready for modeling/splitting",
            },
            {
                "stage": "processed",
                "path": _relative_path(PROCESSED_NAUKRI_PATH),
                "purpose": "Cleaned & composite-deduplicated Naukri jobs (common 6-column schema)",
            },
            {
                "stage": "processed",
                "path": _relative_path(PROCESSED_LINKEDIN_PATH),
                "purpose": "Cleaned & composite-deduplicated LinkedIn jobs (common 6-column schema)",
            },
        ],
        "resumes": resume_stats,
        "naukri": naukri_stats,
        "linkedin": linkedin_stats,
    }

    PREPROCESSING_REPORT_JSON.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    PREPROCESSING_REPORT_MD.write_text(_format_preprocessing_markdown(report), encoding="utf-8")

    print(f"Saved preprocessing report: {_relative_path(PREPROCESSING_REPORT_MD)}")
    print(f"Saved preprocessing JSON:   {_relative_path(PREPROCESSING_REPORT_JSON)}")
    return report


if __name__ == "__main__":
    run_preprocessing()


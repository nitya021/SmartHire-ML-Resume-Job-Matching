"""Reusable dataset loading and read-only inspection utilities for SmartHire."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from src.config import (
    DEFAULT_CHUNKSIZE,
    LINKEDIN_CORE_COLUMNS,
    LINKEDIN_POSTINGS_PATH,
    NAUKRI_JOBS_PATH,
    PROJECT_ROOT,
    REPORTS_DIR,
    RESUME_DATASET_PATH,
)

HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MOJIBAKE_RE = re.compile(r"(?:â€|Ã[\x80-\xbf]|\ufffd)")
NON_ASCII_RE = re.compile(r"[^\x00-\x7F]")


def _relative_path(path: Path) -> str:
    """Return a POSIX-style path relative to the project root."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def load_csv(
    path: Path,
    *,
    encoding: str = "utf-8",
    fallback_encodings: tuple[str, ...] = ("utf-8-sig", "cp1252", "latin-1"),
    usecols: list[str] | None = None,
    chunksize: int | None = None,
    nrows: int | None = None,
    low_memory: bool = False,
    dtype: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame | Iterator[pd.DataFrame], str, float]:
    """Load a CSV read-only with encoding fallback.

    Returns a tuple of (dataframe_or_reader, encoding_used, elapsed_seconds).
    """
    encodings_to_try = [encoding] + [e for e in fallback_encodings if e != encoding]
    last_error: Exception | None = None

    for enc in encodings_to_try:
        start = time.perf_counter()
        try:
            reader = pd.read_csv(
                path,
                encoding=enc,
                usecols=usecols,
                chunksize=chunksize,
                nrows=nrows,
                low_memory=low_memory,
                dtype=dtype,
            )
            elapsed = time.perf_counter() - start
            return reader, enc, elapsed
        except UnicodeDecodeError as exc:
            last_error = exc
            continue

    raise RuntimeError(f"Failed to read {path} with encodings {encodings_to_try}: {last_error}")


def load_resume_dataset(path: Path = RESUME_DATASET_PATH, **kwargs: Any) -> pd.DataFrame:
    """Load the Resume dataset."""
    df, _, _ = load_csv(path, **kwargs)
    return df


def load_naukri_dataset(path: Path = NAUKRI_JOBS_PATH, **kwargs: Any) -> pd.DataFrame:
    """Load the Naukri job dataset."""
    df, _, _ = load_csv(path, **kwargs)
    return df


def load_linkedin_postings(path: Path = LINKEDIN_POSTINGS_PATH, **kwargs: Any) -> pd.DataFrame:
    """Load the LinkedIn postings dataset (supports usecols, chunksize, nrows)."""
    df, _, _ = load_csv(path, **kwargs)
    return df


def _memory_mb(df: pd.DataFrame) -> float:
    return float(df.memory_usage(deep=True).sum() / (1024**2))


def _text_quality_stats(series: pd.Series, sample_limit: int = 200_000) -> dict[str, Any]:
    """Summarize text quality indicators without mutating the series."""
    non_null = series.dropna().astype(str)
    total = int(len(non_null))
    if total == 0:
        return {"non_null_count": 0}

    whitespace_only = int((non_null.str.strip() == "").sum())
    lengths = non_null.str.len()
    word_counts = non_null.str.split().str.len()

    sample = non_null if total <= sample_limit else non_null.sample(n=sample_limit, random_state=42)
    sample_len = int(len(sample))

    html_hits = int(sample.str.contains(HTML_TAG_RE, regex=True).sum())
    url_hits = int(sample.str.contains(URL_RE, regex=True).sum())
    non_ascii_hits = int(sample.str.contains(NON_ASCII_RE, regex=True).sum())
    mojibake_hits = int(sample.str.contains(MOJIBAKE_RE, regex=True).sum())

    return {
        "non_null_count": total,
        "whitespace_only_count": whitespace_only,
        "char_len_min": int(lengths.min()),
        "char_len_median": float(lengths.median()),
        "char_len_mean": round(float(lengths.mean()), 1),
        "char_len_p95": float(lengths.quantile(0.95)),
        "char_len_max": int(lengths.max()),
        "word_count_min": int(word_counts.min()),
        "word_count_median": float(word_counts.median()),
        "word_count_max": int(word_counts.max()),
        "sample_size_for_regex": sample_len,
        "html_tag_rows_pct": round(100.0 * html_hits / sample_len, 2),
        "url_rows_pct": round(100.0 * url_hits / sample_len, 2),
        "non_ascii_rows_pct": round(100.0 * non_ascii_hits / sample_len, 2),
        "mojibake_or_replacement_rows_pct": round(100.0 * mojibake_hits / sample_len, 2),
    }


def _top_values(series: pd.Series, n: int = 10) -> list[dict[str, Any]]:
    counts = series.value_counts(dropna=True).head(n)
    return [{"value": str(k), "count": int(v)} for k, v in counts.items()]


def _basic_schema_profile(
    df: pd.DataFrame,
    path: Path,
    encoding_used: str,
    load_seconds: float,
) -> dict[str, Any]:
    rows, cols = df.shape
    missing_counts = df.isna().sum()
    columns_info = []
    for col in df.columns:
        miss = int(missing_counts[col])
        miss_pct = round(100.0 * miss / rows, 2) if rows else 0.0
        n_unique = int(df[col].nunique(dropna=True))
        blank_str_count = 0
        if df[col].dtype == "object":
            non_null = df[col].dropna()
            if len(non_null):
                blank_str_count = int((non_null.astype(str).str.strip() == "").sum())
        columns_info.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "missing_count": miss,
                "missing_pct": miss_pct,
                "blank_string_count": blank_str_count,
                "unique_non_null": n_unique,
            }
        )

    return {
        "path": _relative_path(path),
        "file_size_mb": round(path.stat().st_size / (1024**2), 2),
        "encoding_used": encoding_used,
        "load_seconds": round(load_seconds, 2),
        "memory_usage_mb": round(_memory_mb(df), 2),
        "rows": int(rows),
        "columns": int(cols),
        "duplicate_rows_exact": int(df.duplicated().sum()),
        "duplicate_rows_pct": round(100.0 * int(df.duplicated().sum()) / rows, 2) if rows else 0.0,
        "schema": columns_info,
    }


def inspect_resume_dataset(path: Path = RESUME_DATASET_PATH) -> dict[str, Any]:
    """Run read-only inspection of the Resume dataset."""
    df, enc, elapsed = load_csv(path)
    profile = _basic_schema_profile(df, path, enc, elapsed)

    cat_counts = df["Category"].value_counts(dropna=False)
    category_summary = [
        {"category": str(k), "count": int(v)} for k, v in cat_counts.items()
    ]

    exact_resume_dups = int(df["Resume"].duplicated().sum())
    normalized_resume = df["Resume"].fillna("").astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    normalized_resume_dups = int(normalized_resume.duplicated().sum())
    unique_resumes = int(df["Resume"].nunique(dropna=True))

    # Check if identical resume texts appear under multiple categories
    cat_per_resume = df.groupby("Resume", dropna=True)["Category"].nunique()
    cross_category_resumes = int((cat_per_resume > 1).sum())

    # Per-category unique resume counts
    per_cat_unique = (
        df.groupby("Category", dropna=False)["Resume"]
        .agg(total="count", unique="nunique")
        .reset_index()
    )
    per_cat_unique["duplicates"] = per_cat_unique["total"] - per_cat_unique["unique"]
    per_cat_unique = per_cat_unique.sort_values(by="total", ascending=False)

    profile["category_count"] = int(df["Category"].nunique(dropna=True))
    profile["category_distribution"] = category_summary
    profile["per_category_uniqueness"] = per_cat_unique.to_dict(orient="records")
    profile["resume_text_stats"] = {
        "unique_exact_resumes": unique_resumes,
        "duplicate_resume_texts_exact": exact_resume_dups,
        "duplicate_resume_texts_normalized": normalized_resume_dups,
        "resumes_with_multiple_categories": cross_category_resumes,
        "text_quality": _text_quality_stats(df["Resume"]),
    }
    return profile


def inspect_naukri_dataset(path: Path = NAUKRI_JOBS_PATH) -> dict[str, Any]:
    """Run read-only inspection of the Naukri job dataset."""
    df, enc, elapsed = load_csv(path)
    profile = _basic_schema_profile(df, path, enc, elapsed)

    # Check duplicate keys and semantic job duplicates
    profile["key_duplicates"] = {
        "uniq_id_duplicates": int(df["uniq_id"].duplicated().sum()) if "uniq_id" in df else None,
        "jobid_duplicates": int(df["jobid"].duplicated().sum()) if "jobid" in df else None,
        "title_company_desc_duplicates": int(
            df.duplicated(subset=["jobtitle", "company", "jobdescription"]).sum()
        ),
        "jobdescription_duplicates": int(df["jobdescription"].duplicated().sum()),
    }

    # Check experience format patterns
    exp = df["experience"].dropna().astype(str).str.strip()
    exp_range_re = re.compile(r"^\d+\s*-\s*\d+\s*yrs$", re.IGNORECASE)
    exp_matches_standard = int(exp.str.match(exp_range_re).sum())

    # Check payrate patterns
    pay = df["payrate"].dropna().astype(str).str.strip()
    not_disclosed_mask = pay.str.contains("not disclosed", case=False, regex=False)
    numeric_inr_mask = pay.str.contains(r"\d", regex=True) & ~not_disclosed_mask

    # Check skills delimiter patterns
    skills = df["skills"].dropna().astype(str).str.strip()
    has_pipe = int(skills.str.contains("|", regex=False).sum())
    has_comma = int(skills.str.contains(",", regex=False).sum())
    has_hyphen_space = int(skills.str.contains(" - ", regex=False).sum())

    # Check postdate parsing
    parsed_dates = pd.to_datetime(df["postdate"], errors="coerce")

    # Check location multi-value patterns
    loc = df["joblocation_address"].dropna().astype(str).str.strip()
    multi_loc_comma = int(loc.str.contains(",", regex=False).sum())

    # Check site_name unique values
    site_name_values = (
        df["site_name"].dropna().unique().tolist()[:10] if "site_name" in df else []
    )

    profile["field_inspection"] = {
        "jobtitle": {
            "unique": int(df["jobtitle"].nunique(dropna=True)),
            "top_10": _top_values(df["jobtitle"], 10),
        },
        "company": {
            "unique": int(df["company"].nunique(dropna=True)),
            "top_10": _top_values(df["company"], 10),
        },
        "experience": {
            "unique": int(df["experience"].nunique(dropna=True)),
            "standard_range_pattern_count": exp_matches_standard,
            "standard_range_pattern_pct": round(100.0 * exp_matches_standard / len(exp), 2) if len(exp) else 0.0,
            "non_standard_examples": exp[~exp.str.match(exp_range_re)].value_counts().head(10).to_dict(),
            "top_10": _top_values(df["experience"], 10),
        },
        "skills": {
            "unique": int(df["skills"].nunique(dropna=True)),
            "contains_pipe_pct": round(100.0 * has_pipe / len(skills), 2) if len(skills) else 0.0,
            "contains_comma_pct": round(100.0 * has_comma / len(skills), 2) if len(skills) else 0.0,
            "contains_hyphen_sep_pct": round(100.0 * has_hyphen_space / len(skills), 2) if len(skills) else 0.0,
            "top_10": _top_values(df["skills"], 10),
            "sample_5": skills.head(5).tolist(),
        },
        "jobdescription": _text_quality_stats(df["jobdescription"]),
        "payrate": {
            "unique": int(df["payrate"].nunique(dropna=True)),
            "not_disclosed_count": int(not_disclosed_mask.sum()),
            "not_disclosed_pct_of_non_null": round(100.0 * int(not_disclosed_mask.sum()) / len(pay), 2) if len(pay) else 0.0,
            "contains_digits_excl_undisclosed_count": int(numeric_inr_mask.sum()),
            "contains_digits_excl_undisclosed_pct": round(100.0 * int(numeric_inr_mask.sum()) / len(pay), 2) if len(pay) else 0.0,
            "top_10": _top_values(df["payrate"], 10),
        },
        "joblocation_address": {
            "unique": int(df["joblocation_address"].nunique(dropna=True)),
            "multi_location_comma_count": multi_loc_comma,
            "multi_location_comma_pct": round(100.0 * multi_loc_comma / len(loc), 2) if len(loc) else 0.0,
            "top_10": _top_values(df["joblocation_address"], 10),
        },
        "postdate": {
            "parseable_count": int(parsed_dates.notna().sum()),
            "unparseable_non_null_count": int((df["postdate"].notna() & parsed_dates.isna()).sum()),
            "min_date": str(parsed_dates.min()) if parsed_dates.notna().any() else None,
            "max_date": str(parsed_dates.max()) if parsed_dates.notna().any() else None,
        },
        "education": {
            "unique": int(df["education"].nunique(dropna=True)),
            "top_5": _top_values(df["education"], 5),
        },
        "industry": {
            "unique": int(df["industry"].nunique(dropna=True)),
            "top_10": _top_values(df["industry"], 10),
        },
        "site_name_sample": [str(x) for x in site_name_values],
    }
    return profile


def benchmark_linkedin_reads(
    path: Path = LINKEDIN_POSTINGS_PATH,
    chunksize: int = DEFAULT_CHUNKSIZE,
) -> dict[str, Any]:
    """Benchmark LinkedIn postings loading strategies."""
    # 1. Chunked read
    t0 = time.perf_counter()
    chunk_rows = 0
    chunk_count = 0
    max_chunk_mb = 0.0
    reader, enc_chunk, _ = load_csv(path, chunksize=chunksize)
    for chunk in reader:
        chunk_rows += len(chunk)
        chunk_count += 1
        max_chunk_mb = max(max_chunk_mb, _memory_mb(chunk))
    chunked_seconds = time.perf_counter() - t0

    # 2. Subset columns read (core matching columns only)
    available_cols = pd.read_csv(path, nrows=0, encoding=enc_chunk).columns.tolist()
    subset_cols = [c for c in LINKEDIN_CORE_COLUMNS if c in available_cols]
    df_subset, enc_subset, subset_seconds = load_csv(path, usecols=subset_cols)
    subset_mb = _memory_mb(df_subset)
    del df_subset

    return {
        "chunked_read": {
            "chunksize": chunksize,
            "encoding_used": enc_chunk,
            "chunks_processed": chunk_count,
            "total_rows": chunk_rows,
            "elapsed_seconds": round(chunked_seconds, 2),
            "peak_chunk_memory_mb": round(max_chunk_mb, 2),
        },
        "core_columns_read": {
            "columns_loaded": len(subset_cols),
            "total_columns_available": len(available_cols),
            "encoding_used": enc_subset,
            "elapsed_seconds": round(subset_seconds, 2),
            "memory_usage_mb": round(subset_mb, 2),
        },
    }


def inspect_linkedin_dataset(path: Path = LINKEDIN_POSTINGS_PATH) -> dict[str, Any]:
    """Run read-only inspection of the LinkedIn postings dataset."""
    df, enc, elapsed = load_csv(path, low_memory=False)
    profile = _basic_schema_profile(df, path, enc, elapsed)
    full_read_benchmark = {
        "elapsed_seconds": round(elapsed, 2),
        "memory_usage_mb": round(_memory_mb(df), 2),
    }

    # Check key & content duplicates
    profile["key_duplicates"] = {
        "job_id_duplicates": int(df["job_id"].duplicated().sum()) if "job_id" in df else None,
        "title_company_desc_duplicates": int(
            df.duplicated(subset=["title", "company_name", "description"]).sum()
        ),
        "description_duplicates": int(df["description"].duplicated().sum()),
    }

    # Salary statistics
    salary_stats: dict[str, Any] = {}
    for col in ["min_salary", "med_salary", "max_salary", "normalized_salary"]:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(s):
                salary_stats[col] = {
                    "non_null_count": int(len(s)),
                    "min": round(float(s.min()), 2),
                    "p25": round(float(s.quantile(0.25)), 2),
                    "median": round(float(s.median()), 2),
                    "p75": round(float(s.quantile(0.75)), 2),
                    "max": round(float(s.max()), 2),
                    "zero_or_negative_count": int((s <= 0).sum()),
                }

    # Timestamps (epoch milliseconds check)
    time_cols: dict[str, Any] = {}
    for col in ["listed_time", "original_listed_time", "expiry", "closed_time"]:
        if col in df.columns:
            s = df[col].dropna()
            if len(s):
                dt = pd.to_datetime(s, unit="ms", errors="coerce")
                time_cols[col] = {
                    "non_null_count": int(len(s)),
                    "min_utc": str(dt.min()),
                    "max_utc": str(dt.max()),
                }

    # Check pay_period, currency, compensation_type, work_type
    any_salary_present = df[["min_salary", "med_salary", "max_salary", "normalized_salary"]].notna().any(axis=1)

    profile["field_inspection"] = {
        "title": {
            "unique": int(df["title"].nunique(dropna=True)),
            "top_10": _top_values(df["title"], 10),
        },
        "company_name": {
            "unique": int(df["company_name"].nunique(dropna=True)),
            "top_10": _top_values(df["company_name"], 10),
        },
        "formatted_experience_level": {
            "unique": int(df["formatted_experience_level"].nunique(dropna=True)),
            "distribution": _top_values(df["formatted_experience_level"], 20),
        },
        "skills_desc": {
            "non_null_count": int(df["skills_desc"].notna().sum()),
            "missing_pct": round(100.0 * int(df["skills_desc"].isna().sum()) / len(df), 2),
            "text_quality": _text_quality_stats(df["skills_desc"]),
            "sample_3": df["skills_desc"].dropna().astype(str).str.slice(0, 200).head(3).tolist(),
        },
        "description": _text_quality_stats(df["description"]),
        "salary_summary": {
            "rows_with_any_salary": int(any_salary_present.sum()),
            "rows_with_any_salary_pct": round(100.0 * int(any_salary_present.sum()) / len(df), 2),
            "currency_distribution": _top_values(df["currency"], 15),
            "pay_period_distribution": _top_values(df["pay_period"], 10),
            "compensation_type_distribution": _top_values(df["compensation_type"], 10),
            "numeric_stats": salary_stats,
        },
        "location": {
            "unique": int(df["location"].nunique(dropna=True)),
            "top_10": _top_values(df["location"], 10),
        },
        "formatted_work_type": {
            "distribution": _top_values(df["formatted_work_type"], 10),
        },
        "remote_allowed": {
            "value_counts_incl_na": {
                str(k): int(v) for k, v in df["remote_allowed"].value_counts(dropna=False).items()
            }
        },
        "sponsored": {
            "value_counts": {str(k): int(v) for k, v in df["sponsored"].value_counts(dropna=False).items()}
        },
        "timestamps_ms": time_cols,
        "zip_code_dtype_note": str(df["zip_code"].dtype) if "zip_code" in df else None,
        "fips_dtype_note": str(df["fips"].dtype) if "fips" in df else None,
    }

    # Release full dataframe before running additional benchmarks
    del df
    benchmarks = benchmark_linkedin_reads(path)
    benchmarks["full_read"] = full_read_benchmark
    profile["read_efficiency_benchmarks"] = benchmarks

    return profile


def get_common_fields_mapping() -> list[dict[str, str]]:
    """Return semantic field alignment between Naukri and LinkedIn datasets."""
    return [
        {
            "concept": "Job Identifier",
            "naukri": "jobid / uniq_id",
            "linkedin": "job_id",
            "notes": "Different ID spaces; requires source prefix when combined.",
        },
        {
            "concept": "Job Title",
            "naukri": "jobtitle",
            "linkedin": "title",
            "notes": "Direct semantic match; needs casing/whitespace normalization.",
        },
        {
            "concept": "Company Name",
            "naukri": "company",
            "linkedin": "company_name",
            "notes": "Direct semantic match; LinkedIn also provides company_id.",
        },
        {
            "concept": "Job Description",
            "naukri": "jobdescription",
            "linkedin": "description",
            "notes": "Direct semantic match; free text requiring cleaning.",
        },
        {
            "concept": "Skills",
            "naukri": "skills",
            "linkedin": "skills_desc (mostly missing; companion jobs/job_skills.csv exists)",
            "notes": "Naukri stores delimited text; LinkedIn postings.csv rarely populates skills_desc.",
        },
        {
            "concept": "Experience",
            "naukri": "experience (numeric year ranges, e.g., '2 - 5 yrs')",
            "linkedin": "formatted_experience_level (categorical, e.g., 'Mid-Senior level')",
            "notes": "Different representations; needs schema harmonization/mapping.",
        },
        {
            "concept": "Salary / Compensation",
            "naukri": "payrate (free-text INR string or 'Not Disclosed')",
            "linkedin": "min_salary, med_salary, max_salary, normalized_salary, pay_period, currency, compensation_type",
            "notes": "Different currencies/formats; LinkedIn separates numeric fields and units.",
        },
        {
            "concept": "Location",
            "naukri": "joblocation_address (often multi-city Indian locations)",
            "linkedin": "location (mostly US city/state or 'United States'; plus zip_code, fips)",
            "notes": "Different geographic scopes and formatting.",
        },
        {
            "concept": "Posting Date / Time",
            "naukri": "postdate (timestamp string)",
            "linkedin": "listed_time, original_listed_time (Unix epoch milliseconds)",
            "notes": "Requires unified UTC datetime conversion.",
        },
        {
            "concept": "Industry",
            "naukri": "industry",
            "linkedin": "Not in postings.csv (companion jobs/job_industries.csv + mappings/industries.csv exist)",
            "notes": "LinkedIn requires joining companion tables if industry is needed.",
        },
    ]


def _markdown_schema_table(schema: list[dict[str, Any]]) -> str:
    lines = [
        "| Column | Dtype | Missing | Missing % | Blank Strings | Unique (non-null) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for col in schema:
        lines.append(
            f"| `{col['column']}` | `{col['dtype']}` | {col['missing_count']:,} | "
            f"{col['missing_pct']:.2f}% | {col['blank_string_count']:,} | {col['unique_non_null']:,} |"
        )
    return "\n".join(lines)


def _format_markdown_report(summary: dict[str, Any]) -> str:
    resume = summary["resume_dataset"]
    naukri = summary["naukri_dataset"]
    linkedin = summary["linkedin_dataset"]
    common = summary["common_fields_naukri_linkedin"]
    errors = summary["errors"]

    parts: list[str] = [
        "# SmartHire — Raw Data Inspection Report",
        "",
        "Read-only inspection of the three raw datasets. No raw files were modified, merged, or overwritten, and no models were trained.",
        "",
        "## 1. Overview",
        "",
        "| Dataset | Path | Size (MB) | Encoding | Rows | Columns | Exact Dup Rows | Dup % | Load Time (s) | Memory (MB) |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Resume | `{resume['path']}` | {resume['file_size_mb']} | `{resume['encoding_used']}` | {resume['rows']:,} | {resume['columns']} | {resume['duplicate_rows_exact']:,} | {resume['duplicate_rows_pct']:.2f}% | {resume['load_seconds']} | {resume['memory_usage_mb']} |",
        f"| Naukri Jobs | `{naukri['path']}` | {naukri['file_size_mb']} | `{naukri['encoding_used']}` | {naukri['rows']:,} | {naukri['columns']} | {naukri['duplicate_rows_exact']:,} | {naukri['duplicate_rows_pct']:.2f}% | {naukri['load_seconds']} | {naukri['memory_usage_mb']} |",
        f"| LinkedIn Postings | `{linkedin['path']}` | {linkedin['file_size_mb']} | `{linkedin['encoding_used']}` | {linkedin['rows']:,} | {linkedin['columns']} | {linkedin['duplicate_rows_exact']:,} | {linkedin['duplicate_rows_pct']:.2f}% | {linkedin['load_seconds']} | {linkedin['memory_usage_mb']} |",
        "",
        "> **Filename note:** On disk the resume file is named `UpdatedResumeDataSet.csv` (capital `R`). Windows resolves case-insensitively, while Linux/macOS paths are case-sensitive.",
        "",
        "## 2. Resume Dataset (`UpdatedResumeDataSet.csv`)",
        "",
        "### Schema & Missing Values",
        "",
        _markdown_schema_table(resume["schema"]),
        "",
        "### Categories & Uniqueness",
        "",
        f"- **Distinct categories:** {resume['category_count']}",
        f"- **Unique exact resumes:** {resume['resume_text_stats']['unique_exact_resumes']:,} / {resume['rows']:,}",
        f"- **Duplicate resume texts (exact):** {resume['resume_text_stats']['duplicate_resume_texts_exact']:,}",
        f"- **Duplicate resume texts (whitespace-normalized):** {resume['resume_text_stats']['duplicate_resume_texts_normalized']:,}",
        f"- **Identical resume texts assigned to multiple categories:** {resume['resume_text_stats']['resumes_with_multiple_categories']:,}",
        "",
        "| Category | Total Rows | Unique Resumes | Duplicate Rows |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in resume["per_category_uniqueness"]:
        parts.append(
            f"| {row['Category']} | {row['total']:,} | {row['unique']:,} | {row['duplicates']:,} |"
        )

    rq = resume["resume_text_stats"]["text_quality"]
    parts.extend(
        [
            "",
            "### Resume Text Quality",
            "",
            f"- Length (chars): min={rq['char_len_min']:,}, median={rq['char_len_median']:,.0f}, mean={rq['char_len_mean']:,.1f}, p95={rq['char_len_p95']:,.0f}, max={rq['char_len_max']:,}",
            f"- Word count: min={rq['word_count_min']:,}, median={rq['word_count_median']:,.0f}, max={rq['word_count_max']:,}",
            f"- Rows with HTML tags: {rq['html_tag_rows_pct']:.2f}%",
            f"- Rows with URLs: {rq['url_rows_pct']:.2f}%",
            f"- Rows with non-ASCII characters: {rq['non_ascii_rows_pct']:.2f}%",
            f"- Rows with mojibake / replacement chars: {rq['mojibake_or_replacement_rows_pct']:.2f}%",
            "",
            "## 3. Naukri Job Dataset (`naukri_com-job_sample.csv`)",
            "",
            "### Schema & Missing Values",
            "",
            _markdown_schema_table(naukri["schema"]),
            "",
            "### Duplicate Checks",
            "",
            f"- Exact full-row duplicates: {naukri['duplicate_rows_exact']:,} ({naukri['duplicate_rows_pct']:.2f}%)",
            f"- Duplicate `uniq_id`: {naukri['key_duplicates']['uniq_id_duplicates']:,}",
            f"- Duplicate `jobid`: {naukri['key_duplicates']['jobid_duplicates']:,}",
            f"- Duplicate `(jobtitle, company, jobdescription)`: {naukri['key_duplicates']['title_company_desc_duplicates']:,}",
            f"- Duplicate `jobdescription`: {naukri['key_duplicates']['jobdescription_duplicates']:,}",
            "",
            "### Field Inspection",
            "",
            f"- **Job titles:** {naukri['field_inspection']['jobtitle']['unique']:,} unique non-null values",
            f"- **Companies:** {naukri['field_inspection']['company']['unique']:,} unique non-null values",
            f"- **Experience:** {naukri['field_inspection']['experience']['unique']:,} unique values; {naukri['field_inspection']['experience']['standard_range_pattern_pct']:.2f}% match `<min> - <max> yrs`",
            f"- **Skills:** {naukri['field_inspection']['skills']['unique']:,} unique values; contains `|`={naukri['field_inspection']['skills']['contains_pipe_pct']:.2f}%, `,`={naukri['field_inspection']['skills']['contains_comma_pct']:.2f}%, ` - `={naukri['field_inspection']['skills']['contains_hyphen_sep_pct']:.2f}%",
            f"- **Payrate:** {naukri['field_inspection']['payrate']['unique']:,} unique values; `Not Disclosed`={naukri['field_inspection']['payrate']['not_disclosed_count']:,} ({naukri['field_inspection']['payrate']['not_disclosed_pct_of_non_null']:.2f}% of non-null); contains digits (excl. undisclosed)={naukri['field_inspection']['payrate']['contains_digits_excl_undisclosed_count']:,} ({naukri['field_inspection']['payrate']['contains_digits_excl_undisclosed_pct']:.2f}%)",
            f"- **Locations (`joblocation_address`):** {naukri['field_inspection']['joblocation_address']['unique']:,} unique values; multi-location (comma-separated)={naukri['field_inspection']['joblocation_address']['multi_location_comma_count']:,} ({naukri['field_inspection']['joblocation_address']['multi_location_comma_pct']:.2f}%)",
            f"- **Postdate:** {naukri['field_inspection']['postdate']['parseable_count']:,} parseable, {naukri['field_inspection']['postdate']['unparseable_non_null_count']:,} unparseable; range `{naukri['field_inspection']['postdate']['min_date']}` to `{naukri['field_inspection']['postdate']['max_date']}`",
            f"- **Descriptions:** char len median={naukri['field_inspection']['jobdescription']['char_len_median']:,.0f}, max={naukri['field_inspection']['jobdescription']['char_len_max']:,}; HTML={naukri['field_inspection']['jobdescription']['html_tag_rows_pct']:.2f}%, URLs={naukri['field_inspection']['jobdescription']['url_rows_pct']:.2f}%, non-ASCII={naukri['field_inspection']['jobdescription']['non_ascii_rows_pct']:.2f}%, mojibake={naukri['field_inspection']['jobdescription']['mojibake_or_replacement_rows_pct']:.2f}%",
            "",
            "## 4. LinkedIn Job Dataset (`postings.csv`)",
            "",
            "### Schema & Missing Values",
            "",
            _markdown_schema_table(linkedin["schema"]),
            "",
            "### Duplicate Checks",
            "",
            f"- Exact full-row duplicates: {linkedin['duplicate_rows_exact']:,} ({linkedin['duplicate_rows_pct']:.2f}%)",
            f"- Duplicate `job_id`: {linkedin['key_duplicates']['job_id_duplicates']:,}",
            f"- Duplicate `(title, company_name, description)`: {linkedin['key_duplicates']['title_company_desc_duplicates']:,}",
            f"- Duplicate `description`: {linkedin['key_duplicates']['description_duplicates']:,}",
            "",
            "### Field Inspection",
            "",
            f"- **Titles:** {linkedin['field_inspection']['title']['unique']:,} unique non-null values",
            f"- **Companies:** {linkedin['field_inspection']['company_name']['unique']:,} unique non-null values",
            f"- **Experience (`formatted_experience_level`):** {linkedin['field_inspection']['formatted_experience_level']['unique']:,} unique values",
            f"- **Skills (`skills_desc`):** {linkedin['field_inspection']['skills_desc']['non_null_count']:,} non-null ({linkedin['field_inspection']['skills_desc']['missing_pct']:.2f}% missing)",
            f"- **Salaries:** {linkedin['field_inspection']['salary_summary']['rows_with_any_salary']:,} rows ({linkedin['field_inspection']['salary_summary']['rows_with_any_salary_pct']:.2f}%) have at least one salary field",
            f"- **Locations:** {linkedin['field_inspection']['location']['unique']:,} unique non-null values",
            f"- **Descriptions:** char len median={linkedin['field_inspection']['description']['char_len_median']:,.0f}, max={linkedin['field_inspection']['description']['char_len_max']:,}; HTML={linkedin['field_inspection']['description']['html_tag_rows_pct']:.2f}%, URLs={linkedin['field_inspection']['description']['url_rows_pct']:.2f}%, non-ASCII={linkedin['field_inspection']['description']['non_ascii_rows_pct']:.2f}%, mojibake={linkedin['field_inspection']['description']['mojibake_or_replacement_rows_pct']:.2f}%",
            "",
            "### Read Efficiency Benchmark",
            "",
            "| Strategy | Elapsed (s) | Memory (MB) | Notes |",
            "| --- | ---: | ---: | --- |",
            f"| Full CSV read (`low_memory=False`) | {linkedin['read_efficiency_benchmarks']['full_read']['elapsed_seconds']} | {linkedin['read_efficiency_benchmarks']['full_read']['memory_usage_mb']} | Loads all {linkedin['columns']} columns |",
            f"| Core columns only (`usecols`, {linkedin['read_efficiency_benchmarks']['core_columns_read']['columns_loaded']}/{linkedin['read_efficiency_benchmarks']['core_columns_read']['total_columns_available']} cols) | {linkedin['read_efficiency_benchmarks']['core_columns_read']['elapsed_seconds']} | {linkedin['read_efficiency_benchmarks']['core_columns_read']['memory_usage_mb']} | Recommended for modeling/matching |",
            f"| Chunked read (`chunksize={linkedin['read_efficiency_benchmarks']['chunked_read']['chunksize']:,}`) | {linkedin['read_efficiency_benchmarks']['chunked_read']['elapsed_seconds']} | {linkedin['read_efficiency_benchmarks']['chunked_read']['peak_chunk_memory_mb']} (peak/chunk) | {linkedin['read_efficiency_benchmarks']['chunked_read']['chunks_processed']} chunks processed |",
            "",
            "## 5. Common Fields: Naukri vs. LinkedIn",
            "",
            "| Concept | Naukri Field | LinkedIn Field | Harmonization Notes |",
            "| --- | --- | --- | --- |",
        ]
    )

    for item in common:
        parts.append(f"| {item['concept']} | `{item['naukri']}` | `{item['linkedin']}` | {item['notes']} |")

    parts.extend(
        [
            "",
            "## 6. Errors Encountered",
            "",
        ]
    )
    if errors:
        for err in errors:
            parts.append(f"- {err}")
    else:
        parts.append("None.")

    parts.append("")
    return "\n".join(parts)


def run_data_inspection(output_dir: Path = REPORTS_DIR) -> dict[str, Any]:
    """Inspect all three raw datasets and save reports in output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []

    print("Inspecting Resume dataset...")
    resume_profile = inspect_resume_dataset()
    print(f"  Done: {resume_profile['rows']:,} rows x {resume_profile['columns']} cols ({resume_profile['load_seconds']}s)")

    print("Inspecting Naukri job dataset...")
    naukri_profile = inspect_naukri_dataset()
    print(f"  Done: {naukri_profile['rows']:,} rows x {naukri_profile['columns']} cols ({naukri_profile['load_seconds']}s)")

    print("Inspecting LinkedIn postings dataset...")
    linkedin_profile = inspect_linkedin_dataset()
    print(f"  Done: {linkedin_profile['rows']:,} rows x {linkedin_profile['columns']} cols ({linkedin_profile['load_seconds']}s)")

    summary: dict[str, Any] = {
        "resume_dataset": resume_profile,
        "naukri_dataset": naukri_profile,
        "linkedin_dataset": linkedin_profile,
        "common_fields_naukri_linkedin": get_common_fields_mapping(),
        "errors": errors,
    }

    json_path = output_dir / "data_inspection_summary.json"
    md_path = output_dir / "data_inspection_report.md"

    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(_format_markdown_report(summary), encoding="utf-8")

    print(f"Saved JSON summary to: {_relative_path(json_path)}")
    print(f"Saved Markdown report to: {_relative_path(md_path)}")
    return summary


if __name__ == "__main__":
    run_data_inspection()


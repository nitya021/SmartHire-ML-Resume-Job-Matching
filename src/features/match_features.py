"""Resume-to-job match feature engineering for SmartHire.

Computes four transparent, interpretable matching features for a ``(resume, job)`` pair:
1. ``skill_overlap``: Fraction of job-mentioned lexicon skills also found in the resume.
2. ``experience_match``: Numeric-years alignment between resume text and job requirement.
3. ``education_match``: Degree-tier alignment detected via auditable regex patterns.
4. ``text_similarity``: TF-IDF cosine similarity between resume and job description.

Missing/unparseable signals are preserved as ``np.nan`` rather than fabricated.
All regex-extracted skills, years, and degrees are lexical text mentions — NOT
verified candidate credentials or employer-certified requirements.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import linear_kernel

from src.features.text_features import extract_skills

MATCH_FEATURE_COLUMNS: list[str] = [
    "skill_overlap",
    "experience_match",
    "education_match",
    "text_similarity",
]

# Regexes for transparent experience extraction
NAUKRI_RANGE_RE = re.compile(r"^(\d+)\s*-\s*(\d+)\s*yrs?$", re.IGNORECASE)
YEARS_EXP_RE = re.compile(
    r"(?:total\s+)?(\d{1,2})(?:\.\d+)?\s*\+?\s*(?:to\s*\d{1,2}\s*)?(?:years?|yrs?)(?:\s+of)?(?:\s+experience|\s+exp\b|\s+work)?",
    re.IGNORECASE,
)
EXP_CONTEXT_RE = re.compile(
    r"(?:experience|exp\.?|worked|working|hands[- ]on|over|more than|around|approx|total|minimum|at least|required)[^.;:\n]{0,35}?(\d{1,2})(?:\.\d+)?\s*\+?\s*(?:years?|yrs?)",
    re.IGNORECASE,
)

# Auditable conservative year-range assumptions for LinkedIn categorical seniority tiers
# (explicitly documented as approximate heuristics, NOT exact employer requirements).
LINKEDIN_LEVEL_APPROX_YEARS: dict[str, tuple[float, float]] = {
    "internship": (0.0, 1.0),
    "entry level": (0.0, 2.0),
    "associate": (1.0, 4.0),
    "mid-senior level": (3.0, 8.0),
    "director": (8.0, 15.0),
    "executive": (10.0, 20.0),
}

# Ordinal degree tiers detected lexically (highest detected tier taken)
EDUCATION_PATTERNS: list[tuple[int, str, re.Pattern[str]]] = [
    (5, "Doctorate/PhD", re.compile(r"\b(?:ph\.?\s*d\.?|doctorate|doctoral|d\.?sc\.?)\b", re.I)),
    (
        4,
        "Master's",
        re.compile(
            r"\b(?:master'?s?|m\.?\s*tech|m\.?\s*e\.?|m\.?\s*sc\.?|m\.?\s*s\.?(?=\s|,|;|\)|$|\bin\b)|mba|mca|pgdm|post\s*grad(?:uate)?|m\.?\s*com|m\.?\s*a\.?)\b",
            re.I,
        ),
    ),
    (
        3,
        "Bachelor's",
        re.compile(
            r"\b(?:bachelor'?s?|b\.?\s*tech|b\.?\s*e\.?|b\.?\s*sc\.?|b\.?\s*s\.?(?=\s|,|;|\)|$|\bin\b)|bca|bba|b\.?\s*com|b\.?\s*a\.?|undergrad(?:uate)?|bs/ba)\b",
            re.I,
        ),
    ),
    (2, "Associate", re.compile(r"\b(?:associate(?:'s)?\s+degree|a\.?\s*a\.?\s+degree|a\.?\s*s\.?\s+degree)\b", re.I)),
    (1, "High School/Diploma", re.compile(r"\b(?:high\s+school\s+diploma|ged|diploma|secondary\s+school)\b", re.I)),
]


def _safe_str(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    s = str(value).strip()
    return "" if s.lower() == "nan" else s


def extract_resume_years_experience(resume_text: Any) -> float:
    """Extract plausible total years of experience mentioned in resume text (returns np.nan if absent)."""
    text = _safe_str(resume_text)
    if not text:
        return float("nan")

    # Prefer explicit context-window matches first ("5+ years of experience", "experience: 3 yrs")
    candidates: list[float] = []
    for match in EXP_CONTEXT_RE.finditer(text):
        val = float(match.group(1))
        if 0.0 <= val <= 40.0:
            candidates.append(val)

    if not candidates:
        for match in YEARS_EXP_RE.finditer(text):
            val = float(match.group(1))
            if 0.0 <= val <= 40.0:
                candidates.append(val)

    return max(candidates) if candidates else float("nan")


def parse_job_experience_range(experience_field: Any, description: Any = None) -> tuple[float, float, str]:
    """Parse target job experience as ``(min_years, max_years, source_type)``.

    Returns ``(nan, nan, 'missing')`` when unparseable (e.g., 'Not Mentioned' or '3 - -1 yrs').
    """
    exp_str = _safe_str(experience_field)
    if exp_str:
        m = NAUKRI_RANGE_RE.match(exp_str)
        if m:
            low, high = float(m.group(1)), float(m.group(2))
            if 0.0 <= low <= high <= 50.0:
                return low, high, "naukri_numeric_range"

        level_key = exp_str.lower()
        if level_key in LINKEDIN_LEVEL_APPROX_YEARS:
            low, high = LINKEDIN_LEVEL_APPROX_YEARS[level_key]
            return low, high, "linkedin_tier_approx"

    # Fallback: check explicit "X years experience" inside job description
    desc_str = _safe_str(description)
    if desc_str:
        vals = [float(m.group(1)) for m in EXP_CONTEXT_RE.finditer(desc_str) if 0.0 <= float(m.group(1)) <= 30.0]
        if vals:
            low = min(vals)
            high = max(vals) if max(vals) >= low else low
            return low, high, "description_regex"

    return float("nan"), float("nan"), "missing"


def compute_experience_match(
    resume_text: Any,
    job_experience: Any,
    job_description: Any = None,
) -> tuple[float, dict[str, Any]]:
    """Score experience alignment in [0, 1], returning np.nan if either side is unavailable."""
    cand_yrs = extract_resume_years_experience(resume_text)
    req_min, req_max, req_src = parse_job_experience_range(job_experience, job_description)

    meta: dict[str, Any] = {
        "candidate_years": None if np.isnan(cand_yrs) else round(cand_yrs, 1),
        "job_min_years": None if np.isnan(req_min) else round(req_min, 1),
        "job_max_years": None if np.isnan(req_max) else round(req_max, 1),
        "job_exp_source": req_src,
    }

    if np.isnan(cand_yrs) or np.isnan(req_min):
        return float("nan"), meta

    if req_min <= cand_yrs <= req_max:
        score = 1.0
    elif cand_yrs < req_min:
        # Linear penalty relative to required minimum (0 years against 5 yrs -> 0.0)
        gap = req_min - cand_yrs
        score = max(0.0, 1.0 - gap / max(req_min, 1.0))
    else:
        # Mild over-qualification decay (never drops harshly for senior candidates)
        excess = cand_yrs - req_max
        score = max(0.5, 1.0 - 0.05 * excess)

    return round(float(score), 4), meta


def extract_education_tier(text: Any) -> tuple[int | None, str | None]:
    """Return the highest lexically detected education tier ``(1..5, label)`` or ``(None, None)``."""
    s = _safe_str(text)
    if not s:
        return None, None
    for tier, label, pattern in EDUCATION_PATTERNS:
        if pattern.search(s):
            return tier, label
    return None, None


def compute_education_match(resume_text: Any, job_description: Any) -> tuple[float, dict[str, Any]]:
    """Score education-tier alignment in [0, 1], returning np.nan when absent on either side."""
    cand_tier, cand_label = extract_education_tier(resume_text)
    req_tier, req_label = extract_education_tier(job_description)

    meta = {
        "candidate_education": cand_label,
        "candidate_tier": cand_tier,
        "job_education": req_label,
        "job_tier": req_tier,
    }
    if cand_tier is None or req_tier is None:
        return float("nan"), meta

    if cand_tier >= req_tier:
        score = 1.0
    else:
        diff = req_tier - cand_tier
        score = max(0.0, 1.0 - 0.4 * diff)

    return round(float(score), 4), meta


def compute_skill_overlap(
    resume_text: Any,
    job_text: Any,
) -> tuple[float, dict[str, Any]]:
    """Compute fraction of lexically detected job skills present in the resume.

    Returns ``np.nan`` if the job text contains zero recognized ``SKILL_LEXICON`` skills
    so we never fabricate a fake 0.0 or 1.0 score when no skills were detected.
    """
    cand_skills = set(extract_skills(resume_text))
    job_skills = set(extract_skills(job_text))
    matched = sorted(cand_skills & job_skills)
    missing = sorted(job_skills - cand_skills)

    meta = {
        "candidate_skill_count": len(cand_skills),
        "job_skill_count": len(job_skills),
        "matched_skills": matched,
        "missing_skills": missing,
    }
    if not job_skills:
        return float("nan"), meta

    return round(len(matched) / len(job_skills), 4), meta


def build_pair_features(
    pairs_df: pd.DataFrame,
    vectorizer: Any,
    *,
    resume_col: str = "resume_text",
    job_desc_col: str = "description",
    job_exp_col: str = "experience",
    job_skills_col: str | None = "skills",
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Compute all 4 match features for a DataFrame of ``(resume, job)`` pairs.

    Returns ``(features_df, detail_records)`` aligned row-for-row with ``pairs_df``.
    """
    if len(pairs_df) == 0:
        return pd.DataFrame(columns=MATCH_FEATURE_COLUMNS), []

    res_texts = pairs_df[resume_col].fillna("").astype(str).tolist()
    job_descs = pairs_df[job_desc_col].fillna("").astype(str).tolist()
    job_exps = pairs_df[job_exp_col].tolist() if job_exp_col in pairs_df.columns else [None] * len(pairs_df)

    # Combine job description + raw skills field only for lexical skill extraction (not fabricating text)
    if job_skills_col and job_skills_col in pairs_df.columns:
        job_skill_texts = [
            f"{d} {'' if pd.isna(s) else s}" for d, s in zip(job_descs, pairs_df[job_skills_col].tolist())
        ]
    else:
        job_skill_texts = job_descs

    # Batch TF-IDF cosine similarity (row-wise dot product of paired L2-normalized vectors)
    R_mat = vectorizer.transform(res_texts)
    J_mat = vectorizer.transform(job_descs)
    text_sims = np.asarray(R_mat.multiply(J_mat).sum(axis=1)).ravel().astype(np.float64)

    rows: list[dict[str, float]] = []
    details: list[dict[str, Any]] = []
    for i in range(len(pairs_df)):
        sk_score, sk_meta = compute_skill_overlap(res_texts[i], job_skill_texts[i])
        ex_score, ex_meta = compute_experience_match(res_texts[i], job_exps[i], job_descs[i])
        ed_score, ed_meta = compute_education_match(res_texts[i], job_descs[i])
        sim_score = round(float(np.clip(text_sims[i], 0.0, 1.0)), 4)

        rows.append(
            {
                "skill_overlap": sk_score,
                "experience_match": ex_score,
                "education_match": ed_score,
                "text_similarity": sim_score,
            }
        )
        details.append(
            {
                "skill": sk_meta,
                "experience": ex_meta,
                "education": ed_meta,
                "text_similarity": sim_score,
            }
        )

    return pd.DataFrame(rows, index=pairs_df.index), details


def compute_single_pair_similarity(resume_text: str, job_desc: str, vectorizer: Any) -> float:
    """Compute TF-IDF cosine similarity for a single pair."""
    if not _safe_str(resume_text) or not _safe_str(job_desc):
        return float("nan")
    r_vec = vectorizer.transform([str(resume_text)])
    j_vec = vectorizer.transform([str(job_desc)])
    return round(float(linear_kernel(r_vec, j_vec)[0, 0]), 4)


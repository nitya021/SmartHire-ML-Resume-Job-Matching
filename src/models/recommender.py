"""Reusable TF-IDF + cosine-similarity job recommender for SmartHire.

Uses only the processed datasets defined in ``src.config`` and keeps Naukri
(India) and LinkedIn (predominantly US) postings explicitly distinguishable
via the ``source`` column. Missing or blank descriptions are safely excluded
prior to vectorization without fabricating text.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.config import (
    COMMON_JOB_COLUMNS,
    PROCESSED_LINKEDIN_PATH,
    PROCESSED_NAUKRI_PATH,
    PROCESSED_RESUMES_PATH,
)

# Fast, backtracking-free token pattern preserving C++, C#, .NET and alphanumeric tokens
TOKEN_PATTERN: str = r"(?i)(?:c\+\+|c#|\.net|[a-z][a-z0-9+#]*)"

VALID_SOURCES: tuple[str, ...] = ("naukri", "linkedin")
SOURCE_DISPLAY_NAMES: dict[str, str] = {
    "naukri": "Naukri (India)",
    "linkedin": "LinkedIn (US)",
}

RECOMMENDATION_COLUMNS: list[str] = [
    "source",
    "title",
    "company",
    "location",
    "experience",
    "skills",
    "similarity_score",
]

# Transparent, auditable regex keyword proxy for automated title-alignment checks.
# Word boundaries prevent short terms like "hr", "qa", "ui", "ux" from matching inside words.
# IMPORTANT: These are NOT human-judged ground-truth relevance labels.
CATEGORY_TITLE_PATTERNS: dict[str, re.Pattern[str]] = {
    "Advocate": re.compile(r"\b(?:advocate|lawyer|legal|attorney|counsel|litigation|paralegal)\b", re.I),
    "Arts": re.compile(r"\b(?:art|artist|designer|design|creative|graphic|illustrator|music|fashion)\b", re.I),
    "Automation Testing": re.compile(r"\b(?:automation|qa|quality assurance|selenium|sdet|test engineer|tester)\b", re.I),
    "Blockchain": re.compile(r"\b(?:blockchain|web3|solidity|crypto|smart contract|ethereum)\b", re.I),
    "Business Analyst": re.compile(r"\b(?:business analyst|business analysis|systems analyst|functional analyst|bi analyst)\b", re.I),
    "Civil Engineer": re.compile(r"\b(?:civil|structural|construction engineer|site engineer|surveyor)\b", re.I),
    "Data Science": re.compile(r"\b(?:data scien\w*|machine learning|ml engineer|ai engineer|deep learning|nlp|data analyst|analytics)\b", re.I),
    "Database": re.compile(r"\b(?:database|dba|sql|oracle|mysql|postgres\w*|mongodb|data engineer)\b", re.I),
    "DevOps Engineer": re.compile(r"\b(?:devops|site reliability|sre|platform engineer|cloud engineer|kubernetes|aws|azure|infrastructure)\b", re.I),
    "DotNet Developer": re.compile(r"(?:\.net|\bdotnet\b|\basp\.net\b|\bc#|csharp|vb\.net)", re.I),
    "ETL Developer": re.compile(r"\b(?:etl|informatica|talend|datastage|data warehouse|ssis|data engineer)\b", re.I),
    "Electrical Engineering": re.compile(r"\b(?:electrical|electronics|power engineer|plc|scada|substation|embedded)\b", re.I),
    "HR": re.compile(r"\b(?:hr|human resource\w*|recruiter|talent acquisition|people operations|hris|payroll)\b", re.I),
    "Hadoop": re.compile(r"\b(?:hadoop|big data|spark|hive|kafka|scala|data engineer)\b", re.I),
    "Health and fitness": re.compile(r"\b(?:fitness|trainer|gym|wellness|nutrition\w*|coach|physiotherap\w*|health)\b", re.I),
    "Java Developer": re.compile(r"\b(?:java|j2ee|spring|backend|software engineer|software developer)\b", re.I),
    "Mechanical Engineer": re.compile(r"\b(?:mechanical|hvac|cad|solidworks|manufacturing engineer|maintenance engineer|automotive)\b", re.I),
    "Network Security Engineer": re.compile(r"\b(?:network|security|cybersecurity|firewall|infosec|soc analyst|penetration)\b", re.I),
    "Operations Manager": re.compile(r"\b(?:operations manager|operations lead|ops manager|operations director|plant manager|supply chain)\b", re.I),
    "PMO": re.compile(r"\b(?:pmo|project management|project manager|program manager|scrum master|delivery manager)\b", re.I),
    "Python Developer": re.compile(r"\b(?:python|django|flask|fastapi|backend|software engineer|software developer)\b", re.I),
    "SAP Developer": re.compile(r"\b(?:sap|abap|hana|fico|mm consultant|sd consultant)\b", re.I),
    "Sales": re.compile(r"\b(?:sales|business development|account executive|account manager|bde|bdm)\b", re.I),
    "Testing": re.compile(r"\b(?:test|tester|testing|qa|quality assurance|qc|sdet|manual test\w*)\b", re.I),
    "Web Designing": re.compile(r"\b(?:web design\w*|ui|ux|front[- ]?end|html|css|web developer)\b", re.I),
}


def build_recommender_vectorizer(
    *,
    ngram_range: tuple[int, int] = (1, 1),
    min_df: int = 2,
    max_df: float = 0.90,
    max_features: int | None = 100_000,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """Create a TF-IDF vectorizer configured for scalable resume-to-job matching.

    Defaults to unigrams + float32 to avoid multi-million-bigram dictionary memory
    spikes across ~141K long job descriptions while preserving technical tokens
    (C++, C#, .NET) and sublinear term-frequency scaling.
    """
    return TfidfVectorizer(
        stop_words="english",
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
        dtype=np.float32,
        token_pattern=TOKEN_PATTERN,
    )


def load_resumes(path: Path = PROCESSED_RESUMES_PATH) -> pd.DataFrame:
    """Load processed deduplicated resumes."""
    df = pd.read_csv(path)
    required = {"Category", "Resume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Resume dataset missing required columns: {sorted(missing)}")
    return df


def load_job_corpus(
    naukri_path: Path = PROCESSED_NAUKRI_PATH,
    linkedin_path: Path = PROCESSED_LINKEDIN_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load both processed job datasets, tag market source, and drop missing descriptions.

    Returns ``(corpus_df, load_stats)``. No missing text is fabricated.
    """
    frames: list[pd.DataFrame] = []
    source_stats: dict[str, dict[str, int]] = {}

    for source_key, path in (("naukri", naukri_path), ("linkedin", linkedin_path)):
        df = pd.read_csv(path)
        missing_cols = set(COMMON_JOB_COLUMNS) - set(df.columns)
        if missing_cols:
            raise ValueError(f"{source_key} dataset missing columns: {sorted(missing_cols)}")

        rows_loaded = int(len(df))
        desc_valid_mask = df["description"].notna() & (df["description"].astype(str).str.strip() != "")
        rows_dropped = int((~desc_valid_mask).sum())

        clean_part = df.loc[desc_valid_mask, COMMON_JOB_COLUMNS].copy()
        clean_part.insert(0, "source", source_key)
        clean_part["source_label"] = SOURCE_DISPLAY_NAMES[source_key]
        frames.append(clean_part)

        source_stats[source_key] = {
            "rows_loaded": rows_loaded,
            "missing_or_blank_descriptions_excluded": rows_dropped,
            "rows_retained": int(len(clean_part)),
        }

    corpus = pd.concat(frames, axis=0, ignore_index=True)
    load_stats: dict[str, Any] = {
        "by_source": source_stats,
        "total_loaded": sum(v["rows_loaded"] for v in source_stats.values()),
        "total_excluded_missing_desc": sum(v["missing_or_blank_descriptions_excluded"] for v in source_stats.values()),
        "total_retained": int(len(corpus)),
    }
    return corpus, load_stats


@dataclass
class JobRecommender:
    """Content-based TF-IDF + cosine-similarity job recommender."""

    vectorizer: TfidfVectorizer | None = None
    _jobs_df: pd.DataFrame | None = None
    _job_matrix: Any = None
    _source_indices: dict[str, np.ndarray] | None = None
    _source_matrices: dict[str, Any] | None = None

    def fit(self, jobs_df: pd.DataFrame, text_column: str = "description") -> "JobRecommender":
        """Fit TF-IDF on valid job descriptions and cache sparse matrix & market indices."""
        if text_column not in jobs_df.columns:
            raise ValueError(f"Column '{text_column}' not found in jobs_df")
        if "source" not in jobs_df.columns:
            raise ValueError("Column 'source' is required to keep job markets distinguishable")

        valid_mask = jobs_df[text_column].notna() & (jobs_df[text_column].astype(str).str.strip() != "")
        df_valid = jobs_df.loc[valid_mask].reset_index(drop=True).copy()

        if self.vectorizer is None:
            self.vectorizer = build_recommender_vectorizer()

        self._job_matrix = self.vectorizer.fit_transform(df_valid[text_column].astype(str))
        self._jobs_df = df_valid
        self._source_indices = {
            src: np.flatnonzero(df_valid["source"].to_numpy() == src)
            for src in sorted(df_valid["source"].unique().tolist())
        }
        # Pre-slice per-market CSR matrices once so repeated market queries avoid copying
        self._source_matrices = {
            src: self._job_matrix[idxs] for src, idxs in self._source_indices.items()
        }
        return self

    def _ensure_fitted(self) -> None:
        if (
            self._jobs_df is None
            or self._job_matrix is None
            or self.vectorizer is None
            or self._source_indices is None
            or self._source_matrices is None
        ):
            raise RuntimeError("JobRecommender must be fitted before generating recommendations.")

    @property
    def vocabulary_size(self) -> int:
        self._ensure_fitted()
        return len(self.vectorizer.vocabulary_)

    @property
    def job_count(self) -> int:
        self._ensure_fitted()
        return int(len(self._jobs_df))

    def score_all(self, resume_text: str | None) -> np.ndarray:
        """Return cosine similarity scores against all indexed jobs."""
        self._ensure_fitted()
        if resume_text is None or not str(resume_text).strip():
            return np.zeros(self.job_count, dtype=np.float64)
        query_vec = self.vectorizer.transform([str(resume_text)])
        # TF-IDF vectors are L2-normalized, so linear_kernel == exact cosine similarity
        return linear_kernel(query_vec, self._job_matrix).ravel()

    def recommend(
        self,
        resume_text: str | None,
        *,
        top_n: int = 10,
        source: str | None = None,
        include_index: bool = False,
    ) -> pd.DataFrame:
        """Return Top-N matching jobs for a single resume.

        Parameters
        ----------
        resume_text:
            Raw or cleaned resume text. Empty/missing text returns an empty DataFrame.
        top_n:
            Maximum number of recommendations to return.
        source:
            Optional market filter: ``"naukri"``, ``"linkedin"``, or ``None`` for all markets.
        include_index:
            If True, includes the internal corpus row index as ``corpus_idx`` for explainability.
        """
        self._ensure_fitted()
        out_cols = (["corpus_idx"] if include_index else []) + RECOMMENDATION_COLUMNS

        if top_n <= 0:
            return pd.DataFrame(columns=out_cols)
        if resume_text is None or not str(resume_text).strip():
            return pd.DataFrame(columns=out_cols)

        if source is not None:
            src_key = source.strip().lower()
            if src_key not in self._source_indices:
                raise ValueError(
                    f"Unknown source '{source}'. Expected one of {sorted(self._source_indices.keys())}."
                )
            candidate_idx = self._source_indices[src_key]
            query_vec = self.vectorizer.transform([str(resume_text)])
            scores = linear_kernel(query_vec, self._source_matrices[src_key]).ravel()
        else:
            candidate_idx = np.arange(self.job_count)
            scores = self.score_all(resume_text)

        k = min(top_n, len(scores))
        if k == 0:
            return pd.DataFrame(columns=out_cols)

        if k < len(scores):
            part = np.argpartition(scores, -k)[-k:]
            top_local = part[np.argsort(scores[part])[::-1]]
        else:
            top_local = np.argsort(scores)[::-1]

        top_corpus_idx = candidate_idx[top_local]
        result = self._jobs_df.iloc[top_corpus_idx][
            ["source", "title", "company", "location", "experience", "skills"]
        ].copy()
        result["similarity_score"] = np.round(scores[top_local].astype(np.float64), 4)
        if include_index:
            result.insert(0, "corpus_idx", top_corpus_idx)
        return result.reset_index(drop=True)

    def recommend_by_market(self, resume_text: str | None, *, top_n: int = 5) -> dict[str, pd.DataFrame]:
        """Return separate Top-N recommendations for each market source."""
        self._ensure_fitted()
        return {
            src: self.recommend(resume_text, top_n=top_n, source=src)
            for src in VALID_SOURCES
            if src in self._source_indices
        }

    def explain_match(self, resume_text: str, corpus_idx: int, *, top_terms: int = 8) -> list[tuple[str, float]]:
        """Return the top overlapping TF-IDF terms contributing to a resume-job match."""
        self._ensure_fitted()
        if not resume_text or not str(resume_text).strip():
            return []
        q_vec = self.vectorizer.transform([str(resume_text)])
        j_vec = self._job_matrix[corpus_idx]
        contrib = q_vec.multiply(j_vec)
        if contrib.nnz == 0:
            return []
        feature_names = self.vectorizer.get_feature_names_out()
        order = np.argsort(contrib.data)[::-1][:top_terms]
        return [(str(feature_names[contrib.indices[i]]), round(float(contrib.data[i]), 4)) for i in order]


def _title_matches_pattern(title: Any, pattern: re.Pattern[str]) -> bool:
    if pd.isna(title):
        return False
    return bool(pattern.search(str(title)))


def compute_title_proxy_precision_at_k(
    recommender: JobRecommender,
    resumes_df: pd.DataFrame,
    *,
    k_values: tuple[int, ...] = (5, 10),
    source: str | None = None,
    patterns_map: dict[str, re.Pattern[str]] = CATEGORY_TITLE_PATTERNS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute **proxy** Precision@K using word-boundary category-to-title keyword matching.

    Vectorizes all resume texts in one batch and uses cached per-market sparse
    matrices for fast, exact cosine-similarity evaluation.

    IMPORTANT LIMITATION: This is NOT ground-truth human relevance evaluation.
    True relevance labels do not exist in the raw/processed datasets; this metric
    only measures lexical alignment between the resume's category keywords and
    recommended job titles.
    """
    recommender._ensure_fitted()
    max_k = max(k_values)

    if source is not None:
        src_key = source.strip().lower()
        if src_key not in recommender._source_matrices:
            raise ValueError(
                f"Unknown source '{source}'. Expected one of {sorted(recommender._source_matrices.keys())}."
            )
        target_matrix = recommender._source_matrices[src_key]
        candidate_idx = recommender._source_indices[src_key]
    else:
        src_key = None
        target_matrix = recommender._job_matrix
        candidate_idx = np.arange(recommender.job_count)

    titles = recommender._jobs_df["title"].to_numpy()
    valid_rows = [
        (int(idx), str(row["Category"]), str(row["Resume"]))
        for idx, row in resumes_df.iterrows()
        if str(row["Category"]) in patterns_map and pd.notna(row["Resume"]) and str(row["Resume"]).strip()
    ]
    if not valid_rows:
        return pd.DataFrame(), pd.DataFrame()

    # Single batched TF-IDF transform + single sparse matrix product
    query_matrix = recommender.vectorizer.transform([r[2] for r in valid_rows])
    k_eff_global = min(max_k, target_matrix.shape[0])
    sim_matrix = linear_kernel(query_matrix, target_matrix)

    per_resume_rows: list[dict[str, Any]] = []
    for row_pos, (orig_idx, category, _) in enumerate(valid_rows):
        pattern = patterns_map[category]
        scores = sim_matrix[row_pos]
        if k_eff_global < len(scores):
            part = np.argpartition(scores, -k_eff_global)[-k_eff_global:]
            top_local = part[np.argsort(scores[part])[::-1]]
        else:
            top_local = np.argsort(scores)[::-1]

        top_corpus_idx = candidate_idx[top_local]
        top_scores = np.round(scores[top_local].astype(np.float64), 4)
        hits = np.array([_title_matches_pattern(titles[ci], pattern) for ci in top_corpus_idx], dtype=np.float64)

        entry: dict[str, Any] = {
            "resume_idx": orig_idx,
            "category": category,
            "source": src_key or "combined",
            "top1_similarity": float(top_scores[0]),
            "mean_top_k_similarity": float(top_scores.mean()),
            "top5_corpus_indices": top_corpus_idx[:5].tolist(),
        }
        for k in k_values:
            k_eff = min(k, len(hits))
            entry[f"proxy_p@{k}"] = float(hits[:k_eff].mean())
        per_resume_rows.append(entry)

    per_resume_df = pd.DataFrame(per_resume_rows)
    agg_spec: dict[str, tuple[str, str]] = {
        "n_resumes": ("resume_idx", "count"),
        "mean_top1_sim": ("top1_similarity", "mean"),
    }
    for k in k_values:
        agg_spec[f"mean_proxy_p@{k}"] = (f"proxy_p@{k}", "mean")

    by_category = (
        per_resume_df.groupby("category", as_index=False)
        .agg(**agg_spec)
        .sort_values(by=f"mean_proxy_p@{k_values[0]}", ascending=False)
        .reset_index(drop=True)
    )
    return per_resume_df, by_category


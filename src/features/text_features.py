"""Reusable text vectorization and transparent lexicon-based skill-gap utilities.

IMPORTANT: Skill extraction uses deterministic, auditable keyword/regex matching
against ``SKILL_LEXICON``. Extracted skills are *lexical mentions found in text*,
NOT verified candidate competencies or certified employer requirements.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Any, Iterable

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Consistent with src/models/recommender.py (preserves C++, C#, .NET without backtracking)
TOKEN_PATTERN: str = r"(?i)(?:c\+\+|c#|\.net|[a-z][a-z0-9+#]*)"

# Curated, auditable skill lexicon spanning tech, data, cloud, QA, engineering, and business roles.
# Ambiguous single-letter skills ("c", "r") are omitted to prevent false-positive substring matches.
SKILL_LEXICON: dict[str, tuple[str, ...]] = {
    # Programming & Web
    "python": (r"\bpython\b",),
    "java": (r"\bjava\b",),
    "javascript": (r"\bjavascript\b", r"\bjs\b"),
    "typescript": (r"\btypescript\b",),
    "c++": (r"(?<!\w)c\+\+(?!\w)",),
    "c#": (r"(?<!\w)c#(?!\w)",),
    ".net": (r"(?<!\w)\.net\b", r"\bdotnet\b"),
    "asp.net": (r"\basp\.net\b",),
    "php": (r"\bphp\b",),
    "ruby": (r"\bruby\b",),
    "scala": (r"\bscala\b",),
    "go": (r"\bgolang\b",),
    "html": (r"\bhtml5?\b",),
    "css": (r"\bcss3?\b",),
    "react": (r"\breact(?:\.js|js)?\b",),
    "angular": (r"\bangular(?:js)?\b",),
    "node.js": (r"\bnode(?:\.js|js)?\b",),
    "django": (r"\bdjango\b",),
    "flask": (r"\bflask\b",),
    "fastapi": (r"\bfastapi\b",),
    "spring": (r"\bspring(?:\s+boot)?\b",),
    "hibernate": (r"\bhibernate\b",),
    "rest api": (r"\brest(?:ful)?\s+apis?\b", r"\brest\b"),
    "microservices": (r"\bmicroservices?\b",),
    "graphql": (r"\bgraphql\b",),
    # Data, Analytics & ML
    "sql": (r"\bsql\b",),
    "pl/sql": (r"\bpl/sql\b",),
    "mysql": (r"\bmysql\b",),
    "postgresql": (r"\bpostgres(?:ql)?\b",),
    "oracle": (r"\boracle\b",),
    "sql server": (r"\bsql\s+server\b", r"\bmssql\b"),
    "mongodb": (r"\bmongodb\b",),
    "nosql": (r"\bnosql\b",),
    "redis": (r"\bredis\b",),
    "pandas": (r"\bpandas\b",),
    "numpy": (r"\bnumpy\b",),
    "scikit-learn": (r"\bscikit-learn\b", r"\bsklearn\b"),
    "tensorflow": (r"\btensorflow\b",),
    "pytorch": (r"\bpytorch\b",),
    "keras": (r"\bkeras\b",),
    "machine learning": (r"\bmachine\s+learning\b",),
    "deep learning": (r"\bdeep\s+learning\b",),
    "nlp": (r"\bnlp\b", r"\bnatural\s+language\s+processing\b"),
    "data science": (r"\bdata\s+science\b",),
    "data analysis": (r"\bdata\s+analysis\b", r"\bdata\s+analytics\b"),
    "statistics": (r"\bstatistics\b", r"\bstatistical\b"),
    "tableau": (r"\btableau\b",),
    "power bi": (r"\bpower\s+bi\b",),
    "excel": (r"\b(?:ms\s+)?excel\b",),
    "hadoop": (r"\bhadoop\b",),
    "spark": (r"\b(?:apache\s+)?spark\b", r"\bpyspark\b"),
    "hive": (r"\bhive\b",),
    "kafka": (r"\bkafka\b",),
    "etl": (r"\betl\b",),
    "informatica": (r"\binformatica\b",),
    "data warehouse": (r"\bdata\s+warehous(?:e|ing)\b",),
    "sas": (r"\bsas\b",),
    "sap": (r"\bsap\b",),
    # Cloud, DevOps & Infrastructure
    "aws": (r"\baws\b", r"\bamazon\s+web\s+services\b"),
    "azure": (r"\bazure\b",),
    "gcp": (r"\bgcp\b", r"\bgoogle\s+cloud\b"),
    "docker": (r"\bdocker\b",),
    "kubernetes": (r"\bkubernetes\b", r"\bk8s\b"),
    "terraform": (r"\bterraform\b",),
    "ansible": (r"\bansible\b",),
    "jenkins": (r"\bjenkins\b",),
    "ci/cd": (r"\bci/cd\b", r"\bcontinuous\s+integration\b"),
    "git": (r"\bgit\b", r"\bgithub\b", r"\bgitlab\b"),
    "linux": (r"\blinux\b", r"\bunix\b"),
    "devops": (r"\bdevops\b",),
    "networking": (r"\bnetworking\b", r"\btcp/ip\b", r"\bfirewalls?\b"),
    "cybersecurity": (r"\bcybersecurity\b", r"\binformation\s+security\b", r"\bnetwork\s+security\b"),
    # Testing & QA
    "selenium": (r"\bselenium\b",),
    "junit": (r"\bjunit\b",),
    "testng": (r"\btestng\b",),
    "automation testing": (r"\bautomation\s+testing\b", r"\btest\s+automation\b"),
    "manual testing": (r"\bmanual\s+testing\b",),
    "quality assurance": (r"\bquality\s+assurance\b",),
    # Engineering & Design
    "autocad": (r"\bautocad\b",),
    "solidworks": (r"\bsolidworks\b",),
    "catia": (r"\bcatia\b",),
    "matlab": (r"\bmatlab\b",),
    "plc": (r"\bplc\b",),
    "scada": (r"\bscada\b",),
    "hvac": (r"\bhvac\b",),
    "photoshop": (r"\bphotoshop\b",),
    "ui/ux": (r"\bui/ux\b", r"\buser\s+experience\b", r"\buser\s+interface\b"),
    # Business, HR, Sales, Finance & Operations
    "agile": (r"\bagile\b",),
    "scrum": (r"\bscrum\b",),
    "jira": (r"\bjira\b",),
    "project management": (r"\bproject\s+management\b",),
    "stakeholder management": (r"\bstakeholder\s+management\b",),
    "budgeting": (r"\bbudget(?:ing|s)?\b",),
    "supply chain": (r"\bsupply\s+chain\b",),
    "recruitment": (r"\brecruitment\b", r"\brecruiting\b", r"\btalent\s+acquisition\b"),
    "onboarding": (r"\bonboarding\b",),
    "payroll": (r"\bpayroll\b",),
    "employee relations": (r"\bemployee\s+relations\b",),
    "hris": (r"\bhris\b",),
    "sales": (r"\bsales\b",),
    "crm": (r"\bcrm\b",),
    "salesforce": (r"\bsalesforce\b",),
    "business development": (r"\bbusiness\s+development\b",),
    "negotiation": (r"\bnegotiation\b",),
    "customer service": (r"\bcustomer\s+service\b",),
    "communication": (r"\bcommunication\b",),
    "leadership": (r"\bleadership\b",),
    "compliance": (r"\bcompliance\b",),
    "accounting": (r"\baccounting\b",),
    "financial analysis": (r"\bfinancial\s+analysis\b", r"\bfinancial\s+reporting\b"),
    "healthcare": (r"\bhealthcare\b", r"\bclinical\b", r"\bpatient\s+care\b"),
    "legal": (r"\blegal\b", r"\blitigation\b", r"\bcontracts?\b"),
    "marketing": (r"\bmarketing\b", r"\bseo\b"),
}

# Pre-compile regex patterns once for speed
COMPILED_SKILL_PATTERNS: dict[str, re.Pattern[str]] = {
    skill: re.compile("(?:" + "|".join(patterns) + ")", re.IGNORECASE)
    for skill, patterns in SKILL_LEXICON.items()
}


def build_tfidf_vectorizer(
    *,
    ngram_range: tuple[int, int] = (1, 1),
    min_df: int = 5,
    max_df: float = 0.85,
    max_features: int = 25_000,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """Create a TF-IDF vectorizer suited for clustering and NMF topic modeling."""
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


def build_count_vectorizer(
    *,
    ngram_range: tuple[int, int] = (1, 1),
    min_df: int = 5,
    max_df: float = 0.85,
    max_features: int = 15_000,
) -> CountVectorizer:
    """Create a raw-count vectorizer suited for LDA topic modeling."""
    return CountVectorizer(
        stop_words="english",
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        token_pattern=TOKEN_PATTERN,
    )


def extract_skills(
    text: Any,
    compiled_patterns: dict[str, re.Pattern[str]] = COMPILED_SKILL_PATTERNS,
) -> list[str]:
    """Extract sorted unique skills lexically mentioned in ``text``.

    Returns an empty list for missing/blank text. Extracted items are text
    mentions matched against ``SKILL_LEXICON``, not verified credentials.
    """
    if text is None:
        return []
    s = str(text)
    if not s.strip() or s.lower() == "nan":
        return []
    return sorted(skill for skill, pat in compiled_patterns.items() if pat.search(s))


def get_cluster_skill_frequencies(
    texts: Iterable[Any],
    *,
    top_k: int = 15,
    compiled_patterns: dict[str, re.Pattern[str]] = COMPILED_SKILL_PATTERNS,
) -> tuple[int, list[dict[str, Any]]]:
    """Compute document-frequency ranking of lexicon skills across a job cluster."""
    counts: Counter[str] = Counter()
    total_docs = 0
    for txt in texts:
        if txt is None:
            continue
        s = str(txt)
        if not s.strip() or s.lower() == "nan":
            continue
        total_docs += 1
        for skill in extract_skills(s, compiled_patterns=compiled_patterns):
            counts[skill] += 1

    if total_docs == 0:
        return 0, []

    ranked = [
        {
            "skill": skill,
            "job_count": int(cnt),
            "job_pct": round(100.0 * cnt / total_docs, 2),
        }
        for skill, cnt in counts.most_common(top_k)
    ]
    return total_docs, ranked


def analyze_skill_gap(
    resume_text: str,
    cluster_texts: Iterable[Any],
    *,
    top_k: int = 15,
    min_cluster_pct: float = 5.0,
) -> dict[str, Any]:
    """Compare skills mentioned in a resume against important skills in a target cluster.

    Does not fabricate or claim verification of skills; every skill is traceable
    to exact regex matches in ``SKILL_LEXICON``.
    """
    candidate_skills = set(extract_skills(resume_text))
    n_docs, ranked_cluster_skills = get_cluster_skill_frequencies(cluster_texts, top_k=top_k)

    target_skills = [item for item in ranked_cluster_skills if item["job_pct"] >= min_cluster_pct]
    matched = [item for item in target_skills if item["skill"] in candidate_skills]
    missing = [item for item in target_skills if item["skill"] not in candidate_skills]

    coverage_pct = round(100.0 * len(matched) / len(target_skills), 1) if target_skills else 0.0

    return {
        "cluster_job_count": n_docs,
        "candidate_skills_detected": sorted(candidate_skills),
        "target_top_skills_count": len(target_skills),
        "matched_skills": matched,
        "missing_skills": missing,
        "target_skill_coverage_pct": coverage_pct,
        "disclaimer": (
            "Lexical mentions matched via SKILL_LEXICON only; inferred skills are "
            "not verified competencies or formal certifications."
        ),
    }

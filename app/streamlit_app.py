"""SmartHire — Enterprise Recruitment & Career Guidance Platform (Streamlit UI).

Launch from the project root using the virtual environment:
    .venv\\Scripts\\python.exe -m streamlit run app/streamlit_app.py

Design principles:
- Classical ML & NLP only (no LLMs, generative AI, or live job-site scraping).
- Reuses existing SmartHire modules, trained models, and precomputed reports.
- Clean, restrained enterprise interface with persistent left-sidebar navigation.
- Handles missing artifacts, missing datasets, and invalid uploads safely.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
from pathlib import Path
import pickle
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
# Ensure project root is importable regardless of launch directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASSIFIER_MODEL_PATH,
    CLUSTERING_REPORT_JSON,
    EVALUATION_REPORT_JSON,
    FIGURES_DIR,
    PREPROCESSING_REPORT_JSON,
    PROCESSED_LINKEDIN_PATH,
    PROCESSED_NAUKRI_PATH,
    RECOMMENDER_REPORT_JSON,
    TFIDF_VECTORIZER_PATH,
)
from src.features.match_features import MATCH_FEATURE_COLUMNS, build_pair_features
from src.features.text_features import analyze_skill_gap, extract_skills
from src.models.fit_predictor import (
    DEFAULT_HEURISTIC_WEIGHTS,
    TransparentFitScorer,
)
from src.models.recommender import (
    CATEGORY_TITLE_PATTERNS,
    JobRecommender,
    SOURCE_DISPLAY_NAMES,
    load_job_corpus,
)
from src.parsing.resume_parser import ParseResult, safe_parse_resume_bytes

# ---------------------------------------------------------------------------
# Brand palette & navigation constants
# ---------------------------------------------------------------------------

DEFAULT_THEME = "Light"

BRAND_BLUE = "#168FC4"

THEMES: dict[str, dict[str, str]] = {
    "Light": {
        "sidebar_bg": "#FFFFFF",
        "sidebar_border": "#E1E6EB",
        "sidebar_active_bg": "#F7F9FB",
        "sidebar_active_border": "#E1E6EB",
        "sidebar_active_text": "#168FC4",
        "sidebar_hover_bg": "#F7F9FB",
        "sidebar_text": "#202A35",
        "sidebar_muted": "#687585",
        "sidebar_divider": "#E1E6EB",
        "sidebar_input_bg": "#F7F9FB",
        "sidebar_input_border": "#E1E6EB",
        "logo_bg": "#202A35",
        "logo_pad": "12px 16px",
        "logo_radius": "6px",
        "bg": "#FFFFFF",
        "surface": "#FFFFFF",
        "surface_alt": "#F7F9FB",
        "text": "#202A35",
        "text_heading": "#202A35",
        "text_muted": "#687585",
        "text_subtle": "#687585",
        "border": "#E1E6EB",
        "border_strong": "#CBD3DC",
        "accent": "#168FC4",
        "accent_hover": "#127AA8",
        "accent_text": "#168FC4",
        "accent_on": "#FFFFFF",
        "tag_bg": "#EEF7FC",
        "tag_border": "#C5E3F2",
        "tag_text": "#12729C",
        "table_header_bg": "#F7F9FB",
        "table_header_text": "#202A35",
        "table_hover_bg": "#F7F9FB",
        "bar_track": "#E1E6EB",
        "chart_bg": "#FFFFFF",
        "chart_primary": "#168FC4",
        "chart_secondary": "#168FC4",
        "chart_muted": "#9AA5B1",
        "chart_grid": "#E1E6EB",
        "chart_spine": "#CBD3DC",
        "chart_text": "#202A35",
        "chart_muted_text": "#687585",
        "color_scheme": "light",
    },
    "Dark": {
        "sidebar_bg": "#000000",
        "sidebar_border": "#303030",
        "sidebar_active_bg": "#1C1C1C",
        "sidebar_active_border": "#303030",
        "sidebar_active_text": "#FFFFFF",
        "sidebar_hover_bg": "#111111",
        "sidebar_text": "#FFFFFF",
        "sidebar_muted": "#B3B3B3",
        "sidebar_divider": "#303030",
        "sidebar_input_bg": "#111111",
        "sidebar_input_border": "#303030",
        "logo_bg": "transparent",
        "logo_pad": "0px",
        "logo_radius": "0px",
        "bg": "#000000",
        "surface": "#111111",
        "surface_alt": "#1C1C1C",
        "text": "#FFFFFF",
        "text_heading": "#FFFFFF",
        "text_muted": "#B3B3B3",
        "text_subtle": "#B3B3B3",
        "border": "#303030",
        "border_strong": "#444444",
        "accent": "#168FC4",
        "accent_hover": "#127AA8",
        "accent_text": "#168FC4",
        "accent_on": "#FFFFFF",
        "tag_bg": "#1C1C1C",
        "tag_border": "#303030",
        "tag_text": "#FFFFFF",
        "table_header_bg": "#1C1C1C",
        "table_header_text": "#FFFFFF",
        "table_hover_bg": "#1C1C1C",
        "bar_track": "#303030",
        "chart_bg": "#111111",
        "chart_primary": "#168FC4",
        "chart_secondary": "#168FC4",
        "chart_muted": "#555555",
        "chart_grid": "#303030",
        "chart_spine": "#444444",
        "chart_text": "#FFFFFF",
        "chart_muted_text": "#B3B3B3",
        "color_scheme": "dark",
    },
    "Moderate": {
        "sidebar_bg": "#C5CCD3",
        "sidebar_border": "#B4BEC7",
        "sidebar_active_bg": "#CFD5DB",
        "sidebar_active_border": "#B4BEC7",
        "sidebar_active_text": "#26313B",
        "sidebar_hover_bg": "#CFD5DB",
        "sidebar_text": "#26313B",
        "sidebar_muted": "#596571",
        "sidebar_divider": "#B4BEC7",
        "sidebar_input_bg": "#E7EAED",
        "sidebar_input_border": "#B4BEC7",
        "logo_bg": "#26313B",
        "logo_pad": "12px 16px",
        "logo_radius": "6px",
        "bg": "#D9DEE3",
        "surface": "#E7EAED",
        "surface_alt": "#CFD5DB",
        "text": "#26313B",
        "text_heading": "#26313B",
        "text_muted": "#596571",
        "text_subtle": "#596571",
        "border": "#B4BEC7",
        "border_strong": "#9AA6B2",
        "accent": "#168FC4",
        "accent_hover": "#127AA8",
        "accent_text": "#116E98",
        "accent_on": "#FFFFFF",
        "tag_bg": "#CFD5DB",
        "tag_border": "#B4BEC7",
        "tag_text": "#26313B",
        "table_header_bg": "#CFD5DB",
        "table_header_text": "#26313B",
        "table_hover_bg": "#D9DEE3",
        "bar_track": "#B4BEC7",
        "chart_bg": "#E7EAED",
        "chart_primary": "#168FC4",
        "chart_secondary": "#168FC4",
        "chart_muted": "#8A96A3",
        "chart_grid": "#CFD5DB",
        "chart_spine": "#9AA6B2",
        "chart_text": "#26313B",
        "chart_muted_text": "#596571",
        "color_scheme": "light",
    },
}

LOGO_PATH: Path = Path(__file__).resolve().parent / "assets" / "smarthire_logo.png"

NAV_ITEMS: tuple[str, ...] = (
    "Overview",
    "Resume Analysis",
    "Job Recommendations",
    "Skill Gap Analysis",
    "Candidate Fit",
    "Market Insights",
    "About",
)

MARKET_OPTIONS: dict[str, str | None] = {
    "Naukri (India)": "naukri",
    "LinkedIn (US)": "linkedin",
    "All Markets": None,
}

FEATURE_LABELS: dict[str, str] = {
    "skill_overlap": "Skill Overlap",
    "experience_match": "Experience Match",
    "education_match": "Education Match",
    "text_similarity": "Text Similarity",
}


# ---------------------------------------------------------------------------
# Reusable core helpers (preserved signatures for compatibility)
# ---------------------------------------------------------------------------


def format_display_value(value: Any, fallback: str = "Not specified") -> str:
    """Format missing values strictly for UI display without altering underlying data."""
    if value is None or pd.isna(value):
        return fallback
    text = str(value).strip()
    return fallback if not text or text.lower() == "nan" else text


def load_classifier_artifacts_safe(
    vec_path: Path = TFIDF_VECTORIZER_PATH,
    clf_path: Path = CLASSIFIER_MODEL_PATH,
) -> tuple[Any | None, Any | None, str | None]:
    """Load saved TF-IDF vectorizer and Logistic Regression classifier safely."""
    missing = [str(p.name) for p in (vec_path, clf_path) if not p.exists()]
    if missing:
        return (
            None,
            None,
            f"Classifier model artifact(s) not found: {', '.join(missing)}.",
        )
    try:
        with open(vec_path, "rb") as fh:
            vectorizer = pickle.load(fh)
        with open(clf_path, "rb") as fh:
            classifier = pickle.load(fh)
        return vectorizer, classifier, None
    except Exception as exc:
        return None, None, f"Unable to load classifier artifacts: {exc}"

def ensure_job_datasets() -> tuple[Path, Path]:
    """Download processed job datasets from the public Hugging Face repository."""
    repo_id = "nitya021/smarthire-job-data"

    naukri_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename="jobs_naukri_clean.csv",
        )
    )

    linkedin_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename="jobs_linkedin_clean.csv",
        )
    )

    return naukri_path, linkedin_path
def load_recommender_engine_safe(
) -> tuple[JobRecommender | None, dict[str, Any] | None, str | None]:
    """Download processed job datasets and initialize the recommender safely."""
    try:
        naukri_path, linkedin_path = ensure_job_datasets()

        corpus, load_stats = load_job_corpus(
            naukri_path,
            linkedin_path,
        )
        engine = JobRecommender().fit(corpus, text_column="description")

        return engine, load_stats, None

    except Exception as exc:
        return None, None, f"Unable to initialize job recommender: {exc}"


def load_clustering_insights_safe(
    report_path: Path = CLUSTERING_REPORT_JSON,
) -> tuple[dict[str, Any] | None, str | None]:
    """Load precomputed clustering and topic-modeling results (no re-clustering)."""
    if not report_path.exists():
        return None, f"Precomputed insights file not found: {report_path.name}."
    try:
        return json.loads(report_path.read_text(encoding="utf-8")), None
    except Exception as exc:
        return None, f"Unable to read clustering insights: {exc}"


def _load_json_safe(path: Path) -> dict[str, Any]:
    """Read a JSON report file safely, returning an empty dict if unavailable."""
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_logo_data_uri(path: Path = LOGO_PATH) -> str | None:
    """Return a base64 PNG data URI for the standalone sidebar logo, or None if missing."""
    if not path.exists():
        return None
    try:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    except Exception:
        return None


def predict_resume_category(
    resume_text: str,
    vectorizer: Any,
    classifier: Any,
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Predict resume category using the saved model; expose probabilities only if supported."""
    if not resume_text or not resume_text.strip():
        raise ValueError("Cannot classify empty resume text.")

    features = vectorizer.transform([resume_text])
    predicted = str(classifier.predict(features)[0])

    result: dict[str, Any] = {
        "predicted_category": predicted,
        "has_probabilities": False,
        "top_probabilities": [],
    }
    if hasattr(classifier, "predict_proba") and hasattr(classifier, "classes_"):
        probs = np.asarray(classifier.predict_proba(features)[0], dtype=float)
        classes = [str(c) for c in classifier.classes_]
        order = np.argsort(probs)[::-1][:top_k]
        result["has_probabilities"] = True
        result["top_probabilities"] = [
            {"category": classes[i], "confidence": round(float(probs[i]), 4)}
            for i in order
        ]
    return result


def get_target_role_job_texts(
    engine: JobRecommender,
    target_role: str,
    *,
    source: str | None = None,
    max_jobs: int = 1000,
) -> list[str]:
    """Select job descriptions matching a target role pattern inside the chosen market."""
    df = engine._jobs_df
    if source is not None and source in engine._source_indices:
        df = df.iloc[engine._source_indices[source]]

    pattern = CATEGORY_TITLE_PATTERNS.get(target_role)
    if pattern is not None:
        mask = df["title"].fillna("").astype(str).str.contains(pattern, regex=True)
        matched = df.loc[mask, "description"].dropna().astype(str)
    else:
        matched = pd.Series(dtype=str)

    if len(matched) == 0:
        return []
    if len(matched) > max_jobs:
        matched = matched.sample(n=max_jobs, random_state=42)
    return matched.tolist()


def compute_heuristic_fit_table(
    resume_text: str,
    recs_df: pd.DataFrame,
    engine: JobRecommender,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Compute transparent heuristic fit scores and contributions for recommended jobs."""
    if len(recs_df) == 0:
        return pd.DataFrame(), []

    pair_rows: list[dict[str, Any]] = []
    for _, rec in recs_df.iterrows():
        j_row = engine._jobs_df.iloc[int(rec["corpus_idx"])]
        pair_rows.append(
            {
                "resume_text": resume_text,
                "source": str(j_row["source"]),
                "title": format_display_value(j_row["title"]),
                "company": format_display_value(j_row["company"]),
                "location": format_display_value(j_row["location"]),
                "experience": j_row["experience"],
                "skills": j_row["skills"],
                "description": str(j_row["description"]),
            }
        )
    pairs_df = pd.DataFrame(pair_rows)
    feats_df, details = build_pair_features(pairs_df, engine.vectorizer)
    scorer = TransparentFitScorer(weights=DEFAULT_HEURISTIC_WEIGHTS)
    scored_df = scorer.score_dataframe(feats_df)

    combined = pd.concat(
        [
            pairs_df[["source", "title", "company", "location"]],
            feats_df,
            scored_df,
        ],
        axis=1,
    )
    return combined, details


# ---------------------------------------------------------------------------
# Styling & HTML layout primitives
# ---------------------------------------------------------------------------


def _inject_enterprise_css(st_mod: Any, theme: dict[str, str]) -> None:
    """Apply centralized theme CSS across every page, widget, and table."""
    t = theme
    css = f"""
    <style>
        /* Centralized theme tokens */
        :root {{
            --sh-bg: {t["bg"]};
            --sh-surface: {t["surface"]};
            --sh-surface-alt: {t["surface_alt"]};
            --sh-text: {t["text"]};
            --sh-heading: {t["text_heading"]};
            --sh-muted: {t["text_muted"]};
            --sh-subtle: {t["text_subtle"]};
            --sh-border: {t["border"]};
            --sh-border-strong: {t["border_strong"]};
            --sh-accent: {t["accent"]};
            --sh-accent-hover: {t["accent_hover"]};
            --sh-accent-text: {t["accent_text"]};
            --sh-accent-on: {t["accent_on"]};
            --sh-bar-track: {t["bar_track"]};
            --sh-table-head-bg: {t["table_header_bg"]};
            --sh-table-head-text: {t["table_header_text"]};
            --sh-table-hover: {t["table_hover_bg"]};
            color-scheme: {t["color_scheme"]};
        }}

        /* Base typography and canvas */
        html, body, [class*="css"] {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                "Helvetica Neue", Arial, sans-serif;
            color: {t["text"]};
        }}
        .stApp, [data-testid="stAppViewContainer"] {{
            background-color: {t["bg"]};
            color: {t["text"]};
        }}
        a, a:visited {{
            color: {t["accent_text"]};
            text-decoration: none;
        }}
        a:hover {{
            color: {t["accent_hover"]};
            text-decoration: underline;
        }}
        .stMain p, .stMain li, .stMain label, .stMain span {{
            color: inherit;
        }}
        .stMain [data-testid="stMarkdownContainer"],
        .stMain [data-testid="stCaptionContainer"],
        .stMain [data-testid="stWidgetLabel"] label,
        .stMain [data-testid="stWidgetLabel"] p {{
            color: {t["text"]};
        }}
        .stMain [data-testid="stCaptionContainer"] p {{
            color: {t["text_muted"]};
        }}
        .stMain code {{
            background-color: {t["surface_alt"]};
            color: {t["accent_text"]};
            border: 1px solid {t["border"]};
            border-radius: 3px;
            padding: 0.08rem 0.3rem;
        }}

        /* Hide decorative rainbow stripe & default chrome; keep sidebar toggle */
        [data-testid="stDecoration"] {{
            display: none;
        }}
        #MainMenu, footer {{
            visibility: hidden;
        }}
        header[data-testid="stHeader"] {{
            background-color: {t["bg"]};
            border-bottom: 1px solid {t["border"]};
            height: 2.75rem;
        }}
        header[data-testid="stHeader"] button {{
            color: {t["text"]};
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            padding-left: 2.25rem;
            padding-right: 2.25rem;
            max-width: 1280px;
        }}

        /* Persistent left sidebar */
        [data-testid="stSidebar"] {{
            background-color: {t["sidebar_bg"]};
            border-right: 1px solid {t["sidebar_border"]};
        }}
        [data-testid="stSidebar"] > div:first-child {{
            padding-top: 1.15rem;
        }}
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stSidebar"] [data-testid="baseButton-headerNoPadding"] {{
            color: {t["sidebar_text"]};
        }}
        [data-testid="stSidebarCollapseButton"] button:hover {{
            color: {t["sidebar_text"]};
            background-color: {t["sidebar_hover_bg"]};
        }}
        .sh-brand {{
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 0.35rem 0 1.15rem 0;
            margin-bottom: 0.9rem;
            border-bottom: 1px solid {t["sidebar_divider"]};
        }}
        .sh-brand-logo-wrap {{
            display: flex;
            align-items: center;
            justify-content: center;
            background-color: {t["logo_bg"]};
            padding: {t["logo_pad"]};
            border-radius: {t["logo_radius"]};
        }}
        .sh-brand-logo {{
            display: block;
            height: 76px;
            width: auto;
            max-width: 100%;
            object-fit: contain;
            margin: 0 auto;
        }}
        .sh-nav-label {{
            font-size: 0.68rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {t["sidebar_muted"]};
            padding: 0 0.35rem;
            margin-bottom: 0.4rem;
        }}
        .sh-sidebar-divider {{
            border-top: 1px solid {t["sidebar_divider"]};
            margin: 1rem 0 0.85rem 0;
        }}

        /* Sidebar navigation buttons */
        [data-testid="stSidebar"] .stButton {{
            margin-bottom: 0.18rem;
        }}
        [data-testid="stSidebar"] .stButton > button {{
            border-radius: 3px;
            text-align: left;
            justify-content: flex-start;
            padding: 0.52rem 0.78rem;
            font-size: 0.875rem;
            font-weight: 500;
            box-shadow: none;
        }}
        [data-testid="stSidebar"] .stButton > button p {{
            color: inherit;
        }}
        [data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
            background-color: transparent;
            color: {t["sidebar_text"]};
            border: 1px solid transparent;
            border-left: 3px solid transparent;
        }}
        [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
            background-color: {t["sidebar_hover_bg"]};
            color: {t["sidebar_text"]};
            border-color: transparent;
            border-left: 3px solid {t["accent"]};
        }}
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background-color: {t["sidebar_active_bg"]};
            color: {t["sidebar_active_text"]};
            font-weight: 600;
            border: 1px solid {t["sidebar_active_border"]};
            border-left: 3px solid {t["accent"]};
        }}
        [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
            background-color: {t["sidebar_active_bg"]};
            color: {t["sidebar_active_text"]};
        }}

        /* Sidebar theme selectbox */
        [data-testid="stSidebar"] [data-baseweb="select"] > div {{
            background-color: {t["sidebar_input_bg"]};
            border: 1px solid {t["sidebar_input_border"]};
            border-radius: 3px;
            color: {t["sidebar_text"]};
        }}
        [data-testid="stSidebar"] [data-baseweb="select"] span,
        [data-testid="stSidebar"] [data-baseweb="select"] div,
        [data-testid="stSidebar"] [data-baseweb="select"] input {{
            color: {t["sidebar_text"]};
        }}
        [data-testid="stSidebar"] [data-baseweb="select"] svg {{
            fill: {t["sidebar_text"]};
        }}

        /* Sidebar active-resume summary */
        .sh-sidebar-footer {{
            margin-top: 1.15rem;
            padding: 0.75rem 0.85rem;
            background-color: {t["sidebar_active_bg"]};
            border: 1px solid {t["sidebar_divider"]};
            border-radius: 3px;
        }}
        .sh-sidebar-footer-title {{
            font-size: 0.68rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {t["sidebar_muted"]};
            margin-bottom: 0.3rem;
        }}
        .sh-sidebar-footer-name {{
            font-size: 0.82rem;
            font-weight: 600;
            color: {t["sidebar_text"]};
            word-break: break-word;
        }}
        .sh-sidebar-footer-meta {{
            font-size: 0.76rem;
            color: {t["sidebar_muted"]};
            margin-top: 0.15rem;
        }}

        /* Main-area rectangular buttons */
        .stMain .stButton > button,
        .stMain .stDownloadButton > button {{
            border-radius: 4px;
            font-size: 0.85rem;
            font-weight: 500;
            box-shadow: none;
            padding: 0.45rem 1rem;
        }}
        .stMain .stButton > button[kind="primary"] {{
            background-color: {t["accent"]};
            border: 1px solid {t["accent"]};
            color: {t["accent_on"]};
        }}
        .stMain .stButton > button[kind="primary"]:hover {{
            background-color: {t["accent_hover"]};
            border-color: {t["accent_hover"]};
            color: {t["accent_on"]};
        }}
        .stMain .stButton > button[kind="secondary"] {{
            background-color: {t["surface"]};
            border: 1px solid {t["border_strong"]};
            color: {t["text"]};
        }}
        .stMain .stButton > button[kind="secondary"]:hover {{
            background-color: {t["surface_alt"]};
            border-color: {t["accent"]};
            color: {t["accent_text"]};
        }}
        .stMain .stButton > button:disabled {{
            opacity: 0.5;
            color: {t["text_subtle"]};
            background-color: {t["surface_alt"]};
            border-color: {t["border"]};
        }}

        /* Input fields, selectboxes, popovers, radios, sliders */
        .stMain [data-baseweb="select"] > div,
        .stMain input,
        .stMain textarea {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border_strong"]} !important;
            border-radius: 3px !important;
            color: {t["text"]} !important;
        }}
        .stMain [data-baseweb="select"] span,
        .stMain [data-baseweb="select"] div {{
            color: {t["text"]};
        }}
        .stMain [data-baseweb="select"] svg {{
            fill: {t["text_muted"]};
        }}
        .stMain textarea:disabled {{
            color: {t["text"]} !important;
            -webkit-text-fill-color: {t["text"]} !important;
            opacity: 1 !important;
        }}
        [data-baseweb="popover"],
        [data-baseweb="popover"] > div,
        [role="listbox"] {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border_strong"]} !important;
            color: {t["text"]} !important;
        }}
        [role="option"] {{
            background-color: {t["surface"]} !important;
            color: {t["text"]} !important;
        }}
        [role="option"]:hover,
        [role="option"][aria-selected="true"] {{
            background-color: {t["table_hover_bg"]} !important;
            color: {t["accent_text"]} !important;
        }}
        .stMain [data-testid="stRadio"] label,
        .stMain [data-testid="stRadio"] label p,
        .stMain [data-testid="stSlider"] label,
        .stMain [data-testid="stSlider"] div {{
            color: {t["text"]};
        }}
        .stMain [data-baseweb="slider"] div[role="slider"] {{
            background-color: {t["accent"]};
        }}

        /* Alerts */
        .stMain [data-testid="stAlert"] {{
            background-color: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 3px;
            color: {t["text"]};
        }}
        .stMain [data-testid="stAlert"] p {{
            color: {t["text"]};
        }}

        /* Page headers */
        .sh-page-header {{
            padding-bottom: 0.9rem;
            margin-bottom: 1.25rem;
            border-bottom: 1px solid {t["border"]};
        }}
        .sh-page-title {{
            font-size: 1.5rem;
            font-weight: 600;
            color: {t["text_heading"]};
            margin: 0;
            line-height: 1.25;
            letter-spacing: -0.01em;
        }}
        .sh-page-subtitle {{
            font-size: 0.9rem;
            color: {t["text_muted"]};
            margin-top: 0.3rem;
            line-height: 1.45;
        }}
        .sh-section-heading {{
            font-size: 0.96rem;
            font-weight: 600;
            color: {t["text_heading"]};
            margin: 1.25rem 0 0.55rem 0;
            padding-bottom: 0.3rem;
            border-bottom: 1px solid {t["border"]};
        }}

        /* KPI cards */
        .sh-kpi {{
            background-color: {t["surface"]};
            border: 1px solid {t["border"]};
            border-top: 2px solid {t["accent"]};
            border-radius: 3px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            height: 100%;
        }}
        .sh-kpi-label {{
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {t["text_subtle"]};
            margin-bottom: 0.35rem;
        }}
        .sh-kpi-value {{
            font-size: 1.5rem;
            font-weight: 600;
            color: {t["accent_text"]};
            line-height: 1.2;
            font-variant-numeric: tabular-nums;
        }}
        .sh-kpi-value-sm {{
            font-size: 1.15rem;
            font-weight: 600;
            color: {t["text_heading"]};
            line-height: 1.3;
        }}
        .sh-kpi-note {{
            font-size: 0.76rem;
            color: {t["text_subtle"]};
            margin-top: 0.25rem;
            line-height: 1.35;
        }}

        /* Content panels & notices */
        .sh-card {{
            background-color: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 3px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.85rem;
        }}
        .sh-card-title {{
            font-size: 0.9rem;
            font-weight: 600;
            color: {t["text_heading"]};
            margin-bottom: 0.35rem;
        }}
        .sh-card-body {{
            font-size: 0.85rem;
            color: {t["text_muted"]};
            line-height: 1.5;
        }}
        .sh-muted-line {{
            font-size: 0.85rem;
            color: {t["text_muted"]};
            margin: 0.25rem 0 0.85rem 0;
            line-height: 1.45;
        }}
        .sh-empty-state {{
            background-color: {t["surface"]};
            border: 1px dashed {t["border_strong"]};
            border-radius: 3px;
            padding: 1.4rem 1.25rem;
            margin-bottom: 1rem;
        }}
        .sh-empty-title {{
            font-size: 0.95rem;
            font-weight: 600;
            color: {t["text_heading"]};
            margin-bottom: 0.25rem;
        }}
        .sh-empty-text {{
            font-size: 0.85rem;
            color: {t["text_muted"]};
        }}

        /* Rectangular skill chips */
        .sh-tag-list {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            margin-top: 0.4rem;
            margin-bottom: 0.6rem;
        }}
        .sh-tag {{
            display: inline-block;
            background-color: {t["surface_alt"]};
            border: 1px solid {t["border_strong"]};
            color: {t["text"]};
            font-size: 0.78rem;
            font-weight: 500;
            padding: 0.2rem 0.55rem;
            border-radius: 3px;
        }}
        .sh-tag-primary {{
            background-color: {t["tag_bg"]};
            border: 1px solid {t["tag_border"]};
            color: {t["tag_text"]};
        }}

        /* Key-value rows inside detail cards */
        .sh-meta-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.65rem 1.25rem;
            margin-bottom: 0.75rem;
        }}
        .sh-meta-label {{
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {t["text_subtle"]};
        }}
        .sh-meta-value {{
            font-size: 0.86rem;
            color: {t["text"]};
            margin-top: 0.1rem;
        }}

        /* Themed responsive enterprise tables */
        .sh-table-wrap {{
            width: 100%;
            overflow-x: auto;
            border: 1px solid {t["border"]};
            border-radius: 3px;
            background-color: {t["surface"]};
            margin-bottom: 0.85rem;
        }}
        .sh-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.84rem;
            color: {t["text"]};
            font-variant-numeric: tabular-nums;
        }}
        .sh-table thead th {{
            background-color: {t["table_header_bg"]};
            color: {t["table_header_text"]};
            font-weight: 600;
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            text-align: left;
            padding: 0.58rem 0.75rem;
            border-bottom: 1px solid {t["border_strong"]};
            white-space: nowrap;
        }}
        .sh-table tbody td {{
            padding: 0.52rem 0.75rem;
            border-bottom: 1px solid {t["border"]};
            color: {t["text"]};
            vertical-align: middle;
        }}
        .sh-table tbody tr:last-child td {{
            border-bottom: none;
        }}
        .sh-table tbody tr:hover td {{
            background-color: {t["table_hover_bg"]};
        }}
        .sh-bar-cell {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
            min-width: 115px;
        }}
        .sh-bar-track {{
            flex: 1;
            height: 6px;
            background-color: {t["bar_track"]};
            border-radius: 2px;
            overflow: hidden;
        }}
        .sh-bar-fill {{
            height: 100%;
            background-color: {t["accent"]};
            border-radius: 2px;
        }}
        .sh-bar-val {{
            font-size: 0.8rem;
            color: {t["text"]};
            min-width: 48px;
            text-align: right;
            white-space: nowrap;
        }}

        /* Tabs */
        [data-testid="stTabs"] [data-baseweb="tab-list"] {{
            border-bottom: 1px solid {t["border"]};
        }}
        [data-testid="stTabs"] button {{
            font-size: 0.86rem;
            font-weight: 500;
            color: {t["text_muted"]};
        }}
        [data-testid="stTabs"] button:hover {{
            color: {t["accent_text"]};
        }}
        [data-testid="stTabs"] button[aria-selected="true"] {{
            color: {t["accent_text"]};
            font-weight: 600;
        }}
        [data-baseweb="tab-highlight"] {{
            background-color: {t["accent"]};
        }}

        /* File uploader */
        [data-testid="stFileUploader"] section {{
            background-color: {t["surface"]};
            border: 1px dashed {t["border_strong"]};
            border-radius: 4px;
            padding: 1rem;
            color: {t["text"]};
        }}
        [data-testid="stFileUploader"] section small,
        [data-testid="stFileUploader"] section span {{
            color: {t["text_muted"]};
        }}
        [data-testid="stFileUploader"] section button {{
            background-color: {t["surface_alt"]};
            color: {t["text"]};
            border: 1px solid {t["border_strong"]};
            border-radius: 4px;
        }}
        [data-testid="stFileUploader"] section button:hover {{
            border-color: {t["accent"]};
            color: {t["accent_text"]};
        }}

        /* Static PNG figures framed for legibility across all themes */
        [data-testid="stImage"] img {{
            background-color: #FFFFFF;
            padding: 0.45rem;
            border: 1px solid {t["border"]};
            border-radius: 3px;
            box-sizing: border-box;
        }}
        [data-testid="stImage"] [data-testid="stCaptionContainer"] p {{
            color: {t["text_muted"]};
        }}

        /* Expanders */
        [data-testid="stExpander"] {{
            background-color: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 3px;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p {{
            color: {t["text_heading"]};
        }}
        [data-testid="stExpander"] summary svg {{
            fill: {t["text_muted"]};
        }}

        /* Responsive tweaks for smaller screens */
        @media (max-width: 900px) {{
            .block-container {{
                padding-left: 1rem;
                padding-right: 1rem;
                padding-top: 1rem;
            }}
            .sh-page-title {{
                font-size: 1.28rem;
            }}
            .sh-kpi-value {{
                font-size: 1.25rem;
            }}
            .sh-meta-grid {{
                grid-template-columns: 1fr;
            }}
        }}
    </style>
    """
    st_mod.markdown(css, unsafe_allow_html=True)


def _page_header(st_mod: Any, title: str, subtitle: str) -> None:
    st_mod.markdown(
        f'<div class="sh-page-header">'
        f'<h1 class="sh-page-title">{html.escape(title)}</h1>'
        f'<div class="sh-page-subtitle">{html.escape(subtitle)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _section_heading(st_mod: Any, text: str) -> None:
    st_mod.markdown(
        f'<div class="sh-section-heading">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def _kpi_card(
    st_mod: Any,
    label: str,
    value: str,
    note: str = "",
    *,
    compact_value: bool = False,
) -> None:
    val_cls = "sh-kpi-value-sm" if compact_value else "sh-kpi-value"
    note_html = f'<div class="sh-kpi-note">{html.escape(note)}</div>' if note else ""
    st_mod.markdown(
        f'<div class="sh-kpi">'
        f'<div class="sh-kpi-label">{html.escape(label)}</div>'
        f'<div class="{val_cls}">{html.escape(value)}</div>'
        f"{note_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def _empty_resume_prompt(st_mod: Any, message: str, key_suffix: str) -> None:
    st_mod.markdown(
        '<div class="sh-empty-state">'
        '<div class="sh-empty-title">No active resume loaded</div>'
        f'<div class="sh-empty-text">{html.escape(message)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    if st_mod.button("Go to Resume Analysis", type="primary", key=f"goto_resume_{key_suffix}"):
        st_mod.session_state["active_page"] = "Resume Analysis"
        st_mod.rerun()


def _tag_strip(items: list[str], *, primary: bool = False) -> str:
    cls = "sh-tag sh-tag-primary" if primary else "sh-tag"
    spans = "".join(f'<span class="{cls}">{html.escape(item)}</span>' for item in items)
    return f'<div class="sh-tag-list">{spans}</div>'


def _render_themed_table(
    st_mod: Any,
    df: pd.DataFrame,
    *,
    bar_cols: dict[str, tuple[float, str]] | None = None,
    fmt_cols: dict[str, str] | None = None,
) -> None:
    """Render a clean, responsive HTML table that dynamically follows the active theme."""
    bar_cols = bar_cols or {}
    fmt_cols = fmt_cols or {}
    headers = "".join(f"<th>{html.escape(str(col))}</th>" for col in df.columns)
    body_rows: list[str] = []
    for _, row in df.iterrows():
        cells: list[str] = []
        for col in df.columns:
            val = row[col]
            if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
                cells.append("<td>—</td>")
            elif col in bar_cols:
                max_val, fmt = bar_cols[col]
                num = float(val)
                pct = max(0.0, min(100.0, (num / max_val) * 100.0 if max_val else 0.0))
                txt = fmt.format(num)
                cells.append(
                    '<td><div class="sh-bar-cell">'
                    f'<div class="sh-bar-track"><div class="sh-bar-fill" style="width:{pct:.1f}%"></div></div>'
                    f'<span class="sh-bar-val">{html.escape(txt)}</span>'
                    "</div></td>"
                )
            elif col in fmt_cols:
                cells.append(f"<td>{html.escape(fmt_cols[col].format(val))}</td>")
            else:
                cells.append(f"<td>{html.escape(str(val))}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    st_mod.markdown(
        f'<div class="sh-table-wrap"><table class="sh-table">'
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Matplotlib charts (dynamically themed)
# ---------------------------------------------------------------------------


def _style_axes(ax: Any, theme: dict[str, str], *, xlabel: str = "") -> None:
    ax.set_facecolor(theme["chart_bg"])
    ax.figure.set_facecolor(theme["chart_bg"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(theme["chart_spine"])
    ax.spines["bottom"].set_color(theme["chart_spine"])
    ax.tick_params(axis="both", colors=theme["chart_text"], labelsize=8.5)
    ax.xaxis.grid(True, color=theme["chart_grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8.5, color=theme["chart_muted_text"], labelpad=6)


def _build_confidence_chart(top_probabilities: list[dict[str, Any]], theme: dict[str, str]) -> Any:
    ordered = list(reversed(top_probabilities))
    labels = [row["category"] for row in ordered]
    values = [row["confidence"] * 100.0 for row in ordered]
    colors = [theme["chart_muted"]] * (len(values) - 1) + [theme["chart_primary"]]

    fig, ax = plt.subplots(figsize=(5.6, 2.7), dpi=140)
    bars = ax.barh(labels, values, color=colors, height=0.58, zorder=3)
    _style_axes(ax, theme, xlabel="Model Probability (%)")
    max_val = max(values) if values else 1.0
    ax.set_xlim(0, max(max_val * 1.22, 12.0))
    for bar, val in zip(bars, values):
        ax.text(
            val + max_val * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=8,
            color=theme["chart_text"],
        )
    fig.tight_layout()
    return fig


def _build_skill_gap_chart(
    matched: list[dict[str, Any]],
    missing: list[dict[str, Any]],
    theme: dict[str, str],
) -> Any:
    rows = []
    for item in matched:
        rows.append({"skill": item["skill"], "pct": float(item["job_pct"]), "matched": True})
    for item in missing:
        rows.append({"skill": item["skill"], "pct": float(item["job_pct"]), "matched": False})
    rows.sort(key=lambda r: r["pct"], reverse=True)
    rows = list(reversed(rows[:15]))

    labels = [r["skill"] for r in rows]
    values = [r["pct"] for r in rows]
    colors = [theme["chart_primary"] if r["matched"] else theme["chart_muted"] for r in rows]

    fig_h = max(3.0, 0.31 * len(rows) + 0.9)
    fig, ax = plt.subplots(figsize=(7.6, fig_h), dpi=140)
    ax.barh(labels, values, color=colors, height=0.62, zorder=3)
    _style_axes(ax, theme, xlabel="Share of Analyzed Postings Mentioning Skill (%)")
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=theme["chart_primary"], label="Matched in Resume"),
        Patch(facecolor=theme["chart_muted"], label="Missing from Resume"),
    ]
    legend = ax.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor=theme["chart_bg"],
        edgecolor=theme["chart_spine"],
        fontsize=8,
    )
    for txt in legend.get_texts():
        txt.set_color(theme["chart_text"])
    fig.tight_layout()
    return fig


def _build_fit_contributions_chart(contrib_rows: list[dict[str, Any]], theme: dict[str, str]) -> Any:
    ordered = list(reversed(contrib_rows))
    labels = [r["Feature"] for r in ordered]
    values = [float(r["Contribution"]) for r in ordered]

    fig, ax = plt.subplots(figsize=(5.5, 2.55), dpi=140)
    bars = ax.barh(labels, values, color=theme["chart_secondary"], height=0.55, zorder=3)
    _style_axes(ax, theme, xlabel="Weighted Contribution to Heuristic Score")
    max_val = max(values) if values else 0.1
    ax.set_xlim(0, max(max_val * 1.28, 0.25))
    for bar, val in zip(bars, values):
        ax.text(
            val + max(max_val * 0.025, 0.005),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=8,
            color=theme["chart_text"],
        )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Page renderers
# ---------------------------------------------------------------------------


def _render_overview(
    st_mod: Any,
    *,
    clf_err: str | None,
    rec_stats: dict[str, Any] | None,
    rec_err: str | None,
    clus_data: dict[str, Any] | None,
    clus_err: str | None,
    eval_summary: dict[str, Any],
    preproc_summary: dict[str, Any],
) -> None:
    _page_header(
        st_mod,
        "Overview",
        "Resume categorization, job matching, skill-gap evaluation, and labor-market analysis.",
    )

    total_jobs = (
        rec_stats["total_retained"]
        if rec_stats
        else preproc_summary.get("naukri", {}).get("rows_after_dedup", 0)
        + preproc_summary.get("linkedin", {}).get("rows_after_dedup", 0)
    )
    naukri_jobs = (
        rec_stats["by_source"]["naukri"]["rows_retained"]
        if rec_stats
        else preproc_summary.get("naukri", {}).get("rows_after_dedup", 0)
    )
    linkedin_jobs = (
        rec_stats["by_source"]["linkedin"]["rows_retained"]
        if rec_stats
        else preproc_summary.get("linkedin", {}).get("rows_after_dedup", 0)
    )
    resume_count = preproc_summary.get("resumes", {}).get("rows_after_dedup")
    clf_metrics = eval_summary.get("resume_classifier", {}).get("metrics", {})
    clf_acc = clf_metrics.get("accuracy")
    clf_f1 = clf_metrics.get("f1_macro")
    n_clusters = clus_data.get("selected_k") if clus_data else None
    n_topics = clus_data.get("topic_modeling", {}).get("n_topics") if clus_data else None

    c1, c2, c3, c4 = st_mod.columns(4)
    with c1:
        _kpi_card(
            st_mod,
            "Indexed Job Postings",
            f"{total_jobs:,}" if total_jobs else "Unavailable",
            f"Naukri {naukri_jobs:,} · LinkedIn {linkedin_jobs:,}" if total_jobs else "",
        )
    with c2:
        _kpi_card(
            st_mod,
            "Training Resumes",
            f"{resume_count:,}" if resume_count is not None else "Unavailable",
            "25 deduplicated categories",
        )
    with c3:
        _kpi_card(
            st_mod,
            "Classifier Accuracy",
            f"{clf_acc * 100:.1f}%" if clf_acc is not None else "Unavailable",
            f"Macro-F1 {clf_f1:.4f} (3-fold CV)" if clf_f1 is not None else "",
        )
    with c4:
        _kpi_card(
            st_mod,
            "Market Structure",
            f"{n_clusters} Clusters" if n_clusters else "Unavailable",
            f"{n_topics} LDA / NMF topics" if n_topics else "",
        )

    _section_heading(st_mod, "Workflow")
    w1, w2, w3 = st_mod.columns(3)
    with w1:
        st_mod.markdown(
            '<div class="sh-card">'
            '<div class="sh-card-title">1. Resume Analysis</div>'
            '<div class="sh-card-body">Extract text and predict the role category from PDF, DOCX, or TXT resumes.</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        if st_mod.button("Open Resume Analysis", type="primary", key="ov_resume", width="stretch"):
            st_mod.session_state["active_page"] = "Resume Analysis"
            st_mod.rerun()
    with w2:
        st_mod.markdown(
            '<div class="sh-card">'
            '<div class="sh-card-title">2. Job Matching & Skill Gaps</div>'
            '<div class="sh-card-body">Rank jobs by market, inspect skill gaps, and review heuristic fit scores.</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        if st_mod.button("Open Job Recommendations", type="secondary", key="ov_recs", width="stretch"):
            st_mod.session_state["active_page"] = "Job Recommendations"
            st_mod.rerun()
    with w3:
        st_mod.markdown(
            '<div class="sh-card">'
            '<div class="sh-card-title">3. Market Insights</div>'
            '<div class="sh-card-body">Explore job clusters, topic models, and corpus benchmarks.</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        if st_mod.button("Open Market Insights", type="secondary", key="ov_insights", width="stretch"):
            st_mod.session_state["active_page"] = "Market Insights"
            st_mod.rerun()

    _section_heading(st_mod, "Component Availability")
    readiness_rows = [
        {
            "Component": "Resume Classifier",
            "Method": "TF-IDF + Balanced Logistic Regression",
            "Status": "Ready" if clf_err is None else "Unavailable",
        },
        {
            "Component": "Job Recommender",
            "Method": "TF-IDF Cosine Similarity (Separate Markets)",
            "Status": "Ready" if rec_err is None else "Unavailable",
        },
        {
            "Component": "Market Insights",
            "Method": "Precomputed Clustering & Topic Models",
            "Status": "Ready" if clus_err is None else "Unavailable",
        },
        {
            "Component": "Fit Scoring",
            "Method": "Transparent Heuristic (No Shortlist Labels)",
            "Status": "Heuristic Only",
        },
    ]
    _render_themed_table(st_mod, pd.DataFrame(readiness_rows))


def _render_resume_analysis(
    st_mod: Any,
    *,
    clf_vec: Any | None,
    clf_model: Any | None,
    clf_err: str | None,
    theme: dict[str, str],
) -> None:
    _page_header(
        st_mod,
        "Resume Analysis",
        "Upload a PDF, DOCX, or TXT resume to extract text and predict its role category.",
    )

    uploader_key = f"resume_uploader_{st_mod.session_state.get('uploader_nonce', 0)}"
    col_up, col_act = st_mod.columns([4, 1], vertical_alignment="bottom")
    with col_up:
        uploaded_file = st_mod.file_uploader(
            "Select resume file (PDF, DOCX, or TXT)",
            type=["pdf", "docx", "txt"],
            key=uploader_key,
        )
    with col_act:
        has_active = st_mod.session_state.get("resume_parsed") is not None
        if st_mod.button(
            "Clear Resume",
            disabled=not has_active,
            type="secondary",
            width="stretch",
            key="clear_resume_btn",
        ):
            for k in ("resume_sig", "resume_filename", "resume_parsed", "resume_pred", "resume_pred_error"):
                st_mod.session_state.pop(k, None)
            st_mod.session_state["uploader_nonce"] = st_mod.session_state.get("uploader_nonce", 0) + 1
            st_mod.rerun()

    # Parse newly uploaded file once and cache in session_state across pages
    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        digest = hashlib.sha1(file_bytes).hexdigest()[:16]
        sig = (uploaded_file.name, len(file_bytes), digest)
        if st_mod.session_state.get("resume_sig") != sig:
            parsed_new = safe_parse_resume_bytes(
                file_bytes, uploaded_file.name, clean=True, remove_urls=False
            )
            st_mod.session_state["resume_sig"] = sig
            st_mod.session_state["resume_filename"] = uploaded_file.name
            st_mod.session_state["resume_parsed"] = parsed_new
            st_mod.session_state["resume_pred"] = None
            st_mod.session_state["resume_pred_error"] = None
            if parsed_new.ok and clf_err is None and clf_vec is not None and clf_model is not None:
                try:
                    st_mod.session_state["resume_pred"] = predict_resume_category(
                        parsed_new.text, clf_vec, clf_model, top_k=5
                    )
                except Exception as exc:
                    st_mod.session_state["resume_pred_error"] = str(exc)

    parsed: ParseResult | None = st_mod.session_state.get("resume_parsed")
    filename: str = st_mod.session_state.get("resume_filename", "")
    pred_info: dict[str, Any] | None = st_mod.session_state.get("resume_pred")
    pred_err: str | None = st_mod.session_state.get("resume_pred_error")

    # Handle case where classifier loaded after upload
    if (
        parsed is not None
        and parsed.ok
        and pred_info is None
        and pred_err is None
        and clf_err is None
        and clf_vec is not None
        and clf_model is not None
    ):
        try:
            pred_info = predict_resume_category(parsed.text, clf_vec, clf_model, top_k=5)
            st_mod.session_state["resume_pred"] = pred_info
        except Exception as exc:
            pred_err = str(exc)
            st_mod.session_state["resume_pred_error"] = pred_err

    if clf_err:
        st_mod.error(clf_err)

    if parsed is None:
        return

    if not parsed.ok:
        st_mod.error(f"Could not parse '{filename}': {parsed.error}")
        return

    for warn in parsed.warnings:
        st_mod.warning(warn)

    top_conf_str = "Unavailable"
    if pred_info and pred_info["has_probabilities"] and pred_info["top_probabilities"]:
        top_conf_str = f"{pred_info['top_probabilities'][0]['confidence'] * 100:.1f}%"

    word_count = len(parsed.text.split())
    pred_label = pred_info["predicted_category"] if pred_info else "Unavailable"

    m1, m2, m3, m4 = st_mod.columns(4)
    with m1:
        _kpi_card(st_mod, "Predicted Category", pred_label, filename, compact_value=True)
    with m2:
        _kpi_card(st_mod, "Top Class Confidence", top_conf_str, "Model probability")
    with m3:
        _kpi_card(st_mod, "File Format", parsed.file_type.upper())
    with m4:
        _kpi_card(st_mod, "Extracted Words", f"{word_count:,}", f"{len(parsed.text):,} characters")

    if pred_err:
        st_mod.error(f"Classification failed: {pred_err}")

    if pred_info:
        _section_heading(st_mod, "Classification Confidence")
        if pred_info["has_probabilities"]:
            col_chart, col_tbl = st_mod.columns([1.25, 1])
            with col_chart:
                fig = _build_confidence_chart(pred_info["top_probabilities"], theme)
                st_mod.pyplot(fig, width="stretch")
                plt.close(fig)
            with col_tbl:
                prob_df = pd.DataFrame(pred_info["top_probabilities"]).rename(
                    columns={"category": "Category", "confidence": "Probability"}
                )
                prob_df["Confidence (%)"] = (prob_df["Probability"] * 100.0).round(2)
                _render_themed_table(
                    st_mod,
                    prob_df[["Category", "Confidence (%)"]],
                    bar_cols={"Confidence (%)": (100.0, "{:.2f}%")},
                )
        else:
            st_mod.markdown(
                '<div class="sh-muted-line">Probability estimates are not available for this classifier.</div>',
                unsafe_allow_html=True,
            )

    _section_heading(st_mod, "Extracted Resume Text")
    preview_text = parsed.text[:8000] + ("\n\n[Preview truncated at 8,000 characters]" if len(parsed.text) > 8000 else "")
    st_mod.text_area(
        "Extracted text",
        value=preview_text,
        height=260,
        disabled=True,
        label_visibility="collapsed",
    )


def _render_job_recommendations(
    st_mod: Any,
    *,
    rec_engine: JobRecommender | None,
    rec_stats: dict[str, Any] | None,
    rec_err: str | None,
) -> None:
    _page_header(
        st_mod,
        "Job Recommendations",
        "Ranked job postings matched by text similarity to the active resume.",
    )

    if rec_err:
        st_mod.error(rec_err)
        return

    parsed: ParseResult | None = st_mod.session_state.get("resume_parsed")
    if parsed is None or not parsed.ok:
        _empty_resume_prompt(
            st_mod,
            "Upload a resume in Resume Analysis to retrieve ranked job recommendations.",
            "recs",
        )
        return

    assert rec_engine is not None

    # Filter bar
    market_keys = list(MARKET_OPTIONS.keys())
    cur_market = st_mod.session_state.get("market_choice", market_keys[0])
    cur_top_n = int(st_mod.session_state.get("top_n", 10))

    f1, f2 = st_mod.columns([1.4, 1], vertical_alignment="bottom")
    with f1:
        market_choice = st_mod.selectbox(
            "Job Market",
            options=market_keys,
            index=market_keys.index(cur_market) if cur_market in market_keys else 0,
            key="recs_market_select",
        )
        st_mod.session_state["market_choice"] = market_choice
    with f2:
        top_n = st_mod.slider(
            "Top-N Results",
            min_value=3,
            max_value=20,
            value=cur_top_n,
            key="recs_topn_slider",
        )
        st_mod.session_state["top_n"] = top_n

    selected_source = MARKET_OPTIONS[market_choice]
    recs_df = rec_engine.recommend(
        parsed.text, top_n=top_n, source=selected_source, include_index=True
    )

    if len(recs_df) == 0:
        st_mod.markdown(
            '<div class="sh-muted-line">No matching jobs were returned for the active resume.</div>',
            unsafe_allow_html=True,
        )
        return

    # Build display table with top overlapping matching terms
    term_map: dict[int, list[tuple[str, float]]] = {}
    rows: list[dict[str, Any]] = []
    for rank_i, (_, row) in enumerate(recs_df.iterrows(), start=1):
        c_idx = int(row["corpus_idx"])
        overlap = rec_engine.explain_match(parsed.text, c_idx, top_terms=8)
        term_map[rank_i] = overlap
        rows.append(
            {
                "Rank": rank_i,
                "Market": SOURCE_DISPLAY_NAMES.get(str(row["source"]), str(row["source"])),
                "Title": format_display_value(row["title"]),
                "Company": format_display_value(row["company"]),
                "Location": format_display_value(row["location"]),
                "Experience": format_display_value(row["experience"]),
                "Similarity": round(float(row["similarity_score"]), 4),
                "Matching Terms": ", ".join(t for t, _ in overlap[:5]) or "None",
            }
        )

    _section_heading(st_mod, "Ranked Postings")
    _render_themed_table(
        st_mod,
        pd.DataFrame(rows),
        bar_cols={"Similarity": (1.0, "{:.4f}")},
    )

    # Focused single-posting inspector (enterprise master-detail pattern)
    _section_heading(st_mod, "Posting Details")
    option_labels = [
        f"#{r['Rank']} — {r['Title']} ({r['Company']})" for r in rows
    ]
    chosen_label = st_mod.selectbox(
        "Select a posting to inspect",
        options=option_labels,
        index=0,
        key="recs_detail_select",
    )
    chosen_rank = option_labels.index(chosen_label) + 1
    chosen_row = recs_df.iloc[chosen_rank - 1]
    c_idx = int(chosen_row["corpus_idx"])
    full_job = rec_engine._jobs_df.iloc[c_idx]
    overlap_terms = term_map[chosen_rank]

    st_mod.markdown(
        '<div class="sh-card">'
        f'<div class="sh-card-title">{html.escape(format_display_value(chosen_row["title"]))}</div>'
        '<div class="sh-meta-grid">'
        f'<div><div class="sh-meta-label">Company</div><div class="sh-meta-value">{html.escape(format_display_value(chosen_row["company"]))}</div></div>'
        f'<div><div class="sh-meta-label">Market</div><div class="sh-meta-value">{html.escape(SOURCE_DISPLAY_NAMES.get(str(chosen_row["source"]), str(chosen_row["source"])))}</div></div>'
        f'<div><div class="sh-meta-label">Location</div><div class="sh-meta-value">{html.escape(format_display_value(chosen_row["location"]))}</div></div>'
        f'<div><div class="sh-meta-label">Experience</div><div class="sh-meta-value">{html.escape(format_display_value(chosen_row["experience"]))}</div></div>'
        f'<div><div class="sh-meta-label">Skills (Source Field)</div><div class="sh-meta-value">{html.escape(format_display_value(chosen_row["skills"]))}</div></div>'
        f'<div><div class="sh-meta-label">Cosine Similarity</div><div class="sh-meta-value">{float(chosen_row["similarity_score"]):.4f}</div></div>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    if overlap_terms:
        st_mod.markdown(
            '<div class="sh-meta-label">Matching terms</div>'
            + _tag_strip([f"{term} ({weight:.3f})" for term, weight in overlap_terms], primary=True),
            unsafe_allow_html=True,
        )

    desc_txt = format_display_value(full_job["description"])
    desc_preview = desc_txt[:1500] + ("..." if len(desc_txt) > 1500 else "")
    with st_mod.expander("Job description preview", expanded=True):
        st_mod.write(desc_preview)


def _render_skill_gap_analysis(
    st_mod: Any,
    *,
    rec_engine: JobRecommender | None,
    rec_err: str | None,
    clus_data: dict[str, Any] | None,
    clus_err: str | None,
    theme: dict[str, str],
) -> None:
    _page_header(
        st_mod,
        "Skill Gap Analysis",
        "Compare detected resume skills against target role postings or saved job clusters.",
    )

    parsed: ParseResult | None = st_mod.session_state.get("resume_parsed")
    if parsed is None or not parsed.ok:
        _empty_resume_prompt(
            st_mod,
            "Upload a resume in Resume Analysis to detect candidate skills and identify role skill gaps.",
            "skills",
        )
        return

    pred_info: dict[str, Any] | None = st_mod.session_state.get("resume_pred")
    cand_skills = extract_skills(parsed.text)

    role_options = sorted(CATEGORY_TITLE_PATTERNS.keys())
    default_role = (
        pred_info["predicted_category"]
        if pred_info and pred_info["predicted_category"] in role_options
        else role_options[0]
    )

    market_keys = list(MARKET_OPTIONS.keys())
    cur_market = st_mod.session_state.get("market_choice", market_keys[0])

    c_mode, c_role, c_mkt = st_mod.columns([1.3, 1.2, 1])
    with c_mode:
        mode = st_mod.radio(
            "Comparison Benchmark",
            options=["Target role postings", "Saved job cluster"],
            horizontal=True,
            key="sg_mode",
        )
    with c_role:
        if mode == "Target role postings":
            chosen_role = st_mod.selectbox(
                "Target Role",
                options=role_options,
                index=role_options.index(default_role),
                key="sg_role",
            )
            saved_role = None
        else:
            saved_gaps = clus_data.get("skill_gap_reports", {}) if clus_data else {}
            if saved_gaps:
                saved_role = st_mod.selectbox(
                    "Saved Cluster Benchmark",
                    options=list(saved_gaps.keys()),
                    key="sg_saved_role",
                )
            else:
                saved_role = None
            chosen_role = None
    with c_mkt:
        market_choice = st_mod.selectbox(
            "Market Scope",
            options=market_keys,
            index=market_keys.index(cur_market) if cur_market in market_keys else 0,
            disabled=(mode != "Target role postings"),
            key="sg_market",
        )
        if mode == "Target role postings":
            st_mod.session_state["market_choice"] = market_choice

    _section_heading(st_mod, f"Detected Resume Skills ({len(cand_skills)})")
    if cand_skills:
        st_mod.markdown(_tag_strip(cand_skills, primary=True), unsafe_allow_html=True)
    else:
        st_mod.markdown(
            '<div class="sh-muted-line">No skills detected from the configured lexicon.</div>',
            unsafe_allow_html=True,
        )

    matched_list: list[dict[str, Any]] = []
    missing_list: list[dict[str, Any]] = []
    jobs_analyzed = 0
    coverage_pct = 0.0
    target_total = 0
    benchmark_note = ""

    if mode == "Target role postings":
        if rec_err or rec_engine is None:
            st_mod.error(rec_err or "Job corpus unavailable.")
            return
        selected_src = MARKET_OPTIONS[market_choice]
        role_texts = get_target_role_job_texts(
            rec_engine, chosen_role or default_role, source=selected_src, max_jobs=1000
        )
        if not role_texts:
            st_mod.markdown(
                f'<div class="sh-muted-line">No postings matched \'{html.escape(str(chosen_role))}\' in {html.escape(market_choice)}.</div>',
                unsafe_allow_html=True,
            )
            return
        gap = analyze_skill_gap(parsed.text, role_texts, top_k=15, min_cluster_pct=5.0)
        matched_list = gap["matched_skills"]
        missing_list = gap["missing_skills"]
        jobs_analyzed = int(gap["cluster_job_count"])
        coverage_pct = float(gap["target_skill_coverage_pct"])
        target_total = int(gap["target_top_skills_count"])
        benchmark_note = f"{chosen_role} ({market_choice})"
    else:
        if clus_err or not clus_data:
            st_mod.error(clus_err or "Precomputed clustering insights unavailable.")
            return
        saved_gaps = clus_data.get("skill_gap_reports", {})
        if not saved_gaps or not saved_role:
            st_mod.markdown(
                '<div class="sh-muted-line">No saved cluster skill-gap reports are available.</div>',
                unsafe_allow_html=True,
            )
            return
        sg = saved_gaps[saved_role]
        cand_set = set(cand_skills)
        target_items = sg["matched_skills"] + sg["missing_skills"]
        matched_list = [x for x in target_items if x["skill"] in cand_set]
        missing_list = [x for x in target_items if x["skill"] not in cand_set]
        jobs_analyzed = int(sg["cluster_job_count"])
        target_total = len(target_items)
        coverage_pct = round(100.0 * len(matched_list) / target_total, 1) if target_total else 0.0
        benchmark_note = f"Cluster {sg['target_cluster']} ({saved_role})"

    k1, k2, k3 = st_mod.columns(3)
    with k1:
        _kpi_card(st_mod, "Target Benchmark", benchmark_note, f"{jobs_analyzed:,} postings analyzed", compact_value=True)
    with k2:
        _kpi_card(st_mod, "Target Skill Coverage", f"{coverage_pct:.1f}%", "Share of top role skills matched")
    with k3:
        _kpi_card(st_mod, "Matched / Target Skills", f"{len(matched_list)} / {target_total}", f"{len(missing_list)} missing")

    if matched_list or missing_list:
        _section_heading(st_mod, "Skill Coverage Overview")
        fig = _build_skill_gap_chart(matched_list, missing_list, theme)
        st_mod.pyplot(fig, width="stretch")
        plt.close(fig)

    col_m, col_miss = st_mod.columns(2)
    with col_m:
        _section_heading(st_mod, "Matched Skills")
        if matched_list:
            m_df = pd.DataFrame(matched_list)[["skill", "job_pct"]].rename(
                columns={"skill": "Skill", "job_pct": "Postings (%)"}
            )
            _render_themed_table(
                st_mod,
                m_df,
                bar_cols={"Postings (%)": (100.0, "{:.1f}%")},
            )
        else:
            st_mod.markdown(
                '<div class="sh-muted-line">No top target skills were detected in the resume.</div>',
                unsafe_allow_html=True,
            )
    with col_miss:
        _section_heading(st_mod, "Missing Skills")
        if missing_list:
            miss_df = pd.DataFrame(missing_list)[["skill", "job_pct"]].rename(
                columns={"skill": "Skill", "job_pct": "Postings (%)"}
            )
            _render_themed_table(
                st_mod,
                miss_df,
                bar_cols={"Postings (%)": (100.0, "{:.1f}%")},
            )
        else:
            st_mod.markdown(
                '<div class="sh-muted-line">No missing skills among the top target skills.</div>',
                unsafe_allow_html=True,
            )


def _render_candidate_fit(
    st_mod: Any,
    *,
    rec_engine: JobRecommender | None,
    rec_err: str | None,
    theme: dict[str, str],
) -> None:
    _page_header(
        st_mod,
        "Candidate Fit",
        "Weighted heuristic fit scores and feature contributions for recommended jobs.",
    )
    st_mod.markdown(
        '<div class="sh-muted-line">'
        "Scores are non-learned weighted heuristics, not trained hiring probabilities."
        "</div>",
        unsafe_allow_html=True,
    )

    if rec_err or rec_engine is None:
        st_mod.error(rec_err or "Job corpus unavailable.")
        return

    parsed: ParseResult | None = st_mod.session_state.get("resume_parsed")
    if parsed is None or not parsed.ok:
        _empty_resume_prompt(
            st_mod,
            "Upload a resume in Resume Analysis to compute heuristic fit scores for matched postings.",
            "fit",
        )
        return

    market_keys = list(MARKET_OPTIONS.keys())
    cur_market = st_mod.session_state.get("market_choice", market_keys[0])
    cur_top_n = int(st_mod.session_state.get("top_n", 10))

    f1, f2 = st_mod.columns([1.5, 1], vertical_alignment="bottom")
    with f1:
        market_choice = st_mod.selectbox(
            "Job Market",
            options=market_keys,
            index=market_keys.index(cur_market) if cur_market in market_keys else 0,
            key="fit_market_select",
        )
        st_mod.session_state["market_choice"] = market_choice
    with f2:
        top_n = st_mod.slider(
            "Top-N Postings Scored",
            min_value=3,
            max_value=20,
            value=cur_top_n,
            key="fit_topn_slider",
        )
        st_mod.session_state["top_n"] = top_n

    recs_df = rec_engine.recommend(
        parsed.text, top_n=top_n, source=MARKET_OPTIONS[market_choice], include_index=True
    )
    if len(recs_df) == 0:
        st_mod.markdown(
            '<div class="sh-muted-line">No recommendations available to score.</div>',
            unsafe_allow_html=True,
        )
        return

    fit_df, _ = compute_heuristic_fit_table(parsed.text, recs_df, rec_engine)

    _section_heading(st_mod, "Heuristic Fit Summary")
    summary_df = pd.DataFrame(
        {
            "Rank": range(1, len(fit_df) + 1),
            "Market": fit_df["source"].map(lambda s: SOURCE_DISPLAY_NAMES.get(str(s), str(s))),
            "Title": fit_df["title"],
            "Company": fit_df["company"],
            "Skill Overlap": fit_df["skill_overlap"].round(3),
            "Experience": fit_df["experience_match"].round(3),
            "Education": fit_df["education_match"].round(3),
            "Text Similarity": fit_df["text_similarity"].round(3),
            "Heuristic Score": fit_df["heuristic_fit_score"].round(4),
        }
    )
    _render_themed_table(
        st_mod,
        summary_df,
        bar_cols={"Heuristic Score": (1.0, "{:.4f}")},
    )

    _section_heading(st_mod, "Contributing Features")
    labels = [
        f"#{i + 1} — {fit_df.iloc[i]['title']} ({fit_df.iloc[i]['company']})"
        for i in range(len(fit_df))
    ]
    selected_label = st_mod.selectbox(
        "Inspect posting",
        options=labels,
        index=0,
        key="fit_detail_select",
    )
    idx = labels.index(selected_label)
    row = fit_df.iloc[idx]

    k1, k2, k3 = st_mod.columns(3)
    with k1:
        _kpi_card(
            st_mod,
            "Heuristic Fit Score",
            f"{float(row['heuristic_fit_score']):.4f}",
            "Weighted heuristic (0–1), not a probability",
        )
    with k2:
        _kpi_card(
            st_mod,
            "Available Features",
            f"{int(row['n_features_available'])} / 4",
            f"Missing: {row['missing_features'] or 'None'}",
        )
    with k3:
        _kpi_card(
            st_mod,
            "Market",
            SOURCE_DISPLAY_NAMES.get(str(row["source"]), str(row["source"])),
            format_display_value(row["location"]),
            compact_value=True,
        )

    contrib_rows = []
    for col in MATCH_FEATURE_COLUMNS:
        raw_val = row[col]
        contrib_rows.append(
            {
                "Feature": FEATURE_LABELS.get(col, col),
                "Base Weight": DEFAULT_HEURISTIC_WEIGHTS[col],
                "Value": None if pd.isna(raw_val) else round(float(raw_val), 4),
                "Contribution": round(float(row[f"contrib_{col}"]), 4),
            }
        )

    col_tbl, col_ch = st_mod.columns([1.05, 1.15])
    with col_tbl:
        _render_themed_table(
            st_mod,
            pd.DataFrame(contrib_rows),
            fmt_cols={"Base Weight": "{:.2f}", "Value": "{:.4f}", "Contribution": "{:.4f}"},
        )
    with col_ch:
        fig = _build_fit_contributions_chart(contrib_rows, theme)
        st_mod.pyplot(fig, width="stretch")
        plt.close(fig)


def _render_market_insights(
    st_mod: Any,
    *,
    clus_data: dict[str, Any] | None,
    clus_err: str | None,
    rec_results: dict[str, Any],
) -> None:
    _page_header(
        st_mod,
        "Market Insights",
        "Precomputed job-market clusters, topics, and corpus benchmarks.",
    )

    if clus_err or not clus_data:
        st_mod.error(clus_err or "Clustering and topic-modeling results are unavailable.")
        return

    tab_cluster, tab_topics, tab_bench = st_mod.tabs(
        ["Clustering", "Topic Modeling", "Corpus Benchmarks"]
    )

    with tab_cluster:
        comp = clus_data.get("apples_to_apples_comparison_n2500", {})
        c1, c2, c3, c4 = st_mod.columns(4)
        with c1:
            _kpi_card(st_mod, "Selected Clusters (k)", str(clus_data.get("selected_k", "—")), "TF-IDF K-Means")
        with c2:
            _kpi_card(
                st_mod,
                "K-Means Silhouette",
                f"{comp.get('kmeans_silhouette_cosine', 0):.4f}",
                "Cosine metric (n=2,500)",
            )
        with c3:
            _kpi_card(
                st_mod,
                "Ward Silhouette",
                f"{comp.get('hierarchical_silhouette_cosine', 0):.4f}",
                "Hierarchical (n=2,500)",
            )
        with c4:
            _kpi_card(
                st_mod,
                "Adjusted Rand Index",
                f"{comp.get('adjusted_rand_index', 0):.4f}",
                "K-Means vs. Ward",
            )

        _section_heading(st_mod, "Cluster Composition by Market")
        cluster_rows = []
        for item in clus_data.get("cluster_source_breakdown_full_corpus", []):
            cid = str(item["cluster"])
            cluster_rows.append(
                {
                    "Cluster": item["cluster"],
                    "Total Jobs": item["total"],
                    "Naukri (%)": item["naukri_pct"],
                    "LinkedIn (%)": item["linkedin_pct"],
                    "Top Terms": ", ".join(clus_data["cluster_top_terms"].get(cid, [])[:7]),
                }
            )
        _render_themed_table(
            st_mod,
            pd.DataFrame(cluster_rows),
            fmt_cols={"Total Jobs": "{:,}"},
            bar_cols={
                "Naukri (%)": (100.0, "{:.1f}%"),
                "LinkedIn (%)": (100.0, "{:.1f}%"),
            },
        )

        _section_heading(st_mod, "Clustering Visualizations")
        fig_a, fig_b = st_mod.columns(2)
        for col, fname, caption in [
            (fig_a, "14_clustering_elbow_silhouette.png", "Elbow inertia and cosine silhouette sweep"),
            (fig_b, "17_cluster_source_distribution.png", "Job-market source distribution per cluster"),
        ]:
            fpath = FIGURES_DIR / fname
            if fpath.exists():
                col.image(str(fpath), caption=caption, width="stretch")

        tsne_path = FIGURES_DIR / "16_clustering_tsne_comparison.png"
        if tsne_path.exists():
            st_mod.image(
                str(tsne_path),
                caption="t-SNE projection comparing K-Means and Ward hierarchical clusters (n=2,500 sample)",
                width="stretch",
            )

    with tab_topics:
        tm = clus_data.get("topic_modeling", {})
        lda = tm.get("lda", {})
        nmf = tm.get("nmf", {})

        k1, k2, k3 = st_mod.columns(3)
        with k1:
            _kpi_card(st_mod, "Topics Modeled", str(tm.get("n_topics", "—")), "Fitted on job descriptions")
        with k2:
            _kpi_card(st_mod, "LDA Topic Diversity", str(lda.get("topic_diversity", "—")), "Count-based topic model")
        with k3:
            _kpi_card(st_mod, "NMF Topic Diversity", str(nmf.get("topic_diversity", "—")), "TF-IDF matrix factorization")

        col_l, col_n = st_mod.columns(2)
        with col_l:
            _section_heading(st_mod, "LDA Topics")
            lda_rows = [
                {
                    "Topic": f"T{t['topic_id']}",
                    "Docs": t["dominant_doc_count"],
                    "Top Terms": ", ".join(t["top_terms"][:8]),
                }
                for t in lda.get("topics", [])
            ]
            if lda_rows:
                _render_themed_table(st_mod, pd.DataFrame(lda_rows), fmt_cols={"Docs": "{:,}"})
        with col_n:
            _section_heading(st_mod, "NMF Topics")
            nmf_rows = [
                {
                    "Topic": f"T{t['topic_id']}",
                    "Docs": t["dominant_doc_count"],
                    "Top Terms": ", ".join(t["top_terms"][:8]),
                }
                for t in nmf.get("topics", [])
            ]
            if nmf_rows:
                _render_themed_table(st_mod, pd.DataFrame(nmf_rows), fmt_cols={"Docs": "{:,}"})

        tm_fig = FIGURES_DIR / "19_topic_modeling_lda_vs_nmf.png"
        if tm_fig.exists():
            st_mod.image(str(tm_fig), caption="LDA vs. NMF topic comparison", width="stretch")

    with tab_bench:
        summary_by_mkt = rec_results.get("summary_by_market", {})
        if summary_by_mkt:
            _section_heading(st_mod, "Recommender Proxy Evaluation Summary")
            b_rows = []
            for key, label in [
                ("naukri", "Naukri (India)"),
                ("linkedin", "LinkedIn (US)"),
                ("combined", "Combined"),
            ]:
                if key in summary_by_mkt:
                    m = summary_by_mkt[key]
                    b_rows.append(
                        {
                            "Market": label,
                            "Pool Size": m.get("pool_size"),
                            "Mean Top-1 Similarity": m.get("mean_top1_similarity"),
                            "Proxy P@5": m.get("mean_proxy_precision_at_5"),
                            "Proxy P@10": m.get("mean_proxy_precision_at_10"),
                            "Top-5 Coverage (%)": m.get("top5_catalog_coverage_pct"),
                        }
                    )
            if b_rows:
                _render_themed_table(
                    st_mod,
                    pd.DataFrame(b_rows),
                    fmt_cols={"Pool Size": "{:,}"},
                )
                st_mod.caption("Based on title-keyword proxy rules (no human labels).")

        _section_heading(st_mod, "Saved Corpus & Evaluation Figures")
        grid_figs = [
            ("02_resume_category_counts.png", "Unique resume counts across 25 categories"),
            ("04_top_job_titles.png", "Most frequent job titles by market"),
            ("12_recommender_similarity_dist.png", "Cosine similarity score distributions"),
            ("13_recommender_proxy_precision_at_k.png", "Title-keyword proxy Precision@K by market"),
        ]
        for row_start in range(0, len(grid_figs), 2):
            c_left, c_right = st_mod.columns(2)
            for col, (fname, caption) in zip((c_left, c_right), grid_figs[row_start : row_start + 2]):
                fpath = FIGURES_DIR / fname
                if fpath.exists():
                    col.image(str(fpath), caption=caption, width="stretch")


def _render_about(
    st_mod: Any,
    *,
    eval_summary: dict[str, Any],
    preproc_summary: dict[str, Any],
) -> None:
    _page_header(
        st_mod,
        "About SmartHire",
        "Scope, methodology, datasets, and limitations.",
    )

    st_mod.markdown(
        '<div class="sh-card">'
        '<div class="sh-card-title">Purpose</div>'
        '<div class="sh-card-body">'
        "SmartHire is a classical machine learning and natural language processing application "
        "built for resume categorization, content-based job matching, skill-gap inspection, "
        "and labor-market exploration. It operates strictly offline on processed datasets "
        "without generative AI APIs, large language models, or live job-site scraping."
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    _section_heading(st_mod, "Methodology Summary")
    clf_metrics = eval_summary.get("resume_classifier", {}).get("metrics", {})
    clf_detail = (
        f"Accuracy {clf_metrics.get('accuracy', 0):.4f}, Macro-F1 {clf_metrics.get('f1_macro', 0):.4f}"
        if clf_metrics
        else "Evaluated via 3-fold stratified CV"
    )
    method_rows = [
        {"Module": "Resume Parsing", "Approach": "pypdf and python-docx with stdlib fallbacks and validation checks", "Status": "Active"},
        {"Module": "Resume Classification", "Approach": f"TF-IDF + balanced Logistic Regression ({clf_detail})", "Status": "Active"},
        {"Module": "Job Recommendation", "Approach": "Unigram float32 TF-IDF with cosine similarity ranking", "Status": "Active"},
        {"Module": "Skill-Gap Analysis", "Approach": "Deterministic regex matching via curated SKILL_LEXICON", "Status": "Active"},
        {"Module": "Market Clustering & Topics", "Approach": "K-Means, Ward Hierarchical, LDA, and NMF (precomputed)", "Status": "Active"},
        {"Module": "Fit Scoring", "Approach": "Re-normalized weighted heuristic (no ground-truth labels)", "Status": "Heuristic Only"},
        {"Module": "Salary Regression", "Approach": "No cross-currency model trained due to sparse/noisy fields", "Status": "Unavailable"},
    ]
    _render_themed_table(st_mod, pd.DataFrame(method_rows))

    _section_heading(st_mod, "Datasets & Market Separation")
    res_info = preproc_summary.get("resumes", {})
    nk_info = preproc_summary.get("naukri", {})
    li_info = preproc_summary.get("linkedin", {})
    ds_rows = [
        {
            "Dataset": "Resume Corpus",
            "Market / Period": "Public sample (25 categories)",
            "Raw Rows": res_info.get("rows_before", "—"),
            "Processed Rows": res_info.get("rows_after_dedup", "—"),
            "Notes": "Exact duplicates removed; 0 label conflicts",
        },
        {
            "Dataset": "Naukri Jobs",
            "Market / Period": "India (2015–2017)",
            "Raw Rows": nk_info.get("rows_before", "—"),
            "Processed Rows": nk_info.get("rows_after_dedup", "—"),
            "Notes": "INR salary kept separate from USD",
        },
        {
            "Dataset": "LinkedIn Jobs",
            "Market / Period": "US (Dec 2023 – Apr 2024)",
            "Raw Rows": li_info.get("rows_before", "—"),
            "Processed Rows": li_info.get("rows_after_dedup", "—"),
            "Notes": "USD salary kept separate from INR",
        },
    ]
    _render_themed_table(st_mod, pd.DataFrame(ds_rows))

    _section_heading(st_mod, "Technologies")
    st_mod.markdown(
        _tag_strip(
            [
                "Python",
                "Streamlit",
                "scikit-learn",
                "pandas",
                "NumPy",
                "SciPy",
                "Matplotlib",
                "pypdf",
                "python-docx",
            ]
        ),
        unsafe_allow_html=True,
    )

    _section_heading(st_mod, "Limitations")
    st_mod.markdown(
        '<div class="sh-card">'
        '<div class="sh-card-body">'
        "<ul style='margin:0; padding-left:1.2rem;'>"
        "<li><strong>Heuristic fit score:</strong> No labeled shortlist outcomes exist; fit scores are deterministic weighted heuristics, not trained probabilities.</li>"
        "<li><strong>Small resume sample:</strong> 166 unique resumes across 25 categories (smallest class: 3 samples), so classifier probabilities require caution.</li>"
        "<li><strong>Proxy evaluation &amp; skills:</strong> Precision@K uses title-keyword proxy rules, and skill extraction reflects lexical text mentions only.</li>"
        "<li><strong>Separate currencies:</strong> Naukri (INR) and LinkedIn (USD) salary fields are never pooled or converted across currencies; no salary model is trained.</li>"
        "</ul>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Application entry point
# ---------------------------------------------------------------------------


def main() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="SmartHire — Recruitment & Career Guidance",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "theme_choice" not in st.session_state or st.session_state["theme_choice"] not in THEMES:
        st.session_state["theme_choice"] = DEFAULT_THEME
    active_theme = THEMES[st.session_state["theme_choice"]]
    _inject_enterprise_css(st, active_theme)

    @st.cache_resource(show_spinner="Loading resume classifier...")
    def _cached_classifier() -> tuple[Any | None, Any | None, str | None]:
        return load_classifier_artifacts_safe()

    @st.cache_resource(show_spinner="Loading job corpus...")
    def _cached_recommender() -> tuple[JobRecommender | None, dict[str, Any] | None, str | None]:
        return load_recommender_engine_safe()

    @st.cache_data(show_spinner=False)
    def _cached_clustering() -> tuple[dict[str, Any] | None, str | None]:
        return load_clustering_insights_safe()

    @st.cache_data(show_spinner=False)
    def _cached_reports() -> dict[str, dict[str, Any]]:
        return {
            "eval": _load_json_safe(EVALUATION_REPORT_JSON),
            "preproc": _load_json_safe(PREPROCESSING_REPORT_JSON),
            "recommender": _load_json_safe(RECOMMENDER_REPORT_JSON),
        }

    @st.cache_data(show_spinner=False)
    def _cached_logo_uri() -> str | None:
        return _load_logo_data_uri(LOGO_PATH)

    clf_vec, clf_model, clf_err = _cached_classifier()
    rec_engine, rec_stats, rec_err = _cached_recommender()
    clus_data, clus_err = _cached_clustering()
    reports = _cached_reports()
    logo_uri = _cached_logo_uri()

    if "active_page" not in st.session_state or st.session_state["active_page"] not in NAV_ITEMS:
        st.session_state["active_page"] = "Overview"

    # Persistent left sidebar navigation
    with st.sidebar:
        if logo_uri:
            st.markdown(
                '<div class="sh-brand">'
                '<div class="sh-brand-logo-wrap">'
                f'<img src="{logo_uri}" alt="SmartHire" class="sh-brand-logo" />'
                "</div>"
                "</div>",
                unsafe_allow_html=True,
            )
        st.markdown('<div class="sh-nav-label">Navigation</div>', unsafe_allow_html=True)

        current_page = st.session_state["active_page"]
        for item in NAV_ITEMS:
            btn_type = "primary" if item == current_page else "secondary"
            if st.button(item, key=f"nav_{item}", type=btn_type, width="stretch"):
                if st.session_state["active_page"] != item:
                    st.session_state["active_page"] = item
                    st.rerun()

        # Theme switcher (persisted in session state; preserves uploaded resume)
        st.markdown('<div class="sh-sidebar-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="sh-nav-label">Theme</div>', unsafe_allow_html=True)
        st.selectbox(
            "Theme",
            options=list(THEMES.keys()),
            key="theme_choice",
            label_visibility="collapsed",
        )

        # Compact active-resume indicator across pages
        parsed_active: ParseResult | None = st.session_state.get("resume_parsed")
        if parsed_active is not None and parsed_active.ok:
            active_name = st.session_state.get("resume_filename", "Active resume")
            active_pred = st.session_state.get("resume_pred")
            active_cat = active_pred["predicted_category"] if active_pred else "Unclassified"
            st.markdown(
                '<div class="sh-sidebar-footer">'
                '<div class="sh-sidebar-footer-title">Active Resume</div>'
                f'<div class="sh-sidebar-footer-name">{html.escape(active_name)}</div>'
                f'<div class="sh-sidebar-footer-meta">{html.escape(active_cat)}</div>'
                "</div>",
                unsafe_allow_html=True,
            )

    # Render ONLY the selected section
    page = st.session_state["active_page"]
    if page == "Overview":
        _render_overview(
            st,
            clf_err=clf_err,
            rec_stats=rec_stats,
            rec_err=rec_err,
            clus_data=clus_data,
            clus_err=clus_err,
            eval_summary=reports["eval"],
            preproc_summary=reports["preproc"],
        )
    elif page == "Resume Analysis":
        _render_resume_analysis(
            st, clf_vec=clf_vec, clf_model=clf_model, clf_err=clf_err, theme=active_theme
        )
    elif page == "Job Recommendations":
        _render_job_recommendations(st, rec_engine=rec_engine, rec_stats=rec_stats, rec_err=rec_err)
    elif page == "Skill Gap Analysis":
        _render_skill_gap_analysis(
            st,
            rec_engine=rec_engine,
            rec_err=rec_err,
            clus_data=clus_data,
            clus_err=clus_err,
            theme=active_theme,
        )
    elif page == "Candidate Fit":
        _render_candidate_fit(st, rec_engine=rec_engine, rec_err=rec_err, theme=active_theme)
    elif page == "Market Insights":
        _render_market_insights(
            st,
            clus_data=clus_data,
            clus_err=clus_err,
            rec_results=reports["recommender"],
        )
    elif page == "About":
        _render_about(
            st,
            eval_summary=reports["eval"],
            preproc_summary=reports["preproc"],
        )


if __name__ == "__main__":
    main()

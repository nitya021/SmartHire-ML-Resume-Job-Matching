"""Candidate-job fit prediction module for SmartHire.

Two strictly separated modes:

1. **Supervised Mode (Logistic Regression & XGBoost)** — ``train_and_compare_fit_models``:
   Requires **real, externally labeled** ``(resume, job, shortlisted_label)`` ground-truth
   data. Uses ``StratifiedGroupKFold`` grouped by ``resume_id`` to prevent resume leakage
   and evaluates Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix.
   ``XGBoost`` is imported explicitly (optional dependency); this module never fakes or
   silently substitutes it.

2. **Transparent Heuristic Fallback Mode** — ``TransparentFitScorer``:
   Used ONLY when real shortlisted/rejected labels do not exist. Computes an interpretable,
   re-normalized weighted score strictly over the **non-missing** engineered match features.
   Output is explicitly labeled ``heuristic_fit_score`` — NOT a trained ML probability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.match_features import MATCH_FEATURE_COLUMNS

DEFAULT_HEURISTIC_WEIGHTS: dict[str, float] = {
    "skill_overlap": 0.40,
    "experience_match": 0.25,
    "education_match": 0.15,
    "text_similarity": 0.20,
}


def is_xgboost_available() -> bool:
    """Return True iff ``xgboost`` can be imported in the active environment."""
    try:
        import xgboost  # noqa: F401

        return True
    except ImportError:
        return False


def build_logistic_regression_pipeline(*, random_state: int = 42) -> Pipeline:
    """Create a leakage-free Logistic Regression pipeline for supervised fit prediction."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    alpha=1.0,  # Equivalent to C=1.0 in scikit-learn >= 1.10
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_xgboost_pipeline(*, random_state: int = 42) -> Pipeline:
    """Create a leakage-free XGBoost pipeline for supervised fit prediction.

    Raises ``ImportError`` if ``xgboost`` is not installed (never substitutes silently).
    """
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "xgboost is not installed in the active environment. Install it with "
            "`pip install xgboost` before running supervised XGBoost training."
        ) from exc

    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    random_state=random_state,
                ),
            ),
        ]
    )


def train_and_compare_fit_models(
    features_df: pd.DataFrame,
    labels: pd.Series | np.ndarray,
    resume_groups: pd.Series | np.ndarray,
    *,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train and compare Logistic Regression vs. XGBoost on **real** ground-truth labels.

    Uses ``StratifiedGroupKFold`` grouped by ``resume_groups`` (candidate/resume ID)
    so the same resume never appears in both train and validation folds.
    """
    y = np.asarray(labels, dtype=int)
    groups = np.asarray(resume_groups)
    unique_classes = np.unique(y)
    if set(unique_classes.tolist()) != {0, 1}:
        raise ValueError(f"Expected binary labels {{0, 1}}, got {unique_classes.tolist()}")

    X = features_df[MATCH_FEATURE_COLUMNS].copy()
    n_groups = len(np.unique(groups))
    eff_splits = min(n_splits, n_groups)
    if eff_splits < 2:
        raise ValueError(f"Need at least 2 distinct resume groups for GroupKFold; got {n_groups}")

    cv = StratifiedGroupKFold(n_splits=eff_splits, shuffle=True, random_state=random_state)

    pipelines: dict[str, Pipeline] = {
        "Logistic Regression": build_logistic_regression_pipeline(random_state=random_state),
    }
    if is_xgboost_available():
        pipelines["XGBoost"] = build_xgboost_pipeline(random_state=random_state)

    comparison: dict[str, Any] = {}
    for name, pipe in pipelines.items():
        y_prob = cross_val_predict(pipe, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        comparison[name] = {
            "accuracy": round(float(accuracy_score(y, y_pred)), 4),
            "precision": round(float(precision_score(y, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y, y_prob)), 4),
            "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
        }

    return {
        "cv_strategy": f"StratifiedGroupKFold(n_splits={eff_splits}, shuffle=True, random_state={random_state})",
        "models": comparison,
        "xgboost_ran": "XGBoost" in pipelines,
    }


@dataclass
class TransparentFitScorer:
    """Non-learned, transparent weighted heuristic scorer used when ground-truth labels are absent.

    Re-normalizes feature weights across available (non-NaN) features for each pair
    so missing experience/education/skill signals are never fabricated as 0.0 or 1.0.
    Outputs ``heuristic_fit_score`` in [0, 1] — NOT a calibrated ML probability.
    """

    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_HEURISTIC_WEIGHTS))

    def __post_init__(self) -> None:
        unknown = set(self.weights.keys()) - set(MATCH_FEATURE_COLUMNS)
        if unknown:
            raise ValueError(f"Unknown feature weights: {sorted(unknown)}")
        if any(w < 0 for w in self.weights.values()) or sum(self.weights.values()) <= 0:
            raise ValueError("Weights must be non-negative and sum to a positive value.")

    def score_dataframe(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Compute transparent heuristic score and exact per-feature contributions."""
        out_rows: list[dict[str, Any]] = []
        for _, row in features_df[MATCH_FEATURE_COLUMNS].iterrows():
            avail = {col: float(row[col]) for col in MATCH_FEATURE_COLUMNS if pd.notna(row[col])}
            missing = [col for col in MATCH_FEATURE_COLUMNS if pd.isna(row[col])]

            weight_sum = sum(self.weights[c] for c in avail)
            rec: dict[str, Any] = {
                "n_features_available": len(avail),
                "missing_features": ", ".join(missing) if missing else "none",
            }
            if weight_sum <= 0:
                rec["heuristic_fit_score"] = np.nan
                for col in MATCH_FEATURE_COLUMNS:
                    rec[f"contrib_{col}"] = 0.0
                    rec[f"eff_weight_{col}"] = 0.0
            else:
                total = 0.0
                for col in MATCH_FEATURE_COLUMNS:
                    if col in avail:
                        eff_w = self.weights[col] / weight_sum
                        contrib = eff_w * avail[col]
                        total += contrib
                        rec[f"eff_weight_{col}"] = round(eff_w, 4)
                        rec[f"contrib_{col}"] = round(contrib, 4)
                    else:
                        rec[f"eff_weight_{col}"] = 0.0
                        rec[f"contrib_{col}"] = 0.0
                rec["heuristic_fit_score"] = round(float(total), 4)
            out_rows.append(rec)

        return pd.DataFrame(out_rows, index=features_df.index)


def required_labeled_dataset_schema() -> dict[str, Any]:
    """Document the minimum real labeled dataset required for supervised fit modeling."""
    return {
        "required_columns": [
            {"name": "resume_id", "type": "str", "description": "Unique candidate/resume identifier (used for GroupKFold to prevent leakage)."},
            {"name": "job_id", "type": "str", "description": "Unique job posting identifier (prefixed with source market)."},
            {"name": "source", "type": "str", "description": "Market source ('naukri' or 'linkedin')."},
            {"name": "label", "type": "int {0, 1}", "description": "Real recruiter decision: 1 = shortlisted/interviewed/hired, 0 = rejected/not shortlisted."},
        ],
        "recommended_optional_columns": [
            {"name": "stage", "type": "str", "description": "Pipeline stage (screened, interviewed, offered, hired, rejected)."},
            {"name": "decision_timestamp", "type": "datetime", "description": "Enables temporal train/test split to simulate production."},
            {"name": "reviewer_id", "type": "str", "description": "Allows inter-annotator agreement checks and bias auditing."},
        ],
        "minimum_guidance": (
            "Recommend at least 1,000+ labeled pairs across 100+ distinct candidates and 100+ distinct jobs, "
            "with both positive and negative outcomes per job family, evaluated using StratifiedGroupKFold "
            "by resume_id (or time-based split if timestamps are present)."
        ),
    }


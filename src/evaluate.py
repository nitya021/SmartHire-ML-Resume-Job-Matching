"""Unified, reusable evaluation utilities and consolidated report generator for SmartHire.

Covers all five project evaluation areas:
1. Resume Classifier (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix, Report)
2. Job Recommendation (Precision@K — strictly distinguishing ground-truth vs. proxy metrics)
3. Job Clustering (Inertia, Elbow sweep summary, Cosine Silhouette score)
4. Fit Predictor (Classification metrics ONLY when genuine ground-truth labels exist)
5. Salary Regression (MAE, RMSE, R² — ONLY when valid aligned targets & predictions exist)

Never fabricates labels, predictions, or unavailable metrics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.config import (
    CLASSIFIER_REPORT_JSON,
    CLUSTERING_REPORT_JSON,
    EVALUATION_REPORT_JSON,
    EVALUATION_REPORT_MD,
    FIT_PREDICTOR_REPORT_JSON,
    PROCESSED_RESUMES_PATH,
    PROJECT_ROOT,
    RECOMMENDER_REPORT_JSON,
)

# Consistent with notebooks/02_resume_classifier.ipynb
CLASSIFIER_TOKEN_PATTERN: str = r"(?i)(?:c\+\+|c#|\.net|[a-z][a-z0-9_+#.-]*[a-z0-9_+#]|[a-z])"


def _relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def evaluate_classification(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    *,
    y_score: np.ndarray | None = None,
    labels: list[Any] | None = None,
) -> dict[str, Any]:
    """Compute standard classification metrics including ROC-AUC where mathematically valid."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if len(yt) == 0 or len(yt) != len(yp):
        raise ValueError("y_true and y_pred must be non-empty and have the same length.")

    eff_labels = labels if labels is not None else sorted(np.unique(np.concatenate([yt, yp])).tolist())
    is_binary = len(eff_labels) == 2

    metrics: dict[str, Any] = {
        "n_samples": int(len(yt)),
        "n_classes": int(len(eff_labels)),
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "precision_macro": round(float(precision_score(yt, yp, labels=eff_labels, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(yt, yp, labels=eff_labels, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(yt, yp, labels=eff_labels, average="macro", zero_division=0)), 4),
        "precision_weighted": round(float(precision_score(yt, yp, labels=eff_labels, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(yt, yp, labels=eff_labels, average="weighted", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(yt, yp, labels=eff_labels, average="weighted", zero_division=0)), 4),
        "confusion_matrix_labels": [str(x) for x in eff_labels],
        "confusion_matrix": confusion_matrix(yt, yp, labels=eff_labels).tolist(),
        "classification_report": classification_report(
            yt, yp, labels=eff_labels, output_dict=True, zero_division=0
        ),
        "classification_report_text": classification_report(
            yt, yp, labels=eff_labels, zero_division=0
        ),
        "roc_auc": None,
        "roc_auc_ovr_macro": None,
        "roc_auc_ovr_weighted": None,
        "roc_auc_note": None,
    }

    if y_score is None:
        metrics["roc_auc_note"] = "Not computed: probability/decision scores (y_score) were not provided."
        return metrics

    scores = np.asarray(y_score)
    unique_true = np.unique(yt)
    if len(unique_true) < 2:
        metrics["roc_auc_note"] = "Not computed: fewer than 2 distinct true classes present."
        return metrics

    try:
        if is_binary:
            pos_scores = scores[:, 1] if scores.ndim == 2 else scores
            metrics["roc_auc"] = round(float(roc_auc_score(yt, pos_scores)), 4)
            metrics["roc_auc_note"] = "Binary ROC-AUC computed from positive-class scores."
        else:
            if scores.ndim != 2 or scores.shape[1] != len(eff_labels):
                metrics["roc_auc_note"] = (
                    f"Not computed: expected y_score shape ({len(yt)}, {len(eff_labels)}), got {scores.shape}."
                )
            elif len(unique_true) < len(eff_labels):
                metrics["roc_auc_note"] = (
                    "Not computed: not all classes appear in y_true for multi-class OvR ROC-AUC."
                )
            else:
                metrics["roc_auc_ovr_macro"] = round(
                    float(roc_auc_score(yt, scores, multi_class="ovr", average="macro", labels=eff_labels)), 4
                )
                metrics["roc_auc_ovr_weighted"] = round(
                    float(roc_auc_score(yt, scores, multi_class="ovr", average="weighted", labels=eff_labels)), 4
                )
                metrics["roc_auc_note"] = "Multi-class One-vs-Rest ROC-AUC computed from out-of-fold probabilities."
    except ValueError as exc:
        metrics["roc_auc_note"] = f"Not computed: {exc}"

    return metrics


def evaluate_resume_classifier_oof(resumes_path: Path = PROCESSED_RESUMES_PATH) -> dict[str, Any]:
    """Re-run leakage-free 3-fold stratified OOF evaluation for the selected Logistic Regression pipeline.

    Uses the exact pipeline settings from ``notebooks/02_resume_classifier.ipynb`` so
    out-of-fold probabilities and multi-class OvR ROC-AUC are computed rigorously
    without modifying the completed notebook or saved model artifacts.
    """
    df = pd.read_csv(resumes_path)
    X = df["Resume"].astype(str)
    y = df["Category"].astype(str)
    labels = sorted(y.unique().tolist())

    pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                    max_df=0.95,
                    token_pattern=CLASSIFIER_TOKEN_PATTERN,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    alpha=1.0,
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")
    oof_preds = np.asarray(labels)[np.argmax(oof_probs, axis=1)]

    metrics = evaluate_classification(y, oof_preds, y_score=oof_probs, labels=labels)
    metrics["model"] = "Logistic Regression (balanced, alpha=1.0)"
    metrics["cv_strategy"] = "StratifiedKFold(n_splits=3, shuffle=True, random_state=42)"
    metrics["dataset"] = _relative_path(resumes_path)
    return metrics


def precision_at_k(recommended_items: Sequence[Any], relevant_items: set[Any] | Sequence[Any], k: int) -> float | None:
    """Compute Precision@K for genuine ground-truth relevant items.

    Returns ``None`` when ``relevant_items`` is empty or ``k <= 0`` (never fabricates 0.0/1.0).
    """
    if k <= 0 or not relevant_items:
        return None
    rel_set = set(relevant_items)
    top_k = list(recommended_items)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in rel_set)
    return round(hits / len(top_k), 4)


def evaluate_clustering(
    X: Any,
    labels: Sequence[int],
    *,
    inertia: float | None = None,
    metric: str = "cosine",
    sample_size: int | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluate clustering quality using inertia (if provided) and Silhouette score."""
    lbl_arr = np.asarray(labels)
    n_samples = int(X.shape[0])
    unique_labels = np.unique(lbl_arr)
    n_clusters = int(len(unique_labels))
    counts = {str(int(c)): int((lbl_arr == c).sum()) for c in unique_labels}

    sil: float | None = None
    sil_note: str
    if n_clusters < 2 or n_clusters >= n_samples:
        sil_note = f"Not computed: need 2 <= n_clusters < n_samples (got n_clusters={n_clusters}, n_samples={n_samples})."
    else:
        eff_sample = sample_size if (sample_size is not None and sample_size < n_samples) else None
        sil = round(
            float(silhouette_score(X, lbl_arr, metric=metric, sample_size=eff_sample, random_state=random_state)),
            4,
        )
        sil_note = f"Silhouette computed with metric='{metric}'" + (
            f" on sample_size={eff_sample}." if eff_sample else f" on all {n_samples} rows."
        )

    return {
        "n_samples": n_samples,
        "n_clusters": n_clusters,
        "cluster_sizes": counts,
        "inertia": None if inertia is None else round(float(inertia), 2),
        "silhouette_score": sil,
        "silhouette_metric": metric,
        "silhouette_note": sil_note,
    }


def evaluate_fit_predictor(
    y_true: Sequence[int] | None = None,
    y_pred: Sequence[int] | None = None,
    *,
    y_score: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate a supervised fit predictor ONLY when genuine binary ground-truth labels exist."""
    if y_true is None or y_pred is None or len(y_true) == 0:
        return {
            "status": "unavailable",
            "reason": (
                "No genuine shortlisted/rejected/hired ground-truth labels exist in the SmartHire datasets. "
                "Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix are intentionally NOT computed."
            ),
            "metrics": None,
        }
    return {
        "status": "evaluated",
        "reason": "Computed on provided genuine binary ground-truth labels.",
        "metrics": evaluate_classification(y_true, y_pred, y_score=y_score, labels=[0, 1]),
    }


def evaluate_salary_regression(
    y_true: Sequence[float] | None = None,
    y_pred: Sequence[float] | None = None,
    *,
    currency: str | None = None,
) -> dict[str, Any]:
    """Evaluate salary regression using MAE, RMSE, and R² ONLY for valid aligned arrays."""
    if y_true is None or y_pred is None:
        return {
            "status": "unavailable",
            "currency": currency,
            "reason": (
                "No trained salary regression model predictions or unified target array exist in this project. "
                "Naukri INR payrate (72.4% undisclosed free-text) and LinkedIn USD normalized_salary (70.9% missing "
                "with extreme outliers) must not be pooled across currencies. MAE, RMSE, and R² are NOT computed."
            ),
            "metrics": None,
        }

    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred must have the same length.")

    valid = np.isfinite(yt) & np.isfinite(yp)
    n_valid = int(valid.sum())
    if n_valid < 2:
        return {
            "status": "unavailable",
            "currency": currency,
            "reason": f"Need at least 2 finite aligned (y_true, y_pred) pairs to compute R²; got {n_valid}.",
            "metrics": None,
        }

    yt_v, yp_v = yt[valid], yp[valid]
    mae = float(mean_absolute_error(yt_v, yp_v))
    rmse = float(np.sqrt(mean_squared_error(yt_v, yp_v)))
    r2 = float(r2_score(yt_v, yp_v))

    return {
        "status": "evaluated",
        "currency": currency,
        "reason": f"Evaluated on {n_valid} finite aligned pairs" + (f" ({currency})." if currency else "."),
        "metrics": {
            "n_samples": n_valid,
            "n_dropped_non_finite": int(len(yt) - n_valid),
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "r2": round(r2, 4),
        },
    }


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def generate_consolidated_evaluation_report(
    *,
    md_path: Path = EVALUATION_REPORT_MD,
    json_path: Path = EVALUATION_REPORT_JSON,
) -> dict[str, Any]:
    """Build and save the consolidated SmartHire evaluation report across all 5 components."""
    print("Computing out-of-fold Resume Classifier metrics (including multi-class OvR ROC-AUC)...")
    clf_oof = evaluate_resume_classifier_oof()
    clf_saved = _load_json_if_exists(CLASSIFIER_REPORT_JSON)
    rec_saved = _load_json_if_exists(RECOMMENDER_REPORT_JSON)
    clus_saved = _load_json_if_exists(CLUSTERING_REPORT_JSON)
    fit_saved = _load_json_if_exists(FIT_PREDICTOR_REPORT_JSON)

    # Fit predictor & salary regression honestly report 'unavailable' (no valid targets/predictions)
    fit_eval = evaluate_fit_predictor(y_true=None, y_pred=None)
    salary_eval = evaluate_salary_regression(y_true=None, y_pred=None)

    # Extract concise qualitative sample checks from saved recommender report
    qualitative_samples: dict[str, Any] = {}
    if rec_saved and "sample_recommendations" in rec_saved:
        for cat, mkt_map in rec_saved["sample_recommendations"].items():
            qualitative_samples[cat] = {}
            for src in ("naukri", "linkedin"):
                if src in mkt_map and mkt_map[src].get("top_5"):
                    top1 = mkt_map[src]["top_5"][0]
                    terms = [t["term"] for t in mkt_map[src].get("top1_overlapping_terms", [])[:6]]
                    qualitative_samples[cat][src] = {
                        "title": top1["title"],
                        "company": top1["company"],
                        "location": top1["location"],
                        "similarity_score": top1["similarity_score"],
                        "top_overlapping_terms": terms,
                    }

    summary: dict[str, Any] = {
        "resume_classifier": {
            "status": "evaluated",
            "selected_model": clf_oof["model"],
            "cv_strategy": clf_oof["cv_strategy"],
            "metrics": {
                "accuracy": clf_oof["accuracy"],
                "precision_macro": clf_oof["precision_macro"],
                "recall_macro": clf_oof["recall_macro"],
                "f1_macro": clf_oof["f1_macro"],
                "precision_weighted": clf_oof["precision_weighted"],
                "recall_weighted": clf_oof["recall_weighted"],
                "f1_weighted": clf_oof["f1_weighted"],
                "roc_auc_ovr_macro": clf_oof["roc_auc_ovr_macro"],
                "roc_auc_ovr_weighted": clf_oof["roc_auc_ovr_weighted"],
            },
            "roc_auc_note": clf_oof["roc_auc_note"],
            "confusion_matrix_labels": clf_oof["confusion_matrix_labels"],
            "confusion_matrix": clf_oof["confusion_matrix"],
            "classification_report": clf_oof["classification_report"],
            "saved_model_comparison": clf_saved.get("model_comparison") if clf_saved else None,
        },
        "job_recommender": {
            "ground_truth_precision_at_k": {
                "status": "unavailable",
                "reason": "No human-annotated (resume, job) relevance labels exist in the SmartHire datasets.",
            },
            "proxy_metrics_title_keyword": rec_saved.get("summary_by_market") if rec_saved else None,
            "proxy_note": (
                "Proxy Precision@5 / @10 use auditable word-boundary category-to-title regex matching "
                "(CATEGORY_TITLE_PATTERNS) — NOT ground-truth human relevance."
            ),
            "qualitative_top1_samples": qualitative_samples,
        },
        "clustering": {
            "selected_k": clus_saved.get("selected_k") if clus_saved else None,
            "elbow_silhouette_sweep": clus_saved.get("elbow_silhouette_sweep") if clus_saved else None,
            "apples_to_apples_n2500": clus_saved.get("apples_to_apples_comparison_n2500") if clus_saved else None,
            "topic_modeling_summary": {
                "lda": {
                    "perplexity": clus_saved["topic_modeling"]["lda"]["perplexity"],
                    "topic_diversity": clus_saved["topic_modeling"]["lda"]["topic_diversity"],
                },
                "nmf": {
                    "reconstruction_error": clus_saved["topic_modeling"]["nmf"]["reconstruction_error"],
                    "topic_diversity": clus_saved["topic_modeling"]["nmf"]["topic_diversity"],
                },
            }
            if clus_saved
            else None,
        },
        "fit_predictor": {
            **fit_eval,
            "feature_availability_pct_by_market": (
                fit_saved.get("feature_availability_pct_by_market") if fit_saved else None
            ),
        },
        "salary_regression": salary_eval,
        "limitations": [
            "Resume classifier CV uses only 166 unique resumes across 25 classes (smallest class PMO has 3 samples).",
            "Job recommender Precision@K uses a deterministic title-keyword proxy; no human-judged relevance labels exist.",
            "Clustering separates Naukri vs. LinkedIn template boilerplate strongly, yielding low cosine Silhouette scores.",
            "Fit predictor supervised metrics are unavailable because no real shortlisted/rejected/hired labels exist; xgboost is also not installed in .venv.",
            "Salary regression metrics (MAE, RMSE, R²) are unavailable because no salary regression model has been trained and INR/USD currencies cannot be pooled directly.",
        ],
    }

    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    # Build readable Markdown report
    cm_mis = int(np.sum(clf_oof["confusion_matrix"]) - np.trace(clf_oof["confusion_matrix"]))
    md_lines: list[str] = [
        "# SmartHire — Consolidated Model Evaluation Report",
        "",
        "Generated by [`src/evaluate.py`](../src/evaluate.py). No labels, predictions, or unavailable metrics were fabricated.",
        "",
        "## 1. Resume Classifier (3-Fold Stratified CV, Out-of-Fold)",
        "",
        f"- **Selected model:** `{clf_oof['model']}`",
        f"- **CV strategy:** `{clf_oof['cv_strategy']}` (TF-IDF fit inside each training fold)",
        f"- **Accuracy:** **`{clf_oof['accuracy']:.4f}`** ({cm_mis} / {clf_oof['n_samples']} misclassified)",
        f"- **Precision (macro / weighted):** `{clf_oof['precision_macro']:.4f}` / `{clf_oof['precision_weighted']:.4f}`",
        f"- **Recall (macro / weighted):** `{clf_oof['recall_macro']:.4f}` / `{clf_oof['recall_weighted']:.4f}`",
        f"- **F1-score (macro / weighted):** **`{clf_oof['f1_macro']:.4f}`** / `{clf_oof['f1_weighted']:.4f}`",
        f"- **ROC-AUC OvR (macro / weighted):** **`{clf_oof['roc_auc_ovr_macro']:.4f}`** / `{clf_oof['roc_auc_ovr_weighted']:.4f}`",
        f"- *Note:* {clf_oof['roc_auc_note']}",
        "",
        "### Classification Report (Out-of-Fold, n=166)",
        "",
        "```text",
        clf_oof["classification_report_text"].rstrip(),
        "```",
        "",
        "## 2. Job Recommendation Evaluation",
        "",
        "- **Ground-truth `Precision@K`:** **NOT AVAILABLE** — no human-annotated `(resume, job)` relevance labels exist.",
        "- **Title-Keyword Proxy `Precision@K`** (deterministic regex heuristic, **not** ground truth):",
        "",
    ]
    if rec_saved and "summary_by_market" in rec_saved:
        md_lines.extend([
            "| Market | Pool Size | Mean Top-1 Sim | Proxy P@5 | Proxy P@10 | Top-5 Coverage % |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for mkt, st in rec_saved["summary_by_market"].items():
            md_lines.append(
                f"| {mkt} | {st['pool_size']:,} | {st['mean_top1_similarity']:.4f} | "
                f"{st['mean_proxy_precision_at_5']:.4f} | {st['mean_proxy_precision_at_10']:.4f} | "
                f"{st['top5_catalog_coverage_pct']:.3f}% |"
            )

    md_lines.extend(["", "### Qualitative Top-1 Sample Checks", ""])
    for cat, m_dict in qualitative_samples.items():
        for src, info in m_dict.items():
            md_lines.append(
                f"- **{cat} [{src}]**: *{info['title']}* @ {info['company']} ({info['location']}) — "
                f"sim=`{info['similarity_score']:.4f}`; terms: `{', '.join(info['top_overlapping_terms'])}`"
            )

    md_lines.extend(["", "## 3. Clustering Evaluation", ""])
    if clus_saved:
        comp = clus_saved["apples_to_apples_comparison_n2500"]
        md_lines.extend([
            f"- **Selected `k`:** `{clus_saved['selected_k']}` (Elbow sweep `k=2..12`, `n=8,000` stratified sample)",
            f"- **K-Means Cosine Silhouette (`n=2,500`):** `{comp['kmeans_silhouette_cosine']:.4f}`",
            f"- **Ward Hierarchical Cosine Silhouette (`n=2,500`):** `{comp['hierarchical_silhouette_cosine']:.4f}`",
            f"- **Adjusted Rand Index (K-Means vs. Hierarchical):** `{comp['adjusted_rand_index']:.4f}`",
            "",
            "| k | Inertia | Cosine Silhouette |",
            "| ---: | ---: | ---: |",
        ])
        for row in clus_saved["elbow_silhouette_sweep"]:
            md_lines.append(f"| {row['k']} | {row['inertia']:,.2f} | {row['silhouette_cosine']:.4f} |")

    md_lines.extend([
        "",
        "## 4. Fit Predictor Evaluation",
        "",
        f"- **Status:** `{fit_eval['status'].upper()}`",
        f"- **Reason:** {fit_eval['reason']}",
        "- **Computed metrics:** `None` (no Accuracy, Precision, Recall, F1, ROC-AUC, or Confusion Matrix fabricated).",
        "",
        "## 5. Salary Regression Evaluation",
        "",
        f"- **Status:** `{salary_eval['status'].upper()}`",
        f"- **Reason:** {salary_eval['reason']}",
        "- **Computed metrics:** `None` (MAE, RMSE, and R² not fabricated).",
        "",
        "## 6. Consolidated Limitations",
        "",
    ])
    for lim in summary["limitations"]:
        md_lines.append(f"- {lim}")
    md_lines.append("")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved consolidated JSON: {_relative_path(json_path)}")
    print(f"Saved consolidated MD:   {_relative_path(md_path)}")
    return summary


if __name__ == "__main__":
    generate_consolidated_evaluation_report()


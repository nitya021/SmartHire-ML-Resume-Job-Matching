"""Reusable job clustering, dimensionality reduction, and topic modeling utilities.

Supports:
- K-Means clustering (with Elbow Method & cosine Silhouette evaluation)
- Hierarchical (Agglomerative) clustering for apples-to-apples comparison
- PCA & t-SNE 2D visualization embeddings (via TruncatedSVD for sparse TF-IDF)
- Representative prototype job extraction closest to each cluster centroid
- LDA (raw counts) and NMF (TF-IDF) topic modeling with diversity metrics
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import LatentDirichletAllocation, NMF, PCA, TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.pairwise import linear_kernel
from sklearn.preprocessing import normalize

from src.features.text_features import build_count_vectorizer


def filter_valid_descriptions(df: pd.DataFrame, *, min_chars: int = 20) -> tuple[pd.DataFrame, int]:
    """Drop missing, blank, or ultra-short descriptions (< ``min_chars`` chars)."""
    text_s = df["description"]
    valid_mask = text_s.notna() & (text_s.astype(str).str.strip().str.len() >= min_chars)
    filtered = df.loc[valid_mask].reset_index(drop=True).copy()
    return filtered, int((~valid_mask).sum())


def stratified_source_sample(
    df: pd.DataFrame,
    n_samples: int,
    *,
    source_col: str = "source",
    random_state: int = 42,
) -> pd.DataFrame:
    """Draw a reproducible stratified sample preserving market source proportions."""
    if n_samples >= len(df):
        return df.reset_index(drop=True).copy()

    rng = np.random.default_rng(random_state)
    total = len(df)
    parts: list[pd.DataFrame] = []
    source_counts = df[source_col].value_counts()

    allocated = 0
    sources_sorted = source_counts.index.tolist()
    for i, src in enumerate(sources_sorted):
        group = df.loc[df[source_col] == src]
        if i == len(sources_sorted) - 1:
            take = min(len(group), n_samples - allocated)
        else:
            take = min(len(group), max(1, int(round(n_samples * (len(group) / total)))))
            allocated += take
        chosen = rng.choice(group.index.to_numpy(), size=take, replace=False)
        parts.append(df.loc[chosen])

    sampled = pd.concat(parts, axis=0).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return sampled


def evaluate_kmeans_k_range(
    X_tfidf: Any,
    k_values: list[int],
    *,
    random_state: int = 42,
    silhouette_sample_size: int = 2500,
    n_init: int = 10,
) -> pd.DataFrame:
    """Run K-Means across ``k_values`` recording inertia and cosine Silhouette score."""
    rows: list[dict[str, Any]] = []
    sample_n = min(silhouette_sample_size, X_tfidf.shape[0])

    for k in k_values:
        km = KMeans(n_clusters=k, n_init=n_init, random_state=random_state)
        labels = km.fit_predict(X_tfidf)
        sil = float(
            silhouette_score(
                X_tfidf,
                labels,
                metric="cosine",
                sample_size=sample_n if sample_n < X_tfidf.shape[0] else None,
                random_state=random_state,
            )
        )
        rows.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette_cosine": round(sil, 4),
            }
        )
    return pd.DataFrame(rows)


def fit_kmeans(
    X_tfidf: Any,
    n_clusters: int,
    *,
    random_state: int = 42,
    n_init: int = 10,
) -> tuple[KMeans, np.ndarray]:
    """Fit K-Means on TF-IDF features and return (model, labels)."""
    km = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)
    labels = km.fit_predict(X_tfidf)
    return km, labels


def fit_hierarchical(
    X_dense_norm: np.ndarray,
    n_clusters: int,
    *,
    linkage: str = "ward",
) -> tuple[AgglomerativeClustering, np.ndarray]:
    """Fit Agglomerative (Hierarchical) clustering on L2-normalized dense embeddings."""
    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = agg.fit_predict(X_dense_norm)
    return agg, labels


def compare_clusterings(
    X_tfidf_sub: Any,
    kmeans_labels: np.ndarray,
    hier_labels: np.ndarray,
) -> dict[str, float]:
    """Compare K-Means and Hierarchical labels apples-to-apples on the identical subset."""
    return {
        "kmeans_silhouette_cosine": round(float(silhouette_score(X_tfidf_sub, kmeans_labels, metric="cosine")), 4),
        "hierarchical_silhouette_cosine": round(float(silhouette_score(X_tfidf_sub, hier_labels, metric="cosine")), 4),
        "adjusted_rand_index": round(float(adjusted_rand_score(kmeans_labels, hier_labels)), 4),
    }


def reduce_for_visualization(
    X_tfidf: Any,
    *,
    n_svd: int = 50,
    perplexity: float = 30.0,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute TruncatedSVD embeddings (L2-normalized), 2D PCA, and 2D t-SNE projections."""
    svd = TruncatedSVD(n_components=n_svd, random_state=random_state)
    X_svd = svd.fit_transform(X_tfidf)
    X_svd_norm = normalize(X_svd, norm="l2")

    pca = PCA(n_components=2, random_state=random_state)
    X_pca = pca.fit_transform(X_svd_norm)

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    )
    X_tsne = tsne.fit_transform(X_svd_norm)

    return {
        "X_svd_norm": X_svd_norm,
        "X_pca_2d": X_pca,
        "X_tsne_2d": X_tsne,
        "svd_explained_variance_sum": round(float(svd.explained_variance_ratio_.sum()), 4),
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
    }


def get_cluster_top_terms(
    centers: np.ndarray,
    feature_names: np.ndarray,
    *,
    top_n: int = 10,
) -> dict[int, list[str]]:
    """Return top weighted terms for each K-Means cluster centroid."""
    top_terms: dict[int, list[str]] = {}
    for cid in range(centers.shape[0]):
        order = np.argsort(centers[cid])[::-1][:top_n]
        top_terms[int(cid)] = [str(feature_names[i]) for i in order]
    return top_terms


def get_representative_jobs(
    df: pd.DataFrame,
    labels: np.ndarray,
    X_tfidf: Any,
    centroids: np.ndarray,
    *,
    n_per_cluster: int = 3,
    desc_preview_chars: int = 200,
) -> dict[int, list[dict[str, Any]]]:
    """Select the jobs closest (highest cosine similarity) to each cluster centroid."""
    centroids_norm = normalize(centroids, norm="l2")
    reps: dict[int, list[dict[str, Any]]] = {}

    for cid in sorted(np.unique(labels).tolist()):
        member_idx = np.flatnonzero(labels == cid)
        if len(member_idx) == 0:
            reps[int(cid)] = []
            continue
        sims = linear_kernel(X_tfidf[member_idx], centroids_norm[cid : cid + 1]).ravel()
        top_local = np.argsort(sims)[::-1][:n_per_cluster]
        items: list[dict[str, Any]] = []
        for pos in top_local:
            row = df.iloc[int(member_idx[pos])]
            desc = str(row["description"])
            items.append(
                {
                    "source": str(row["source"]),
                    "title": str(row["title"]),
                    "company": None if pd.isna(row["company"]) else str(row["company"]),
                    "location": None if pd.isna(row["location"]) else str(row["location"]),
                    "centroid_similarity": round(float(sims[pos]), 4),
                    "description_preview": desc[:desc_preview_chars] + ("..." if len(desc) > desc_preview_chars else ""),
                }
            )
        reps[int(cid)] = items
    return reps


def topic_diversity_score(topics_terms: list[list[str]]) -> float:
    """Fraction of unique words across all topics' top-N term lists (higher = less overlap)."""
    all_terms = [t for terms in topics_terms for t in terms]
    if not all_terms:
        return 0.0
    return round(len(set(all_terms)) / len(all_terms), 4)


def fit_lda_topics(
    texts: list[str],
    *,
    n_topics: int = 8,
    n_top_words: int = 12,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit LDA on raw term counts (statistically appropriate for LDA)."""
    cvec = build_count_vectorizer()
    X_counts = cvec.fit_transform(texts)
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=10,
        learning_method="online",
        random_state=random_state,
        n_jobs=-1,
    )
    doc_topics = lda.fit_transform(X_counts)
    vocab = cvec.get_feature_names_out()

    topics: list[dict[str, Any]] = []
    terms_lists: list[list[str]] = []
    dominant = np.argmax(doc_topics, axis=1)
    for tid, comp in enumerate(lda.components_):
        top_idx = np.argsort(comp)[::-1][:n_top_words]
        words = [str(vocab[i]) for i in top_idx]
        weights = [round(float(comp[i]), 2) for i in top_idx]
        terms_lists.append(words)
        topics.append(
            {
                "topic_id": int(tid),
                "dominant_doc_count": int((dominant == tid).sum()),
                "top_terms": words,
                "top_weights": weights,
            }
        )

    return {
        "model": lda,
        "vectorizer": cvec,
        "doc_topics": doc_topics,
        "dominant_topics": dominant,
        "vocab_size": int(len(vocab)),
        "perplexity": round(float(lda.perplexity(X_counts)), 2),
        "topic_diversity": topic_diversity_score(terms_lists),
        "topics": topics,
    }


def fit_nmf_topics(
    X_tfidf: Any,
    feature_names: np.ndarray,
    *,
    n_topics: int = 8,
    n_top_words: int = 12,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit NMF on TF-IDF features using NNDSVDA initialization."""
    nmf = NMF(
        n_components=n_topics,
        init="nndsvda",
        max_iter=300,
        random_state=random_state,
    )
    W = nmf.fit_transform(X_tfidf)
    dominant = np.argmax(W, axis=1)

    topics: list[dict[str, Any]] = []
    terms_lists: list[list[str]] = []
    for tid, comp in enumerate(nmf.components_):
        top_idx = np.argsort(comp)[::-1][:n_top_words]
        words = [str(feature_names[i]) for i in top_idx]
        weights = [round(float(comp[i]), 4) for i in top_idx]
        terms_lists.append(words)
        topics.append(
            {
                "topic_id": int(tid),
                "dominant_doc_count": int((dominant == tid).sum()),
                "top_terms": words,
                "top_weights": weights,
            }
        )

    return {
        "model": nmf,
        "doc_topics": W,
        "dominant_topics": dominant,
        "reconstruction_error": round(float(nmf.reconstruction_err_), 2),
        "topic_diversity": topic_diversity_score(terms_lists),
        "topics": topics,
    }


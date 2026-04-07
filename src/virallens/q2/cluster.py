from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans


@dataclass(frozen=True)
class ClusterResult:
    labels: np.ndarray
    n_clusters: int


def cluster_embeddings(emb: np.ndarray, n_clusters: int) -> ClusterResult:
    if emb.ndim != 2:
        raise ValueError("Expected 2D embedding matrix.")
    if emb.shape[0] < 2:
        raise ValueError("Need at least 2 documents to cluster.")
    n_clusters = max(2, min(int(n_clusters), emb.shape[0]))
    km = KMeans(n_clusters=n_clusters, n_init="auto", random_state=42)
    labels = km.fit_predict(emb)
    return ClusterResult(labels=labels.astype(int), n_clusters=n_clusters)


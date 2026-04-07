from __future__ import annotations

import numpy as np
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score


def evaluate_embeddings(emb: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """
    Traditional clustering separation metrics.
    """
    if emb.shape[0] != labels.shape[0]:
        raise ValueError("emb and labels must have same number of rows.")
    # Metrics require at least 2 clusters
    unique = np.unique(labels)
    if unique.size < 2:
        return {"silhouette": float("nan"), "davies_bouldin": float("nan"), "calinski_harabasz": float("nan")}

    return {
        "silhouette": float(silhouette_score(emb, labels)),
        "davies_bouldin": float(davies_bouldin_score(emb, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(emb, labels)),
    }


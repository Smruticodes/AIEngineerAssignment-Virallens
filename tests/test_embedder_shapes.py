from __future__ import annotations

import numpy as np

from virallens.q2.cluster import cluster_embeddings
from virallens.q2.evaluate import evaluate_embeddings


def test_cluster_and_evaluate_shapes() -> None:
    emb = np.random.RandomState(0).randn(10, 16).astype(np.float32)
    clustered = cluster_embeddings(emb, n_clusters=3)
    assert clustered.labels.shape == (10,)
    metrics = evaluate_embeddings(emb, clustered.labels)
    assert set(metrics.keys()) == {"silhouette", "davies_bouldin", "calinski_harabasz"}


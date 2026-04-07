from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import umap


def save_umap_plot(emb: np.ndarray, labels: np.ndarray, out_path: Path) -> None:
    reducer = umap.UMAP(n_neighbors=min(15, max(2, emb.shape[0] - 1)), min_dist=0.1, random_state=42)
    coords = reducer.fit_transform(emb)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=30, alpha=0.9)
    plt.title("UMAP projection (colored by cluster)")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.colorbar(scatter, label="cluster")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


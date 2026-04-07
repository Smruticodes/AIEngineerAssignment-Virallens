from __future__ import annotations

from pathlib import Path
from typing import Any

from virallens.config import get_settings
from virallens.logging import get_logger
from virallens.q2.baseline_embedder import embed_with_baseline
from virallens.q2.cluster import cluster_embeddings
from virallens.q2.domain_embedder import DomainEmbedder, train_domain_embedder
from virallens.q2.evaluate import evaluate_embeddings
from virallens.q2.preprocess import load_corpus_texts
from virallens.q2.viz import save_umap_plot


def run_q2_all(out_dir: Path) -> dict[str, Any]:
    settings = get_settings()
    log = get_logger(component="q2")
    out_dir.mkdir(parents=True, exist_ok=True)

    texts, doc_ids = load_corpus_texts(settings.data_dir)
    if not texts:
        raise FileNotFoundError(f"No supported text extracted from: {settings.data_dir}")

    domain_model: DomainEmbedder = train_domain_embedder(
        texts=texts,
        out_dir=out_dir / "domain_embedder",
        vector_size=settings.domain_embedder_vector_size,
        window=settings.domain_embedder_window,
        min_count=settings.domain_embedder_min_count,
    )
    domain_emb = domain_model.embed_documents(texts)

    baseline_emb = embed_with_baseline(texts=texts, model_name=settings.baseline_embedder_model)

    # Clustering (same algorithm/params for comparability)
    domain_cluster = cluster_embeddings(domain_emb, n_clusters=min(8, max(2, len(texts) // 2)))
    baseline_cluster = cluster_embeddings(baseline_emb, n_clusters=domain_cluster.n_clusters)

    # Metrics
    domain_eval = evaluate_embeddings(domain_emb, labels=domain_cluster.labels)
    baseline_eval = evaluate_embeddings(baseline_emb, labels=baseline_cluster.labels)

    # Visuals
    save_umap_plot(domain_emb, labels=domain_cluster.labels, out_path=out_dir / "domain_umap.png")
    save_umap_plot(
        baseline_emb, labels=baseline_cluster.labels, out_path=out_dir / "baseline_umap.png"
    )

    log.info(
        "q2.metrics",
        domain=domain_eval,
        baseline=baseline_eval,
        n_docs=len(texts),
    )

    return {
        "n_docs": len(texts),
        "doc_ids": doc_ids,
        "domain": {
            "n_clusters": domain_cluster.n_clusters,
            "metrics": domain_eval,
        },
        "baseline": {
            "n_clusters": baseline_cluster.n_clusters,
            "metrics": baseline_eval,
        },
    }


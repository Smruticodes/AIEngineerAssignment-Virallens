# Q2 — Domain-specific embedder summary

## What was built

- **Domain embedder**: FastText (skip-gram) trained on the text extracted from the PDFs in `data/`, then converted into **document vectors** using **TF‑IDF weighted pooling** over the learned word vectors.
- **Baseline embedder**: `sentence-transformers/all-MiniLM-L6-v2` document embeddings.
- **Clustering**: KMeans with the same number of clusters for both embedding sets.
- **Evaluation**: silhouette score, Davies–Bouldin index, and Calinski–Harabasz score.
- **Visualizations**: UMAP projection plots for domain vs baseline embeddings.

## Results (from `artifacts/q2/report.json`)

This run used **5 documents** and **2 clusters**.

- **Domain embedder**
  - silhouette: **0.2890**
  - Davies–Bouldin: **0.4259** (lower is better)
  - Calinski–Harabasz: **3.2086** (higher is better)
- **Baseline embedder**
  - silhouette: **0.1362**
  - Davies–Bouldin: **0.5935**
  - Calinski–Harabasz: **1.6812**

## Interpretation

- On this small corpus, the **domain embedder shows better cluster separation** than the baseline across all three metrics (higher silhouette/CH, lower DB). This is consistent with the idea that a corpus-trained embedder can better reflect domain term usage and document-specific jargon.
- Because the dataset is small (5 PDFs) and long-form (legal-style PDFs), clustering quality is sensitive to:
  - PDF text extraction quality (headers/footers, broken words)
  - how much each PDF covers overlapping topics
  - the number of clusters chosen

## Challenges / limitations

- **Small sample size**: traditional clustering metrics can be noisy with only a handful of documents.
- **PDF extraction noise**: legal PDFs often contain formatting artifacts that can affect tokenization and TF‑IDF weights.
- **Compute / downloads**: the baseline embedder may require a model download on first run (HuggingFace Hub).

## Repro steps

```bash
PYTHONPATH=src .venv/bin/python -m virallens.main q2 --run-all --out-dir artifacts/q2
```


from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from virallens.logging import get_logger


def embed_with_baseline(texts: list[str], model_name: str) -> np.ndarray:
    log = get_logger(component="q2.baseline_embedder")
    model = SentenceTransformer(model_name)
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    arr = np.asarray(emb, dtype=np.float32)
    log.info("embedded", n_docs=len(texts), dim=int(arr.shape[1]), model=model_name)
    return arr


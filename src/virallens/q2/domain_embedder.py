from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from gensim.models import FastText
from sklearn.feature_extraction.text import TfidfVectorizer

from virallens.logging import get_logger
from virallens.q2.preprocess import simple_tokenize


@dataclass(frozen=True)
class DomainEmbedder:
    model: FastText
    tfidf: TfidfVectorizer

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """
        Compute doc vectors by TF-IDF weighted pooling of word vectors.
        """
        log = get_logger(component="q2.domain_embedder")
        vocab = set(self.model.wv.index_to_key)

        X = self.tfidf.transform(texts)
        feature_names = np.array(self.tfidf.get_feature_names_out())

        doc_vecs = np.zeros((X.shape[0], self.model.vector_size), dtype=np.float32)

        for i in range(X.shape[0]):
            row = X.getrow(i)
            if row.nnz == 0:
                continue
            terms = feature_names[row.indices]
            weights = row.data.astype(np.float32)
            wsum = float(weights.sum())
            if wsum <= 0:
                continue
            v = np.zeros((self.model.vector_size,), dtype=np.float32)
            used = 0
            for term, w in zip(terms, weights, strict=False):
                if term in vocab:
                    v += (w / wsum) * self.model.wv[term]
                    used += 1
            if used:
                doc_vecs[i] = v

        log.info("embedded", n_docs=X.shape[0], dim=int(doc_vecs.shape[1]))
        return doc_vecs


def train_domain_embedder(
    texts: list[str],
    out_dir: Path,
    vector_size: int,
    window: int,
    min_count: int,
) -> DomainEmbedder:
    """
    Train a domain-specific embedder using FastText skip-gram on the corpus.

    We also fit a TF-IDF vectorizer to pool word vectors into document vectors.
    """
    log = get_logger(component="q2.train")
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenized = [simple_tokenize(t) for t in texts]
    tokenized = [toks for toks in tokenized if toks]
    if not tokenized:
        raise ValueError("No tokenized text available to train domain embedder.")

    model = FastText(
        sentences=tokenized,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=2,
        sg=1,  # skip-gram
        epochs=10,
    )

    tfidf = TfidfVectorizer(
        tokenizer=simple_tokenize,
        preprocessor=None,
        token_pattern=None,
        max_features=50000,
        ngram_range=(1, 2),
    )
    tfidf.fit(texts)

    model_path = out_dir / "fasttext.model"
    tfidf_path = out_dir / "tfidf_vocab.txt"
    model.save(str(model_path))
    tfidf_path.write_text("\n".join(tfidf.get_feature_names_out()), encoding="utf-8")

    log.info(
        "trained",
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        vocab_size=len(model.wv.index_to_key),
    )
    return DomainEmbedder(model=model, tfidf=tfidf)


from __future__ import annotations

import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader


_whitespace_re = re.compile(r"\s+")


def _normalize_text(t: str) -> str:
    t = t.replace("\u00ad", "")  # soft hyphen
    t = _whitespace_re.sub(" ", t)
    return t.strip()


def load_corpus_texts(data_dir: Path) -> tuple[list[str], list[str]]:
    """
    Extract plain texts from PDFs in data_dir.

    Returns:
      texts: list of document texts (one per source file)
      doc_ids: stable ids (file paths as strings)
    """
    texts: list[str] = []
    doc_ids: list[str] = []

    for p in sorted(data_dir.rglob("*.pdf")):
        loader = PyPDFLoader(str(p))
        pages = loader.load()
        joined = "\n".join(d.page_content for d in pages)
        norm = _normalize_text(joined)
        if norm:
            texts.append(norm)
            doc_ids.append(str(p))
    return texts, doc_ids


def simple_tokenize(text: str) -> list[str]:
    # Keep it simple + robust for legal PDFs
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = _whitespace_re.sub(" ", text).strip()
    return [t for t in text.split(" ") if t]


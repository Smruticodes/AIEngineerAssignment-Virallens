from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

from virallens.logging import get_logger


@dataclass(frozen=True)
class LoadedDocs:
    documents: list[Document]
    skipped_files: list[str]


def iter_source_files(data_dir: Path) -> Iterable[Path]:
    for p in sorted(data_dir.rglob("*")):
        if p.is_file():
            yield p


def load_documents(data_dir: Path) -> LoadedDocs:
    """
    Load documents from disk into LangChain Document objects.

    Currently supports:
    - PDF via PyPDFLoader (pypdf)
    """
    log = get_logger(component="rag.loaders")
    documents: list[Document] = []
    skipped: list[str] = []

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    for path in iter_source_files(data_dir):
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                loader = PyPDFLoader(str(path))
                docs = loader.load()
                # Normalize metadata for citations
                for d in docs:
                    d.metadata = dict(d.metadata or {})
                    d.metadata.setdefault("source", str(path))
                documents.extend(docs)
            else:
                skipped.append(str(path))
        except Exception as e:  # noqa: BLE001 (file parse errors are expected)
            log.warning("load_failed", path=str(path), error=str(e))
            skipped.append(str(path))

    if not documents:
        log.warning("no_documents_loaded", data_dir=str(data_dir), skipped_count=len(skipped))

    return LoadedDocs(documents=documents, skipped_files=skipped)


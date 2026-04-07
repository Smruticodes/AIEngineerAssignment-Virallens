from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int
    chunk_overlap: int


def chunk_documents(docs: list[Document], cfg: ChunkingConfig) -> list[Document]:
    """
    Chunk documents with stable metadata suitable for citation.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    # Ensure each chunk has minimal metadata for citations
    for i, d in enumerate(chunks):
        d.metadata = dict(d.metadata or {})
        d.metadata.setdefault("chunk_id", i)
        d.metadata.setdefault("page", d.metadata.get("page", None))

    return chunks


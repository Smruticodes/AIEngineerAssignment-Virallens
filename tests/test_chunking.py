from __future__ import annotations

from langchain_core.documents import Document

from virallens.rag.chunking import ChunkingConfig, chunk_documents


def test_chunk_documents_adds_metadata() -> None:
    docs = [Document(page_content="hello world " * 200, metadata={"source": "x.pdf", "page": 1})]
    chunks = chunk_documents(docs, ChunkingConfig(chunk_size=200, chunk_overlap=20))
    assert len(chunks) >= 2
    assert all("chunk_id" in c.metadata for c in chunks)
    assert all("source" in c.metadata for c in chunks)


from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS


@dataclass(frozen=True)
class RetrievedContext:
    docs: list[Document]


def retrieve(store: FAISS, query: str, k: int) -> RetrievedContext:
    docs = store.similarity_search(query, k=k)
    return RetrievedContext(docs=docs)


def format_context_for_llm(ctx: RetrievedContext, max_chars: int = 12000) -> str:
    """
    Format retrieved docs into a single context string with lightweight citations.
    """
    parts: list[str] = []
    total = 0
    for d in ctx.docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", None)
        chunk_id = d.metadata.get("chunk_id", None)
        cite = f"source={src} page={page} chunk={chunk_id}"
        text = d.page_content.strip()
        block = f"[{cite}]\n{text}\n"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n---\n".join(parts)


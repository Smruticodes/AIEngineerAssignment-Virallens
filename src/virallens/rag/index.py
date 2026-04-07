from __future__ import annotations

from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.vectorstores import VectorStore

from virallens.config import get_settings
from virallens.logging import get_logger
from virallens.rag.chunking import ChunkingConfig, chunk_documents
from virallens.rag.loaders import load_documents


def _embeddings() -> HuggingFaceEmbeddings:
    # Small, local model to avoid external embedding APIs for indexing.
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def build_or_load_vector_index(force_rebuild: bool) -> VectorStore:
    settings = get_settings()
    log = get_logger(component="rag.index")

    index_dir: Path = settings.vector_index_dir
    index_dir.mkdir(parents=True, exist_ok=True)

    if not force_rebuild:
        try:
            store = FAISS.load_local(
                folder_path=str(index_dir),
                embeddings=_embeddings(),
                # FAISS stores docstore/index metadata via pickle.
                # We only ever load a locally-created index under artifacts/, so this is safe here.
                allow_dangerous_deserialization=True,
            )
            log.info("index_loaded", index_dir=str(index_dir))
            return store
        except Exception as e:  # noqa: BLE001
            log.warning("index_load_failed_rebuilding", index_dir=str(index_dir), error=str(e))

    loaded = load_documents(settings.data_dir)
    cfg = ChunkingConfig(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    chunks = chunk_documents(loaded.documents, cfg)
    if not chunks:
        raise FileNotFoundError(f"No documents loaded from {settings.data_dir}.")

    store = FAISS.from_documents(chunks, embedding=_embeddings())
    store.save_local(str(index_dir))
    log.info(
        "index_built",
        index_dir=str(index_dir),
        n_docs=len(loaded.documents),
        n_chunks=len(chunks),
        skipped=len(loaded.skipped_files),
    )
    return store


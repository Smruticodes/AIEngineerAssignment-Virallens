# Resources dump (raw)

This is a raw dump of the main resources referenced/used by the implementation.

## Models

- **Groq chat model** (configurable via `.env` / `src/virallens/config.py`)
  - Default: `llama-3.1-8b-instant`
- **Baseline embedding model**
  - `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace)

## Libraries / frameworks

- **LangChain**
  - used for document loaders and LLM wrappers
- **LangGraph**
  - used for the multi-node orchestration graph
- **DeepAgents**
  - used as an agent harness (with safe fallback to direct Groq calls if unavailable)
- **FAISS**
  - local vector index persistence under `artifacts/rag_index/`
- **PyPDF**
  - PDF text extraction (via LangChain `PyPDFLoader`)
- **Gensim**
  - FastText training for the domain embedder
- **scikit-learn**
  - KMeans clustering + clustering metrics (silhouette, Davies–Bouldin, Calinski–Harabasz)
- **UMAP**
  - 2D projection plots for embedding visualization

## Documentation links

- LangGraph: `https://github.com/langchain-ai/langgraph`
- LangChain: `https://python.langchain.com/`
- DeepAgents: `https://github.com/langchain-ai/deepagents`
- Groq API docs: `https://console.groq.com/docs`
- Sentence-Transformers: `https://www.sbert.net/`
- HuggingFace model page: `https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2`
- FAISS: `https://github.com/facebookresearch/faiss`
- Gensim FastText: `https://radimrehurek.com/gensim/models/fasttext.html`
- scikit-learn clustering metrics:
  - silhouette: `https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html`
  - Davies–Bouldin: `https://scikit-learn.org/stable/modules/generated/sklearn.metrics.davies_bouldin_score.html`
  - Calinski–Harabasz: `https://scikit-learn.org/stable/modules/generated/sklearn.metrics.calinski_harabasz_score.html`
- UMAP: `https://umap-learn.readthedocs.io/`


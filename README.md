# Virallens — AI Engineer Assignment

This repo implements:

- **Q1**: Multi-agent RAG orchestration using **LangChain**, **LangGraph**, and **DeepAgents**, grounded on local files in `data/`.
- **Q2**: A **domain-specific embedder** trained on the same documents, with clustering + metrics + visualizations and a comparison vs a baseline embedder.

No frontend is required. A sample main entrypoint with required function calls is provided.

## Requirements

- Python **3.11+**
- A Groq API key for Q1: `GROQ_API_KEY`

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Environment variables (`.env`)

Create/edit `.env` at repo root (recommended):

```bash
GROQ_API_KEY=...
# Optional (reduces HF Hub warnings / speeds downloads)
HF_TOKEN=...
```

### `src/` layout note

This repo uses a `src/` layout, so run commands using **either**:

- **Option A (quick)**: prefix commands with `PYTHONPATH=src`
- **Option B (clean)**: install the package into your venv:

```bash
pip install -e .
```

## Data

Place source documents under `data/`. This repo currently supports `.pdf` ingestion (via `pypdf`).

## Run

Show CLI help (all commands/options):

```bash
PYTHONPATH=src python -m virallens.main --help
```

### Q1: Multi-agent RAG

Build (first time):

```bash
PYTHONPATH=src python -m virallens.main rag --build-index
```

Ask a question:

```bash
PYTHONPATH=src python -m virallens.main rag --question "Summarize the key issues across the documents."
```

### Q2: Domain embedder + clustering

Run the full pipeline (train domain embedder, compute baseline, cluster, metrics, plots):

```bash
PYTHONPATH=src python -m virallens.main q2 --run-all
```

Artifacts are written under `artifacts/` (embeddings, clustering labels, plots, run metadata).

### Q2 deliverables

- **Summary**: see `docs/q2_summary.md`
- **Raw dump of resources referenced**: see `docs/resources_dump.md`

## Agent roles (Q1)

- **RouterAgent**: decides whether retrieval is needed and sets retrieval parameters.
- **RetrieverAgent**: performs retrieval over local vector store; returns passages with citations.
- **AnswerAgent**: drafts a grounded answer based on retrieved passages only.
- **VerifierAgent**: checks grounding/citations and can request a re-retrieve or rewrite.

## LangGraph flow (Q1)

```mermaid
flowchart TD
  userQuery[UserQuery] --> route[RouterNode]
  route -->|"needs_retrieval"| retrieve[RetrieveNode]
  route -->|"no_retrieval"| answer[AnswerNode]
  retrieve --> answer
  answer --> verify[VerifierNode]
  verify -->|"grounded"| endNode[End]
  verify -->|"needs_more_context"| retrieve
  verify -->|"rewrite"| answer
```

## DeepAgents flow (Q1)

Each role is implemented as a DeepAgents agent with limited tool access and invoked from LangGraph nodes.

## Docker

```bash
docker build -t virallens .
docker run --rm --env-file .env -v "$PWD/data:/app/data" virallens rag --question "What are these documents about?"
```

If you see `permission denied while trying to connect to the Docker daemon socket`, either run with `sudo docker ...` or add your user to the Docker group (Linux).


from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from virallens.config import get_settings
from virallens.logging import configure_logging, get_logger
from virallens.rag.graph import build_rag_graph
from virallens.rag.index import build_or_load_vector_index

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def rag(
    question: Optional[str] = typer.Option(None, "--question", "-q"),
    build_index: bool = typer.Option(False, "--build-index"),
) -> None:
    """
    Q1: Multi-agent RAG over local documents in data/.
    """
    configure_logging()
    log = get_logger(component="cli", command="rag")
    settings = get_settings()
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)

    if build_index:
        build_or_load_vector_index(force_rebuild=True)
        log.info("rag.index_built", index_dir=str(settings.vector_index_dir))

    if not question:
        typer.echo("No question provided. Use --question \"...\" or --build-index.")
        raise typer.Exit(code=0)

    build_or_load_vector_index(force_rebuild=False)
    graph = build_rag_graph()
    result = graph.invoke({"query": question})
    typer.echo(result["final"])


@app.command("q2")
def q2(
    run_all: bool = typer.Option(False, "--run-all"),
    out_dir: Path = typer.Option(Path("artifacts/q2"), "--out-dir"),
) -> None:
    """
    Q2: Domain embedder training + baseline comparison + clustering + metrics + visuals.
    """
    configure_logging()
    log = get_logger(component="cli", command="q2")

    if not run_all:
        typer.echo("Use --run-all to execute the full Q2 pipeline.")
        raise typer.Exit(code=0)

    from virallens.q2.pipeline import run_q2_all

    report = run_q2_all(out_dir=out_dir)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("q2.complete", out_dir=str(out_dir))
    typer.echo(f"Wrote Q2 artifacts to: {out_dir}")


if __name__ == "__main__":
    app()


from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from virallens.config import get_settings
from virallens.logging import get_logger
from virallens.rag.agents import answer_agent, router_agent, verifier_agent
from virallens.rag.index import build_or_load_vector_index
from virallens.rag.retrieval import format_context_for_llm, retrieve


class RagState(TypedDict, total=False):
    query: str
    retrieval_needed: bool
    context: str
    draft: str
    final: str
    attempts: int
    errors: list[str]


@dataclass(frozen=True)
class RagGraph:
    _compiled: Any

    def invoke(self, inp: dict[str, Any]) -> RagState:
        return self._compiled.invoke(inp)


def build_rag_graph() -> RagGraph:
    settings = get_settings()
    log = get_logger(component="rag.graph")

    def route_node(state: RagState) -> RagState:
        q = state["query"]
        need = router_agent(q)
        return {**state, "retrieval_needed": need, "attempts": 0}

    def retrieve_node(state: RagState) -> RagState:
        store = build_or_load_vector_index(force_rebuild=False)
        ctx = retrieve(store, state["query"], k=settings.retriever_k)
        return {**state, "context": format_context_for_llm(ctx)}

    def answer_node(state: RagState) -> RagState:
        context = state.get("context", "")
        draft = answer_agent(query=state["query"], context=context)
        return {**state, "draft": draft}

    def verify_node(state: RagState) -> RagState:
        attempts = int(state.get("attempts", 0)) + 1
        verdict = verifier_agent(
            query=state["query"],
            draft=state.get("draft", ""),
            context=state.get("context", ""),
        )
        verdict_upper = verdict.strip().upper()
        log.info("verdict", verdict=verdict_upper, attempts=attempts)

        if verdict_upper.startswith("GROUNDED"):
            return {**state, "final": state.get("draft", ""), "attempts": attempts}

        # If no retrieval yet, force it.
        if not state.get("context"):
            return {**state, "retrieval_needed": True, "attempts": attempts}

        # Bound attempts to prevent loops.
        if attempts >= 2:
            return {**state, "final": state.get("draft", ""), "attempts": attempts}

        # Ask for more context or rewrite.
        if verdict_upper.startswith("NEEDS_MORE_CONTEXT"):
            return {**state, "retrieval_needed": True, "attempts": attempts}
        return {**state, "attempts": attempts}

    g: StateGraph[RagState] = StateGraph(RagState)
    g.add_node("route", route_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("answer", answer_node)
    g.add_node("verify", verify_node)

    g.set_entry_point("route")

    def route_edge(state: RagState) -> str:
        return "retrieve" if state.get("retrieval_needed") else "answer"

    g.add_conditional_edges("route", route_edge, {"retrieve": "retrieve", "answer": "answer"})
    g.add_edge("retrieve", "answer")
    g.add_edge("answer", "verify")

    def verify_edge(state: RagState) -> str:
        # If verify step decided retrieval_needed again, go retrieve; else if final exists, end; else rewrite.
        if state.get("final"):
            return END
        if state.get("retrieval_needed"):
            return "retrieve"
        return "answer"

    g.add_conditional_edges("verify", verify_edge, {END: END, "retrieve": "retrieve", "answer": "answer"})

    compiled = g.compile()
    return RagGraph(_compiled=compiled)


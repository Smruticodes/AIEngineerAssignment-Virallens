from __future__ import annotations

from dataclasses import dataclass

from virallens.rag.llm import groq_chat


@dataclass(frozen=True)
class AgentResult:
    text: str


def _deepagents_invoke(system: str, user: str) -> str | None:
    """
    Best-effort DeepAgents invocation.

    DeepAgents APIs evolve; this wrapper keeps Q1 runnable even if DeepAgents isn't present.
    If available, we use DeepAgents as the execution harness for role prompts.
    """
    try:
        from deepagents import create_deep_agent  # type: ignore
    except Exception:  # noqa: BLE001
        return None

    # Minimal DeepAgents usage: create an agent and invoke with a single user message.
    # If API differs, we fall back to direct Groq calls.
    try:
        agent = create_deep_agent(system_prompt=system)  # type: ignore[arg-type]
        out = agent.invoke({"messages": [{"role": "user", "content": user}]})
        if isinstance(out, dict) and "messages" in out and out["messages"]:
            last = out["messages"][-1]
            if isinstance(last, dict) and "content" in last:
                return str(last["content"])
        return str(out)
    except Exception:  # noqa: BLE001
        return None


def run_agent(role: str, system: str, user: str) -> AgentResult:
    """
    Execute a role prompt via DeepAgents when available; otherwise call Groq directly.
    """
    maybe = _deepagents_invoke(system=system, user=user)
    if maybe is not None:
        return AgentResult(text=maybe)
    resp = groq_chat(system=system, user=user)
    return AgentResult(text=resp.text)


def router_agent(query: str) -> bool:
    system = (
        "You are RouterAgent. Decide if a question requires retrieval from local documents.\n"
        "Reply with exactly one token: YES or NO."
    )
    user = f"Question:\n{query}\n\nDoes this require looking up local documents?"
    out = run_agent("router", system=system, user=user).text.strip().upper()
    return out.startswith("Y")


def answer_agent(query: str, context: str) -> str:
    system = (
        "You are AnswerAgent. Produce an answer grounded ONLY in the provided CONTEXT.\n"
        "If the context is insufficient, say what is missing and why.\n"
        "Include lightweight citations by referencing the bracketed source tags."
    )
    user = f"QUESTION:\n{query}\n\nCONTEXT:\n{context}\n\nAnswer:"
    return run_agent("answer", system=system, user=user).text.strip()


def verifier_agent(query: str, draft: str, context: str) -> str:
    system = (
        "You are VerifierAgent. Check whether the DRAFT is grounded in CONTEXT.\n"
        "Return one of:\n"
        "- GROUNDED\n"
        "- NEEDS_MORE_CONTEXT\n"
        "- REWRITE\n"
        "If not GROUNDED, add a brief reason on the next line."
    )
    user = f"QUESTION:\n{query}\n\nDRAFT:\n{draft}\n\nCONTEXT:\n{context}\n\nVerdict:"
    return run_agent("verifier", system=system, user=user).text.strip()


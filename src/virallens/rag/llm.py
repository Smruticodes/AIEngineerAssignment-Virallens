from __future__ import annotations

from dataclasses import dataclass
import os

from langchain_core.messages import SystemMessage

from virallens.config import get_settings
from virallens.rag.rate_limit import RetryConfig, with_retries


@dataclass(frozen=True)
class LLMResponse:
    text: str


def _is_transient_error(msg: str) -> bool:
    m = msg.lower()
    return any(s in m for s in ["rate limit", "429", "timeout", "temporarily unavailable", "503"])


def groq_chat(system: str, user: str, retry: RetryConfig | None = None) -> LLMResponse:
    """
    Thin wrapper around Groq chat model with basic backoff.
    """
    settings = get_settings()
    retry_cfg = retry or RetryConfig()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing GROQ_API_KEY. Put it in `.env` as GROQ_API_KEY=... or export it in your shell."
        )

    def _call() -> str:
        from langchain_groq import ChatGroq  # local import to keep module import light

        llm = ChatGroq(model=settings.groq_model)
        msg = llm.invoke([SystemMessage(content=system), {"role": "user", "content": user}])
        return getattr(msg, "content", str(msg))

    def _retry_on(e: Exception) -> bool:
        # Retry only on transient conditions (rate limits/timeouts/5xx).
        return _is_transient_error(str(e))

    try:
        text = with_retries(_call, retry_cfg, retry_on=_retry_on)
    except Exception as e:  # noqa: BLE001
        msg = str(e).lower()
        if "401" in msg or "invalid_api_key" in msg or "unauthorized" in msg:
            # Safe debug: confirm which key is being used without exposing it.
            prefix = api_key[:6]
            key_len = len(api_key)
            raise RuntimeError(
                "Groq authentication failed (401). Your `GROQ_API_KEY` is being read, but Groq is rejecting it.\n"
                "Fix: generate a fresh Groq API key and replace the value in `.env` (no quotes, no extra spaces),\n"
                "then rerun the command.\n"
                f"(debug: GROQ_API_KEY prefix={prefix!r} length={key_len})\n"
            ) from e
        raise
    return LLMResponse(text=text)


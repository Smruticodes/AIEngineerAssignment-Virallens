from __future__ import annotations

import time

import pytest

from virallens.rag.rate_limit import RetryConfig, RetryableError, with_retries


def test_with_retries_eventually_succeeds() -> None:
    calls = {"n": 0}

    def fn() -> int:
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("rate limit")
        return 42

    t0 = time.time()
    out = with_retries(fn, RetryConfig(max_retries=5, initial_delay_s=0.01, max_delay_s=0.02, jitter_s=0.0))
    assert out == 42
    assert calls["n"] == 3
    assert (time.time() - t0) >= 0.0


def test_with_retries_raises_after_max() -> None:
    def fn() -> int:
        raise RuntimeError("nope")

    with pytest.raises(RetryableError):
        with_retries(fn, RetryConfig(max_retries=2, initial_delay_s=0.01, max_delay_s=0.02, jitter_s=0.0))


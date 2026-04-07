from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class RetryConfig:
    max_retries: int = 5
    initial_delay_s: float = 0.5
    max_delay_s: float = 8.0
    backoff_multiplier: float = 2.0
    jitter_s: float = 0.2


class RetryableError(RuntimeError):
    pass


def with_retries(
    fn: Callable[[], T],
    cfg: RetryConfig,
    *,
    retry_on: Callable[[Exception], bool] | None = None,
) -> T:
    delay = cfg.initial_delay_s
    last_err: Exception | None = None
    should_retry = retry_on or (lambda _e: True)
    for attempt in range(cfg.max_retries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            last_err = e
            if not should_retry(e):
                raise
            if attempt >= cfg.max_retries:
                break
            sleep_for = min(cfg.max_delay_s, delay) + random.uniform(0, cfg.jitter_s)
            time.sleep(sleep_for)
            delay *= cfg.backoff_multiplier
    raise RetryableError(f"Failed after {cfg.max_retries} retries: {last_err}") from last_err


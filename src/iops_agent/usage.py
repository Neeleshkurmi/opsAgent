"""Record what each model call used, and what it cost."""

import threading
import time
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

# USD per million input and output tokens. AICredits list prices on 28 December 2026.
PRICES = {
    "openai/gpt-6-luna": (0.10, 0.50),
    "openai/gpt-oss-120b": (0.09, 0.36),
    "qwen/qwen3.7-flash": (0.03, 0.13),
    "mistralai/mistral-5-nano": (0.042, 0.12),
}


class UsageRecorder(BaseCallbackHandler):
    """One per request. Collects the model, tokens, seconds and cost of every call made for it."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self._started: dict[UUID, tuple[str, float]] = {}
        self._lock = threading.Lock()

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs) -> None:
        model = (metadata or {}).get("ls_model_name", "unknown")
        with self._lock:
            self._started[run_id] = (model, time.perf_counter())

    def on_llm_end(self, response: LLMResult, *, run_id, **kwargs) -> None:
        with self._lock:
            model, start = self._started.pop(run_id)
            usage = getattr(response.generations[0][0].message, "usage_metadata", None) or {}
            tokens_in, tokens_out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
            price = PRICES.get(model)
            cost = (tokens_in * price[0] + tokens_out * price[1]) / 1e6 if price else None
            self.calls.append(
                {
                    "model": model,
                    "input_tokens": tokens_in,
                    "output_tokens": tokens_out,
                    "seconds": round(time.perf_counter() - start, 3),
                    "cost_usd": cost,
                }
            )

    @property
    def cost_usd(self) -> float | None:
        """None when the price of any model used is not known."""
        costs = [call["cost_usd"] for call in self.calls]
        return None if None in costs else sum(costs)

"""
Config and budget tracking.

Config reads from .env — see .env.example for the full list of options.
BudgetTracker keeps a running count of tokens, latency, and optimizer iterations
so we can stop early if a run is burning too much compute for no gain.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load .env from project root (walk up from this file)
_root = Path(__file__).parent.parent
load_dotenv(_root / ".env", override=False)


@dataclass
class Config:
    # LLM
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "ollama")
    )
    model_name: str = field(
        default_factory=lambda: os.getenv("MODEL_NAME", "qwen2.5:3b")
    )

    # Embeddings
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )

    # Budget
    max_iterations: int = field(
        default_factory=lambda: int(os.getenv("MAX_ITERATIONS", "3"))
    )
    max_tokens_per_call: int = field(
        default_factory=lambda: int(os.getenv("MAX_TOKENS_PER_CALL", "4096"))
    )
    budget_total_tokens: int = field(
        default_factory=lambda: int(os.getenv("BUDGET_TOTAL_TOKENS", "200000"))
    )
    budget_max_latency_seconds: float = field(
        default_factory=lambda: float(os.getenv("BUDGET_MAX_LATENCY_SECONDS", "300"))
    )

    # Paths
    runs_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RUNS_DIR", "runs"))
    )

    # Logging
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO")
    )


# Global singleton
cfg = Config()


class BudgetTracker:
    """
    Tracks token usage, latency, and iteration count for a single run.

    The optimizer loop checks this before starting each iteration — if we've
    blown the token budget or spent too long, we stop and report what we have.
    Better to ship a 75% agent with an honest report than to timeout mid-run.
    """

    def __init__(self, config: Config = cfg):
        self.cfg = config
        self._total_tokens: int = 0
        self._total_latency: float = 0.0
        self._iterations: int = 0
        self._call_log: list[dict] = []
        self._start_time: float = time.time()

    def record_call(self, tokens_used: int, latency_s: float, label: str = ""):
        self._total_tokens += tokens_used
        self._total_latency += latency_s
        self._call_log.append(
            {"label": label, "tokens": tokens_used, "latency_s": round(latency_s, 3)}
        )

    def increment_iteration(self):
        self._iterations += 1

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @property
    def total_latency(self) -> float:
        return self._total_latency

    @property
    def iterations(self) -> int:
        return self._iterations

    def over_token_budget(self) -> bool:
        return self._total_tokens >= self.cfg.budget_total_tokens

    def over_latency_budget(self) -> bool:
        elapsed = time.time() - self._start_time
        return elapsed >= self.cfg.budget_max_latency_seconds

    def over_iteration_budget(self) -> bool:
        return self._iterations >= self.cfg.max_iterations

    def budget_exhausted(self) -> bool:
        return (
            self.over_token_budget()
            or self.over_latency_budget()
            or self.over_iteration_budget()
        )

    def summary(self) -> dict:
        return {
            "total_tokens": self._total_tokens,
            "token_budget": self.cfg.budget_total_tokens,
            "total_latency_s": round(self._total_latency, 2),
            "latency_budget_s": self.cfg.budget_max_latency_seconds,
            "iterations": self._iterations,
            "max_iterations": self.cfg.max_iterations,
            "calls": self._call_log,
        }

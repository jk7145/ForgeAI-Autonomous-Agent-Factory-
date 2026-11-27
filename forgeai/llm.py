"""
LLM client wrapper.

Wraps OpenAI-compatible endpoints (tested with Ollama, Groq, OpenRouter).
The main thing this adds on top of the raw openai client is JSON extraction
that actually works when the model wraps its output in markdown fences or adds
explanation text before/after the JSON — which small models do constantly.

There's also a retry loop for chat_json: if the first parse fails, it sends the
raw response back to the model with a repair hint. Three attempts before giving up.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Optional, Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError
from rich.console import Console

from .config import BudgetTracker, Config, cfg

console = Console()
T = TypeVar("T", bound=BaseModel)


class LLMClient:
    def __init__(self, config: Config = cfg, budget: Optional[BudgetTracker] = None):
        self.cfg = config
        self.budget = budget or BudgetTracker(config)
        self._client = OpenAI(
            base_url=config.openai_base_url,
            api_key=config.openai_api_key,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat(
        self,
        messages: list[dict],
        label: str = "chat",
        temperature: float = 0.3,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Plain text chat completion."""
        return self._call(messages, label=label, temperature=temperature, max_tokens=max_tokens)

    def chat_json(
        self,
        messages: list[dict],
        schema: Type[T],
        label: str = "chat_json",
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        max_attempts: int = 3,
    ) -> T:
        """
        Chat with structured JSON output validated against `schema`.
        Retries up to `max_attempts` with self-healing prompts on failure.
        """
        attempt_messages = list(messages)

        for attempt in range(1, max_attempts + 1):
            raw = self._call(
                attempt_messages,
                label=f"{label}_attempt{attempt}",
                temperature=temperature,
                max_tokens=max_tokens,
            )
            extracted = self._extract_json(raw)
            if extracted is None:
                repair_hint = (
                    f"Your previous response could not be parsed as JSON.\n"
                    f"Raw response was:\n{raw}\n\n"
                    f"Please respond with ONLY valid JSON matching this schema:\n"
                    f"{schema.model_json_schema()}"
                )
                attempt_messages.append({"role": "assistant", "content": raw})
                attempt_messages.append({"role": "user", "content": repair_hint})
                console.print(
                    f"[yellow]⚠ JSON extraction failed (attempt {attempt}/{max_attempts}), retrying...[/yellow]"
                )
                continue

            try:
                return schema.model_validate(extracted)
            except ValidationError as e:
                repair_hint = (
                    f"Your JSON failed schema validation:\n{e}\n\n"
                    f"Please correct it. Schema:\n{schema.model_json_schema()}"
                )
                attempt_messages.append({"role": "assistant", "content": raw})
                attempt_messages.append({"role": "user", "content": repair_hint})
                console.print(
                    f"[yellow]⚠ Schema validation failed (attempt {attempt}/{max_attempts}): {e}[/yellow]"
                )

        raise RuntimeError(
            f"LLM failed to produce valid {schema.__name__} after {max_attempts} attempts."
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _call(
        self,
        messages: list[dict],
        label: str,
        temperature: float,
        max_tokens: Optional[int],
    ) -> str:
        t0 = time.time()
        resp = self._client.chat.completions.create(
            model=self.cfg.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens or self.cfg.max_tokens_per_call,
        )
        latency = time.time() - t0
        tokens_used = resp.usage.total_tokens if resp.usage else 0
        self.budget.record_call(tokens_used, latency, label)
        content = resp.choices[0].message.content or ""
        return content.strip()

    @staticmethod
    def _extract_json(text: str) -> Optional[Any]:
        """
        Pull a JSON value out of whatever the model returned.
        Models love wrapping their output in ```json blocks or adding a sentence
        before/after the JSON. Try a few approaches before giving up.
        """
        # try direct parse first — works when the model behaves itself
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # strip ```json ... ``` fences
        fence_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text, re.IGNORECASE)
        if fence_match:
            try:
                return json.loads(fence_match.group(1))
            except json.JSONDecodeError:
                pass

        # find the first { } block — handles "here is the JSON: {...} hope that helps!"
        brace_match = re.search(r"\{[\s\S]+\}", text)
        if brace_match:
            try:
                return json.loads(brace_match.group(0))
            except json.JSONDecodeError:
                pass

        # find the first [ ] block — for list responses
        bracket_match = re.search(r"\[[\s\S]+\]", text)
        if bracket_match:
            try:
                return json.loads(bracket_match.group(0))
            except json.JSONDecodeError:
                pass

        return None

"""LLM access layer.

Agents depend on the small ``StructuredLLM`` protocol rather than on the
Anthropic SDK directly. Swapping in a fake client gives fast, deterministic,
offline tests (see ``tests/test_orchestration.py``).

Every call is a single stateless request: one system prompt and one user
message built from typed artifacts. The model returns JSON that the API
constrains to the requested Pydantic schema (structured outputs). No
conversation history is carried between calls.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_MAX_TOKENS = 16_000
SERVER_SIDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"

Effort = Literal["low", "medium", "high", "xhigh", "max"]
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The model did not return a usable structured response."""


class StructuredLLM(Protocol):
    def generate(self, *, system: str, prompt: str, output_type: type[T], effort: Effort) -> T:
        """Return an instance of ``output_type`` generated from the prompt."""
        ...


class AnthropicStructuredLLM:
    """``StructuredLLM`` backed by the Claude Messages API with structured outputs.

    * Adaptive thinking is on and depth is controlled per call through ``effort``.
    * Server-side refusal fallbacks are on by default. If the primary model
      declines a request, the API re-runs it on a fallback model within the
      same call. Pass ``enable_fallbacks=False`` to turn this off, for example
      on platforms that don't support it.
    * Transient failures (429, 5xx, connection errors) are retried by the SDK.
    """

    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        *,
        model: str = DEFAULT_MODEL,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        enable_fallbacks: bool = True,
    ) -> None:
        self._client = client or anthropic.Anthropic()
        self._model = model
        self._max_tokens = max_tokens
        self._enable_fallbacks = enable_fallbacks
        self.last_usage: tuple[int, int] | None = None  # (input_tokens, output_tokens) of the latest call

    def generate(self, *, system: str, prompt: str, output_type: type[T], effort: Effort) -> T:
        extra: dict[str, object] = {}
        if self._enable_fallbacks:
            extra = {"betas": [SERVER_SIDE_FALLBACK_BETA], "fallbacks": "default"}

        try:
            response = self._client.beta.messages.parse(
                model=self._model,
                max_tokens=self._max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                thinking={"type": "adaptive"},
                output_config={"effort": effort},
                output_format=output_type,
                **extra,  # type: ignore[arg-type]
            )
        except ValidationError as exc:
            raise LLMError(f"{output_type.__name__} failed validation: {exc}") from exc

        usage = response.usage
        self.last_usage = (usage.input_tokens, usage.output_tokens)
        logger.debug(
            "llm call output=%s model=%s stop=%s in=%s out=%s request_id=%s",
            output_type.__name__,
            response.model,
            response.stop_reason,
            usage.input_tokens,
            usage.output_tokens,
            response._request_id,
        )

        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None)
            raise LLMError(f"Model refused to produce {output_type.__name__} (category={category}).")
        if response.stop_reason == "max_tokens":
            raise LLMError(
                f"{output_type.__name__} was truncated at max_tokens={self._max_tokens}; "
                "increase max_tokens."
            )

        parsed = response.parsed_output
        if parsed is None:
            raise LLMError(f"No parsed {output_type.__name__} in response (stop={response.stop_reason}).")
        return parsed


@dataclass(frozen=True, slots=True)
class LLMCall:
    output_type: str
    seconds: float
    input_tokens: int | None
    output_tokens: int | None
    ok: bool


@dataclass
class MeteredLLM:
    """Wraps any ``StructuredLLM`` and records latency and token usage per call."""

    inner: StructuredLLM
    calls: list[LLMCall] = field(default_factory=list)

    def generate(self, *, system: str, prompt: str, output_type: type[T], effort: Effort) -> T:
        start = time.perf_counter()
        ok = False
        try:
            result = self.inner.generate(system=system, prompt=prompt, output_type=output_type, effort=effort)
            ok = True
            return result
        finally:
            usage = getattr(self.inner, "last_usage", None) if ok else None
            self.calls.append(
                LLMCall(
                    output_type=output_type.__name__,
                    seconds=time.perf_counter() - start,
                    input_tokens=usage[0] if usage else None,
                    output_tokens=usage[1] if usage else None,
                    ok=ok,
                )
            )

    @property
    def total_tokens(self) -> tuple[int, int]:
        return (
            sum(c.input_tokens or 0 for c in self.calls),
            sum(c.output_tokens or 0 for c in self.calls),
        )

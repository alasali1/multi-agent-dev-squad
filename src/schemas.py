"""Structured state and communication schemas shared by every agent.

Agents never exchange raw chat transcripts. Each hand-off is one of the typed
artifacts below, so the context passed between agents stays bounded no matter
how many revision cycles run.

The models are frozen (immutable once produced) and forbid extra keys, which
also yields ``additionalProperties: false`` in the JSON schema. That is what
the Claude structured-outputs feature expects.
"""

from __future__ import annotations

import ast
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

QAStatus = Literal["PASSED", "NEEDS_REVISION", "MAX_CYCLES_EXCEEDED"]


class _Artifact(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def _require_non_blank(value: str, field_name: str) -> str:
    if not value.strip():
        raise ValueError(f"{field_name} must not be blank")
    return value


# ---------------------------------------------------------------------------
# Inter-agent artifacts
# ---------------------------------------------------------------------------


def _require_literal(value: str, what: str) -> str:
    """Accept only a Python literal (numbers, strings, bytes, bools, None, and containers of them)."""
    try:
        ast.literal_eval(value)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError) as exc:
        raise ValueError(f"{what} must be a Python literal, got {value!r} ({type(exc).__name__})") from exc
    return value


def _require_identifier(value: str, what: str) -> str:
    if not value.isidentifier():
        raise ValueError(f"{what} must be a valid Python identifier, got {value!r}")
    return value


class KeywordArg(_Artifact):
    name: str = Field(description="Parameter name.")
    value: str = Field(description="Argument value as a Python literal, e.g. '10', \"'abc'\", '[1, 2]', 'None'.")

    @field_validator("name")
    @classmethod
    def _identifier(cls, value: str) -> str:
        return _require_identifier(value, "keyword argument name")

    @field_validator("value")
    @classmethod
    def _literal(cls, value: str) -> str:
        return _require_literal(value, "keyword argument value")


class AcceptanceCase(_Artifact):
    """One machine-checkable call: ``function(*args, **kwargs)`` must return or raise ``expected``.

    Values are Python literal *strings*, parsed with ``ast.literal_eval``, so
    tuples, sets, ``None`` and bytes survive and no spec value can execute code.
    The QA Agent runs these independently of the Coder's own tests.
    """

    description: str = Field(description="Plain-English intent of the case, e.g. 'lower boundary is inclusive'.")
    function: str = Field(description="Name of a module-level function declared in `interfaces`.")
    args: list[str] = Field(description="Positional arguments, each a Python literal, e.g. ['5', '0', '10'].")
    kwargs: list[KeywordArg] = Field(description="Keyword arguments (use [] when there are none).")
    expect: Literal["return", "raise"] = Field(description="'return' for a value, 'raise' for an exception.")
    expected: str = Field(
        description=(
            "If expect='return': the exact expected return value as a Python literal (type matters: "
            "'2' is an int, '2.0' a float, '[1]' a list, '(1,)' a tuple). If expect='raise': the "
            "exception class name, e.g. 'ValueError'."
        )
    )

    @field_validator("description")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        return _require_non_blank(value, "description")

    @field_validator("function")
    @classmethod
    def _function_name(cls, value: str) -> str:
        return _require_identifier(value, "function")

    @field_validator("args")
    @classmethod
    def _literal_args(cls, value: list[str]) -> list[str]:
        return [_require_literal(arg, f"positional argument #{i}") for i, arg in enumerate(value, start=1)]

    @model_validator(mode="after")
    def _expected_matches_mode(self) -> AcceptanceCase:
        if self.expect == "raise":
            _require_identifier(self.expected, "expected exception name")
        else:
            _require_literal(self.expected, "expected return value")
        return self

    @property
    def call_expr(self) -> str:
        parts = [*self.args, *(f"{kw.name}={kw.value}" for kw in self.kwargs)]
        return f"{self.function}({', '.join(parts)})"

    @property
    def expectation(self) -> str:
        return f"raises {self.expected}" if self.expect == "raise" else self.expected

    def render(self) -> str:
        """Human-readable one-liner, e.g. ``clamp(-1, 0, 10) -> 0``."""
        return f"{self.call_expr} -> {self.expectation}"


class SpecArtifact(_Artifact):
    """Output of the Spec Agent: the contract the Coder must satisfy."""

    feature_name: str = Field(
        description="Short snake_case or Title Case name of the feature being built."
    )
    requirements: list[str] = Field(
        description="Atomic, testable functional requirements, including error handling."
    )
    test_cases: list[AcceptanceCase] = Field(
        description=(
            "Machine-checkable acceptance cases covering happy paths, boundaries, and invalid inputs. "
            "The QA Agent executes each one against solution.py independently of the Coder's tests. "
            "Use [] only when the feature cannot be expressed as module-level function calls "
            "(class-based or stateful features)."
        )
    )
    interfaces: str = Field(
        description=(
            "Exact public API of solution.py: Python signatures with type hints, "
            "docstring summaries, and the exceptions each one raises."
        )
    )

    @field_validator("feature_name", "interfaces")
    @classmethod
    def _non_blank(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")

    @field_validator("requirements")
    @classmethod
    def _non_empty_list(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError("requirements must not be empty")
        return cleaned


class CodeArtifact(_Artifact):
    """Output of the Coder Agent: the contents of solution.py and test_solution.py."""

    implementation_code: str = Field(description="Full contents of solution.py.")
    test_code: str = Field(description="Full contents of test_solution.py (pytest).")
    iteration: int = Field(description="1-based revision cycle that produced this artifact.")

    @field_validator("implementation_code", "test_code")
    @classmethod
    def _non_blank(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")

    @field_validator("iteration")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("iteration must be >= 1")
        return value


class QAReport(_Artifact):
    """Output of the Reviewer/QA Agent: the verdict on one CodeArtifact."""

    tests_passed: bool
    total_tests: int
    failed_tests: int
    execution_output: str
    review_feedback: list[str]
    status: QAStatus

    @model_validator(mode="after")
    def _consistent(self) -> QAReport:
        if self.total_tests < 0 or self.failed_tests < 0:
            raise ValueError("test counts must be non-negative")
        if self.failed_tests > self.total_tests:
            raise ValueError("failed_tests cannot exceed total_tests")
        if self.status == "PASSED" and not self.tests_passed:
            raise ValueError("status PASSED requires tests_passed=True")
        if self.status == "MAX_CYCLES_EXCEEDED" and self.tests_passed:
            raise ValueError("status MAX_CYCLES_EXCEEDED requires tests_passed=False")
        return self


# ---------------------------------------------------------------------------
# LLM response formats
#
# These are the shapes the model generates. Agents wrap them into the artifacts
# above and fill in the fields that must be set by code rather than by the
# model, such as the iteration number and the measured test results.
# ---------------------------------------------------------------------------


class CoderDraft(_Artifact):
    implementation_code: str = Field(
        description="Complete contents of solution.py. Plain Python source, no Markdown fences."
    )
    test_code: str = Field(
        description=(
            "Complete contents of test_solution.py. Pytest, imports from `solution`. "
            "Plain Python source, no Markdown fences."
        )
    )


class ReviewDraft(_Artifact):
    review_feedback: list[str] = Field(
        description=(
            "Ordered, actionable fixes for the coder. Each item names the failing test or "
            "requirement, the root cause, and the concrete change to make."
        )
    )


# ---------------------------------------------------------------------------
# Orchestration result
# ---------------------------------------------------------------------------


class IterationRecord(_Artifact):
    """Compact per-cycle summary kept for the failure trace (no code bodies)."""

    iteration: int
    status: QAStatus
    total_tests: int
    failed_tests: int
    review_feedback: list[str]


class OrchestrationResult(_Artifact):
    request: str
    spec: SpecArtifact
    final_code: CodeArtifact
    final_report: QAReport
    iterations: list[IterationRecord]

    @property
    def succeeded(self) -> bool:
        return self.final_report.status == "PASSED"

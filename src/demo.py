"""Offline demo mode: a scripted ``StructuredLLM`` for showing the UI without an API key.

Only the LLM is scripted. The generated code is still executed by the real
sandbox, and the QA verdict is still computed from real pytest results and the
real independent acceptance checks, so
bug injection, rejection, and self-correction all behave as they would live.

Scenarios:
* ``converges``: the scripted coder returns a correct implementation every
  time. With bug injection on, iteration 1 is rejected and iteration 2 passes.
* ``stubborn``: the coder keeps returning the same band-threshold bug, so the
  run ends in MAX_CYCLES_EXCEEDED.
"""

from __future__ import annotations

import time
from typing import Literal, TypeVar

from pydantic import BaseModel

from src.llm import Effort
from src.schemas import AcceptanceCase, CoderDraft, ReviewDraft, SpecArtifact

T = TypeVar("T", bound=BaseModel)
DemoScenario = Literal["converges", "stubborn"]

DEMO_REQUEST = (
    "Write a function letter_grade(score) that converts an integer exam score from 0 to 100 "
    "into a letter grade: A for 90+, B for 80-89, C for 70-79, D for 60-69, F below 60. "
    "Reject non-integers (including bools) and out-of-range scores."
)

def _returns(description: str, args: list[str], expected: str) -> AcceptanceCase:
    return AcceptanceCase(
        description=description, function="letter_grade", args=args, kwargs=[], expect="return", expected=expected
    )


def _raises(description: str, args: list[str], exception: str) -> AcceptanceCase:
    return AcceptanceCase(
        description=description, function="letter_grade", args=args, kwargs=[], expect="raise", expected=exception
    )


DEMO_SPEC = SpecArtifact(
    feature_name="letter_grade",
    requirements=[
        "letter_grade(score) returns 'A' for 90-100, 'B' for 80-89, 'C' for 70-79, 'D' for 60-69, 'F' for 0-59.",
        "Boundaries are inclusive at the lower end of each band (90 is 'A', 89 is 'B').",
        "Raise TypeError if score is not an int; bool is rejected even though it subclasses int.",
        "Raise ValueError if score < 0 or score > 100.",
    ],
    test_cases=[
        _returns("top of the A band", ["100"], "'A'"),
        _returns("A band lower boundary is inclusive", ["90"], "'A'"),
        _returns("just below the A band", ["89"], "'B'"),
        _returns("B band lower boundary", ["80"], "'B'"),
        _returns("C band lower boundary", ["70"], "'C'"),
        _returns("D band lower boundary", ["60"], "'D'"),
        _returns("just below the D band", ["59"], "'F'"),
        _returns("minimum score", ["0"], "'F'"),
        _raises("below range", ["-1"], "ValueError"),
        _raises("above range", ["101"], "ValueError"),
        _raises("float rejected", ["85.5"], "TypeError"),
        _raises("bool rejected even though it subclasses int", ["True"], "TypeError"),
    ],
    interfaces=(
        "def letter_grade(score: int) -> str:\n"
        '    """Map an integer score in [0, 100] to a letter grade.\n\n'
        "    Raises:\n"
        "        TypeError: score is not an int (bools rejected).\n"
        "        ValueError: score outside [0, 100].\n"
        '    """'
    ),
)

CORRECT_IMPL = '''\
"""Letter grade conversion."""

_BANDS = ((90, "A"), (80, "B"), (70, "C"), (60, "D"))


def letter_grade(score: int) -> str:
    """Map an integer score in [0, 100] to a letter grade."""
    if not isinstance(score, int) or isinstance(score, bool):
        raise TypeError(f"score must be an int, got {type(score).__name__}")
    if score < 0 or score > 100:
        raise ValueError(f"score must be between 0 and 100, got {score}")
    for threshold, grade in _BANDS:
        if score >= threshold:
            return grade
    return "F"
'''

# Persistent spec violation: the D band starts at 65 instead of 60, so 60-64 map to 'F'.
STUBBORN_IMPL = CORRECT_IMPL.replace('(60, "D")', '(65, "D")')

TESTS = '''\
import pytest

from solution import letter_grade


@pytest.mark.parametrize(
    ("score", "expected"),
    [(100, "A"), (90, "A"), (89, "B"), (80, "B"), (70, "C"), (60, "D"), (59, "F"), (0, "F")],
)
def test_grade_bands(score, expected):
    assert letter_grade(score) == expected


@pytest.mark.parametrize("score", [-1, 101])
def test_out_of_range_raises_value_error(score):
    with pytest.raises(ValueError):
        letter_grade(score)


@pytest.mark.parametrize("score", [85.5, True])
def test_non_int_raises_type_error(score):
    with pytest.raises(TypeError):
        letter_grade(score)
'''


class ScriptedLLM:
    """Deterministic stand-in for the Claude API (offline demo only)."""

    def __init__(self, scenario: DemoScenario = "converges", *, delay_seconds: float = 0.6) -> None:
        self._scenario = scenario
        self._delay = delay_seconds  # small pause so the live UI updates are visible
        self.last_usage: tuple[int, int] | None = None

    def generate(self, *, system: str, prompt: str, output_type: type[T], effort: Effort) -> T:
        if self._delay:
            time.sleep(self._delay)
        self.last_usage = (len(system + prompt) // 4, 0)  # rough input-token estimate; output not modelled

        if output_type is SpecArtifact:
            return DEMO_SPEC  # type: ignore[return-value]
        if output_type is CoderDraft:
            impl = STUBBORN_IMPL if self._scenario == "stubborn" else CORRECT_IMPL
            return CoderDraft(implementation_code=impl, test_code=TESTS)  # type: ignore[return-value]
        if output_type is ReviewDraft:
            # Empty -> the reviewer falls back to pytest's own failure summary lines.
            return ReviewDraft(review_feedback=[])  # type: ignore[return-value]
        raise TypeError(f"ScriptedLLM cannot produce {output_type.__name__}")

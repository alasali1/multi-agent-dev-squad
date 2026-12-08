"""Spec Agent: turns a natural-language request into a ``SpecArtifact``."""

from __future__ import annotations

import logging

from src.agents._prompts import SANDBOX_CONSTRAINTS
from src.llm import Effort, StructuredLLM
from src.schemas import SpecArtifact

logger = logging.getLogger(__name__)

SPEC_SYSTEM_PROMPT = f"""\
You are the Spec Agent in a three-agent software squad (Spec -> Coder -> QA).
Turn a user's feature request into a precise, testable specification for a single Python module.
You do not write the implementation. Your spec is the contract that the Coder implements and
the QA Agent enforces, so ambiguity here turns into failed revision cycles later.

Focus on:
- Architecture: the smallest clean public API in `solution.py`, with exact signatures, type hints,
  return types, and the exception types raised for invalid input.
- Edge cases: empty and None inputs, boundaries (0, 1, negative, very large), duplicates,
  unicode, wrong types, and invariants that must always hold.
- Acceptance cases (`test_cases`): structured, machine-checkable calls. The QA Agent executes each
  one directly against solution.py, independently of the Coder's own tests, and compares results
  exactly. Each case gives:
    * `function`: a module-level function declared in `interfaces`.
    * `args` / `kwargs`: each value a Python LITERAL only (numbers, strings, bools, None, and lists,
      tuples, dicts or sets of literals). No variables, calls, or expressions.
    * `expect`: "return" or "raise".
    * `expected`: for "return", the exact return value as a literal; for "raise", the exception
      class name (a builtin like ValueError, or one declared in `interfaces`).
  Rules:
    * Types are compared exactly: `2` (int) is not `2.0` (float), `[1]` is not `(1,)`, and `True`
      is not `1`. Make `interfaces` and `expected` agree on return types.
    * Use only small inputs whose expected values you can verify by hand. A wrong expected value
      can fail a correct implementation or approve a wrong one, and the spec cannot be corrected
      later in the run.
    * Include happy-path, boundary, and error cases. Aim for 5-15 cases, each deterministic and fast.
    * If the feature is inherently class-based or stateful and cannot be expressed as module-level
      function calls, prefer a function-based API when the request allows it. Otherwise return
      `test_cases: []` and describe the behaviour in `requirements`. Such features get no
      independent acceptance check.

Make reasonable assumptions instead of asking questions, and state them as requirements.

{SANDBOX_CONSTRAINTS}"""


class SpecAgent:
    name = "spec"

    def __init__(self, llm: StructuredLLM, *, effort: Effort = "medium") -> None:
        self._llm = llm
        self._effort: Effort = effort

    def run(self, request: str) -> SpecArtifact:
        if not request.strip():
            raise ValueError("Feature request must not be empty.")
        logger.info("[spec] drafting specification")
        spec = self._llm.generate(
            system=SPEC_SYSTEM_PROMPT,
            prompt=f"<feature_request>\n{request.strip()}\n</feature_request>",
            output_type=SpecArtifact,
            effort=self._effort,
        )
        logger.info(
            "[spec] '%s': %d requirements, %d test cases",
            spec.feature_name,
            len(spec.requirements),
            len(spec.test_cases),
        )
        return spec

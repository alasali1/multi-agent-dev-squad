"""Coder Agent: implements a ``SpecArtifact`` as ``solution.py`` + ``test_solution.py``."""

from __future__ import annotations

import logging

from src.agents._prompts import (
    SANDBOX_CONSTRAINTS,
    render_code,
    render_report,
    render_spec,
    strip_code_fences,
)
from src.llm import Effort, StructuredLLM
from src.schemas import CodeArtifact, CoderDraft, QAReport, SpecArtifact

logger = logging.getLogger(__name__)

CODER_SYSTEM_PROMPT = f"""\
You are the Coder Agent in a three-agent software squad (Spec -> Coder -> QA).
Given a specification, write a production-quality implementation and a pytest suite for it.

Implementation (`solution.py`):
- Match the spec's interfaces exactly: names, signatures, return types, and exception types.
- Validate inputs and handle every edge case the spec lists. Use type hints and concise docstrings.
- No top-level side effects. Don't read stdin and don't print at import time.

Tests (`test_solution.py`):
- Import the code under test with `from solution import ...`.
- Cover EVERY acceptance case in the spec, with at least one test function or
  `pytest.mark.parametrize` case per acceptance case. Use `pytest.raises` for error cases.
- The QA Agent also runs every acceptance case directly against solution.py, comparing the return
  value and its exact type (`2` is not `2.0`, a list is not a tuple). solution.py must satisfy every
  case even if your own tests pass.
- Assert exact values that come from the spec, not from your implementation. If the spec
  and your code disagree, the spec wins.

When revising after a QA report, fix the root cause of every failure and every feedback item.
Keep what already passed working, and return the complete contents of both files, not a diff.
Output raw Python source with no Markdown fences.

{SANDBOX_CONSTRAINTS}"""


class CoderAgent:
    name = "coder"

    def __init__(self, llm: StructuredLLM, *, effort: Effort = "high") -> None:
        self._llm = llm
        self._effort: Effort = effort

    def run(
        self,
        spec: SpecArtifact,
        *,
        iteration: int,
        previous_report: QAReport | None = None,
        previous_code: CodeArtifact | None = None,
    ) -> CodeArtifact:
        """Generate code for ``iteration``.

        For revisions, only the latest ``CodeArtifact`` and ``QAReport`` are
        sent, never the history of earlier attempts, so prompt size stays
        bounded across iterations.
        """
        sections = [render_spec(spec)]
        if previous_report is not None:
            if previous_code is not None:
                sections.append("Your previous attempt:\n" + render_code(previous_code))
            sections.append("QA verdict on that attempt:\n" + render_report(previous_report))
            sections.append(
                f"This is revision cycle {iteration}. Fix every failure and feedback item above."
            )
        else:
            sections.append("Write the initial implementation and test suite for this spec.")

        logger.info("[coder] iteration %d: %s", iteration, "revising" if previous_report else "drafting")
        draft = self._llm.generate(
            system=CODER_SYSTEM_PROMPT,
            prompt="\n\n".join(sections),
            output_type=CoderDraft,
            effort=self._effort,
        )
        return CodeArtifact(
            implementation_code=strip_code_fences(draft.implementation_code),
            test_code=strip_code_fences(draft.test_code),
            iteration=iteration,
        )

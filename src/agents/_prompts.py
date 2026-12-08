"""Rendering helpers that turn typed artifacts into compact prompt sections.

Agents see only the artifacts relevant to their step, never the cumulative
transcript. That is what keeps per-call input size flat across iterations.
"""

from __future__ import annotations

import re

from src.schemas import CodeArtifact, QAReport, SpecArtifact

SANDBOX_CONSTRAINTS = """\
Execution environment constraints (the generated code MUST respect these):
- Exactly two files: `solution.py` (implementation) and `test_solution.py` (pytest tests).
- Python 3.11+, standard library only. pytest is the only third-party package available.
- No network access, no reading/writing files outside the working directory, no subprocesses.
- The full test run is killed after 10 seconds, so keep tests fast and deterministic (no sleeps, no randomness without a fixed seed)."""


def _bullets(items: list[str]) -> str:
    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, start=1))


def _render_cases(spec: SpecArtifact) -> str:
    if not spec.test_cases:
        return "(none: this feature is not function-level, so no independent acceptance check applies)"
    return "\n".join(
        f"{i}. {case.render()}    # {case.description}" for i, case in enumerate(spec.test_cases, start=1)
    )


def render_spec(spec: SpecArtifact) -> str:
    return (
        f"<spec feature=\"{spec.feature_name}\">\n"
        f"## Requirements\n{_bullets(spec.requirements)}\n\n"
        f"## Acceptance cases (QA executes these directly against solution.py)\n{_render_cases(spec)}\n\n"
        f"## Interfaces (solution.py public API)\n{spec.interfaces}\n"
        "</spec>"
    )


def render_code(code: CodeArtifact) -> str:
    return (
        f"<code iteration=\"{code.iteration}\">\n"
        f"### solution.py\n```python\n{code.implementation_code.rstrip()}\n```\n\n"
        f"### test_solution.py\n```python\n{code.test_code.rstrip()}\n```\n"
        "</code>"
    )


def render_report(report: QAReport) -> str:
    feedback = _bullets(report.review_feedback) if report.review_feedback else "(none)"
    return (
        f"<qa_report status=\"{report.status}\" total_tests=\"{report.total_tests}\" "
        f"failed_tests=\"{report.failed_tests}\">\n"
        f"## Review feedback (address every item)\n{feedback}\n\n"
        f"## Execution output (truncated)\n{report.execution_output.rstrip()}\n"
        "</qa_report>"
    )


_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_+-]*\s*\n(?P<body>.*?)\n\s*```\s*$", re.DOTALL)


def strip_code_fences(source: str) -> str:
    """Remove a single wrapping Markdown fence if the model added one anyway."""
    match = _FENCE_RE.match(source)
    body = match.group("body") if match else source
    return body.strip("\n") + "\n"

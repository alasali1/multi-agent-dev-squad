"""Reviewer/QA Agent: inspects and executes a ``CodeArtifact`` and returns a ``QAReport``.

A build passes only when all of these hold, checked in plain Python with no
LLM judgment:

1. Static checks: valid syntax, the tests import ``solution``, and at least
   one ``test_*`` function exists.
2. The Coder's own pytest suite passes (exit code 0, at least one passing
   test, nothing failing).
3. Every structured acceptance case from the Spec Agent passes when the QA
   Agent executes it against ``solution.py`` in a separate sandbox process.
   This check doesn't depend on the Coder's tests, so weak or wrong tests
   can't hide a broken implementation (audit issue 3a).

The LLM is consulted only after a failure, to turn the output into concrete
fix instructions. Its feedback never changes the verdict.

Limitation: if the spec has no acceptance cases (class-based or stateful
features), check 3 is skipped and the build is NOT protected against weak
Coder tests.
"""

from __future__ import annotations

import ast
import logging
import re
from collections.abc import Callable, Sequence

from src.agents._prompts import render_code, render_spec
from src.llm import Effort, LLMError, StructuredLLM
from src.sandbox import AcceptanceResult, SandboxResult, run_acceptance, run_tests
from src.schemas import AcceptanceCase, CodeArtifact, QAReport, ReviewDraft, SpecArtifact

logger = logging.getLogger(__name__)

TestRunner = Callable[[str, str], SandboxResult]
AcceptanceRunner = Callable[[str, Sequence[AcceptanceCase]], AcceptanceResult]

CODER_SUITE_HEADER = "=== [1/2] Coder test suite: pytest test_solution.py ==="
ACCEPTANCE_HEADER = "=== [2/2] Independent acceptance checks: Spec Agent cases executed by QA ==="
MAX_ACCEPTANCE_FEEDBACK = 8

REVIEWER_SYSTEM_PROMPT = """\
You are the Reviewer/QA Agent in a three-agent software squad (Spec -> Coder -> QA).
A code revision failed QA. Using the spec, the code, and the sandbox output, diagnose
why it failed and tell the Coder exactly what to change.

Rules:
- The spec is the source of truth and stays fixed for the whole run. For each failure, decide whether
  the implementation is wrong or the Coder's test asserts something the spec doesn't say, and name
  which file to change.
- The sandbox output has two sections: [1/2] the Coder's own pytest suite, and [2/2] independent
  acceptance checks, which are the Spec Agent's structured cases executed directly against solution.py.
  A failing acceptance case means solution.py must change to satisfy it, even if the Coder's tests pass.
- If an acceptance case's expected value contradicts the spec's own requirements, say "possible spec
  error" and explain why. The case still has to pass, so the Coder should match it exactly.
- Each feedback item must be actionable. Name the failing test or requirement, give the root
  cause, and describe the concrete fix. Skip generic advice.
- Put the most important item first. Mention spec requirements or test cases that the tests
  don't cover.
- Return at most 8 items."""


def static_check(code: CodeArtifact) -> list[str]:
    """Cheap pre-execution checks: syntax, import wiring, and test discovery."""
    issues: list[str] = []
    trees: dict[str, ast.Module] = {}
    for filename, source in (
        ("solution.py", code.implementation_code),
        ("test_solution.py", code.test_code),
    ):
        try:
            trees[filename] = ast.parse(source, filename=filename)
        except SyntaxError as exc:
            issues.append(
                f"SyntaxError in {filename} line {exc.lineno}: {exc.msg}. "
                f"Offending line: {(exc.text or '').strip()!r}"
            )

    test_tree = trees.get("test_solution.py")
    if test_tree is not None:
        imports_solution = any(
            (isinstance(node, ast.ImportFrom) and node.module == "solution")
            or (isinstance(node, ast.Import) and any(a.name == "solution" for a in node.names))
            for node in ast.walk(test_tree)
        )
        if not imports_solution:
            issues.append("test_solution.py never imports from `solution`; tests must exercise solution.py.")
        has_tests = any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test")
            for node in ast.walk(test_tree)
        )
        if not has_tests:
            issues.append("test_solution.py defines no `test_*` functions, so pytest will collect nothing.")
    return issues


_FAILURE_LINE_RE = re.compile(r"^(?:FAILED|ERROR) .+$", re.MULTILINE)


def failure_lines(output: str, limit: int = 8) -> list[str]:
    """pytest short-summary lines for failed/errored tests, e.g. ``FAILED test_x.py::test_a - assert 1 == 2``."""
    return [line.strip() for line in _FAILURE_LINE_RE.findall(output)][:limit]


def build_execution_output(suite: SandboxResult, acceptance: AcceptanceResult | None) -> str:
    """``QAReport.execution_output``: the two suites in clearly separated, labelled sections."""
    if acceptance is None:
        acceptance_text = (
            "NOT PERFORMED: the spec defines no function-level acceptance cases (class-based or stateful "
            "feature). This build is NOT protected against weak or incorrect Coder tests."
        )
    else:
        acceptance_text = acceptance.report()
    return f"{CODER_SUITE_HEADER}\n{suite.combined_output}\n\n{ACCEPTANCE_HEADER}\n{acceptance_text}"


def acceptance_feedback(acceptance: AcceptanceResult | None) -> list[str]:
    """Fixed-format feedback items for failed acceptance cases (deterministic, no LLM)."""
    if acceptance is None or acceptance.all_passed:
        return []
    if acceptance.error:
        return [f"ACCEPTANCE CHECKS FAILED TO COMPLETE: {acceptance.error} solution.py must import cleanly "
                "and each function must return promptly."]
    failed = [c for c in acceptance.cases if not c.passed]
    items = [f"ACCEPTANCE FAILED: {c.call} -> {c.expectation} :: {c.detail}" for c in failed[:MAX_ACCEPTANCE_FEEDBACK]]
    if len(failed) > MAX_ACCEPTANCE_FEEDBACK:
        items.append(f"...and {len(failed) - MAX_ACCEPTANCE_FEEDBACK} more failing acceptance cases (see execution_output).")
    return items


def _has_syntax_error(issues: list[str]) -> bool:
    return any(issue.startswith("SyntaxError") for issue in issues)


class ReviewerAgent:
    name = "reviewer"

    def __init__(
        self,
        llm: StructuredLLM | None,
        *,
        test_runner: TestRunner = run_tests,
        acceptance_runner: AcceptanceRunner = run_acceptance,
        effort: Effort = "medium",
    ) -> None:
        self._llm = llm
        self._run_tests = test_runner
        self._run_acceptance = acceptance_runner
        self._effort: Effort = effort

    def run(self, spec: SpecArtifact, code: CodeArtifact) -> QAReport:
        issues = static_check(code)

        if _has_syntax_error(issues):
            logger.info("[qa] iteration %d: syntax errors, skipping execution", code.iteration)
            return QAReport(
                tests_passed=False,
                total_tests=0,
                failed_tests=0,
                execution_output=(
                    "Not executed: static syntax check failed. Neither the Coder test suite nor the "
                    "independent acceptance checks were run.\n" + "\n".join(issues)
                ),
                review_feedback=issues,
                status="NEEDS_REVISION",
            )

        # Check 1: the Coder's own pytest suite must pass (at least one passing test, nothing failing).
        suite = self._run_tests(code.implementation_code, code.test_code)
        # Check 2: the Spec Agent's structured cases, executed independently of the Coder's tests.
        # The spec is fixed for the whole run, so the same cases apply on every iteration.
        acceptance = self._run_acceptance(code.implementation_code, spec.test_cases) if spec.test_cases else None

        acceptance_ok = acceptance is None or acceptance.all_passed
        passed = suite.tests_passed and acceptance_ok and not issues
        total = suite.total_tests + (acceptance.total if acceptance else 0)
        failed = suite.failed_tests + (acceptance.failed if acceptance else 0)
        output = build_execution_output(suite, acceptance)

        logger.info(
            "[qa] iteration %d: %s (coder suite %d/%d failed%s; acceptance %s)",
            code.iteration,
            "PASSED" if passed else "NEEDS_REVISION",
            suite.failed_tests,
            suite.total_tests,
            ", timed out" if suite.timed_out else "",
            f"{acceptance.failed}/{acceptance.total} failed" if acceptance else "not performed",
        )
        if acceptance is None:
            logger.warning(
                "[qa] spec defines no acceptance cases; this build is not protected against weak Coder tests"
            )

        if passed:
            return QAReport(
                tests_passed=True,
                total_tests=total,
                failed_tests=0,
                execution_output=output,
                review_feedback=[],
                status="PASSED",
            )

        # Deterministic findings first (static issues, acceptance failures), then the LLM's
        # root-cause analysis, falling back to pytest's own failure summary.
        feedback = issues + acceptance_feedback(acceptance)
        feedback += self._diagnose(spec, code, output) or failure_lines(suite.combined_output)
        if suite.timed_out:
            feedback.insert(0, "Coder test run exceeded the 10s sandbox timeout. Look for infinite loops, sleeps, or blocking I/O.")
        if not feedback:
            feedback = ["Tests did not pass. See execution_output for details."]

        return QAReport(
            tests_passed=False,
            total_tests=total,
            failed_tests=failed,
            execution_output=output,
            review_feedback=feedback,
            status="NEEDS_REVISION",
        )

    def _diagnose(self, spec: SpecArtifact, code: CodeArtifact, output: str) -> list[str]:
        if self._llm is None:
            return []
        # Both sections of `output` are already size-bounded by the sandbox.
        prompt = f"{render_spec(spec)}\n\n{render_code(code)}\n\n<sandbox_output>\n{output}\n</sandbox_output>"
        try:
            draft = self._llm.generate(
                system=REVIEWER_SYSTEM_PROMPT,
                prompt=prompt,
                output_type=ReviewDraft,
                effort=self._effort,
            )
        except LLMError as exc:
            # A failed diagnosis should not stop the loop. The raw output still reaches the Coder.
            logger.warning("[qa] LLM diagnosis unavailable: %s", exc)
            return []
        return [item.strip() for item in draft.review_feedback if item.strip()][:8]

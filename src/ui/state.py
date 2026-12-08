"""UI state: folds ``SquadEvent``s into a dashboard model.

Pure Python with no Streamlit import, so it can be unit-tested and the
rendering layer stays a thin view over this state.
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Literal

from src.agents.reviewer_agent import ACCEPTANCE_HEADER, CODER_SUITE_HEADER
from src.events import SquadEvent
from src.llm import LLMCall
from src.schemas import CodeArtifact, OrchestrationResult, QAReport, SpecArtifact

RunStatus = Literal["IN_PROGRESS", "CONVERGED", "TERMINATED", "ERROR"]
AgentName = Literal["spec", "coder", "qa"]

STATUS_LABELS: dict[RunStatus, str] = {
    "IN_PROGRESS": "🟡 IN PROGRESS",
    "CONVERGED": "🟢 CONVERGED (ALL TESTS PASS)",
    "TERMINATED": "🔴 TERMINATED (MAX CYCLES)",
    "ERROR": "🔴 ERROR",
}
STATUS_COLORS: dict[RunStatus, str] = {
    "IN_PROGRESS": "yellow",
    "CONVERGED": "green",
    "TERMINATED": "red",
    "ERROR": "red",
}


@dataclass(frozen=True, slots=True)
class TestOutcome:
    outcome: str  # PASSED | FAILED | ERROR | SKIPPED | XFAIL | XPASS
    test: str
    message: str

    @property
    def icon(self) -> str:
        return {"PASSED": "✅", "FAILED": "❌", "ERROR": "💥", "SKIPPED": "⏭️", "XFAIL": "➖", "XPASS": "⚠️"}.get(
            self.outcome, "•"
        )


_OUTCOME_RE = re.compile(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS) (\S+)(?: - (.*))?$", re.MULTILINE)


def split_sections(output: str) -> tuple[str, str | None]:
    """Split ``execution_output`` into (coder suite section, acceptance section or None)."""
    if ACCEPTANCE_HEADER not in output:
        return output, None
    coder, acceptance = output.split(ACCEPTANCE_HEADER, 1)
    return coder.replace(CODER_SUITE_HEADER, "", 1).strip("\n"), acceptance.strip("\n")


@dataclass(frozen=True, slots=True)
class AcceptanceOutcome:
    passed: bool
    call: str
    expectation: str
    detail: str

    @property
    def icon(self) -> str:
        return "✅" if self.passed else "❌"


_ACCEPTANCE_RE = re.compile(r"^(PASS|FAIL)  (.+?) -> (.+?) :: (.*)$", re.MULTILINE)


def parse_acceptance_outcomes(output: str) -> list[AcceptanceOutcome]:
    """Per-case results from the independent acceptance section (``PASS``/``FAIL`` lines)."""
    _, section = split_sections(output)
    if not section:
        return []
    return [
        AcceptanceOutcome(passed=m.group(1) == "PASS", call=m.group(2), expectation=m.group(3), detail=m.group(4))
        for m in _ACCEPTANCE_RE.finditer(section)
    ]


def acceptance_performed(output: str) -> bool:
    _, section = split_sections(output)
    return section is not None and not section.startswith("NOT PERFORMED")


def parse_test_outcomes(output: str) -> list[TestOutcome]:
    """Per-test outcomes of the Coder's suite, from pytest's ``-r`` short summary (one line per test)."""
    output, _ = split_sections(output)
    return [
        TestOutcome(outcome=m.group(1), test=m.group(2).removeprefix("test_solution.py::"), message=m.group(3) or "")
        for m in _OUTCOME_RE.finditer(output)
    ]


@dataclass(frozen=True, slots=True)
class TimelineEntry:
    timestamp: float
    agent: str
    icon: str
    message: str


@dataclass
class IterationView:
    iteration: int
    code: CodeArtifact | None = None
    report: QAReport | None = None
    injection: str | None = None
    injection_diff: str = ""
    injection_skipped: str | None = None

    @property
    def coder_suite_failed(self) -> bool | None:
        """True if the Coder's own pytest suite reported a failure or error."""
        if self.report is None:
            return None
        return any(o.outcome in {"FAILED", "ERROR"} for o in parse_test_outcomes(self.report.execution_output))

    @property
    def acceptance_failed(self) -> bool | None:
        """True if any independent acceptance case failed; None if not performed or not tested yet."""
        if self.report is None or not acceptance_performed(self.report.execution_output):
            return None
        return any(not o.passed for o in parse_acceptance_outcomes(self.report.execution_output))

    @property
    def injection_caught(self) -> bool | None:
        """True if QA rejected an injected build, False if the mutant survived, None if n/a."""
        if self.injection is None or self.report is None:
            return None
        return not self.report.tests_passed


@dataclass
class RunState:
    request: str
    max_iterations: int
    inject_bug: bool
    mode_label: str
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    status: RunStatus = "IN_PROGRESS"
    active_agent: AgentName | None = None
    current_iteration: int = 0
    spec: SpecArtifact | None = None
    iterations: dict[int, IterationView] = field(default_factory=dict)
    timeline: list[TimelineEntry] = field(default_factory=list)
    llm_calls: list[LLMCall] = field(default_factory=list)
    result: OrchestrationResult | None = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    # ----------------------------------------------------------------- derived

    @property
    def status_label(self) -> str:
        return STATUS_LABELS[self.status]

    @property
    def status_color(self) -> str:
        return STATUS_COLORS[self.status]

    @property
    def iteration_badge(self) -> str:
        return f"Iteration {self.current_iteration} / {self.max_iterations}"

    @property
    def elapsed_seconds(self) -> float:
        return (self.finished_at or time.time()) - self.started_at

    @property
    def latest_iteration(self) -> int | None:
        return max(self.iterations) if self.iterations else None

    @property
    def latest_report(self) -> QAReport | None:
        for i in sorted(self.iterations, reverse=True):
            if self.iterations[i].report is not None:
                return self.iterations[i].report
        return None

    @property
    def is_running(self) -> bool:
        return self.status == "IN_PROGRESS"

    # ------------------------------------------------------------------ events

    def _log(self, agent: str, icon: str, message: str, timestamp: float | None = None) -> None:
        self.timeline.append(TimelineEntry(timestamp or time.time(), agent, icon, message))

    def _view(self, iteration: int) -> IterationView:
        return self.iterations.setdefault(iteration, IterationView(iteration))

    def apply(self, event: SquadEvent) -> None:
        i, ts = event.iteration, event.timestamp
        match event.kind:
            case "spec_started":
                self.active_agent = "spec"
                self._log("Spec Agent", "📋", "Analyzing the product request…", ts)
            case "spec_completed":
                assert event.spec is not None
                self.spec = event.spec
                self._log(
                    "Spec Agent",
                    "📋",
                    f"Spec '{event.spec.feature_name}' ready: {len(event.spec.requirements)} requirements, "
                    f"{len(event.spec.test_cases)} acceptance criteria.",
                    ts,
                )
            case "coder_started":
                self.active_agent = "coder"
                self.current_iteration = i
                self._view(i)
                action = "Drafting implementation + tests" if i == 1 else "Revising code using QA feedback"
                self._log("Coder Agent", "💻", f"{action} (iteration {i}/{self.max_iterations})…", ts)
            case "bug_injected":
                view = self._view(i)
                view.injection, view.injection_diff = event.message, event.detail
                self._log("Adversary", "🐛", f"Injected logic flaw: {event.message}", ts)
            case "bug_injection_skipped":
                self._view(i).injection_skipped = event.message
                self._log("Adversary", "⚠️", f"Bug injection skipped: {event.message}", ts)
            case "code_completed":
                assert event.code is not None
                self._view(i).code = event.code
                impl_lines = event.code.implementation_code.count("\n") + 1
                test_lines = event.code.test_code.count("\n") + 1
                self._log(
                    "Coder Agent",
                    "💻",
                    f"Delivered solution.py ({impl_lines} lines) + test_solution.py ({test_lines} lines).",
                    ts,
                )
            case "qa_started":
                self.active_agent = "qa"
                self._log("QA Agent", "🧪", f"Running pytest in the sandbox (iteration {i})…", ts)
            case "qa_completed":
                assert event.report is not None
                view = self._view(i)
                view.report = event.report
                r = event.report
                if r.tests_passed:
                    self._log("QA Agent", "✅", f"Build approved: {r.total_tests}/{r.total_tests} tests passing.", ts)
                else:
                    self._log(
                        "QA Agent",
                        "❌",
                        f"Build rejected: {r.failed_tests}/{r.total_tests} tests failing, "
                        f"{len(r.review_feedback)} critique note(s) sent to the Coder.",
                        ts,
                    )
                acceptance = parse_acceptance_outcomes(r.execution_output)
                if acceptance:
                    ok = sum(o.passed for o in acceptance)
                    self._log("QA Agent", "🎯", f"Independent acceptance checks: {ok}/{len(acceptance)} cases passed.", ts)
                elif not acceptance_performed(r.execution_output) and ACCEPTANCE_HEADER in r.execution_output:
                    self._log("QA Agent", "⚠️", "No independent acceptance checks (no function-level cases in spec).", ts)
                if view.injection_caught is True and view.acceptance_failed and not view.coder_suite_failed:
                    self._log(
                        "QA Agent", "🛡️",
                        "Injected bug missed by the Coder's own tests but caught by the independent acceptance checks.",
                        ts,
                    )
                elif view.injection_caught is True:
                    self._log("QA Agent", "🛡️", "Injected bug detected by QA.", ts)
                elif view.injection_caught is False:
                    self._log(
                        "QA Agent", "⚠️",
                        "Injected bug survived both the Coder's tests and the acceptance checks (or none were defined).",
                        ts,
                    )
            case "run_completed":
                assert event.result is not None
                self.result = event.result
                self.active_agent = None
                self.finished_at = ts
                passed = event.result.final_report.status == "PASSED"
                self.status = "CONVERGED" if passed else "TERMINATED"
                n = len(event.result.iterations)
                if passed:
                    self._log("Orchestrator", "🏁", f"Converged after {n}/{self.max_iterations} iteration(s).", ts)
                else:
                    self._log(
                        "Orchestrator",
                        "🛑",
                        f"Terminated: tests still failing after {self.max_iterations} iterations (MAX_CYCLES_EXCEEDED).",
                        ts,
                    )

    def fail(self, message: str) -> None:
        self.status = "ERROR"
        self.error = message
        self.active_agent = None
        self.finished_at = time.time()
        self._log("Orchestrator", "💥", f"Run aborted: {message}")

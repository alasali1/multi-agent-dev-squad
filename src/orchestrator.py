"""Orchestration loop: Spec -> Coder -> QA -> (on failure, back to Coder) ...

Termination is strictly bounded. The Coder gets at most ``max_iterations``
attempts, and that value can never exceed ``MAX_ITERATIONS`` (4). If the last
attempt still fails QA, the final report is stamped ``MAX_CYCLES_EXCEEDED``
and a compact failure trace is logged.

Token-bloat control: every agent call is stateless and receives only typed
artifacts. The Spec is always included. A revision also gets the single most
recent CodeArtifact and QAReport. Raw message histories are never forwarded,
so per-call input size stays roughly constant across cycles.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from src.agents import CoderAgent, ReviewerAgent, SpecAgent
from src.events import EventHandler, SquadEvent, emit
from src.llm import StructuredLLM
from src.sandbox import DEFAULT_TIMEOUT_SECONDS, run_acceptance, run_tests
from src.schemas import CodeArtifact, IterationRecord, OrchestrationResult, QAReport

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 4


@dataclass
class Orchestrator:
    spec_agent: SpecAgent
    coder_agent: CoderAgent
    reviewer_agent: ReviewerAgent
    max_iterations: int = MAX_ITERATIONS
    on_event: EventHandler | None = None  # optional progress hook (used by the Streamlit UI)
    _trace: list[IterationRecord] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if not 1 <= self.max_iterations <= MAX_ITERATIONS:
            raise ValueError(f"max_iterations must be between 1 and {MAX_ITERATIONS}, got {self.max_iterations}")

    @classmethod
    def from_llm(
        cls,
        llm: StructuredLLM,
        *,
        max_iterations: int = MAX_ITERATIONS,
        sandbox_timeout: float = DEFAULT_TIMEOUT_SECONDS,
        on_event: EventHandler | None = None,
    ) -> Orchestrator:
        return cls(
            spec_agent=SpecAgent(llm),
            coder_agent=CoderAgent(llm),
            reviewer_agent=ReviewerAgent(
                llm,
                test_runner=lambda impl, tests: run_tests(impl, tests, timeout=sandbox_timeout),
                acceptance_runner=lambda impl, cases: run_acceptance(impl, cases, timeout=sandbox_timeout),
            ),
            max_iterations=max_iterations,
            on_event=on_event,
        )

    def run(self, request: str) -> OrchestrationResult:
        self._trace = []
        emit(self.on_event, SquadEvent("spec_started"))
        spec = self.spec_agent.run(request)
        emit(self.on_event, SquadEvent("spec_completed", spec=spec))

        code: CodeArtifact | None = None
        report: QAReport | None = None

        for iteration in range(1, self.max_iterations + 1):
            emit(self.on_event, SquadEvent("coder_started", iteration=iteration))
            code = self.coder_agent.run(
                spec,
                iteration=iteration,
                previous_report=report,
                previous_code=code,
            )
            emit(self.on_event, SquadEvent("code_completed", iteration=iteration, code=code))
            emit(self.on_event, SquadEvent("qa_started", iteration=iteration))
            report = self.reviewer_agent.run(spec, code)
            emit(self.on_event, SquadEvent("qa_completed", iteration=iteration, report=report))
            self._trace.append(
                IterationRecord(
                    iteration=iteration,
                    status=report.status,
                    total_tests=report.total_tests,
                    failed_tests=report.failed_tests,
                    review_feedback=report.review_feedback,
                )
            )
            if report.status == "PASSED":
                logger.info("[orchestrator] PASSED on iteration %d/%d", iteration, self.max_iterations)
                break
        else:
            assert report is not None
            report = report.model_copy(update={"status": "MAX_CYCLES_EXCEEDED"})
            self._log_failure_trace(spec.feature_name, report)

        assert code is not None and report is not None  # max_iterations >= 1
        result = OrchestrationResult(
            request=request,
            spec=spec,
            final_code=code,
            final_report=report,
            iterations=list(self._trace),
        )
        emit(self.on_event, SquadEvent("run_completed", iteration=len(self._trace), result=result))
        return result

    def _log_failure_trace(self, feature_name: str, final_report: QAReport) -> None:
        trace = {
            "feature": feature_name,
            "status": final_report.status,
            "max_iterations": self.max_iterations,
            "iterations": [record.model_dump() for record in self._trace],
            "final_execution_output": final_report.execution_output,
        }
        logger.error(
            "[orchestrator] MAX_CYCLES_EXCEEDED: tests still failing after %d iterations. "
            "Failure trace:\n%s",
            self.max_iterations,
            json.dumps(trace, indent=2),
        )

"""Progress events emitted while the squad runs.

The orchestrator (and optional wrappers such as the bug injector) call an
``EventHandler`` at every hand-off, so a UI can show each agent's progress
live without polling or reaching into orchestrator internals.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from src.schemas import CodeArtifact, OrchestrationResult, QAReport, SpecArtifact

EventKind = Literal[
    "spec_started",
    "spec_completed",
    "coder_started",
    "bug_injected",
    "bug_injection_skipped",
    "code_completed",
    "qa_started",
    "qa_completed",
    "run_completed",
]


@dataclass(frozen=True, slots=True)
class SquadEvent:
    kind: EventKind
    iteration: int = 0
    spec: SpecArtifact | None = None
    code: CodeArtifact | None = None
    report: QAReport | None = None
    result: OrchestrationResult | None = None
    message: str = ""
    detail: str = ""  # e.g. a unified diff for bug injections
    timestamp: float = field(default_factory=time.time)


EventHandler = Callable[[SquadEvent], None]


def emit(handler: EventHandler | None, event: SquadEvent) -> None:
    if handler is not None:
        handler(event)

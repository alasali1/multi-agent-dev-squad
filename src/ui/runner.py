"""Wiring helpers that assemble a squad for the UI."""

from __future__ import annotations

from src.agents import CoderAgent, ReviewerAgent, SpecAgent
from src.bug_injection import BugInjectingCoder
from src.events import EventHandler
from src.llm import StructuredLLM
from src.orchestrator import Orchestrator


def build_orchestrator(
    llm: StructuredLLM,
    *,
    max_iterations: int,
    inject_bug: bool,
    on_event: EventHandler | None,
) -> Orchestrator:
    coder: CoderAgent = BugInjectingCoder(llm, on_event=on_event) if inject_bug else CoderAgent(llm)
    return Orchestrator(
        spec_agent=SpecAgent(llm),
        coder_agent=coder,
        reviewer_agent=ReviewerAgent(llm),
        max_iterations=max_iterations,
        on_event=on_event,
    )

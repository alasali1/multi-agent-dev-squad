"""Interactive dashboard for the multi-agent dev squad.

Run with:
    uv run streamlit run streamlit_app.py
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import anthropic
import streamlit as st
from dotenv import load_dotenv

from src.demo import DEMO_REQUEST, DemoScenario, ScriptedLLM
from src.events import SquadEvent
from src.llm import DEFAULT_MODEL, AnthropicStructuredLLM, MeteredLLM, StructuredLLM
from src.orchestrator import MAX_ITERATIONS
from src.ui.components import (
    render_coder_terminal,
    render_flow,
    render_qa_console,
    render_spec_board,
    render_telemetry,
    render_timeline,
)
from src.ui.runner import build_orchestrator
from src.ui.state import RunState

logger = logging.getLogger(__name__)

LIVE_MODE = "Claude API (live)"
DEMO_MODE = "Offline demo (scripted LLM)"
TAB_LABELS = ["📋 Spec Board", "💻 Coder Terminal", "🧪 QA Test Runner", "🕒 Timeline"]


@dataclass(frozen=True)
class Settings:
    mode: str
    api_key: str | None
    model: str
    scenario: DemoScenario
    max_iterations: int
    inject_bug: bool
    fallbacks: bool

    @property
    def is_demo(self) -> bool:
        return self.mode == DEMO_MODE


def render_sidebar() -> Settings:
    with st.sidebar:
        st.header("⚙️ Squad settings")
        env_key = os.environ.get("ANTHROPIC_API_KEY")
        mode = st.radio(
            "LLM backend",
            [LIVE_MODE, DEMO_MODE],
            index=0 if env_key else 1,
            help="Demo mode needs no API key. Its LLM answers are scripted, but the code still runs in the real sandbox.",
        )
        api_key, model, scenario, fallbacks = env_key, DEFAULT_MODEL, "converges", True
        if mode == LIVE_MODE:
            if env_key:
                st.caption("🔑 Using ANTHROPIC_API_KEY from the environment.")
            else:
                api_key = st.text_input("Anthropic API key", type="password") or None
            model = st.text_input("Model", value=DEFAULT_MODEL)
            fallbacks = st.toggle("Server-side refusal fallbacks", value=True)
        else:
            scenario = st.radio(
                "Demo scenario",
                ["converges", "stubborn"],
                format_func=lambda s: {"converges": "Coder converges", "stubborn": "Stubborn coder (never converges)"}[s],
            )

        max_iterations = st.slider("Max iterations", 1, MAX_ITERATIONS, MAX_ITERATIONS)

        st.divider()
        st.subheader("🧨 Adversarial testing")
        inject_bug = st.toggle(
            "Inject a logic bug into the Coder's first pass",
            value=False,
            help=(
                "Flips one operator in the iteration-1 solution.py (for example `>=` to `>`) before QA sees it. "
                "The QA Agent should catch it, reject the build, and steer the Coder to a fix."
            ),
        )
    return Settings(mode, api_key, model, scenario, max_iterations, inject_bug, fallbacks)  # type: ignore[arg-type]


def make_llm(settings: Settings) -> StructuredLLM:
    if settings.is_demo:
        return ScriptedLLM(settings.scenario)
    client = anthropic.Anthropic(api_key=settings.api_key) if settings.api_key else anthropic.Anthropic()
    return AnthropicStructuredLLM(client, model=settings.model, enable_fallbacks=settings.fallbacks)


class Dashboard:
    """Placeholder layout that can be redrawn on every squad event."""

    def __init__(self) -> None:
        self.telemetry = st.empty()
        self.flow = st.empty()
        self.picker = st.empty()
        tabs = st.tabs(TAB_LABELS)
        self.panels = [tab.empty() for tab in tabs]

    def render(self, state: RunState, *, live: bool) -> None:
        with self.telemetry.container():
            render_telemetry(state)
        with self.flow.container():
            render_flow(state)

        iteration = state.latest_iteration
        if not live and len(state.iterations) > 1:
            options = sorted(state.iterations)
            with self.picker.container():
                picked = st.segmented_control(
                    "Inspect iteration",
                    options,
                    default=iteration,
                    format_func=lambda i: f"Iteration {i}",
                    key=f"iteration_picker_{state.run_id}",
                )
            iteration = picked if picked is not None else iteration

        with self.panels[0].container():
            render_spec_board(state)
        with self.panels[1].container():
            render_coder_terminal(state, iteration)
        with self.panels[2].container():
            render_qa_console(state, iteration)
        with self.panels[3].container():
            render_timeline(state)


def run_squad(request: str, settings: Settings, dashboard: Dashboard) -> None:
    metered = MeteredLLM(make_llm(settings))
    state = RunState(
        request=request,
        max_iterations=settings.max_iterations,
        inject_bug=settings.inject_bug,
        mode_label=settings.mode,
        llm_calls=metered.calls,
    )
    st.session_state["run"] = state

    def on_event(event: SquadEvent) -> None:
        state.apply(event)
        dashboard.render(state, live=True)

    orchestrator = build_orchestrator(
        metered, max_iterations=settings.max_iterations, inject_bug=settings.inject_bug, on_event=on_event
    )
    dashboard.render(state, live=True)
    try:
        orchestrator.run(request)
    except Exception as exc:  # surface any failure in the UI; Streamlit's stop/rerun use BaseException
        logger.exception("Squad run failed")
        state.fail(f"{type(exc).__name__}: {exc}")


def main() -> None:
    st.set_page_config(page_title="Multi-Agent Dev Squad", page_icon="🤖", layout="wide")
    load_dotenv()
    settings = render_sidebar()

    st.title("🤖 Multi-Agent Dev Squad")
    st.caption(
        "Spec Agent → Coder Agent → QA Agent. The squad iterates until the generated tests pass, "
        f"for at most {MAX_ITERATIONS} cycles. Code runs in an isolated pytest sandbox."
    )

    with st.form("request_form"):
        request = st.text_area(
            "Product request",
            value=DEMO_REQUEST if settings.is_demo else "",
            placeholder="Describe a feature or algorithmic task, e.g. 'Implement an LRU cache with get/put in O(1)'.",
            height=110,
            disabled=settings.is_demo,
            key=f"request_{'demo' if settings.is_demo else 'live'}",
            help="Demo mode always runs the scripted letter-grade task." if settings.is_demo else None,
        )
        flags = [f"max {settings.max_iterations} iterations"]
        if settings.inject_bug:
            flags.append("🐛 bug injection ON")
        st.caption(" · ".join([settings.mode, *flags]))
        submitted = st.form_submit_button("🚀 Run squad", type="primary")

    dashboard = Dashboard()

    if submitted:
        if settings.is_demo:
            request = DEMO_REQUEST
        if not request.strip():
            st.warning("Enter a product request first.")
        elif not settings.is_demo and not settings.api_key:
            st.warning("Add an Anthropic API key in the sidebar, or switch to the offline demo.")
        else:
            run_squad(request.strip(), settings, dashboard)
            st.rerun()  # redraw the finished run with interactive widgets (iteration picker)

    state: RunState | None = st.session_state.get("run")
    if state is not None:
        dashboard.render(state, live=False)
    else:
        with dashboard.telemetry.container():
            st.info("Submit a product request to start the squad. The panels below update live as agents work.")


main()

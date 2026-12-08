"""UI-layer tests: event folding, end-to-end demo runs, and a headless Streamlit run."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.demo import ScriptedLLM
from src.llm import MeteredLLM
from src.ui.runner import build_orchestrator
from src.ui.state import RunState, parse_test_outcomes

APP_PATH = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def _run_demo(*, scenario="converges", inject_bug=False, max_iterations=4):
    metered = MeteredLLM(ScriptedLLM(scenario, delay_seconds=0))
    state = RunState(
        request="demo", max_iterations=max_iterations, inject_bug=inject_bug, mode_label="test", llm_calls=metered.calls
    )
    kinds: list[str] = []

    def on_event(event):
        kinds.append(event.kind)
        state.apply(event)

    build_orchestrator(metered, max_iterations=max_iterations, inject_bug=inject_bug, on_event=on_event).run("demo")
    return state, kinds


def test_clean_run_converges_on_first_iteration():
    state, kinds = _run_demo()
    assert state.status == "CONVERGED"
    assert state.status_label == "🟢 CONVERGED (ALL TESTS PASS)"
    assert state.iteration_badge == "Iteration 1 / 4"
    assert kinds == [
        "spec_started", "spec_completed", "coder_started", "code_completed",
        "qa_started", "qa_completed", "run_completed",
    ]


def test_bug_injection_is_caught_and_self_corrected():
    state, kinds = _run_demo(inject_bug=True)

    assert "bug_injected" in kinds
    first, second = state.iterations[1], state.iterations[2]
    assert first.injection is not None and first.injection_caught is True
    assert first.report is not None and not first.report.tests_passed
    assert first.report.review_feedback  # critique notes reached the coder
    assert second.injection is None and second.report is not None and second.report.tests_passed
    assert state.status == "CONVERGED"
    assert state.iteration_badge == "Iteration 2 / 4"
    assert any(entry.icon == "🛡️" for entry in state.timeline)


def test_stubborn_coder_terminates_at_max_cycles():
    state, _ = _run_demo(scenario="stubborn", max_iterations=3)
    assert state.status == "TERMINATED"
    assert state.status_label == "🔴 TERMINATED (MAX CYCLES)"
    assert state.result is not None and state.result.final_report.status == "MAX_CYCLES_EXCEEDED"
    assert sorted(state.iterations) == [1, 2, 3]


def test_metered_llm_records_every_call():
    state, _ = _run_demo(inject_bug=True)
    names = [c.output_type for c in state.llm_calls]
    assert names == ["SpecArtifact", "CoderDraft", "ReviewDraft", "CoderDraft"]


def test_parse_test_outcomes():
    output = (
        "PASSED test_solution.py::test_a[1-A]\n"
        "FAILED test_solution.py::test_b - AssertionError: assert 'B' == 'A'\n"
        "ERROR test_solution.py - SyntaxError\n"
        "noise line\n"
    )
    outcomes = parse_test_outcomes(output)
    assert [(o.outcome, o.test) for o in outcomes] == [
        ("PASSED", "test_a[1-A]"),
        ("FAILED", "test_b"),
        ("ERROR", "test_solution.py"),
    ]
    assert outcomes[1].message == "AssertionError: assert 'B' == 'A'"
    assert outcomes[1].icon == "❌"


def test_fail_marks_error_state():
    state = RunState(request="x", max_iterations=4, inject_bug=False, mode_label="t")
    state.fail("boom")
    assert state.status == "ERROR" and state.error == "boom" and not state.is_running


# --------------------------------------------------------------------------- headless Streamlit


@pytest.fixture
def app(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    return AppTest.from_file(APP_PATH, default_timeout=60)


def _all_text(at) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.code] + [str(m.value) for m in at.metric]
    parts += [e.value for e in at.error] + [s.value for s in at.success] + [i.value for i in at.info]
    return "\n".join(str(p) for p in parts)


def test_streamlit_app_idle_render(app):
    app.run()
    assert not app.exception
    assert app.sidebar.radio[0].value == "Offline demo (scripted LLM)"  # no API key -> demo mode
    assert [t.label for t in app.tabs] == ["📋 Spec Board", "💻 Coder Terminal", "🧪 QA Test Runner", "🕒 Timeline"]


def test_streamlit_demo_run_with_bug_injection(app):
    app.run()
    app.sidebar.toggle[0].set_value(True)  # bug injection
    app.run()
    app.button[0].click()  # "Run squad" form submit
    app.run()

    assert not app.exception, app.exception
    text = _all_text(app)
    assert "CONVERGED (ALL TESTS PASS)" in text
    assert "Iteration 2 / 4" in text
    assert "Adversarial bug injected" in text or "Bug injected" in text
    assert "letter_grade" in text


# --------------------------------------------------------------------------- independent acceptance checks in the UI


def test_demo_run_reports_acceptance_results_per_iteration():
    from src.ui.state import parse_acceptance_outcomes

    state, _ = _run_demo(inject_bug=True)
    first = parse_acceptance_outcomes(state.iterations[1].report.execution_output)
    second = parse_acceptance_outcomes(state.iterations[2].report.execution_output)
    assert len(first) == len(second) == 12
    assert {o.call for o in first if not o.passed} == {
        "letter_grade(90)", "letter_grade(80)", "letter_grade(70)", "letter_grade(60)",
    }
    assert all(o.passed for o in second)
    assert any(e.icon == "🎯" for e in state.timeline)


def test_state_distinguishes_bug_caught_only_by_acceptance_checks():
    """The 3a scenario: weak Coder tests pass, independent acceptance checks fail."""
    from src.agents import ReviewerAgent
    from src.events import SquadEvent
    from src.schemas import CodeArtifact, SpecArtifact
    from tests.test_acceptance import CLAMP_BROKEN, CLAMP_SPEC, WEAK_TESTS

    code = CodeArtifact(implementation_code=CLAMP_BROKEN, test_code=WEAK_TESTS, iteration=1)
    report = ReviewerAgent(None).run(CLAMP_SPEC, code)
    state = RunState(request="x", max_iterations=4, inject_bug=True, mode_label="t")
    state.apply(SquadEvent("spec_completed", spec=CLAMP_SPEC))
    state.apply(SquadEvent("coder_started", iteration=1))
    state.apply(SquadEvent("bug_injected", iteration=1, message="m", detail="d"))
    state.apply(SquadEvent("code_completed", iteration=1, code=code))
    state.apply(SquadEvent("qa_completed", iteration=1, report=report))

    view = state.iterations[1]
    assert view.coder_suite_failed is False
    assert view.acceptance_failed is True
    assert view.injection_caught is True
    assert any("missed by the Coder's own tests" in e.message for e in state.timeline)
    assert isinstance(state.spec, SpecArtifact)


def test_streamlit_shows_both_suites(app):
    app.run()
    app.button[0].click()
    app.run()
    assert not app.exception, app.exception
    text = _all_text(app)
    assert "Coder test suite (pytest)" in text
    assert "Independent acceptance checks" in text
    assert "letter_grade(90)" in text
    assert len(app.dataframe) >= 1  # spec board acceptance table

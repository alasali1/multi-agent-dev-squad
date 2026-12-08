"""Streamlit view components. Each function renders one panel from ``RunState``.

These functions create no widgets, so they can be re-rendered into
``st.empty()`` placeholders on every event during a live run.
"""

from __future__ import annotations

import streamlit as st

from src.ui.state import (
    IterationView,
    RunState,
    acceptance_performed,
    parse_acceptance_outcomes,
    parse_test_outcomes,
    split_sections,
)

_LANE_STATE = {"working": ("🔄 Working", "yellow"), "done": ("✅ Done", "green"), "idle": ("⏳ Waiting", "gray")}


def _lane_header(title: str, state: str) -> None:
    label, color = _LANE_STATE[state]
    left, right = st.columns([3, 2], vertical_alignment="center")
    left.markdown(f"#### {title}")
    with right:
        st.badge(label, color=color)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- telemetry


def render_telemetry(state: RunState) -> None:
    cols = st.columns([1.3, 2.2, 1, 1, 1, 1])
    with cols[0]:
        st.caption("Iteration")
        st.badge(state.iteration_badge, icon="🔁", color="blue")
    with cols[1]:
        st.caption("Convergence status")
        st.badge(state.status_label, color=state.status_color)  # type: ignore[arg-type]

    report = state.latest_report
    if report is not None:
        passing = report.total_tests - report.failed_tests
        cols[2].metric("Tests passing", f"{passing}/{report.total_tests}")
    else:
        cols[2].metric("Tests passing", "-")

    calls = state.llm_calls
    tokens_in = sum(c.input_tokens or 0 for c in calls)
    tokens_out = sum(c.output_tokens or 0 for c in calls)
    cols[3].metric("LLM calls", len(calls))
    cols[4].metric("Tokens in / out", f"{tokens_in:,} / {tokens_out:,}" if calls else "-")
    cols[5].metric("Elapsed", f"{state.elapsed_seconds:.1f}s")

    if state.error:
        st.error(f"**Run aborted:** {state.error}", icon="💥")


# --------------------------------------------------------------------------- kanban flow


def _coder_card(view: IterationView, active: bool) -> None:
    with st.container(border=True):
        st.markdown(f"**Iteration {view.iteration}**")
        if view.injection:
            st.markdown("🐛 *Bug injected by adversary*")
        if view.injection_skipped:
            st.markdown("⚠️ *Injection skipped (nothing mutable)*")
        if view.code is None:
            st.markdown("🔄 coding…" if active else "…")
        else:
            lines = view.code.implementation_code.count("\n") + 1
            st.caption(f"solution.py · {lines} lines")


def _qa_card(view: IterationView, active: bool) -> None:
    with st.container(border=True):
        st.markdown(f"**Iteration {view.iteration}**")
        report = view.report
        if report is None:
            st.markdown("🔄 running pytest…" if active else "⏳ queued")
            return
        if report.tests_passed:
            st.markdown(f"✅ **Approved**: {report.total_tests}/{report.total_tests} passing")
        else:
            st.markdown(f"❌ **Rejected**: {report.failed_tests}/{report.total_tests} failing")
        acceptance = parse_acceptance_outcomes(report.execution_output)
        if acceptance:
            st.caption(f"🎯 acceptance {sum(o.passed for o in acceptance)}/{len(acceptance)}")
        if view.injection_caught is True:
            st.caption("🛡️ caught the injected bug")
        elif view.injection_caught is False:
            st.caption("⚠️ injected bug survived")


def render_flow(state: RunState) -> None:
    spec_lane, coder_lane, qa_lane = st.columns(3, gap="medium")

    with spec_lane, st.container(border=True):
        spec_state = "working" if state.active_agent == "spec" else ("done" if state.spec else "idle")
        _lane_header("📋 Spec Agent", spec_state)
        with st.container(border=True):
            if state.spec:
                st.markdown(f"**{state.spec.feature_name}**")
                st.caption(
                    f"{len(state.spec.requirements)} requirements · {len(state.spec.test_cases)} acceptance criteria"
                )
            else:
                st.markdown("🔄 analyzing request…" if spec_state == "working" else "…")

    with coder_lane, st.container(border=True):
        coder_state = (
            "working" if state.active_agent == "coder" else ("done" if state.iterations else "idle")
        )
        _lane_header("💻 Coder Agent", coder_state)
        for i in sorted(state.iterations):
            _coder_card(state.iterations[i], active=state.active_agent == "coder" and i == state.current_iteration)

    with qa_lane, st.container(border=True):
        qa_done = any(v.report for v in state.iterations.values())
        qa_state = "working" if state.active_agent == "qa" else ("done" if qa_done else "idle")
        _lane_header("🧪 QA Agent", qa_state)
        for i in sorted(state.iterations):
            view = state.iterations[i]
            if view.code is not None:
                _qa_card(view, active=state.active_agent == "qa" and i == state.current_iteration)


# --------------------------------------------------------------------------- agent panels


def render_spec_board(state: RunState) -> None:
    st.markdown("##### Product request")
    st.info(state.request)
    spec = state.spec
    if spec is None:
        st.markdown("🔄 *The Spec Agent is extracting requirements…*" if state.is_running else "*No spec produced.*")
        return

    st.markdown(f"### {spec.feature_name}")
    req_col, ac_col = st.columns(2, gap="large")
    with req_col:
        st.markdown("##### 📌 Requirements")
        st.markdown("\n".join(f"{n}. {r}" for n, r in enumerate(spec.requirements, start=1)))
    with ac_col:
        st.markdown("##### ✅ Acceptance criteria (executed independently by QA)")
        if not spec.test_cases:
            st.warning(
                "No function-level acceptance cases. This feature (class-based or stateful) is **not** protected "
                "by independent checks, so QA relies on the Coder's own tests.",
                icon="⚠️",
            )
        else:
            report = state.latest_report
            latest = {o.call: o for o in parse_acceptance_outcomes(report.execution_output)} if report else {}
            rows = []
            for case in spec.test_cases:
                outcome = latest.get(case.call_expr)
                rows.append(
                    {
                        "": outcome.icon if outcome else "☐",
                        "call": case.call_expr,
                        "expected": case.expectation,
                        "intent": case.description,
                    }
                )
            st.dataframe(rows, hide_index=True, width="stretch")
    st.markdown("##### 🔌 Interface contract")
    st.code(spec.interfaces, language="python")


def render_coder_terminal(state: RunState, iteration: int | None) -> None:
    if iteration is None or iteration not in state.iterations:
        st.markdown("⏳ *Waiting for the Coder Agent…*")
        return
    view = state.iterations[iteration]
    st.markdown(f"#### 💻 Coder Terminal: iteration {iteration} / {state.max_iterations}")

    if view.injection:
        st.error(
            f"**🐛 Adversarial bug injected into this build:** {view.injection}\n\n"
            "The QA Agent was not told about this change. Watch whether its test run catches it.",
            icon="🐛",
        )
        st.code(view.injection_diff, language="diff")
    elif view.injection_skipped:
        st.warning(f"Bug injection skipped: {view.injection_skipped}")

    if view.code is None:
        st.markdown("🔄 *Generating code…*")
        return
    impl_col, test_col = st.columns(2, gap="medium")
    with impl_col:
        st.markdown("**`solution.py`**")
        st.code(view.code.implementation_code, language="python", line_numbers=True)
    with test_col:
        st.markdown("**`test_solution.py`**")
        st.code(view.code.test_code, language="python", line_numbers=True)


def render_qa_console(state: RunState, iteration: int | None) -> None:
    if iteration is None or iteration not in state.iterations:
        st.markdown("⏳ *Waiting for a build to test…*")
        return
    view = state.iterations[iteration]
    report = view.report
    st.markdown(f"#### 🧪 QA Test Runner: iteration {iteration} / {state.max_iterations}")
    if report is None:
        st.markdown("🔄 *Running pytest in the sandbox…*" if state.is_running else "*Not tested.*")
        return

    passing = report.total_tests - report.failed_tests
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total tests", report.total_tests)
    c2.metric("Passing", passing)
    c3.metric("Failing", report.failed_tests)
    c4.metric("Verdict", "APPROVED" if report.tests_passed else "REJECTED")

    if view.injection_caught is True:
        st.success("🛡️ **QA caught the injected bug**: build rejected and feedback sent to the Coder.")
    elif view.injection_caught is False:
        st.warning("⚠️ **The injected bug survived.** The generated tests are too weak to detect it.")

    if view.injection_caught is True and view.acceptance_failed and not view.coder_suite_failed:
        st.info(
            "🎯 The Coder's own tests **missed** the injected bug. The **independent acceptance checks** caught it.",
        )

    outcomes = parse_test_outcomes(report.execution_output)
    acceptance = parse_acceptance_outcomes(report.execution_output)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("##### 1️⃣ Coder test suite (pytest)")
        if outcomes:
            st.markdown(
                "\n".join(
                    f"- {o.icon} `{o.test}`" + (f": {o.message}" if o.message else "") for o in outcomes
                )
            )
        else:
            st.caption("No per-test results (tests did not run, or output was truncated).")

        st.markdown("##### 2️⃣ Independent acceptance checks (Spec cases run by QA)")
        if acceptance:
            st.markdown(
                "\n".join(
                    f"- {o.icon} `{o.call}` → `{o.expectation}`" + ("" if o.passed else f": {o.detail}")
                    for o in acceptance
                )
            )
        elif not acceptance_performed(report.execution_output):
            st.warning("Not performed: the spec has no function-level cases, so this build is not independently checked.")
        else:
            st.caption("No acceptance results (run did not complete).")
    with right:
        st.markdown("##### 📝 Critique notes")
        if report.review_feedback:
            st.markdown("\n".join(f"{n}. {note}" for n, note in enumerate(report.review_feedback, start=1)))
        else:
            st.caption("None: all checks passed.")

    coder_raw, acceptance_raw = split_sections(report.execution_output)
    st.markdown("##### Raw pytest output (Coder test suite)")
    st.code(coder_raw, language="text", line_numbers=False)
    if acceptance_raw is not None:
        st.markdown("##### Raw acceptance runner output")
        st.code(acceptance_raw, language="text", line_numbers=False)


def render_timeline(state: RunState) -> None:
    if not state.timeline:
        st.caption("No events yet.")
        return
    start = state.timeline[0].timestamp
    st.markdown(
        "\n".join(
            f"- `+{entry.timestamp - start:6.1f}s` {entry.icon} **{entry.agent}**: {entry.message}"
            for entry in state.timeline
        )
    )

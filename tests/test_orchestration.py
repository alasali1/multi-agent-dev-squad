"""Orchestration and loop-termination tests.

Step 5 QA suite: Test 5 (Clean Convergence) and Test 6 (Iteration Boundary
Enforcement). Both use fully mocked agents, so they check the
orchestrator's control flow alone.

The integration tests further down drive the real agents with a scripted
fake LLM, and generated code runs in the real sandbox. No test makes
network calls.
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from unittest.mock import create_autospec

import pytest

from src.agents import CoderAgent, ReviewerAgent, SpecAgent
from src.agents.reviewer_agent import static_check
from src.llm import LLMError
from src.orchestrator import MAX_ITERATIONS, Orchestrator
from src.schemas import AcceptanceCase, CodeArtifact, CoderDraft, QAReport, ReviewDraft, SpecArtifact

SPEC = SpecArtifact(
    feature_name="clamp",
    requirements=["clamp(x, lo, hi) bounds x to [lo, hi]", "raise ValueError if lo > hi"],
    test_cases=[
        AcceptanceCase(description="inside range", function="clamp", args=["5", "0", "10"], kwargs=[], expect="return", expected="5"),
        AcceptanceCase(description="below range", function="clamp", args=["-1", "0", "10"], kwargs=[], expect="return", expected="0"),
        AcceptanceCase(description="invalid bounds", function="clamp", args=["1", "2", "1"], kwargs=[], expect="raise", expected="ValueError"),
    ],
    interfaces="def clamp(x: float, lo: float, hi: float) -> float",
)

GOOD_IMPL = """\
def clamp(x, lo, hi):
    if lo > hi:
        raise ValueError("lo > hi")
    return max(lo, min(x, hi))
"""

BUGGY_IMPL = """\
# marker:{marker}
def clamp(x, lo, hi):
    return min(x, hi)
"""

TESTS = """\
import pytest
from solution import clamp

@pytest.mark.parametrize("x,expected", [(5, 5), (-1, 0)])
def test_clamp(x, expected):
    assert clamp(x, 0, 10) == expected

def test_invalid_bounds():
    with pytest.raises(ValueError):
        clamp(1, 2, 1)
"""


@dataclass
class FakeLLM:
    """Returns queued responses per output type and records every prompt."""

    responses: dict[type, deque] = field(default_factory=lambda: defaultdict(deque))
    prompts: dict[type, list[str]] = field(default_factory=lambda: defaultdict(list))

    def queue(self, output_type: type, *items: object) -> FakeLLM:
        self.responses[output_type].extend(items)
        return self

    def generate(self, *, system, prompt, output_type, effort):
        self.prompts[output_type].append(prompt)
        item = self.responses[output_type].popleft()
        if isinstance(item, Exception):
            raise item
        return item


def _orchestrator(llm: FakeLLM, **kwargs) -> Orchestrator:
    return Orchestrator.from_llm(llm, **kwargs)


# ===========================================================================
# Step 5 - mocked squad helpers
# ===========================================================================


def _code(iteration: int, **_: object) -> CodeArtifact:
    return CodeArtifact(implementation_code=GOOD_IMPL, test_code=TESTS, iteration=iteration)


def _passing_report() -> QAReport:
    return QAReport(
        tests_passed=True, total_tests=3, failed_tests=0, execution_output="3 passed",
        review_feedback=[], status="PASSED",
    )


def _failing_report() -> QAReport:
    return QAReport(
        tests_passed=False, total_tests=3, failed_tests=2, execution_output="2 failed, 1 passed",
        review_feedback=["clamp ignores the lower bound"], status="NEEDS_REVISION",
    )


def _mocked_squad(*, report_factory):
    spec_agent = create_autospec(SpecAgent, instance=True)
    coder = create_autospec(CoderAgent, instance=True)
    reviewer = create_autospec(ReviewerAgent, instance=True)
    spec_agent.run.return_value = SPEC
    coder.run.side_effect = lambda spec, *, iteration, **kw: _code(iteration)
    reviewer.run.side_effect = lambda spec, code: report_factory()
    events: list[str] = []
    orchestrator = Orchestrator(
        spec_agent=spec_agent, coder_agent=coder, reviewer_agent=reviewer,
        on_event=lambda e: events.append(f"{e.kind}:{e.iteration}"),
    )
    return orchestrator, spec_agent, coder, reviewer, events


# ===========================================================================
# Step 5 - Test 5: Clean Convergence
# ===========================================================================


def test_5_clean_convergence_halts_after_first_iteration():
    orchestrator, spec_agent, coder, reviewer, events = _mocked_squad(report_factory=_passing_report)

    result = orchestrator.run("Write a clamp function")

    assert result.final_report.status == "PASSED"
    assert result.succeeded
    # Halted immediately: exactly one Coder pass and one QA pass, nothing after.
    spec_agent.run.assert_called_once_with("Write a clamp function")
    coder.run.assert_called_once()
    assert coder.run.call_args.kwargs["iteration"] == 1
    assert coder.run.call_args.kwargs["previous_report"] is None
    reviewer.run.assert_called_once()
    assert len(result.iterations) == 1
    assert result.final_code.iteration == 1
    assert "coder_started:2" not in events
    assert events[-1] == "run_completed:1"


# ===========================================================================
# Step 5 - Test 6: Iteration Boundary Enforcement
# ===========================================================================


def test_6_continuous_failures_terminate_at_exactly_max_iterations(caplog):
    assert MAX_ITERATIONS == 4
    orchestrator, _, coder, reviewer, events = _mocked_squad(report_factory=_failing_report)
    assert orchestrator.max_iterations == 4  # the default bound

    with caplog.at_level(logging.ERROR, logger="src.orchestrator"):
        result = orchestrator.run("Write a clamp function")

    assert result.final_report.status == "MAX_CYCLES_EXCEEDED"
    assert result.final_report.tests_passed is False
    assert not result.succeeded
    # Exactly 4 Coder/QA cycles: no fewer, no more.
    assert coder.run.call_count == 4
    assert reviewer.run.call_count == 4
    assert [c.kwargs["iteration"] for c in coder.run.call_args_list] == [1, 2, 3, 4]
    assert [r.iteration for r in result.iterations] == [1, 2, 3, 4]
    assert all(r.status == "NEEDS_REVISION" for r in result.iterations)
    assert result.final_code.iteration == 4
    assert "coder_started:5" not in events
    # Every revision got the previous QA feedback, and the failure trace was logged.
    assert all(c.kwargs["previous_report"] is not None for c in coder.run.call_args_list[1:])
    # The spec is produced once and the identical object is used on every iteration.
    assert all(c.args[0] is SPEC for c in coder.run.call_args_list)
    assert all(c.args[0] is SPEC for c in reviewer.run.call_args_list)
    assert "MAX_CYCLES_EXCEEDED" in caplog.text and "Failure trace" in caplog.text


# ===========================================================================
# Integration: real agents + scripted fake LLM + real sandbox
# ===========================================================================


def test_passes_on_first_iteration_without_reviewer_llm_call():
    llm = FakeLLM().queue(SpecArtifact, SPEC).queue(CoderDraft, CoderDraft(implementation_code=GOOD_IMPL, test_code=TESTS))

    result = _orchestrator(llm).run("Write a clamp function")

    assert result.succeeded
    assert result.final_report.status == "PASSED"
    assert result.final_report.total_tests == 3 + 3  # 3 Coder tests + 3 independent acceptance cases
    assert result.final_code.iteration == 1
    assert len(result.iterations) == 1
    assert llm.prompts[ReviewDraft] == []  # diagnosis is only requested on failure


def test_revises_with_qa_feedback_then_passes():
    llm = (
        FakeLLM()
        .queue(SpecArtifact, SPEC)
        .queue(
            CoderDraft,
            CoderDraft(implementation_code=BUGGY_IMPL.format(marker="v1"), test_code=TESTS),
            CoderDraft(implementation_code=GOOD_IMPL, test_code=TESTS),
        )
        .queue(ReviewDraft, ReviewDraft(review_feedback=["FIX-LOWER-BOUND: clamp ignores lo"]))
    )

    result = _orchestrator(llm).run("Write a clamp function")

    assert result.succeeded
    assert [r.status for r in result.iterations] == ["NEEDS_REVISION", "PASSED"]
    revision_prompt = llm.prompts[CoderDraft][1]
    assert "FIX-LOWER-BOUND" in revision_prompt  # QA feedback reached the coder
    assert "marker:v1" in revision_prompt  # and so did the previous attempt
    assert "failed" in revision_prompt  # plus the execution output


def test_terminates_with_max_cycles_exceeded(caplog):
    drafts = [CoderDraft(implementation_code=BUGGY_IMPL.format(marker=f"v{i}"), test_code=TESTS) for i in range(1, 6)]
    reviews = [ReviewDraft(review_feedback=[f"feedback-{i}"]) for i in range(1, 6)]
    llm = FakeLLM().queue(SpecArtifact, SPEC).queue(CoderDraft, *drafts).queue(ReviewDraft, *reviews)

    with caplog.at_level(logging.ERROR, logger="src.orchestrator"):
        result = _orchestrator(llm).run("Write a clamp function")

    assert not result.succeeded
    assert result.final_report.status == "MAX_CYCLES_EXCEEDED"
    assert not result.final_report.tests_passed
    assert len(llm.prompts[CoderDraft]) == MAX_ITERATIONS  # strict bound: exactly 4 attempts
    assert len(result.iterations) == MAX_ITERATIONS
    assert result.final_code.iteration == MAX_ITERATIONS
    assert "MAX_CYCLES_EXCEEDED" in caplog.text and "Failure trace" in caplog.text


def test_prompts_do_not_accumulate_history():
    drafts = [CoderDraft(implementation_code=BUGGY_IMPL.format(marker=f"v{i}"), test_code=TESTS) for i in range(1, 5)]
    reviews = [ReviewDraft(review_feedback=[f"feedback-{i}"]) for i in range(1, 5)]
    llm = FakeLLM().queue(SpecArtifact, SPEC).queue(CoderDraft, *drafts).queue(ReviewDraft, *reviews)

    _orchestrator(llm).run("Write a clamp function")

    assert len(llm.prompts[SpecArtifact]) == 1  # spec generated once, never regenerated in the loop
    prompts = llm.prompts[CoderDraft]
    last = prompts[-1]
    # Only the latest attempt and feedback are present; older ones are dropped.
    assert "marker:v3" in last and "feedback-3" in last
    assert "marker:v1" not in last and "feedback-1" not in last
    assert "marker:v2" not in last and "feedback-2" not in last
    # Revision prompt size stays flat across cycles instead of growing.
    sizes = [len(p) for p in prompts[1:]]
    assert max(sizes) - min(sizes) < 200


@pytest.mark.parametrize("bad", [0, MAX_ITERATIONS + 1])
def test_max_iterations_is_bounded(bad):
    with pytest.raises(ValueError):
        _orchestrator(FakeLLM(), max_iterations=bad)


def test_syntax_error_skips_sandbox():
    calls = []
    reviewer = ReviewerAgent(None, test_runner=lambda *a: calls.append(a))
    code = CodeArtifact(implementation_code="def f(:\n  pass", test_code=TESTS, iteration=1)

    report = reviewer.run(SPEC, code)

    assert report.status == "NEEDS_REVISION"
    assert calls == []
    assert any("SyntaxError in solution.py" in item for item in report.review_feedback)


def test_minimum_test_count_rule_removed_when_acceptance_checks_run():
    # One Coder test for three spec cases used to be rejected by the count rule. The acceptance
    # checks now verify all three cases independently, so a correct build passes.
    one_test = "from solution import clamp\n\ndef test_one():\n    assert clamp(5, 0, 10) == 5\n"
    report = ReviewerAgent(None).run(SPEC, CodeArtifact(implementation_code=GOOD_IMPL, test_code=one_test, iteration=1))
    assert report.status == "PASSED"
    assert report.total_tests == 1 + 3  # 1 Coder test + 3 acceptance cases


def test_coder_must_still_pass_its_own_suite_even_if_acceptance_passes():
    failing_own_test = "from solution import clamp\n\ndef test_wrong():\n    assert clamp(5, 0, 10) == 6\n"
    report = ReviewerAgent(None).run(
        SPEC, CodeArtifact(implementation_code=GOOD_IMPL, test_code=failing_own_test, iteration=1)
    )
    assert report.status == "NEEDS_REVISION"
    assert report.failed_tests == 1  # the Coder's test; all 3 acceptance cases passed


def test_reviewer_survives_llm_failure():
    llm = FakeLLM().queue(ReviewDraft, LLMError("boom"))
    code = CodeArtifact(implementation_code=BUGGY_IMPL.format(marker="x"), test_code=TESTS, iteration=1)

    report = ReviewerAgent(llm).run(SPEC, code)

    assert report.status == "NEEDS_REVISION"
    assert report.failed_tests == 2 + 2  # 2 Coder tests + 2 acceptance cases (below range, invalid bounds)
    assert report.review_feedback  # deterministic feedback still reaches the Coder
    assert any(item.startswith("ACCEPTANCE FAILED: clamp(-1, 0, 10)") for item in report.review_feedback)


def test_static_check_flags_missing_import_and_tests():
    code = CodeArtifact(implementation_code=GOOD_IMPL, test_code="x = 1\n", iteration=1)
    issues = static_check(code)
    assert any("never imports" in i for i in issues)
    assert any("no `test_*` functions" in i for i in issues)


def test_coder_strips_markdown_fences():
    fenced = CoderDraft(implementation_code=f"```python\n{GOOD_IMPL}```", test_code=f"```\n{TESTS}\n```")
    code = CoderAgent(FakeLLM().queue(CoderDraft, fenced)).run(SPEC, iteration=1)
    assert not code.implementation_code.startswith("```")
    assert not code.test_code.rstrip().endswith("```")


def test_spec_agent_rejects_empty_request():
    with pytest.raises(ValueError):
        SpecAgent(FakeLLM()).run("   ")

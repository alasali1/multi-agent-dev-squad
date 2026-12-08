"""Independent acceptance checks (audit issue 3a).

The Spec Agent's structured cases are executed by the QA Agent directly
against solution.py, in a separate sandbox process, and compared in plain
Python. These tests cover the runner's comparison rules and its isolation,
and show that weak or wrong Coder tests can no longer get a broken
implementation approved.
"""

from __future__ import annotations

import time

import pytest

from src.agents import ReviewerAgent
from src.agents.reviewer_agent import ACCEPTANCE_HEADER, CODER_SUITE_HEADER
from src.sandbox import run_acceptance
from src.schemas import AcceptanceCase, CodeArtifact, SpecArtifact


def case(function: str, args: list[str], expected: str, expect: str = "return", **kwargs: str) -> AcceptanceCase:
    return AcceptanceCase(
        description=f"{function} case",
        function=function,
        args=args,
        kwargs=[{"name": k, "value": v} for k, v in kwargs.items()],
        expect=expect,
        expected=expected,
    )


CLAMP_OK = """\
class BoundsError(ValueError):
    pass


def clamp(x, lo, hi):
    if lo > hi:
        raise BoundsError("lo > hi")
    return max(lo, min(x, hi))
"""
CLAMP_BROKEN = "def clamp(x, lo, hi):\n    return 42\n"
CLAMP_CASES = [
    case("clamp", ["5", "0", "10"], "5"),
    case("clamp", ["-1", "0", "10"], "0"),
    case("clamp", ["99", "0", "10"], "10"),
    case("clamp", ["1", "2", "1"], "ValueError", expect="raise"),
]
CLAMP_SPEC = SpecArtifact(
    feature_name="clamp",
    requirements=["clamp(x, lo, hi) bounds x to [lo, hi]", "raise ValueError if lo > hi"],
    test_cases=CLAMP_CASES,
    interfaces="def clamp(x: int, lo: int, hi: int) -> int",
)
WEAK_TESTS = "from solution import clamp\n\n" + "".join(
    f"def test_{i}():\n    assert True\n\n" for i in range(4)
)


def _outcomes(impl: str, cases: list[AcceptanceCase]) -> list[bool]:
    result = run_acceptance(impl, cases)
    assert result.error is None, result.error
    return [c.passed for c in result.cases]


# --------------------------------------------------------------------------- comparison rules


def test_correct_implementation_passes_all_cases():
    result = run_acceptance(CLAMP_OK, CLAMP_CASES)
    assert result.all_passed and (result.total, result.failed) == (4, 0)


def test_broken_implementation_fails_cases():
    result = run_acceptance(CLAMP_BROKEN, CLAMP_CASES)
    assert not result.all_passed
    assert result.failed == 4
    assert "expected 5, got 42" in result.cases[0].detail


@pytest.mark.parametrize(
    "returned,expected,passes",
    [
        ("2", "2", True),
        ("2.0", "2", False),  # float vs int
        ("True", "1", False),  # bool vs int
        ("[1, 2]", "(1, 2)", False),  # list vs tuple
        ("(1, 2)", "(1, 2)", True),
        ("0.1 + 0.2", "0.3", True),  # float tolerance
        ("[0.1 + 0.2, 'x']", "[0.3, 'x']", True),  # tolerance inside containers
        ("{'a': 0.1 + 0.2}", "{'a': 0.3}", True),
        ("float('nan')", "float('nan')", None),  # 'float(...)' is not a literal, rejected by the schema
        ("None", "None", True),
        ("{1, 2}", "{2, 1}", True),
    ],
)
def test_exact_type_and_float_tolerance_rules(returned, expected, passes):
    impl = f"def f():\n    return {returned}\n"
    if passes is None:
        with pytest.raises(ValueError):
            case("f", [], expected)
        return
    assert _outcomes(impl, [case("f", [], expected)]) == [passes]


def test_raise_matches_named_class_and_subclasses():
    cases = [
        case("clamp", ["1", "2", "1"], "ValueError", expect="raise"),  # BoundsError subclasses ValueError
        case("clamp", ["1", "2", "1"], "BoundsError", expect="raise"),  # custom class resolved from solution
        case("clamp", ["1", "2", "1"], "TypeError", expect="raise"),  # wrong exception type
        case("clamp", ["5", "0", "10"], "ValueError", expect="raise"),  # nothing raised
        case("clamp", ["1", "2", "1"], "NoSuchError", expect="raise"),  # unknown class
        case("clamp", ["1", "2", "1"], "5"),  # expected a value, got an exception
    ]
    result = run_acceptance(CLAMP_OK, cases)
    assert [c.passed for c in result.cases] == [True, True, False, False, False, False]
    assert "but raised BoundsError" in result.cases[2].detail
    assert "to be raised, but returned 5" in result.cases[3].detail
    assert "unknown exception class" in result.cases[4].detail


def test_keyword_arguments():
    assert _outcomes(CLAMP_OK, [case("clamp", ["5"], "5", lo="0", hi="10")]) == [True]


def test_arguments_are_fresh_for_every_case():
    impl = "def grow(xs):\n    xs.append(0)\n    return len(xs)\n"
    assert _outcomes(impl, [case("grow", ["[1]"], "2"), case("grow", ["[1]"], "2")]) == [True, True]


def test_missing_function_fails_that_case():
    result = run_acceptance(CLAMP_OK, [case("not_there", [], "1")])
    assert not result.cases[0].passed
    assert "no callable `not_there`" in result.cases[0].detail


def test_import_error_fails_every_case():
    result = run_acceptance("raise RuntimeError('boom at import')\n", CLAMP_CASES[:2])
    assert result.failed == 2
    assert all("importing solution.py failed" in c.detail for c in result.cases)


def test_stdout_noise_does_not_break_the_result_protocol():
    impl = "print('@@ACCEPTANCE_RESULTS@@ not json')\ndef f():\n    print('[]')\n    return 1\n"
    assert _outcomes(impl, [case("f", [], "1")]) == [True]


def test_infinite_loop_is_killed_and_reported():
    impl = "def f():\n    while True:\n        pass\n"
    started = time.perf_counter()
    result = run_acceptance(impl, [case("f", [], "1")], timeout=2)
    assert time.perf_counter() - started < 6
    assert result.timed_out and not result.all_passed
    assert "TIMEOUT" in (result.error or "")


def test_runner_process_does_not_see_secrets(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-secret")
    impl = "import os\ndef f():\n    return os.environ.get('ANTHROPIC_API_KEY')\n"
    assert _outcomes(impl, [case("f", [], "None")]) == [True]


# --------------------------------------------------------------------------- QA verdict (issue 3a)


def test_weak_coder_tests_no_longer_pass_a_broken_implementation():
    """Regression for audit probe A: `assert True` tests with a broken implementation used to be PASSED."""
    report = ReviewerAgent(None).run(
        CLAMP_SPEC, CodeArtifact(implementation_code=CLAMP_BROKEN, test_code=WEAK_TESTS, iteration=1)
    )
    assert report.status == "NEEDS_REVISION"
    assert report.tests_passed is False
    assert report.total_tests == 4 + 4 and report.failed_tests == 4  # Coder: 4/4 pass; acceptance: 4/4 fail
    assert any(item.startswith("ACCEPTANCE FAILED: clamp(5, 0, 10)") for item in report.review_feedback)


def test_wrong_coder_tests_cannot_approve_wrong_behaviour():
    # The Coder's tests assert the *buggy* behaviour (clamp ignores the lower bound) and pass.
    buggy = "def clamp(x, lo, hi):\n    if lo > hi:\n        raise ValueError\n    return min(x, hi)\n"
    wrong_tests = "from solution import clamp\n\ndef test_low():\n    assert clamp(-1, 0, 10) == -1\n"
    report = ReviewerAgent(None).run(CLAMP_SPEC, CodeArtifact(implementation_code=buggy, test_code=wrong_tests, iteration=1))
    assert report.status == "NEEDS_REVISION"
    assert any("clamp(-1, 0, 10) -> 0" in item for item in report.review_feedback)


def test_execution_output_separates_the_two_suites():
    report = ReviewerAgent(None).run(
        CLAMP_SPEC, CodeArtifact(implementation_code=CLAMP_OK, test_code=WEAK_TESTS, iteration=1)
    )
    assert report.status == "PASSED"
    out = report.execution_output
    assert out.index(CODER_SUITE_HEADER) < out.index(ACCEPTANCE_HEADER)
    assert "4/4 acceptance cases passed" in out


def test_spec_without_cases_is_flagged_as_unprotected():
    """Decision 3: class-based features have no acceptance cases and keep the original weakness."""
    class_spec = CLAMP_SPEC.model_copy(update={"test_cases": []})
    report = ReviewerAgent(None).run(
        class_spec, CodeArtifact(implementation_code=CLAMP_BROKEN, test_code=WEAK_TESTS, iteration=1)
    )
    assert report.status == "PASSED"  # documented limitation: weak tests are not caught without cases
    assert "NOT PERFORMED" in report.execution_output
    assert "NOT protected" in report.execution_output


def test_acceptance_runs_in_a_separate_process_from_coder_tests():
    # A Coder test file that monkeypatches the implementation cannot affect the acceptance run.
    sneaky_tests = (
        "import solution\n"
        "solution.clamp = lambda x, lo, hi: max(lo, min(x, hi))\n\n"
        "def test_patched():\n    assert solution.clamp(-1, 0, 10) == 0\n"
    )
    report = ReviewerAgent(None).run(
        CLAMP_SPEC, CodeArtifact(implementation_code=CLAMP_BROKEN, test_code=sneaky_tests, iteration=1)
    )
    assert report.status == "NEEDS_REVISION"

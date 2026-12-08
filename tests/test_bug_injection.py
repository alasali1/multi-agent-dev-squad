import ast

import pytest

from src.bug_injection import BugInjectingCoder, inject_logic_bug
from src.demo import CORRECT_IMPL, DEMO_SPEC, TESTS, ScriptedLLM
from src.sandbox import run_tests


def test_prefers_main_logic_over_guard_clauses():
    mutation = inject_logic_bug(CORRECT_IMPL)
    assert mutation is not None
    assert mutation.original_snippet == "score >= threshold"
    assert mutation.mutated_snippet == "score > threshold"
    # Only that span changes; comments, docstrings and formatting elsewhere are preserved.
    assert mutation.mutated_source == CORRECT_IMPL.replace("score >= threshold", "score > threshold")
    assert "-        if score >= threshold:" in mutation.diff
    assert "+        if score > threshold:" in mutation.diff


@pytest.mark.parametrize(
    ("source", "original", "mutated"),
    [
        ("def f(a, b):\n    return a < b\n", "a < b", "a <= b"),
        ("def f(a, b):\n    return a == b\n", "a == b", "a != b"),
        ("def f(a, b):\n    return a + b\n", "a + b", "a - b"),
        ("def f():\n    return True\n", "return True", "return False"),
    ],
)
def test_mutation_operators(source, original, mutated):
    mutation = inject_logic_bug(source)
    assert mutation is not None
    assert (mutation.original_snippet, mutation.mutated_snippet) == (original, mutated)
    ast.parse(mutation.mutated_source)


def test_guard_clause_is_used_only_as_last_resort():
    source = "def f(x):\n    if x < 0:\n        raise ValueError\n    return x\n"
    mutation = inject_logic_bug(source)
    assert mutation is not None and mutation.mutated_snippet == "x <= 0"


def test_handles_non_ascii_offsets():
    source = 'def f(x):\n    s = "héllo wörld"; return x > 1\n'
    mutation = inject_logic_bug(source)
    assert mutation is not None
    assert 'return x >= 1' in mutation.mutated_source
    assert '"héllo wörld"' in mutation.mutated_source


@pytest.mark.parametrize("source", ["def f():\n    return 'x'\n", "def broken(:\n", "X = 1 < 2\n"])
def test_returns_none_when_nothing_mutable(source):
    assert inject_logic_bug(source) is None


def test_injected_bug_is_caught_by_the_demo_suite():
    mutation = inject_logic_bug(CORRECT_IMPL)
    assert mutation is not None
    assert run_tests(CORRECT_IMPL, TESTS).tests_passed
    assert not run_tests(mutation.mutated_source, TESTS).tests_passed


def test_coder_injects_only_on_first_iteration_and_emits_event():
    events = []
    coder = BugInjectingCoder(ScriptedLLM(delay_seconds=0), on_event=events.append)

    first = coder.run(DEMO_SPEC, iteration=1)
    second = coder.run(DEMO_SPEC, iteration=2)

    assert first.implementation_code != CORRECT_IMPL
    assert second.implementation_code == CORRECT_IMPL
    assert first.test_code == TESTS  # tests are never tampered with
    assert [e.kind for e in events] == ["bug_injected"]
    assert events[0].detail.startswith("---")

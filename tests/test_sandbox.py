"""Sandbox isolation tests.

Step 5 QA suite: Tests 1-3 (passing execution, failing-assertion capture,
infinite-loop timeout). Additional isolation coverage follows below them.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.agents import ReviewerAgent
from src.sandbox import DEFAULT_TIMEOUT_SECONDS, run_tests, truncate_output
from src.schemas import AcceptanceCase, CodeArtifact, SpecArtifact

IMPL = "def add(a, b):\n    return a + b\n"

ADD_SPEC = SpecArtifact(
    feature_name="add",
    requirements=["add(a, b) returns a + b"],
    test_cases=[
        AcceptanceCase(description="adds", function="add", args=["1", "2"], kwargs=[], expect="return", expected="3")
    ],
    interfaces="def add(a: int, b: int) -> int",
)


def _process_alive(pid: int) -> bool:
    """Cross-platform liveness check that never signals or terminates the process."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        process_query_limited_information, still_active = 0x1000, 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
        if not handle:
            return False
        try:
            exit_code = wintypes.DWORD()
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            return bool(ok) and exit_code.value == still_active
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)  # signal 0 = existence check only (POSIX)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# ===========================================================================
# Step 5 - Test 1: Passing Execution
# ===========================================================================


def test_1_passing_execution_returns_exit_code_zero_and_tests_passed():
    tests = (
        "from solution import add\n\n"
        "def test_add_positive():\n    assert add(1, 2) == 3\n\n"
        "def test_add_negative():\n    assert add(-1, 1) == 0\n"
    )

    result = run_tests(IMPL, tests)

    assert result.exit_code == 0
    assert result.tests_passed is True
    assert result.timed_out is False
    assert (result.total_tests, result.passed_tests, result.failed_tests) == (2, 2, 0)


# ===========================================================================
# Step 5 - Test 2: Failing Assertion Capture
# ===========================================================================


def test_2_failing_assertion_is_captured_with_stack_trace():
    tests = "from solution import add\n\ndef test_deliberate_failure():\n    assert 1 == 2\n"

    # Sandbox level: non-zero exit code and the traceback in the captured output.
    result = run_tests(IMPL, tests)
    assert result.exit_code != 0
    assert result.tests_passed is False
    assert result.failed_tests == 1
    output = result.combined_output
    assert "assert 1 == 2" in output  # failing source line
    assert "AssertionError" in output  # exception type
    assert re.search(r"test_solution\.py:\d+", output)  # file:line frame of the stack trace

    # QA level: the same trace lands in QAReport.execution_output and the build is rejected.
    report = ReviewerAgent(None).run(
        ADD_SPEC, CodeArtifact(implementation_code=IMPL, test_code=tests, iteration=1)
    )
    assert report.tests_passed is False
    assert report.status == "NEEDS_REVISION"
    assert report.failed_tests == 1  # the deliberate failure; the independent acceptance case passes
    assert "assert 1 == 2" in report.execution_output
    assert "AssertionError" in report.execution_output
    assert any("test_deliberate_failure" in note for note in report.review_feedback)


# ===========================================================================
# Step 5 - Test 3: Infinite Loop Timeout
# ===========================================================================


def test_3_infinite_loop_times_out_and_process_is_killed(tmp_path, monkeypatch):
    """``while True: pass`` must be stopped by the 10 s limit, and the process must die.

    ``run_tests`` deliberately does not let the timeout escape as an exception.
    It converts ``subprocess.TimeoutExpired`` into a failed ``SandboxResult``
    (``timed_out=True``) so the QA Agent can report it to the Coder instead of
    crashing the loop. The test therefore checks both halves: the timeout
    exception really is raised by ``subprocess.run``, and the runner turns it
    into a safe failure.
    """
    assert DEFAULT_TIMEOUT_SECONDS == 10

    raised: list[BaseException] = []
    real_run = subprocess.run

    def spy_run(*args, **kwargs):
        try:
            return real_run(*args, **kwargs)
        except BaseException as exc:
            raised.append(exc)
            raise

    monkeypatch.setattr(subprocess, "run", spy_run)

    pid_file = tmp_path / "sandbox.pid"
    impl = "def spin():\n    while True:\n        pass\n"
    tests = (
        "import os\n"
        "from solution import spin\n\n"
        "def test_spin_forever():\n"
        f"    with open({str(pid_file)!r}, 'w') as fh:\n"
        "        fh.write(str(os.getpid()))\n"
        "    spin()\n"
    )

    started = time.perf_counter()
    result = run_tests(impl, tests)  # default 10 s limit
    elapsed = time.perf_counter() - started

    # The timeout exception was raised by the subprocess layer...
    assert len(raised) == 1 and isinstance(raised[0], subprocess.TimeoutExpired)
    # On Linux, TimeoutExpired reports the remaining wait (e.g. 9.99997s), not exactly 10.0.
    assert raised[0].timeout == pytest.approx(DEFAULT_TIMEOUT_SECONDS, abs=0.1)
    # ...and the runner turned it into a safe, reported failure.
    assert result.timed_out is True
    assert result.exit_code is None
    assert result.tests_passed is False
    assert result.failed_tests >= 1
    assert "TIMEOUT" in result.combined_output
    # Killed at the 10 s limit, with a small allowance for process start-up and teardown.
    assert DEFAULT_TIMEOUT_SECONDS <= elapsed < DEFAULT_TIMEOUT_SECONDS + 3

    # The process that ran the infinite loop is gone (allow up to 3 s for the OS to reap it).
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 3
    while _process_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _process_alive(pid), f"sandbox process {pid} still running after timeout"


# ===========================================================================
# Additional isolation coverage
# ===========================================================================


def test_failing_suite_counts_and_output():
    tests = "from solution import add\n\ndef test_ok():\n    assert add(1, 1) == 2\n\ndef test_bad():\n    assert add(1, 1) == 3\n"
    result = run_tests(IMPL, tests)
    assert not result.tests_passed
    assert (result.total_tests, result.passed_tests, result.failed_tests) == (2, 1, 1)
    assert "test_bad" in result.combined_output


def test_custom_timeout_is_respected():
    tests = "import time\nfrom solution import add\n\ndef test_hang():\n    time.sleep(60)\n"
    result = run_tests(IMPL, tests, timeout=2)
    assert result.timed_out
    assert result.duration_seconds < 5


def test_secrets_are_not_inherited(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-secret")
    tests = "import os\nfrom solution import add\n\ndef test_env():\n    assert 'ANTHROPIC_API_KEY' not in os.environ\n"
    assert run_tests(IMPL, tests).tests_passed


def test_runs_in_temporary_directory_that_is_removed():
    tests = "import os\nfrom solution import add\n\ndef test_cwd():\n    raise AssertionError('C' + 'WD=' + os.getcwd() + '|')\n"
    result = run_tests(IMPL, tests)
    match = re.search(r"CWD=(.+?)\|", result.stdout)
    assert match, result.stdout
    cwd = Path(match.group(1))
    assert "squad_sandbox_" in str(cwd)
    assert not cwd.exists()


def test_command_is_an_argument_list_without_shell(monkeypatch):
    captured: dict = {}
    real_run = subprocess.run

    def spy_run(cmd, *args, **kwargs):
        captured["cmd"], captured["kwargs"] = cmd, kwargs
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy_run)
    run_tests(IMPL, "from solution import add\n\ndef test_a():\n    assert add(1, 2) == 3\n")

    assert isinstance(captured["cmd"], list)
    assert captured["kwargs"].get("shell", False) is False
    assert captured["kwargs"]["timeout"] == DEFAULT_TIMEOUT_SECONDS


def test_import_error_is_a_failure():
    result = run_tests("def add(a, b)\n    return", "from solution import add\n\ndef test_a():\n    assert add(1, 2) == 3\n")
    assert not result.tests_passed
    assert result.failed_tests >= 1
    assert "SyntaxError" in result.combined_output


def test_no_tests_collected_is_not_a_pass():
    result = run_tests(IMPL, "from solution import add\n")
    assert not result.tests_passed
    assert result.total_tests == 0


@pytest.mark.parametrize("limit", [300, 1000])
def test_truncate_output_keeps_head_and_tail(limit):
    text = "HEAD" + "x" * 10_000 + "TAIL"
    out = truncate_output(text, limit=limit)
    assert out.startswith("HEAD") and out.endswith("TAIL")
    assert "truncated" in out
    assert len(out) < limit + 100
    assert truncate_output("short") == "short"

"""Sandboxed execution engine for generated code.

Two entry points share the same isolated executor (``_run_isolated``):

* ``run_tests``: writes ``solution.py`` and the Coder's ``test_solution.py``
  into a fresh ``tempfile.TemporaryDirectory`` and runs pytest on them.
* ``run_acceptance``: writes ``solution.py``, the Spec Agent's structured
  ``cases.json`` and the trusted ``_acceptance_runner.py`` into another fresh
  directory, and runs them in a separate process.

Isolation measures:

* **Hard timeout.** Defaults to 10 seconds. When it expires the child is
  killed and the run is reported as failed.
* **Throwaway working directory.** The child's cwd, HOME and TEMP all point
  inside the temporary directory, which is deleted afterwards.
* **Scrubbed environment.** The child gets an almost-empty environment, so
  secrets such as ``ANTHROPIC_API_KEY`` are never visible to generated code.
* **Isolated interpreter.** ``python -I`` ignores ``PYTHON*`` environment
  variables and the user site-packages directory. Pytest plugin auto-loading
  is disabled and the run is pinned to its own ``pytest.ini``.
* **POSIX resource limits.** CPU time, address space, file size and core
  dumps are capped.
* **Bounded output.** stdout and stderr go to files rather than pipes, so a
  child that leaves orphaned grandchildren cannot block the parent on a pipe.
  The captured text is truncated before it is handed to any LLM.

This is process-level isolation, not a security boundary. Generated code can
still use the network and read files the current user can read. For untrusted
workloads, run the whole squad inside a container or VM.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.schemas import AcceptanceCase

DEFAULT_TIMEOUT_SECONDS: float = 10.0
MAX_OUTPUT_CHARS: int = 6_000
IMPLEMENTATION_FILENAME = "solution.py"
TEST_FILENAME = "test_solution.py"

_MEMORY_LIMIT_BYTES = 1024 * 1024 * 1024  # 1 GiB address space
_FILE_SIZE_LIMIT_BYTES = 16 * 1024 * 1024  # 16 MiB per written file

# Pytest exit codes: https://docs.pytest.org/en/stable/reference/exit-codes.html
PYTEST_EXIT_OK = 0
PYTEST_EXIT_NO_TESTS = 5


@dataclass(frozen=True, slots=True)
class SandboxResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float
    total_tests: int
    passed_tests: int
    failed_tests: int  # failures + errors
    skipped_tests: int

    @property
    def tests_passed(self) -> bool:
        """True only if pytest exited cleanly and at least one test passed."""
        return (
            not self.timed_out
            and self.exit_code == PYTEST_EXIT_OK
            and self.failed_tests == 0
            and self.passed_tests > 0
        )

    @property
    def combined_output(self) -> str:
        parts: list[str] = []
        if self.timed_out:
            parts.append("[sandbox] TIMEOUT: execution exceeded the time limit and was killed.")
        parts.append(f"[sandbox] exit_code={self.exit_code} duration={self.duration_seconds:.2f}s")
        if self.stdout.strip():
            parts.append("--- stdout ---\n" + self.stdout.rstrip())
        if self.stderr.strip():
            parts.append("--- stderr ---\n" + self.stderr.rstrip())
        return truncate_output("\n".join(parts))


def truncate_output(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Keep the head and tail of long output.

    Pytest prints the first failure near the top and the summary at the end,
    so those are the parts worth keeping.
    """
    if len(text) <= limit:
        return text
    head = limit // 3
    tail = limit - head
    omitted = len(text) - limit
    return f"{text[:head]}\n... [{omitted} characters truncated] ...\n{text[-tail:]}"


def _sandbox_env(workdir: Path) -> dict[str, str]:
    env = {
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "HOME": str(workdir),
        "USERPROFILE": str(workdir),
        "TMPDIR": str(workdir),
        "TEMP": str(workdir),
        "TMP": str(workdir),
        "NO_COLOR": "1",
    }
    if sys.platform == "win32":
        # The Windows runtime needs SYSTEMROOT for basics like os.urandom/sockets.
        for key in ("SYSTEMROOT", "WINDIR"):
            if key in os.environ:
                env[key] = os.environ[key]
    return env


def _posix_limits(timeout: float) -> Callable[[], None] | None:
    if sys.platform == "win32":
        return None

    def apply() -> None:  # pragma: no cover - runs in the child process
        import resource

        cpu = int(timeout) + 1
        limits = (
            (resource.RLIMIT_CPU, (cpu, cpu)),
            (resource.RLIMIT_AS, (_MEMORY_LIMIT_BYTES, _MEMORY_LIMIT_BYTES)),
            (resource.RLIMIT_FSIZE, (_FILE_SIZE_LIMIT_BYTES, _FILE_SIZE_LIMIT_BYTES)),
            (resource.RLIMIT_CORE, (0, 0)),
        )
        for which, value in limits:
            try:
                resource.setrlimit(which, value)
            except (ValueError, OSError):
                pass  # limit not supported/allowed on this platform

    return apply


_SUMMARY_RE = re.compile(r"(\d+) (passed|failed|errors?|skipped)")


def _parse_counts(junit_path: Path, stdout: str) -> tuple[int, int, int, int]:
    """Return (total, passed, failed_including_errors, skipped)."""
    if junit_path.is_file():
        try:
            root = ET.parse(junit_path).getroot()
            suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
            total = sum(int(s.get("tests", 0)) for s in suites)
            failures = sum(int(s.get("failures", 0)) for s in suites)
            errors = sum(int(s.get("errors", 0)) for s in suites)
            skipped = sum(int(s.get("skipped", 0)) for s in suites)
            failed = failures + errors
            return total, max(total - failed - skipped, 0), failed, skipped
        except (ET.ParseError, ValueError):
            pass  # fall through to the text summary

    counts = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
    for number, label in _SUMMARY_RE.findall(stdout):
        counts["error" if label.startswith("error") else label] += int(number)
    failed = counts["failed"] + counts["error"]
    total = counts["passed"] + failed + counts["skipped"]
    return total, counts["passed"], failed, counts["skipped"]


@dataclass(frozen=True, slots=True)
class _ProcessOutcome:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float


_INTERPRETER_FLAGS = (
    "-I",  # isolated mode: no PYTHON* env vars, no user site, nothing prepended to sys.path
    "-B",  # don't write .pyc files
    "-X",
    "utf8",  # deterministic UTF-8 stdio regardless of the host locale
)


@contextmanager
def _sandbox_dirs() -> Iterator[tuple[Path, Path]]:
    """Fresh ``(workdir, logdir)`` inside a TemporaryDirectory that is deleted afterwards."""
    with tempfile.TemporaryDirectory(prefix="squad_sandbox_", ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        workdir, logdir = root / "work", root / "logs"
        workdir.mkdir()
        logdir.mkdir()
        yield workdir, logdir


def _run_isolated(cmd: list[str], workdir: Path, logdir: Path, timeout: float) -> _ProcessOutcome:
    """The single place generated code is executed: ``subprocess.run`` with no shell and a hard timeout."""
    stdout_path, stderr_path = logdir / "stdout.txt", logdir / "stderr.txt"
    exit_code: int | None
    timed_out = False
    start = time.perf_counter()
    with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
        try:
            completed = subprocess.run(
                cmd,
                cwd=workdir,
                env=_sandbox_env(workdir),
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                timeout=timeout,
                check=False,
                preexec_fn=_posix_limits(timeout),  # noqa: PLW1509 - single-threaded call site
                start_new_session=sys.platform != "win32",
            )
            exit_code = completed.returncode
        except subprocess.TimeoutExpired:
            exit_code = None
            timed_out = True
    return _ProcessOutcome(
        exit_code=exit_code,
        stdout=stdout_path.read_text(encoding="utf-8", errors="replace"),
        stderr=stderr_path.read_text(encoding="utf-8", errors="replace"),
        timed_out=timed_out,
        duration_seconds=time.perf_counter() - start,
    )


def run_tests(
    implementation_code: str,
    test_code: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    python_executable: str = sys.executable,
) -> SandboxResult:
    """Run the Coder's ``test_code`` against ``implementation_code`` with pytest in an isolated subprocess."""
    with _sandbox_dirs() as (workdir, logdir):
        (workdir / IMPLEMENTATION_FILENAME).write_text(implementation_code, encoding="utf-8")
        (workdir / TEST_FILENAME).write_text(test_code, encoding="utf-8")
        # Pins rootdir and stops pytest from picking up config from parent directories.
        (workdir / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")

        junit_path = logdir / "junit.xml"
        cmd = [
            python_executable,
            *_INTERPRETER_FLAGS,
            "-m",
            "pytest",
            TEST_FILENAME,
            "-q",
            "-rfEspxX",  # one summary line per test outcome (PASSED/FAILED/ERROR/...)
            "--no-header",
            "--color=no",
            "-p",
            "no:cacheprovider",
            f"--junitxml={junit_path}",
            "-o",
            "junit_family=xunit2",
        ]
        proc = _run_isolated(cmd, workdir, logdir, timeout)
        total, passed, failed, skipped = _parse_counts(junit_path, proc.stdout)

    if proc.timed_out and failed == 0:
        # A run that never finished counts as failed even if no test reported failure yet.
        failed = max(total - passed - skipped, 1)
        total = max(total, failed)

    return SandboxResult(
        exit_code=proc.exit_code,
        stdout=proc.stdout,
        stderr=proc.stderr,
        timed_out=proc.timed_out,
        duration_seconds=proc.duration_seconds,
        total_tests=total,
        passed_tests=passed,
        failed_tests=failed,
        skipped_tests=skipped,
    )


# ---------------------------------------------------------------------------
# Independent acceptance checks (Spec Agent cases, executed by the QA Agent)
# ---------------------------------------------------------------------------

_RUNNER_SOURCE_PATH = Path(__file__).with_name("_acceptance_runner.py")
_RUNNER_FILENAME = "_acceptance_runner.py"
_CASES_FILENAME = "cases.json"
RESULT_MARKER = "@@ACCEPTANCE_RESULTS@@"  # must match src/_acceptance_runner.py


@dataclass(frozen=True, slots=True)
class CaseResult:
    call: str
    expectation: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class AcceptanceResult:
    cases: tuple[CaseResult, ...]
    exit_code: int | None
    timed_out: bool
    duration_seconds: float
    stderr: str
    error: str | None  # runner-level failure (timeout or crash); already folded into the case results

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def failed(self) -> int:
        return sum(not c.passed for c in self.cases)

    @property
    def all_passed(self) -> bool:
        return self.error is None and self.failed == 0

    def report(self) -> str:
        """Plain-text listing for ``QAReport.execution_output``, with one ``PASS``/``FAIL`` line per case."""
        lines = [f"{self.total - self.failed}/{self.total} acceptance cases passed ({self.duration_seconds:.2f}s)"]
        if self.error:
            lines.append(f"[sandbox] {self.error}")
        for case in self.cases:
            status = "PASS" if case.passed else "FAIL"
            lines.append(f"{status}  {case.call} -> {case.expectation} :: {case.detail}")
        if self.stderr.strip() and not self.all_passed:
            lines.append("--- stderr ---\n" + self.stderr.rstrip())
        return truncate_output("\n".join(lines), limit=MAX_OUTPUT_CHARS // 2)


def run_acceptance(
    implementation_code: str,
    cases: Sequence[AcceptanceCase],
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    python_executable: str = sys.executable,
) -> AcceptanceResult:
    """Execute the Spec Agent's structured cases against ``implementation_code``.

    Runs in its own isolated subprocess, separate from the Coder's pytest run,
    so nothing in ``test_solution.py`` (for example monkeypatching
    ``solution``) can influence it. The directory contains only
    ``solution.py``, ``cases.json`` and the trusted runner script.
    """
    payload = [case.model_dump() for case in cases]
    with _sandbox_dirs() as (workdir, logdir):
        (workdir / IMPLEMENTATION_FILENAME).write_text(implementation_code, encoding="utf-8")
        (workdir / _CASES_FILENAME).write_text(json.dumps(payload), encoding="utf-8")
        (workdir / _RUNNER_FILENAME).write_text(_RUNNER_SOURCE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
        proc = _run_isolated([python_executable, *_INTERPRETER_FLAGS, _RUNNER_FILENAME], workdir, logdir, timeout)

    raw = _parse_runner_output(proc.stdout)
    error: str | None = None
    if proc.timed_out:
        error = f"TIMEOUT: acceptance run exceeded {timeout:g}s and was killed."
    elif raw is None:
        error = f"acceptance runner produced no results (exit_code={proc.exit_code})."
    elif len(raw) != len(cases):
        error = f"acceptance runner returned {len(raw)} results for {len(cases)} cases."

    if error is not None:
        results = tuple(CaseResult(c.call_expr, c.expectation, False, error) for c in cases)
    else:
        assert raw is not None
        results = tuple(
            CaseResult(c.call_expr, c.expectation, bool(r.get("passed")), str(r.get("detail", "")))
            for c, r in zip(cases, raw)
        )
    return AcceptanceResult(
        cases=results,
        exit_code=proc.exit_code,
        timed_out=proc.timed_out,
        duration_seconds=proc.duration_seconds,
        stderr=proc.stderr,
        error=error,
    )


def _parse_runner_output(stdout: str) -> list[dict] | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_MARKER):
            try:
                data = json.loads(line[len(RESULT_MARKER):])
            except json.JSONDecodeError:
                return None
            return data if isinstance(data, list) else None
    return None

# Multi-Agent Dev Squad

A 3-agent software development squad that turns a feature request into tested Python code. It iterates until the generated test suite passes or a hard iteration cap is reached.

```
request ──► Spec Agent ──► SpecArtifact
                               │
              ┌────────────────▼────────────────┐
              │  Coder Agent ──► CodeArtifact   │  ≤ 4 iterations
              │       ▲               │         │
              │       │ QAReport      ▼         │
              │       └──── QA Agent (sandbox)  │
              └────────────────┬────────────────┘
                               ▼
          PASSED  or  MAX_CYCLES_EXCEEDED (+ logged failure trace)
```

## Layout

| File | Role |
|---|---|
| `src/schemas.py` | Pydantic models: `SpecArtifact` (with structured `AcceptanceCase`s), `CodeArtifact`, `QAReport`, plus the LLM response formats and `OrchestrationResult` |
| `src/agents/spec_agent.py` | Request → `SpecArtifact` (edge cases, exact assertions, interfaces) |
| `src/agents/coder_agent.py` | `SpecArtifact` (+ latest `QAReport`/`CodeArtifact`) → `CodeArtifact` |
| `src/agents/reviewer_agent.py` | Static checks + sandbox run → `QAReport`; LLM diagnosis only on failure |
| `src/sandbox.py` | Isolated `subprocess.run()` executor (10 s timeout, temp dir, scrubbed env), used by `run_tests` (Coder's pytest suite) and `run_acceptance` (Spec cases) |
| `src/_acceptance_runner.py` | Trusted standalone script that runs the Spec Agent's cases inside the sandbox |
| `src/orchestrator.py` | The bounded Spec → Coder → QA loop (`MAX_ITERATIONS = 4`) |
| `src/llm.py` | `StructuredLLM` protocol + Claude adapter (structured outputs) |
| `src/app.py` | CLI |
| `streamlit_app.py`, `src/ui/` | Streamlit dashboard (event-driven state + view components) |
| `src/events.py` | Progress events emitted by the orchestrator (`on_event` hook) |
| `src/bug_injection.py` | AST mutation operator + `BugInjectingCoder` |
| `src/demo.py` | Scripted offline LLM for demos |

## Design decisions

- **Pass/fail is decided by code, not by the LLM.** A build passes only if all three checks pass:
  1. Static checks: syntax, the tests import `solution`, and at least one `test_*` function exists.
  2. The Coder's own pytest suite passes (exit code 0, at least one passing test).
  3. Every **independent acceptance case** passes.

  The reviewer LLM only explains failures and never changes the verdict.
- **Independent acceptance checks (audit issue 3a).**
  - The Spec Agent emits `test_cases` as structured `AcceptanceCase`s: `function`, `args`/`kwargs` as Python literals, `expect` (`return`/`raise`), and `expected`.
  - The QA Agent executes them against `solution.py` in a **separate** sandbox process, using a trusted runner script, and compares results in plain Python. Return values need exact type equality (with float tolerance); raises match the named exception class or a subclass.
  - As a result, weak or wrong Coder tests can no longer get a broken implementation approved.
  - `QAReport` keeps its original fields: `total_tests`/`failed_tests` count both suites, and `execution_output` has two labelled sections.
  - The spec is produced once and stays fixed for the whole run.
- **No token bloat.** Every LLM call is a single stateless request built from typed artifacts. A revision sees the spec plus only the *latest* code and QA report, and execution output is truncated to about 6 KB. Prompt size stays flat across cycles (checked in `tests/test_orchestration.py::test_prompts_do_not_accumulate_history`).
- **Strict termination.** `max_iterations` must be in `[1, 4]`. On exhaustion the final report is re-stamped `MAX_CYCLES_EXCEEDED`, and a JSON failure trace with per-iteration status, counts, feedback, and the last output is logged at ERROR level.
- **Model.** `claude-opus-5-5` with adaptive thinking. Effort is `high` for the coder and `medium` for spec and review. Server-side refusal fallbacks (`fallbacks: "default"`) are enabled by default; turn them off with `--no-fallbacks`.

## Known limitations of the acceptance checks

- **Function-level only.** Class-based or stateful features get `test_cases: []`. Those builds are **not** protected against weak Coder tests; the UI and `execution_output` flag this.
- **The spec is the oracle.** A wrong expected value can fail a correct implementation *or* approve a wrong one, if it matches the bug. The spec cannot be corrected mid-run.
- **Hardcoding is not detected.** The Coder sees the cases and could special-case those exact inputs. This is deferred.
- **Results are only as trustworthy as the sandbox.** Code under test can still forge its own results (audit issue 3b, open).
- Values must be Python literals, and types are compared exactly (`2` ≠ `2.0`, list ≠ tuple).

## Sandbox guarantees and limits

The child process runs `python -I -B -X utf8 -m pytest` inside a fresh `TemporaryDirectory` with:

- a 10 s timeout
- a minimal environment, so API keys are not inherited
- plugin autoloading disabled
- an isolated `pytest.ini`
- on POSIX: CPU, memory, and file-size rlimits

**This is process isolation, not a security boundary.** Generated code can still reach the network and read files your user can read. For untrusted workloads, run the squad in a container or VM.

## Interactive dashboard (Streamlit)

```bash
uv run streamlit run streamlit_app.py
```

- **Product request input.** Submit any feature or algorithmic task.
- **Kanban flow.** Spec, Coder, and QA lanes, with one card per iteration and live status chips.
- **Agent tabs:**
  - 📋 **Spec Board**: requirements, acceptance criteria, and the interface contract.
  - 💻 **Coder Terminal**: syntax-highlighted `solution.py` and `test_solution.py` for each iteration.
  - 🧪 **QA Test Runner**: per-test ✅/❌ assertions, critique notes, and raw pytest output.
  - 🕒 **Timeline**: every hand-off, timestamped.
- **Telemetry.**
  - An `Iteration N / 4` badge.
  - A convergence status: 🟡 IN PROGRESS, 🟢 CONVERGED (ALL TESTS PASS), or 🔴 TERMINATED (MAX CYCLES).
  - Tests passing, LLM calls, tokens, and elapsed time.
- **🧨 Adversarial bug injection** (sidebar toggle).
  - Flips one operator in the Coder's first-pass `solution.py`, for example `>=` to `>`, and shows the diff.
  - The QA Agent is not told. It catches the regression, rejects the build, and its feedback guides the Coder's fix in iteration 2.
  - If the mutant *survives*, the UI flags it: the generated tests are too weak.
- **Offline demo mode.** Selected automatically when no API key is set. The LLM is scripted with a letter-grade task and a "stubborn coder" scenario that reaches 🔴 TERMINATED. The code still runs in the real sandbox, so all verdicts are genuine.

Pick another iteration with the selector above the tabs once the run finishes.

## Usage

```bash
uv sync
cp .env.example .env              # add ANTHROPIC_API_KEY
uv run python -m src.app "Write a function that validates and normalizes US phone numbers"
uv run python -m src.app --request-file feature.txt --output-dir out/ --max-iterations 3
```

Outputs go to `output/`: `solution.py`, `test_solution.py`, and `result.json` (the full `OrchestrationResult`). The exit code is `0` on PASSED, `1` on MAX_CYCLES_EXCEEDED, and `2` on an unusable LLM response.

## Docker

```bash
cp .env.example .env                       # optional: add ANTHROPIC_API_KEY (otherwise offline demo mode)
docker compose up -d --build               # dashboard at http://localhost:8501
docker compose down                        # stop

# CLI inside the container (results land in ./output on the host)
docker compose run --rm squad python -m src.app "Write a function that reverses words in a sentence"

# Run the test suite inside the container
docker compose run --rm squad pytest -p no:cacheprovider
```

**Image:**
- Multi-stage build: dependencies are installed from `uv.lock` with `uv sync --frozen`, so versions match local development exactly.
- Python 3.12 slim base image.
- Runs as the unprivileged user `squad` (uid 10001).
- Has a health check on `/_stcore/health`.
- `.env` is excluded by `.dockerignore`. The API key is only injected at runtime and is never baked into the image.

**Hardening in `compose.yaml`:** generated code runs inside this container, so it is locked down.
- Read-only root filesystem; only `/tmp`, `$HOME` (both tmpfs) and `./output` are writable.
- All Linux capabilities dropped, plus `no-new-privileges`.
- Process, memory and CPU limits.
- The port is bound to `127.0.0.1` only, because Streamlit has no authentication.

**Limitations:**
- The container still needs outbound network access to reach the Claude API. Generated code shares that network access.
- On Linux hosts, create `./output` yourself (`mkdir output`) before the first CLI run. Otherwise Docker creates it as root and the container can't write to it.

## Tests

```bash
uv run pytest
```

The suite runs offline. A scripted fake LLM drives the orchestrator, while generated code is executed by the real sandbox. The Claude adapter is checked against a mock HTTP transport.

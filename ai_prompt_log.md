# AI Prompt Log: Multi-Agent Dev Squad Audit

**System:** a 3-agent squad (Spec → Coder → QA) that writes Python code and tests, runs them in a sandbox, and revises until the tests pass, for at most 4 iterations.

**Audit result:** all 4 audit items **PASS**. While auditing item 3, we found one additional problem (**issue 3a**) and fixed it.

| # | Audit item | Result |
|---|---|---|
| 1 | Arbitrary Code Execution & Sandbox Escapes | ✅ PASS |
| 2 | Context Bloat & Scratchpad Accumulation | ✅ PASS |
| 3 | Agent Collusion / "Sycophancy Trap" | ✅ PASS (issue 3a found and **fixed**) |
| 4 | Infinite Refinement Loops | ✅ PASS |

---

## 1. Arbitrary Code Execution (ACE) & Sandbox Escapes: ✅ PASS

**Question:** Did the AI use `subprocess.run(shell=True)`?

**Remediation required:** `shell=False`, arguments passed as a list, `timeout=10`, isolated temporary directory.

| Requirement | Status |
|---|---|
| No `shell=True` | ✅ Never used anywhere in the code |
| Arguments passed as a list | ✅ `[python, "-I", "-m", "pytest", "test_solution.py", ...]` |
| Timeout = 10 s | ✅ Enforced; an infinite loop is killed at 10 s (Test 3) |
| Isolated temp directory | ✅ Each run uses a fresh `tempfile.TemporaryDirectory`, deleted afterwards |

**Bonus:** secrets such as the API key are removed from the sandbox environment.

---

## 2. Context Bloat & Scratchpad Accumulation: ✅ PASS

**Question:** Did the orchestrator append all previous iterations of raw code, stack traces, and compiler dumps into a single growing context array?

**Remediation required:** on iteration 2+, the Coder receives only the `SpecArtifact`, its most recent `CodeArtifact`, and the latest `QAReport`.

| Requirement | Status |
|---|---|
| No growing message history | ✅ Every LLM call is a single, fresh request |
| Coder gets only Spec + latest Code + latest QAReport | ✅ Older iterations are never sent |
| Error output is bounded | ✅ Test output is cut to about 6 KB |

**Verified by a test:** the prompt for iteration 4 contains nothing from iterations 1–2, and the prompt size stays flat.

---

## 3. Agent Collusion / "Sycophancy Trap": ✅ PASS (issue 3a found and fixed)

**Question:** Does the Reviewer decide pass/fail by having an LLM read the test logs, instead of using the real pytest return code?

**Remediation required:** `tests_passed` must be linked to `exit_code == 0` from the real test subprocess.

| Requirement | Status |
|---|---|
| No LLM decides pass/fail | ✅ The LLM only explains failures; it can't change the verdict |
| `tests_passed` linked to `exit_code == 0` | ✅ Requires exit code 0 and at least one passing test, with no failures and no timeout |

### ⚠️ Problem found: issue 3a, "the Coder grades its own homework"

Even with a deterministic verdict, the **Coder writes both the code and the tests that judge it**. Weak or wrong tests could get broken code approved.

**Proof (audit probe):**

```python
# solution.py: broken
def clamp(x, lo, hi):
    return 42

# test_solution.py: tests that check nothing
def test_1(): assert True
def test_2(): assert True
def test_3(): assert True
```

**Result before the fix: `PASSED` ✅.** A broken build was approved.

### 🔧 How we fixed it

The QA Agent now checks the code against an **independent source of truth**: test cases written by the Spec Agent.

```
Spec Agent  ──► structured test cases (function, inputs, expected output)
Coder Agent ──► solution.py + its own tests
QA Agent    ──► Check 1: the Coder's own tests must pass
                Check 2: QA runs the Spec's cases directly against solution.py   ◄── NEW
                PASS only if BOTH pass. Decided by plain Python, not an LLM.
```

**Test case format, before (plain English):**

```
"clamp(-1, 0, 10) -> 0"
```

**After (structured data):**

```json
{"function": "clamp", "args": ["-1", "0", "10"], "expect": "return", "expected": "0"}
```

### Changes made

| File | Change |
|---|---|
| `src/schemas.py` | New `AcceptanceCase` model; `SpecArtifact.test_cases` changed from `list[str]` to `list[AcceptanceCase]` |
| `src/_acceptance_runner.py` | **New.** Runs the Spec's cases inside the sandbox and compares results exactly |
| `src/sandbox.py` | New `run_acceptance()`, in a separate sandbox process with the same 10 s timeout and isolation |
| `src/agents/reviewer_agent.py` | PASS now requires both checks; failed cases are sent to the Coder as feedback |
| `src/agents/spec_agent.py`, `coder_agent.py` | Prompts updated for structured test cases |
| `src/ui/` | Dashboard shows both test suites separately |

**Unchanged:** the 3-agent architecture, the 4-iteration limit, and the `QAReport` fields.

### Before vs. after

| Scenario | Before | After |
|---|---|---|
| Broken code + `assert True` tests | ✅ PASSED | ❌ **NEEDS_REVISION** |
| Buggy code + tests that assert the bug | ✅ PASSED | ❌ **NEEDS_REVISION** |
| Correct code + correct tests | ✅ PASSED | ✅ PASSED |

Verified by 26 new tests (`tests/test_acceptance.py`). Full suite: **145 passed**.

### Remaining limitations

1. **Functions only.** Class-based features have no structured cases, so they are not protected by this fix.
2. **The spec must be correct.** A wrong expected value can fail correct code or approve wrong code.
3. **Hardcoding.** The Coder could special-case the exact test inputs (deferred).
4. **Faked results.** Generated code could still forge its own test results (issue 3b, open).

---

## 4. Infinite Refinement Loops: ✅ PASS

**Question:** Does the orchestrator guarantee termination if the Coder and QA disagree or flip-flop between syntax errors? Does `iteration >= max_iterations` unconditionally trigger an exit?

| Requirement | Status |
|---|---|
| Loop always terminates | ✅ Fixed `for` loop over iterations 1–4; no `while`, no retries |
| Limit can't exceed 4 | ✅ Any value outside 1–4 is rejected |
| Reaching the limit always exits | ✅ Ends with `status="MAX_CYCLES_EXCEEDED"` and a logged failure trace |
| Flip-flopping syntax errors | ✅ Tested: still stops at exactly 4 iterations |

**Verified by a test (Test 6):** continuous failures stop after exactly 4 Coder/QA cycles, with no 5th attempt.

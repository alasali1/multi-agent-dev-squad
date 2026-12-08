"""Independent acceptance runner.

This file is copied verbatim into the sandbox directory next to ``solution.py``
and ``cases.json``, then executed in its own isolated subprocess. It is
trusted squad code; no LLM writes or edits it. Standard library only. It must
not import anything from ``src``.

For each case it calls ``solution.<function>(*args, **kwargs)`` and compares
the outcome with the Spec Agent's expectation:

* expect == "return": the value must equal the expected literal and have
  exactly the same type (``True`` is not ``1``, a tuple is not a list, ``2``
  is not ``2.0``). Floats, including floats nested in lists, tuples and dict
  values, are compared with ``math.isclose``.
* expect == "raise": the raised exception must be an instance of the named
  class, looked up in builtins and then in ``solution``. Subclasses count.

Results are printed as one JSON line prefixed with ``RESULT_MARKER``. The
parent reads the last such line, so ``print()`` calls inside ``solution``
cannot corrupt the protocol by accident. (Deliberate forgery is audit issue
3b, which is accepted as out of scope.)
"""

from __future__ import annotations

import ast
import builtins
import importlib
import json
import math
import os
import sys

RESULT_MARKER = "@@ACCEPTANCE_RESULTS@@"
_MAX_REPR = 200


def _short(value: object) -> str:
    try:
        text = repr(value)
    except Exception as exc:  # a broken __repr__ must not crash the runner
        text = f"<unrepresentable {type(value).__name__}: {exc}>"
    return text if len(text) <= _MAX_REPR else text[:_MAX_REPR] + "…"


def _equal(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, float):
        assert isinstance(actual, float)
        if math.isnan(expected):
            return math.isnan(actual)
        return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(expected, (list, tuple)):
        assert isinstance(actual, (list, tuple))
        return len(actual) == len(expected) and all(_equal(a, e) for a, e in zip(actual, expected))
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        return actual.keys() == expected.keys() and all(_equal(actual[k], expected[k]) for k in expected)
    return actual == expected


def _resolve_exception(name: str, module: object) -> type[BaseException] | None:
    candidate = getattr(builtins, name, None) or getattr(module, name, None)
    if isinstance(candidate, type) and issubclass(candidate, BaseException):
        return candidate
    return None


def _call_expr(case: dict) -> str:
    parts = [*case["args"], *(f"{kw['name']}={kw['value']}" for kw in case["kwargs"])]
    return f"{case['function']}({', '.join(parts)})"


def _run_case(module: object, case: dict) -> dict:
    record = {"call": _call_expr(case), "passed": False, "detail": ""}
    function = getattr(module, case["function"], None)
    if not callable(function):
        record["detail"] = f"solution.py has no callable `{case['function']}`"
        return record

    # Arguments are re-parsed for every case, so in-place mutation cannot leak between cases.
    args = [ast.literal_eval(a) for a in case["args"]]
    kwargs = {kw["name"]: ast.literal_eval(kw["value"]) for kw in case["kwargs"]}

    try:
        actual = function(*args, **kwargs)
    except BaseException as exc:  # SystemExit/KeyboardInterrupt raised by solution count as outcomes too
        raised = f"{type(exc).__name__}: {_short(str(exc))}"
        if case["expect"] == "raise":
            expected_cls = _resolve_exception(case["expected"], module)
            if expected_cls is None:
                record["detail"] = f"unknown exception class `{case['expected']}` (raised {raised})"
            elif isinstance(exc, expected_cls):
                record["passed"], record["detail"] = True, f"raised {raised}"
            else:
                record["detail"] = f"expected {case['expected']}, but raised {raised}"
        else:
            record["detail"] = f"expected {case['expected']}, but raised {raised}"
        return record

    if case["expect"] == "raise":
        record["detail"] = f"expected {case['expected']} to be raised, but returned {_short(actual)}"
        return record
    expected = ast.literal_eval(case["expected"])
    if _equal(actual, expected):
        record["passed"], record["detail"] = True, f"returned {_short(actual)}"
    else:
        type_note = "" if type(actual) is type(expected) else f" ({type(actual).__name__} vs {type(expected).__name__})"
        record["detail"] = f"expected {_short(expected)}, got {_short(actual)}{type_note}"
    return record


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)  # `python -I` does not add the script's directory to sys.path
    with open(os.path.join(here, "cases.json"), encoding="utf-8") as fh:
        cases = json.load(fh)

    try:
        module = importlib.import_module("solution")
    except BaseException as exc:
        detail = f"importing solution.py failed: {type(exc).__name__}: {_short(str(exc))}"
        results = [{"call": _call_expr(c), "passed": False, "detail": detail} for c in cases]
    else:
        results = [_run_case(module, case) for case in cases]

    sys.stdout.write("\n" + RESULT_MARKER + json.dumps(results) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())

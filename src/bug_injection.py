"""Adversarial bug injection for demonstrating the QA feedback loop.

``BugInjectingCoder`` wraps the normal ``CoderAgent``. On a chosen iteration
(the first by default) it mutates one operator in the generated
``solution.py``. It does not touch the tests. The QA Agent should then catch
the regression, reject the build, and give the Coder feedback to fix it in
the next cycle.

The flaw is a classic mutation-testing operator applied through the AST:

* boundary flips: ``<`` ↔ ``<=``, ``>`` ↔ ``>=``
* equality flips: ``==`` ↔ ``!=``
* arithmetic swaps: ``+`` ↔ ``-``
* boolean return flips: ``return True`` ↔ ``return False``

Guard clauses (``if bad: raise ...``) are deprioritised so the flaw lands in
the main logic, where a decent test suite will notice it. If the tests still
pass after injection, that is a real finding: the generated suite is too weak
to detect the mutant.
"""

from __future__ import annotations

import ast
import copy
import difflib
from dataclasses import dataclass

from src.agents import CoderAgent
from src.events import EventHandler, SquadEvent, emit
from src.llm import Effort, StructuredLLM
from src.schemas import CodeArtifact, QAReport, SpecArtifact

_COMPARE_SWAPS: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
}
_BINOP_SWAPS: dict[type[ast.operator], type[ast.operator]] = {ast.Add: ast.Sub, ast.Sub: ast.Add}
_GUARD_PENALTY = 10


@dataclass(frozen=True, slots=True)
class Mutation:
    description: str
    line: int
    original_snippet: str
    mutated_snippet: str
    original_source: str
    mutated_source: str

    @property
    def diff(self) -> str:
        return "".join(
            difflib.unified_diff(
                self.original_source.splitlines(keepends=True),
                self.mutated_source.splitlines(keepends=True),
                fromfile="solution.py (coder output)",
                tofile="solution.py (with injected bug)",
            )
        )


@dataclass(frozen=True, slots=True)
class _Candidate:
    priority: int
    node: ast.expr | ast.stmt
    replacement: ast.expr | ast.stmt
    kind: str


def _collect_guard_tests(tree: ast.AST) -> set[int]:
    """ids of every node inside the test of an ``if`` whose body only raises."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and node.body and all(isinstance(s, ast.Raise) for s in node.body):
            ids.update(id(sub) for sub in ast.walk(node.test))
    return ids


def _function_bodies(tree: ast.Module) -> list[ast.AST]:
    return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _candidates(tree: ast.Module) -> list[_Candidate]:
    guard_tests = _collect_guard_tests(tree)
    found: list[_Candidate] = []
    seen: set[int] = set()
    for func in _function_bodies(tree):
        for node in ast.walk(func):
            if id(node) in seen:
                continue
            seen.add(id(node))
            penalty = _GUARD_PENALTY if id(node) in guard_tests else 0

            if isinstance(node, ast.Compare) and type(node.ops[0]) in _COMPARE_SWAPS:
                mutated = copy.deepcopy(node)
                mutated.ops[0] = _COMPARE_SWAPS[type(node.ops[0])]()
                ordering = isinstance(node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE))
                found.append(_Candidate(penalty + (0 if ordering else 1), node, mutated, "comparison"))
            elif isinstance(node, ast.BinOp) and type(node.op) in _BINOP_SWAPS:
                mutated = copy.deepcopy(node)
                mutated.op = _BINOP_SWAPS[type(node.op)]()
                found.append(_Candidate(penalty + 2, node, mutated, "arithmetic"))
            elif (
                isinstance(node, ast.Return)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, bool)
            ):
                mutated = copy.deepcopy(node)
                assert isinstance(mutated.value, ast.Constant)
                mutated.value.value = not node.value.value
                found.append(_Candidate(penalty + 3, node, mutated, "boolean return"))
    return found


def _splice(source: str, node: ast.AST, replacement_text: str) -> str:
    """Replace ``node``'s exact source span. AST column offsets are UTF-8 byte offsets."""
    raw = source.encode("utf-8")
    line_starts = [0]
    for index, byte in enumerate(raw):
        if byte == 0x0A:  # \n
            line_starts.append(index + 1)
    start = line_starts[node.lineno - 1] + node.col_offset  # type: ignore[attr-defined]
    end = line_starts[node.end_lineno - 1] + node.end_col_offset  # type: ignore[attr-defined]
    return (raw[:start] + replacement_text.encode("utf-8") + raw[end:]).decode("utf-8")


def inject_logic_bug(source: str) -> Mutation | None:
    """Return a single-operator mutant of ``source``, or ``None`` if nothing is mutable."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    candidates = sorted(
        _candidates(tree),
        key=lambda c: (c.priority, c.node.lineno, c.node.col_offset),  # type: ignore[union-attr]
    )
    for candidate in candidates:
        original = ast.get_source_segment(source, candidate.node) or ast.unparse(candidate.node)
        replacement = ast.unparse(candidate.replacement)
        mutated_source = _splice(source, candidate.node, replacement)
        if mutated_source == source:
            continue
        try:
            ast.parse(mutated_source)
        except SyntaxError:
            continue
        line = candidate.node.lineno  # type: ignore[union-attr]
        return Mutation(
            description=f"{candidate.kind} mutation on line {line}: `{original}` → `{replacement}`",
            line=line,
            original_snippet=original,
            mutated_snippet=replacement,
            original_source=source,
            mutated_source=mutated_source,
        )
    return None


class BugInjectingCoder(CoderAgent):
    """A ``CoderAgent`` whose output on ``inject_on_iteration`` gets one logic flaw."""

    def __init__(
        self,
        llm: StructuredLLM,
        *,
        inject_on_iteration: int = 1,
        on_event: EventHandler | None = None,
        effort: Effort = "high",
    ) -> None:
        super().__init__(llm, effort=effort)
        self._inject_on_iteration = inject_on_iteration
        self._on_event = on_event
        self.mutations: list[Mutation] = []

    def run(
        self,
        spec: SpecArtifact,
        *,
        iteration: int,
        previous_report: QAReport | None = None,
        previous_code: CodeArtifact | None = None,
    ) -> CodeArtifact:
        code = super().run(
            spec, iteration=iteration, previous_report=previous_report, previous_code=previous_code
        )
        if iteration != self._inject_on_iteration:
            return code

        mutation = inject_logic_bug(code.implementation_code)
        if mutation is None:
            emit(
                self._on_event,
                SquadEvent(
                    "bug_injection_skipped",
                    iteration=iteration,
                    message="No mutable comparison, arithmetic, or boolean return found; code left unchanged.",
                ),
            )
            return code

        self.mutations.append(mutation)
        emit(
            self._on_event,
            SquadEvent("bug_injected", iteration=iteration, message=mutation.description, detail=mutation.diff),
        )
        return code.model_copy(update={"implementation_code": mutation.mutated_source})

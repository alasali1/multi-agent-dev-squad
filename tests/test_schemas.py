"""Schema enforcement tests.

Step 5 QA suite: Test 4 (Schema Serialization & Validation) for
``SpecArtifact``, ``CodeArtifact`` and ``QAReport``.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from src.schemas import AcceptanceCase, CodeArtifact, CoderDraft, QAReport, ReviewDraft, SpecArtifact

VALID_CASE = {
    "description": "adds two ints",
    "function": "add",
    "args": ["1", "2"],
    "kwargs": [],
    "expect": "return",
    "expected": "3",
}
VALID_RAISE_CASE = {
    "description": "rejects strings",
    "function": "add",
    "args": ["'a'"],
    "kwargs": [{"name": "b", "value": "1"}],
    "expect": "raise",
    "expected": "TypeError",
}
VALID_SPEC = {
    "feature_name": "adder",
    "requirements": ["add two ints", "raise TypeError on non-ints"],
    "test_cases": [VALID_CASE, VALID_RAISE_CASE],
    "interfaces": "def add(a: int, b: int) -> int",
}
VALID_CODE = {
    "implementation_code": "def add(a, b):\n    return a + b\n",
    "test_code": "from solution import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
    "iteration": 1,
}
VALID_REPORT = {
    "tests_passed": True,
    "total_tests": 3,
    "failed_tests": 0,
    "execution_output": "3 passed in 0.01s",
    "review_feedback": [],
    "status": "PASSED",
}

# The exact field contract from the architecture spec.
EXPECTED_FIELDS: dict[type[BaseModel], set[str]] = {
    SpecArtifact: {"feature_name", "requirements", "test_cases", "interfaces"},
    CodeArtifact: {"implementation_code", "test_code", "iteration"},
    QAReport: {"tests_passed", "total_tests", "failed_tests", "execution_output", "review_feedback", "status"},
}
VALID_PAYLOADS: dict[type[BaseModel], dict] = {
    SpecArtifact: VALID_SPEC,
    CodeArtifact: VALID_CODE,
    QAReport: VALID_REPORT,
}


_DROP = object()  # sentinel: remove the key


def _with(base: dict, **changes) -> dict:
    data = dict(base)
    for key, value in changes.items():
        if value is _DROP:
            data.pop(key)
        else:
            data[key] = value
    return data



# ===========================================================================
# Step 5 - Test 4: Schema Serialization & Validation
# ===========================================================================


class TestSchemaSerializationAndValidation:
    # ---- the field contract matches the spec exactly ----------------------

    @pytest.mark.parametrize("model", list(EXPECTED_FIELDS))
    def test_fields_match_spec_exactly(self, model):
        assert set(model.model_fields) == EXPECTED_FIELDS[model]
        schema = model.model_json_schema()
        assert set(schema["required"]) == EXPECTED_FIELDS[model]  # every field is mandatory
        assert schema["additionalProperties"] is False  # nothing else is allowed

    def test_qareport_status_is_a_closed_literal(self):
        status_schema = QAReport.model_json_schema()["properties"]["status"]
        assert set(status_schema["enum"]) == {"PASSED", "NEEDS_REVISION", "MAX_CYCLES_EXCEEDED"}

    # ---- valid artifacts serialize and round-trip losslessly --------------

    @pytest.mark.parametrize("model", list(VALID_PAYLOADS))
    def test_valid_artifact_round_trips_through_json(self, model):
        artifact = model(**VALID_PAYLOADS[model])
        restored = model.model_validate_json(artifact.model_dump_json())
        assert restored == artifact
        assert restored.model_dump() == artifact.model_dump()

    @pytest.mark.parametrize("model", list(VALID_PAYLOADS))
    def test_valid_artifact_round_trips_through_dict(self, model):
        artifact = model.model_validate(VALID_PAYLOADS[model])
        assert model.model_validate(artifact.model_dump()) == artifact

    @pytest.mark.parametrize(
        "status,tests_passed,failed",
        [("PASSED", True, 0), ("NEEDS_REVISION", False, 2), ("MAX_CYCLES_EXCEEDED", False, 1)],
    )
    def test_every_qareport_status_is_accepted_when_consistent(self, status, tests_passed, failed):
        report = QAReport(**_with(VALID_REPORT, status=status, tests_passed=tests_passed, failed_tests=failed))
        assert report.status == status

    # ---- invalid artifacts are rejected -----------------------------------

    @pytest.mark.parametrize(
        "model,payload",
        [
            # missing required fields
            (SpecArtifact, _with(VALID_SPEC, interfaces=_DROP)),
            (CodeArtifact, _with(VALID_CODE, test_code=_DROP)),
            (QAReport, _with(VALID_REPORT, status=_DROP)),
            # unknown fields (extra="forbid")
            (SpecArtifact, _with(VALID_SPEC, priority="high")),
            (CodeArtifact, _with(VALID_CODE, language="python")),
            (QAReport, _with(VALID_REPORT, coverage=0.9)),
            # wrong types
            (SpecArtifact, _with(VALID_SPEC, requirements="not a list")),
            (SpecArtifact, _with(VALID_SPEC, test_cases=[1, 2])),
            (CodeArtifact, _with(VALID_CODE, iteration="first")),
            (QAReport, _with(VALID_REPORT, total_tests="many")),
            (QAReport, _with(VALID_REPORT, review_feedback="fix it")),
            # value constraints
            (SpecArtifact, _with(VALID_SPEC, feature_name="   ")),
            (SpecArtifact, _with(VALID_SPEC, requirements=[])),
            (SpecArtifact, _with(VALID_SPEC, test_cases=["add(1, 2) -> 3"])),  # plain-English strings no longer accepted
            (SpecArtifact, _with(VALID_SPEC, test_cases=[_with(VALID_CASE, args="1, 2")])),
            (SpecArtifact, _with(VALID_SPEC, test_cases=[_with(VALID_CASE, expect="returns")])),
            (CodeArtifact, _with(VALID_CODE, implementation_code="")),
            (CodeArtifact, _with(VALID_CODE, iteration=0)),
            (QAReport, _with(VALID_REPORT, status="DONE")),
            (QAReport, _with(VALID_REPORT, total_tests=-1)),
            (QAReport, _with(VALID_REPORT, tests_passed=False, status="NEEDS_REVISION", total_tests=1, failed_tests=2)),
            # cross-field consistency
            (QAReport, _with(VALID_REPORT, tests_passed=False)),  # PASSED but tests failed
            (QAReport, _with(VALID_REPORT, status="MAX_CYCLES_EXCEEDED")),  # max cycles but tests passed
        ],
        ids=lambda v: v.__name__ if isinstance(v, type) else None,
    )
    def test_invalid_artifact_is_rejected(self, model, payload):
        with pytest.raises(ValidationError):
            model(**payload)

    def test_acceptance_case_field_contract(self):
        assert set(AcceptanceCase.model_fields) == {"description", "function", "args", "kwargs", "expect", "expected"}
        schema = AcceptanceCase.model_json_schema()
        assert schema["additionalProperties"] is False
        assert set(schema["properties"]["expect"]["enum"]) == {"return", "raise"}

    def test_spec_test_cases_are_typed_acceptance_cases(self):
        spec = SpecArtifact(**VALID_SPEC)
        assert all(isinstance(case, AcceptanceCase) for case in spec.test_cases)
        assert spec.test_cases[0].render() == "add(1, 2) -> 3"
        assert spec.test_cases[1].render() == "add('a', b=1) -> raises TypeError"

    def test_empty_test_cases_allowed_for_class_based_features(self):
        # Decision 3: class-based or stateful features carry no acceptance cases (and no protection).
        assert SpecArtifact(**_with(VALID_SPEC, test_cases=[])).test_cases == []

    @pytest.mark.parametrize(
        "changes",
        [
            {"function": "1add"},  # not an identifier
            {"function": "add()"},
            {"args": ["__import__('os').system('echo pwned')"]},  # code, not a literal
            {"args": ["x"]},  # variable name, not a literal
            {"args": ["1 +"]},  # syntax error
            {"expected": "sum([1, 2])"},  # call, not a literal
            {"expect": "raise", "expected": "Value Error"},  # exception name must be an identifier
            {"expect": "maybe"},
            {"kwargs": [{"name": "not valid", "value": "1"}]},
            {"kwargs": [{"name": "b", "value": "open('f')"}]},
            {"description": "  "},
        ],
    )
    def test_invalid_acceptance_case_is_rejected(self, changes):
        with pytest.raises(ValidationError):
            AcceptanceCase(**_with(VALID_CASE, **changes))

    @pytest.mark.parametrize(
        "args,expected",
        [(["None"], "None"), (["(1, 2)"], "{1, 2}"), (["b'x'"], "{'k': [1.5, -2]}"), (["-3"], "True")],
    )
    def test_literal_values_are_accepted(self, args, expected):
        AcceptanceCase(**_with(VALID_CASE, args=args, expected=expected))

    @pytest.mark.parametrize("model", list(VALID_PAYLOADS))
    def test_malformed_json_is_rejected(self, model):
        with pytest.raises(ValidationError):
            model.model_validate_json('{"feature_name": "x", ')
        with pytest.raises(ValidationError):
            model.model_validate_json("[]")

    @pytest.mark.parametrize("model", list(VALID_PAYLOADS))
    def test_artifacts_are_immutable(self, model):
        artifact = model(**VALID_PAYLOADS[model])
        field_name = next(iter(EXPECTED_FIELDS[model]))
        with pytest.raises(ValidationError):
            setattr(artifact, field_name, getattr(artifact, field_name))


# ===========================================================================
# Additional schema coverage
# ===========================================================================


def test_spec_list_items_are_stripped_and_blank_items_dropped():
    assert SpecArtifact(**_with(VALID_SPEC, requirements=["  a  ", "", "b"])).requirements == ["a", "b"]


def test_model_copy_can_escalate_status_to_max_cycles():
    failing = QAReport(**_with(VALID_REPORT, tests_passed=False, failed_tests=1, status="NEEDS_REVISION"))
    assert failing.model_copy(update={"status": "MAX_CYCLES_EXCEEDED"}).status == "MAX_CYCLES_EXCEEDED"


@pytest.mark.parametrize("model", [SpecArtifact, CoderDraft, ReviewDraft])
def test_llm_output_schemas_are_closed(model):
    # Claude structured outputs require additionalProperties: false.
    assert model.model_json_schema()["additionalProperties"] is False

"""Task records and objective grading for the baseline runner."""

import json
from datetime import datetime
from decimal import Decimal, DecimalException, InvalidOperation
from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictStr, model_validator

Split: TypeAlias = Literal["dev", "validation", "test"]
FieldPath: TypeAlias = tuple[StrictStr | Annotated[int, Field(strict=True, ge=0)], ...]
FailureReason: TypeAlias = Literal[
    "missing_field",
    "value_mismatch",
    "outside_tolerance",
    "missing_item",
    "invalid_number",
    "invalid_timestamp",
    "after_cutoff",
]


class GradeFailure(BaseModel):
    path: FieldPath
    reason: FailureReason


class Grader(BaseModel):
    model_config = ConfigDict(extra="forbid")

    def failures(self, output: JsonValue) -> list[GradeFailure]:
        raise NotImplementedError

    def passes(self, output: JsonValue) -> bool:
        return not self.failures(output)


class ExactGrader(Grader):
    kind: Literal["exact"]
    expected: JsonValue

    def failures(self, output: JsonValue) -> list[GradeFailure]:
        if canonical_json(output) == canonical_json(self.expected):
            return []
        return [GradeFailure(path=(), reason="value_mismatch")]


class FieldCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: FieldPath
    kind: Literal["exact", "contains", "decimal_close", "timestamp_lte"] = "exact"
    expected: JsonValue
    tolerance: Annotated[Decimal, Field(ge=0, allow_inf_nan=False)] | None = None

    @model_validator(mode="after")
    def validate_expected(self) -> "FieldCheck":
        if self.kind == "decimal_close":
            if self.tolerance is None or as_decimal(self.expected) is None:
                raise ValueError("decimal_close requires a finite number and a tolerance")
        elif self.tolerance is not None:
            raise ValueError("tolerance is only valid for decimal_close")
        if self.kind == "timestamp_lte" and as_timestamp(self.expected) is None:
            raise ValueError("timestamp_lte requires an ISO timestamp with a timezone")
        return self

    def failure(self, output: JsonValue) -> FailureReason | None:
        actual = output
        for part in self.path:
            if isinstance(part, str) and isinstance(actual, dict) and part in actual:
                actual = actual[part]
            elif isinstance(part, int) and isinstance(actual, list) and part < len(actual):
                actual = actual[part]
            else:
                return "missing_field"

        if self.kind == "contains":
            expected_json = canonical_json(self.expected)
            if isinstance(actual, list) and any(
                canonical_json(item) == expected_json for item in actual
            ):
                return None
            return "missing_item"
        if self.kind == "decimal_close":
            expected_number = as_decimal(self.expected)
            actual_number = as_decimal(actual)
            if actual_number is None:
                return "invalid_number"
            assert expected_number is not None and self.tolerance is not None
            if not self.tolerance:
                return None if actual_number == expected_number else "outside_tolerance"
            try:
                return (
                    "outside_tolerance"
                    if (actual_number - expected_number).copy_abs() > self.tolerance
                    else None
                )
            except DecimalException:
                return "outside_tolerance"
        if self.kind == "timestamp_lte":
            expected_time = as_timestamp(self.expected)
            actual_time = as_timestamp(actual)
            if actual_time is None:
                return "invalid_timestamp"
            assert expected_time is not None
            return "after_cutoff" if actual_time > expected_time else None
        return "value_mismatch" if canonical_json(actual) != canonical_json(self.expected) else None


class FieldsGrader(Grader):
    kind: Literal["fields"]
    checks: Annotated[tuple[FieldCheck, ...], Field(min_length=1)]

    def failures(self, output: JsonValue) -> list[GradeFailure]:
        return [
            GradeFailure(path=check.path, reason=reason)
            for check in self.checks
            if (reason := check.failure(output)) is not None
        ]


class TaskCase(BaseModel):
    model_config = ConfigDict(extra="forbid", str_min_length=1)

    schema_version: Annotated[int, Field(strict=True, ge=1, le=1)] = 1
    task_id: str
    input: dict[str, JsonValue]
    task_type: str
    grader_spec: Annotated[ExactGrader | FieldsGrader, Field(discriminator="kind")]
    split: Split = "dev"


def canonical_json(value: JsonValue) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)


def as_decimal(value: JsonValue) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        number = Decimal(str(value))
        return number if number.is_finite() else None
    except InvalidOperation:
        return None


def as_timestamp(value: JsonValue) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value)
        return stamp if stamp.utcoffset() is not None else None
    except ValueError:
        return None

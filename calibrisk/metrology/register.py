"""Instrument register (Module A).

Records are plain dataclasses. Import functions validate units, timestamps and mandatory
fields and return (records, errors) so that a user interface can display every problem at once
instead of failing on the first.

Provenance is mandatory. Synthetic demonstration records must carry provenance="SYNTHETIC".
A stored certificate reference is metadata only: CalibRisk does not verify traceability.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .units import UnitError, get_unit

PROVENANCE_VALUES = {"SYNTHETIC", "SEMI_SYNTHETIC", "FIELD", "CERTIFICATE", "USER_ENTERED"}
CRITICALITY_VALUES = {"low", "medium", "high"}
EVENT_TYPES = {"verification", "calibration", "adjustment", "replacement", "intermediate_check"}


@dataclass
class CalibrationRecord:
    instrument_id: str
    timestamp: datetime
    event_type: str  # one of EVENT_TYPES
    as_found_error: float | None  # indication - reference, in instrument unit
    as_left_error: float | None  # None if no adjustment performed
    reference_value: float | None
    reference_standard_uncertainty: float | None
    expanded_uncertainty: float | None = None
    coverage_factor: float | None = None
    correction_applied: float | None = None
    reference_id: str | None = None
    certificate_ref: str | None = None
    traceability_claim: str | None = None  # user-asserted, NOT verified by CalibRisk
    performed_by: str | None = None
    provenance: str = "USER_ENTERED"
    notes: str = ""

    @property
    def adjusted(self) -> bool:
        return self.event_type == "adjustment" or self.as_left_error is not None


@dataclass
class Instrument:
    instrument_id: str
    instrument_type: str
    quantity: str
    unit: str
    range_min: float
    range_max: float
    resolution: float
    mpe: float  # maximum permissible error (symmetric, +/-), same unit
    last_calibration: datetime | None
    max_review_interval_days: float
    criticality: str
    provenance: str
    standard_uncertainty: float | None = None
    expanded_uncertainty: float | None = None
    coverage_factor: float | None = None
    calibration_correction: float = 0.0
    recommended_review: datetime | None = None
    operating_environment: str = ""
    reference_info: str = ""
    location: str = ""
    history: list[CalibrationRecord] = field(default_factory=list)

    def missing_information(self) -> list[str]:
        """Plain-language list of information gaps relevant to calibration decisions."""
        gaps = []
        if self.last_calibration is None:
            gaps.append("No last calibration date: interval-based review cannot be computed.")
        if self.standard_uncertainty is None and self.expanded_uncertainty is None:
            gaps.append("No calibration uncertainty stated: uncertainty budget is incomplete.")
        if not self.history:
            gaps.append("No calibration history: drift cannot be estimated from records.")
        elif not any(r.as_found_error is not None for r in self.history):
            gaps.append("History has no as-found results: drift between calibrations unknown.")
        if not self.reference_info:
            gaps.append("No reference measurement information recorded.")
        return gaps

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return _jsonable(d)


# --------------------------------------------------------------------------- validation
@dataclass
class ValidationIssue:
    location: str
    field: str
    message: str

    def __str__(self) -> str:
        return f"{self.location}: {self.field}: {self.message}"


_INSTRUMENT_REQUIRED = [
    "instrument_id", "instrument_type", "quantity", "unit", "range_min", "range_max",
    "resolution", "mpe", "max_review_interval_days", "criticality", "provenance",
]
_RECORD_REQUIRED = ["instrument_id", "timestamp", "event_type", "provenance"]


def parse_timestamp(value: Any) -> datetime:
    """Parse ISO-8601. Naive timestamps are rejected (ambiguous); 'Z' suffix accepted."""
    if isinstance(value, datetime):
        dt = value
    else:
        s = str(value).strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)  # raises ValueError
    if dt.tzinfo is None:
        raise ValueError("timestamp has no timezone offset (ambiguous)")
    return dt.astimezone(timezone.utc)


def _float(value: Any) -> float | None:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None
    return float(value)


def _validate_instrument(raw: dict[str, Any], loc: str) -> tuple[Instrument | None, list[ValidationIssue]]:
    issues: list[ValidationIssue] = []
    for f in _INSTRUMENT_REQUIRED:
        if raw.get(f) in (None, ""):
            issues.append(ValidationIssue(loc, f, "mandatory field missing"))
    if issues:
        return None, issues

    try:
        get_unit(str(raw["unit"]))
    except UnitError as exc:
        issues.append(ValidationIssue(loc, "unit", str(exc)))

    nums: dict[str, float | None] = {}
    for f in ["range_min", "range_max", "resolution", "mpe", "max_review_interval_days",
              "standard_uncertainty", "expanded_uncertainty", "coverage_factor",
              "calibration_correction"]:
        try:
            nums[f] = _float(raw.get(f))
        except (TypeError, ValueError):
            issues.append(ValidationIssue(loc, f, f"not a number: {raw.get(f)!r}"))
            nums[f] = None

    if nums["range_min"] is not None and nums["range_max"] is not None and nums["range_min"] >= nums["range_max"]:
        issues.append(ValidationIssue(loc, "range", "range_min must be < range_max"))
    for f in ["resolution", "mpe", "max_review_interval_days"]:
        if nums[f] is not None and nums[f] <= 0:
            issues.append(ValidationIssue(loc, f, "must be > 0"))
    if nums["resolution"] is not None and nums["mpe"] is not None and nums["resolution"] > nums["mpe"]:
        issues.append(ValidationIssue(loc, "resolution", "resolution exceeds MPE (implausible)"))
    for f in ["standard_uncertainty", "expanded_uncertainty"]:
        if nums[f] is not None and nums[f] < 0:
            issues.append(ValidationIssue(loc, f, "uncertainty must be non-negative"))
    u, U, k = nums["standard_uncertainty"], nums["expanded_uncertainty"], nums["coverage_factor"]
    if U is not None and k is None:
        issues.append(ValidationIssue(loc, "coverage_factor", "expanded uncertainty given without coverage factor"))
    if u is not None and U is not None and k is not None and abs(U - k * u) > 1e-6 * max(1.0, abs(U)):
        issues.append(ValidationIssue(loc, "expanded_uncertainty", "inconsistent with k * standard_uncertainty"))
    if raw["criticality"] not in CRITICALITY_VALUES:
        issues.append(ValidationIssue(loc, "criticality", f"must be one of {sorted(CRITICALITY_VALUES)}"))
    if raw["provenance"] not in PROVENANCE_VALUES:
        issues.append(ValidationIssue(loc, "provenance", f"must be one of {sorted(PROVENANCE_VALUES)}"))

    last_cal = None
    if raw.get("last_calibration") not in (None, ""):
        try:
            last_cal = parse_timestamp(raw["last_calibration"])
        except ValueError as exc:
            issues.append(ValidationIssue(loc, "last_calibration", str(exc)))
    rec_review = None
    if raw.get("recommended_review") not in (None, ""):
        try:
            rec_review = parse_timestamp(raw["recommended_review"])
        except ValueError as exc:
            issues.append(ValidationIssue(loc, "recommended_review", str(exc)))

    if issues:
        return None, issues
    if u is None and U is not None and k:
        u = U / k
    inst = Instrument(
        instrument_id=str(raw["instrument_id"]), instrument_type=str(raw["instrument_type"]),
        quantity=str(raw["quantity"]), unit=str(raw["unit"]),
        range_min=nums["range_min"], range_max=nums["range_max"], resolution=nums["resolution"],
        mpe=nums["mpe"], last_calibration=last_cal,
        max_review_interval_days=nums["max_review_interval_days"],
        criticality=str(raw["criticality"]), provenance=str(raw["provenance"]),
        standard_uncertainty=u, expanded_uncertainty=U, coverage_factor=k,
        calibration_correction=nums["calibration_correction"] or 0.0,
        recommended_review=rec_review,
        operating_environment=str(raw.get("operating_environment", "") or ""),
        reference_info=str(raw.get("reference_info", "") or ""),
        location=str(raw.get("location", "") or ""),
    )
    return inst, []


def _validate_record(raw: dict[str, Any], loc: str, known_ids: set[str] | None) -> tuple[CalibrationRecord | None, list[ValidationIssue]]:
    issues: list[ValidationIssue] = []
    for f in _RECORD_REQUIRED:
        if raw.get(f) in (None, ""):
            issues.append(ValidationIssue(loc, f, "mandatory field missing"))
    if issues:
        return None, issues
    if known_ids is not None and raw["instrument_id"] not in known_ids:
        issues.append(ValidationIssue(loc, "instrument_id", f"unknown instrument '{raw['instrument_id']}'"))
    if raw["event_type"] not in EVENT_TYPES:
        issues.append(ValidationIssue(loc, "event_type", f"must be one of {sorted(EVENT_TYPES)}"))
    if raw["provenance"] not in PROVENANCE_VALUES:
        issues.append(ValidationIssue(loc, "provenance", f"must be one of {sorted(PROVENANCE_VALUES)}"))
    try:
        ts = parse_timestamp(raw["timestamp"])
    except ValueError as exc:
        issues.append(ValidationIssue(loc, "timestamp", str(exc)))
        ts = None
    nums = {}
    for f in ["as_found_error", "as_left_error", "reference_value", "reference_standard_uncertainty",
              "expanded_uncertainty", "coverage_factor", "correction_applied"]:
        try:
            nums[f] = _float(raw.get(f))
        except (TypeError, ValueError):
            issues.append(ValidationIssue(loc, f, f"not a number: {raw.get(f)!r}"))
            nums[f] = None
    if raw.get("event_type") == "adjustment" and nums.get("as_left_error") is None:
        issues.append(ValidationIssue(loc, "as_left_error", "adjustment requires an as-left result (VIM 3.11 Note 3)"))
    if raw.get("event_type") in {"verification", "calibration", "adjustment", "intermediate_check"} and nums.get("as_found_error") is None:
        issues.append(ValidationIssue(loc, "as_found_error", "missing as-found result: drift cannot be assessed"))
    u = nums.get("reference_standard_uncertainty")
    if u is not None and u < 0:
        issues.append(ValidationIssue(loc, "reference_standard_uncertainty", "must be non-negative"))
    if issues:
        return None, issues
    return CalibrationRecord(
        instrument_id=str(raw["instrument_id"]), timestamp=ts, event_type=str(raw["event_type"]),
        as_found_error=nums["as_found_error"], as_left_error=nums["as_left_error"],
        reference_value=nums["reference_value"], reference_standard_uncertainty=u,
        expanded_uncertainty=nums["expanded_uncertainty"], coverage_factor=nums["coverage_factor"],
        correction_applied=nums["correction_applied"],
        reference_id=raw.get("reference_id") or None, certificate_ref=raw.get("certificate_ref") or None,
        traceability_claim=raw.get("traceability_claim") or None,
        performed_by=raw.get("performed_by") or None, provenance=str(raw["provenance"]),
        notes=str(raw.get("notes", "") or ""),
    ), []


# --------------------------------------------------------------------------- import
def _read_csv(path: str | Path) -> list[dict[str, Any]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def load_instruments_csv(path: str | Path) -> tuple[list[Instrument], list[ValidationIssue]]:
    out, issues = [], []
    seen: set[str] = set()
    for i, row in enumerate(_read_csv(path), start=2):  # header is line 1
        inst, iss = _validate_instrument(row, f"{Path(path).name}:line {i}")
        issues += iss
        if inst is not None:
            if inst.instrument_id in seen:
                issues.append(ValidationIssue(f"{Path(path).name}:line {i}", "instrument_id", "duplicate ID"))
                continue
            seen.add(inst.instrument_id)
            out.append(inst)
    return out, issues


def load_records_csv(path: str | Path, instruments: list[Instrument] | None = None) -> tuple[list[CalibrationRecord], list[ValidationIssue]]:
    known = {i.instrument_id for i in instruments} if instruments is not None else None
    out, issues = [], []
    for i, row in enumerate(_read_csv(path), start=2):
        rec, iss = _validate_record(row, f"{Path(path).name}:line {i}", known)
        issues += iss
        if rec is not None:
            out.append(rec)
    if instruments is not None:
        attach_history(instruments, out)
    return out, issues


def load_register_json(path: str | Path) -> tuple[list[Instrument], list[ValidationIssue]]:
    """JSON layout: {"instruments": [{..., "history": [{...}, ...]}, ...]}"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "instruments" not in data:
        return [], [ValidationIssue(str(path), "root", "expected object with key 'instruments'")]
    out, issues = [], []
    seen: set[str] = set()
    for j, raw in enumerate(data["instruments"]):
        loc = f"{Path(path).name}:instruments[{j}]"
        inst, iss = _validate_instrument(raw, loc)
        issues += iss
        if inst is None:
            continue
        if inst.instrument_id in seen:
            issues.append(ValidationIssue(loc, "instrument_id", "duplicate ID"))
            continue
        seen.add(inst.instrument_id)
        for k, rraw in enumerate(raw.get("history", []) or []):
            rraw = {"instrument_id": inst.instrument_id, **rraw}
            rec, riss = _validate_record(rraw, f"{loc}.history[{k}]", {inst.instrument_id})
            issues += riss
            if rec is not None:
                inst.history.append(rec)
        inst.history.sort(key=lambda r: r.timestamp)
        out.append(inst)
    return out, issues


def attach_history(instruments: list[Instrument], records: list[CalibrationRecord]) -> None:
    by_id = {i.instrument_id: i for i in instruments}
    for r in records:
        if r.instrument_id in by_id:
            by_id[r.instrument_id].history.append(r)
    for i in instruments:
        i.history.sort(key=lambda r: r.timestamp)


def save_register_json(instruments: list[Instrument], path: str | Path) -> None:
    Path(path).write_text(json.dumps({"instruments": [i.to_dict() for i in instruments]}, indent=2), encoding="utf-8")


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    return obj

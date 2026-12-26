import json
import math

import pytest

from calibrisk.metrology.register import (
    load_instruments_csv, load_records_csv, load_register_json, parse_timestamp,
)
from calibrisk.metrology.units import UnitError, convert


# ---------------------------------------------------------------- units
def test_absolute_temperature_conversion_applies_offset():
    assert convert(0.0, "degC", "K") == pytest.approx(273.15)
    assert convert(212.0, "degF", "degC") == pytest.approx(100.0)


def test_difference_conversion_ignores_offset():
    # an MPE of 0.5 degC is 0.5 K, not 273.65 K
    assert convert(0.5, "degC", "K", kind="difference") == pytest.approx(0.5)
    assert convert(9.0, "degF", "K", kind="difference") == pytest.approx(5.0)


def test_flow_conversion_and_aliases():
    assert convert(1.0, "m3/h", "m3/d") == pytest.approx(24.0)
    assert convert(1.0, "m³/h", "L/s") == pytest.approx(1000 / 3600)


def test_dimension_mismatch_and_unknown_unit_raise():
    with pytest.raises(UnitError):
        convert(1.0, "degC", "pH")
    with pytest.raises(UnitError):
        convert(1.0, "furlong", "m3/h")


# ---------------------------------------------------------------- timestamps
def test_naive_timestamp_rejected_and_z_accepted():
    with pytest.raises(ValueError):
        parse_timestamp("2026-01-01T00:00:00")
    assert parse_timestamp("2026-01-01T00:00:00Z").utcoffset().total_seconds() == 0


# ---------------------------------------------------------------- CSV import
HEADER = ("instrument_id,instrument_type,quantity,unit,range_min,range_max,resolution,mpe,"
          "max_review_interval_days,criticality,provenance,last_calibration,standard_uncertainty,"
          "expanded_uncertainty,coverage_factor\n")


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_valid_csv_loads(tmp_path):
    p = _write(tmp_path, "inst.csv", HEADER +
               "TT-1,Pt100,temperature,degC,0,100,0.1,0.5,365,high,SYNTHETIC,2026-01-01T00:00:00+00:00,0.05,0.1,2\n")
    insts, issues = load_instruments_csv(p)
    assert issues == []
    assert insts[0].mpe == 0.5 and insts[0].standard_uncertainty == 0.05


def test_csv_reports_every_problem(tmp_path):
    p = _write(tmp_path, "inst.csv", HEADER +
               "TT-1,Pt100,temperature,furlong,0,100,0.1,0.5,365,high,SYNTHETIC,2026-01-01T00:00:00,,,\n"
               "TT-2,Pt100,temperature,degC,100,0,0.1,0.5,365,urgent,MADE_UP,,0.05,0.3,2\n"
               ",Pt100,temperature,degC,0,100,0.1,0.5,365,high,SYNTHETIC,,,,\n")
    insts, issues = load_instruments_csv(p)
    assert insts == []
    text = "\n".join(map(str, issues))
    assert "Unknown unit" in text
    assert "no timezone" in text
    assert "range_min must be < range_max" in text
    assert "criticality" in text and "provenance" in text
    assert "inconsistent with k * standard_uncertainty" in text
    assert "mandatory field missing" in text


def test_expanded_without_coverage_factor_rejected(tmp_path):
    p = _write(tmp_path, "inst.csv", HEADER +
               "TT-1,Pt100,temperature,degC,0,100,0.1,0.5,365,high,SYNTHETIC,,,0.1,\n")
    _, issues = load_instruments_csv(p)
    assert any("coverage factor" in str(i) for i in issues)


def test_records_validation_adjustment_requires_as_left(tmp_path):
    ip = _write(tmp_path, "inst.csv", HEADER +
                "TT-1,Pt100,temperature,degC,0,100,0.1,0.5,365,high,SYNTHETIC,,,,\n")
    insts, _ = load_instruments_csv(ip)
    rp = _write(tmp_path, "rec.csv",
                "instrument_id,timestamp,event_type,as_found_error,as_left_error,reference_value,"
                "reference_standard_uncertainty,provenance\n"
                "TT-1,2026-02-01T00:00:00+00:00,verification,0.1,,37,0.02,SYNTHETIC\n"
                "TT-1,2026-03-01T00:00:00+00:00,adjustment,0.6,,37,0.02,SYNTHETIC\n"
                "TT-9,2026-03-01T00:00:00+00:00,verification,0.1,,37,0.02,SYNTHETIC\n")
    recs, issues = load_records_csv(rp, insts)
    assert len(recs) == 1
    assert any("as-left" in str(i) for i in issues)
    assert any("unknown instrument" in str(i) for i in issues)
    assert insts[0].history[0].as_found_error == 0.1


def test_json_register_with_history_and_missing_info(tmp_path):
    data = {"instruments": [
        {"instrument_id": "AT-1", "instrument_type": "glass pH electrode", "quantity": "pH", "unit": "pH",
         "range_min": 0, "range_max": 14, "resolution": 0.01, "mpe": 0.1, "max_review_interval_days": 90,
         "criticality": "high", "provenance": "SYNTHETIC",
         "history": [{"timestamp": "2026-03-01T00:00:00+00:00", "event_type": "verification",
                      "as_found_error": 0.04, "provenance": "SYNTHETIC"},
                     {"timestamp": "2026-01-01T00:00:00+00:00", "event_type": "verification",
                      "as_found_error": 0.01, "provenance": "SYNTHETIC"}]},
        {"instrument_id": "AT-1", "instrument_type": "x", "quantity": "pH", "unit": "pH", "range_min": 0,
         "range_max": 14, "resolution": 0.01, "mpe": 0.1, "max_review_interval_days": 90,
         "criticality": "high", "provenance": "SYNTHETIC"},
    ]}
    p = _write(tmp_path, "reg.json", json.dumps(data))
    insts, issues = load_register_json(p)
    assert len(insts) == 1 and any("duplicate" in str(i) for i in issues)
    h = insts[0].history
    assert h[0].timestamp < h[1].timestamp  # sorted chronologically
    gaps = " ".join(insts[0].missing_information())
    assert "No last calibration date" in gaps and "uncertainty" in gaps


def test_sample_register_file_is_valid():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    insts, issues = load_register_json(root / "datasets" / "synthetic_sample_register.json")
    assert issues == [], [str(i) for i in issues]
    assert all(i.provenance == "SYNTHETIC" for i in insts)
    assert all(r.provenance == "SYNTHETIC" for i in insts for r in i.history)

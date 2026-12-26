"""Scenario configuration (all quantities in instrument units unless stated as *_frac = fraction of MPE)."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class InstrumentSpec:
    id: str
    quantity: str
    unit: str
    mpe: float
    resolution: float
    sigma0: float  # in-use repeatability at installation
    range_min: float
    range_max: float
    criticality: str = "medium"
    max_review_interval_days: float = 365.0
    model_input: str | None = None  # name of downstream feature fed by this instrument
    latent: str = ""  # name of the latent process variable measured
    kappa_amb: float = 0.0  # cross-sensitivity to ambient temperature (unit per degC)
    noise_growth_per_year: float = 0.0  # sigma(age) = sigma0 * (1 + g * age/365)
    time_to_mpe_median_days: float = 365.0  # median time for linear drift to reach MPE
    drift_type: str = "linear"  # linear | nonlinear | random_walk | mixed
    rw_frac_at_median: float = 0.3  # RW sd at age=median ttm, as fraction of MPE
    nonlinear_frac: float = 0.5  # share of drift that is quadratic (nonlinear type)
    p_abrupt_per_year: float = 0.0
    abrupt_size_frac: float = 1.5
    p_stuck_per_year: float = 0.0
    p_dropout_per_day: float = 0.0
    u_install_frac: float = 0.1  # residual offset after installation calibration
    reference_group: str = ""  # instruments sharing a working standard
    life_days: float = 3650.0
    # reference / verification characteristics
    u_ref_frac: float = 0.1
    ref_bias_frac: float = 0.0
    ref_delay_days: int = 0
    n_repeat: int = 5
    min_check_spacing_days: int = 1
    u_check_frac: float = 0.3  # cheaper intermediate-check reference


@dataclass
class CostModel:
    """Costs in user-stated relative units (no currency implied)."""

    verification: float = 1.0
    intermediate_check: float = 0.2
    adjustment: float = 0.5
    replacement: float = 5.0
    downtime_per_day: float = 1.0
    inst_violation_per_day: float = 0.2  # per instrument-day with |e_sys| > MPE
    pred_violation_per_day: float = 0.2  # per day with |delta y_hat| > tau
    criticality_weight: dict = field(default_factory=lambda: {"low": 0.5, "medium": 1.0, "high": 2.0})


@dataclass
class ScenarioConfig:
    name: str
    instruments: list[InstrumentSpec]
    horizon_days: int = 730
    pre_days: int = 365
    heterogeneity: float = 0.5  # sd of log drift-rate across units
    process_change: bool = False
    process_change_day: int = 365
    process_change_size: float = -2.0  # degC step in digester temperature set-point
    correlated_reference: bool = False
    stability_spec_factor: float = 1.0  # stated stability = factor x population median rate (1 = well specified)
    adjust_threshold_frac: float = 0.5  # adjust if |as-found| > this x MPE
    replace_threshold_frac: float = 3.0  # replace if |as-found| > this x MPE
    u_adj_frac: float = 0.05  # adjustment imprecision (fraction of MPE)
    adjustment_downtime_days: float = 1.0
    label_interval_days: int = 7
    label_delay_days: int = 7
    label_u_rel: float = 0.02
    downstream_tolerance: float = 30.0  # tau, in target units
    costs: CostModel = field(default_factory=CostModel)

    def instrument(self, iid: str) -> InstrumentSpec:
        for s in self.instruments:
            if s.id == iid:
                return s
        raise KeyError(iid)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]


def _build(cls, data: dict[str, Any]):
    kw = {}
    names = {f.name: f for f in fields(cls)}
    for k, v in data.items():
        if k not in names:
            raise KeyError(f"unknown field '{k}' for {cls.__name__}")
        kw[k] = v
    return cls(**kw)


def scenario_from_dict(d: dict[str, Any]) -> ScenarioConfig:
    d = copy.deepcopy(d)
    insts = [_build(InstrumentSpec, x) for x in d.pop("instruments")]
    costs = _build(CostModel, d.pop("costs", {}))
    return ScenarioConfig(instruments=insts, costs=costs, **d)


def load_scenario(path: str | Path, overrides: dict[str, Any] | None = None) -> ScenarioConfig:
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if overrides:
        d = apply_overrides(d, overrides)
    return scenario_from_dict(d)


def apply_overrides(d: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Overrides use dotted keys; 'instruments.*.field' applies to all instruments,
    'instruments.<id>.field' to one."""
    d = copy.deepcopy(d)
    for key, val in overrides.items():
        parts = key.split(".")
        if parts[0] == "instruments":
            target, fld = parts[1], parts[2]
            for inst in d["instruments"]:
                if target == "*" or inst["id"] == target:
                    inst[fld] = val
        elif parts[0] == "costs":
            d.setdefault("costs", {})[parts[1]] = val
        else:
            d[parts[0]] = val
    return d


def dataclass_to_jsonable(obj):
    if is_dataclass(obj):
        return asdict(obj)
    return obj

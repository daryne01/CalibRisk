"""GUM-style uncertainty budgets (JCGM 100:2008).

Each component declares which physical effects it *covers* (``covers`` tags). Adding two
components that cover the same effect raises DoubleCountingError: for example, a repeatability
standard deviation estimated from quantised readings already includes resolution, so a separate
resolution component must not be added (see research/problem_formulation.md section 4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats


class DoubleCountingError(ValueError):
    pass


@dataclass(frozen=True)
class Component:
    name: str
    standard_uncertainty: float  # u(x_i), in units of the input quantity
    sensitivity: float = 1.0  # c_i = df/dx_i, converts to output units
    dof: float = math.inf  # degrees of freedom (inf for well-known Type B)
    evaluation: str = "B"  # "A" or "B"
    distribution: str = "normal"  # informational
    covers: frozenset[str] = field(default_factory=frozenset)
    source: str = ""

    def __post_init__(self):
        if self.standard_uncertainty < 0:
            raise ValueError("standard uncertainty must be non-negative")
        if self.evaluation not in {"A", "B"}:
            raise ValueError("evaluation must be 'A' or 'B'")
        if self.dof <= 0:
            raise ValueError("degrees of freedom must be positive")

    @property
    def contribution(self) -> float:
        """u_i(y) = |c_i| u(x_i)."""
        return abs(self.sensitivity) * self.standard_uncertainty


# ---- standard-uncertainty helpers (GUM 4.3) ----------------------------------------------
def u_rectangular(half_width: float) -> float:
    return half_width / math.sqrt(3.0)


def u_triangular(half_width: float) -> float:
    return half_width / math.sqrt(6.0)


def u_resolution(resolution: float) -> float:
    """Rectangular distribution of half-width r/2 => r / sqrt(12)."""
    return resolution / math.sqrt(12.0)


def u_from_expanded(U: float, k: float) -> float:
    if k <= 0:
        raise ValueError("coverage factor must be positive")
    return U / k


def type_a_mean(samples) -> tuple[float, float, float]:
    """Return (mean, standard uncertainty of the mean, dof) for repeated observations."""
    x = np.asarray(samples, dtype=float)
    n = x.size
    if n < 2:
        raise ValueError("Type A evaluation needs at least 2 observations")
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(n)), float(n - 1)


# ---- budget ------------------------------------------------------------------------------
class UncertaintyBudget:
    def __init__(self, measurand: str, unit: str):
        self.measurand = measurand
        self.unit = unit
        self.components: list[Component] = []
        self._corr: dict[tuple[str, str], float] = {}

    def add(self, comp: Component, allow_overlap: bool = False) -> "UncertaintyBudget":
        if any(c.name == comp.name for c in self.components):
            raise ValueError(f"duplicate component name '{comp.name}'")
        if not allow_overlap:
            for c in self.components:
                overlap = c.covers & comp.covers
                if overlap:
                    raise DoubleCountingError(
                        f"'{comp.name}' and '{c.name}' both cover {sorted(overlap)}; "
                        "this would double-count the same effect"
                    )
        self.components.append(comp)
        return self

    def set_correlation(self, a: str, b: str, r: float) -> None:
        if not -1.0 <= r <= 1.0:
            raise ValueError("correlation must lie in [-1, 1]")
        names = {c.name for c in self.components}
        if a not in names or b not in names or a == b:
            raise ValueError("unknown or identical component names")
        self._corr[(a, b)] = r
        self._corr[(b, a)] = r

    def correlation_matrix(self) -> np.ndarray:
        n = len(self.components)
        R = np.eye(n)
        for i, ci in enumerate(self.components):
            for j, cj in enumerate(self.components):
                if i != j:
                    R[i, j] = self._corr.get((ci.name, cj.name), 0.0)
        return R

    def combined_standard_uncertainty(self) -> float:
        """u_c(y) = sqrt(sum_i sum_j c_i c_j u_i u_j r_ij) (GUM eq. 13)."""
        if not self.components:
            return 0.0
        cu = np.array([c.sensitivity * c.standard_uncertainty for c in self.components])
        R = self.correlation_matrix()
        var = float(cu @ R @ cu)
        return math.sqrt(max(var, 0.0))

    @property
    def has_correlations(self) -> bool:
        return any(abs(r) > 0 for r in self._corr.values())

    def effective_dof(self) -> float | None:
        """Welch-Satterthwaite (GUM G.2b). Returns None when correlations are present,
        because the formula is not valid in that case."""
        if self.has_correlations:
            return None
        uc = self.combined_standard_uncertainty()
        if uc == 0:
            return math.inf
        denom = sum(c.contribution ** 4 / c.dof for c in self.components if math.isfinite(c.dof))
        return math.inf if denom == 0 else uc ** 4 / denom

    def coverage_factor(self, p: float = 0.9545) -> float:
        nu = self.effective_dof()
        if nu is None or math.isinf(nu):
            return float(stats.norm.ppf(0.5 + p / 2))
        return float(stats.t.ppf(0.5 + p / 2, nu))

    def expanded_uncertainty(self, p: float = 0.9545, k: float | None = None) -> tuple[float, float]:
        """Return (U, k). If k is not given it is derived from p and effective dof
        (normal/t approximation; the coverage probability is approximate, not exact)."""
        kk = self.coverage_factor(p) if k is None else k
        return kk * self.combined_standard_uncertainty(), kk

    def table(self) -> list[dict]:
        uc2 = self.combined_standard_uncertainty() ** 2
        rows = []
        for c in self.components:
            rows.append({
                "component": c.name, "evaluation": c.evaluation, "distribution": c.distribution,
                "u(x_i)": c.standard_uncertainty, "c_i": c.sensitivity, "u_i(y)": c.contribution,
                "dof": c.dof, "variance_share": (c.contribution ** 2 / uc2) if uc2 > 0 else 0.0,
                "source": c.source,
            })
        return rows


def instrument_budget(
    *, u_reference: float, u_repeatability_cal: float | None, n_cal: int,
    sigma_in_use: float, resolution: float, resolution_in_sigma: bool,
    u_environment: float = 0.0, u_drift: float = 0.0, measurand: str = "corrected reading",
    unit: str = "",
) -> UncertaintyBudget:
    """Budget for a corrected instrument reading (problem_formulation.md section 4).

    resolution_in_sigma: True if sigma_in_use was estimated from quantised readings (then the
    resolution component is already included and is *not* added).
    """
    b = UncertaintyBudget(measurand, unit)
    b.add(Component("calibration reference", u_reference, source="reference certificate / check standard",
                    covers=frozenset({"reference"})))
    if u_repeatability_cal is not None and n_cal > 0:
        b.add(Component("repeatability at calibration", u_repeatability_cal / math.sqrt(n_cal),
                        evaluation="A", dof=max(n_cal - 1, 1), covers=frozenset({"cal_repeatability"})))
    covers = {"in_use_repeatability"} | ({"resolution"} if resolution_in_sigma else set())
    b.add(Component("in-use repeatability", sigma_in_use, evaluation="A", covers=frozenset(covers)))
    if not resolution_in_sigma:
        b.add(Component("resolution", u_resolution(resolution), distribution="rectangular",
                        covers=frozenset({"resolution"})))
    if u_environment > 0:
        b.add(Component("environmental influence (uncorrected)", u_environment, covers=frozenset({"environment"})))
    if u_drift > 0:
        b.add(Component("drift since last calibration", u_drift, distribution="model posterior",
                        covers=frozenset({"drift"})))
    return b

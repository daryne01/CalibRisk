"""Conventional comparison policies (protocol v0.1, section 4, policies 1-3).

1. FixedIntervalPolicy        - fixed calendar interval
2. StaircasePolicy            - ILAC-G24/OIML D10:2022 Method 1 (automatic adjustment, calendar time)
3. IntermediateCheckPolicy    - ILAC-G24 Method 4 (in-service checking / "black box"): frequent cheap
                                checks; full verification when a check exceeds g x MPE

All honour each instrument's maximum review interval.
"""

from __future__ import annotations

from ..simulation.simulator import Action, ObservationView, VerificationResult
from .base import Policy


def _interval_for(spec, iid: str, quantity: str) -> float:
    if isinstance(spec, dict):
        return float(spec.get(iid, spec.get(quantity, spec.get("default"))))
    return float(spec)


class FixedIntervalPolicy(Policy):
    name = "fixed_interval"

    def __init__(self, interval_days):
        """interval_days: scalar, or dict keyed by instrument id / quantity / 'default'."""
        self.interval_spec = interval_days

    def reset(self, instruments, training, cfg):
        super().reset(instruments, training, cfg)
        self.interval = {i.id: min(_interval_for(self.interval_spec, i.id, i.quantity), i.max_review_interval_days)
                         for i in instruments}
        self.requested: dict[str, int] = {}

    def decide(self, day: int, obs: ObservationView) -> list[Action]:
        out = []
        for iid in self.instruments:
            if iid in self.requested:  # waiting for a delayed result
                continue
            if day - self.last_verified[iid] >= self.interval[iid]:
                out.append(Action(iid, "verify", "fixed interval elapsed"))
                self.requested[iid] = day
        return out

    def on_result(self, res: VerificationResult) -> None:
        super().on_result(res)
        self.requested.pop(res.instrument_id, None)


class StaircasePolicy(FixedIntervalPolicy):
    """Interval multiplied by `extend` if |as-found| <= p x MPE, otherwise by `shorten`
    (bounded by [min_interval, max_review_interval])."""

    name = "staircase"

    def __init__(self, initial_interval_days, p: float = 0.5, extend: float = 1.25,
                 shorten: float = 0.6, min_interval_days: float = 14.0):
        super().__init__(initial_interval_days)
        self.p, self.extend, self.shorten, self.min_interval = p, extend, shorten, min_interval_days

    def on_result(self, res: VerificationResult) -> None:
        super().on_result(res)
        if res.kind != "verify":
            return
        info = self.instruments[res.instrument_id]
        factor = self.extend if abs(res.as_found) <= self.p * info.mpe else self.shorten
        self.interval[res.instrument_id] = min(max(self.interval[res.instrument_id] * factor, self.min_interval),
                                               info.max_review_interval_days)


class IntermediateCheckPolicy(Policy):
    """Cheap in-service check every `check_interval_days`; full verification (and adjustment if the
    site rule requires) when |check| > g x MPE, or when the maximum review interval elapses."""

    name = "intermediate_check"

    def __init__(self, check_interval_days, g: float = 0.7):
        self.check_spec = check_interval_days
        self.g = g

    def reset(self, instruments, training, cfg):
        super().reset(instruments, training, cfg)
        self.check_interval = {i.id: _interval_for(self.check_spec, i.id, i.quantity) for i in instruments}
        self.last_check = {i.id: 0 for i in instruments}
        self.escalate: set[str] = set()
        self.requested: set[str] = set()

    def decide(self, day: int, obs: ObservationView) -> list[Action]:
        out = []
        due_max = set(self._max_interval_due(day))
        for iid in self.instruments:
            if iid in self.requested:
                continue
            if iid in self.escalate or iid in due_max:
                why = "intermediate check exceeded limit" if iid in self.escalate else "maximum review interval"
                out.append(Action(iid, "verify", why))
                self.requested.add(iid)
                self.escalate.discard(iid)
            elif day - self.last_check[iid] >= self.check_interval[iid]:
                out.append(Action(iid, "check", "scheduled intermediate check"))
                self.last_check[iid] = day
        return out

    def on_result(self, res: VerificationResult) -> None:
        super().on_result(res)
        iid = res.instrument_id
        if res.kind == "check":
            if abs(res.as_found) > self.g * self.instruments[iid].mpe:
                self.escalate.add(iid)
        else:
            self.requested.discard(iid)
            self.last_check[iid] = res.day_available


class NeverPolicy(Policy):
    """Diagnostic only: never verifies (shows the unmanaged degradation)."""

    name = "never"

    def decide(self, day, obs):
        return []

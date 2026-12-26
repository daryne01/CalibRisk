"""Policy interface. A policy only ever receives public instrument metadata, the
pre-deployment training frame, an ObservationView and VerificationResults. It never receives
ground truth. Recommendations are for human review."""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from ..simulation.simulator import Action, InstrumentInfo, ObservationView, VerificationResult


class Policy:
    name = "base"

    def reset(self, instruments: list[InstrumentInfo], training: pd.DataFrame, cfg) -> None:
        self.instruments = {i.id: i for i in instruments}
        self.last_verified: dict[str, int] = {i.id: 0 for i in instruments}  # day-0 calibration
        self.cfg_public = {"costs": cfg.costs, "downstream_tolerance": cfg.downstream_tolerance}

    def decide(self, day: int, obs: ObservationView) -> list[Action]:
        raise NotImplementedError

    def on_result(self, res: VerificationResult) -> None:
        if res.kind == "verify":
            self.last_verified[res.instrument_id] = res.day_available

    # helper shared by all policies: the hard maximum review interval (criticality constraint)
    def _max_interval_due(self, day: int) -> Iterable[str]:
        for iid, info in self.instruments.items():
            if day - self.last_verified[iid] >= info.max_review_interval_days:
                yield iid

"""Module F: prediction intervals for the downstream model.

- Split conformal (absolute-residual score). Chronological split of the pre-deployment period:
  first (1 - cal_frac) to fit, last cal_frac to calibrate. Marginal coverage >= 1 - alpha holds only
  under exchangeability, which measurement drift breaks.
- Quantile regression (gradient boosting, pinball loss): no finite-sample guarantee.
- CQR: conformalised quantile regression (Romano et al. 2019 score max(lo - y, y - hi)).
- ACI (Gibbs & Candes 2021) with DELAYED labels: alpha_t is updated only when a label becomes
  available (day_available), using the interval that was issued for its sampling day.
  alpha_{k+1} = alpha_k + gamma (alpha - err_k). Scores can be extended online with the released
  labels (update_scores=True).

Coverage is reported both against the labelled values (what the plant can observe) and against
the true target on every day (evaluator only).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .models import DownstreamModel


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    s = np.sort(np.asarray(scores, float))
    n = s.size
    if alpha <= 0:
        return np.inf
    if alpha >= 1:
        return 0.0
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else float(s[k - 1])


def _split(training: pd.DataFrame, cal_frac: float):
    tr = training.sort_values("day")
    n_cal = max(int(round(len(tr) * cal_frac)), 10)
    return tr.iloc[:-n_cal], tr.iloc[-n_cal:]


@dataclass
class ConformalRegressor:
    model: DownstreamModel
    scores: np.ndarray
    alpha: float

    @classmethod
    def fit(cls, training, features, kind="ridge", alpha=0.1, cal_frac=0.25, random_state=0):
        fit_part, cal = _split(training, cal_frac)
        m = DownstreamModel.fit(fit_part, features, kind, random_state=random_state)
        scores = np.abs(cal["y"].to_numpy(float) - m.predict(cal[features]))
        return cls(m, scores, alpha)

    def interval(self, X):
        p = self.model.predict(X)
        q = conformal_quantile(self.scores, self.alpha)
        return p - q, p + q


@dataclass
class QuantileRegressor:
    lo_model: HistGradientBoostingRegressor
    hi_model: HistGradientBoostingRegressor
    features: list
    means: dict
    scores: np.ndarray | None
    alpha: float

    @classmethod
    def fit(cls, training, features, alpha=0.1, conformalize=True, cal_frac=0.25, random_state=0):
        fit_part, cal = _split(training, cal_frac) if conformalize else (training, None)
        X = fit_part[features].to_numpy(float)
        y = fit_part["y"].to_numpy(float)
        kw = dict(loss="quantile", max_iter=300, learning_rate=0.05, random_state=random_state)
        lo = HistGradientBoostingRegressor(quantile=alpha / 2, **kw).fit(X, y)
        hi = HistGradientBoostingRegressor(quantile=1 - alpha / 2, **kw).fit(X, y)
        means = {f: float(np.nanmean(training[f])) for f in features}
        scores = None
        if conformalize:
            Xc, yc = cal[features].to_numpy(float), cal["y"].to_numpy(float)
            scores = np.maximum(lo.predict(Xc) - yc, yc - hi.predict(Xc))
        return cls(lo, hi, list(features), means, scores, alpha)

    def _X(self, X):
        if isinstance(X, pd.DataFrame):
            X = X[self.features].ffill().fillna(self.means).to_numpy(float)
        return np.asarray(X, float)

    def interval(self, X):
        X = self._X(X)
        lo, hi = self.lo_model.predict(X), self.hi_model.predict(X)
        if self.scores is not None:
            q = conformal_quantile(self.scores, self.alpha)
            lo, hi = lo - q, hi + q
        return lo, np.maximum(hi, lo)


def aci_intervals(pred: np.ndarray, labels, scores: np.ndarray, alpha: float = 0.1, gamma: float = 0.005,
                  update_scores: bool = True):
    """Adaptive conformal intervals over the deployment horizon with delayed labels.

    pred: daily point predictions (H,). labels: LabelObservation list (day_sampled, day_available,
    value). Returns lo, hi, alpha_path (H,)."""
    H = pred.size
    lo, hi, a_path = np.empty(H), np.empty(H), np.empty(H)
    a = alpha
    sc = list(np.asarray(scores, float))
    by_avail: dict[int, list] = {}
    for l in labels:
        by_avail.setdefault(int(l.day_available), []).append(l)
    for t in range(H):
        for l in by_avail.get(t, []):  # labels released today: score the interval issued then
            s = int(l.day_sampled)
            if 0 <= s < H:
                err = float(not (lo[s] <= l.value <= hi[s]))
                a = a + gamma * (alpha - err)
                if update_scores:
                    sc.append(abs(l.value - pred[s]))
        q = conformal_quantile(np.asarray(sc), a)
        lo[t], hi[t], a_path[t] = pred[t] - q, pred[t] + q, a
    return lo, hi, a_path


def interval_metrics(lo, hi, y_true, labels=None, window: int = 60, prefix: str = "") -> dict:
    lo, hi, y = map(lambda v: np.asarray(v, float), (lo, hi, y_true))
    cov = (lo <= y) & (y <= hi)
    finite = np.isfinite(lo) & np.isfinite(hi)
    roll = pd.Series(cov.astype(float)).rolling(window).mean()
    out = {"coverage_true": float(cov.mean()), "mean_width": float(np.mean((hi - lo)[finite])) if finite.any() else np.inf,
           "frac_infinite": float(1 - finite.mean()), "min_rolling_coverage": float(roll.min())}
    if labels:
        d = np.array([l.day_sampled for l in labels if l.day_sampled < y.size])
        v = np.array([l.value for l in labels if l.day_sampled < y.size])
        out["coverage_labels"] = float(np.mean((lo[d] <= v) & (v <= hi[d])))
    return {prefix + k: v for k, v in out.items()}


def evaluate_intervals(res, features, kind="ridge", alpha=0.1, gamma=0.005, random_state=0) -> dict:
    """Split conformal, CQR and ACI on one closed-loop run (inputs as observed by the plant)."""
    cr = ConformalRegressor.fit(res.training_frame, features, kind, alpha, random_state=random_state)
    X = res.deployment_inputs_observed[features]
    y = res.truth.y_true
    out = {}
    lo, hi = cr.interval(X)
    out |= interval_metrics(lo, hi, y, res.labels, prefix="split_")
    pred = cr.model.predict(X)
    lo, hi, _ = aci_intervals(pred, res.labels, cr.scores, alpha, gamma)
    out |= interval_metrics(lo, hi, y, res.labels, prefix="aci_")
    qr = QuantileRegressor.fit(res.training_frame, features, alpha, conformalize=True, random_state=random_state)
    lo, hi = qr.interval(X)
    out |= interval_metrics(lo, hi, y, res.labels, prefix="cqr_")
    return out

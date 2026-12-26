"""Downstream regression models (Module E) and measurement-sensitivity analysis.

Models are fitted on the pre-deployment (training) period only; scaling is part of the fitted
pipeline, so no test-derived normalisation can occur.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_estimator(kind: str, random_state: int = 0):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if kind == "gbm":
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=random_state)
    if kind == "rf":
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=random_state, n_jobs=1)
    raise ValueError(f"unknown model kind '{kind}'")


@dataclass
class DownstreamModel:
    kind: str
    features: list[str]
    estimator: object
    train_means: dict[str, float]
    fit_seconds: float

    @classmethod
    def fit(cls, train: pd.DataFrame, features: list[str], kind: str = "ridge", target: str = "y",
            random_state: int = 0) -> "DownstreamModel":
        X = train[features].to_numpy(float)
        y = train[target].to_numpy(float)
        ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
        est = make_estimator(kind, random_state)
        t0 = time.perf_counter()
        est.fit(X[ok], y[ok])
        return cls(kind, list(features), est, {f: float(np.nanmean(train[f])) for f in features},
                   time.perf_counter() - t0)

    def impute(self, df: pd.DataFrame) -> np.ndarray:
        """Causal imputation: last observation carried forward, then training mean."""
        X = df[self.features].ffill()
        for f in self.features:
            X[f] = X[f].fillna(self.train_means[f])
        return X.to_numpy(float)

    def predict(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            X = self.impute(X)
        return np.asarray(self.estimator.predict(np.asarray(X, float)), float)

    @property
    def linear_weights(self) -> np.ndarray | None:
        """Weights in *original input units* for the ridge pipeline (y = w^T x + b)."""
        if self.kind != "ridge":
            return None
        scaler, ridge = self.estimator.steps[0][1], self.estimator.steps[1][1]
        return ridge.coef_ / scaler.scale_


def finite_difference_sensitivity(model: DownstreamModel, X: np.ndarray, steps: dict[str, float]) -> pd.DataFrame:
    """Central-difference partial derivatives of the prediction w.r.t. each input, evaluated at the
    operating points X (n, p). steps: feature -> perturbation (instrument units), e.g. 0.5 x MPE.
    Returns mean signed, mean absolute derivative, and their units-per-input-unit."""
    rows = []
    for j, f in enumerate(model.features):
        h = steps[f]
        Xp, Xm = X.copy(), X.copy()
        Xp[:, j] += h
        Xm[:, j] -= h
        d = (model.predict(Xp) - model.predict(Xm)) / (2 * h)
        rows.append({"feature": f, "step": h, "mean_derivative": float(d.mean()),
                     "mean_abs_derivative": float(np.abs(d).mean())})
    return pd.DataFrame(rows)


def bias_injection_impact(model: DownstreamModel, X: np.ndarray, y: np.ndarray, feature: str,
                          bias: float) -> dict[str, float]:
    """Change in RMSE and mean |delta y_hat| when a constant bias is added to one input (H2)."""
    j = model.features.index(feature)
    base = model.predict(X)
    Xb = X.copy()
    Xb[:, j] += bias
    pert = model.predict(Xb)
    rmse0 = float(np.sqrt(np.mean((base - y) ** 2)))
    rmse1 = float(np.sqrt(np.mean((pert - y) ** 2)))
    return {"feature": feature, "bias": bias, "rmse_clean": rmse0, "rmse_biased": rmse1,
            "delta_rmse": rmse1 - rmse0, "mean_abs_delta_pred": float(np.mean(np.abs(pert - base)))}

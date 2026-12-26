import numpy as np
import pandas as pd
import pytest

from calibrisk.prediction.intervals import (ConformalRegressor, aci_intervals, conformal_quantile,
                                            interval_metrics)
from calibrisk.simulation.simulator import LabelObservation


def test_conformal_quantile_finite_sample():
    s = np.arange(1, 20)  # n = 19
    assert conformal_quantile(s, 0.1) == 18  # ceil(20 * 0.9) = 18th smallest
    assert conformal_quantile(s, 0.01) == np.inf  # ceil(20 * 0.99) = 20 > n
    assert conformal_quantile(s, 0.0) == np.inf and conformal_quantile(s, 1.0) == 0.0


def _iid_frame(rng, n, shift=0.0):
    x = rng.normal(0, 1, (n, 2))
    y = 3 * x[:, 0] - x[:, 1] + rng.normal(0, 1, n) + shift
    return pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "y": y, "day": np.arange(n)})


def test_split_conformal_marginal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    cov = []
    for _ in range(200):
        tr = _iid_frame(rng, 200)
        te = _iid_frame(rng, 200)
        cr = ConformalRegressor.fit(tr, ["a", "b"], "ridge", alpha=0.1)
        lo, hi = cr.interval(te[["a", "b"]])
        cov.append(np.mean((lo <= te.y) & (te.y <= hi)))
    assert np.mean(cov) >= 0.89  # guarantee: >= 1 - alpha in expectation
    assert np.mean(cov) < 0.93


def test_aci_with_delayed_labels_recovers_coverage_under_shift():
    rng = np.random.default_rng(1)
    H = 700
    pred = np.zeros(H)
    y = rng.normal(0, 1, H)
    y[350:] += 1.5  # distribution shift (e.g. measurement drift)
    scores = np.abs(rng.normal(0, 1, 500))
    labels = [LabelObservation(d, d + 7, float(y[d]), 0.0) for d in range(0, H, 7)]
    q = conformal_quantile(scores, 0.1)
    split_cov = np.mean(np.abs(y[350:]) <= q)
    # weekly labels with a 7-day delay give few updates: adaptation needs a large step size,
    # which costs coverage stability before the shift (documented trade-off, not hidden)
    lo, hi, a = aci_intervals(pred, labels, scores, alpha=0.1, gamma=0.05, update_scores=False)
    cov = (lo <= y) & (y <= hi)
    assert split_cov < 0.75
    assert cov[525:].mean() >= 0.85  # recovered in the second half after the shift
    assert cov[:350].mean() >= 0.85
    lo_s, hi_s, _ = aci_intervals(pred, labels, scores, alpha=0.1, gamma=0.005, update_scores=False)
    assert ((lo_s <= y) & (y <= hi_s))[525:].mean() < 0.75  # a small step size does not adapt in time
    assert a[349] != a[0]  # adapted only through released labels


def test_aci_is_causal():
    rng = np.random.default_rng(2)
    H = 200
    pred = np.zeros(H)
    y = rng.normal(0, 1, H)
    scores = np.abs(rng.normal(0, 1, 300))
    labels = [LabelObservation(d, d + 7, float(y[d]), 0.0) for d in range(0, H, 7)]
    lo1, hi1, _ = aci_intervals(pred, labels, scores)
    y2 = y.copy()
    y2[150:] += 10
    labels2 = [LabelObservation(d, d + 7, float(y2[d]), 0.0) for d in range(0, H, 7)]
    lo2, hi2, _ = aci_intervals(pred, labels2, scores)
    # intervals up to the first release of a changed label (day 154 + 7 = 161) are identical
    np.testing.assert_array_equal(lo1[:161], lo2[:161])


def test_interval_metrics():
    m = interval_metrics([0, 0, 0, -np.inf], [1, 1, 1, np.inf], [0.5, 2, 0.5, 9], window=2)
    assert m["coverage_true"] == 0.75 and m["frac_infinite"] == 0.25 and m["mean_width"] == 1.0

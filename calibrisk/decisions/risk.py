"""Risk quantities used by policies 4-6 (problem_formulation.md, sections 5-6).

Physical (instrument) risk and downstream (prediction) risk are computed separately:

    R_inst_i(d) = Pr(|b_i(d)| > MPE_i | data)
    R_pred(d)   = Pr(|delta_y(d)| > tau | data),   delta_y = sum_i s_i b_i  (linearised)

where s_i is the sensitivity of the downstream prediction to input i (exact weights for ridge;
mean central finite-difference derivative over the training inputs otherwise). Instrument states
are treated as independent across instruments (limitation L-16: shared-reference correlation is
ignored by the decision engine).

They are combined only in the explicit expected-loss rule (ExpectedLossPolicy).
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm

from ..prediction.models import DownstreamModel, finite_difference_sensitivity


def prob_abs_exceeds(mean, sd, limit):
    mean = np.asarray(mean, float)
    sd = np.maximum(np.asarray(sd, float), 1e-300)
    return ndtr((mean - limit) / sd) + ndtr((-limit - mean) / sd)


def model_sensitivity(model: DownstreamModel, training, infos) -> dict[str, float]:
    """Instrument id -> d y_hat / d x_i (target units per instrument unit). Non-inputs get 0."""
    w = model.linear_weights
    if w is None:
        X = model.impute(training[model.features])
        mpe = {i.model_input: i.mpe for i in infos if i.model_input}
        sens = finite_difference_sensitivity(model, X, {f: 0.5 * mpe[f] for f in model.features})
        w = sens.mean_derivative.to_numpy(float)
    by_feature = dict(zip(model.features, map(float, w)))
    return {i.id: by_feature.get(i.model_input, 0.0) if i.model_input else 0.0 for i in infos}


def quadrature_normal(K: int = 32) -> np.ndarray:
    """Deterministic equal-weight standard-normal quantile points (no RNG inside policies)."""
    return norm.ppf((np.arange(K) + 0.5) / K)

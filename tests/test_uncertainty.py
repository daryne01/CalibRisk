import math

import numpy as np
import pytest
from scipy import stats

from calibrisk.uncertainty.budget import (
    Component, DoubleCountingError, UncertaintyBudget, instrument_budget, u_rectangular,
    u_resolution, u_triangular, type_a_mean,
)
from calibrisk.uncertainty.propagation import (
    covariance_from, gaussian_sampler, independent_sampler, linear_propagate, lpu_first_order,
    monte_carlo,
)
from calibrisk.uncertainty.time_dependent import drift_moments, prob_exceed_symmetric


# ---------------------------------------------------------------- budgets
def test_standard_uncertainty_helpers():
    assert u_rectangular(math.sqrt(3)) == pytest.approx(1.0)
    assert u_triangular(math.sqrt(6)) == pytest.approx(1.0)
    assert u_resolution(0.1) == pytest.approx(0.1 / math.sqrt(12))
    m, u, nu = type_a_mean([1.0, 2.0, 3.0, 4.0])
    assert m == 2.5 and nu == 3 and u == pytest.approx(np.std([1, 2, 3, 4], ddof=1) / 2)


def test_combined_uncorrelated_is_root_sum_square():
    b = UncertaintyBudget("x", "K")
    b.add(Component("a", 0.3, covers=frozenset({"a"})))
    b.add(Component("b", 0.4, sensitivity=-1.0, covers=frozenset({"b"})))
    assert b.combined_standard_uncertainty() == pytest.approx(0.5)


def test_full_positive_correlation_adds_linearly():
    b = UncertaintyBudget("x", "K")
    b.add(Component("a", 0.3, covers=frozenset({"a"})))
    b.add(Component("b", 0.4, covers=frozenset({"b"})))
    b.set_correlation("a", "b", 1.0)
    assert b.combined_standard_uncertainty() == pytest.approx(0.7)
    assert b.effective_dof() is None  # Welch-Satterthwaite not valid with correlation
    b.set_correlation("a", "b", -1.0)
    assert b.combined_standard_uncertainty() == pytest.approx(0.1)


def test_double_counting_is_refused():
    b = UncertaintyBudget("x", "K")
    b.add(Component("repeatability (quantised readings)", 0.05, covers=frozenset({"repeatability", "resolution"})))
    with pytest.raises(DoubleCountingError):
        b.add(Component("resolution", u_resolution(0.1), covers=frozenset({"resolution"})))


def test_instrument_budget_omits_resolution_when_in_sigma():
    with_res = instrument_budget(u_reference=0.02, u_repeatability_cal=0.03, n_cal=9, sigma_in_use=0.05,
                                 resolution=0.1, resolution_in_sigma=False)
    without = instrument_budget(u_reference=0.02, u_repeatability_cal=0.03, n_cal=9, sigma_in_use=0.05,
                                resolution=0.1, resolution_in_sigma=True)
    names = [c.name for c in without.components]
    assert "resolution" not in names
    expected = math.sqrt(0.02 ** 2 + 0.01 ** 2 + 0.05 ** 2 + (0.1 / math.sqrt(12)) ** 2)
    assert with_res.combined_standard_uncertainty() == pytest.approx(expected)


def test_welch_satterthwaite_and_coverage_factor():
    b = UncertaintyBudget("x", "K")
    b.add(Component("typeA", 1.0, evaluation="A", dof=4, covers=frozenset({"a"})))
    b.add(Component("typeB", 1.0, covers=frozenset({"b"})))
    assert b.effective_dof() == pytest.approx(16.0)  # (2)^2 / (1/4)
    U, k = b.expanded_uncertainty(p=0.9545)
    assert k == pytest.approx(stats.t.ppf(0.5 + 0.9545 / 2, 16))
    assert U == pytest.approx(k * math.sqrt(2))
    U2, k2 = b.expanded_uncertainty(k=2.0)
    assert k2 == 2.0 and U2 == pytest.approx(2 * math.sqrt(2))


# ---------------------------------------------------------------- propagation
def test_covariance_validation():
    with pytest.raises(ValueError):
        covariance_from([1, 1], [[1, 2], [2, 1]])  # not PSD
    C = covariance_from([1.0, 2.0], [[1, 0.5], [0.5, 1]])
    assert C[0, 1] == pytest.approx(1.0)


def test_linear_analytical_matches_monte_carlo_with_correlation():
    w = np.array([2.0, -1.0, 0.5])
    mu = np.array([1.0, 2.0, 3.0])
    cov = covariance_from([0.1, 0.2, 0.3], [[1, 0.6, 0], [0.6, 1, -0.3], [0, -0.3, 1]])
    m_a, s_a = linear_propagate(w, mu, cov, b=1.0)
    res = monte_carlo(lambda X: X @ w + 1.0, gaussian_sampler(mu, cov), np.random.default_rng(1), ndig=2)
    assert res.converged
    n = res.n_trials
    assert abs(res.mean - m_a) < 4 * s_a / math.sqrt(n)
    assert abs(res.std - s_a) < 4 * s_a / math.sqrt(2 * (n - 1))
    # Gaussian output: probabilistically symmetric 95.45 % interval ~ mean +/- 2 sd
    lo, hi = res.interval
    assert lo == pytest.approx(m_a - 2 * s_a, abs=0.02 * s_a + 1e-3)
    assert hi == pytest.approx(m_a + 2 * s_a, abs=0.02 * s_a + 1e-3)
    # ignoring the correlation gives a different (wrong) answer: covariance handling matters
    _, s_ind = linear_propagate(w, mu, np.diag(np.diag(cov)))
    assert abs(s_ind - s_a) > 0.05


def test_monte_carlo_uniform_inputs_known_variance():
    a = 1.0
    res = monte_carlo(lambda X: X.sum(axis=1), independent_sampler([("rectangular", 0, a), ("rectangular", 0, a)]),
                      np.random.default_rng(2), ndig=2)
    # sum of two U(-a, a): triangular on [-2a, 2a], variance 2 a^2 / 3
    assert res.std == pytest.approx(math.sqrt(2 / 3) * a, rel=0.01)


def test_monte_carlo_convergence_more_digits_needs_more_trials():
    f = lambda X: X[:, 0] * X[:, 1]
    s = gaussian_sampler([1.0, 2.0], np.diag([0.1 ** 2, 0.2 ** 2]))
    r1 = monte_carlo(f, s, np.random.default_rng(3), ndig=1)
    r2 = monte_carlo(f, s, np.random.default_rng(3), ndig=2)
    assert r1.converged and r2.converged
    assert r2.n_trials >= r1.n_trials


def test_nonlinear_product_mc_captures_second_order_term_lpu_misses():
    mu1, mu2, s1, s2 = 0.5, 0.5, 0.5, 0.5  # large relative uncertainties
    f = lambda X: X[:, 0] * X[:, 1]
    exact_var = mu2 ** 2 * s1 ** 2 + mu1 ** 2 * s2 ** 2 + s1 ** 2 * s2 ** 2
    _, u_lpu, _ = lpu_first_order(f, [mu1, mu2], np.diag([s1 ** 2, s2 ** 2]))
    res = monte_carlo(f, gaussian_sampler([mu1, mu2], np.diag([s1 ** 2, s2 ** 2])), np.random.default_rng(4), ndig=2)
    assert u_lpu == pytest.approx(math.sqrt(mu2 ** 2 * s1 ** 2 + mu1 ** 2 * s2 ** 2))
    assert res.std == pytest.approx(math.sqrt(exact_var), rel=0.01)
    assert res.std > 1.2 * u_lpu


def test_drift_moments_and_exceedance_probability():
    m, s = drift_moments([0, 10], m_beta=0.01, s_beta=0.002, q=0.0004)
    assert m[1] == pytest.approx(0.1) and s[0] == 0
    assert s[1] == pytest.approx(math.sqrt(0.002 ** 2 * 100 + 0.004))
    assert prob_exceed_symmetric(0.0, 1.0, 1.959964) == pytest.approx(0.05, abs=1e-5)
    assert prob_exceed_symmetric(2.0, 0.0, 1.0) == 1.0
    with pytest.raises(ValueError):
        drift_moments([-1], 0, 0, 0)

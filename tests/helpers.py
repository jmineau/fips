"""Helpers that several test modules share: each was once copied into every file that used it."""

import inspect
import logging

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_distribution

import fips


def spd(rng: np.random.Generator, k: int) -> np.ndarray:
    """A random symmetric positive-definite matrix of size `k`, well conditioned."""
    B = rng.standard_normal((k, k))
    return B @ B.T + k * np.eye(k)


def close(actual, expected, what):
    """Compare at 1e-10 relative, with an absolute floor of 1e-10 of the largest entry."""
    expected = np.asarray(expected, dtype=float)
    floor = 1e-10 * max(np.abs(expected).max(), 1.0)
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float), expected, rtol=1e-10, atol=floor, err_msg=what
    )


POSTERIOR_OUTPUTS = [
    "estimate", "mean", "cov", "variances", "modeled_obs",
    "innovation_cov", "kalman_gain", "averaging_kernel", "desroziers", "dofs",
    "dofs_per_element", "information_content", "chi2",
    "reduced_chi2", "chi2_tests", "r2", "rmse", "uncertainty_reduction",
]  # fmt: skip


def assert_same_posterior(post, ref) -> None:
    """Every Posterior output of `post` matches `ref`, at 1e-10."""
    for name in POSTERIOR_OUTPUTS:
        value, expected = getattr(post, name), getattr(ref, name)
        # cov, averaging_kernel, desroziers: with no argument (an Operator is callable too)
        if inspect.ismethod(value):
            value, expected = value(), expected()
        if isinstance(value, pd.DataFrame):  # desroziers
            assert value.index.equals(expected.index), name
            value, expected = value.to_numpy(), expected.to_numpy()
        if isinstance(value, fips.Operator):  # a Covariance among them
            assert type(value) is type(expected), name
            assert value.rows == expected.rows and value.cols == expected.cols, name
            value, expected = value.dense(), expected.dense()
        elif hasattr(value, "index"):
            assert value.index.equals(expected.index), name
            value, expected = value.values, expected.values
        close(value, expected, f"posterior {name}")


def fips_warnings(caplog) -> list[str]:
    """The WARNING lines fips logged."""
    return [
        r.getMessage()
        for r in caplog.records
        if r.name.startswith("fips") and r.levelno == logging.WARNING
    ]


def cycled(index: pd.Index) -> pd.Index:
    """`index` with its last label moved to the front."""
    return index[np.roll(np.arange(len(index)), 1)]


def correlated_problem(n: int = 12, m: int = 20, seed: int = 3) -> fips.Problem:
    """A problem with a correlated prior and mismatch, in the whitened (n >= m) or the information form."""
    rng = np.random.default_rng(seed)
    state = fips.Space({"flux": pd.RangeIndex(n, name="cell")})
    observed = fips.Space({"ch4": pd.RangeIndex(m, name="obs")})
    Hm = rng.uniform(0, 1, (m, n)) * (rng.uniform(size=(m, n)) < 0.4)
    x0 = rng.normal(size=n)
    z = Hm @ x0 + 2.0 * rng.normal(size=m)
    return fips.Problem(
        fips.Vector(x0, state),
        fips.Exponential("cell", 3.0).with_std(1.0),
        fips.Vector(z, observed),
        fips.Independent().with_std(0.5) + fips.Exponential("obs", 2.0).with_std(0.2),
        fips.Operator(Hm, observed, state),
    )


def two_cells(noise: float = 0.05) -> fips.Problem:
    """
    The user guide's two cells: their total observed as 2 with error `noise`, each with a lognormal prior of mean 1 and log standard deviation 1.

    The states that give the total lie on a curve, ``exp(u_a) + exp(u_b) =
    2``, and the Gaussian at the mode along its tangent: with the default
    `noise` its draws give a total of 2.6 +- 0.9, the posterior 2.00 +- 0.05.
    A large `noise` leaves a curved posterior, a small one a nearly Gaussian one.
    """
    state = fips.Space({"flux": pd.Index(["a", "b"], name="cell")})
    obs = fips.Space({"conc": pd.RangeIndex(1, name="obs_id")})
    model = fips.LogNormalForward(fips.Operator(np.ones((1, 2)), obs, state), 1.0)
    mu, sigma = model.prior_for(1.0, np.sqrt(np.e - 1.0))
    return fips.Problem(
        prior=mu,
        prior_cov=fips.Covariance(np.diag(sigma.values**2), state),
        obs=fips.Vector([2.0], obs),
        obs_cov=fips.Covariance(np.array([[noise**2]]), obs),
        forward=model,
    )


def total(problem: fips.Problem) -> fips.Operator:
    """The sum of the state's elements, one row."""
    return fips.Operator(
        np.ones((1, len(problem.prior.index))),
        fips.Space({"total": pd.Index(["all"], name="region")}),
        problem.prior.space,
    )


class LinearModel(fips.ForwardModel):
    """A linear map written as a model, ``F(x) = H x``, the Jacobian ``H``: ``"gauss_newton"`` iterates on it."""

    def __init__(self, H: fips.Operator):
        super().__init__(H.rows, H.cols)
        self.H = H

    def __call__(self, x):
        return self.H @ x

    def jacobian(self, x):
        return self.H


def rank_summary(ranks: np.ndarray) -> tuple[np.ndarray, float]:
    """
    The p-value of the uniformity of each column of `ranks`, and the coverage of its 90% intervals.

    `ranks` is one row per trial: the fraction of the draws below the truth,
    for each quantity (simulation-based calibration, Talts et al. 2018). The
    histogram of a column in tenths is tested with a chi-squared test of 9
    degrees of freedom.
    """
    counts = np.stack([np.histogram(r, bins=10, range=(0.0, 1.0))[0] for r in ranks.T])
    expected = len(ranks) / 10
    p_values = chi2_distribution.sf(
        ((counts - expected) ** 2 / expected).sum(axis=1), 9
    )
    coverage = float(np.mean((ranks > 0.05) & (ranks < 0.95)))
    return p_values, coverage

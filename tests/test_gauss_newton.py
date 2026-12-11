"""
Tests for the ``"gauss_newton"`` method: the mode of the posterior of a problem with a forward model.

A wrong mode still gives a labeled map of the right shape, so the method is
held to answers that do not use its algorithm, in layers that each catch what
the one before misses:

1. **Reduction.** With a forward operator the posterior is the analytic one,
   bit for bit (the oracle in ``test_oracle.py`` runs ``"gauss_newton"`` with
   its default options on every problem); a linear map written as a model
   gives the analytic posterior to roundoff, in both analytic forms and with
   a Kronecker prior.
2. **The mode, against an independent optimizer.** SciPy's
   ``least_squares`` on the whitened, stacked residual of the cost, for
   ``F(x) = H exp(x)``, with fewer and with more state elements than
   observations, another gamma, a Kronecker prior and a model on labels in
   another order.
3. **The Gaussian at the mode** against the dense formulas (its covariance,
   the gain, averaging kernel, innovation covariance, the chi-squared terms),
   each step's ``d2`` against the same steps written densely, and
   ``with_data`` against a fresh solve.
4. **The Taylor test** passes a right Jacobian and fails a wrong one.
5. **Wrong variants** of the method (the Jacobian at the prior, the offset
   without ``-J x``, ``d2`` in the prior covariance) fail the tests above.
6. **Its own world.** A truth drawn from the prior, data through the model:
   with a mild nonlinearity the intervals the draws give cover the truth about
   as often as they claim.
7. **Refusals and pickling.**

The draws of the posterior, which a sampler that has not mixed or draws the
wrong distribution still gives with the right shape, are held to:

8. **Exact answers**: one skewed cell (lognormal and softplus) against the
   posterior on a fine grid (mean, variance, 5% and 95% quantiles); the two
   cells of the guide (the total's mean and standard deviation, and with a
   looser observation the cells' correlation) against a 2-D grid; on the two
   curves of issue #203, pinned closely, each element's mean and standard
   deviation from one default solve against a 2-D grid (slow); a linear model
   against the analytic posterior; within Monte Carlo errors from the spread
   of independent chains, which counts their autocorrelation. The sampler is
   split at the Gaussian at the mode only for the linear model, and at a
   wider Gaussian for the others.
9. **Its own world**: the truth's rank among the draws is uniform, for each
   element, the total flux and a difference.
10. **Wrong variants** of the sampler (no Metropolis test; velocities from
    the prior) fail the one-cell check.
11. **Reproducibility**: a seed gives the same draws, after a pickle too, and
    ``with_data`` draws the new data's posterior.
12. **Chains**: the split R-hat is near 1 for chains of one distribution and
    above it when one chain is shifted or narrower; on the guide's two cells,
    pinned closely, chains that disagree make the solve say so (issue #203).
"""

import dataclasses
import logging
import math
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import cholesky
from scipy.optimize import least_squares
from scipy.special import ndtri

import fips
from fips import Covariance, ForwardModel, Operator, Problem, Space, Vector
from fips._draws import (
    _autocorrelation_times,
    _split_rhat,
    _std_errors,
    _warn_if_aggregates_unmixed,
    _warn_if_unmixed,
)
from fips.linalg import DiagonalOperator, KroneckerOperator
from fips.methods import gauss_newton
from fips.methods._shared import Information, Whitened
from fips.methods.gauss_newton import GaussNewton, GaussNewtonOptions
from fips.problem import Problem as _Problem
from tests.helpers import LinearModel, cycled, rank_summary, two_cells

# ---------------------------------------------------------------------------
# Models, at the top level of the module so that they pickle
# ---------------------------------------------------------------------------


class ExpModel(ForwardModel):
    """``F(x) = H exp(x)``, the Jacobian ``H diag(exp(x))``; `sign` or `scale` make the Jacobian wrong."""

    def __init__(self, H: Operator, sign: float = 1.0, scale: float = 1.0):
        super().__init__(H.rows, H.cols)
        self.H = H
        self.sign = sign
        self.scale = scale

    # Dense arrays, not ``H @ diag``: the calibration tests call these millions of
    # times, and the products of labeled operators took half of their time.
    def __call__(self, x):
        return Vector(self.H.dense() @ np.exp(x.align(self.cols).values), self.rows)

    def jacobian(self, x):
        factor = self.sign * self.scale * np.exp(x.align(self.cols).values)
        return Operator(self.H.dense() * factor, self.rows, self.cols)


class SumModel(ForwardModel):
    """``F(x) = H exp(x) + B x``; with `missing`, a Jacobian without its ``B`` term."""

    def __init__(self, H: Operator, B: Operator, missing: bool = False):
        super().__init__(H.rows, H.cols)
        self.H, self.B, self.missing = H, B, missing

    def __call__(self, x):
        return self.H @ np.exp(x) + self.B @ x

    def jacobian(self, x):
        J = self.H @ Operator(DiagonalOperator(np.exp(x.values)), x.space, x.space)
        return J if self.missing else J + self.B


# ---------------------------------------------------------------------------
# Problems, written as arrays, and the references written with them
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Arrays:
    """A problem as arrays: ``z = H exp(x) + c + e``, ``x ~ N(x_0, S_0)``, ``e ~ N(0, S_z)``."""

    x_0: np.ndarray
    S_0: np.ndarray
    H: np.ndarray
    S_z: np.ndarray
    z: np.ndarray
    c: np.ndarray

    @classmethod
    def random(
        cls, seed: int, n: int, m: int, std: float = 0.5, corr: float = 3.0
    ) -> "Arrays":
        """A correlated prior of standard deviation about `std`, and data from a truth drawn from it."""
        rng = np.random.default_rng(seed)
        i = np.arange(n)
        C = np.exp(-np.abs(i[:, None] - i[None, :]) / corr)
        s = std * rng.uniform(0.7, 1.3, n)
        S_0 = s[:, None] * C * s[None, :]
        x_0 = rng.normal(0.0, 0.3, n)
        H = rng.uniform(0.0, 1.0, (m, n))
        S_z = np.diag(rng.uniform(0.01, 0.04, m))
        c = rng.normal(2.0, 0.1, m)
        truth = x_0 + cholesky(S_0, lower=True) @ rng.standard_normal(n)
        z = H @ np.exp(truth) + c + rng.normal(0.0, np.sqrt(np.diag(S_z)))
        return cls(x_0, S_0, H, S_z, z, c)

    def spaces(self) -> tuple[Space, Space]:
        """The state (one ``flux`` block) and the observations (one ``conc`` block)."""
        n, m = len(self.x_0), len(self.z)
        state = Space({"flux": pd.Index([f"c{k}" for k in range(n)], name="cell")})
        obs = Space({"conc": pd.Index([f"o{k}" for k in range(m)], name="obs_id")})
        return state, obs

    def problem(
        self,
        state: Space | None = None,
        prior_cov=None,
        model: type = ExpModel,
        permuted: bool = False,
    ) -> Problem:
        """The labeled problem with the forward `model` of ``H``; `permuted` puts the model's rows and columns in another order."""
        default_state, obs = self.spaces()
        state = state or default_state
        H = Operator(self.H, obs, state)
        if permuted:
            # A cycle, not a reversal: a reversal is its own inverse, so it
            # cannot tell the order from its inverse.
            rows = Space({"conc": cycled(obs.select("conc"))})
            cols = Space({b: cycled(state.select(b)) for b in state.names})
            H = H.align(rows, cols)
        return Problem(
            prior=Vector(self.x_0, state),
            prior_cov=prior_cov
            if prior_cov is not None
            else Covariance(self.S_0, state),
            obs=Vector(self.z, obs),
            obs_cov=Covariance(self.S_z, obs),
            forward=model(H),
            offset=Vector(self.c, obs),
        )

    def F(self, x: np.ndarray) -> np.ndarray:
        """The model."""
        return self.H @ np.exp(x)

    def J(self, x: np.ndarray) -> np.ndarray:
        """Its Jacobian."""
        return self.H * np.exp(x)[None, :]

    def cost(self, x: np.ndarray, gamma: float = 1.0) -> float:
        """The MAP cost, the chi-squared at `x`."""
        r = self.z - self.F(x) - self.c
        dx = x - self.x_0
        return float(
            gamma * r @ np.linalg.solve(self.S_z, r)
            + dx @ np.linalg.solve(self.S_0, dx)
        )

    def least_squares(self, gamma: float = 1.0) -> np.ndarray:
        """
        The minimizer of the cost by SciPy's least squares on the whitened, stacked residual.

        Levenberg-Marquardt stops on the change of the cost, which is
        quadratic near the minimum: it is good to about 1e-7 of a posterior
        standard deviation (:meth:`mode` polishes it).
        """
        L_z = cholesky(self.S_z / gamma, lower=True)
        L_0 = cholesky(self.S_0, lower=True)

        def residual(x):
            return np.concatenate(
                [
                    np.linalg.solve(L_z, self.z - self.F(x) - self.c),
                    np.linalg.solve(L_0, x - self.x_0),
                ]
            )

        def jacobian(x):
            return np.vstack([-np.linalg.solve(L_z, self.J(x)), np.linalg.inv(L_0)])

        fit = least_squares(
            residual,
            self.x_0,
            jac=jacobian,
            method="lm",
            xtol=1e-15,
            ftol=1e-15,
            gtol=1e-15,
        )
        return fit.x

    def mode(self, gamma: float = 1.0) -> np.ndarray:
        """
        The minimizer of the cost to roundoff: :meth:`least_squares`, then Newton's method on the cost.

        Newton's steps use the cost's whole Hessian, the second derivatives
        of the model included (``exp`` is its own derivative), which
        Gauss-Newton leaves out: an algorithm Gauss-Newton is not, converging
        quadratically from the optimizer's answer.
        """
        x = self.least_squares(gamma)
        S_z = self.S_z / gamma
        for _ in range(3):
            w = np.linalg.solve(S_z, self.z - self.F(x) - self.c)
            J = self.J(x)
            gradient = np.linalg.solve(self.S_0, x - self.x_0) - J.T @ w
            hessian = (
                np.linalg.inv(self.S_0)
                + J.T @ np.linalg.solve(S_z, J)
                - np.diag(np.exp(x) * (self.H.T @ w))
            )
            x = x - np.linalg.solve(hessian, gradient)
        return x

    def gradient(self, x: np.ndarray, gamma: float = 1.0) -> np.ndarray:
        """Half the gradient of the cost at `x`: zero at the mode."""
        w = np.linalg.solve(self.S_z / gamma, self.z - self.F(x) - self.c)
        return np.linalg.solve(self.S_0, x - self.x_0) - self.J(x).T @ w

    def gaussian(self, x: np.ndarray, gamma: float = 1.0) -> dict[str, np.ndarray]:
        """The Gaussian at `x`, from the dense formulas: precision, covariance, gain, averaging kernel."""
        J = self.J(x)
        S_z = self.S_z / gamma
        P = np.linalg.inv(self.S_0) + J.T @ np.linalg.solve(S_z, J)
        S = np.linalg.inv(P)
        S = 0.5 * (S + S.T)
        K = S @ J.T @ np.linalg.inv(S_z)
        G = J @ self.S_0 @ J.T + S_z
        return {"P": P, "S": S, "K": K, "A": K @ J, "G": G, "J": J}

    def steps(self, k: int, gamma: float = 1.0) -> tuple[list[np.ndarray], list[float]]:
        """The first `k` Gauss-Newton iterates from the prior, and each step's d2 in the posterior precision of its solve, written densely."""
        x, iterates, d2 = self.x_0, [], []
        for _ in range(k):
            ref = self.gaussian(x, gamma)
            J = ref["J"]
            innovation = self.z - self.F(x) - self.c + J @ (x - self.x_0)
            new = self.x_0 + self.S_0 @ J.T @ np.linalg.solve(ref["G"], innovation)
            d2.append(float((new - x) @ ref["P"] @ (new - x)))
            iterates.append(new)
            x = new
        return iterates, d2


TIGHT = {"tol": 1e-20, "max_iterations": 100}
"""Options with which the iterations go on close to roundoff, for the comparisons with the dense references (a tol of 1e-22 asked for steps at roundoff itself, which depend on the BLAS)."""

SIZES = [(6, 15), (15, 6)]
"""Fewer, then more state elements than observations."""


def sigma(arrays: Arrays, x: np.ndarray) -> np.ndarray:
    """The posterior standard deviations at `x`: the scale differences are measured in."""
    return np.sqrt(np.diag(arrays.gaussian(x)["S"]))


# ---------------------------------------------------------------------------
# 1. Reduction
# ---------------------------------------------------------------------------


def linear_problem(arrays: Arrays, model: bool, prior_cov=None, state=None) -> Problem:
    """The linear problem ``z = H x + c + e`` of `arrays`, with ``H`` as an operator or as a model."""
    default_state, obs = arrays.spaces()
    state = state or default_state
    H = Operator(arrays.H, obs, state)
    return Problem(
        prior=Vector(arrays.x_0, state),
        prior_cov=prior_cov if prior_cov is not None else Covariance(arrays.S_0, state),
        obs=Vector(arrays.z, obs),
        obs_cov=Covariance(arrays.S_z, obs),
        forward=LinearModel(H) if model else H,
        offset=Vector(arrays.c, obs),
    )


@pytest.mark.parametrize("n, m", SIZES)
def test_an_operator_forward_gives_the_analytic_solution_itself(n, m):
    """With a forward operator the method returns the analytic solution, so every number is the analytic one, bit for bit."""
    problem = linear_problem(Arrays.random(0, n, m), model=False)
    post = fips.solve(problem, "gauss_newton", gamma=2.0)
    analytic = fips.solve(problem, gamma=2.0)
    assert isinstance(post._solution, (Whitened, Information))
    assert post.options == GaussNewtonOptions(gamma=2.0)
    np.testing.assert_array_equal(post.estimate.values, analytic.estimate.values)
    np.testing.assert_array_equal(post.variances.values, analytic.variances.values)
    assert post.chi2 == analytic.chi2
    with pytest.raises(TypeError, match="steps of an iterated solve"):
        _ = post.iterations


@pytest.mark.usefixtures("analytic_form")
@pytest.mark.parametrize("n, m", SIZES)
@pytest.mark.parametrize("gamma", [1.0, 3.0])
def test_a_linear_model_gives_the_analytic_posterior(n, m, gamma):
    """
    A linear map written as a model converges in two steps to the analytic posterior, every member to roundoff but those read from draws.

    The variances and covariances are those of draws of the posterior, held
    to the analytic ones within their Monte Carlo errors by
    ``test_a_linear_model_draws_the_analytic_posterior``; the Gaussian at the
    mode they are drawn with is the analytic posterior to roundoff.
    """
    arrays = Arrays.random(1, n, m)
    post = fips.solve(linear_problem(arrays, model=True), "gauss_newton", gamma=gamma)
    ref = fips.solve(linear_problem(arrays, model=False), gamma=gamma)
    assert len(post.iterations) == 2
    assert isinstance(post._solution, GaussNewton)
    close = {"rtol": 1e-9, "atol": 1e-11}
    np.testing.assert_allclose(post.estimate.values, ref.estimate.values, **close)
    gaussian = post._solution.analytic
    np.testing.assert_allclose(gaussian.variances(), ref.variances.values, **close)
    np.testing.assert_allclose(gaussian.cov(), ref.cov().dense(), **close)
    np.testing.assert_allclose(
        post.kalman_gain.dense(), ref.kalman_gain.dense(), **close
    )
    np.testing.assert_allclose(
        post.averaging_kernel().dense(), ref.averaging_kernel().dense(), **close
    )
    np.testing.assert_allclose(
        post.innovation_cov.dense(), ref.innovation_cov.dense(), **close
    )
    np.testing.assert_allclose(post.modeled_obs.values, ref.modeled_obs.values, **close)
    for name in (
        "dofs",
        "information_content",
        "chi2",
        "data_misfit",
        "state_misfit",
        "r2",
    ):
        assert getattr(post, name) == pytest.approx(getattr(ref, name), rel=1e-9), name
    pd.testing.assert_frame_equal(post.chi2_tests, ref.chi2_tests, rtol=1e-8)


@pytest.mark.usefixtures("analytic_form")
def test_a_linear_model_with_a_kronecker_prior_gives_the_analytic_posterior():
    """A prior kept as Kronecker factors stays one through the linearization, and gives the analytic posterior."""
    rng = np.random.default_rng(3)
    times, cells = 3, 4
    T = np.exp(-np.abs(np.subtract.outer(np.arange(times), np.arange(times))) / 2.0)
    X = np.exp(-np.abs(np.subtract.outer(np.arange(cells), np.arange(cells))) / 1.5)
    kron = KroneckerOperator([T, X], std=rng.uniform(0.3, 0.6, times * cells))
    arrays = Arrays.random(3, times * cells, 9)
    arrays.S_0 = kron.dense()
    state = Space(
        {
            "flux": pd.MultiIndex.from_product(
                [range(times), range(cells)], names=["time", "cell"]
            )
        }
    )
    prior_cov = Covariance(kron, state)
    post = fips.solve(linear_problem(arrays, True, prior_cov, state), "gauss_newton")
    ref = fips.solve(linear_problem(arrays, False, prior_cov, state))
    assert isinstance(post._linear.prior_cov.data, KroneckerOperator)
    np.testing.assert_allclose(post.estimate.values, ref.estimate.values, rtol=1e-10)
    np.testing.assert_allclose(
        post._solution.analytic.variances(), ref.variances.values, rtol=1e-10
    )
    assert post.dofs == pytest.approx(ref.dofs, rel=1e-10)
    # the draws, through the Kronecker root and products: 2000, nearly independent
    np.testing.assert_allclose(post.variances.values, ref.variances.values, rtol=0.15)


# ---------------------------------------------------------------------------
# 2. The mode, against an independent optimizer
# ---------------------------------------------------------------------------


def assert_mode(
    post: fips.Posterior, arrays: Arrays, gamma: float = 1.0, atol: float = 1e-9
):
    """
    The estimate is the minimizer of the cost, within `atol` posterior standard deviations, and its chi-squared is the cost there.

    Three references, none of them Gauss-Newton: SciPy's least squares, to
    its own precision (1e-6); the same polished by Newton's method, to `atol`;
    and the gradient of the cost at the estimate, zero to `atol` (in the
    units of the state's posterior standard deviations).
    """
    x = post.estimate.values
    scipy_mode = arrays.least_squares(gamma)
    s = sigma(arrays, scipy_mode)
    assert np.abs((x - scipy_mode) / s).max() < 1e-6
    reference = arrays.mode(gamma)
    error = np.abs((x - reference) / s).max()
    assert error < atol, error
    assert np.abs(arrays.gradient(x, gamma) * s).max() < atol
    assert post.chi2 == pytest.approx(arrays.cost(reference, gamma), rel=1e-10)


@pytest.mark.usefixtures("analytic_form")
@pytest.mark.parametrize("n, m", SIZES)
@pytest.mark.parametrize("gamma", [1.0, 2.5])
def test_the_mode_is_the_minimizer_of_the_cost(n, m, gamma):
    """The estimate is the least-squares minimizer of the cost, to roundoff at a tight tol."""
    arrays = Arrays.random(4, n, m)
    post = fips.solve(arrays.problem(), "gauss_newton", gamma=gamma, **TIGHT)
    assert len(post.iterations) > 3  # the problem is nonlinear enough to iterate
    assert_mode(post, arrays, gamma)


@pytest.mark.parametrize("n, m", SIZES)
def test_the_default_tol_finds_the_mode_well_within_its_uncertainty(n, m):
    """At the default tol the mode is off by about a thousandth of a posterior standard deviation, at most."""
    arrays = Arrays.random(5, n, m)
    post = fips.solve(arrays.problem(), "gauss_newton")
    reference = arrays.mode()
    error = (post.estimate.values - reference) / sigma(arrays, reference)
    assert np.abs(error).max() < 2e-3


def test_a_model_on_labels_in_another_order_gives_the_same_mode():
    """A model whose rows and columns are in another order than the observations and the prior is called on its own order."""
    arrays = Arrays.random(6, 7, 11)
    ordered = fips.solve(arrays.problem(), "gauss_newton", **TIGHT)
    permuted = fips.solve(arrays.problem(permuted=True), "gauss_newton", **TIGHT)
    np.testing.assert_allclose(
        permuted.estimate.values, ordered.estimate.values, rtol=0, atol=1e-12
    )
    assert_mode(permuted, arrays)


class FrameExp(ExpModel):
    """``ExpModel`` whose Jacobian is built with ``Operator.from_frame`` in another order of its rows and columns (a cycle), or with a column missing."""

    def __init__(self, H: Operator, missing: bool = False):
        super().__init__(H)
        self.missing = missing

    def jacobian(self, x):
        J = super().jacobian(x).to_frame()
        J = J.iloc[np.roll(np.arange(len(J)), 1), np.roll(np.arange(J.shape[1]), 1)]
        if self.missing:
            J = J.iloc[:, 1:]
        return Operator.from_frame(J)


def test_a_jacobian_labeled_in_another_order_gives_the_same_mode():
    """A Jacobian built from a frame, its rows and columns in their own order, is aligned to the model's, and one with a label missing is refused (#474)."""
    arrays = Arrays.random(6, 7, 11)
    same = fips.solve(arrays.problem(), "gauss_newton", **TIGHT)
    framed = fips.solve(arrays.problem(model=FrameExp), "gauss_newton", **TIGHT)
    np.testing.assert_allclose(
        framed.estimate.values, same.estimate.values, rtol=0, atol=1e-12
    )
    missing = arrays.problem(model=lambda H: FrameExp(H, missing=True))
    with pytest.raises(ValueError, match="Jacobian of FrameExp"):
        fips.solve(missing, "gauss_newton")


class LimitedExp(ForwardModel):
    """``F(x) = exp(x)`` elementwise, which fails where any ``x`` is above 100, by raising or (with `raises` False) by giving infinity, and counts the failures."""

    def __init__(self, rows: Space, cols: Space, raises: bool):
        super().__init__(rows, cols)
        self.raises = raises
        self.failures = 0

    def __call__(self, x):
        if (x.values > 100.0).any():
            self.failures += 1
            if self.raises:
                raise FloatingPointError("overflow in exp")
            return Vector(np.full(len(self.rows), np.inf), self.rows)
        return Vector(np.exp(x.values), self.rows)

    def jacobian(self, x):
        return Operator(np.diag(np.exp(x.values)), self.rows, self.cols)


@pytest.mark.parametrize("raises", [True, False])
@pytest.mark.parametrize("starts", [1, 6])
def test_a_step_the_model_cannot_take_is_halved(raises, starts, caplog):
    """A first step to about 3000 takes the model where it fails, by an exception or an infinity: the step is halved until the model can take it, the mode is ``ln 3000``, and a start from a prior draw where it fails is dropped (#474)."""
    state = Space({"x": pd.RangeIndex(2, name="i")})
    obs = Space({"z": pd.RangeIndex(2, name="j")})
    model = LimitedExp(obs, state, raises)
    problem = Problem(
        prior=Vector([0.0, 0.0], state),
        prior_cov=fips.Independent().with_std(1000.0 if starts > 1 else 30.0),
        obs=Vector([3e3, 3e3], obs),
        obs_cov=fips.Independent().with_std(1.0),
        forward=model,
    )
    with caplog.at_level(logging.INFO, logger="fips.methods.gauss_newton"):
        post = fips.solve(problem, "gauss_newton", starts=starts)
    assert model.failures >= 1
    np.testing.assert_allclose(post.estimate.values, np.log(3e3), atol=1e-3)
    dropped = any("did not end at a mode" in r.message for r in caplog.records)
    assert dropped == (starts > 1)


@pytest.mark.usefixtures("analytic_form")
def test_a_kronecker_prior_gives_the_mode_of_the_dense_prior():
    """A Kronecker prior through the iterations gives the mode of the same prior written dense."""
    rng = np.random.default_rng(7)
    times, cells = 3, 4
    T = np.exp(-np.abs(np.subtract.outer(np.arange(times), np.arange(times))) / 2.0)
    X = np.exp(-np.abs(np.subtract.outer(np.arange(cells), np.arange(cells))) / 1.5)
    kron = KroneckerOperator([T, X], std=rng.uniform(0.3, 0.6, times * cells))
    arrays = Arrays.random(7, times * cells, 9)
    arrays.S_0 = kron.dense()
    state = Space(
        {
            "flux": pd.MultiIndex.from_product(
                [range(times), range(cells)], names=["time", "cell"]
            )
        }
    )
    post = fips.solve(
        arrays.problem(state, Covariance(kron, state)), "gauss_newton", **TIGHT
    )
    assert isinstance(post._linear.prior_cov.data, KroneckerOperator)
    assert_mode(post, arrays)


# ---------------------------------------------------------------------------
# 3. The posterior at the mode
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("analytic_form")
@pytest.mark.parametrize("n, m", SIZES)
def test_the_posterior_is_the_gaussian_at_the_mode(n, m):
    """The Gaussian at the mode (the sampler's mass), the gain, averaging kernel, innovation covariance and the modeled observations are the dense formulas at the mode."""
    gamma = 1.7
    arrays = Arrays.random(8, n, m)
    problem = arrays.problem()
    post = fips.solve(problem, "gauss_newton", gamma=gamma, **TIGHT)
    x_hat = arrays.mode(gamma)
    ref = arrays.gaussian(x_hat, gamma)
    close = {"rtol": 1e-8, "atol": 1e-12}
    assert post.problem is problem
    gaussian = post._solution.analytic
    np.testing.assert_allclose(gaussian.cov(), ref["S"], **close)
    np.testing.assert_allclose(gaussian.variances(), np.diag(ref["S"]), **close)
    np.testing.assert_allclose(post.kalman_gain.dense(), ref["K"], **close)
    np.testing.assert_allclose(post.averaging_kernel().dense(), ref["A"], **close)
    np.testing.assert_allclose(post.dofs_per_element.values, np.diag(ref["A"]), **close)
    assert post.dofs == pytest.approx(np.trace(ref["A"]), rel=1e-8)
    assert post.information_content == pytest.approx(
        -0.5 * np.linalg.slogdet(np.eye(n) - ref["A"])[1], rel=1e-8
    )
    np.testing.assert_allclose(post.innovation_cov.dense(), ref["G"], **close)
    Wd = np.vstack([np.arange(n) % 2 == 0, np.arange(n) % 2 == 1]).astype(float)
    W = Operator(
        Wd,
        Space({"total": pd.Index(["even", "odd"], name="part")}),
        problem.prior.space,
    )
    np.testing.assert_allclose(gaussian.cov(W.data), Wd @ ref["S"] @ Wd.T, **close)
    # the modeled observations, the residuals and the misfits are the model's at the mode
    modeled = arrays.F(x_hat) + arrays.c
    np.testing.assert_allclose(post.modeled_obs.values, modeled, rtol=1e-11)
    r = arrays.z - modeled
    assert post.data_misfit == pytest.approx(
        r @ np.linalg.solve(arrays.S_z, r), rel=1e-9
    )
    dx = x_hat - arrays.x_0
    assert post.state_misfit == pytest.approx(
        dx @ np.linalg.solve(arrays.S_0, dx), rel=1e-9
    )
    assert post.rmse == pytest.approx(np.sqrt(np.mean(r**2)), rel=1e-9)
    assert post.r2 == pytest.approx(
        np.corrcoef(arrays.z - arrays.c, arrays.F(x_hat))[0, 1] ** 2, rel=1e-12
    )


@pytest.mark.usefixtures("analytic_form")
@pytest.mark.parametrize("n, m", SIZES)
def test_the_chi2_tests_are_the_models_at_the_mode(n, m):
    """The innovation and the residual are the model's, against the innovation covariance at the mode; the increment's chi-squared is Rodgers' on the constrained directions."""
    gamma = 1.3
    arrays = Arrays.random(9, n, m)
    post = fips.solve(arrays.problem(), "gauss_newton", gamma=gamma, **TIGHT)
    x_hat = arrays.mode(gamma)
    ref = arrays.gaussian(x_hat, gamma)
    G = ref["G"]
    d = arrays.z - arrays.F(arrays.x_0) - arrays.c
    r = arrays.z - arrays.F(x_hat) - arrays.c
    C = (arrays.S_z / gamma) @ np.linalg.solve(G, arrays.S_z / gamma)
    table = post.chi2_tests
    assert table.loc["innovation", "chi2"] == pytest.approx(
        d @ np.linalg.solve(G, d), rel=1e-8
    )
    assert table.loc["residual", "chi2"] == pytest.approx(
        r @ np.linalg.solve(C, r), rel=1e-8
    )
    increment = x_hat - arrays.x_0
    C_inc = arrays.S_0 @ ref["J"].T @ np.linalg.solve(G, ref["J"] @ arrays.S_0)
    expected = increment @ np.linalg.pinv(C_inc, rcond=1e-10) @ increment
    assert table.loc["increment", "chi2"] == pytest.approx(expected, rel=1e-6)
    assert table.loc["increment", "dof"] == min(n, m)
    assert (table["dof"].loc[["innovation", "residual"]] == m).all()


@pytest.mark.parametrize("n, m", SIZES)
def test_each_step_is_gauss_newton_and_its_d2_is_in_the_posterior_metric(n, m):
    """The steps' d2 are those of the same iterations written densely, in the posterior precision of the step's own solve."""
    arrays = Arrays.random(10, n, m)
    post = fips.solve(arrays.problem(), "gauss_newton", gamma=1.4, tol=1e-10)
    k = len(post.iterations)
    iterates, d2 = arrays.steps(k, gamma=1.4)
    np.testing.assert_allclose(
        post.estimate.values, iterates[-1], rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(post.iterations["d2"].values[:3], d2[:3], rtol=1e-8)
    later = post.iterations["d2"].values[3:]
    np.testing.assert_allclose(later, d2[3:], rtol=1e-4, atol=1e-20)
    costs = [arrays.cost(x, 1.4) for x in iterates]
    np.testing.assert_allclose(post.iterations["cost"].values, costs, rtol=1e-10)
    assert post.iterations["d2"].iloc[-1] < 1e-10 * n <= post.iterations["d2"].iloc[-2]


@pytest.mark.parametrize("n, m", SIZES)
def test_with_data_is_a_fresh_solve(n, m):
    """The posterior of other observations, from the last linearization, is the mode a fresh solve finds."""
    arrays = Arrays.random(11, n, m)
    problem = arrays.problem()
    post = fips.solve(problem, "gauss_newton", **TIGHT)
    other = dataclasses.replace(
        arrays, z=arrays.z + np.random.default_rng(1).normal(0.0, 0.2, m)
    )
    again = post.with_data(Vector(other.z, problem.obs.space))
    fresh = fips.solve(other.problem(), "gauss_newton", **TIGHT)
    assert isinstance(again._solution, GaussNewton)
    assert again.problem.forward is problem.forward
    assert_mode(again, other)
    np.testing.assert_allclose(again.estimate.values, fresh.estimate.values, atol=1e-12)
    np.testing.assert_allclose(
        again._solution.analytic.variances(),
        fresh._solution.analytic.variances(),
        rtol=1e-9,
    )


def strongly_nonlinear(seed: int) -> Arrays:
    """A prior standard deviation of 1.5 in ``x`` and data five times noisier: ``exp`` bends much over the posterior."""
    arrays = Arrays.random(seed, 8, 6, std=1.5)
    return dataclasses.replace(arrays, S_z=arrays.S_z * 25)


def test_a_step_that_overshoots_is_halved_and_the_cost_falls(caplog):
    """A step that would raise the cost is taken shorter: the cost falls at every step, and the end is still the mode."""
    arrays = strongly_nonlinear(0)
    with caplog.at_level("DEBUG", logger="fips.methods.gauss_newton"):
        post = fips.solve(arrays.problem(), "gauss_newton", **TIGHT)
    assert "overshot" in caplog.text
    cost = post.iterations["cost"].values
    assert np.all(np.diff(cost) <= 1e-12 * cost[:-1])
    assert_mode(post, arrays)


@pytest.mark.parametrize("method", ["gauss_newton", "variational"])
def test_a_slow_solve_warns_that_it_stopped_short_of_the_mode(caplog, method):
    """Steps that fall by a constant factor near 1 leave more to go than the last step: the estimate is further from the mode than the rule meant, and the solve says so (``"variational"``'s Gauss-Newton steps too)."""
    arrays = strongly_nonlinear(4)
    with caplog.at_level("WARNING", logger="fips.methods.gauss_newton"):
        post = fips.solve(arrays.problem(), method)
    assert "converged slowly" in caplog.text and "Lower tol" in caplog.text
    with pytest.raises(AssertionError):
        assert_mode(post, arrays, atol=1e-3)


# ---------------------------------------------------------------------------
# 4. The Taylor test
# ---------------------------------------------------------------------------


def test_the_taylor_test_passes_a_right_jacobian_and_fails_a_wrong_one():
    """A right Jacobian passes; a sign flipped, a term missing or a scale off by 1% fails."""
    arrays = Arrays.random(12, 6, 9)
    state, obs = arrays.spaces()
    H = Operator(arrays.H, obs, state)
    B = Operator(np.random.default_rng(0).normal(size=(9, 6)), obs, state)
    x = Vector(arrays.x_0, state)
    assert fips.taylortest(ExpModel(H), x)
    assert fips.taylortest(SumModel(H, B), x)
    assert fips.taylortest(LinearModel(H), x)  # exact: the remainder is roundoff
    assert not fips.taylortest(ExpModel(H, sign=-1.0), x)
    assert not fips.taylortest(SumModel(H, B, missing=True), x)
    assert not fips.taylortest(ExpModel(H, scale=1.01), x)
    # another direction, and the state on labels in another order
    dx = Vector(np.ones(6), state)
    assert fips.taylortest(ExpModel(H), x, dx=dx)
    assert not fips.taylortest(ExpModel(H, sign=-1.0), x, dx=dx)
    reversed_state = Space({"flux": state.select("flux")[::-1]})
    assert fips.taylortest(ExpModel(H), x.align(reversed_state))


def test_the_taylor_test_refuses_what_is_not_a_model():
    """An operator is checked with dottest; a state on other labels raises."""
    arrays = Arrays.random(12, 3, 4)
    state, obs = arrays.spaces()
    H = Operator(arrays.H, obs, state)
    with pytest.raises(TypeError, match="dottest"):
        fips.taylortest(H, Vector(arrays.x_0, state))
    other = Space({"flux": pd.Index(["x", "y", "z"], name="cell")})
    with pytest.raises(ValueError, match="same labels"):
        fips.taylortest(ExpModel(H), Vector(arrays.x_0, other))


def test_the_taylor_test_refuses_a_step_that_tests_nothing():
    """A ``dx`` of zeros, an infinite one, or one so small that the output does not move above roundoff, has a zero remainder at every step, which a Jacobian wrong by 2 passed: each is refused by name; the default ``dx`` fails it."""
    arrays = Arrays.random(12, 6, 9)
    state, obs = arrays.spaces()
    H = Operator(arrays.H, obs, state)
    x = Vector(arrays.x_0, state)
    wrong = ExpModel(H, scale=2.0)
    assert not fips.taylortest(wrong, x)
    for values in (np.zeros(6), np.r_[np.inf, np.ones(5)]):  # a Vector refuses NaN
        with pytest.raises(ValueError, match="dx must be finite and not zero"):
            fips.taylortest(wrong, x, dx=Vector(values, state))
    with pytest.raises(ValueError, match="barely changes along dx"):
        fips.taylortest(wrong, x, dx=Vector(np.full(6, 1e-16), state))
    # a little above roundoff at the largest step, the remainder is at roundoff
    # whatever the Jacobian: the probe's case, a step of 1e-12 on its model
    for scale in (1.0, 2.0):
        with pytest.raises(ValueError, match="barely changes along dx"):
            fips.taylortest(
                ExpModel(H, scale=scale), x, dx=Vector(np.full(6, 1e-13), state)
            )
    # a direction the observations do not see: nothing to test either
    blind = Operator(np.c_[arrays.H[:, :5], np.zeros(9)], obs, state)
    with pytest.raises(ValueError, match="barely changes along dx"):
        fips.taylortest(ExpModel(blind), x, dx=Vector(np.r_[np.zeros(5), 1.0], state))


# ---------------------------------------------------------------------------
# 5. Wrong variants of the method fail the tests above
# ---------------------------------------------------------------------------


def at_the_prior(monkeypatch):
    """The Jacobian always at the prior, the model at the last iterate (a chord method: its fixed point is not the mode)."""
    real = _Problem._linearized

    def wrong(self, values, modeled=None):
        linear = real(self, self.prior.values)
        J = linear.forward.data
        modeled = self._apply(values) if modeled is None else modeled
        offset = self._offset_values() + modeled - np.asarray(J @ values)
        return Problem(
            self.prior,
            self.prior_cov,
            self.obs,
            self.obs_cov,
            linear.forward,
            Vector(offset, self.obs.space),
        )

    monkeypatch.setattr(_Problem, "_linearized", wrong)


def without_minus_Jx(monkeypatch):
    """The linearized offset ``c + F(x)``, without ``- J x``."""
    real = _Problem._linearized

    def wrong(self, values, modeled=None):
        linear = real(self, values, modeled)
        J = linear.forward.data
        offset = linear.offset.values + np.asarray(J @ values)
        return Problem(
            self.prior,
            self.prior_cov,
            self.obs,
            self.obs_cov,
            linear.forward,
            Vector(offset, self.obs.space),
        )

    monkeypatch.setattr(_Problem, "_linearized", wrong)


def d2_in_the_prior(monkeypatch):
    """The step measured in the prior covariance, without the observations' term."""
    monkeypatch.setattr(
        gauss_newton,
        "_d2",
        lambda dy, J_step, S_0, solve_S_z, gamma: float(dy @ np.asarray(S_0 @ dy)),
    )


@pytest.mark.parametrize(
    "mutant, check",
    [
        (at_the_prior, "mode"),
        (without_minus_Jx, "mode"),
        (without_minus_Jx, "linear"),
        (d2_in_the_prior, "steps"),
    ],
)
def test_a_wrong_variant_fails(monkeypatch, mutant, check):
    """Each wrong variant of the method fails a check of the right one."""
    mutant(monkeypatch)
    arrays = Arrays.random(4, 6, 15)
    with pytest.raises((AssertionError, RuntimeError)):
        if check == "mode":
            assert_mode(fips.solve(arrays.problem(), "gauss_newton", **TIGHT), arrays)
        elif check == "linear":
            post = fips.solve(linear_problem(arrays, model=True), "gauss_newton")
            ref = fips.solve(linear_problem(arrays, model=False))
            np.testing.assert_allclose(
                post.estimate.values, ref.estimate.values, rtol=1e-9
            )
        else:
            post = fips.solve(arrays.problem(), "gauss_newton", tol=1e-10)
            _, d2 = arrays.steps(len(post.iterations))
            np.testing.assert_allclose(
                post.iterations["d2"].values[:3], d2[:3], rtol=1e-8
            )


# ---------------------------------------------------------------------------
# 6. Its own world
# ---------------------------------------------------------------------------


def coverage(
    post: fips.Posterior, trials: int, levels
) -> dict[float, tuple[float, float]]:
    """The fraction of trials whose interval at each level holds the truth, over the elements, and its Monte Carlo standard error."""
    table = post.trials(n=trials, rng=0)
    error = (table["estimate"] - table["truth"]).abs()
    out = {}
    for level in levels:
        inside = error <= ndtri(0.5 + level / 2) * table["posterior_std"]
        by_trial = inside.groupby(level="trial").mean()
        out[level] = (float(by_trial.mean()), float(by_trial.std() / np.sqrt(trials)))
    return out


def test_in_a_mildly_nonlinear_world_the_intervals_cover_as_claimed():
    """
    A truth drawn from the prior and data through the model: the intervals ``trials`` reads (the draws' standard deviation about the mode) cover near their level when the model is nearly linear over the prior's spread.

    With a prior standard deviation of 0.1 in ``x``, the slope of ``exp(x)``
    changes by about 20% over two standard deviations. Measured (seed 0, 150
    trials of 8 elements, 40 kept draws each after a burn-in of 10): coverage
    0.938 at 95% and 0.659 at 68%, with Monte Carlo standard errors of 0.007 and
    0.016 (0.954 and 0.680 with 150 draws and a burn-in of 30, at three times
    the time; the two fail a sampler without its Metropolis test or with the
    observation error 30% too small). Stronger
    worlds are in section 9 (the rank of the truth among the draws) and the
    guide.
    """
    arrays = Arrays.random(13, 8, 20, std=0.1)
    post = fips.solve(arrays.problem(), "gauss_newton", draws=40, burn_in=10)
    for level, (covered, error) in coverage(post, 150, (0.95, 0.68)).items():
        assert abs(covered - level) < 4 * error + 0.01, (level, covered, error)


# ---------------------------------------------------------------------------
# 7. Refusals and pickling
# ---------------------------------------------------------------------------


def test_the_analytic_and_bounded_methods_refuse_a_model():
    """Neither linearizes a model silently: each says which method and which member to use."""
    problem = Arrays.random(14, 4, 6).problem()
    with pytest.raises(TypeError, match=r'"gauss_newton".*problem\.linearized'):
        fips.solve(problem)
    with pytest.raises(TypeError, match=r"bounded method.*gauss_newton"):
        fips.solve(problem, "bounded", lower=0.0)


def test_the_posterior_refuses_what_its_method_cannot_give():
    """No other gamma without a solve, no closed-form recovery, no data worth; the mean is the draws'."""
    problem = Arrays.random(14, 4, 6).problem()
    post = fips.solve(problem, "gauss_newton")
    # in the draws' own row order, so the sums match the mean's to the last bit
    kept = np.ascontiguousarray(post.chains())
    np.testing.assert_array_equal(post.mean.values, kept.mean(axis=1))
    with pytest.raises(TypeError, match="another gamma"):
        post.with_gamma(2.0)
    with pytest.raises(TypeError, match="trials"):
        post.recovery()
    W = fips.aggregate.sum(problem.prior.space, by="cell")
    with pytest.raises(TypeError, match="data worth"):
        post.data_worth("obs_id", W=W)
    analytic = fips.solve(linear_problem(Arrays.random(14, 4, 6), model=False))
    with pytest.raises(TypeError, match=r"world.*model.*trials"):
        analytic.recovery(problem)


def test_a_solve_that_does_not_converge_raises():
    """Too few steps raise fips.ConvergenceError (a RuntimeError), naming the steps' d2 and what to try."""
    problem = Arrays.random(15, 6, 10).problem()
    with pytest.raises(
        fips.ConvergenceError, match=r"did not converge in 2 steps.*taylortest"
    ):
        fips.solve(problem, "gauss_newton", max_iterations=2)
    with pytest.raises(RuntimeError):  # what callers caught before still catches it
        fips.solve(problem, "gauss_newton", max_iterations=2)


def test_a_variational_solve_that_does_not_converge_raises():
    """The variational method's outer steps with a forward model raise fips.ConvergenceError at max_iterations too."""
    problem = Arrays.random(15, 6, 10).problem()
    with pytest.raises(fips.ConvergenceError, match=r"did not converge in 2 steps"):
        fips.solve(problem, "variational", max_iterations=2)


def test_a_wrong_jacobian_that_stalls_reports_the_d2_the_rule_compared():
    """A Jacobian twice too large: each whole step stays the same size while the steps taken shrink to roundoff (each shortened until the cost falls). The message reports the whole step's d2, which the rule compares, not the shortened one's, and points to the Jacobian."""
    arrays = Arrays.random(12, 6, 9)
    state, obs = arrays.spaces()
    problem = arrays.problem()
    wrong = Problem(
        problem.prior,
        problem.prior_cov,
        problem.obs,
        problem.obs_cov,
        ExpModel(Operator(arrays.H, obs, state), scale=2.0),
        offset=problem.offset,
    )
    with pytest.raises(fips.ConvergenceError) as raised:
        fips.solve(wrong, "gauss_newton", max_iterations=30)
    message = str(raised.value)
    whole = float(message.split("last whole step's d2 is ")[1].split(",")[0])
    assert whole > 6 * 1e-6  # above tol * n: it is what stopped the rule
    taken = message.split("as taken: ")[1].split(")")[0].split(", ")
    assert float(taken[-1]) < 1e-12 * whole  # the shortened steps, at roundoff
    assert "does not shrink while the steps taken do" in message
    assert "taylortest" in message
    with pytest.raises(
        fips.ConvergenceError, match=r"last whole step's d2 is .* above tol \* n"
    ):
        fips.solve(wrong, "variational", max_iterations=30)


@pytest.mark.parametrize(
    "options, match",
    [
        ({"max_iterations": 0}, "max_iterations"),
        ({"max_iterations": 2.5}, "max_iterations"),
        ({"max_iterations": True}, "max_iterations"),
        ({"tol": 0.0}, "tol"),
        ({"tol": np.inf}, "tol"),
        ({"tol": "a"}, "tol"),
        ({"gamma": -1.0}, "gamma"),
        ({"draws": 0}, "draws"),
        ({"draws": True}, "draws"),
        ({"draws": 1}, "draws must be an integer of at least 2"),
        ({"burn_in": -1}, "burn_in"),
        ({"seed": 1.5}, "seed"),
        ({"chains": 0}, "chains must be a positive integer"),
        ({"starts": 0}, "starts must be a positive integer"),
        ({"chains": 1.5}, "chains"),
        ({"draws": 7}, "at least 2 for each of the 4 chains"),
    ],
)
def test_the_options_are_checked(options, match):
    """Each option refuses a value it cannot use."""
    with pytest.raises(ValueError, match=match):
        GaussNewtonOptions(**options)


def test_a_problem_and_its_posterior_pickle():
    """With a model at the top level of a module, the problem and the posterior pickle and give the same answers."""
    arrays = Arrays.random(16, 5, 8)
    problem = arrays.problem()
    post = fips.solve(problem, "gauss_newton")
    again = pickle.loads(pickle.dumps(post))
    np.testing.assert_array_equal(again.estimate.values, post.estimate.values)
    np.testing.assert_array_equal(again.variances.values, post.variances.values)
    pd.testing.assert_frame_equal(again.iterations, post.iterations)
    assert not again._solution.mode.flags.writeable
    obs = Vector(arrays.z + 0.1, problem.obs.space)
    np.testing.assert_array_equal(
        again.with_data(obs).estimate.values, post.with_data(obs).estimate.values
    )
    loaded = pickle.loads(pickle.dumps(problem))
    np.testing.assert_array_equal(
        loaded.predict(loaded.prior).values, problem.predict(problem.prior).values
    )


def test_a_problem_whose_model_does_not_pickle_says_so():
    """A model class defined in a function does not pickle, and pickle names it."""

    class Local(ExpModel):
        pass

    arrays = Arrays.random(16, 3, 4)
    state, obs = arrays.spaces()
    problem = arrays.problem(model=Local)
    with pytest.raises((AttributeError, pickle.PicklingError), match="Local"):
        pickle.dumps(problem)
    assert state == problem.prior.space and obs == problem.obs.space


# ---------------------------------------------------------------------------
# 8. Draws of the posterior, against exact answers
# ---------------------------------------------------------------------------


def chain_estimates(post: fips.Posterior, statistic, chains: int, draws: int):
    """
    The mean over `chains` chains of `statistic` (of each chain's draws, ``n x draws``), and its Monte Carlo standard error.

    The error is the spread of the chains' values over the root of their
    number: it counts each chain's autocorrelation, whatever it is, where an
    estimate from one chain misses the rare long visits to a tail. Every
    chain starts where the burn-in ended, so the first 50 draws of each are
    left out, and the chains are independent.
    """
    values = np.array(
        [
            statistic(post.sample(draws + 50, rng=100 + k).to_numpy()[:, 50:])
            for k in range(chains)
        ]
    )
    return values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(chains)


def assert_within(estimate, error, exact, within: float = 4.5):
    """Assert that each estimate is within `within` of its Monte Carlo errors of the exact value."""
    estimate, error, exact = (
        np.atleast_1d(np.asarray(v, float)) for v in (estimate, error, exact)
    )
    assert np.all(np.abs(estimate - exact) < within * error), (estimate, exact, error)


def one_cell(kind: str) -> tuple[Problem, "callable"]:
    """One cell seen once, near zero and with a wide prior, so that the posterior of ``u`` is skewed: the problem and the transform as a NumPy function."""
    state = Space({"flux": pd.Index(["a"], name="cell")})
    obs = Space({"conc": pd.RangeIndex(1, name="obs_id")})
    H = Operator(np.ones((1, 1)), obs, state)
    if kind == "lognormal":
        model, std, z, noise = fips.LogNormalForward(H, 1.0), 1.5, 0.3, 0.1
        transform = np.exp
    else:
        model, std, z, noise = fips.SoftplusForward(H, scale=0.5), 1.0, 0.05, 0.05
        transform = lambda u: 0.5 * np.logaddexp(0.0, u / 0.5)  # noqa: E731
    problem = Problem(
        prior=Vector([0.0], state),
        prior_cov=Covariance(np.array([[std**2]]), state),
        obs=Vector([z], obs),
        obs_cov=Covariance(np.array([[noise**2]]), obs),
        forward=model,
    )
    return problem, transform


def grid_posterior(problem: Problem, transform, lower: float, upper: float):
    """The posterior of one element on a fine grid: its points and normalized weights (the trapezoidal rule on a smooth density is exact to roundoff here)."""
    u = np.linspace(lower, upper, 400_001)
    x_0 = problem.prior.values[0]
    s_0 = np.sqrt(problem.prior_cov.dense()[0, 0])
    z = problem.obs.values[0]
    s_z = np.sqrt(problem.obs_cov.dense()[0, 0])
    log_p = -0.5 * ((u - x_0) / s_0) ** 2 - 0.5 * ((z - transform(u)) / s_z) ** 2
    weights = np.exp(log_p - log_p.max())
    return u, weights / weights.sum()


@pytest.mark.parametrize("kind", ["lognormal", "softplus"])
def test_one_cell_draws_are_the_posterior(kind):
    """
    One skewed cell: the draws' mean, variance and 5% and 95% quantiles are those of the posterior on a fine grid, within their Monte Carlo errors.

    The Gaussian at the mode is off here by more than those errors: its mean
    (the mode) by 0.17 (lognormal) and 0.26 (softplus), and the lognormal's
    5% quantile by 0.4, where the posterior has the prior's long tail.
    """
    post = check_one_cell(kind, chains=16, draws=1000)
    # and the kept draws are the variances' and the covariance's
    kept = post.chains().to_numpy()
    np.testing.assert_allclose(
        post.variances.values, kept.var(axis=1, ddof=1), rtol=1e-12
    )


def check_one_cell(kind: str, chains: int, draws: int) -> fips.Posterior:
    """Assert that the draws of the one-cell posterior have its mean, variance and 5% and 95% quantiles, within their Monte Carlo errors; return the posterior."""
    problem, transform = one_cell(kind)
    post = fips.solve(problem, "gauss_newton")
    u, w = grid_posterior(problem, transform, -18.0, 18.0)
    mean = float(w @ u)
    variance = float(w @ (u - mean) ** 2)
    cdf = np.cumsum(w)
    q05, q95 = np.interp([0.05, 0.95], cdf, u)
    assert abs(post.estimate.values[0] - mean) > 0.15  # the mode is not the mean

    def statistic(draws):
        d = draws[0]
        return [d.mean(), d.var(), *np.quantile(d, [0.05, 0.95])]

    estimate, error = chain_estimates(post, statistic, chains=chains, draws=draws)
    assert_within(estimate, error, [mean, variance, q05, q95])
    return post


def two_cell_moments(problem: Problem) -> np.ndarray:
    """The posterior's total mean and standard deviation, and the correlation of the two cells' ``u``, on a fine grid (the trapezoidal rule, exact to roundoff on this smooth density)."""
    x_0 = problem.prior.values
    s_0 = np.sqrt(np.diag(problem.prior_cov.dense()))
    s_z = np.sqrt(problem.obs_cov.dense()[0, 0])
    grid = np.linspace(-8.0, 3.0, 1601)
    a, b = np.meshgrid(grid, grid, indexing="ij")
    total = np.exp(a) + np.exp(b)
    log_p = (
        -0.5 * ((a - x_0[0]) / s_0[0]) ** 2
        - 0.5 * ((b - x_0[1]) / s_0[1]) ** 2
        - 0.5 * ((problem.obs.values[0] - total) / s_z) ** 2
    )
    w = np.exp(log_p - log_p.max())
    w /= w.sum()
    mean = float((w * total).sum())
    std = math.sqrt(float((w * (total - mean) ** 2).sum()))
    ma, mb = float((w * a).sum()), float((w * b).sum())
    cov = float((w * (a - ma) * (b - mb)).sum())
    corr = cov / math.sqrt(
        float((w * (a - ma) ** 2).sum()) * float((w * (b - mb) ** 2).sum())
    )
    return np.array([mean, std, corr])


def two_cell_statistic(draws: np.ndarray) -> list[float]:
    """The draws' total mean and standard deviation, and the correlation of the two cells."""
    total = np.exp(draws).sum(axis=0)
    return [total.mean(), total.std(), np.corrcoef(draws)[0, 1]]


def test_two_cells_draws_give_the_observed_total():
    """
    The two cells of the guide: the draws' total has the posterior's mean and standard deviation, within their Monte Carlo errors; with a total observed less closely, the cells have the posterior's correlation too.

    Measured (2026-11-15, 12 chains of 400 draws): the total 2.000 +- 0.051
    against 1.998 +- 0.050 on the grid, where the Gaussian at the mode's draws
    give 2.6 +- 0.9. The total, which the data constrain, mixes in a few
    draws, and the cells along the curve in about 13; chains this short give
    their correlation as -0.80 to -0.82 against -0.79 (two runs on two
    processors), closer than their error says, so it is not tested here.
    Split at the Gaussian at the mode instead (before issue #203's fix), the
    cells mixed in 50 draws by Sokal's window, hundreds by batch means, and
    the correlation came out -0.92. With the total's error 0.5 the
    correlation is -0.59 +- 0.01 against -0.60.
    """
    problem = two_cells()
    post = fips.solve(problem, "gauss_newton", burn_in=300)
    gaussian = np.exp(
        post._solution.analytic.sample(4000, np.random.default_rng(0))
    ).sum(axis=0)
    exact = two_cell_moments(problem)
    assert gaussian.mean() > exact[0] + 0.4  # the Gaussian at the mode runs high
    estimate, error = chain_estimates(post, two_cell_statistic, chains=12, draws=400)
    assert_within(estimate[:2], error[:2], exact[:2])
    assert abs(estimate[0] - exact[0]) < 0.01 and abs(estimate[1] - exact[1]) < 0.01
    loose = two_cells(noise=0.5)
    post = fips.solve(loose, "gauss_newton")
    estimate, error = chain_estimates(post, two_cell_statistic, chains=12, draws=400)
    assert_within(estimate, error, two_cell_moments(loose))


def two_exp() -> Problem:
    """
    Issue #203's curve: ``F(x) = e^a + 2 e^b`` observed as 4 with error 0.15, each element's prior ``N(0, 1)``.

    The states that give 4 lie on a curve that bends over the prior's spread.
    Split at the Gaussian at the mode, the sampler's spread of ``b`` from
    20,000 draws was 28% to 40% low in three seeds of six, with no warning.
    """
    state = Space({"x": pd.Index(["a", "b"], name="element")})
    obs = Space({"z": pd.RangeIndex(1, name="obs_id")})
    return Problem(
        prior=Vector(np.zeros(2), state),
        prior_cov=Covariance(np.eye(2), state),
        obs=Vector([4.0], obs),
        obs_cov=Covariance(np.array([[0.15**2]]), obs),
        forward=ExpModel(Operator(np.array([[1.0, 2.0]]), obs, state)),
    )


def pair_moments(problem: Problem, weights) -> np.ndarray:
    """Each element's mean and standard deviation (rows), for one observation of ``weights @ exp(x)``, on a fine grid (the trapezoidal rule)."""
    x_0 = problem.prior.values
    s_0 = np.sqrt(np.diag(problem.prior_cov.dense()))
    s_z = math.sqrt(problem.obs_cov.dense()[0, 0])
    grid = np.linspace(-8.0, 4.0, 2401)
    a, b = np.meshgrid(grid, grid, indexing="ij")
    total = weights[0] * np.exp(a) + weights[1] * np.exp(b)
    log_p = (
        -0.5 * ((a - x_0[0]) / s_0[0]) ** 2
        - 0.5 * ((b - x_0[1]) / s_0[1]) ** 2
        - 0.5 * ((problem.obs.values[0] - total) / s_z) ** 2
    )
    w = np.exp(log_p - log_p.max())
    w /= w.sum()
    rows = []
    for values in (a, b):
        mean = float((w * values).sum())
        rows.append([mean, math.sqrt(float((w * (values - mean) ** 2).sum()))])
    return np.array(rows)


def test_the_sampler_is_split_at_the_gaussian_at_the_mode_only_where_that_is_the_posterior():
    """
    A linear model is split at the Gaussian at the mode (its remainder is flat), a curved posterior at the Gaussian of the same linearized problem at a thirtieth of gamma: wider than the Gaussian at the mode in every direction, and no wider than the prior.

    Measured (2026-11-15), the remainder's standard deviation over 16 draws
    of the Gaussian at the mode: 1e-14 for a linear model of 50 or 400
    elements, 0.01 to 83 for #223's four cases, 6 to 30,000 for plan 010's
    23 settings of 100 to 900 elements.
    """
    arrays = Arrays.random(1, 3, 5)
    linear = fips.solve(linear_problem(arrays, model=True), "gauss_newton")
    sampler = linear._solution._sampler()
    assert sampler.split is sampler.analytic and sampler.split_gamma == sampler.gamma
    for problem in (two_cells(), two_exp()):
        sampler = fips.solve(problem, "gauss_newton")._solution._sampler()
        assert sampler.split_gamma == pytest.approx(gauss_newton._WIDER * sampler.gamma)
        eye = np.eye(len(sampler.mode))
        wide, narrow = sampler.split._cov_times(eye), sampler.analytic._cov_times(eye)
        assert np.linalg.eigvalsh(wide - narrow).min() > -1e-12
        assert np.linalg.eigvalsh(problem.prior_cov.dense() - wide).min() > -1e-12


def test_the_refitted_gaussian_is_exact_algebra_on_the_split():
    """
    On a curve, a refit from draws widens the sampler's Gaussian, ``S'' = S' + U U^T`` with ``U = S' B``, in directions where the draws spread more than ``_WIDENS`` times ``S'``: the remainder rises by ``dx^T (S'^-1 - S''^-1) dx / 2``, its gradient by that matrix times ``dx``, a kick is ``S''`` times the gradient, and the velocities have the covariance ``S''``, each checked against dense inverses.
    """
    solution = fips.solve(two_cells(), "gauss_newton", draws=400, burn_in=100)._solution
    kept = solution.kept()
    sampler, before = gauss_newton._Sampler(solution), gauss_newton._Sampler(solution)
    sampler.refit([[sampler.point(x) for x in kept[:, ::4].T]])
    assert sampler.widths.size >= 1
    assert np.all(sampler.widths > gauss_newton._WIDENS)
    assert before.widths.size == 0
    eye = np.eye(len(sampler.mode))
    S = sampler.split._cov_times(eye)
    S2 = S + sampler.U @ sampler.U.T
    np.testing.assert_allclose(sampler.U, S @ sampler.B, atol=1e-12)
    difference = np.linalg.inv(S) - np.linalg.inv(S2)
    rng = np.random.default_rng(3)
    for _ in range(5):
        x = sampler.mode + 0.3 * rng.standard_normal(len(sampler.mode))
        dx = x - sampler.mode
        here, there = sampler.point(x), before.point(x)
        assert pytest.approx(0.5 * dx @ difference @ dx, rel=1e-9) == here.R - there.R
        np.testing.assert_allclose(here.rho - there.rho, difference @ dx, rtol=1e-9)
        np.testing.assert_allclose(here.S_rho, S2 @ here.rho, rtol=1e-9, atol=1e-12)
    velocities = np.column_stack(
        [v for v, _, _ in sampler.moves(40_000, np.random.default_rng(4))]
    )
    np.testing.assert_allclose(np.cov(velocities), S2, rtol=0.03, atol=0.03 * S2.max())


def test_the_draws_are_made_again_refitted_only_where_the_chains_disagree(
    monkeypatch,
):
    """
    Where the kept draws' chains agree (or the model is linear), they are the draws of the first pass, and the sampler is not refitted; where they disagree, the sampler's Gaussian is refitted from them, every chain is tuned again from its last draw, and the kept draws are new; either way a solve is reproducible from its seed.
    """
    arrays = Arrays.random(1, 3, 5)
    linear = fips.solve(linear_problem(arrays, model=True), "gauss_newton")._solution
    linear.kept()
    assert not linear._sampler().bends
    assert linear._sampler().widths.size == 0

    def solved(disagree):
        monkeypatch.setattr(
            gauss_newton.GaussNewton, "_disagree", lambda self, kept: disagree
        )
        solution = fips.solve(
            two_cells(), "gauss_newton", draws=400, burn_in=100
        )._solution
        return solution, solution.kept()

    first, agreed = solved(False)
    again, redrawn = solved(True)
    assert first._sampler().widths.size == 0
    assert again._sampler().widths.size >= 1
    assert not np.array_equal(agreed, redrawn)
    burned_in = [tuning.point.x for tuning in first._tunings()]
    ends = np.cumsum(first.lengths())
    for tuning, before, end in zip(again._tunings(), burned_in, ends, strict=True):
        assert not np.array_equal(tuning.point.x, before)
        assert not np.array_equal(tuning.point.x, agreed[:, end - 1])
    np.testing.assert_array_equal(solved(True)[1], redrawn)
    monkeypatch.undo()
    solution = fips.solve(two_cells(), "gauss_newton", draws=400, burn_in=100)._solution
    disagreed = gauss_newton.GaussNewton._disagree(solution, agreed)
    np.testing.assert_array_equal(solution.kept(), redrawn if disagreed else agreed)


def test_a_widening_carried_to_another_split_keeps_the_woodbury_exact():
    """A refit's directions carried to a trial's own split (``widen_like``) keep ``U = S' B`` and ``B^T S' B = diag(widths) - I`` for that split, so its remainder, kicks and velocities stay one Gaussian; the directions span the same space."""
    post = fips.solve(two_cells(), "gauss_newton", draws=400, burn_in=100)
    solution = post._solution
    parent = gauss_newton._Sampler(solution)
    parent.refit([[parent.point(x) for x in solution.kept()[:, ::4].T]])
    assert parent.widths.size >= 1
    other = post.with_data(fips.Vector([2.4], post.problem.obs.space))._solution
    trial = gauss_newton._Sampler(other)
    trial.widen_like(parent)
    S = trial.split._cov_times(np.eye(len(trial.mode)))
    np.testing.assert_allclose(trial.U, S @ trial.B, atol=1e-12)
    np.testing.assert_allclose(
        trial.B.T @ S @ trial.B, np.diag(trial.widths - 1.0), atol=1e-10
    )
    both = np.column_stack([trial.B, parent.B])
    assert np.linalg.matrix_rank(both) == parent.widths.size


def test_a_trials_sample_makes_its_kept_draws_first(monkeypatch):
    """A trial's ``sample`` with a seed gives the same draws before and after its kept draws are made, also where its warm chains disagree and its kept draws retune (#468)."""
    monkeypatch.setattr(gauss_newton.GaussNewton, "_disagree", lambda self, kept: False)
    post = fips.solve(two_cells(), "gauss_newton", draws=400, burn_in=100)
    _ = post.variances  # the parent's kept draws, which the trial's start from
    answers = iter([True])  # the trial's warm chains disagree, then its own agree
    monkeypatch.setattr(
        gauss_newton.GaussNewton, "_disagree", lambda self, kept: next(answers, False)
    )
    trial = post.with_data(fips.Vector([2.4], post.problem.obs.space))
    before = trial.sample(8, rng=0).to_numpy()
    _ = trial.variances
    np.testing.assert_array_equal(before, trial.sample(8, rng=0).to_numpy())


def test_a_trial_draws_from_its_parent_and_from_its_own_starts_where_they_differ(
    monkeypatch,
):
    """
    A trial (``with_data``) keeps its parent and draws from where the parent's chains ended, reproducibly and pickled too; where its chains disagree, or its posterior bends and its parent's does not (or the reverse), it draws as a solve does, from its own starts.
    """
    # the chains agree (on this curve, whether they do varies with the platform's roundoff)
    monkeypatch.setattr(gauss_newton.GaussNewton, "_disagree", lambda self, kept: False)
    post = fips.solve(two_cells(), "gauss_newton", draws=400, burn_in=100)
    trial = post.with_data(fips.Vector([2.4], post.problem.obs.space))
    warm = trial._solution
    assert warm.parent is post._solution
    own = dataclasses.replace(warm, parent=None)  # a solve of the same data
    assert warm._warm() is not None and own._warm() is None
    np.testing.assert_array_equal(dataclasses.replace(warm).kept(), warm.kept())
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(trial)).variances.values, trial.variances.values
    )
    assert not np.array_equal(warm.kept(), own.kept())
    flipped = dataclasses.replace(warm)
    flipped._sampler().bends = not flipped._sampler().bends
    assert flipped._warm() is None
    answers = iter([True])  # the warm chains disagree, then the solve's agree
    monkeypatch.setattr(
        gauss_newton.GaussNewton, "_disagree", lambda self, kept: next(answers, False)
    )
    np.testing.assert_array_equal(
        dataclasses.replace(warm).kept(), dataclasses.replace(own).kept()
    )


def test_a_trial_of_a_trial_draws_from_the_first_solve_so_a_loop_keeps_two_posteriors():
    """#467: ``post = post.with_data(...)`` in a loop keeps the first solve as every trial's parent, not the one before, so memory and pickles do not grow with the steps."""
    post = fips.solve(two_cells(), "gauss_newton", draws=400, burn_in=100)
    space = post.problem.obs.space
    first = post._solution
    sizes = []
    for z in (2.4, 2.5, 2.6):
        post = post.with_data(fips.Vector([z], space))
        _ = post.variances  # draws the kept sample, which a pickle holds
        assert post._solution.parent is first
        sizes.append(len(pickle.dumps(post)))
    assert sizes[2] < 1.05 * sizes[1]


@pytest.mark.slow
@pytest.mark.parametrize("name", ["two_exp", "two_cells"])
def test_on_a_closely_pinned_curve_each_elements_spread_is_the_grids(name):
    """
    Issue #203: on a curve pinned closely, a default solve of 20,000 draws gives each element's standard deviation within 10% of the grid's and its mean within a tenth of a standard deviation, in each of two seeds.

    Split at the Gaussian at the mode, as before, the spread of ``b`` was 28%
    to 40% low in three seeds of six of :func:`two_exp`, with no warning, and
    a cell's 14% to 47% off on :func:`two_cells`: the paths' velocities were
    smallest across the curve, where a far end of it lies. Measured with the
    wider split (2026-11-15, 6 seeds of each): within 7% and 0.06.
    """
    if name == "two_exp":
        problem, weights = two_exp(), [1.0, 2.0]
    else:
        problem, weights = two_cells(), [1.0, 1.0]
    exact = pair_moments(problem, weights)
    for seed in (0, 1):
        post = fips.solve(problem, "gauss_newton", draws=20_000, seed=seed)
        std = np.sqrt(post.variances.values)
        np.testing.assert_allclose(std, exact[:, 1], rtol=0.10)
        assert np.all(np.abs(post.mean.values - exact[:, 0]) < 0.1 * exact[:, 1])


@pytest.mark.slow
def test_two_cells_draws_give_the_observed_total_many_draws():
    """The two-cell test with chains of ten times the draws (the closely observed total, and the loosely observed cells' correlation)."""
    problem = two_cells()
    post = fips.solve(problem, "gauss_newton", burn_in=300)
    estimate, error = chain_estimates(post, two_cell_statistic, chains=12, draws=4000)
    assert_within(estimate[:2], error[:2], two_cell_moments(problem)[:2])
    loose = two_cells(noise=0.5)
    post = fips.solve(loose, "gauss_newton")
    estimate, error = chain_estimates(post, two_cell_statistic, chains=12, draws=4000)
    assert_within(estimate, error, two_cell_moments(loose))


@pytest.mark.usefixtures("analytic_form")
@pytest.mark.parametrize("n, m", SIZES)
def test_a_linear_model_draws_the_analytic_posterior(n, m):
    """
    A linear map written as a model: the draws have the analytic mean and covariance, and each is a quarter period of the Gaussian, accepted.

    The posterior is the Gaussian at the mode, so the remainder of the cost
    has no gradient, the burn-in tunes the step to one quarter period, every
    path is accepted, and the draws are exact and independent: the sampler
    costs one gradient a draw. So each mean and covariance is held to the
    error of independent draws.
    """
    arrays = Arrays.random(1, n, m)
    post = fips.solve(linear_problem(arrays, model=True), "gauss_newton")
    ref = fips.solve(linear_problem(arrays, model=False))
    sampler = post._solution._sampler()
    assert sampler.split is sampler.analytic  # split at the Gaussian at the mode
    for tuning in post._solution._tunings():
        assert tuning.step == pytest.approx(gauss_newton._QUARTER)
        assert tuning.acceptance > 1 - 1e-9
    N = 4000
    draws = post.sample(N, rng=0).to_numpy()
    assert _autocorrelation_times(draws).max() < 1.3
    mean, S = ref.estimate.values, ref.cov().dense()
    variance = np.diag(S)
    assert_within(draws.mean(axis=1), np.sqrt(variance / N), mean)
    centered = draws - mean[:, None]
    i, j = np.triu_indices(n)
    products = (centered[i] * centered[j]).mean(axis=1)
    error = np.sqrt((variance[i] * variance[j] + S[i, j] ** 2) / N)
    assert_within(products, error, S[i, j])


# ---------------------------------------------------------------------------
# 9. Its own world: the truth's rank among the draws
# ---------------------------------------------------------------------------


def _calibration(
    trials: int, draws: int, seed: int, burn_in: int = 50
) -> tuple[np.ndarray, float]:
    """
    Return, in the method's own world, the p-value of the uniformity of the truth's rank among the draws, for each quantity, and the coverage of the 90% intervals.

    A truth drawn from the prior of ``u`` (log standard deviation 0.5), data
    through ``F(x) = H exp(x)``. The quantities are each element, the total of
    ``exp(x)`` and the difference of the first two. The rank of the truth
    among a trial's draws (the fraction below it) is uniform over trials when
    the draws are of the posterior (simulation-based calibration, Talts et al.
    2018); its histogram in tenths is tested with a chi-squared test of 9
    degrees of freedom.
    """
    rng = np.random.default_rng(seed)
    n, m = 5, 4
    state = Space({"flux": pd.RangeIndex(n, name="cell")})
    obs = Space({"conc": pd.RangeIndex(m, name="obs_id")})
    x_0 = np.array([0.1, -0.3, 0.2, 0.0, -0.1])
    std = np.array([0.5, 0.4, 0.6, 0.5, 0.45])
    H = np.random.default_rng(99).uniform(0.0, 1.0, (m, n))
    problem = Problem(
        prior=Vector(x_0, state),
        prior_cov=Covariance.diagonal(std**2, state),
        obs=Vector(np.zeros(m), obs),
        obs_cov=Covariance.diagonal(np.full(m, 0.2**2), obs),
        forward=ExpModel(Operator(H, obs, state)),
    )
    post = fips.solve(problem, "gauss_newton", draws=draws, burn_in=burn_in)
    ranks = np.empty((trials, n + 2))
    for k in range(trials):
        truth, z = problem.simulate(rng=rng)
        kept = post.with_data(z).chains().to_numpy()
        flux, true = np.exp(kept), np.exp(truth.values)
        quantities = np.vstack([kept, flux.sum(axis=0), flux[0] - flux[1]])
        values = np.concatenate([truth.values, [true.sum(), true[0] - true[1]]])
        ranks[k] = (quantities < values[:, None]).mean(axis=1)
    return rank_summary(ranks)


def test_draws_are_calibrated_in_their_own_world():
    """
    In the world the posterior assumes, the truth is a draw like the others: its rank among the draws is uniform, for each element, the total flux and a difference.

    Measured (seed 0, 80 trials of 100 kept draws, a burn-in of 20): the
    smallest p-value of the seven 0.11, and the 90% intervals' coverage 0.87. The
    draws stay at 100 because the ranks fall in tenths exactly then; a burn-in of 20 only
    tunes the step, and the test still fails for a prior term left out of the
    sampler or for its observation error 30% too small, as it did with 50.
    """
    p_values, coverage = _calibration(trials=80, draws=100, seed=0, burn_in=20)
    assert p_values.min() > 1e-4, p_values
    assert abs(coverage - 0.9) < 0.06, coverage


@pytest.mark.slow
def test_draws_are_calibrated_in_their_own_world_many_trials():
    """The calibration test with 600 trials of 1000 draws."""
    p_values, coverage = _calibration(trials=600, draws=1000, seed=1)
    assert p_values.min() > 1e-4, p_values
    assert abs(coverage - 0.9) < 0.02, coverage


# ---------------------------------------------------------------------------
# 10. Wrong variants of the sampler fail the tests above
# ---------------------------------------------------------------------------


def without_the_metropolis_test(self, here, v, test, h, steps):
    """Every path accepted: the splitting's error is kept, and the draws are not of the posterior."""
    try:
        with np.errstate(over="raise", invalid="raise"):
            end, change = self.travel(here, v, h, steps)
    except gauss_newton._FAILED:
        return here, 0.0, math.inf
    return end, 1.0, change


def velocities_from_the_prior(self, count, rng):
    """Velocities drawn from the prior, ``N(0, S_0)``, while the energy counts them as ``N(0, S')``, the sampler's own Gaussian."""
    root = self.problem.prior_cov.data._root
    done = 0
    while done < count:
        block = min(gauss_newton._BLOCK, count - done)
        V = np.asarray(root @ rng.standard_normal((root.shape[1], block)))
        tests = rng.random(block)
        jitters = rng.uniform(1 - gauss_newton._JITTER, 1 + gauss_newton._JITTER, block)
        for j in range(block):
            yield V[:, j], float(tests[j]), float(jitters[j])
        done += block


@pytest.mark.parametrize(
    "name, wrong, chains",
    [
        ("move", without_the_metropolis_test, 16),
        ("moves", velocities_from_the_prior, 4),
    ],
)
def test_a_wrong_sampler_fails(monkeypatch, name, wrong, chains):
    """
    Each wrong variant of the sampler draws another distribution, and the one-cell check against the grid fails (with a quarter of its chains for the second, which fails by far more).

    Measured (2026-11-15) with 8 chains of 1500 draws, in Monte Carlo
    errors: without the Metropolis test, the lognormal cell's 5% quantile off
    by -8.7 and its 95% by +46 (the softplus cell's 95% by +3.3); with
    velocities from the prior, the mean by -12 and the 5% quantile by -14.
    """
    monkeypatch.setattr(gauss_newton._Sampler, name, wrong)
    with pytest.raises(AssertionError):
        check_one_cell("lognormal", chains=chains, draws=1000)


def test_a_wrong_jacobian_leaves_the_draws_exact_but_slow_and_warns(
    monkeypatch, caplog
):
    """
    A Jacobian off by a factor steers the paths wrong, which the Metropolis test corrects: the draws stay exact, and the tuned step falls until a draw takes hundreds of steps, which the solve warns of.

    Measured (2026-11-15) on the one-cell lognormal problem: with the
    Jacobian's transpose twice too large, a step of 0.0016 (997 steps a draw,
    against 10 with the right one); 1.5 times too large, 125 steps. The step
    and the warning come from the burn-in, so only eight draws are kept: at a
    thousand steps each, the default 2,000 took a minute.
    """
    problem, _ = one_cell("lognormal")
    model = problem.forward
    real = type(model)._gradient

    def wrong(self, x, v):
        return 2.0 * real(self, x, v)

    monkeypatch.setattr(type(model), "_gradient", wrong)
    with caplog.at_level("WARNING", logger="fips.methods.gauss_newton"):
        post = fips.solve(problem, "gauss_newton", burn_in=100, draws=8)
        steps = max(gauss_newton._steps(t.step) for t in post._solution._tunings())
    assert steps >= gauss_newton._MANY_STEPS
    assert "steps a draw" in caplog.text and "taylortest" in caplog.text


# ---------------------------------------------------------------------------
# 11. Reproducible draws
# ---------------------------------------------------------------------------


def test_the_draws_are_reproducible_and_the_variances_are_theirs():
    """A seed gives the same draws, in a new solve and after a pickle; another seed others; the variances and covariances are the kept draws', ``sample(draws, rng=seed)``."""
    arrays = Arrays.random(17, 5, 8)
    problem = arrays.problem()
    post = fips.solve(problem, "gauss_newton", draws=300, burn_in=50, seed=7)
    draws = post.sample(300, rng=7).to_numpy()
    np.testing.assert_allclose(
        post.variances.values, draws.var(axis=1, ddof=1), rtol=1e-12
    )
    np.testing.assert_allclose(
        post.cov().dense(), np.cov(draws), rtol=1e-12, atol=1e-15
    )
    W = Operator(
        np.ones((1, 5)),
        Space({"total": pd.Index(["all"], name="part")}),
        problem.prior.space,
    )
    np.testing.assert_allclose(
        post.cov(W).dense(),
        np.atleast_2d(np.var(draws.sum(axis=0), ddof=1)),
        rtol=1e-12,
    )
    again = fips.solve(problem, "gauss_newton", draws=300, burn_in=50, seed=7)
    np.testing.assert_array_equal(again.variances.values, post.variances.values)
    state = post._solution.__getstate__()
    assert not {"_sampler_", "_tuning_", "_draws"} & set(state)
    back = pickle.loads(pickle.dumps(post))
    np.testing.assert_array_equal(back.variances.values, post.variances.values)
    np.testing.assert_array_equal(
        back.sample(50, rng=3).to_numpy(), post.sample(50, rng=3).to_numpy()
    )
    other = fips.solve(problem, "gauss_newton", draws=300, burn_in=50, seed=8)
    assert not np.array_equal(other.variances.values, post.variances.values)


def test_with_data_draws_the_posterior_of_the_new_data():
    """The posterior of other observations, drawn from its parent's sampler, draws around its own mode, as a fresh solve of them does, within their Monte Carlo errors."""
    arrays = Arrays.random(18, 5, 8)
    problem = arrays.problem()
    post = fips.solve(problem, "gauss_newton", draws=1000, burn_in=100)
    other = dataclasses.replace(
        arrays, z=arrays.z + np.random.default_rng(2).normal(0.0, 0.2, 8)
    )
    again = post.with_data(Vector(other.z, problem.obs.space))
    # its own seed: the same one would draw the same velocities, and hide a difference
    fresh = fips.solve(other.problem(), "gauss_newton", draws=1000, burn_in=100, seed=1)
    a, b = again.chains().to_numpy(), fresh.chains().to_numpy()
    # each chain's errors, with its own autocorrelation time
    tau_a, tau_b = (_autocorrelation_times(d) for d in (a, b))
    se = np.sqrt((a.var(axis=1) * tau_a + b.var(axis=1) * tau_b) / 1000)
    assert np.all(np.abs(a.mean(axis=1) - b.mean(axis=1)) < 4.5 * se)
    se_log = np.sqrt(2 * (tau_a + tau_b) / 1000)
    assert np.all(np.abs(np.log(a.var(axis=1) / b.var(axis=1))) < 4.5 * se_log)
    assert not np.array_equal(a.mean(axis=1), post.chains().to_numpy().mean(axis=1))


# ---------------------------------------------------------------------------
# 12. Chains
# ---------------------------------------------------------------------------


def test_split_rhat_finds_a_chain_that_is_shifted_or_narrower():
    """
    Chains of one distribution have a split R-hat near 1, whatever their lengths; a chain shifted by a standard deviation, or with a third of the others' spread and their mean (a chain held out of the tails), has one far above 1.05; a row that never moves has 1.

    The narrower chain is what a chain that never enters a tail looks like: the
    location's R-hat barely moves, and the folded one (of the distance from
    the median) finds it.
    """
    rng = np.random.default_rng(0)
    lengths = (501, 500, 500, 499)
    same = rng.standard_normal((3, sum(lengths)))
    assert _split_rhat(same, lengths).max() < 1.02
    shifted, narrow = same.copy(), same.copy()
    shifted[0, :501] += 1.0
    narrow[1, :501] /= 3.0
    rhat = _split_rhat(np.vstack([shifted[:1], narrow[1:2]]), lengths)
    assert rhat.min() > 1.1
    still = np.ones((1, sum(lengths)))
    assert _split_rhat(still, lengths)[0] == 1.0


def test_a_few_unmixed_elements_of_many_are_logged_and_a_share_of_them_warns(caplog):
    """
    Of 100 elements, chains that disagree on 4 are logged at INFO and on 5 (5%) warn; of 20 or fewer, one warns.

    At 400 elements a few mix slowly at the default draws in nearly every
    solve while totals of them are right (2026-11-12), so a warning of each
    would come with every solve.
    """
    rng = np.random.default_rng(2)
    lengths = (500, 500, 500, 500)
    logger = logging.getLogger("fips.test.unmixed")

    def check(n, shifted):
        draws = rng.standard_normal((n, 2000))
        draws[:shifted, :500] += 1.0
        caplog.clear()
        with caplog.at_level("INFO", logger="fips.test.unmixed"):
            _warn_if_unmixed(draws, lengths, logger, "why")
        return {r.levelname for r in caplog.records if "disagree" in r.getMessage()}

    assert check(100, 4) == {"INFO"}
    assert "4 of the 100 state elements" in caplog.text
    assert check(100, 5) == {"WARNING"}
    assert check(20, 1) == {"WARNING"}
    assert check(100, 0) == set()


def aggregate_warnings(draws, lengths, caplog) -> list[str]:
    """The messages `_warn_if_aggregates_unmixed` logs at WARNING for the chains' `draws` of an aggregation's rows."""
    logger = logging.getLogger("fips.test.aggregates")
    caplog.clear()
    with caplog.at_level("INFO", logger="fips.test.aggregates"):
        _warn_if_aggregates_unmixed(draws, lengths, logger, "why")
    assert all(r.levelname == "WARNING" for r in caplog.records)
    return [r.getMessage() for r in caplog.records]


def test_an_aggregate_warns_above_a_split_rhat_of_1_1_which_one_shifted_chain_gives_exactly(
    caplog,
):
    r"""
    One chain of four shifted by :math:`s` standard deviations has a split R-hat of :math:`\sqrt{1 + 3 s^2 / 14}` (two of the eight halves' means at :math:`s`, six at 0); at :math:`s = 0.7` that is 1.051, above the elements' 1.05 and silent for an aggregate, and at 1.5 it is 1.217 and warns, naming the row and the chains' standard deviations.
    """
    rng = np.random.default_rng(3)
    lengths = (5000,) * 4

    def shifted(s):
        draws = rng.standard_normal((1, 20000))
        draws[0, :5000] += s
        return draws

    for s in (0.7, 1.5):
        rhat = _split_rhat(shifted(s), lengths)[0]
        assert rhat == pytest.approx(math.sqrt(1 + 3 * s**2 / 14), rel=0.01)
    assert aggregate_warnings(shifted(0.7), lengths, caplog) == []
    (message,) = aggregate_warnings(shifted(1.5), lengths, caplog)
    assert "disagree on 1 of the 1 aggregates read (row 0 of" in message
    assert "above 1.10, the worst (row 0) 1.2" in message
    assert message.endswith("why")
    assert aggregate_warnings(shifted(1.5), (20000,), caplog) == []  # one chain


def test_chains_can_agree_on_every_element_and_not_on_their_total_and_the_reverse(
    caplog,
):
    """
    An aggregate depends on how the elements vary together: 100 elements each shifted by 0.15 of a standard deviation in one chain agree (no element above 1.05) while their total, shifted by 1.5 of its own, has a split R-hat of 1.217 and warns; two elements shifted together by 2 disagree, and so does their sum, while their difference agrees and is not named.

    A check that read the elements the aggregate uses (the wrong variant
    here: the largest split R-hat among the elements with a weight) gets
    both wrong: silent on the total, loud on the difference.
    """
    rng = np.random.default_rng(4)
    lengths = (500,) * 4

    def by_elements(draws, W):
        """Whether each row of `W` is flagged from its elements' own split R-hat: the wrong variant."""
        rhat = _split_rhat(draws, lengths)
        return [bool(rhat[row != 0].max() > 1.1) for row in W]

    many = rng.standard_normal((100, 2000))
    many[:, :500] += 0.15
    total = np.ones((1, 100))
    assert _split_rhat(many, lengths).max() < 1.05
    assert _split_rhat(total @ many, lengths)[0] == pytest.approx(1.217, rel=0.03)
    (message,) = aggregate_warnings(total @ many, lengths, caplog)
    assert "disagree on 1 of the 1 aggregates read (row 0 of" in message
    assert by_elements(many, total) == [False]

    two = rng.standard_normal((2, 2000))
    two[:, :500] += 2.0
    W = np.array([[1.0, -1.0], [1.0, 1.0]])
    assert _split_rhat(two, lengths).min() > 1.1
    rhat = _split_rhat(W @ two, lengths)
    assert rhat[0] < 1.02 < 1.1 < rhat[1]
    (message,) = aggregate_warnings(W @ two, lengths, caplog)
    assert "disagree on 1 of the 2 aggregates read (row 1 of" in message
    assert by_elements(two, W) == [True, True]


def test_an_aggregation_of_many_rows_warns_of_any_one_and_names_the_first_eight(caplog):
    """Any one row of 100 whose chains disagree warns (each is an aggregate the caller asked for; no share of the rows as for the elements), and of 12 that disagree the first 8 are named and the rest counted."""
    rng = np.random.default_rng(5)
    lengths = (500,) * 4
    draws = rng.standard_normal((100, 2000))
    assert aggregate_warnings(draws, lengths, caplog) == []
    draws[41, :500] += 2.0
    (message,) = aggregate_warnings(draws, lengths, caplog)
    assert "disagree on 1 of the 100 aggregates read (row 41 of" in message
    draws[50:61, :500] += 2.0
    (message,) = aggregate_warnings(draws, lengths, caplog)
    assert "disagree on 12 of the 100 aggregates read" in message
    assert "(rows 41, 50, 51, 52, 53, 54, 55, 56 and 4 more of" in message


def test_reading_an_aggregate_warns_when_its_chains_disagree_and_runs_no_model(
    caplog, monkeypatch
):
    """
    The guide's two cells with their total pinned to 2.5%: reading the covariance or the uncertainty of the cells' difference and sum warns that the chains disagree on both (a FipsWarning, and a log line), at no run of the model past those of the draws; the full covariance, with no aggregation, does not; with the total observed loosely, or with one chain, nothing is said.

    The sampler is split at the Gaussian at the mode here (``_WIDER`` 1, the
    split before issue #203's fix), and its draws are not made again where
    the chains disagree, so its chains disagree on these cells: the warning
    is for a sampler that has not reached part of the posterior, which the
    wider split and the second pass make rarer. Measured (2026-11-15) over 4
    seeds at these draws, so split: the aggregates' split R-hat 1.2 to 4.9
    pinned, against the warning's 1.1, and at most 1.04 with the total
    observed loosely (error 0.5); with the wider split, 1.04 to 1.28 pinned;
    split at the Gaussian at the mode with the second pass (2026-11-17), 1.02
    to 1.37, drawn again in 4 seeds of 4.
    """
    monkeypatch.setattr(gauss_newton, "_WIDER", 1.0)
    monkeypatch.setattr(gauss_newton.GaussNewton, "_disagree", lambda self, kept: False)
    problem = two_cells()
    rows = Space({"cells": pd.Index(["a - b", "a + b"], name="aggregate")})
    W = Operator(np.array([[1.0, -1.0], [1.0, 1.0]]), rows, problem.prior.space)
    calls = []
    point = gauss_newton._Sampler.point
    monkeypatch.setattr(
        gauss_newton._Sampler,
        "point",
        lambda self, x: (calls.append(1), point(self, x))[1],
    )
    post = fips.solve(problem, "gauss_newton", draws=400, burn_in=100)
    with caplog.at_level("WARNING", logger="fips.methods.gauss_newton"):
        post.cov()
        assert "aggregates read" not in caplog.text
        made = len(calls)
        with pytest.warns(fips.FipsWarning, match="disagree on 2 of the 2 aggregates"):
            post.cov(W)
        assert "disagree on 2 of the 2 aggregates read (rows 0, 1 of" in caplog.text
        assert "raise draws=" in caplog.text
        caplog.clear()
        with pytest.warns(fips.FipsWarning, match="aggregates read"):
            post.uncertainty(W)
        assert caplog.text.count("aggregates read") == 1
        assert len(calls) == made
        caplog.clear()
        loose = fips.solve(two_cells(0.5), "gauss_newton", draws=400, burn_in=100)
        loose.uncertainty(W)
        one = fips.solve(problem, "gauss_newton", draws=400, burn_in=100, chains=1)
        one.uncertainty(W)
    assert "disagree" not in caplog.text


def test_std_errors_of_chains_count_each_chains_own_autocorrelation():
    """Independent draws cut into chains have the error of independent draws, ``1/sqrt(2N)``; an AR(1) chain cut in four has its own autocorrelation, counted in each part, not the jumps between them."""
    rng = np.random.default_rng(1)
    N, lengths = 2000, (500, 500, 500, 500)
    error, _ = _std_errors(rng.standard_normal((200, N)), lengths=lengths)
    assert np.median(error) == pytest.approx(1 / math.sqrt(2 * N), rel=0.1)
    rho = 0.8
    ar = np.empty((200, N))
    for part in range(4):
        start = part * 500
        ar[:, start] = rng.standard_normal(200)
        for j in range(start + 1, start + 500):
            ar[:, j] = rho * ar[:, j - 1] + math.sqrt(1 - rho**2) * rng.standard_normal(
                200
            )
    _, tau = _std_errors(ar, lengths=lengths)
    assert np.median(tau) == pytest.approx((1 + rho**2) / (1 - rho**2), rel=0.2)


def test_the_chains_disagree_on_a_closely_pinned_curve_and_the_solve_warns(
    caplog, monkeypatch
):
    """
    The guide's two cells with their total pinned to 2.5%, with the draws not made again where the chains disagree: one chain stays out of an arm of the curve that another reaches, and the solve warns that the chains disagree, naming an element and its chains' standard deviations (issue #203).

    One chain cannot give this warning: on main before it, with 2000 draws
    in one chain, the standard deviation of a cell was 14% to 47% off in
    seeds whose solve logged nothing. Measured (2026-11-15) over 20 seeds at
    400 draws: the largest split R-hat 1.05 to 1.46 (above the warning's 1.05
    in 19), where the split at the Gaussian at the mode, before issue #203's
    fix, gives 1.23 to 8.6; with the total observed loosely (error 0.5) at
    most 1.03. With the second pass (the default; 2026-11-17, 20 seeds), 1.009
    to 1.106, above 1.05 in 6, drawn again in 19.

    The seed is one whose chains disagree by a margin on every NumPy and
    SciPy fips supports (a seed fixes a solve per version, not across them):
    at seed 9, 1.195 on NumPy 2.5 and SciPy 1.18 and 1.26 on NumPy 1.24 and
    SciPy 1.12 (the floors then), where the default seed gives 1.136 and
    1.034 (2026-11-18).
    """
    monkeypatch.setattr(gauss_newton.GaussNewton, "_disagree", lambda self, kept: False)
    with caplog.at_level("WARNING", logger="fips.methods.gauss_newton"):
        post = fips.solve(two_cells(), "gauss_newton", draws=400, burn_in=100, seed=9)
        post.variances  # noqa: B018 (the draws, and their checks, are made here)
    assert "The posterior's 4 chains disagree" in caplog.text
    assert "raise draws=" in caplog.text
    assert len(post._solution._tunings()) == 4


def test_one_chain_starts_as_any_chain_and_is_not_checked(caplog):
    """With ``chains=1`` the chain starts, as each of several does, from a draw of the Gaussian at the mode on its own child of the seed, and the solve cannot check it against another: no warning that chains disagree, whatever the draws."""
    with caplog.at_level("WARNING", logger="fips.methods.gauss_newton"):
        post = fips.solve(two_cells(), "gauss_newton", draws=400, burn_in=100, chains=1)
        post.variances  # noqa: B018
    assert "disagree" not in caplog.text
    (tuning,) = post._solution._tunings()
    sampler = post._solution._sampler()
    (child,) = np.random.SeedSequence(0).spawn(1)
    rng = np.random.default_rng(child)
    again = sampler.tune(100, rng, sampler.start(rng))
    np.testing.assert_array_equal(again.point.x, tuning.point.x)


def test_the_chains_start_apart_and_share_the_draws():
    """Each chain starts from its own draw of the Gaussian at the mode, so their tunings end apart; the draws are split among them as evenly as they go, and fewer draws than chains are drawn too."""
    arrays = Arrays.random(19, 4, 6)
    post = fips.solve(arrays.problem(), "gauss_newton", draws=10, burn_in=0)
    tunings = post._solution._tunings()
    starts = np.array([t.point.x for t in tunings])
    assert len({tuple(x) for x in starts}) == 4
    assert gauss_newton._split(10, 4) == (3, 3, 2, 2)
    assert post.chains().to_numpy().shape == (4, 10)
    assert post.sample(2, rng=0).to_numpy().shape == (4, 2)


# ---------------------------------------------------------------------------
# Several starts for the mode
# ---------------------------------------------------------------------------


class SquareAndValue(ForwardModel):
    """``F(x) = (x^2, x)`` of one element: the first observation of ``x^2`` has two modes, ``+-sqrt(z)``, and the second tells them apart."""

    def __init__(self, cols: Space, rows: Space):
        super().__init__(rows, cols)

    def __call__(self, x):
        v = x.values[0]
        return Vector([v * v, v], self.rows)

    def jacobian(self, x):
        v = x.values[0]
        return Operator(np.array([[2.0 * v], [1.0]]), self.rows, self.cols)


def two_modes(value: float = -2.0) -> Problem:
    """
    One element with prior N(0.3, 1), ``x^2`` observed as 4 (error 0.1) and ``x`` as `value` (error 1): modes near +2 and -2.

    From the prior mean Gauss-Newton ends near +2; at the default `value`
    the mode near -2 has the lower cost (the second observation is there).
    """
    cells = Space({"x": pd.RangeIndex(1, name="i")})
    rows = Space({"z": pd.RangeIndex(2, name="j")})
    return Problem(
        prior=Vector([0.3], cells),
        prior_cov=fips.Independent().with_std(1.0),
        obs=Vector([4.0, value], rows),
        obs_cov=Covariance.diagonal(np.array([0.01, 1.0]), rows),
        forward=SquareAndValue(cells, rows),
    )


def test_starts_find_a_lower_mode_and_warn(caplog):
    """One start ends at the mode near +2; four find the lower-cost one near -2, take it, and warn that the posterior has several modes."""
    one = fips.solve(two_modes(), "gauss_newton", starts=1)
    assert one.estimate.values[0] == pytest.approx(2.0, abs=0.01)
    with (
        caplog.at_level("WARNING", logger="fips.methods.gauss_newton"),
        pytest.warns(fips.FipsWarning, match="ended at 2 modes"),
    ):
        four = fips.solve(two_modes(), "gauss_newton", starts=4)
    assert four.estimate.values[0] == pytest.approx(-2.0, abs=0.01)
    assert "not the one from the prior mean" in caplog.text
    assert "the posterior has several modes" in caplog.text
    # the mode of the prior mean is kept where it is the lower one
    caplog.clear()
    with caplog.at_level("WARNING", logger="fips.methods.gauss_newton"):
        kept = fips.solve(two_modes(2.0), "gauss_newton", starts=4)
    assert kept.estimate.values[0] == pytest.approx(2.0, abs=0.01)
    assert "ended at 2 modes" in caplog.text
    assert "not the one from the prior mean" not in caplog.text


class SquareAndValueOfTheFirst(ForwardModel):
    """``F(x) = (x_0^2, x_0)`` of a state with more elements than the first: the others are not observed."""

    def __init__(self, cols: Space, rows: Space):
        super().__init__(rows, cols)

    def __call__(self, x):
        v = x.values[0]
        return Vector([v * v, v], self.rows)

    def jacobian(self, x):
        J = np.zeros((2, len(self.cols)))
        J[:, 0] = [2.0 * x.values[0], 1.0]
        return Operator(J, self.rows, self.cols)


def two_modes_beside(prior_cov) -> Problem:
    """:func:`two_modes` with a second element the observations do not see, under `prior_cov` (2 x 2)."""
    cells = Space({"x": pd.RangeIndex(2, name="i")})
    rows = Space({"z": pd.RangeIndex(2, name="j")})
    return Problem(
        prior=Vector([0.3, 0.0], cells),
        prior_cov=Covariance(prior_cov, cells),
        obs=Vector([4.0, -2.0], rows),
        obs_cov=Covariance.diagonal(np.array([0.01, 1.0]), rows),
        forward=SquareAndValueOfTheFirst(cells, rows),
    )


def test_starts_run_beside_an_element_of_zero_prior_variance():
    """An element with no prior variance stays at its prior mean in every start, and the others still find the lower mode near -2 and warn."""
    with pytest.warns(fips.FipsWarning, match="ended at 2 modes"):
        post = fips.solve(
            two_modes_beside(np.diag([1.0, 0.0])), "gauss_newton", starts=4
        )
    assert post.estimate.values[0] == pytest.approx(-2.0, abs=0.01)
    assert post.estimate.values[1] == 0.0


def test_starts_on_a_prior_singular_beyond_its_zero_variances_warn(caplog):
    """Two elements perfectly correlated make a prior singular beyond its zero variances, which the solve for the starts' y (x = x_0 + S_0 y) cannot factor: the solve runs from the prior mean alone and warns that it did not look for other modes."""
    with caplog.at_level("WARNING", logger="fips.methods.gauss_newton"):
        fips.solve(two_modes_beside(np.ones((2, 2))), "gauss_newton", starts=4)
    assert "singular beyond its zero variances" in caplog.text


def test_starts_at_one_mode_change_nothing(caplog):
    """On a posterior of one mode, more starts give the same estimate and the same draws, bit for bit, and log that they agree."""
    problem = two_cells()
    one = fips.solve(problem, "gauss_newton", draws=400, burn_in=100, starts=1)
    with caplog.at_level("INFO", logger="fips.methods.gauss_newton"):
        four = fips.solve(problem, "gauss_newton", draws=400, burn_in=100)
    assert "ended at one mode" in caplog.text
    assert "modes" not in caplog.text.replace("one mode", "")
    np.testing.assert_array_equal(four.estimate.values, one.estimate.values)
    np.testing.assert_array_equal(four.chains().to_numpy(), one.chains().to_numpy())


def test_a_loose_tol_does_not_split_one_mode(caplog):
    """With ``tol=0.03`` each start stops up to about ``sqrt(tol * n)`` = 1.7 posterior standard deviations from the one mode, so the starts end over 1 apart: they are still one mode (#252)."""
    rng = np.random.default_rng(1)
    n, m = 100, 25
    cells = Space({"x": pd.RangeIndex(n, name="i")})
    rows = Space({"z": pd.RangeIndex(m, name="j")})
    model = fips.LogNormalForward(
        Operator(rng.uniform(0, 1, (m, n)) / n * 10, rows, cells), 1.0
    )
    truth = Vector(0.5 * rng.standard_normal(n), cells)
    problem = Problem(
        prior=Vector(np.zeros(n), cells),
        prior_cov=fips.Independent().with_std(0.5),
        obs=Vector(model(truth).values + 0.05 * rng.standard_normal(m), rows),
        obs_cov=fips.Independent().with_std(0.05),
        forward=model,
    )
    with caplog.at_level("INFO", logger="fips.methods.gauss_newton"):
        fips.solve(problem, "gauss_newton", tol=0.03, draws=100, burn_in=50)
    assert "ended at one mode" in caplog.text


class SquareAndValueBesideLinear(ForwardModel):
    """``F(x) = (x_0^2, x_0, x_1, ..., x_{n-1})``: :func:`two_modes`' element beside elements observed one by one."""

    def __init__(self, cols: Space, rows: Space):
        super().__init__(rows, cols)

    def __call__(self, x):
        v = x.values
        return Vector(np.concatenate([[v[0] * v[0], v[0]], v[1:]]), self.rows)

    def jacobian(self, x):
        n = len(self.cols)
        J = np.zeros((n + 1, n))
        J[:2, 0] = [2.0 * x.values[0], 1.0]
        J[2:, 1:] = np.eye(n - 1)
        return Operator(J, self.rows, self.cols)


def test_a_loose_tol_does_not_hide_a_second_mode():
    """
    Two modes 3.1 posterior standard deviations apart, near -2 and +2, end nearer than a loose ``tol``'s ``3 sqrt(tol * n)`` = 5.2: the starts are solved again to a tighter ``tol``, which tells them apart.

    From the prior mean Gauss-Newton ends near +2, the higher cost. Compared
    at 5.2 alone, the starts near -2 were taken for that mode, with no
    warning and the estimate near +2.
    """
    n = 100
    cells = Space({"x": pd.RangeIndex(n, name="i")})
    rows = Space({"z": pd.RangeIndex(n + 1, name="j")})
    rng = np.random.default_rng(0)
    problem = Problem(
        prior=Vector(np.r_[0.3, np.zeros(n - 1)], cells),
        prior_cov=Covariance.diagonal(np.r_[100.0, np.ones(n - 1)], cells),
        obs=Vector(np.r_[4.0, -2.0, rng.standard_normal(n - 1)], rows),
        obs_cov=Covariance.diagonal(np.r_[25.0, 100.0, np.ones(n - 1)], rows),
        forward=SquareAndValueBesideLinear(cells, rows),
    )
    with pytest.warns(fips.FipsWarning, match="ended at 2 modes"):
        post = fips.solve(
            problem,
            "gauss_newton",
            tol=0.03,
            starts=8,
            seed=4,
            chains=1,
            draws=100,
            burn_in=50,
        )
    assert post.estimate.values[0] < -1.5


def test_a_start_that_does_not_converge_is_left_out(caplog, monkeypatch):
    """A start whose Gauss-Newton raises is logged and left out; the prior mean's mode stays."""
    real = gauss_newton._iterate

    def failing(problem, options, start=None, origin=None):
        if origin is not None:
            raise fips.ConvergenceError("no mode here")
        return real(problem, options, start, origin)

    monkeypatch.setattr(gauss_newton, "_iterate", failing)
    with caplog.at_level("INFO", logger="fips.methods.gauss_newton"):
        post = fips.solve(two_modes(), "gauss_newton", starts=3)
    assert caplog.text.count("did not end at a mode") == 2
    assert "2 of the draws did not converge" in caplog.text
    assert post.estimate.values[0] == pytest.approx(2.0, abs=0.01)


def test_the_other_starts_do_not_warn_of_their_own_steps(caplog, monkeypatch):
    """A warning inside another start's solve is logged at INFO with no Python warning; the prior mean's solve warns as before."""
    real = gauss_newton._iterate

    def noisy(problem, options, start=None, origin=None):
        if origin is not None:
            fips._errors.warn(gauss_newton.logger, "a step of another start")
        return real(problem, options, start, origin)

    monkeypatch.setattr(gauss_newton, "_iterate", noisy)
    with caplog.at_level("INFO", logger="fips.methods.gauss_newton"):
        fips.solve(
            two_modes(2.0), "gauss_newton", starts=3
        )  # no warning but the modes'
    records = [r for r in caplog.records if r.getMessage() == "a step of another start"]
    assert len(records) == 2 and all(r.levelname == "INFO" for r in records)


def test_a_mode_taken_from_another_start_warns_of_its_own_steps(monkeypatch):
    """The start whose mode is taken is solved again aloud: its warnings are the answer's."""
    real = gauss_newton._iterate

    def noisy(problem, options, start=None, origin=None):
        if origin is not None and float(origin[0][0]) < 0:
            fips._errors.warn(gauss_newton.logger, "a step of the start taken")
        return real(problem, options, start, origin)

    monkeypatch.setattr(gauss_newton, "_iterate", noisy)
    with pytest.warns(fips.FipsWarning) as caught:
        post = fips.solve(two_modes(), "gauss_newton", starts=4)
    assert post.estimate.values[0] == pytest.approx(-2.0, abs=0.01)
    assert any("a step of the start taken" in str(w.message) for w in caught)

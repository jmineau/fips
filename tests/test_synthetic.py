"""
Tests for Problem.simulate: the synthetic truth and its observations.

``simulate`` draws a truth from the prior and observations from the problem's
own model, so an inversion run on them must show the statistics it claims.
Each test holds one of those claims to a Monte Carlo of `TRIALS` seeded trials
(a seed makes them deterministic), in both forms the analytic method factors
in (the ``analytic_form`` fixture):

- the 95% interval of each state element and of each total holds the truth
  `0.95` of the time, within `COVERAGE_TOL`: the binomial standard deviation of
  a frequency over 2,000 trials is sqrt(0.95 * 0.05 / 2000) = 0.0049, so the
  tolerance is six of them, so no frequency fails by chance, and a draw from
  the wrong distribution misses by far more;
- the reduced chi-squared averages 1 within 4 standard errors, sqrt(2 / m) per
  trial;
- the Desroziers ratio of each block averages 1 within 4 standard errors of
  its own trials;
- each chi-squared test averages its degrees of freedom, and its p-value is
  below 0.05 in 5% of the trials;
- each element's DOFS is how its estimate follows its truth,
  ``Cov(x_hat, x) S_0^-1``, and ``J_x`` averages DOFS, within 4 standard errors;
- when the world's noise is four times the assumed one, the chi-squared
  averages the closed form tr(G^-1 (H S_0 H^T + S_z,world)), G = H S_0 H^T +
  S_z / gamma, within 4 standard errors of the trials.

The rest is bookkeeping: a given truth is put on the prior's labels, a seed
repeats, a generator is used as given.

``Posterior.recovery`` is the exact answer of those loops: the mean and spread
of the error, and the coverage, when the data come from a world. It is held to
the closed form in ``test_oracle.py``; here, to the loop itself, for a
mis-specified world and a fixed truth, within `STANDARD_ERRORS` of the trials;
and to what it refuses and what it allocates.
"""

import logging
import tracemalloc
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.stats import norm

import fips
from fips import Covariance, Operator, Posterior, Problem, Space, Vector
from fips.linalg import DenseOperator, KroneckerOperator
from fips.methods import analytic
from fips.posterior import _VARIANCE_RTOL, _largest_variance, _std

TRIALS = 2000
COVERAGE_TOL = 0.03
STANDARD_ERRORS = 4

TIMES = pd.Index([0, 1, 2], name="time")
CELLS = pd.Index(["a", "b"], name="cell")
FLUX = pd.MultiIndex.from_product([TIMES, CELLS])
SITES = pd.Index(["A", "B"], name="site")
STATE = Space({"flux": FLUX, "bias": SITES})
CONC = pd.MultiIndex.from_product([SITES, [0, 1, 2, 3]], names=["site", "hour"])
OTHER = pd.Index([0, 1, 2, 3], name="obs_id")
OBS = Space({"co2": CONC, "ch4": OTHER})
N, M = len(STATE), len(OBS)


def _spd(rng: np.random.Generator, size: int, scale: float) -> np.ndarray:
    """A dense symmetric positive-definite matrix, with correlations."""
    A = rng.normal(size=(size, size))
    return scale * (A @ A.T / size + np.eye(size))


class World:
    """The arrays of a problem, and the Problem built on them."""

    def __init__(self, seed: int = 0, noise_factor: float = 1.0):
        rng = np.random.default_rng(seed)
        self.H = rng.uniform(0.0, 1.0, (M, N))
        self.x0 = rng.normal(1.0, 0.5, N)
        self.c = rng.normal(2.0, 0.5, M)
        self.S0 = _spd(rng, N, 1.0)
        self.Sz = _spd(rng, M, 0.5)
        self.z = rng.normal(size=M)
        self.noise_factor = noise_factor

    def problem(self, noise_factor: float = 1.0, **inputs) -> Problem:
        """The problem; `noise_factor` times the mismatch is another world."""
        args = {
            "prior": Vector(self.x0, STATE, name="prior"),
            "prior_cov": Covariance(self.S0, STATE),
            "obs": Vector(self.z, OBS, name="obs"),
            "obs_cov": Covariance(noise_factor * self.Sz, OBS),
            "forward": Operator(self.H, OBS, STATE),
            "offset": Vector(self.c, OBS),
        }
        args.update(inputs)
        return Problem(**args)


def _flux_totals() -> Operator:
    """The total of the flux block in each time step; the bias block passes through."""
    return fips.aggregate.sum(STATE, by="time", blocks="flux")


# ---------------------------------------------------------------------------
# The statistics of an honest inversion
# ---------------------------------------------------------------------------


def test_coverage_of_each_element_and_each_total(analytic_form):
    """The 95% interval holds the truth 95% of the time, per element and per total."""
    problem = World().problem()
    post = fips.solve(problem)
    W = _flux_totals()
    sd_state = np.sqrt(post.variances.values)
    sd_totals = np.sqrt(post.cov(W).variances.values)
    rng = np.random.default_rng(0)
    state_in, totals_in = [], []
    for _ in range(TRIALS):
        truth, obs = problem.simulate(rng)
        estimate = post.with_data(obs).estimate
        state_in.append(np.abs(estimate.values - truth.values) <= 1.96 * sd_state)
        totals_in.append(
            np.abs((W @ estimate).values - (W @ truth).values) <= 1.96 * sd_totals
        )
    state_coverage = np.mean(state_in, axis=0)
    totals_coverage = np.mean(totals_in, axis=0)
    assert state_coverage.shape == (N,)
    assert totals_coverage.shape == (len(W.rows),)
    np.testing.assert_allclose(state_coverage, 0.95, atol=COVERAGE_TOL)
    np.testing.assert_allclose(totals_coverage, 0.95, atol=COVERAGE_TOL)


def test_reduced_chi2_and_desroziers_are_one(analytic_form):
    """In its own world the reduced chi-squared and the Desroziers ratios average 1."""
    problem = World().problem()
    post = fips.solve(problem)
    rng = np.random.default_rng(1)
    chi2, ratios = [], []
    for _ in range(TRIALS):
        _, obs = problem.simulate(rng)
        trial = post.with_data(obs)
        chi2.append(trial.reduced_chi2)
        ratios.append(trial.desroziers(by="block")["ratio"].to_numpy())
    chi2, ratios = np.array(chi2), np.array(ratios)
    standard_error = np.sqrt(2.0 / M / TRIALS)
    assert abs(chi2.mean() - 1.0) < STANDARD_ERRORS * standard_error
    assert ratios.shape == (TRIALS, 2)
    # the ratio's spread is not 2 / m: its own trials give its standard error
    ratio_error = ratios.std(axis=0, ddof=1) / np.sqrt(TRIALS)
    assert np.all(np.abs(ratios.mean(axis=0) - 1.0) < STANDARD_ERRORS * ratio_error)


def test_dofs_per_element_is_how_the_estimate_follows_the_truth(analytic_form):
    """
    The averaging kernel is the regression of the estimate on the truth: ``A = Cov(x_hat, x) S_0^-1``.

    So the mean over trials of ``(x_hat - x_0)_j (S_0^-1 (x - x_0))_j`` is
    ``A_jj``, each within 4 standard errors of its trials, and the mean of
    ``J_x = (x_hat - x_0)^T S_0^-1 (x_hat - x_0)`` is ``tr(A)``, DOFS.
    """
    arrays = World()
    problem = arrays.problem()
    post = fips.solve(problem)
    S0_inv = np.linalg.inv(arrays.S0)
    rng = np.random.default_rng(3)
    follows, J_x = [], []
    for _ in range(TRIALS):
        truth, obs = problem.simulate(rng)
        increment = post.with_data(obs).estimate.values - arrays.x0
        follows.append(increment * (S0_inv @ (truth.values - arrays.x0)))
        J_x.append(increment @ S0_inv @ increment)
    follows, J_x = np.array(follows), np.array(J_x)
    expected = post.dofs_per_element.values
    error = follows.std(axis=0, ddof=1) / np.sqrt(TRIALS)
    assert np.all(np.abs(follows.mean(axis=0) - expected) < STANDARD_ERRORS * error)
    J_x_error = J_x.std(ddof=1) / np.sqrt(TRIALS)
    assert abs(J_x.mean() - post.dofs) < STANDARD_ERRORS * J_x_error
    assert expected.sum() == pytest.approx(post.dofs, rel=1e-12)


def test_each_chi2_test_averages_its_degrees_of_freedom(analytic_form):
    """
    In its own world each test's chi-squared averages its degrees of freedom, and its p-value is uniform.

    The innovation and the residual have ``M`` degrees of freedom, the
    modeled increment and the increment ``N`` (8 < 12 here, so the pairs
    differ); each mean is within 4 standard errors, ``sqrt(2 dof / TRIALS)``,
    and the fraction of p-values below 0.05 is 0.05 within `COVERAGE_TOL`. A
    world with four times the noise fails every test far more often than 5%
    of the time (in about 78% of the trials for the first pair and 46% for
    the increments: they see the noise only through the directions the state
    can follow).
    """
    arrays = World()
    problem = arrays.problem()
    post = fips.solve(problem).with_gamma(
        1.0
    )  # every trial shares its eigendecomposition
    rng = np.random.default_rng(4)
    tables = [
        post.with_data(problem.simulate(rng)[1]).chi2_tests() for _ in range(TRIALS)
    ]
    dof = tables[0]["dof"].to_numpy()
    assert list(dof) == [M, M, N, N]
    chi2 = np.array([t["chi2"].to_numpy() for t in tables])
    p_value = np.array([t["p_value"].to_numpy() for t in tables])
    standard_error = np.sqrt(2.0 * dof / TRIALS)
    assert np.all(np.abs(chi2.mean(axis=0) - dof) < STANDARD_ERRORS * standard_error)
    np.testing.assert_allclose((p_value < 0.05).mean(axis=0), 0.05, atol=COVERAGE_TOL)
    noisy = arrays.problem(noise_factor=4.0)
    rejected = np.mean(
        [
            post.with_data(noisy.simulate(rng)[1]).chi2_tests()["p_value"].to_numpy()
            < 0.05
            for _ in range(200)
        ],
        axis=0,
    )
    assert np.all(rejected[:2] > 0.5) and np.all(rejected[2:] > 0.25)


@pytest.mark.parametrize("gamma", [1.0, 4.0])
def test_chi2_of_a_noisier_world_is_its_closed_form(analytic_form, gamma):
    """Data with four times the assumed noise give the chi-squared the formula says."""
    arrays = World()
    post = fips.solve(arrays.problem(), gamma=gamma)
    world = arrays.problem(noise_factor=4.0)
    HS0H = arrays.H @ arrays.S0 @ arrays.H.T
    G = HS0H + arrays.Sz / gamma
    expected = np.trace(np.linalg.solve(G, HS0H + 4.0 * arrays.Sz))
    rng = np.random.default_rng(2)
    chi2 = np.array(
        [post.with_data(world.simulate(rng)[1]).chi2 for _ in range(TRIALS)]
    )
    standard_error = chi2.std(ddof=1) / np.sqrt(TRIALS)
    assert abs(chi2.mean() - expected) < STANDARD_ERRORS * standard_error
    # the check can tell this world from the honest one, whose mean is M
    assert abs(expected - M) > 20 * standard_error


# ---------------------------------------------------------------------------
# What simulate returns
# ---------------------------------------------------------------------------


def test_draw_is_the_prior_and_the_mismatch_sampled_in_turn():
    """Truth = x0 + a prior draw, then obs = H truth + c + a mismatch draw, from one generator."""
    arrays = World()
    problem = arrays.problem()
    truth, obs = problem.simulate(np.random.default_rng(7))
    rng = np.random.default_rng(7)
    expected_truth = arrays.x0 + problem.prior_cov.sample(rng).values
    expected_obs = (
        arrays.H @ expected_truth + arrays.c + problem.obs_cov.sample(rng).values
    )
    np.testing.assert_array_equal(truth.values, expected_truth)
    np.testing.assert_array_equal(obs.values, expected_obs)
    assert truth.space == problem.prior.space
    assert obs.space == problem.obs.space
    assert obs.name == "obs"


def test_a_given_truth_comes_back_on_the_priors_labels():
    """A truth in any order is put in the prior's; only the error is drawn."""
    arrays = World()
    problem = arrays.problem()
    given = Vector(arrays.x0 * 1.5, STATE, name="inventory")
    on_other_order = Vector.from_blocks(
        {
            "bias": given.to_series(block="bias").iloc[::-1],
            "flux": given.to_series(block="flux").iloc[::-1],
        },
        name="inventory",
    )
    assert not on_other_order.index.equals(given.index)
    truth, obs = problem.simulate(np.random.default_rng(3), truth=on_other_order)
    assert truth.space == problem.prior.space
    assert truth.name == "inventory"
    np.testing.assert_array_equal(truth.values, given.values)
    noise = problem.obs_cov.sample(np.random.default_rng(3)).values
    np.testing.assert_allclose(obs.values, problem.predict(given).values + noise)
    # the same truth in the prior's order gives the same observations
    _, again = problem.simulate(np.random.default_rng(3), truth=given)
    np.testing.assert_array_equal(obs.values, again.values)


def test_a_given_truth_is_checked():
    """Not a Vector raises a TypeError; other labels raise a ValueError."""
    problem = World().problem()
    with pytest.raises(TypeError, match="truth must be a Vector"):
        problem.simulate(0, truth=np.ones(N))  # type: ignore[arg-type]
    short = Vector(np.ones(len(FLUX) - 1), Space({"flux": FLUX[:-1]}))
    with pytest.raises(ValueError, match="truth and the prior"):
        problem.simulate(0, truth=short)


def test_a_seed_repeats_and_a_generator_is_used_as_given():
    """The same seed gives the same pair; one generator gives trials in sequence."""
    problem = World().problem()
    first = problem.simulate(5)
    again = problem.simulate(5)
    other = problem.simulate(6)
    np.testing.assert_array_equal(first[0].values, again[0].values)
    np.testing.assert_array_equal(first[1].values, again[1].values)
    assert not np.allclose(first[0].values, other[0].values)

    generator = np.random.default_rng(5)
    one = problem.simulate(generator)
    two = problem.simulate(generator)
    np.testing.assert_array_equal(one[1].values, first[1].values)
    assert not np.allclose(one[1].values, two[1].values)
    # the second trial continues the stream the first left
    rng = np.random.default_rng(5)
    problem.prior_cov.sample(rng)
    problem.obs_cov.sample(rng)
    next_truth = problem.prior.values + problem.prior_cov.sample(rng).values
    np.testing.assert_array_equal(two[0].values, next_truth)


def test_simulate_without_an_offset_or_a_seed():
    """No offset is zero; None draws from fresh entropy and still has the right labels."""
    arrays = World()
    problem = arrays.problem(offset=None)
    truth, obs = problem.simulate(1)
    rng = np.random.default_rng(1)
    prior_draw = problem.prior_cov.sample(rng).values
    np.testing.assert_allclose(
        obs.values,
        arrays.H @ (arrays.x0 + prior_draw) + problem.obs_cov.sample(rng).values,
    )
    fresh_truth, fresh_obs = problem.simulate()
    assert fresh_truth.space == problem.prior.space
    assert fresh_obs.space == problem.obs.space
    assert not np.allclose(fresh_truth.values, truth.values)


def test_structured_covariances_give_the_same_statistics(analytic_form):
    """A Kronecker prior and a within-group mismatch (the forms a flux inversion has) hold the claim."""
    n_trials = 500
    grid = pd.MultiIndex.from_product(
        [pd.Index(range(5), name="time"), pd.Index(range(4), name="cell")]
    )
    state = Space({"flux": grid[np.r_[0:7, 9:20]]})  # a gap in the grid
    obs_space = Space({"co2": CONC})
    rng = np.random.default_rng(4)
    H = rng.uniform(0.0, 1.0, (len(obs_space), len(state)))
    problem = Problem(
        prior=Vector(rng.normal(1.0, 0.3, len(state)), state),
        prior_cov=fips.Kronecker(
            fips.Exponential("time", 1.5), fips.Exponential("cell", 2.0)
        ).with_std(0.7),
        obs=Vector(np.zeros(len(obs_space)), obs_space),
        obs_cov=fips.Exponential("hour", 1.5, within="site").with_std(0.5),
        forward=Operator(H, obs_space, state),
    )
    assert isinstance(problem.prior_cov.data, KroneckerOperator)
    post = fips.solve(problem)
    sd = np.sqrt(post.variances.values)
    gen = np.random.default_rng(5)
    inside = []
    chi2 = []
    for _ in range(n_trials):
        truth, obs = problem.simulate(gen)
        trial = post.with_data(obs)
        inside.append(np.abs(trial.estimate.values - truth.values) <= 1.96 * sd)
        chi2.append(trial.reduced_chi2)
    # 500 trials: the binomial standard deviation is 0.0097, so 0.04 is four of them
    np.testing.assert_allclose(np.mean(inside, axis=0), 0.95, atol=0.04)
    standard_error = np.sqrt(2.0 / len(obs_space) / n_trials)
    assert abs(np.mean(chi2) - 1.0) < STANDARD_ERRORS * standard_error


# ---------------------------------------------------------------------------
# Posterior.recovery against the loop it replaces
# ---------------------------------------------------------------------------


def _misspecified_world(arrays: World) -> Problem:
    """The noise four times the assumed one, the ch4 offset 1 too high, and another forward operator."""
    rng = np.random.default_rng(8)
    offset = arrays.c.copy()
    offset[OBS.slice("ch4")] += 1.0
    return arrays.problem(
        noise_factor=4.0,
        forward=Operator(arrays.H + rng.normal(0.0, 0.2, arrays.H.shape), OBS, STATE),
        offset=Vector(offset, OBS),
    )


@pytest.mark.parametrize("gamma", [1.0, 4.0])
@pytest.mark.parametrize("kind", ["misspecified", "fixed truth"])
def test_recovery_is_the_mean_of_the_loop(analytic_form, kind, gamma):
    """
    The bias, spread and coverage of ``recovery`` are what the trials show.

    For each state element and each total: the mean error within 4 standard
    errors of ``bias`` (its trials' standard deviation over sqrt(2,000)), the
    standard deviation of the error within 4 standard errors of ``std``
    (``std / sqrt(2 (2,000 - 1))``), and the frequency with which the 95%
    interval holds the truth within 4 binomial standard deviations of
    ``coverage``. The world is mis-specified (noise 4x, an offset on one
    block, another forward operator) or the problem itself with a fixed truth
    of 1.5 times the prior.
    """
    arrays = World()
    post = fips.solve(arrays.problem(), gamma=gamma)
    W = _flux_totals()
    if kind == "misspecified":
        world, truth = _misspecified_world(arrays), None
    else:
        world, truth = arrays.problem(), Vector(1.5 * arrays.x0, STATE)
    tables = [post.recovery(world, truth=truth), post.recovery(world, truth=truth, W=W)]
    errors: list[list[np.ndarray]] = [[], []]
    rng = np.random.default_rng(9)
    for _ in range(TRIALS):
        x, z = world.simulate(rng, truth=truth)
        estimate = post.with_data(z).estimate
        errors[0].append(estimate.values - x.values)
        errors[1].append((W @ estimate).values - (W @ x).values)
    half = norm.ppf(0.975)
    far = False
    for table, error in zip(tables, errors, strict=True):
        error = np.array(error)
        mean, spread = error.mean(axis=0), error.std(axis=0, ddof=1)
        bias, std = table["bias"].to_numpy(), table["std"].to_numpy()
        se_mean = spread / np.sqrt(TRIALS)
        se_std = std / np.sqrt(2 * (TRIALS - 1))
        np.testing.assert_array_less(np.abs(mean - bias), STANDARD_ERRORS * se_mean)
        np.testing.assert_array_less(np.abs(spread - std), STANDARD_ERRORS * se_std)
        claimed = table["posterior_std"].to_numpy()
        inside = np.abs(error) <= half * claimed
        p = table["coverage"].to_numpy()
        np.testing.assert_array_less(
            np.abs(inside.mean(axis=0) - p),
            STANDARD_ERRORS * np.sqrt(p * (1 - p) / TRIALS),
        )
        # the check has power: this world is far from the honest one (bias 0,
        # std = posterior_std) in its bias or its spread
        far |= bool(
            np.any(np.abs(bias) > 20 * se_mean)
            or np.any(np.abs(std - claimed) > 20 * se_std)
        )
    assert far


def _annual_inversion_of(world: Problem) -> tuple[Problem, Operator, Operator]:
    """
    Return the annual inversion of the monthly `world`'s observations, and the aggregations to compare on.

    The annual state has one flux per cell (the month level summed out) and
    the same bias block; its forward operator is the world's with the columns
    of each cell added over the months. ``W`` is the identity on that state
    and ``W_world`` the mean over the months of the world's, so both give one
    row per cell and one per site.
    """
    annual_state = Space({"flux": CELLS, "bias": SITES})
    R = np.zeros((N, len(annual_state)))  # annual element -> its monthly elements
    for j, (_, cell) in enumerate(FLUX):
        R[j, CELLS.get_loc(cell)] = 1.0
    for j in range(len(SITES)):
        R[len(FLUX) + j, len(CELLS) + j] = 1.0
    months = R.sum(axis=0)
    H_annual = np.asarray(world.forward.data @ R)
    annual = Problem(
        prior=Vector(np.asarray(world.prior.values @ R) / months, annual_state),
        prior_cov=Covariance(
            R.T @ world.prior_cov.data.dense() @ R / np.outer(months, months),
            annual_state,
        ),
        obs=Vector(np.zeros(M), OBS),
        obs_cov=world.obs_cov,
        forward=Operator(H_annual, OBS, annual_state),
        offset=world.offset,
    )
    W = fips.aggregate.sum(annual_state, by="cell", blocks="flux")
    W_world = fips.aggregate.mean(STATE, by="cell", blocks="flux")
    return annual, W, W_world


@pytest.mark.parametrize("kind", ["drawn", "seasonal truth"])
def test_recovery_across_state_labels_is_the_mean_of_the_loop(analytic_form, kind):
    """
    A monthly world recovered by an annual inversion: ``recovery`` with ``W_world`` is what the trials show.

    The error of each cell's annual flux (and of each bias) against the mean
    over the months of the monthly truth, within `STANDARD_ERRORS` of the
    trials as :func:`test_recovery_is_the_mean_of_the_loop` holds it. The
    truth is drawn from the monthly prior, or fixed with a seasonal cycle
    that the annual state cannot hold.
    """
    arrays = World()
    world = arrays.problem()
    annual, W, W_world = _annual_inversion_of(world)
    post = fips.solve(annual)
    truth = None
    if kind == "seasonal truth":
        season = np.array([1.3, 0.85, 0.85])  # the mean over the months is 1
        values = arrays.x0.copy()
        values[STATE.slice("flux")] *= np.repeat(season, len(CELLS))
        truth = Vector(values, STATE)
    table = post.recovery(world, truth=truth, W=W, W_world=W_world)
    errors = []
    rng = np.random.default_rng(10)
    for _ in range(TRIALS):
        x, z = world.simulate(rng, truth=truth)
        errors.append((W @ post.with_data(z).estimate).values - (W_world @ x).values)
    error = np.array(errors)
    mean, spread = error.mean(axis=0), error.std(axis=0, ddof=1)
    bias, std = table["bias"].to_numpy(), table["std"].to_numpy()
    np.testing.assert_array_less(
        np.abs(mean - bias), STANDARD_ERRORS * spread / np.sqrt(TRIALS)
    )
    np.testing.assert_array_less(
        np.abs(spread - std), STANDARD_ERRORS * std / np.sqrt(2 * (TRIALS - 1))
    )
    inside = np.abs(error) <= norm.ppf(0.975) * table["posterior_std"].to_numpy()
    p = table["coverage"].to_numpy()
    np.testing.assert_array_less(
        np.abs(inside.mean(axis=0) - p), STANDARD_ERRORS * np.sqrt(p * (1 - p) / TRIALS)
    )
    assert table.index.equals(W.rows.index)
    np.testing.assert_allclose(
        table["truth"], (W_world @ (world.prior if truth is None else truth)).values
    )


def test_recovery_across_state_labels_refuses_what_does_not_add_up():
    """A world on other labels needs W and W_world, whose rows are W's and whose columns are the world's state."""
    arrays = World()
    world = arrays.problem()
    annual, W, W_world = _annual_inversion_of(world)
    post = fips.solve(annual)
    with pytest.raises(ValueError, match="give W on the posterior's state and W_world"):
        post.recovery(world)
    with pytest.raises(ValueError, match="W_world needs W"):
        post.recovery(world, W_world=W_world)
    with pytest.raises(TypeError, match="W_world is an Operator, not int"):
        post.recovery(world, W=W, W_world=3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="columns of W_world and the world's state"):
        post.recovery(world, W=W, W_world=W)
    with pytest.raises(ValueError, match="rows of W_world and the rows of W"):
        post.recovery(
            world, W=W, W_world=fips.aggregate.mean(STATE, by="time", blocks="flux")
        )
    with pytest.raises(ValueError, match="truth and the prior"):
        post.recovery(world, truth=annual.prior, W=W, W_world=W_world)


def test_recovery_refuses_what_it_cannot_answer():
    """A method not linear in the data, other labels, and bad arguments raise, naming the problem."""
    arrays = World()
    problem = arrays.problem()
    post = fips.solve(problem)

    class NotLinear:
        """A solution like the analytic one, without the claim of linearity."""

        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            if name == "estimate_is_linear":
                raise AttributeError(name)
            return getattr(self._inner, name)

    other = Posterior(problem, NotLinear(post._solution), post.options)
    with pytest.raises(TypeError, match="not linear|linear in the observations"):
        other.recovery()

    keep = Space({"flux": FLUX[1:], "bias": SITES})
    with pytest.raises(ValueError, match="world's state.*'flux'.*\\(0, 'a'\\)"):
        post.recovery(problem.restrict(keep))
    daily = problem.aggregate(fips.aggregate.mean(OBS, by="site", blocks="co2"))
    with pytest.raises(ValueError, match="world's observations.*'co2'"):
        post.recovery(daily)
    with pytest.raises(TypeError, match="world must be a Problem"):
        post.recovery(post)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="truth must be a Vector"):
        post.recovery(truth=arrays.x0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="truth and the prior"):
        post.recovery(truth=Vector(np.ones(len(FLUX)), Space({"flux": FLUX})))
    with pytest.raises(ValueError, match="aggregation"):
        post.recovery(W=fips.aggregate.sum(Space({"flux": FLUX}), by="time"))
    for level in (0.0, 1.0, 1.5, "0.9"):
        with pytest.raises(ValueError, match="level is a probability between 0 and 1"):
            post.recovery(level=level)  # type: ignore[arg-type]


def test_an_error_with_no_spread_is_inside_or_not():
    """A total the data do not see, with a fixed truth, has std 0 and coverage 0 or 1."""
    arrays = World()
    H = arrays.H.copy()
    H[:, STATE.slice("bias")] = 0.0  # the observations see no bias
    S0 = np.diag(np.diag(arrays.S0))  # and the prior does not tie it to the flux
    problem = arrays.problem(
        forward=Operator(H, OBS, STATE), prior_cov=Covariance(S0, STATE)
    )
    post = fips.solve(problem)
    near = arrays.x0.copy()
    near[STATE.slice("bias")] += [0.1, 10.0]  # inside and far outside the interval
    table = post.recovery(truth=Vector(near, STATE)).xs("bias", level="block")
    np.testing.assert_array_equal(table["std"].to_numpy(), 0.0)
    np.testing.assert_array_equal(table["coverage"].to_numpy(), [1.0, 0.0])


def _warnings(caplog) -> list[str]:
    """The WARNING lines fips logged."""
    return [
        r.getMessage()
        for r in caplog.records
        if r.name.startswith("fips") and r.levelno == logging.WARNING
    ]


def test_a_variance_below_zero_by_roundoff_is_zero_and_below_that_nan(caplog):
    """Half the roundoff below zero is a standard deviation of 0; twice the roundoff below is NaN, with one warning."""
    scale = np.array([4.0, 4.0, 4.0, 4.0, 100.0])
    roundoff = _VARIANCE_RTOL * scale  # 1.5e-8 of the scale
    variance = np.array(
        [1.0, 0.0, -0.5 * roundoff[2], -2.0 * roundoff[3], -0.5 * roundoff[4]]
    )
    with caplog.at_level(logging.WARNING, logger="fips"):
        std = _std(variance, scale, "test variances")
    np.testing.assert_array_equal(std, [1.0, 0.0, 0.0, np.nan, 0.0])
    (line,) = _warnings(caplog)
    assert "1 of the 5 test variances are below zero" in line
    assert f"{-2.0 * roundoff[3]:.3g}" in line


def test_roundoff_is_what_a_solve_keeps_not_one_sum():
    """
    A variance 1e-12 of its scale below zero is roundoff: a solve of condition number 1e12 loses that much.

    A sum of products is good to a few ``eps`` (2e-16), but a posterior
    variance comes from a solve; measured (the next test's problem), the
    whitened form's is up to 800 ``eps`` of its scale below zero. An
    indefinite covariance gives variances 1e-6 of their scale below zero or
    more, which are not roundoff.
    """
    scale = np.ones(3)
    np.testing.assert_array_equal(
        _std(np.array([-1e-12, -1e-9, -1e-6]), scale, "variances"), [0.0, 0.0, np.nan]
    )


def test_an_ill_conditioned_problem_warns_nothing(caplog):
    """A Gaussian prior (rank deficient to roundoff) and a mismatch of condition number 1e12: digits lost, and only that is warned of."""
    rng = np.random.default_rng(1)
    n, m = 150, 100
    state = Space({"flux": pd.Index(np.arange(n, dtype=float), name="x")})
    observed = Space({"ch4": pd.Index(range(m), name="obs_id")})
    Q, _ = np.linalg.qr(rng.standard_normal((m, m)))
    S_z = (Q * np.logspace(0, -12, m)) @ Q.T
    H = rng.uniform(0, 1, (m, n)) * (rng.uniform(size=(m, n)) < 0.3)
    problem = Problem(
        prior=Vector(np.ones(n), state),
        prior_cov=fips.Gaussian("x", 37.5).with_std(2.0),
        obs=Vector(rng.standard_normal(m), observed),
        obs_cov=Covariance(0.5 * (S_z + S_z.T), observed),
        forward=Operator(H, observed, state),
    )
    totals = Operator(
        np.kron(np.eye(30), np.ones(5)),
        Space({"total": pd.Index(range(30), name="k")}),
        state,
    )
    with caplog.at_level(logging.WARNING, logger="fips"):
        for gamma in (1.0, 3.0):
            post = fips.solve(problem, gamma=gamma)
            for table in (post.recovery(), post.recovery(W=totals)):
                assert table[["std", "posterior_std"]].notna().all(axis=None)
    # the mismatch's condition number is the one thing to warn of, once per solve
    warned = _warnings(caplog)
    assert len(warned) == 2
    assert all("condition number" in message for message in warned)


def test_the_scale_bounds_every_covariance_with_those_variances():
    """``(sum_i |x_i| sigma_i)^2`` is at least ``|x|^T |S| |x|``, and is it for perfectly correlated errors."""
    rng = np.random.default_rng(3)
    S = _spd(rng, 6, 1.0)
    X = rng.standard_normal((6, 4))
    bound = _largest_variance(X, DenseOperator(S))
    terms = np.einsum("ik,ik->k", np.abs(X), np.abs(S) @ np.abs(X))
    assert (terms <= bound * (1 + 1e-12)).all()
    sigma = np.sqrt(np.diag(S))
    correlated = np.outer(sigma, sigma)
    np.testing.assert_allclose(
        np.einsum("ik,ik->k", np.abs(X), correlated @ np.abs(X)), bound, rtol=1e-12
    )
    np.testing.assert_allclose(_largest_variance(None, DenseOperator(S)), np.diag(S))


def test_recovery_of_a_prior_that_is_not_positive_semidefinite_is_nan(caplog):
    """
    #148: a total whose prior variance is negative is not reported as known exactly (std 0, coverage 1).

    ``Covariance(...)`` refuses such a matrix, but a difference of two
    covariances is not checked. Its posterior variance is -0.75: the standard
    deviations and the coverage are NaN, and both are logged.
    """
    rng = np.random.default_rng(5)
    n, m = 12, 6
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    q = Q[:, -1]
    state = Space({"flux": pd.Index(range(n), name="cell")})
    observed = Space({"ch4": pd.Index(range(m), name="obs_id")})
    positive = (Q * np.r_[np.linspace(1.0, 2.0, n - 1), 0.0]) @ Q.T
    positive = 0.5 * (positive + positive.T)
    prior_cov = Covariance._computed(positive - 0.3 * np.outer(q, q), state)
    problem = Problem(
        prior=Vector(np.zeros(n), state),
        prior_cov=prior_cov,
        obs=Vector(rng.standard_normal(m), observed),
        obs_cov=Covariance.diagonal(1.0, observed),
        forward=Operator(rng.standard_normal((m, n)), observed, state),
    )
    post = fips.solve(problem)
    W = Operator(q[None, :], Space({"total": pd.Index(["q"], name="combo")}), state)
    assert post.cov(W).variances.values[0] < -0.5
    with caplog.at_level(logging.WARNING, logger="fips"):
        table = post.recovery(W=W)
    assert table[["std", "posterior_std", "coverage"]].isna().all(axis=None)
    lines = _warnings(caplog)
    assert len(lines) == 2
    assert "1 of the 1 error variances" in lines[0]
    assert "1 of the 1 posterior variances" in lines[1]
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="fips"):
        each = post.recovery()  # each element's variance is positive
    assert not _warnings(caplog)
    assert each[["std", "posterior_std", "coverage"]].notna().all(axis=None)


def test_recovery_of_a_semidefinite_problem_warns_nothing(analytic_form, caplog):
    """
    Singular covariances (perfectly correlated cells, a bias known exactly) give totals of variance 0: roundoff, never a warning.

    The whitened form takes a semidefinite prior; the information form needs
    its square root, so there only the world's covariances are singular.
    """
    arrays = World()
    pairs = np.kron(np.eye(3), np.full((2, 2), 0.49))  # each time's two cells as one
    singular = np.block(
        [[pairs, np.zeros((6, 2))], [np.zeros((2, 6)), np.diag([0.0, 1.0])]]
    )
    by_site = np.kron(np.eye(2), np.full((4, 4), 0.25))  # one error per site
    obs_cov = np.block(
        [[by_site, np.zeros((8, 4))], [np.zeros((4, 8)), 0.5 * np.eye(4)]]
    )
    if analytic_form is analytic.Whitened:
        problem = arrays.problem(prior_cov=Covariance(singular, STATE))
    else:
        problem = arrays.problem()
    world = arrays.problem(
        prior_cov=Covariance(singular, STATE), obs_cov=Covariance(obs_cov, OBS)
    )
    post = fips.solve(problem)
    # each time's cell a minus cell b, and the bias known exactly
    rows = np.zeros((4, N))
    for t in range(3):
        rows[t, [2 * t, 2 * t + 1]] = [1.0, -1.0]
    rows[3, 6] = 1.0
    W = Operator(rows, Space({"combo": pd.Index(range(4), name="k")}), STATE)
    with caplog.at_level(logging.WARNING, logger="fips"):
        tables = [
            post.recovery(W=W),
            post.recovery(),
            post.recovery(world, W=W),
            post.recovery(world, truth=Vector(1.5 * arrays.x0, STATE), W=W),
        ]
    assert not _warnings(caplog)
    for table in tables:
        assert table[["std", "posterior_std", "coverage"]].notna().all(axis=None)
    # in the world, the differences and the bias have no prior spread
    in_world = tables[2]
    assert (in_world["std"] >= 0).all()


@pytest.mark.parametrize("form", ["whitened", "information"])
def test_recovery_allocates_nothing_n_by_n_or_m_by_m(form):
    """
    For an aggregation of k rows, recovery allocates nothing n x n or m x m.

    Whitened: n = 2,400 (a Kronecker prior) and m = 30, so one n x n array is
    46 MB; information: n = 30 and m = 2,400, so one m x m array is 46 MB.
    The world has its own forward operator and mismatch. The traced peak of
    ``recovery`` alone (after the solve, which holds the posterior's own
    arrays) must stay under half of one such array.
    """
    rng = np.random.default_rng(0)
    small = 30  # and the grid has 2,400 labels
    times = pd.date_range("2024-01-01", periods=48, freq="D")
    lats, lons = np.arange(10) * 0.1, np.arange(5) * 0.1
    grid = pd.MultiIndex.from_product([times, lats, lons], names=["time", "lat", "lon"])
    if form == "whitened":
        state = Space({"flux": grid})
        obs = Space({"conc": pd.RangeIndex(small, name="obs_id")})
        prior_cov = fips.Kronecker(
            fips.Exponential("time", "5D"),
            fips.Exponential(["lat", "lon"], 20.0, metric="haversine"),
        ).with_std(np.sqrt(0.5))
    else:
        state = Space({"flux": pd.RangeIndex(small, name="cell")})
        obs = Space({"conc": grid})
        prior_cov = Covariance.diagonal(0.5, state)
    n, m = len(state), len(obs)

    def problem(H, variance):
        return Problem(
            prior=Vector(rng.normal(size=n), state),
            prior_cov=prior_cov,
            obs=Vector(np.zeros(m), obs),
            obs_cov=Covariance.diagonal(variance, obs),
            forward=Operator(H, obs, state),
        )

    H = sp.random(m, n, density=0.05, random_state=1, format="csr")
    post = fips.solve(problem(H, 0.1))
    expected = analytic.Whitened if form == "whitened" else analytic.Information
    assert isinstance(post._solution, expected)
    if form == "whitened":
        assert isinstance(post.problem.prior_cov.data, KroneckerOperator)
    world = problem(sp.random(m, n, density=0.05, random_state=2, format="csr"), 0.4)
    k = 5
    W = Operator(
        sp.csr_array(rng.uniform(size=(k, n))),
        Space({"total": pd.RangeIndex(k, name="region")}),
        state,
    )
    too_big = max(n, m) ** 2 * 8
    tracemalloc.start()
    try:
        table = post.recovery(world, W=W)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert table.shape == (k, 7)
    assert peak < too_big / 2, (
        f"peak {peak / 1e6:.1f} MB; one {max(n, m)} x {max(n, m)} is {too_big / 1e6:.1f} MB"
    )


def test_recovery_of_a_truth_and_uncertainty_of_a_sparse_w_allocate_no_n_by_n_or_n_by_k():
    """
    ``recovery(truth=...)`` per element builds no ``n x n`` identity, and ``uncertainty(W)`` keeps a sparse ``W`` sparse for its roundoff scale.

    n = 4,000 and k = 400 per-cell totals, so one ``n x n`` array is 128 MB
    and one ``n x k`` is 13 MB; each call's traced peak must stay under half
    of the array it used to build.
    """
    n_t, n_c, m = 10, 400, 50
    n = n_t * n_c
    cells = pd.MultiIndex.from_product(
        [pd.RangeIndex(n_t, name="t"), pd.RangeIndex(n_c, name="cell")]
    )
    prior = Vector.from_series(pd.Series(1.0, index=cells), block="flux")
    obs = Vector.from_series(
        pd.Series(0.0, index=pd.RangeIndex(m, name="obs_id")), block="co2"
    )
    H = np.random.default_rng(0).uniform(0, 1, (m, n))
    post = fips.solve(
        Problem(
            prior=prior,
            prior_cov=fips.Independent().with_std(0.5),
            obs=obs,
            obs_cov=fips.Independent().with_std(1.0),
            forward=Operator(H, obs.space, prior.space),
        )
    )
    W = fips.aggregate.sum(prior.space, by="cell")
    _ = post.variances, post.cov(W)  # the posterior's own outputs, kept
    for call, too_big in [
        (lambda: post.recovery(truth=prior), n * n * 8),
        (lambda: post.uncertainty(W), n * len(W.rows) * 8),
    ]:
        tracemalloc.start()
        try:
            call()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < too_big / 2, f"peak {peak / 1e6:.1f} MB"


# ---------------------------------------------------------------------------
# Posterior.trials: the loop as a method
# ---------------------------------------------------------------------------


def _assert_summary_matches(table: pd.DataFrame, exact: pd.DataFrame) -> None:
    """Hold the trial table's bias, spread and coverage to the exact table within STANDARD_ERRORS."""
    by = [name for name in table.index.names if name != "trial"]
    error = table["estimate"] - table["truth"]
    mean = error.groupby(level=by, sort=False, dropna=False).mean().to_numpy()
    spread = error.groupby(level=by, sort=False, dropna=False).std().to_numpy()
    n = table.index.get_level_values("trial").nunique()
    bias, std = exact["bias"].to_numpy(), exact["std"].to_numpy()
    np.testing.assert_array_less(
        np.abs(mean - bias), STANDARD_ERRORS * spread / np.sqrt(n)
    )
    np.testing.assert_array_less(
        np.abs(spread - std), STANDARD_ERRORS * std / np.sqrt(2 * (n - 1))
    )
    inside = error.abs() <= norm.ppf(0.975) * table["posterior_std"]
    frequency = inside.groupby(level=by, sort=False, dropna=False).mean().to_numpy()
    p = exact["coverage"].to_numpy()
    np.testing.assert_array_less(
        np.abs(frequency - p), STANDARD_ERRORS * np.sqrt(p * (1 - p) / n) + 1e-12
    )


def test_trials_is_the_loop_draw_for_draw(analytic_form):
    """``post.trials`` gives what the loop of ``simulate`` and ``with_data`` gives on the same seed, row for row."""
    arrays = World()
    post = fips.solve(arrays.problem())
    world = _misspecified_world(arrays)
    W = _flux_totals()
    table = post.trials(world, 5, rng=3, W=W)
    assert table.index.names == ["trial", *W.rows.index.names]
    assert list(table.columns) == [
        "truth",
        "estimate",
        "posterior_std",
        "lower",
        "upper",
        "reduced_chi2",
    ]
    rng = np.random.default_rng(3)
    for i in range(5):
        x, z = world.simulate(rng)
        trial = post.with_data(z)
        row = table.xs(i, level="trial")
        assert row.index.equals(W.rows.index)
        np.testing.assert_allclose(row["truth"], (W @ x).values, rtol=1e-12)
        np.testing.assert_allclose(
            row["estimate"], (W @ trial.estimate).values, rtol=1e-12
        )
        np.testing.assert_allclose(row["reduced_chi2"], trial.reduced_chi2, rtol=1e-12)
        interval = trial.uncertainty(
            W
        )  # the trial's own interval, as uncertainty gives it
        for end in ("lower", "upper"):
            np.testing.assert_allclose(row[end], interval[end], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        table.xs(0, level="trial")["posterior_std"],
        np.sqrt(post.cov(W).variances.values),
        rtol=1e-12,
    )
    each = post.trials(world, 2, rng=3)  # one row per state element
    assert each.index.names == ["trial", *STATE.index.names]
    assert len(each) == 2 * N
    assert each.xs(0, level="trial").index.equals(STATE.index)
    pd.testing.assert_frame_equal(
        post.trials(world, 5, rng=3, W=W), table
    )  # a seed repeats


def test_trials_summarizes_to_recovery(analytic_form):
    """The trials' bias, spread and coverage are ``recovery``'s within their standard errors, with and without W."""
    arrays = World()
    post = fips.solve(arrays.problem(), gamma=2.0)
    W = _flux_totals()
    for world in (None, _misspecified_world(arrays)):
        for aggregation in (None, W):
            table = post.trials(world, TRIALS, rng=4, W=aggregation)
            _assert_summary_matches(table, post.recovery(world, W=aggregation))
    at_one = fips.solve(arrays.problem()).trials(None, TRIALS, rng=4)  # gamma 1
    assert np.isclose(
        at_one["reduced_chi2"].groupby(level="trial").first().mean(),
        1.0,
        atol=STANDARD_ERRORS * np.sqrt(2.0 / M) / np.sqrt(TRIALS),
    )


def test_trials_takes_a_function_world_and_other_labels(analytic_form):
    """A function world and ``W_world``: the table summarizes to ``recovery`` across labels, and a seed pairs two posteriors."""
    arrays = World()
    world = arrays.problem()
    annual, W, W_world = _annual_inversion_of(world)
    post = fips.solve(annual)

    def make(rng):
        return world.simulate(rng)

    table = post.trials(make, TRIALS, rng=6, W=W, W_world=W_world)
    _assert_summary_matches(table, post.recovery(world, W=W, W_world=W_world))
    other = post.with_gamma(0.5).trials(make, 5, rng=6, W=W, W_world=W_world)
    first = table[table.index.get_level_values("trial") < 5]
    pd.testing.assert_series_equal(other["truth"], first["truth"])  # the same worlds
    assert not np.allclose(
        other["estimate"], first["estimate"]
    )  # another inversion of them


def test_trials_refuses_what_it_cannot_run():
    """A bad count, a world that is neither, a world that returns arrays, and labels that do not add up raise."""
    arrays = World()
    problem = arrays.problem()
    post = fips.solve(problem)
    W = _flux_totals()
    for n in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            post.trials(n=n)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="world is a Problem"):
        post.trials(3, 1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="two Vectors"):
        post.trials(lambda rng: (arrays.x0, arrays.z), 1)  # type: ignore[arg-type,return-value]
    with pytest.raises(ValueError, match="W_world needs W"):
        post.trials(problem, 1, W_world=W)
    with pytest.raises(TypeError, match="W_world is an Operator"):
        post.trials(problem, 1, W=W, W_world=3)  # type: ignore[arg-type]
    daily = problem.aggregate(fips.aggregate.mean(OBS, by="site", blocks="co2"))
    with pytest.raises(ValueError, match="new observations"):
        post.trials(daily, 1)
    annual, W_annual, W_world = _annual_inversion_of(problem)
    post_annual = fips.solve(annual)
    with pytest.raises(ValueError, match="give W on the posterior's state and W_world"):
        post_annual.trials(problem, 1)
    with pytest.raises(ValueError, match="columns of W_world"):
        post_annual.trials(problem, 1, W=W_annual, W_world=W_annual)


class _DataScaled:
    """
    A solution like the analytic one, whose posterior depends on the data.

    It claims no ``estimate_is_linear``, and scales the analytic variances by
    ``1 + mean|z|`` of the problem's observations: what a bounded method's
    posterior does when more cells reach a bound for some data than for
    others. ``with_data`` gives another such solution, scaled by its own data.
    """

    def __init__(self, inner, problem):
        self._inner = inner
        self._scale = 1.0 + float(np.abs(problem.obs.values).mean())

    def __getattr__(self, name):
        if name == "estimate_is_linear":
            raise AttributeError(name)
        return getattr(self._inner, name)

    def variances(self):
        return self._scale * self._inner.variances()

    def cov(self, W=None):
        return self._scale * self._inner.cov(W)

    def with_data(self, problem):
        return _DataScaled(self._inner.with_data(problem), problem)


def _bounded_posterior(draws: int) -> Posterior:
    """A ``"bounded"`` posterior of six elements, three observations and few draws: its own checks warn."""
    state = Space({"flux": pd.Index(list("abcdef"), name="cell")})
    obs = Space({"co2": pd.RangeIndex(3, name="obs_id")})
    H = np.random.default_rng(1).uniform(0, 1, (3, 6))
    problem = Problem(
        prior=Vector(np.full(6, 0.2), state),
        prior_cov=fips.Independent().with_std(0.5),
        obs=Vector([-0.4, 0.1, -0.2], obs),
        obs_cov=fips.Independent().with_std(0.1),
        forward=Operator(H, obs, state),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fips.FipsWarning)
        return fips.solve(problem, "bounded", lower=0.0, draws=draws, seed=0)


def test_trials_warn_once_of_the_trials_own_warnings(caplog):
    """Each trial's posterior checks its draws; trials gives one warning that counts the trials that warned, and logs each trial's own at INFO."""
    post = _bounded_posterior(60)
    with (
        caplog.at_level("INFO", logger="fips"),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        post.trials(n=10, rng=0)
    ours = [w for w in caught if issubclass(w.category, fips.FipsWarning)]
    assert len(ours) == 1
    assert "of the 10 trials warned of their own posterior" in str(ours[0].message)
    assert any(
        r.levelname == "INFO" and "mix slowly" in r.getMessage() for r in caplog.records
    )


def test_each_trial_draws_from_its_own_seed():
    """Trials of the same data still differ in their draws: each trial's sampler has its own seed, made from the method's and the trial's number, so the trials' Monte Carlo errors are independent."""
    post = _bounded_posterior(200)
    truth, obs = post.problem.prior, post.problem.obs
    table = post.trials(lambda rng: (truth, obs), n=4, rng=0)
    spread = table["posterior_std"].groupby(level="cell").nunique()
    assert (spread == 4).all()
    again = post.trials(lambda rng: (truth, obs), n=4, rng=0)
    pd.testing.assert_frame_equal(table, again)


@pytest.mark.parametrize("method", ["bounded", "gauss_newton"])
def test_trials_of_a_method_that_returned_the_analytic_solution(method, analytic_form):
    """With no finite bound, or a linear forward operator, the method returns the analytic solution (either form), which draws nothing: trials passes it the seed its options have, and it is ignored."""
    state = Space({"x": pd.RangeIndex(4, name="i")})
    obs = Space({"z": pd.RangeIndex(6, name="j")})
    rng = np.random.default_rng(0)
    problem = Problem(
        prior=Vector(np.zeros(4), state),
        prior_cov=fips.Independent().with_std(1.0),
        obs=Vector(rng.standard_normal(6), obs),
        obs_cov=fips.Independent().with_std(0.5),
        forward=Operator(rng.standard_normal((6, 4)), obs, state),
    )
    post = fips.solve(problem, method)
    assert isinstance(post._solution, analytic_form)
    pd.testing.assert_frame_equal(
        post.trials(n=2, rng=0), fips.solve(problem).trials(n=2, rng=0)
    )


def test_trials_reports_each_trials_own_posterior_std_unless_the_method_is_linear():
    """A method not linear in the data claims its spread trial by trial; a linear one claims one for all."""
    arrays = World()
    problem = arrays.problem()
    linear = fips.solve(problem)
    post = Posterior(problem, _DataScaled(linear._solution, problem), linear.options)
    assert not getattr(post._solution, "estimate_is_linear", False)
    world = _misspecified_world(arrays)
    W = _flux_totals()
    for aggregation in (None, W):
        table = post.trials(world, 5, rng=3, W=aggregation)
        std = table["posterior_std"]
        by = [name for name in table.index.names if name != "trial"]
        assert (std.groupby(level=by, dropna=False).nunique() == 5).all()
        rng = np.random.default_rng(3)
        for i in range(5):
            trial = post.with_data(world.simulate(rng)[1])
            variances = (
                trial.variances
                if aggregation is None
                else trial.cov(aggregation).variances
            )
            np.testing.assert_allclose(
                std.xs(i, level="trial"), np.sqrt(variances.values), rtol=1e-12
            )
        # the analytic method, linear in the data, claims the one spread in every trial
        constant = linear.trials(world, 5, rng=3, W=aggregation)["posterior_std"]
        assert (constant.groupby(level=by, dropna=False).nunique() == 1).all()

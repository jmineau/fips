"""
Tests for ``fips.hierarchical``: the covariance hyperparameters drawn from their posterior, and the state at each draw.

How it is held to being right:

1. **Quadrature.** One hyperparameter on a tiny problem: the posterior of the
   hyperparameter, ``p(s) p(z | s)`` on a fine grid with the evidence of a fresh
   solve at each point, gives the hyperparameter's mean, std and 5% and 95%
   quantiles, and the state's mixed mean and variance (the law of total
   variance). The chain's draws match them within four Monte Carlo standard
   errors (from the chain's effective sample size), on the general path and
   on the fast path.
2. **Two wrong variants fail the same checks**: a chain with no
   accept/reject step, and the state drawn at the hyperparameters' mode instead of
   each draw's hyperparameters.
3. **The fast path is the general path**: its evidence equals the scaled
   problem's ``log_evidence`` in both forms, and with the same seed the two
   paths give the same chain and the same draws of the state.
4. **The priors**: their densities against SciPy's, the map to unbounded
   coordinates and its Jacobian.
5. **The chains**: they start apart, each tunes its own proposal, a run
   whose chains have not forgotten their starts warns (and a run on the same
   problem with a burn-in does not), and reading an aggregate they disagree
   on or an interval from too few draws warns.
6. Seeds reproduce, the result pickles, labels and refusals.

A slow test: simulation-based calibration. Worlds draw the hyperparameters from
their priors, then the state, then the data; the rank of the true hyperparameters
among the draws is uniform over the worlds, and a total's 90% interval holds
the truth in 90% of them.
"""

import math
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.integrate import trapezoid

import fips
import fips._hierarchical
from fips._draws import _diagnostics
from fips._hierarchical import _Scales
from fips.covariance import CorrelationModel
from fips.distributions import HalfNormal, LogNormal, Uniform
from fips.methods import _shared
from tests.helpers import correlated_problem


def every_draw(result, **kwargs):
    """Return all the kept draws of the state of a hierarchical result."""
    return result.sample(len(result.hyperparameters), **kwargs)


def _world(n=3, m=4, seed=0, std=1.5, noise=0.5):
    """A tiny problem: `n` cells, `m` observations, data from a truth of std `std`."""
    rng = np.random.default_rng(seed)
    cells = fips.Space({"flux": pd.Index([f"c{i}" for i in range(n)], name="cell")})
    observed = fips.Space({"ch4": pd.RangeIndex(m, name="obs_id")})
    H = fips.Operator(rng.uniform(0.2, 1.0, (m, n)), observed, cells)
    prior = fips.Vector(np.ones(n), cells, name="prior")
    truth = prior.values + std * rng.standard_normal(n)
    obs = fips.Vector(H.dense() @ truth + noise * rng.standard_normal(m), observed)
    return prior, obs, H


PRIOR, OBS, H = _world()
PRIOR_STD = LogNormal(0.0, 0.7)


def build_tiny(s):
    """The tiny problem at prior std ``s["std"]`` (top level, so a result pickles)."""
    return fips.Problem(
        prior=PRIOR,
        prior_cov=fips.Independent().with_std(s["std"]),
        obs=OBS,
        obs_cov=fips.Independent().with_std(0.5),
        forward=H,
    )


def _quadrature():
    """The hyperparameter's posterior on a grid of log s, and the state's mixed mean and variance."""
    u = np.linspace(-5.0, 5.0, 1201) * PRIOR_STD.sigma + PRIOR_STD.mu
    log_post = np.empty(len(u))
    means, variances = [], []
    for k, uk in enumerate(u):
        post = fips.solve(build_tiny({"std": math.exp(uk)}))
        log_post[k] = PRIOR_STD._log_density_unbounded(uk) + post.log_evidence
        means.append(post.estimate.values)
        variances.append(post.variances.values)
    weights = np.exp(log_post - log_post.max())
    weights /= trapezoid(weights, u)
    s = np.exp(u)
    cdf = np.concatenate(
        [[0.0], np.cumsum(0.5 * (weights[1:] + weights[:-1]) * np.diff(u))]
    )
    means, variances = np.array(means), np.array(variances)
    mean_x = trapezoid(weights[:, None] * means, u, axis=0)
    var_x = trapezoid(weights[:, None] * (variances + (means - mean_x) ** 2), u, axis=0)
    mean_s = trapezoid(weights * s, u)
    return {
        "mean": mean_s,
        "std": math.sqrt(trapezoid(weights * (s - mean_s) ** 2, u)),
        "q05": float(np.exp(np.interp(0.05, cdf, u))),
        "q95": float(np.exp(np.interp(0.95, cdf, u))),
        "mean_x": mean_x,
        "var_x": var_x,
    }


@pytest.fixture(scope="module")
def exact():
    """The quadrature, computed once."""
    return _quadrature()


def _setting_errors(draws, ess, exact):
    """Each check of the hyperparameter's draws, in Monte Carlo standard errors (ESS from the correct chain)."""
    se_mean = exact["std"] / math.sqrt(ess)
    errors = {
        "mean": (draws.mean() - exact["mean"]) / se_mean,
        # the std of a lognormal-like posterior: its SE, roughly that of a normal's, times 2 for the skew
        "std": (draws.std() - exact["std"])
        / (2.0 * exact["std"] / math.sqrt(2.0 * ess)),
    }
    for q in ("q05", "q95"):
        p = 0.05 if q == "q05" else 0.95
        errors[q] = (np.mean(draws < exact[q]) - p) / math.sqrt(p * (1 - p) / ess)
    return errors


def _state_errors(states, ess, exact):
    """The state's mixed mean and variance, each element in Monte Carlo standard errors."""
    var = exact["var_x"]
    mean_err = (states.mean(axis=1) - exact["mean_x"]) / np.sqrt(var / ess)
    var_err = (states.var(axis=1, ddof=1) - var) / (var * math.sqrt(2.0 / ess) * 1.5)
    return np.concatenate([mean_err, var_err])


@pytest.mark.parametrize("path", ["general", "fast"])
def test_the_setting_and_the_state_match_quadrature(path, exact):
    if path == "general":
        result = fips.hierarchical(build_tiny, {"std": PRIOR_STD}, draws=3000, seed=1)
        draws = result.hyperparameters["std"].values
    else:
        problem = build_tiny({"std": 1.0})
        result = fips.hierarchical(
            problem, {"prior_scale": PRIOR_STD}, draws=20000, seed=1
        )
        draws = result.hyperparameters["prior_scale"].values
    ess = float(result.hyperparameter_diagnostics["ess_bulk"].iloc[0])
    assert ess > 0.1 * len(draws)
    assert 0.2 < result.acceptance < 0.5
    errors = _setting_errors(draws, ess, exact)
    assert all(abs(e) < 4.0 for e in errors.values()), errors
    states = every_draw(result).values
    assert np.all(np.abs(_state_errors(states, ess, exact)) < 4.0)
    # the result's own summaries are those of the draws
    np.testing.assert_allclose(result.estimate.values, states.mean(axis=1))
    np.testing.assert_allclose(result.variances.values, states.var(axis=1, ddof=1))


def test_a_chain_with_no_accept_reject_step_fails_quadrature(exact, monkeypatch):
    """The wrong variant: every proposal accepted (where the posterior has a density), a random walk, not the posterior."""
    monkeypatch.setattr(
        fips._hierarchical, "_accept", lambda log_ratio, rng: math.isfinite(log_ratio)
    )
    problem = build_tiny({"std": 1.0})
    result = fips.hierarchical(problem, {"prior_scale": PRIOR_STD}, draws=4000, seed=1)
    errors = _setting_errors(
        result.hyperparameters["prior_scale"].values, 1000.0, exact
    )
    assert max(abs(e) for e in errors.values()) > 10.0, errors


def test_the_state_drawn_at_the_mode_fails_the_law_of_total_variance(exact):
    """
    The wrong variant: the state's draws at the hyperparameters' mode leave out the hyperparameters' uncertainty.

    Its 20,000 draws are independent, so their standard errors are their own
    (about 1% of a variance); the mixed variance is about 30% larger.
    """
    problem = build_tiny({"std": 1.0})
    result = fips.hierarchical(problem, {"prior_scale": PRIOR_STD}, draws=4000, seed=1)
    at_mode = result.at(result.mode).sample(20000, rng=2).values
    errors = _state_errors(at_mode, 20000.0, exact)
    assert np.max(np.abs(errors)) > 10.0
    # the mixture's variance is the larger, in every cell
    assert np.all(result.variances.values > at_mode.var(axis=1))


# -- the fast path ------------------------------------------------------------


@pytest.mark.parametrize(("n", "m"), [(12, 20), (20, 12)])
@pytest.mark.parametrize(
    "values",
    [
        {"prior_scale": 1.0, "obs_scale": 1.0},
        {"prior_scale": 2.3, "obs_scale": 0.4},
        {"prior_scale": 0.3, "gamma": 5.0},
        {"obs_scale": 3.0},
    ],
)
def test_the_fast_evidence_is_the_scaled_problems(n, m, values):
    problem = correlated_problem(n, m)
    target = _Scales(problem)
    expected_form = _shared.Information if n < m else _shared.Whitened
    assert isinstance(target.factors, expected_form)
    log_evidence, _ = target.evaluate(values)
    scaled = target.posterior(values)
    assert log_evidence == pytest.approx(scaled.log_evidence, rel=1e-10)
    s = values.get("prior_scale", 1.0)
    o = values.get("obs_scale", 1.0)
    np.testing.assert_allclose(
        scaled.problem.prior_cov.dense(), s * s * problem.prior_cov.dense(), rtol=1e-14
    )
    np.testing.assert_allclose(
        scaled.problem.obs_cov.dense(), o * o * problem.obs_cov.dense(), rtol=1e-14
    )
    assert scaled.options.gamma == values.get("gamma", 1.0)


@pytest.mark.parametrize(
    "values",
    [{"gamma": 4.0}, {"prior_scale": 0.7, "gamma": 3.0}, {"obs_scale": 2.0}],
)
def test_at_gives_the_posterior_a_sweep_gives(values):
    """`Hierarchical.at` keeps gamma as gamma: its options, misfits and `with_gamma` are `Sweep.at`'s."""
    problem = correlated_problem(6, 9)
    run = fips.hierarchical(
        problem,
        {name: LogNormal(0.0, 1.0) for name in values},
        draws=300,
        burn_in=100,
        seed=4,
    )
    grid = fips.sweep(problem, {name: [value] for name, value in values.items()})
    label = tuple(values.values()) if len(values) > 1 else next(iter(values.values()))
    at, member = run.at(values), grid.at(label)
    assert at.options.gamma == member.options.gamma
    assert at.summary["gamma"].tolist() == member.summary["gamma"].tolist()
    for name in ["data_misfit", "state_misfit", "chi2", "log_evidence"]:
        assert getattr(at, name) == pytest.approx(getattr(member, name), rel=1e-10)
    np.testing.assert_allclose(at.estimate.values, member.estimate.values, rtol=1e-10)
    assert at.with_gamma(2.0).data_misfit == pytest.approx(
        member.with_gamma(2.0).data_misfit, rel=1e-10
    )


def test_at_gamma_is_solves_gamma():
    problem = correlated_problem(6, 9)
    run = fips.hierarchical(
        problem, {"gamma": LogNormal(0.0, 1.0)}, draws=300, burn_in=100, seed=4
    )
    at, solved = run.at({"gamma": 4.0}), fips.solve(problem, gamma=4.0)
    assert at.options.gamma == solved.options.gamma == 4.0
    assert at.data_misfit == pytest.approx(solved.data_misfit, rel=1e-10)
    assert at.with_gamma(2.0).data_misfit == pytest.approx(
        solved.with_gamma(2.0).data_misfit, rel=1e-10
    )


@pytest.mark.parametrize(("n", "m"), [(12, 20), (20, 12)])
def test_the_fast_path_gives_the_general_paths_chain_and_draws(n, m):
    """The same seed: the same hyperparameters and the same draws of the state, to the optimizer's tolerance."""
    problem = correlated_problem(n, m)

    def build(s):
        return fips.solve(
            fips.Problem(
                problem.prior,
                problem.prior_cov * s["prior_scale"] ** 2,
                problem.obs,
                problem.obs_cov,
                problem.forward,
            ),
            gamma=s["gamma"],
        )

    priors = {"prior_scale": LogNormal(0.0, 1.0), "gamma": LogNormal(0.0, 1.0)}
    fast = fips.hierarchical(problem, priors, draws=300, burn_in=100, seed=4)
    general = fips.hierarchical(build, priors, draws=300, burn_in=100, seed=4)
    np.testing.assert_allclose(fast.mode.values, general.mode.values, rtol=1e-4)
    np.testing.assert_allclose(
        fast.hyperparameters.values, general.hyperparameters.values, rtol=1e-3
    )
    assert fast.acceptance == general.acceptance
    scale = np.sqrt(fast.variances.values)
    np.testing.assert_allclose(
        every_draw(fast).values / scale[:, None],
        every_draw(general).values / scale[:, None],
        atol=1e-3,
    )


def test_the_fast_path_refuses_other_hyperparameters():
    problem = build_tiny({"std": 1.0})
    with pytest.raises(ValueError, match="'length'"):
        fips.hierarchical(problem, {"length": LogNormal()})
    with pytest.raises(ValueError, match="give one"):
        fips.hierarchical(problem, {"obs_scale": LogNormal(), "gamma": LogNormal()})


# -- the priors ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("prior", "reference"),
    [
        (LogNormal(0.4, 0.7), stats.lognorm(0.7, scale=math.exp(0.4))),
        (HalfNormal(2.5), stats.halfnorm(scale=2.5)),
        (Uniform(1.0, 4.0), stats.uniform(1.0, 3.0)),
    ],
)
def test_the_priors_densities_and_maps(prior, reference):
    for x in reference.ppf([0.01, 0.2, 0.5, 0.8, 0.99]):
        assert prior.logpdf(float(x)) == pytest.approx(reference.logpdf(x), rel=1e-12)
        u = prior._to_unbounded(float(x))
        assert prior._from_unbounded(u) == pytest.approx(x, rel=1e-12)
        # the density of u is that of x times |dx/du|, by a central difference
        h = 1e-6
        dxdu = (prior._from_unbounded(u + h) - prior._from_unbounded(u - h)) / (2 * h)
        assert prior._log_density_unbounded(u) == pytest.approx(
            reference.logpdf(x) + math.log(dxdu), abs=1e-7
        )
    assert prior.median == pytest.approx(reference.median(), rel=1e-12)
    draws = prior.sample(20000, rng=0)
    assert stats.kstest(draws, reference.cdf).pvalue > 1e-3
    assert prior.logpdf(-1.0) == -math.inf


@pytest.mark.parametrize(
    "make",
    [
        lambda: LogNormal(0.0, 0.0),
        lambda: LogNormal(math.inf, 1.0),
        lambda: HalfNormal(-1.0),
        lambda: Uniform(2.0, 1.0),
    ],
    ids=[
        "lognormal-sigma-0",
        "lognormal-mu-inf",
        "halfnormal-negative",
        "uniform-reversed",
    ],
)
def test_a_prior_refuses_bad_parameters(make):
    with pytest.raises(ValueError):
        make()


# -- the result ---------------------------------------------------------------


@pytest.fixture(scope="module")
def result():
    """A general-path result on the tiny problem."""
    return fips.hierarchical(build_tiny, {"std": PRIOR_STD}, draws=400, burn_in=100)


def test_seeds_reproduce(result):
    again = fips.hierarchical(build_tiny, {"std": PRIOR_STD}, draws=400, burn_in=100)
    pd.testing.assert_frame_equal(result.hyperparameters, again.hyperparameters)
    pd.testing.assert_frame_equal(every_draw(result), every_draw(again))
    other = fips.hierarchical(
        build_tiny, {"std": PRIOR_STD}, draws=400, burn_in=100, seed=1
    )
    assert not np.allclose(result.hyperparameters.values, other.hyperparameters.values)


def test_the_result_pickles(result):
    loaded = pickle.loads(pickle.dumps(result))
    pd.testing.assert_frame_equal(loaded.hyperparameters, result.hyperparameters)
    pd.testing.assert_frame_equal(every_draw(loaded), every_draw(result))
    assert loaded.at(result.mode).log_evidence == pytest.approx(
        result.at(result.mode).log_evidence, rel=1e-12
    )
    fast = fips.hierarchical(
        build_tiny({"std": 1.0}), {"prior_scale": PRIOR_STD}, draws=50
    )
    pd.testing.assert_frame_equal(
        every_draw(pickle.loads(pickle.dumps(fast))), every_draw(fast)
    )


def test_the_results_labels_and_aggregates(result):
    total = fips.aggregate.sum(
        PRIOR.space,
        by=pd.Series("all", index=PRIOR.space.select("flux"), name="region"),
    )
    assert list(result.hyperparameters.columns) == ["std"]
    assert result.hyperparameters.index.names == ["chain", "draw"]
    assert list(result.hyperparameters.index.get_level_values("chain").unique()) == [
        0,
        1,
        2,
        3,
    ]
    draws = result.sample(100, rng=0)
    assert draws.shape == (3, 100)
    assert draws.index.equals(PRIOR.index)
    assert draws.columns.is_unique and draws.columns.is_monotonic_increasing
    # a column is the draw made at its row of the hyperparameters
    np.testing.assert_array_equal(
        draws.values, every_draw(result).loc[:, draws.columns].values
    )
    pd.testing.assert_frame_equal(draws, result.sample(100, rng=0))
    assert not draws.columns.equals(result.sample(100, rng=1).columns)
    assert every_draw(result).columns.equals(result.hyperparameters.index)
    totals = every_draw(result, W=total)
    np.testing.assert_allclose(
        totals.values, every_draw(result).values.sum(axis=0, keepdims=True)
    )
    assert result.cov(total).dense()[0, 0] == pytest.approx(totals.values.var(ddof=1))
    np.testing.assert_allclose(result.cov().dense(), np.cov(every_draw(result).values))
    table = result.uncertainty(total, level=0.9)
    assert list(table.columns) == [
        "estimate",
        "mean",
        "posterior_std",
        "lower",
        "upper",
    ]
    pd.testing.assert_series_equal(table["mean"], table["estimate"], check_names=False)
    np.testing.assert_allclose(table["mean"], totals.values.mean(axis=1), rtol=1e-12)
    np.testing.assert_array_equal(result.mean.values, result.estimate.values)
    assert result.mean.space == result.estimate.space
    assert list(result.uncertainty().columns)[:2] == ["estimate", "mean"]
    assert table["lower"].iloc[0] == pytest.approx(np.quantile(totals.values, 0.05))
    assert result.estimate.space == PRIOR.space
    assert "Hierarchical(hyperparameters=['std']" in repr(result)
    with pytest.raises(ValueError, match="kept"):
        result.sample(401)
    with pytest.raises(ValueError, match="missing"):
        result.at({})
    with pytest.raises(TypeError):
        result.cov(np.ones((1, 3)))  # pyrefly: ignore[bad-argument-type]


def test_a_built_state_in_another_order_is_put_in_the_first_problems():
    """
    A function that returns the prior in another order at some hyperparameters: each draw is put in the order of the first problem built, at the priors' medians.

    The prior means are 0, 10 and 20, far apart next to their std, so a draw
    put in the wrong order would move a cell's mean by 10.
    """
    distinct = fips.Vector([0.0, 10.0, 20.0], PRIOR.space)
    reversed_prior = fips.Vector(
        distinct.values[::-1], fips.Space({"flux": PRIOR.space.select("flux")[::-1]})
    )

    rng = np.random.default_rng(5)
    truth = distinct.values + rng.standard_normal(3)
    obs = fips.Vector(H.dense() @ truth + 0.5 * rng.standard_normal(4), OBS.space)

    def build(s, prior=distinct):
        return fips.Problem(
            prior,
            fips.Independent().with_std(s["std"]),
            obs,
            fips.Independent().with_std(0.5),
            H,
        )

    def mixed(s):
        return build(s, reversed_prior if s["std"] > 1.0 else distinct)

    plain = fips.hierarchical(build, {"std": PRIOR_STD}, draws=400, burn_in=50)
    reordered = fips.hierarchical(mixed, {"std": PRIOR_STD}, draws=400, burn_in=50)
    np.testing.assert_allclose(
        reordered.hyperparameters.values, plain.hyperparameters.values, rtol=1e-4
    )
    assert (reordered.hyperparameters["std"] > 1.0).any() and (
        reordered.hyperparameters["std"] < 1.0
    ).any()
    assert every_draw(reordered).index.equals(PRIOR.index)
    np.testing.assert_allclose(
        reordered.estimate.values, plain.estimate.values, atol=0.5
    )


@pytest.mark.parametrize(
    ("build", "hyperparameters", "error", "match"),
    [
        (build_tiny, {}, ValueError, "empty"),
        (
            build_tiny,
            {"std": stats.lognorm(1.0)},
            TypeError,
            "prior of hyperparameter 'std'",
        ),
        (3.0, {"std": PRIOR_STD}, TypeError, "build is a function"),
        (lambda s: 1.0, {"std": PRIOR_STD}, TypeError, "returned float"),
        (
            lambda s: fips.solve(build_tiny(s), "bounded", lower=0.0),
            {"std": PRIOR_STD},
            TypeError,
            "BoundedOptions",
        ),
    ],
    ids=["empty", "scipy-prior", "a-number", "returns-a-float", "bounded"],
)
def test_refusals(build, hyperparameters, error, match):
    with pytest.raises(error, match=match):
        fips.hierarchical(build, hyperparameters, draws=10, burn_in=0)


def test_a_covariance_that_is_not_positive_semidefinite_has_zero_density():
    """#469: a hyperparameter whose prior reaches past the correlation's bound is never kept where `build` makes a matrix that is not a covariance."""
    state = fips.Space({"x": pd.Index(["a", "b"], name="cell")})
    obs = fips.Space({"z": pd.RangeIndex(3, name="obs")})
    H = fips.Operator(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), obs, state)

    def build(h):
        rho = h["rho"]
        return fips.Problem(
            fips.Vector(np.zeros(2), state),
            fips.Covariance(np.array([[1.0, rho], [rho, 1.0]]), state),
            fips.Vector([0.5, -0.3, 0.4], obs),
            fips.Independent().with_std(0.3),
            H,
        )

    result = fips.hierarchical(
        build, {"rho": Uniform(-1.5, 1.5)}, draws=200, burn_in=100, seed=0
    )
    assert (result.hyperparameters["rho"].abs() < 1.0).all()


def test_a_custom_correlation_that_is_not_positive_semidefinite_has_zero_density():
    """#515: a custom model whose matrix is not positive semidefinite at some hyperparameters is stepped past, as a matrix given to `Covariance` is."""

    @dataclass(frozen=True, init=False)
    class Equal(CorrelationModel):
        """Every two labels correlated by `a`: positive semidefinite only for ``a >= -1/(n-1)``."""

        a: float

        def __init__(self, a):
            object.__setattr__(self, "a", float(a))
            object.__setattr__(self, "levels", ())

        def correlation(self, coords):
            n = len(coords)
            return (1 - self.a) * np.eye(n) + self.a * np.ones((n, n))

    state = fips.Space({"x": pd.Index(list("abcd"), name="cell")})
    obs = fips.Space({"z": pd.RangeIndex(6, name="obs")})
    rng = np.random.default_rng(0)
    H = fips.Operator(rng.standard_normal((6, 4)), obs, state)
    z = fips.Vector(rng.standard_normal(6), obs)

    def build(h):
        return fips.Problem(
            fips.Vector(np.zeros(4), state),
            Equal(h["a"]).with_std(1.0),
            z,
            fips.Independent().with_std(1.0),
            H,
        )

    result = fips.hierarchical(
        build, {"a": Uniform(-0.9, 0.9)}, draws=40, burn_in=20, chains=1, seed=0
    )
    assert (result.hyperparameters["a"] >= -1 / 3).all()


@pytest.mark.parametrize(
    ("name", "value"), [("draws", 0), ("burn_in", -1), ("chains", 0), ("seed", 1.5)]
)
def test_counts_are_checked(name, value):
    with pytest.raises(ValueError, match=name):
        fips.hierarchical(build_tiny, {"std": PRIOR_STD}, **{name: value})
    with pytest.raises(ValueError, match="each of the 4 chains"):
        fips.hierarchical(build_tiny, {"std": PRIOR_STD}, draws=3)


# -- the chains -----------------------------------------------------------------


TOTAL = fips.aggregate.sum(
    PRIOR.space, by=pd.Series("all", index=PRIOR.space.select("flux"), name="region")
)


def test_the_chains_start_apart():
    """Four chains from spread starts; one chain alone has no R-hat."""
    result = fips.hierarchical(build_tiny, {"std": PRIOR_STD}, draws=400, burn_in=0)
    first = result.hyperparameters.xs(0, level="draw")["std"]
    assert first.index.tolist() == [0, 1, 2, 3]
    assert first.nunique() == 4
    assert result._lengths == (100, 100, 100, 100)
    one = fips.hierarchical(
        build_tiny, {"std": PRIOR_STD}, draws=400, burn_in=100, chains=1
    )
    assert one._lengths == (400,)
    assert np.isnan(one.hyperparameter_diagnostics["r_hat"]).all()
    uneven = fips.hierarchical(
        build_tiny, {"std": PRIOR_STD}, draws=10, burn_in=10, chains=3
    )
    assert uneven._lengths == (4, 3, 3)


def test_the_checks_are_the_draws_by_chain(result):
    """The tables are ``_draws._diagnostics`` of the draws, by chain; ``chains`` labels each draw by its hyperparameters' row."""
    table = result.hyperparameter_diagnostics
    assert table.index.equals(result.hyperparameters.columns)
    assert list(table.columns) == [
        "mean",
        "sd",
        "mcse_mean",
        "mcse_sd",
        "ess_bulk",
        "ess_tail",
        "r_hat",
        "split_r_hat",
    ]
    lengths = (100, 100, 100, 100)
    expected = _diagnostics(result.hyperparameters.values.T, lengths)
    for column, values in expected.items():
        np.testing.assert_allclose(table[column].values, values)
    chains = result.chains()
    assert chains.columns.equals(result.hyperparameters.index)
    assert chains.index.equals(PRIOR.index)
    pd.testing.assert_frame_equal(chains, every_draw(result))
    state = result.diagnostics()
    np.testing.assert_allclose(
        state["r_hat"].values, _diagnostics(chains.values, lengths)["r_hat"]
    )
    totals = result.diagnostics(TOTAL)
    assert totals.index.equals(TOTAL.rows.index)
    np.testing.assert_allclose(
        totals["sd"].values, result.chains(TOTAL).values.std(axis=1, ddof=1)
    )


def test_chains_that_have_not_forgotten_their_starts_warn(caplog, monkeypatch):
    """
    Starts twenty times wider than Laplace's approximation and no burn-in: the chains disagree on the hyperparameter, the run warns naming it, and reading the total warns too; the same run with the default spread and a burn-in does not.
    """
    with caplog.at_level("WARNING", logger="fips._hierarchical"):
        right = fips.hierarchical(build_tiny, {"std": PRIOR_STD}, draws=2000)
        right.cov(TOTAL)
        right.uncertainty(TOTAL)
    assert "disagree" not in caplog.text
    assert float(right.hyperparameter_diagnostics["r_hat"].iloc[0]) < 1.05
    monkeypatch.setattr(fips._hierarchical, "_SPREAD", 20.0)
    caplog.clear()
    with (
        caplog.at_level("WARNING", logger="fips._hierarchical"),
        pytest.warns(fips.FipsWarning, match="hyperparameters' 4 chains disagree"),
    ):
        wrong = fips.hierarchical(build_tiny, {"std": PRIOR_STD}, draws=200, burn_in=0)
    assert "the worst (std)" in caplog.text
    assert "raise burn_in=" in caplog.text
    with pytest.warns(fips.FipsWarning, match="disagree on 1 of the 1 aggregates"):
        wrong.cov(TOTAL)


def test_the_warning_reads_the_tables_split_r_hat(caplog, monkeypatch):
    """
    The number a run's warning quotes for a hyperparameter is that hyperparameter's ``split_r_hat`` in the table: both are on the unbounded coordinates the chains move in.
    """
    monkeypatch.setattr(fips._hierarchical, "_SPREAD", 20.0)
    with (
        caplog.at_level("WARNING", logger="fips._hierarchical"),
        pytest.warns(fips.FipsWarning, match="hyperparameters' 4 chains disagree"),
    ):
        wrong = fips.hierarchical(build_tiny, {"std": PRIOR_STD}, draws=200, burn_in=0)
    split = wrong.hyperparameter_diagnostics.loc["std", "split_r_hat"]
    assert split > fips._hierarchical._UNMIXED_HYPERPARAMETER
    assert f"the worst (std) {split:.2f}" in caplog.text


def test_an_interval_from_too_few_draws_in_its_tails_warns(caplog):
    """Forty draws in four chains: an interval's ends are read from fewer than 100 effective draws in the tails for each chain."""
    few = fips.hierarchical(build_tiny, {"std": PRIOR_STD}, draws=40, burn_in=100)
    with (
        caplog.at_level("WARNING", logger="fips._hierarchical"),
        pytest.warns(fips.FipsWarning, match="effective draws in their tails"),
    ):
        few.uncertainty(TOTAL)
    assert "1 of the 1 aggregates" in caplog.text


# -- simulation-based calibration ---------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("path", ["fast", "general"])
def test_simulation_based_calibration(path):
    """
    Worlds drawn from the hyperparameters' priors: the true hyperparameters' ranks are uniform, and a total's 90% interval covers.

    Each world draws a prior-std factor and a mismatch factor from their
    priors, a truth from the prior at the first, and the observations with
    the error at the second; the hierarchical posterior's draws (every
    fifth, 100 of them) rank the true hyperparameters. Over the worlds the ranks are
    uniform (a chi-squared test over 10 bins), and the total's 90% interval
    holds the true total in 90% of them (within three binomial standard
    errors). The general path builds an exponential prior covariance whose
    length is a third hyperparameter.
    """
    rng = np.random.default_rng(11)
    n, m = 12, 16
    state = fips.Space({"flux": pd.Index(np.arange(n) * 1.0, name="x")})
    observed = fips.Space({"ch4": pd.RangeIndex(m, name="obs")})
    Hm = rng.uniform(0, 1, (m, n)) * (rng.uniform(size=(m, n)) < 0.5)
    forward = fips.Operator(Hm, observed, state)
    prior = fips.Vector(np.full(n, 2.0), state)
    total = fips.aggregate.sum(
        state, by=pd.Series("all", index=state.select("flux"), name="region")
    )
    priors = {
        "prior_scale": LogNormal(0.0, 0.5),
        "obs_scale": LogNormal(math.log(0.5), 0.5),
    }
    if path == "general":
        priors["length"] = LogNormal(math.log(3.0), 0.5)
    trials = 200 if path == "fast" else 100

    def problem_at(s, obs):
        return fips.Problem(
            prior,
            fips.Exponential("x", s.get("length", 3.0)).with_std(s["prior_scale"]),
            obs,
            fips.Independent().with_std(s["obs_scale"]),
            forward,
        )

    ranks, covered = [], 0
    for trial in range(trials):
        true = {name: float(p.sample(1, rng)[0]) for name, p in priors.items()}
        world = problem_at(true, fips.Vector(np.zeros(m), observed))
        truth, obs = world.simulate(rng)
        if path == "fast":
            result = fips.hierarchical(
                problem_at({"prior_scale": 1.0, "obs_scale": 1.0}, obs),
                priors,
                draws=500,
                burn_in=200,
                seed=trial,
            )
        else:
            result = fips.hierarchical(
                lambda s, obs=obs: problem_at(s, obs),
                priors,
                draws=500,
                burn_in=200,
                seed=trial,
            )
        thinned = result.hyperparameters.iloc[::5]
        ranks.append([int((thinned[name] < true[name]).sum()) for name in priors])
        interval = result.uncertainty(total, level=0.9).iloc[0]
        true_total = float((total @ truth).values[0])
        covered += interval["lower"] <= true_total <= interval["upper"]
    ranks = np.array(ranks)  # 0..100
    for k, name in enumerate(priors):
        counts = np.bincount(np.minimum(ranks[:, k] // 10, 9), minlength=10)
        p = stats.chisquare(counts).pvalue
        assert p > 1e-3, (name, counts)
    coverage = covered / trials
    assert abs(coverage - 0.9) < 3.0 * math.sqrt(0.09 / trials), coverage

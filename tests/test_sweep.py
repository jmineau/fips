"""
Tests for ``fips.sweep``: a grid of hyperparameters, each member solved.

How it is held to being right:

1. **Each member is its own solve.** Every row of the table, every estimate
   and every variance equals those of a fresh ``fips.solve`` of the problem
   built at that member, on the general path and on a problem's scales.
2. **On a problem, the members that differ only in gamma share one solve**:
   a grid over gamma solves once and gives ``fips.solve(problem, gamma=g)``
   at each gamma to 1e-10.
3. **The uncertainty** is the mean of the kept members' estimates, the root
   of the mean of their variances, and the population standard deviation of
   their estimates.
4. Labels, a member whose state is in another order, a method that cannot
   give a column, pickling, and refusals.
"""

import pickle

import numpy as np
import pandas as pd
import pytest

import fips
import fips._sweep
from tests.helpers import correlated_problem

PROBLEM = correlated_problem()


def build(s):
    """The problem at a prior std and a correlation length (top level, so a result pickles)."""
    return fips.Problem(
        PROBLEM.prior,
        fips.Exponential("cell", s["length"]).with_std(s["std"]),
        PROBLEM.obs,
        PROBLEM.obs_cov,
        PROBLEM.forward,
    )


GRID = {"std": [0.5, 1.0, 2.0], "length": [1.0, 3.0]}
COLUMNS = [
    "gamma",
    "dofs",
    "information_content",
    "chi2",
    "reduced_chi2",
    "data_misfit",
    "state_misfit",
    "log_evidence",
    "r2",
    "rmse",
    "uncertainty_reduction",
]


@pytest.fixture(scope="module")
def result():
    return fips.sweep(build, GRID)


def _same_as_solve(result, label, post):
    """Assert that a member's row, estimate and variances are those of `post`."""
    row = result.table.loc[label]
    for name in row.index:
        value = post._gamma if name == "gamma" else getattr(post, name)
        assert row[name] == pytest.approx(value, rel=1e-10, abs=1e-12), name
    np.testing.assert_allclose(
        result.member_estimates[label].to_numpy(), post.estimate.values, rtol=1e-10
    )
    np.testing.assert_allclose(
        result.member_variances[label].to_numpy(), post.variances.values, rtol=1e-10
    )


# -- each member is its own solve ---------------------------------------------


def test_each_member_is_the_problem_built_there_solved(result):
    assert list(result.table.index.names) == ["std", "length"]
    assert list(result.table.index) == [
        (s, length) for s in GRID["std"] for length in GRID["length"]
    ]
    assert result.table.columns.tolist() == COLUMNS
    assert result.member_estimates.columns.equals(result.table.index)
    assert result.member_estimates.index.equals(PROBLEM.prior.space.index)
    for label in result.table.index:
        values = dict(zip(result.table.index.names, label, strict=True))
        _same_as_solve(result, label, fips.solve(build(values)))


def test_a_function_may_return_a_posterior_of_any_method():
    def at_gamma(s):
        return fips.solve(PROBLEM, gamma=s["gamma"])

    result = fips.sweep(at_gamma, {"gamma": [0.5, 2.0]})
    assert result.table.index.equals(pd.Index([0.5, 2.0], name="gamma"))
    assert "gamma" not in result.table.columns  # #472: it is the index
    result.table.reset_index()  # and so no column of the table is named as a level
    _same_as_solve(result, 2.0, fips.solve(PROBLEM, gamma=2.0))


@pytest.mark.parametrize(
    "grid",
    [
        {"prior_scale": [0.5, 2.0], "obs_scale": [0.4, 1.0, 3.0]},
        {"prior_scale": [0.3, 1.0], "gamma": [0.2, 5.0]},
        {"obs_scale": [0.5, 2.0]},
    ],
)
def test_a_problems_scales_are_the_scaled_problem_solved(grid):
    result = fips.sweep(PROBLEM, grid)
    names = list(grid)
    for label in result.table.index:
        values = dict(zip(names, label if len(names) > 1 else (label,), strict=True))
        s = values.get("prior_scale", 1.0)
        o = values.get("obs_scale", 1.0)
        scaled = fips.Problem(
            PROBLEM.prior,
            PROBLEM.prior_cov * (s * s),
            PROBLEM.obs,
            PROBLEM.obs_cov * (o * o),
            PROBLEM.forward,
        )
        _same_as_solve(
            result, label, fips.solve(scaled, gamma=values.get("gamma", 1.0))
        )


@pytest.mark.parametrize(("n", "m"), [(12, 20), (20, 12)])
def test_a_grid_over_gamma_solves_once(n, m, monkeypatch):
    problem = correlated_problem(n, m)
    calls = []
    real = fips._sweep.solve

    def counted(*args, **kwargs):
        calls.append(kwargs.get("gamma"))
        return real(*args, **kwargs)

    monkeypatch.setattr(fips._sweep, "solve", counted)
    gammas = [0.1, 1.0, 3.0, 10.0]
    result = fips.sweep(problem, {"gamma": gammas})
    assert calls == [0.1]
    monkeypatch.setattr(fips._sweep, "solve", real)
    for g in gammas:
        _same_as_solve(result, g, fips.solve(problem, gamma=g))


# -- choosing members ---------------------------------------------------------


def test_the_uncertainty_of_the_kept_members(result):
    kept = result.table.index[result.table.index.get_level_values("std") >= 1.0]
    assert 1 < len(kept) < len(result.table)
    table = result.uncertainty(members=kept)
    estimates = np.column_stack([result.member_estimates[k] for k in kept])
    variances = np.column_stack([result.member_variances[k] for k in kept])
    assert table.columns.tolist() == ["estimate", "posterior_std", "spread"]
    assert table.index.equals(PROBLEM.prior.space.index)
    np.testing.assert_allclose(table["estimate"], estimates.mean(axis=1), rtol=1e-14)
    np.testing.assert_allclose(
        table["posterior_std"], np.sqrt(variances.mean(axis=1)), rtol=1e-14
    )
    np.testing.assert_allclose(
        table["spread"], estimates.std(axis=1, ddof=0), rtol=1e-14
    )
    every = result.uncertainty()
    np.testing.assert_allclose(
        every["estimate"], result.member_estimates.to_numpy().mean(axis=1), rtol=1e-14
    )


def test_a_filter_of_the_table_keeps_its_members(result):
    mask = result.table["reduced_chi2"] < result.table["reduced_chi2"].median()
    assert 0 < mask.sum() < len(mask)
    by_mask = result.uncertainty(members=mask)
    pd.testing.assert_frame_equal(
        by_mask, result.uncertainty(members=result.table.index[mask])
    )
    pd.testing.assert_frame_equal(by_mask, result.uncertainty(members=mask.to_numpy()))


def test_a_mask_of_the_wrong_index_or_length_is_refused(result):
    mask = result.table["reduced_chi2"] < 1e9
    with pytest.raises(ValueError, match="index of the sweep's table"):
        result.uncertainty(members=mask.reset_index(drop=True))
    with pytest.raises(ValueError, match="one value for each"):
        result.uncertainty(members=mask.to_numpy()[:-1])
    with pytest.raises(ValueError, match="labels of the sweep's table"):
        result.uncertainty(members=mask & False)


def test_the_members_are_given_by_keyword(result):
    with pytest.raises(TypeError):
        result.uncertainty(result.table.index[:2])


def test_one_member_has_no_spread(result):
    best = result.table["log_evidence"].idxmax()
    table = result.uncertainty(members=[best])
    np.testing.assert_array_equal(table["spread"], 0.0)
    np.testing.assert_allclose(table["estimate"], result.member_estimates[best], rtol=0)


def test_at_solves_one_member_again(result):
    best = result.table["log_evidence"].idxmax()
    post = result.at(best)
    assert isinstance(post, fips.Posterior)
    assert post.log_evidence == pytest.approx(
        result.table.loc[best, "log_evidence"], rel=1e-12
    )
    gammas = fips.sweep(PROBLEM, {"gamma": [0.5, 2.0]})
    assert gammas.at(2.0).log_evidence == pytest.approx(
        fips.solve(PROBLEM, gamma=2.0).log_evidence, rel=1e-12
    )


@pytest.mark.parametrize("members", [[(9.0, 1.0)], [(0.5, 1.0), (0.5, 7.0)], []])
def test_unknown_members_are_refused(result, members):
    with pytest.raises(ValueError, match="labels of the sweep's table"):
        result.uncertainty(members=members)


def test_at_refuses_an_unknown_member(result):
    with pytest.raises(ValueError, match="labels of the sweep's table"):
        result.at((9.0, 1.0))


# -- labels, methods, pickling, refusals ------------------------------------------


def test_a_member_whose_state_is_in_another_order_is_aligned():
    def shuffled(s):
        problem = build({"std": 1.0, "length": s["length"]})
        if s["length"] == 1.0:
            return problem
        order = problem.prior.space.index[::-1]
        return fips.Problem(
            fips.Vector.from_series(problem.prior.to_series().reindex(order)),
            problem.prior_cov,
            problem.obs,
            problem.obs_cov,
            problem.forward,
        )

    result = fips.sweep(shuffled, {"length": [1.0, 3.0]})
    expected = fips.solve(build({"std": 1.0, "length": 3.0}))
    np.testing.assert_allclose(
        result.member_estimates[3.0].to_numpy(), expected.estimate.values, rtol=1e-10
    )


def test_a_column_the_method_cannot_give_is_nan():
    def bounded(s):
        return fips.solve(build(s), method="bounded", lower=0.0)

    result = fips.sweep(bounded, {"std": [1.0], "length": [3.0]})
    assert np.isnan(result.table["log_evidence"]).all()
    assert np.isfinite(result.table["reduced_chi2"]).all()


def _scalar(post, name):
    """The posterior's scalar `name`, or NaN where its method cannot give it."""
    try:
        return float(post._gamma if name == "gamma" else getattr(post, name))
    except fips.UnavailableError:
        return np.nan


@pytest.mark.parametrize("method", ["analytic", "bounded"])
def test_the_table_is_each_members_scalars_exactly(method):
    def solved(s):
        options = {"lower": 0.0, "draws": 40} if method == "bounded" else {}
        return fips.solve(build(s), method=method, **options)

    result = fips.sweep(solved, GRID)
    posts = [
        solved(dict(zip(GRID, label, strict=True))) for label in result.table.index
    ]
    expected = pd.DataFrame(
        [[_scalar(post, name) for name in COLUMNS] for post in posts],
        index=result.table.index,
        columns=COLUMNS,
    )
    pd.testing.assert_frame_equal(result.table, expected, check_exact=True)
    assert posts[0].summary.columns.tolist() == [
        "gamma",
        "n_state",
        "n_obs",
        *COLUMNS[1:],
    ]


def test_the_result_pickles(result):
    back = pickle.loads(pickle.dumps(result))
    pd.testing.assert_frame_equal(back.table, result.table)
    pd.testing.assert_frame_equal(back.member_estimates, result.member_estimates)
    assert repr(back) == "Sweep(hyperparameters=['std', 'length'], members=6)"


@pytest.mark.parametrize(
    ("grid", "error", "match"),
    [
        ({}, ValueError, "empty or not a mapping"),
        ([("std", [1.0])], ValueError, "empty or not a mapping"),
        ({1: [1.0]}, TypeError, "name is a str"),
        ({"std": "abc"}, TypeError, "are a list"),
        ({"std": 1.0}, TypeError, "are a list"),
        ({"std": []}, ValueError, "has no values"),
        ({"std": [1.0, 2.0, 1.0]}, ValueError, "repeats values"),
    ],
)
def test_a_bad_grid_is_refused(grid, error, match):
    with pytest.raises(error, match=match):
        fips.sweep(build, grid)


@pytest.mark.parametrize(
    ("grid", "match"),
    [
        ({"length": [1.0]}, "varies only the scales"),
        ({"obs_scale": [1.0], "gamma": [1.0]}, "give one"),
        ({"prior_scale": [1.0, 0.0]}, "prior_scale must be positive"),
        ({"gamma": [-1.0]}, "gamma must be positive"),
        ({"gamma": ["a"]}, "gamma must be a number"),
        ({"gamma": [True, 2.0]}, "gamma must be a number"),
    ],
)
def test_a_bad_grid_on_a_problem_is_refused(grid, match):
    with pytest.raises(ValueError, match=match):
        fips.sweep(PROBLEM, grid)


def test_build_must_make_a_problem_or_a_posterior():
    with pytest.raises(TypeError, match="it returned int"):
        fips.sweep(lambda s: 3, {"std": [1.0]})
    with pytest.raises(TypeError, match="got int"):
        fips.sweep(3, {"std": [1.0]})  # pyrefly: ignore[bad-argument-type]

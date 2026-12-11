"""
Tests for the Posterior fips.solve returns.

Labels, types, names, caching, the diagnostics, the leverage, pickling, and
the boundary with a method (a solution that is not the analytic one).

The numbers are held to the closed form in ``test_oracle.py``; the
factorization (variances, aggregations, ``with_gamma``, ``with_data``,
memory) in ``test_whitened.py``.
"""

import ast
import dataclasses
import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fips
from fips import Covariance, Operator, Posterior, Problem, Space, Vector
from tests.helpers import spd


def _problem(seed=0) -> Problem:
    """A two-block state (flux, bias), one obs block, and a background."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2023-01", periods=3, freq="MS")
    flux_idx = pd.MultiIndex.from_product([times, ["A", "B"]], names=["time", "loc"])
    bias_idx = pd.Index(["S1", "S2"], name="site")
    obs_idx = pd.MultiIndex.from_tuples(
        [
            (t, s)
            for t in pd.date_range("2023-01-01", periods=4, freq="20D")
            for s in ["S1", "S2"]
        ],
        names=["time", "site"],
    )
    prior = Vector.from_blocks(
        {
            "flux": pd.Series(rng.normal(size=6), index=flux_idx),
            "bias": pd.Series([0.1, -0.1], index=bias_idx),
        },
        name="prior",
    )
    obs = Vector.from_series(
        pd.Series(400 + rng.normal(size=8), index=obs_idx, name="concentration"),
        block="concentration",
    )
    H = Operator.from_blocks(
        {
            ("concentration", "flux"): pd.DataFrame(
                rng.random((8, 6)), index=obs_idx, columns=flux_idx
            ),
            ("concentration", "bias"): pd.DataFrame(
                np.tile(np.eye(2), (4, 1)), index=obs_idx, columns=bias_idx
            ),
        }
    )
    S_0 = Covariance.from_blocks(
        {
            ("flux", "flux"): pd.DataFrame(
                spd(rng, 6), index=flux_idx, columns=flux_idx
            ),
            ("bias", "bias"): Covariance.diagonal(0.01, Space({"bias": bias_idx})),
        }
    )
    S_z = Covariance.from_frame(
        pd.DataFrame(spd(rng, 8), index=obs_idx, columns=obs_idx),
        row_block="concentration",
        col_block="concentration",
    )
    background = Vector(np.full(8, 399.0), obs.space, name="background")
    return Problem(
        prior=prior, prior_cov=S_0, obs=obs, obs_cov=S_z, forward=H, offset=background
    )


@pytest.fixture
def problem():
    """A two-block problem."""
    return _problem()


@pytest.fixture
def post(problem):
    """The posterior of ``problem``."""
    return fips.solve(problem)


# name, how to read it, the space of its rows ("state" or "obs") and of its
# columns (None for a vector), its class, its name
OUTPUTS = [
    ("estimate", lambda p: p.estimate, "state", None, Vector, "estimate"),
    ("variances", lambda p: p.variances, "state", None, Vector, "variance"),
    ("cov()", lambda p: p.cov(), "state", "state", Covariance, "posterior_cov"),
    ("kalman_gain", lambda p: p.kalman_gain, "state", "obs", Operator, "kalman_gain"),
    (
        "averaging_kernel()",
        lambda p: p.averaging_kernel(),
        "state",
        "state",
        Operator,
        "averaging_kernel",
    ),
    ("modeled_obs", lambda p: p.modeled_obs, "obs", None, Vector, "modeled_obs"),
    (
        "innovation_cov",
        lambda p: p.innovation_cov,
        "obs",
        "obs",
        Covariance,
        "innovation_cov",
    ),
]
OUTPUT_IDS = [o[0] for o in OUTPUTS]


class TestOutputs:
    """Each output is labeled with the problem's spaces, of the class and name it says."""

    @pytest.mark.parametrize(
        ("label", "read", "row", "col", "cls", "name"), OUTPUTS, ids=OUTPUT_IDS
    )
    def test_labels_class_and_name(
        self, problem, post, label, read, row, col, cls, name
    ):
        spaces = {"state": problem.prior.space, "obs": problem.obs.space}
        output = read(post)
        assert type(output) is cls, label
        assert output.name == name
        if col is None:
            assert output.space is spaces[row]
        else:
            assert output.rows is spaces[row] and output.cols is spaces[col]

    @pytest.mark.parametrize(
        ("label", "read", "row", "col", "cls", "name"), OUTPUTS, ids=OUTPUT_IDS
    )
    def test_formed_once(self, post, label, read, row, col, cls, name):
        assert read(post) is read(post)

    def test_mean_is_the_estimate(self, post):
        assert post.mean is post.estimate

    def test_estimate_of_a_block(self, problem, post):
        flux = post.estimate["flux"]
        assert flux.space.select("flux").equals(problem.prior.space.select("flux"))

    def test_modeled_obs_include_the_offset(self, problem, post):
        H = problem.forward.dense()
        np.testing.assert_allclose(
            post.modeled_obs.values, H @ post.estimate.values + 399.0
        )
        np.testing.assert_allclose(
            problem.predict(problem.prior).values, H @ problem.prior.values + 399.0
        )

    @pytest.mark.parametrize(
        "attr",
        [
            "dofs",
            "information_content",
            "chi2",
            "reduced_chi2",
            "r2",
            "rmse",
            "uncertainty_reduction",
        ],
    )
    def test_scalars_are_floats(self, post, attr):
        assert isinstance(getattr(post, attr), float)

    def test_reduced_chi2_is_chi2_over_the_observations(self, post):
        assert post.reduced_chi2 == post.chi2 / 8

    def test_scalars_from_their_definitions(self, problem, post):
        z = problem.obs.values
        y = post.modeled_obs.values
        assert post.rmse == pytest.approx(np.sqrt(np.mean((z - y) ** 2)), rel=1e-12)
        assert post.r2 == pytest.approx(np.corrcoef(z, y)[0, 1] ** 2, rel=1e-12)
        assert post.uncertainty_reduction == pytest.approx(
            1
            - np.sqrt(
                np.trace(post.cov().dense()) / np.trace(problem.prior_cov.dense())
            ),
            rel=1e-10,
        )
        assert post.dofs == pytest.approx(
            np.trace(post.averaging_kernel().dense()), rel=1e-10
        )

    def test_dofs_of_an_identity_problem(self):
        """One observation per state element with equal errors: each is half known."""
        space = Space({"x": pd.Index(range(4), name="i")})
        obs = Space({"z": pd.Index(range(4), name="j")})
        post = fips.solve(
            Problem(
                prior=Vector(np.zeros(4), space),
                prior_cov=Covariance.diagonal(1.0, space),
                obs=Vector(np.ones(4), obs),
                obs_cov=Covariance.diagonal(1.0, obs),
                forward=Operator(np.eye(4), obs, space),
            )
        )
        assert post.dofs == pytest.approx(2.0, rel=1e-12)
        np.testing.assert_allclose(post.variances.values, 0.5)
        np.testing.assert_allclose(post.estimate.values, 0.5)

    @pytest.mark.parametrize(
        ("observed", "forward"),
        [([1.0], [[1.0]]), ([1.0, 2.0], [[1.0], [1.0]]), ([1.0, 1.0], [[1.0], [2.0]])],
        ids=["one-observation", "constant-fit", "constant-observations"],
    )
    def test_r2_returns_nan_without_warnings_for_undefined_correlation(
        self, observed, forward
    ):
        state = Space({"x": pd.RangeIndex(1, name="i")})
        obs = Space({"z": pd.RangeIndex(len(observed), name="j")})
        post = fips.solve(
            Problem(
                prior=Vector([0.0], state),
                prior_cov=Covariance.diagonal(1.0, state),
                obs=Vector(observed, obs),
                obs_cov=Covariance.diagonal(1.0, obs),
                forward=Operator(np.array(forward), obs, state),
            )
        )
        assert np.isnan(post.r2)
        assert np.isnan(post.summary()["r2"].iloc[0])

    def test_repr(self, post):
        assert repr(post) == "Posterior(AnalyticOptions(gamma=1.0), n_state=8, n_obs=8)"


def _background_problem(c_sd, seed=0, offset="vector") -> tuple[Problem, np.ndarray]:
    """
    200 observations of five fluxes over a background of standard deviation `c_sd`.

    The case of issue #116: the background is the offset, given, not fitted.
    `offset` is ``"vector"`` (the background as a `Vector`), ``"scalar"`` (its
    mean as a number, when `c_sd` is 0) or ``None`` (no offset; the
    observations then hold no background).
    """
    rng = np.random.default_rng(seed)
    m, n = 200, 5
    H = rng.random((m, n))
    x = rng.random(n)
    c = 2.0 + c_sd * rng.standard_normal(m)
    if offset is None:
        c = np.zeros(m)
    z = H @ x + c + 0.5 * rng.standard_normal(m)
    state = Space({"flux": pd.RangeIndex(n, name="cell")})
    obs = Space({"conc": pd.RangeIndex(m, name="obs_id")})
    given = {"vector": Vector(c, obs), "scalar": 2.0, None: None}[offset]
    problem = Problem(
        prior=Vector(np.zeros(n), state),
        prior_cov=Covariance.diagonal(1.0, state),
        obs=Vector(z, obs),
        obs_cov=Covariance.diagonal(0.25, obs),
        forward=Operator(H, obs, state),
        offset=given,
    )
    return problem, c


class TestR2:
    """``r2`` is the R² of the enhancement: corr(z - c, H x_hat)² (#116)."""

    @staticmethod
    def _with_offset(problem, post):
        """The squared correlation of the observations and the modeled observations."""
        z, y = problem.obs.values, post.modeled_obs.values
        return np.corrcoef(z, y)[0, 1] ** 2

    @pytest.mark.parametrize("offset", [None, "scalar", "vector"])
    def test_no_or_a_constant_offset_changes_nothing(self, offset):
        """Without an offset or with a constant one, r2 is what it was."""
        problem, _ = _background_problem(0.0, offset=offset)
        post = fips.solve(problem)
        assert post.r2 == pytest.approx(self._with_offset(problem, post), rel=1e-12)

    @pytest.mark.parametrize("c_sd", [0.0, 1.0, 5.0])
    def test_the_definition(self, c_sd):
        problem, c = _background_problem(c_sd)
        post = fips.solve(problem)
        H = problem.forward.dense()
        want = np.corrcoef(problem.obs.values - c, H @ post.estimate.values)[0, 1] ** 2
        assert post.r2 == pytest.approx(want, rel=1e-12)

    def test_a_varying_background_does_not_raise_it(self):
        """
        A background that varies raises corr(z, H x_hat + c)², not r2.

        Only the background changes from case to case (sd 0, 1 and 5; the
        state, H and the noise are the same), so the enhancement and its fit
        do not change, and neither does r2 (0.28). The squared correlation
        with the background left in rises from 0.28 to 0.84 and 0.99, as in
        the issue (0.28, 0.78, 0.99).
        """
        r2, with_offset = [], []
        for c_sd in (0.0, 1.0, 5.0):
            problem, _ = _background_problem(c_sd)
            post = fips.solve(problem)
            r2.append(post.r2)
            with_offset.append(self._with_offset(problem, post))
        assert r2[1] == pytest.approx(r2[0], rel=1e-10)
        assert r2[2] == pytest.approx(r2[0], rel=1e-10)
        assert with_offset[0] == pytest.approx(r2[0], rel=1e-12)
        assert with_offset[0] < with_offset[1] < with_offset[2]
        assert with_offset[1] > r2[1] + 0.3
        assert with_offset[2] > 0.95


class TestSummary:
    """``summary`` returns the diagnostics as one row, and prints nothing."""

    COLUMNS = [
        "gamma",
        "n_state",
        "n_obs",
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

    def test_one_row_of_the_scalars(self, problem, post, capsys):
        table = post.summary
        assert capsys.readouterr().out == ""
        assert isinstance(table, pd.DataFrame)
        assert list(table.columns) == self.COLUMNS
        assert list(table.index) == [0]
        row = table.iloc[0]
        assert row["gamma"] == 1.0
        assert (row["n_state"], row["n_obs"]) == (len(problem.prior), len(problem.obs))
        for name in self.COLUMNS[3:]:
            assert row[name] == getattr(post, name)

    def test_sizes_are_integers(self, post):
        dtypes = post.summary.dtypes
        assert pd.api.types.is_integer_dtype(dtypes["n_state"])
        assert pd.api.types.is_integer_dtype(dtypes["n_obs"])

    def test_rows_stack_over_gamma(self, post):
        gammas = [0.5, 1.0, 4.0]
        table = pd.concat(
            [post.with_gamma(g).summary for g in gammas], ignore_index=True
        )
        assert list(table["gamma"]) == gammas
        np.testing.assert_allclose(
            table["reduced_chi2"], [post.with_gamma(g).reduced_chi2 for g in gammas]
        )


class TestChi2Tests:
    """``chi2_tests``: four rows, Rodgers' tests; the numbers are in ``test_oracle.py``."""

    def test_the_innovation_row_is_chi2(self, problem, post):
        table = post.chi2_tests
        row = table.loc["innovation"]
        assert row["chi2"] == post.chi2
        assert row["dof"] == len(problem.obs)
        assert row["reduced_chi2"] == pytest.approx(post.reduced_chi2, rel=1e-15)
        assert pd.api.types.is_integer_dtype(table["dof"])
        assert 0.0 <= row["p_value"] <= 1.0

    def test_it_prints_nothing_and_keeps_the_eigendecomposition(self, post, capsys):
        assert post._solution.eigenvalues is None  # a Cholesky
        first = post.chi2_tests
        assert capsys.readouterr().out == ""
        kept = vars(post._solution)["_eigendecomposed"]
        pd.testing.assert_frame_equal(post.chi2_tests, first)
        assert vars(post._solution)["_eigendecomposed"] is kept
        swept = post.with_gamma(1.0)
        assert swept._solution.eigenvalues is kept.eigenvalues
        pd.testing.assert_frame_equal(swept.chi2_tests, first, rtol=1e-10)

    def test_observations_that_see_nothing_have_no_degrees_of_freedom(self, problem):
        blind = Problem(
            prior=problem.prior,
            prior_cov=problem.prior_cov,
            obs=problem.obs,
            obs_cov=problem.obs_cov,
            forward=Operator(
                np.zeros(problem.forward.shape), problem.obs.space, problem.prior.space
            ),
            offset=problem.offset,
        )
        table = fips.solve(blind).chi2_tests
        for name in ["modeled_increment", "increment"]:
            row = table.loc[name]
            assert (row["chi2"], row["dof"]) == (0.0, 0)
            assert np.isnan(row["reduced_chi2"]) and np.isnan(row["p_value"])
        assert list(table["dof"].iloc[:2]) == [len(problem.obs)] * 2

    def test_a_linear_problem_gives_two_pairs(self, post):
        table = post.chi2_tests
        assert list(table.index) == [
            "innovation", "residual", "modeled_increment", "increment"
        ]  # fmt: skip
        pd.testing.assert_series_equal(
            table.loc["innovation"], table.loc["residual"], check_names=False
        )
        pd.testing.assert_series_equal(
            table.loc["modeled_increment"], table.loc["increment"], check_names=False
        )


class TestDesroziers:
    def test_per_observation(self, problem, post):
        table = post.desroziers()
        assert list(table.columns) == ["diagnosed", "specified", "ratio"]
        assert table.index.equals(problem.obs.index)
        before = problem.obs.values - problem.predict(problem.prior).values
        after = problem.obs.values - post.modeled_obs.values
        np.testing.assert_allclose(table["diagnosed"], after * before)
        np.testing.assert_allclose(table["specified"], np.diag(problem.obs_cov.dense()))
        np.testing.assert_allclose(
            table["ratio"], table["diagnosed"] / table["specified"]
        )

    def test_the_specified_variances_are_divided_by_gamma(self, problem):
        table = fips.solve(problem, gamma=4.0).desroziers()
        np.testing.assert_allclose(
            table["specified"], np.diag(problem.obs_cov.dense()) / 4.0
        )

    def test_by_a_level(self, post):
        per_obs = post.desroziers()
        by_site = post.desroziers(by="site")
        assert by_site.index.tolist() == [
            ("concentration", "S1"),
            ("concentration", "S2"),
        ]
        means = per_obs.groupby(["block", "site"])[["diagnosed", "specified"]].mean()
        np.testing.assert_allclose(by_site["diagnosed"], means["diagnosed"])
        np.testing.assert_allclose(
            by_site["ratio"], means["diagnosed"] / means["specified"]
        )

    def test_a_group_never_spans_two_blocks(self):
        """Blocks in different units (ppm and ppb) are not pooled by a site."""
        rng = np.random.default_rng(0)
        labels = pd.MultiIndex.from_product([["A"], range(50)], names=["site", "hour"])
        state = Space({"flux": pd.RangeIndex(5, name="cell")})
        obs = Vector.from_blocks(
            {
                "co2": pd.Series(rng.normal(0, 1.0, 50), index=labels),
                "ch4": pd.Series(rng.normal(0, 45.0, 50), index=labels),
            }
        )
        problem = Problem(
            prior=Vector(np.zeros(5), state),
            prior_cov=fips.Independent().with_std(1.0),
            obs=obs,
            obs_cov=Covariance.block_diag(
                co2=fips.Independent().with_std(1.0),
                ch4=fips.Independent().with_std(30.0),
            ),
            forward=Operator(rng.uniform(0, 0.1, (100, 5)), obs.space, state),
        )
        post = fips.solve(problem)
        by_site = post.desroziers(by="site")
        assert by_site.index.names == ["block", "site"]
        assert by_site.index.tolist() == [("ch4", "A"), ("co2", "A")]
        pd.testing.assert_frame_equal(by_site, post.desroziers(by=["block", "site"]))
        pd.testing.assert_frame_equal(
            by_site.droplevel("site"), post.desroziers(by="block")
        )
        assert by_site.loc["ch4", "specified"].iloc[0] == 900.0
        assert by_site.loc["co2", "specified"].iloc[0] == 1.0

    def test_by_a_series_on_the_observations_labels(self, post):
        """#454: a Series groups as it did in 0.2.0b2, alone or in a list."""
        per_obs = post.desroziers()
        network = pd.Series(
            np.where(per_obs.index.get_level_values("site") == "S1", "a", "b"),
            index=per_obs.index,
            name="network",
        )
        expected = per_obs.groupby(["block", network])[
            ["diagnosed", "specified"]
        ].mean()
        for by in (network, [network]):
            table = post.desroziers(by=by)
            assert table.index.names == ["block", "network"]
            np.testing.assert_allclose(table["diagnosed"], expected["diagnosed"])
            np.testing.assert_allclose(
                table["ratio"], expected["diagnosed"] / expected["specified"]
            )

    def test_by_means_what_it_means_to_data_worth(self, post):
        """#466: an array, a function and a Series on a block's own labels."""
        per_obs = post.desroziers()
        labels = per_obs.index
        half = np.arange(len(labels)) % 2
        expected = per_obs.groupby(["block", half])[["diagnosed", "specified"]].mean()
        for by in (half, lambda label: label[2] != "S1"):
            table = post.desroziers(by=by)
            assert table.index.names == ["block", None] and len(table) == 2
            np.testing.assert_allclose(table["diagnosed"], expected["diagnosed"])
        own = pd.Series(1, index=post._problem.obs.space.select("concentration"))
        with pytest.raises(ValueError, match="puts no observation in a group"):
            post.desroziers(by=own)

    def test_by_a_grouper(self, post):
        monthly = post.desroziers(by=pd.Grouper(level="time", freq="MS"))
        assert monthly.index.names == ["block", "time"] and len(monthly) == 3
        assert monthly["diagnosed"].notna().all()


class TestLeverage:
    """``leverage(x)`` has the formula ``Estimator.leverage`` had, from workshop slides."""

    @staticmethod
    def _closed_form(H, S_0, S_z, x):
        """The formula, written out with numpy.linalg and no fips code."""
        A = H @ S_0 @ H.T + S_z
        Hx = (H @ x)[:, None]
        return (
            Hx @ np.linalg.inv(Hx.T @ np.linalg.solve(A, Hx)) @ Hx.T @ np.linalg.inv(A)
        )

    @staticmethod
    def _arrays(seed=0, m=6, n=4):
        rng = np.random.default_rng(seed)
        H = rng.normal(size=(m, n))
        B, C = rng.normal(size=(n, n)), rng.normal(size=(m, m))
        S_0 = B @ B.T + np.eye(n)
        S_z = C @ C.T + np.eye(m)  # correlated errors
        return H, S_0, S_z, rng.normal(size=m), rng.normal(size=n), rng.normal(size=n)

    @staticmethod
    def _post(H, S_0, S_z, z, x_0, c=None, gamma=1.0):
        state = Space({"flux": pd.Index(range(len(x_0)), name="cell")})
        obs = Space({"co2": pd.Index(range(len(z)), name="obs_id")})
        problem = Problem(
            prior=Vector(x_0, state),
            prior_cov=Covariance(S_0, state),
            obs=Vector(z, obs),
            obs_cov=Covariance(S_z, obs),
            forward=Operator(H, obs, state),
            offset=c,
        )
        return fips.solve(problem, gamma=gamma)

    def test_matches_the_formula(self):
        H, S_0, S_z, z, x_0, x = self._arrays()
        post = self._post(H, S_0, S_z, z, x_0)
        L = post.leverage(Vector(x, post.problem.prior.space))
        assert isinstance(L, Operator) and L.name == "leverage"
        assert L.rows is post.problem.obs.space and L.cols is post.problem.obs.space
        np.testing.assert_allclose(
            L.dense(), self._closed_form(H, S_0, S_z, x), rtol=1e-10
        )

    def test_is_a_projection_with_unit_trace(self):
        H, S_0, S_z, z, x_0, x = self._arrays(seed=3)
        post = self._post(H, S_0, S_z, z, x_0)
        L = post.leverage(Vector(x, post.problem.prior.space)).dense()
        np.testing.assert_allclose(L @ L, L, atol=1e-10)
        assert np.trace(L) == pytest.approx(1.0, abs=1e-10)
        np.testing.assert_allclose(L @ (H @ x), H @ x, atol=1e-10)

    def test_leaves_out_the_offset(self):
        """#400: a constant background moved from the data into the offset leaves the leverage as it was."""
        H, S_0, S_z, z, x_0, x = self._arrays(seed=5)
        post = self._post(H, S_0, S_z, z, x_0)
        moved = self._post(H, S_0, S_z, z + 400.0, x_0, c=400.0)
        L = moved.leverage(Vector(x, moved.problem.prior.space)).dense()
        np.testing.assert_allclose(L, self._closed_form(H, S_0, S_z, x), rtol=1e-10)
        np.testing.assert_allclose(
            L, post.leverage(Vector(x, post.problem.prior.space)).dense(), atol=1e-10
        )

    def test_uses_the_mismatch_divided_by_gamma(self):
        H, S_0, S_z, z, x_0, x = self._arrays(seed=7)
        post = self._post(H, S_0, S_z, z, x_0, gamma=2.0)
        L = post.leverage(Vector(x, post.problem.prior.space)).dense()
        np.testing.assert_allclose(
            L, self._closed_form(H, S_0, S_z / 2.0, x), rtol=1e-10
        )

    def test_the_state_is_matched_by_label(self):
        H, S_0, S_z, z, x_0, x = self._arrays(seed=9)
        post = self._post(H, S_0, S_z, z, x_0)
        space = post.problem.prior.space
        reversed_space = Space({"flux": space.select("flux")[::-1]})
        np.testing.assert_array_equal(
            post.leverage(Vector(x[::-1], reversed_space)).dense(),
            post.leverage(Vector(x, space)).dense(),
        )

    def test_a_state_that_models_nothing_raises_value_error(self):
        H, S_0, S_z, z, x_0, _ = self._arrays(seed=11)
        post = self._post(H, S_0, S_z, z, x_0, c=2.5)  # the offset is not modeled by x
        zero = Vector(np.zeros(len(x_0)), post.problem.prior.space)
        with pytest.raises(ValueError, match="all zero"):
            post.leverage(zero)

    def test_of_the_estimate(self, post):
        L = post.leverage(post.estimate)
        assert np.trace(L.dense()) == pytest.approx(1.0, abs=1e-10)


class TestPickle:
    def test_round_trip(self, post):
        loaded = pickle.loads(pickle.dumps(post))
        assert loaded.options == post.options
        assert loaded.problem.prior.space == post.problem.prior.space
        for _, read, _, col, _, _ in OUTPUTS:
            got, want = read(loaded), read(post)
            if col is None:
                np.testing.assert_array_equal(got.values, want.values)
            else:
                np.testing.assert_array_equal(got.dense(), want.dense())
        assert loaded.dofs == post.dofs and loaded.chi2 == post.chi2

    def test_outputs_are_not_pickled(self, post):
        _ = post.cov(), post.variances, post.kalman_gain
        state = post.__getstate__()
        assert set(state) == {"problem", "options", "solution"}
        loaded = pickle.loads(pickle.dumps(post))
        assert not {"_cov", "variances", "kalman_gain", "estimate"} & set(vars(loaded))


def test_exported():
    assert fips.Problem is Problem
    assert fips.Posterior is Posterior
    assert fips.UnavailableError is fips.posterior.UnavailableError
    assert callable(fips.solve)
    for gone in (
        "InverseProblem",
        "Estimator",
        "available_estimators",
        "convolve",
        "InversionPipeline",
    ):
        assert not hasattr(fips, gone)
    for module in ("fips.pipeline", "fips.problems"):
        assert importlib.util.find_spec(module) is None


# ---------------------------------------------------------------------------
# The boundary between the Posterior and a method
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Options:
    """The options of a method that is not fips's."""

    gamma: float = 1.0


class _DenseSolution:
    """
    A solution that is not the analytic one: the closed form, written with NumPy.

    It has the members of ``fips.posterior.Solution`` and none of the optional
    ones (``with_gamma``, ``with_data``, ``estimate_is_mean``).
    """

    def __init__(self, problem: Problem, gamma: float):
        S_0 = problem.prior_cov.dense()
        H = problem.forward.dense()
        self.S_z = problem.obs_cov.dense() / gamma
        self.gamma = gamma
        G = H @ S_0 @ H.T + self.S_z
        d = problem.obs.values - problem.predict(problem.prior).values
        self.K = S_0 @ H.T @ np.linalg.inv(G)
        self.x = problem.prior.values + self.K @ d
        self.S = S_0 - self.K @ H @ S_0
        self.H = H
        self.S0 = S_0
        self.x0 = problem.prior.values
        self.G, self.d = G, d
        self.chi = float(d @ np.linalg.solve(G, d))

    def estimate(self):
        return self.x

    def variances(self):
        return np.diag(self.S).copy()

    def cov(self, W=None):
        if W is None:
            return self.S.copy()
        W = W.dense()
        return W @ self.S @ W.T

    def gain(self, W=None):
        return self.K.copy() if W is None else W.dense() @ self.K

    def dofs(self):
        return float(np.trace(self.K @ self.H))

    def dofs_per_element(self):
        return np.diag(self.K @ self.H).copy()

    def information(self):
        return -0.5 * float(np.linalg.slogdet(np.eye(len(self.x)) - self.K @ self.H)[1])

    def chi2_tests(self):
        # Each test as its textbook writes it: v^T C^+ v and the rank of C
        S_z, dx = self.S_z, self.x - self.x0
        residual = self.d - self.H @ dx  # z - H x_hat - c
        C_residual = S_z @ np.linalg.solve(self.G, S_z)
        C_increment = self.S0 - self.S
        # S_0 - S_hat is exact to about eps of S_0: a direction the observations
        # barely see (an eigenvalue of 1e-11 of the largest here) still counts.
        # The modeled increment's covariance has that eigenvalue squared, below
        # roundoff, so its row is the increment's: the oracle checks that pair
        # (the rank is counted by hand: matrix_rank's rtol= is NumPy 2 only)
        singular = np.linalg.svd(C_increment, compute_uv=False)
        increment = (
            float(dx @ np.linalg.pinv(C_increment, rcond=1e-13) @ dx),
            int(np.sum(singular > 1e-13 * singular.max())),
        )
        m = len(self.d)
        return {
            "innovation": (self.chi, m),
            "residual": (float(residual @ np.linalg.solve(C_residual, residual)), m),
            "modeled_increment": increment,
            "increment": increment,
        }

    def chi2(self):
        return self.chi

    def misfits(self):
        # r^T S_z^{-1} r on S_z as given (not divided by gamma), dx^T S_0^{-1} dx
        dx = self.x - self.x0
        r = self.d - self.H @ dx
        S_z = self.S_z * self.gamma
        return float(r @ np.linalg.solve(S_z, r)), float(
            dx @ np.linalg.solve(self.S0, dx)
        )


class TestAnotherMethod:
    """A posterior on a solution that is not the analytic one: the general members work, the analytic ones say they cannot."""

    @pytest.fixture
    def other(self, problem):
        return Posterior(problem, _DenseSolution(problem, 1.0), _Options())

    @staticmethod
    def _aggregation(problem):
        """Two rows, the flux total and the bias total, linearly independent."""
        rows = Space({"total": pd.Index(["flux", "bias"], name="part")})
        blocks = problem.prior.space.index.get_level_values("block")
        values = np.vstack([blocks == "flux", blocks == "bias"]).astype(float)
        return Operator(values, rows, problem.prior.space)

    def test_general_members_match_the_analytic_method(self, problem, post, other):
        W = self._aggregation(problem)
        pairs = {
            "estimate": (other.estimate, post.estimate),
            "variances": (other.variances, post.variances),
            "dofs_per_element": (other.dofs_per_element, post.dofs_per_element),
            "modeled_obs": (other.modeled_obs, post.modeled_obs),
        }
        for name, (got, want) in pairs.items():
            assert got.space is want.space, name
            np.testing.assert_allclose(
                got.values, want.values, rtol=1e-10, err_msg=name
            )
        operators = {
            "cov()": (other.cov(), post.cov()),
            "cov(W)": (other.cov(W), post.cov(W)),
            "kalman_gain": (other.kalman_gain, post.kalman_gain),
            "averaging_kernel()": (other.averaging_kernel(), post.averaging_kernel()),
            "averaging_kernel(W)": (
                other.averaging_kernel(W),
                post.averaging_kernel(W),
            ),
            "innovation_cov": (other.innovation_cov, post.innovation_cov),
            "leverage": (other.leverage(other.estimate), post.leverage(post.estimate)),
        }
        for name, (got, want) in operators.items():
            assert type(got) is type(want) and got.name == want.name, name
            assert got.rows is want.rows and got.cols is want.cols, name
            np.testing.assert_allclose(
                got.dense(), want.dense(), rtol=1e-10, atol=1e-12, err_msg=name
            )
        pd.testing.assert_frame_equal(
            other.desroziers(by="site"), post.desroziers(by="site"), rtol=1e-10
        )
        # without evidence_is_laplace the stand-in has no log evidence
        summary = other.summary
        assert summary["log_evidence"].isna().all()
        pd.testing.assert_frame_equal(
            summary.drop(columns="log_evidence"),
            post.summary.drop(columns="log_evidence"),
            rtol=1e-10,
        )
        pd.testing.assert_frame_equal(other.chi2_tests, post.chi2_tests, rtol=1e-8)
        assert other.options == _Options() and other.problem is problem

    def test_analytic_only_members_say_so(self, problem, other):
        with pytest.raises(TypeError, match="cannot give another gamma's posterior"):
            other.with_gamma(2.0)
        with pytest.raises(TypeError, match="other observations"):
            other.with_data(problem.obs)
        with pytest.raises(TypeError, match="cannot give draws from the posterior"):
            other.sample(3)
        with pytest.raises(AttributeError, match="does not give the posterior mean"):
            _ = other.mean
        assert not hasattr(other, "mean")

    def test_what_a_method_cannot_give_is_one_error_hasattr_sees(self, problem, other):
        """Every refusal of a member the method cannot give is an UnavailableError: an AttributeError, so ``hasattr`` is False for a property, and still a TypeError."""
        assert issubclass(fips.UnavailableError, AttributeError)
        assert issubclass(fips.UnavailableError, TypeError)
        for name in ("mean", "at_bound", "iterations", "eigenvalues", "log_evidence"):
            assert not hasattr(other, name), name
            with pytest.raises(fips.UnavailableError):
                getattr(other, name)
        calls = {
            "with_gamma": lambda: other.with_gamma(2.0),
            "with_data": lambda: other.with_data(problem.obs),
            "sample": lambda: other.sample(3),
            "recovery": lambda: other.recovery(),
        }
        for call in calls.values():
            with pytest.raises(fips.UnavailableError):
                call()
            with pytest.raises(TypeError):  # as before
                call()

    def test_pickles(self, other):
        loaded = pickle.loads(pickle.dumps(other))
        np.testing.assert_array_equal(loaded.estimate.values, other.estimate.values)
        assert loaded.options == other.options


def test_posterior_imports_no_method():
    """Methods import the posterior, never the reverse (not even for a type)."""
    source = Path(fips.posterior.__file__).read_text()
    imported = [
        node.module or ""
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom)
    ] + [
        alias.name
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Import)
        for alias in node.names
    ]
    assert not [name for name in imported if name.startswith("fips.methods")]

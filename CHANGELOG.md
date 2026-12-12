# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and versions
follow [PEP 440](https://peps.python.org/pep-0440/). Pull requests leave this
file alone: the entries are written at release (`just changelog` drafts them).

## [Unreleased]

## [0.2.0b3] - 2026-12-11

### Added

- **Solvers beyond the analytic one.** `"bounded"` finds the posterior mode under bounds on the state and draws the truncated posterior, or with `distribution="rectified"` solves the bounded problem again for each draw of the prior and the data; it warns when the prior is wide against the bounds. `"gauss_newton"` finds the posterior mode of a problem with a forward model (`fips.ForwardModel`, `Problem.linearized`, `fips.taylortest`), takes Newton's step for a transform, runs from draws of the prior as well as its mean, and draws the posterior exactly by Hamiltonian Monte Carlo on four chains. `"variational"` solves a problem too large to factor with conjugate gradients and a low-rank posterior from products alone (`tol` stops the outer steps, `cg_tol` the conjugate gradients). `"ensemble"` is a square-root ensemble Kalman update for a forward model that can only be run. `gauss_newton` and `variational` raise `fips.ConvergenceError`, a `RuntimeError`, when they stop at an iteration limit. (#184, #185, #186, #188, #189, #193, #194, #196, #200, #201)
- **Forward models that keep a block positive.** `fips.LogNormalForward` and `fips.SoftplusForward(H, scale, block=None)`; an `Operator` is a forward model, so `Problem.forward` has one type. (#187, #199, #204)
- **Hyperparameters.** `fips.hierarchical` draws the covariance hyperparameters from their posterior (priors from `fips.distributions`: `LogNormal`, `HalfNormal`, `Uniform`) and the state at each draw. `fips.sweep` solves the problem on a grid of hyperparameters, with each member's diagnostics and the spread of their estimates. `Posterior.log_evidence` is the evidence of the observations given the hyperparameters: exact for the analytic method, Laplace's for `gauss_newton`. (#191, #192, #333)
- **Sampled posteriors.** `Posterior.sample` draws from the posterior by perturbing the prior and the data. A sampled answer's mean is its draws' mean and its intervals their quantiles; `uncertainty` shows the mean beside the mode. `Posterior.chains`, `sample_stats`, `to_inference_data` and `diagnostics` give ArviZ the draws and its checks; an interval read from too few tail draws, or an aggregate the chains disagree on, warns. (#184, #198, #333)
- **Checking the answer.** `Posterior.data_misfit` and `state_misfit`, the two terms of `chi2` and the axes of an L-curve, also in `summary`. `Posterior.recovery` works across state labels (`W` on the posterior's state, `W_world` on the world's), and `Posterior.trials` is its sampled twin: one row per trial and total for any world. (#175, #178, #20, #370)
- **Screening observations.** `Problem.normalized_innovations` and `Problem.keep_obs`. (#287)
- `Vector` arithmetic (`+`, `-`, `*`, `/`, NumPy functions) aligned by label. (#179)
- `rtol=` on a kernel raises its correlation's smallest eigenvalues, and a solve warns when the model-data mismatch is nearly singular. (#171)
- fips's warnings are also Python warnings (`fips.FipsWarning`), so they show without configuring logging.
- A kernel on latitude and longitude levels with the default metric warns that its scale is in degrees. (#428)

### Changed

- **Breaking:** `fips.offset_block` is renamed `bias_block`, so an offset is only the known term of a `Problem`. (#343)
- **Breaking:** `Posterior.summary` and `Posterior.chi2_tests` are properties, not methods. (#494)
- **Breaking:** one spelling for each argument: `W` is keyword-only in `Posterior.data_worth` and `Posterior.candidate_worth`, `truth` is keyword-only in `Problem.simulate`, and `Posterior.uncertainty` starts with an `estimate` column.
- **Breaking:** `fips.linalg.dottest` takes `rng=` instead of `seed=`, and its default is `None` (a new random stream each call) instead of 0. (#196)
- **Breaking:** `Space.offsets` is private, and `fips.covariance.distances.time_diff_matrix` is deleted. (#335)
- **Breaking:** `fips.methods.analytic.Whitened` and `Information` are removed; they had no reference page. (#384)
- **Breaking:** fips requires NumPy 2.0.2 or later, and the first pandas, SciPy, xarray and matplotlib that support NumPy 2. (#286)
- **Breaking:** a level the labels lack is a `ValueError`, and a block the space lacks a `KeyError`, everywhere. (#332)
- **Breaking:** an interval bin closed on the right is labeled by its right edge. (#342)
- **Breaking:** a positive number is checked once, so `gamma="0.5"`, `gamma=True` and `scale="2"` are refused as `sigma="2"` already was. (#442)
- **Breaking:** a kernel's `scale`, `nu` and `rtol` are checked as numbers, and a time scale needs a unit. (#487)
- **Breaking:** a `Space` refuses blocks whose shared level has different time zones or no common dtype. (#492)
- xarray is an optional dependency, needed only by `Vector.to_xarray`. (#281)
- A prior error covariance that is zero everywhere raises. (#173)
- The reduction in `Posterior.uncertainty` compares with the prior the method used, so observations that tell nothing reduce nothing.
- The errors for an offset that is not a `Vector` and for an unnamed index level say how to fix them.
- Every covariance form but a matrix-free one is checked for positive semidefiniteness. (#373)
- A dense covariance is factored once for its log-determinant, condition number and solvers, kept once, and an ill-conditioned one warns once; a sparse one keeps its LU. (#352, #441, #496)
- `Covariance.from_blocks` of blocks on the diagonal keeps each block's form, as `block_diag` does. (#497)

### Fixed

- A covariance that is not positive semidefinite raises `LinAlgError`. (#501)
- A correlation model written outside fips is checked symmetric and positive semidefinite when a covariance is built from it, and a custom `CorrelationModel` with a diagonal other than one is refused. (#425, #486)
- The negation, a negative multiple and the difference of covariances are plain operators, not covariances that skip the positive-semidefinite check.
- Block-diagonal, Kronecker and matrix-free forms stay structured when selected, nested, placed in `from_blocks`, added to a diagonal form or multiplied by zero, and `from_blocks` stays sparse when its dense blocks leave it at most a quarter full. (#268, #269, #349, #354)
- The analytic information form factors a dense `S_z` once for every output and every trial. (#273)
- `Posterior.recovery` builds no n × n identity and keeps a sparse `W` sparse, and refuses a level that is not a probability with a `ValueError`. (#267, #328)
- `Posterior.leverage` projects onto `H x` without the offset, and a state that models nothing raises a `ValueError` that says so. (#348, #455)
- `Posterior.desroziers(by=)` never groups observations of different blocks together and groups them as `data_worth` and `candidate_worth` do. (#339, #499)
- `bias_block` makes a `pd.Grouper`'s bins once for every block, and `blocks=` names each block once, as the space keeps it. (#261, #263)
- `sum` and `mean` bin a multi-day `Grouper` over all the blocks together, and aggregating by time-zone-aware intervals works when the labels and the bins have different time units. (#426, #489)
- `series + vector` is refused, as `vector + series` is, instead of combining by position. (#262)
- An `Operator` refuses an infinite value, as it does a NaN, in every form, and a `Problem` refuses a NaN or infinite prior, observation or offset. (#279, #284)
- `Covariance.diagonal` reads a `Series` of variances by label. (#323)
- `fips.linalg` forms refuse a `DataFrame` or `Series` and complex data. (#325)
- Latitude and longitude levels are read by name, and impossible latitudes are rejected. (#330)
- Subtracting a number from an `Operator` is Python's `TypeError`, as adding one is, and `sum()` adds operators and covariance models. (#347)
- A pandas `Index` where a `Space` belongs raises one `TypeError` that says what a `Space` is. (#443)
- `plot_comparison` raises when `x` does not identify the rows, draws series that share a name each with its own values and error, and calls an unnamed series "series 1". (#264)
- `typing.get_type_hints` resolves every public annotation, and `fips.distributions` has an `__all__`.

## [0.2.0b2] - 2026-11-03

### Added

- **Aggregates and what the observations are worth.** `Posterior.uncertainty(W)` gives the prior and posterior standard deviation and the reduction (1 − posterior/prior) of each aggregate (a row of `W`, a trend or a season, or each state element) without an n × n matrix. `Covariance.aggregate(W)` gives `W S Wᵀ`. `Posterior.data_worth` says what each group of observations adds to an aggregate and its share of DOFS, and `std_alone` and `reduction_alone` say what the group is worth alone on the prior. `Posterior.candidate_worth` says what candidate observations that are not in the problem would add. `fips.aggregate.sum` and `mean` take `dropna`, which leaves out the labels a key cannot place and the blocks it does not name. (#142, #143, #144, #151)
- **Information content.** `Posterior.dofs_per_element` is the diagonal of the averaging kernel on the state's labels (it sums to `dofs`), and `Posterior.information_content` is the Shannon information, −½ ln|I − A|, in nats. `summary()` gains an `information_content` column after `dofs`. Neither forms the gain or an n × n kernel. (#27, #169)
- **Chi-squared tests.** `Posterior.chi2_tests()` returns Rodgers' (2000, chapter 12) four chi-squared tests with their degrees of freedom, reduced chi-squared and p-values, one row each: `innovation` (z − H x₀ − c, the existing `chi2`), `residual` (z − H x̂ − c), `modeled_increment` (H (x̂ − x₀)) and `increment` (x̂ − x₀). In a linear problem they are two equal pairs, and all four are one number when the rank of `H S₀` equals the number of observations; they differ in a nonlinear retrieval. (#27, #170)
- **Synthetic truth.** `Problem.simulate` draws a truth and its synthetic observations, `Covariance.sample` draws from N(0, S) without forming S where a form has a cheap root, and `Posterior.recovery` gives the exact error of the estimate when the data come from a world (the answer of a Monte Carlo loop over `simulate` and `with_data`, without sampling). (#20)
- The information form takes a dense or a Kronecker model-data mismatch. (#128, #130)

### Changed

- **Breaking:** `Covariance` refuses a matrix that is not positive semidefinite, with an eigenvalue below zero by more than roundoff. `Posterior.recovery` gives NaN, with a warning, for a variance below zero by more than roundoff. Covariances that models build or fips computes are not checked. (#149)
- **Breaking:** `Covariance.from_blocks` refuses a block that lacks variances. (#127)
- **Breaking for a custom method:** the `Solution` protocol gains required members: `dofs_per_element()`, `information()` and `chi2_tests()`, which replaces `increment_chi2()`.
- `fips.solve` factors the analytic method's matrix by Cholesky at the gamma it was given, where it eigendecomposed it. The first `Posterior.with_gamma` eigendecomposes the same problem and keeps that, so later `with_gamma` calls stay cheap. Results agree to 1e-10 (Desroziers to 1e-9).

### Fixed

- A covariance model on a level of times measures it alone, wherever the level sits among the levels. A level of datetimes that was not first used to be cast to float nanoseconds, so `Exponential(["x", "t"], 1.0)` returned the identity with no error; such calls now raise. (#163, #164)
- A covariance model on a level of strings names the level and says a model needs numbers (coordinates) or times, where numpy's `could not convert string to float` came out. (#158, #159)
- `plot_comparison` matches the errors to the series by label. The error band and bars were read by position, so a standard deviation `Series` in another order gave each point another point's uncertainty. A plain array or list is still read by position and must be as long as the series. (#166)
- The numpy, scipy and xarray floors are raised. (#145, #146)

## [0.2.0b1] - 2026-10-27

fips 0.2 replaces the pandas-backed structures of 0.1 with labeled linear
algebra: a `Space` of labels, values on it (`Vector`), matrices between spaces
(`Operator`, `Covariance`) kept in their cheapest form, covariances written as
models, a `Problem` that checks its labels once, and `fips.solve`, which returns
a `Posterior`. Almost every name of 0.1.0b9 changes. The numbers of a
solve do not change: the analytic method gives the posterior the Bayesian
estimator gave, to 1e-10 and on the paper-1 reference run to 6e-14.
([#82](https://github.com/jmineau/fips/issues/82))

### Added

- **`Space` and `Vector`.** A `Space` is the labels of a state, of the
  observations or of one axis of a matrix: ordered named blocks, each labeled by
  its own pandas index, together one `MultiIndex` with the `block` level first
  (a level one block lacks is NaN on its rows, and every level keeps its dtype).
  `select(block)`, `slice(block)`, `offsets`, `from_index`, `align(other)` (an
  exact join that names the labels on one side only) and `round_labels`. A
  `Vector` is read-only values on a space: `from_series`, `from_blocks`,
  `v["flux"]` (a `Vector` of that block, labeled as it was given), `to_series`
  (`to_series("flux")` gives one block on its own labels, without the `block` level),
  `to_xarray`, `align`, `combine_first` and `round_labels`. ([#82](https://github.com/jmineau/fips/issues/82))
- **`Operator`, a matrix with a `Space` on each axis**, in its cheapest form (a
  dense array, a SciPy sparse matrix, a diagonal, Kronecker factors):
  `Operator(matrix, rows, cols)`, `Operator.from_frame(frame)`,
  `Operator.from_blocks({(row_block, col_block): block}, rows=, cols=)` (a
  labeled block is placed by its labels: a label it has no entry for is zero, a
  label the space lacks raises, a sparse block stays sparse), `op["co2",
  "flux"]`, `op @ vector`, `op @ op`, `+`, `-`, a scalar `*` or `/`, `T`,
  `align`, `round_labels`, `dense()`, `sparse()` (a SciPy CSR array) and
  `to_frame()`. Products and sums first match the labels they meet on, in any
  order. ([#82](https://github.com/jmineau/fips/issues/82))
- **`Covariance`, an `Operator` from a space to itself**, with
  `Covariance.diagonal(variances, space)` (kept as the diagonal),
  `Covariance.block_diag` (each part keeps its form; parts by block name
  too), `variances`, `solve`, `logdet`, `quadratic_form` and `sqrt`, each done
  the way its form makes cheap. A dense or sparse matrix that is not symmetric
  (its largest `|A - A^T|` past 1e-10 of its largest entry) raises, naming the two
  entries. ([#82](https://github.com/jmineau/fips/issues/82))
- **`fips.linalg`, the unlabeled forms**: `DenseOperator`, `SparseOperator`,
  `DiagonalOperator`, `BlockDiagonalOperator` and `KroneckerOperator`
  (a covariance kept as its factors, for any row order and any subset of the
  product), subclasses of SciPy's `LinearOperator` with `dense`, `diagonal`,
  `trace`, `solve`, `logdet` and `sqrt`; `A @ B` and `A + B` keep the cheapest
  exact form, and a sparse product past a quarter full is dense.
  `as_linear_operator` and `dottest`. A form copies its input and makes the copy
  read-only. A large product of a sparse matrix and a dense one runs on threads,
  SciPy's result bit for bit: the CPUs the process may run on (a Slurm job's, not
  the node's), and no more than `OMP_NUM_THREADS` when that is set. ([#82](https://github.com/jmineau/fips/issues/82), [#6](https://github.com/jmineau/fips/issues/6))
- **Covariance models**, exported from `fips`: a correlation model times
  standard deviations, `model.with_std(std)`. `Exponential`, `Gaussian` and
  `Matern` decay with the distance along some levels (a datetime level with a
  time scale such as `"30D"`, numeric levels, or latitude and longitude with
  `metric="haversine"` or `"chordal"`); `Constant`; `Independent`, the identity;
  `Kronecker(a, b, ...)`, kept as its factors. `within=` keeps a model inside
  groups of labels and sparse between them (`within=["site",
  "obs_time.date"]`, `within="time.hour"`). Parameters are checked when a model
  is made. `with_std` takes the standard deviations as a `Vector` (the
  `Covariance` on its space, at once), a number, or a pandas Series on the
  labels of the block it is built on (lined up by label; a missing or extra
  label raises); a plain array raises, since it has no labels. Models add,
  `Covariance.block_diag` takes them by block name, and
  `build(space)` puts one on a space (`fips.covariance.CovarianceModel`); a new
  kind is a subclass of `fips.covariance.CorrelationModel`.
  `fips.covariance.distances.chordal_matrix`. ([#82](https://github.com/jmineau/fips/issues/82))
- **`Problem(prior, prior_cov, obs, obs_cov, forward, offset=None)`**, the
  inputs of a solve, their labels checked once by an exact join, each held in
  its own form; a covariance model is built on the prior's or the observations'
  space. `predict(x)` is `H x + c` for any state; `aggregate(W)` is the problem
  of aggregated observations (`W z`, `W H`, `W S_z W^T`, `W c`); `restrict(keep)`
  solves for part of the state and holds the rest at its prior (its `H x_0` moves
  into the offset). ([#82](https://github.com/jmineau/fips/issues/82))
- **`fips.solve(problem, method="analytic", **options)`** returns a `Posterior`;
  each method declares its options once (`fips.methods.analytic.AnalyticOptions`:
  `gamma`, positive and finite), an unknown method or option raises with the
  names it knows, and `fips.available_methods()` lists the methods. ([#82](https://github.com/jmineau/fips/issues/82), [#29](https://github.com/jmineau/fips/issues/29), [#12](https://github.com/jmineau/fips/issues/12))
- **`Posterior`**, the answer, labeled: `estimate` (and `mean`), `variances`,
  `cov(W)` and `averaging_kernel(W)` (of the state, or of aggregates of it
  without the `n x n` matrices; the averaging kernel of aggregates is
  `W A W*`, as IMI computes it), `kalman_gain`, `modeled_obs`, `innovation_cov`
  (`H S_0 H^T + S_z / gamma`), `desroziers(by=)` (a DataFrame of the
  diagnosed and the specified observation error variances), `leverage(x)`, the
  scalars `dofs`, `chi2`, `reduced_chi2`, `r2`, `rmse` and
  `uncertainty_reduction`, and `summary()`, a one-row DataFrame that stacks over
  many solves. `with_gamma(g)` and `with_data(obs)` reuse the factorization
  instead of solving again. A method's solution answers the
  `fips.posterior.Solution` protocol, so a new method gets all of it.
  ([#82](https://github.com/jmineau/fips/issues/82), [#22](https://github.com/jmineau/fips/issues/22), [#23](https://github.com/jmineau/fips/issues/23), [#8](https://github.com/jmineau/fips/issues/8))
- **The analytic method's information form, chosen by size.** With fewer
  state elements than observations (`n < m`) and a model-data mismatch that
  is diagonal, sparse or block diagonal, `fips.solve` factors the prior
  instead of the observations: with `S_0 = R R^T` (the form's own square root;
  through the factors' Cholesky factors for a Kronecker `S_0`), it
  eigendecomposes the `n x n` matrix `R^T H^T S_z^-1 H R` instead of the
  `m x m` one, holds `n x n` instead of `m x m`, and gives the same posterior
  (both forms are held to the closed-form oracle at 1e-10; `with_gamma` and
  `with_data` work in both). Otherwise, and when `S_0` has no Cholesky
  factor, the whitened form (under Changed). There is no option: the choice
  is logged at DEBUG.
  With `n = 300`, `m = 10,000` and a diagonal `S_z` on one core, a solve
  with the variances, DOFS and chi-squared takes 0.14 s at a 238 MB peak
  (194 s and 3.4 GB in the whitened form); at `n = 500`, `m = 5,000` a
  posterior holds 2 MB after the solve instead of 220 MB.
  ([#90](https://github.com/jmineau/fips/issues/90))
- **`fips.aggregate.sum` and `fips.aggregate.mean`**: an aggregation `W`, a
  sparse `Operator` from a space to groups of its labels (levels, a
  `pandas.Grouper` with a frequency, an `IntervalIndex` of bins, or a Series
  that maps a level's values to groups). **`fips.offset_block(obs_space, by)`**:
  a block of unknown offsets for the state, one per group of observations, with
  the forward block that adds each to its observations. ([#82](https://github.com/jmineau/fips/issues/82), [#28](https://github.com/jmineau/fips/issues/28))
- **Documentation for 0.2**, in three sections: Getting Started (installation, a
  first problem, the terminology), the User Guide (with both example notebooks)
  and the API Reference, with a page for every public attribute. All of it is
  rewritten on the new objects. ([#82](https://github.com/jmineau/fips/issues/82), [#14](https://github.com/jmineau/fips/issues/14))

### Changed

- **The solve whitens and keeps its factorization.** The analytic method
  whitens with the Cholesky factor of the observation covariance (or the square
  root of its diagonal), eigendecomposes one `m x m` matrix (the `n x n` matrix
  of the information form, under Added, when that is smaller and the
  observation covariance allows it), and derives the estimate, the variances,
  the DOFS and the chi-squared from the factors without forming anything
  `n x n` in the whitened form. It eigendecomposes with LAPACK's `evd` driver,
  which many equal eigenvalues do not slow down (SciPy's default `evr` took
  13 times as long on such a matrix), and with `evr` when there is not memory
  for `evd`'s workspace. A sum `H S_0 H^T + S_z` that roundoff has tipped off
  positive-definite no longer matters, but the observation covariance itself
  must be positive-definite (one that is not raises `LinAlgError`). A whitened
  solve with more than 5,000 observations and more than twice as many
  observations as state elements logs a warning. On an slv-like problem
  (n = 18,720, m = 2,858, a Kronecker prior covariance) a solve with the
  variances, DOFS and chi-squared took 6.7 s at a 1.6 GB peak (20.8 s and
  9.2 GB before) and each further gamma 0.11 s. ([#22](https://github.com/jmineau/fips/issues/22), [#23](https://github.com/jmineau/fips/issues/23))
- **The inputs are matched by label, exactly** (breaking). `InverseProblem`
  filled the labels a matrix lacked with zeros (with a "Partial overlap"
  warning), dropped the extra ones, and filled a misspelled block name with
  zeros; a `Problem` raises and names them. A covariance that lacks a label's
  variance raises the same way. A Jacobian that covers only some cells is
  placed with `Operator.from_blocks`. ([#24](https://github.com/jmineau/fips/issues/24), [#80](https://github.com/jmineau/fips/issues/80), [#82](https://github.com/jmineau/fips/issues/82))
- **Labels are kept as given** (breaking): no conversion to numbers (site codes
  `"010"` stay strings) and no rounding (`round_index=6` is gone); round on
  purpose with `round_labels`. Duplicate, missing and unnamed labels raise a
  `ValueError` that names them. ([#77](https://github.com/jmineau/fips/issues/77), [#78](https://github.com/jmineau/fips/issues/78))
- **New names, from one table** (breaking): `obs`, `prior`, `forward`,
  `prior_cov`, `obs_cov`, `offset` and `estimate` everywhere, the method
  `"analytic"` (was the estimator `"bayesian"`), and lowercase statistics
  (`dofs`, `r2`, `rmse`). `Problem` takes `(prior, prior_cov, obs, obs_cov,
  forward, offset)`, where `InverseProblem` took `(obs, prior, forward_operator,
  modeldata_mismatch, prior_error, constant)`: pass them by name.
- **Covariances take standard deviations**, where the error components took
  variances. ([#82](https://github.com/jmineau/fips/issues/82))
- **Vectors and operators are read-only and own their data**: each copies its
  input, so changing the original afterwards leaves it as it was. ([#82](https://github.com/jmineau/fips/issues/82))
- **A problem is not solved in place**: `fips.solve(problem)` returns the
  posterior and leaves the problem as it was. ([#12](https://github.com/jmineau/fips/issues/12))
- **The `flux` extra is renamed `viz`** and installs matplotlib only, for
  `plot_comparison`; cartopy and `h5py` are no longer installed, and `joblib` is
  no longer a dependency. ([#82](https://github.com/jmineau/fips/issues/82))
- **fips logs and never prints**: the solve's records go to the `fips.methods`
  logger, and statistics are returned (`Posterior.summary()`). ([#8](https://github.com/jmineau/fips/issues/8))
- **The distance functions drop the options nothing used.**
  `haversine_matrix(lats, lons)` takes degrees and gives kilometers on a sphere
  of radius 6371 km: its `deg=` and `earth_radius=` are gone (for radians, pass
  `np.degrees(lats)`), and `time_diff_matrix(times)` always gives the absolute
  differences: its `absolute=` is gone. No distance changes. ([#82](https://github.com/jmineau/fips/issues/82))

### Removed

- **The 0.1 structures**: `Block`, the old `Vector`, `Matrix`, `MatrixBlock`,
  `ForwardOperator` and `CovarianceMatrix`, with `fips.base` (`Structure`,
  `Structure1D`, `Structure2D`, the block mixins, `xselect`, `Pickleable`),
  `fips.matrix`, `fips.operators`, `fips.indexes` and `convolve`. Use `Vector`,
  `Operator` and `Covariance`; save with `pickle`. 0.1 pickles do not load.
  ([#82](https://github.com/jmineau/fips/issues/82), [#77](https://github.com/jmineau/fips/issues/77))
- **`InverseProblem`, `Estimator`, `BayesianSolver`, `ESTIMATOR_REGISTRY` and
  `available_estimators`** (`fips.estimators`): use `Problem`, `fips.solve` and
  `available_methods`. ([#82](https://github.com/jmineau/fips/issues/82), [#12](https://github.com/jmineau/fips/issues/12))
- **The error components and kernel factories**: `ErrorComponent`,
  `DiagonalError`, `BlockDecayError`, `KroneckerError`, `CovarianceBuilder`,
  `ConstantCorrelation`, `RaggedTimeDecay`, `GridTimeDecay` and
  `GridSpatialDecay`; `fips.metrics` moved to `fips.covariance.distances`. The
  covariance models give the same matrices, bit for bit. ([#82](https://github.com/jmineau/fips/issues/82))
- **`ObsAggregator` and `integrate_over_time_bins`** (`fips.aggregators`): use
  `fips.aggregate` and `Problem.aggregate`. ([#82](https://github.com/jmineau/fips/issues/82))
- **`InversionPipeline`, the subpackage `fips.problems` (`FluxProblem`,
  `FluxInversionPipeline`, `FluxPlotter`) and `fips.filters`**: fips knows no
  science domain. A flux inversion is a `Problem` whose blocks are read by name;
  its workflow and its maps are the caller's. ([#82](https://github.com/jmineau/fips/issues/82), [#8](https://github.com/jmineau/fips/issues/8), [#9](https://github.com/jmineau/fips/issues/9), [#10](https://github.com/jmineau/fips/issues/10), [#11](https://github.com/jmineau/fips/issues/11), [#13](https://github.com/jmineau/fips/issues/13))
- **`fips.visualization.compute_credible_interval` and `plot_error_norm`**:
  `plot_comparison` is the one plot. ([#82](https://github.com/jmineau/fips/issues/82), [#20](https://github.com/jmineau/fips/issues/20))

### Fixed

Bugs of 0.1.0b9 that the objects replacing them do not have:

- `Estimator.leverage` raised on every state vector; `Posterior.leverage`
  gives the leverage matrix. ([#81](https://github.com/jmineau/fips/issues/81))
- `KroneckerError` built a wrong covariance, with no warning, when the rows
  were not in the order of its kernels; a `Kronecker` model is right for any
  order and any subset of the product. ([#76](https://github.com/jmineau/fips/issues/76))
- Two labels that rounding made equal became one, and the posterior had fewer
  entries than the state; duplicate labels now raise. ([#78](https://github.com/jmineau/fips/issues/78))
- A sparse prior error or model-data mismatch raised or returned an
  `np.matrix`; dense and sparse inputs now work in any combination. ([#79](https://github.com/jmineau/fips/issues/79))
- A pandas-sparse frame with a fill other than 0 or NaN, or with a stored NaN,
  was read with zeros in their place; `Operator.from_frame` raises. ([#67](https://github.com/jmineau/fips/issues/67), [#63](https://github.com/jmineau/fips/issues/63))
- A block selected out of a vector or a matrix came back with float labels for
  integer ones, or with the other blocks' levels; a block now comes back
  labeled as it was given. ([#46](https://github.com/jmineau/fips/issues/46), [#82](https://github.com/jmineau/fips/issues/82))
- A block of one element could not be built from a Series, and 2-D data gave a
  pandas error on pandas 2. ([#38](https://github.com/jmineau/fips/issues/38), [#51](https://github.com/jmineau/fips/issues/51))
- `plot_comparison` refused `None` as the error of one series, and took the
  `data` attribute of anything that had one. ([#57](https://github.com/jmineau/fips/issues/57), [#43](https://github.com/jmineau/fips/issues/43))
- `ObsAggregator` with one frequency key gave a row of zeros for an empty bin
  and mixed up the bins of labels out of time order; `fips.aggregate` does not.
  ([#98](https://github.com/jmineau/fips/issues/98))
- The README's multi-block example raised. ([#93](https://github.com/jmineau/fips/issues/93))
- `plot_comparison` drew `truth` by position; it draws it by label, as it
  does `errors`. ([#82](https://github.com/jmineau/fips/issues/82))
- `haversine_matrix` gave NaN for some exactly antipodal points: the
  half-angle term is clipped to [0, 1] against roundoff, as `chordal_matrix`'s
  already was. ([#108](https://github.com/jmineau/fips/issues/108))
- **`Posterior.r2` is the R² of the enhancement**, `corr(z - c, H x_hat)²`:
  the observations less the offset `c`, against `H x_hat`. 0.1.0b9's
  `Estimator.R2`, documented as `corr(z, H x_hat)²`, computed
  `corr(z, H x_hat + c)²`, the offset included, so a background that varies
  from day to day raised it whatever the fit of the state: with 200 synthetic
  observations and a background of standard deviation 1, it gave 0.78 for a
  fit whose enhancement R² is 0.27. Without an offset, or with a constant one,
  the number is the same as before.
  ([#116](https://github.com/jmineau/fips/issues/116))

## [0.1.0b9] - 2026-10-09

### Added

- `fips.__version__`.
- The API reference has a page for each class, with tables of its attributes and
  methods, and a subclass links to the members it inherits. The base classes
  (`fips.base`) and `Estimator` have reference pages.

### Changed

- **Requires Python 3.11 or newer** (breaking): Python 3.10 reaches its end of
  life in October 2026. Tested on 3.11 through 3.14.
- The version now comes from git tags (setuptools-scm). An install from git
  between releases reports a development version such as
  `0.1.0b9.dev3+g1a2b3c4` rather than the last release's number.

### Removed

- **`JacobianBuilder`** (breaking): it called PYSTILT's `Model` API, which
  PYSTILT 0.1.0a23 removed. PYSTILT now builds the Jacobian itself
  (`project.jacobian()`); wrap its matrix in a `MatrixBlock` (see Usage). The
  `flux` extra no longer installs `pystilt`.
  ([#5](https://github.com/jmineau/fips/issues/5))
- **`fips.problems.flux.transport`** (breaking), which held only
  `transport.stilt.errors`. It read STILT-R column names from PYSTILT's old
  `by-id` simulation folders; PYSTILT computes the transport error itself
  (`sim.transport_error`).
- The `typing-extensions` dependency (`typing.Self` is in the standard library
  from Python 3.11).

## [0.1.0b8] - 2026-09-29

### Changed

- **`JacobianBuilder` selects PYSTILT simulations by variant** (breaking;
  requires `pystilt>=0.1.0a21`). PYSTILT projects are
  now receptors crossed with named variants, each with at most one footprint,
  so `build_from_target(target, flux_times, variant)` takes the variant name
  (`"hrrr"`) where it took a footprint name. Regenerating footprints from
  stored particles moves to the keyword `footprint=FootprintConfig(...)`.
  `mets` is gone (a variant fixes its met). Selection goes through
  `model.simulations.sel(...)`, so `subset_hours` filters on the receptor's
  time instead of parsing directory names, and an unknown variant raises
  `KeyError`. `build_from_grid` and `build_from_coords` follow.

### Added

- `InverseProblem.prior_obs_error` (and `FluxProblem.prior_concentration_error`):
  the prior error covariance mapped into observation space, `H S_0 H^T`, as a
  labelled `CovarianceMatrix` on the observation index. Its diagonal is the
  prior's share of each observation's error budget; the solve already
  computed it, so this only exposes it (`Estimator.S_y0`).

### Fixed

- `transport.stilt.errors` used `matplotlib` in a return annotation without
  importing it; it is now imported under `TYPE_CHECKING`.
- Restored the Code Quality gates, which had failed on `main` since 0.1.0b6:
  docstrings in `transport.stilt.errors` are in imperative mood, and the
  remaining private helpers and nested functions have one-line docstrings
  (docstring coverage is back to 100%). The `@overload` stubs in `filters`
  carry a docstr-coverage excuse rather than a docstring, which ruff forbids.

## [0.1.0b7] - 2026-09-17

### Added
- `JacobianBuilder.build_from_target(target, flux_times, footprint)`: the
  primary Jacobian entry point. `target` is any PYSTILT spatial target
  (`stilt.Grid`, `stilt.Mesh`, `stilt.Zones`, an xarray grid, or a coords
  list), and the Jacobian's column index is the target's state index
  (`(cell, time)` for meshes and zones). Pass a `stilt.FootprintConfig` as `footprint` to
  regenerate each footprint from stored trajectories on that grid instead of
  regridding a stored raster. `build_from_grid` and `build_from_coords` are
  now thin aliases. Requires PYSTILT with spatial targets (> 0.1.0a8).

## [0.1.0b6] - 2026-09-02

### Added
- `.zenodo.json` citation metadata; releases are archived (and DOI-minted) on Zenodo

### Fixed
- Flaky Windows Tk test failures (force Agg matplotlib backend in tests)

## [0.1.0b5] - 2026-06-17

### Fixed
- **Singular-matrix failures in covariance solves** (`Estimator`): the Kalman gain `K`, `leverage`, `cost`, and `reduced_chi2` solved covariance systems with `scipy.linalg.solve(..., assume_a="pos")`, which forces a Cholesky factorization that requires *numerical* positive-definiteness. For `A = H S_0 H^T + S_z`, when `A` is ill-conditioned (a wide eigenvalue spread, with `H S_0 H^T` large relative to `S_z`) roundoff in forming `A` can tip it just off positive-definite even though it is positive-definite in exact arithmetic, raising `LinAlgError: singular matrix`. Covariance solves now go through a shared `_solve_psd` helper that keeps the fast Cholesky path and falls back to a backward-stable symmetric `LDL^T` solve (`assume_a="sym"`) with a warning. This generalizes and replaces the machine-epsilon jitter previously added in `reduced_chi2` (0.1.0b3).

## [0.1.0b4] - 2026-06-17

### Added
- **`JacobianBuilder.build_from_grid`** (`fips.problems.flux.transport.stilt`): Build the Jacobian from an xarray target grid (`lon`/`lat` or `x`/`y`; `NaN`-masked cells) or a coords list, conservatively regridding each footprint onto it. `build_from_coords` is now a thin wrapper that forwards to it. Advances the "build Jacobian from geometries or nested grid" roadmap item.

### Changed
- **PYSTILT dependency bumped to `>=0.1.0a3`** (`pyproject.toml`): requires the conservative `Footprint.aggregate` (the old nearest-point sampling undercounted coarse-grid sensitivities), which `build_from_grid` and `build_from_coords` rely on.

### Fixed
- **Parallel footprint loading in JacobianBuilder** (`build_from_coords`): Footprints are now loaded inside each parallel worker instead of serially before dispatch, eliminating a major NFS I/O bottleneck. Hours filtering is applied up-front by parsing the sim_id to avoid dispatching workers for footprints that would be discarded.
- **Unnamed time column causing MatrixBlock validation error** (`_build_jacobian_row_from_path`): `Footprint.aggregate` returns a DataFrame whose column index has `name=None`; this caused "All levels in the columns must be named." Fixed by setting `agg.columns.name = "time"` before stacking.

## [0.1.0b3] - 2026-05-12

### Added
- **Publish workflow** (`.github/workflows/publish.yml`): Added GitHub Actions workflow that builds the sdist and wheel, publishes to PyPI via OIDC trusted publishing, and creates a GitHub Release with the changelog entry — all triggered on `v*.*.*` tag pushes.
- **Desroziers diagnostic** (`Estimator.desroziers`, `InverseProblem.desroziers`): Desroziers et al. (2005) diagnosed observation error covariance, estimated from the innovation and analysis departure vectors. Symmetrized for single-realization use. Available as a numpy array on the estimator and as a `CovarianceMatrix` with pandas indexing on the problem.
- **Enhanced flux inversion summary** (`FluxInversionPipeline.summarize`): Comprehensive statistical summary including negative cell count/percentage, per-timestep mean flux table with prior/posterior/change columns, and posterior flux trend via linear regression (slope, R², p-value).

### Fixed
- **Singular matrix handling in chi-squared calculation** (`Estimator.reduced_chi2`): Added machine epsilon regularization to the diagonal of S_z and S_0 covariance matrices before solving to prevent singular matrix errors when observations are heavily aggregated (e.g., 3-day windows). This stabilizes the linear solve without significantly affecting the chi-squared value.
- **Flux map edge clipping** (`FluxPlotter.fluxes`): Map extent now expands by half a cell width beyond the outermost cell centers, so edge cells are fully visible instead of being clipped at their centers.
- **Jacobian builder error handling** (`JacobianBuilder.build_from_coords`): Added validation to raise helpful error when no Jacobian rows are produced, with counts of failed simulations and resolution info.

### Changed
- **PYSTILT dependency migrated to PyPI** (`pyproject.toml`): Replaced git source reference with `pystilt>=0.1.0a1` now that pystilt is published as an alpha package on PyPI. Updated `JacobianBuilder` to use the new `model.footprints[name].load(...)` API (replacing the removed `model.get_footprints()` method).
- **PYSTILT API rename** (`fips.problems.flux.transport.stilt`): Updated call sites to match renamed PYSTILT methods — `Simulation.read` → `Simulation.from_directory`, `Trajectory.read` → `Trajectory.from_parquet`.
- **Concentration plot improvements** (`FluxPlotter.concentrations`): Overhauled the concentration timeseries plot for better readability:
  - Raw observations shown as subtle background dots (smaller, more transparent)
  - Smoothed lines use a time-based rolling window (`rolling_window`, default 30 days) instead of a fixed fraction of data length
  - Grey shaded spans highlight data gaps exceeding `gap_threshold` (default 7 days), with rolling mean lines broken at gaps
  - Y-axis auto-scaled to the 1st–99th percentile range to prevent outlier stretching
  - Clean legend built from smoothed lines only, with a "no data" entry when gaps exist
- **location_mapper optimization** (`fips.problems.flux.transport.stilt.builder`): Refactored to use `index.to_frame()` instead of `reset_index()`/`set_index()` for more efficient index manipulation.
- **Jacobian row assembly delegates to `Footprint.aggregate`** (`build_jacobian_row_from_coords`): Coordinate rounding, spatial filtering, and time-bin integration are now handled by `stilt.Footprint.aggregate(coords, time_bins)`. The builder is now a thin assembler: call `fp.aggregate()`, stack time into the index, attach the `(obs_location, obs_time)` row index. Removed `calc_digits` and the direct `integrate_over_time_bins` import from this module.
- **PYSTILT `resolution` parameter renamed to `footprint`** (`build_from_coords`, `build_jacobian_row_from_coords`, `get_footprint`, `load_footprint`): Accepts a named footprint config key (string) or `None` for the finest available footprint. Removes the old `"{xres}x{yres}"` resolution string convention.
- **`errors.py` received from PYSTILT** (`fips.problems.flux.transport.stilt.errors`): Transport error estimation module (particle ensemble error analysis) moved here from the `stilt` package where it did not belong.

## [0.1.0b2] - 2026-03-23

### Added
- **Terminology & Notation documentation page**: Added comprehensive `docs/terminology.rst` page explaining:
  - Mathematical notation framework (lowercase for vectors, uppercase for matrices)
  - Subscript conventions (_0 for *a priori* / prior, _z for observation space)
  - Hat notation (^ for *a posteriori* / posterior)
  - Forward model relationship (z - c = y, y = Hx)
  - Quick reference table for all mathematical symbols
  - Diagnostic metrics (DOFS, χ², R²)
  - Inverse problem terminology glossary
- **Cross-references to terminology**: Added links to the terminology page from `getting_started.rst`, `usage.rst`, `reference/estimators.rst`, and `reference/inverse.rst` for easy navigation
- **Regularization factor (gamma) for BayesianSolver**: Added `gamma` parameter to control the balance between fitting observations and staying close to the prior. The regularization factor (γ) multiplies the observation term in the cost function: `J(x) = (x - x_0)^T S_0^{-1} (x - x_0) + γ*(z - Hx)^T S_z^{-1} (z - Hx)`. Values > 1 increase weight on data fitting (less regularization), while values < 1 decrease weight on data fitting (more regularization). Default is γ=1.0 (standard Bayesian inversion).
- **Estimator kwargs in pipeline**: Added `estimator_kwargs` parameter to `InversionPipeline.run()` and `FluxInversionPipeline.run()` methods to allow passing estimator-specific parameters (e.g., `gamma` for BayesianSolver) during the solve step.

### Changed
- **Pipeline step ordering** (`fips.pipeline`): Reordered `InversionPipeline.get_inputs()` to load the constant/background term before building the model-data mismatch covariance. This ensures that enhancement values (background-subtracted observations) are available when calculating the model-data mismatch covariance, which is essential for flux inversion problems where the MDM may depend on the enhancement rather than raw concentrations.

### Fixed
- **Pandas 3.x compatibility**: Fixed compatibility issues with pandas 3.x for datetime subtypes and MultiIndex operations:
  - **MultiIndex coordinate rounding** (`fips.problems.flux.transport.stilt.builder`): Updated coordinate rounding to use `get_level_values().round()` pattern instead of direct rounding, which is required for pandas 3.x MultiIndex operations
  - **DateTime subtype casting** (`fips.aggregators`): Added automatic dtype casting when binning datetime data to handle pandas 3.x datetime64 subtypes (e.g., datetime64[us] vs datetime64[ns]), preventing ValueError when dtypes differ between time data and bin edges
  - **Test coverage**: Added comprehensive test suite in `test_stilt_builder.py` to verify MultiIndex rounding behavior across pandas versions
- Handled series vs dataframe when reordering levels during reindexing in `fips.base.Structure`.

## [0.1.0b1] - 2026-03-02

### Added

This is the first beta release of FIPS (Flexible Inverse Problem Solver). The project has transitioned from Calendar Versioning (2025.10.0) to Semantic Versioning to better reflect development maturity and API stability.

#### Core Framework
- **Vector & Matrix structures**: Native support for state vectors and observation vectors with pandas MultiIndex for N-dimensional alignment
- **Operators**: Forward operators (H matrix) with flexible block-based construction and sparse matrix support
- **Covariance structures**: Prior covariance (S_a), observation error covariance (S_z), and posterior covariance computation
- **Estimators**: Bayesian MAP estimation with analytical solutions for linear inverse problems

#### Data Structures
- **Block architecture**: Modular `Block` and `MatrixBlock` objects for constructing large-scale problems from heterogeneous data sources
- **Index management**: Specialized indexing tools for aligning spatiotemporal coordinates across datasets
- **Sparse matrix support**: Optimized sparse data structures for memory-efficient large-scale computations

#### Processing & Analysis
- **Filters**: Data filtering and quality control tools
- **Aggregators**: Spatial and temporal aggregation of results with coordinate preservation
- **Kernels**: Covariance kernel functions for spatial and temporal correlations
- **Metrics**: Diagnostic metrics for inverse problem solution quality

#### Specialized Applications
- **Flux inversion problem**: Domain-specific implementation for atmospheric flux estimation
- **Pipeline support**: Workflow orchestration for multi-step inverse problem solutions

#### Visualization & I/O
- **Visualization tools**: Plotting utilities for state vectors, operators, and covariance structures
- **Serialization**: Native pandas/xarray serialization for results

#### Development Tools
- Comprehensive test suite with 18 test modules covering all major components
- Full documentation with Sphinx, including API reference and example notebooks
- CI/CD workflows for testing, code quality, and documentation deployment
- Pre-commit hooks with ruff (linting/formatting) and pyright (type checking)

### Changed
- **Versioning scheme**: Migrated from Calendar Versioning (CalVer) to Semantic Versioning (SemVer)
- **Development status**: Updated from Alpha to Beta

### Notes
- This beta release is ready for testing and feedback from colleagues
- The core API is stable but may evolve based on user feedback before 1.0.0
- Installation available via pip from GitHub: `pip install git+https://github.com/jmineau/fips`
- Please report issues and edge cases at https://github.com/jmineau/fips/issues

[unreleased]: https://github.com/jmineau/fips/compare/v0.1.0b1...HEAD
[0.1.0b1]: https://github.com/jmineau/fips/releases/tag/v0.1.0b1

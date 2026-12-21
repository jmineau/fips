> **Keep this file current.** If you change the module layout, the build/test
> commands, or learn a new invariant or gotcha, update the matching section in
> the same change. A section that no longer matches the code is worse than no
> section: fix it or delete it.
>
> Personal or machine-specific notes (local paths, cluster setup) belong in an
> untracked file, not here. Anything matching `*.local.md` is gitignored for
> this (e.g. `CLAUDE.local.md`); add your tool's local files to `.gitignore` if
> they are not covered. Some agents stop reading `AGENTS.md` once a local
> instruction file exists, so import or reference it from yours.

# AGENTS.md: fips

Orientation for contributors and coding agents. Contribution mechanics are in
[CONTRIBUTING.md](CONTRIBUTING.md); the words (state, observation, forward
operator, prior covariance, ...) are defined in `docs/getting_started/terminology.rst`.

## What fips is

The **Flexible Inverse Problem Solver**: the posterior of an inverse problem
with a Gaussian prior and Gaussian errors, `z = H x + c + e` (or `F(x)`, a
`ForwardModel` the caller writes with its Jacobian), whose state and
observations are labeled by pandas indexes in named blocks. The methods
(`docs/guides/methods.rst`) cover linear, bounded, nonlinear, hierarchical,
ensemble and matrix-free problems, and fips samples the posteriors it cannot
give in closed form. Labels are matched, never positions; each matrix is kept in
its cheapest form (dense, sparse, diagonal, Kronecker factors). Beta: the API
may change between releases.

It is not a general optimizer, not a file format, and not tied to a science
domain: a flux inversion's workflow, maps and STILT code live in its user's
package (no domain subpackages, no lat/lon defaults, no cartopy). fips builds
no Jacobian: the caller places one with `Operator.from_blocks`, or writes it.

## Layout

```
src/fips/
  __init__.py       the public names (`__all__`), each from the module below that owns it
  _errors.py        FipsWarning, ConvergenceError, UnavailableError, and `warn`, which logs a warning and issues it
  space.py          Space: ordered named blocks, the padded MultiIndex, select, align
  vector.py         Vector: values on a Space (read-only), from_series/from_blocks
  operator.py       Operator: a fips.linalg form with a Space on each axis
  forward.py        Forward (what problem.forward is), ForwardModel (F and its Jacobian, or jvp/vjp), taylortest
  transforms.py     LogNormalForward, SoftplusForward: H on a positive T(u) of one block; prior_for
  problem.py        Problem: the inputs, checked once, and what needs no solve
  posterior.py      Posterior (labels a method's answer); the Solution and Options protocols
  aggregate.py      sum, mean (an aggregation W), bias_block
  _draws.py         the checks of a sampler's chains (R-hat, ESS, MCSE: `Posterior.diagnostics`) and their warnings
  distributions.py  LogNormal, HalfNormal, Uniform: the priors of a hyperparameter, on `_Distribution`
  _sweep.py         sweep, Sweep: a grid solved member by member; `_SCALES` and the check of their names
  _hierarchical.py  hierarchical, Hierarchical: Metropolis on the exact evidence, the state drawn at each kept
                    step (`_Built` the caller's function, `_Scales` the fast path)
  visualization.py  plot_comparison, plot_taylor_diagram (the `viz` extra: matplotlib)
  covariance/       Covariance and the models that write one down (public)
    covariance.py   Covariance: diagonal, block_diag, variances, solve, logdet, sqrt, sample, aggregate
    models.py       CorrelationModel, Independent, Kronecker, CovarianceModel (`with_std`: never an array)
    kernels.py      Exponential, Gaussian, Matern, Constant; within= groups
    distances.py    haversine_matrix, chordal_matrix
  methods/          solve, the method table (_METHODS), one module per method
    _shared.py      what the methods share: Whitened (m x m) and Information (n x n); `_choose` picks by size
    analytic.py     AnalyticOptions; `_analytic`, the posterior of the factors
    bounded.py      BoundedOptions; Bounded: the mode by an active set, draws by exact HMC (_Sampler) or rectified
    gauss_newton.py GaussNewtonOptions; GaussNewton: the mode by linearizations (Newton for a transform), draws by HMC
    ensemble.py     EnsembleOptions; Ensemble: batch EnSRF of the members and their runs (no Jacobian)
    variational.py  VariationalOptions; Variational: CG on the whitened system, Lanczos pairs (rank)
  linalg/           the unlabeled forms (public as fips.linalg)
    forms.py        LinearOperator and the Dense-, Sparse-, Diagonal- and MatrixFreeOperator it builds
    block.py        BlockDiagonalOperator
    kronecker.py    KroneckerOperator: a covariance kept as its factors
tests/              pytest; test_oracle.py: every exact method against the closed form; reference/ (its README)
docs/               Sphinx: getting_started/, guides/, tutorials/ (notebooks, and the `comparison.rst` page), reference/ (by topic), development/
```

Imports run one way: `space` < `vector`, `linalg` < `operator` < `forward` < `transforms`, `covariance` <
`problem` < `posterior` < `methods` < `_sweep` < `_hierarchical`, with `aggregate` and `visualization` on top; `_errors`
imports nothing of fips's, `distributions` and `_draws` only `_errors` (so `posterior` and the methods share it). No import of a fips module inside a function to dodge a cycle, none under `TYPE_CHECKING`. An optional third-party package (xarray, ArviZ) is imported inside the function that needs it, and under `TYPE_CHECKING` for its annotation.
`Covariance` does not import the models: `models.py` sets
`Covariance._block_diag_models`, so `Covariance.block_diag` takes model parts.
`posterior.py` imports no method: a method imports `posterior` and returns
`Posterior(problem, solution, options)`.

## Mental model

`Vector`s for the prior and the observations, an `Operator` for `H`, each
covariance a correlation model times standard deviations; `Problem` checks the
labels and builds the models; `fips.solve(problem)` returns the `Posterior`
(`docs/getting_started/first_problem.rst`). **An `Operator` is a forward model**
whose Jacobian is itself, so `Problem.forward` is one type, `fips.forward.Forward`,
a protocol both answer. A repeated inversion is a function that builds the `Problem`.

## Invariants

- **Labels are matched exactly, and kept as given.** `Problem.__init__` is the
  one place a solve's inputs are checked: `forward` (or a model's `rows` and
  `cols`), each covariance and the offset must have exactly the labels of the
  observations or the prior, in any order, or it raises naming the labels on
  one side only (`Space._align`).
  Nothing is zero-filled, converted to numbers or rounded unless the caller
  asks (`round_labels`). Duplicate, missing and unnamed labels raise. A prior
  error covariance that is zero everywhere raises; some zero variances do not.
- **`block` is the first level, and `Space` owns the padding.** A level one
  block lacks is NaN on its rows; `Space.index` pads (keeping each level's
  dtype) and `Space.from_index`/`select` strip, so `v[block]` and `op[r, c]`
  come back labeled as given. A one-level MultiIndex is held as its plain Index.
- **An operator's labels are beside its matrix.** `Operator.data` is a
  `fips.linalg` form in the order of `rows` and `cols`; every product, sum and
  placement aligns the other side first, and a result is built with `_like`
  (which keeps a `Covariance` a `Covariance`). Reorder with `form._select`,
  which keeps a Kronecker or block-diagonal form. A `ForwardModel` forward is
  kept as given; code that needs `H` reads `problem._operator` (refuses it).
- **A structure owns its data.** `Vector`, `Operator` and every form copy their
  input and make the copy read-only. A form built from arrays fips just made,
  or from a parent's read-only arrays, uses `_adopt` (no second copy). A `MatrixFreeOperator`
  keeps the SciPy operator it wraps; what is built from it stays products (`_MatrixFree*`).
- **A covariance is symmetric and positive semidefinite.** `Covariance(...)`
  (so `from_frame`, `from_blocks` and `Covariance.diagonal`) checks a dense or
  sparse matrix's symmetry to 1e-10 of its largest entry, without densifying,
  and `KroneckerOperator` its factors. It then builds `form._root`, which
  refuses an eigenvalue below zero by more than `n * eps * max|lambda|`, for
  every fips form, and keeps it for `sample`. What fips computes from
  covariances or models (a sum, a nonnegative multiple, a reordering, a block
  diagonal, `W S W^T`, a posterior, a model's `build`) is built with
  `Covariance._computed`, which skips both checks: its roundoff can come near 1e-10, and each is positive
  semidefinite by construction (a model written outside fips is checked by the base `CorrelationModel._form`). What need not be
  (`-C`, a negative multiple, `C - D`) is a plain `Operator`, which `Problem`
  refuses as a covariance. A variance a posterior reports as a
  standard deviation goes through `posterior._std`: below zero by up to
  `sqrt(eps)` of `(sum_i |x_i| sigma_i)^2` it is 0, further below it is NaN, logged.
- **Sparse stays sparse.** A sparse matrix is a SciPy matrix, never a
  pandas-sparse frame (one enters only through `Operator.from_frame`, with a
  fill of 0 or NaN). Products and sums keep the cheapest exact form; a product
  past a quarter full is dense (the rule is in `linalg/__init__.py`). Compute
  with `.data`, not `dense()` or `to_frame()`, except where a dense matrix is
  the point: the analytic method densifies `H S_0` (`m x n`), `H S_0 H^T` and a
  non-diagonal `S_z` (`m x m`; Gauss-Newton, each step's `J S_0`, `J S_0 J^T`),
  and `post.cov()` forms `n x n` only when read. `"variational"` forms nothing `n x n` or `m x m`.
- **The problem is the question, the posterior the answer.** `Problem` holds
  what needs no solve and no `m x m` matrix (`predict`,
  `normalized_innovations`; `linearized`, `aggregate`, `restrict`, `keep_obs` make a new problem through `__init__`; `restrict`
  refuses a model); `Posterior` what depends on the solve, built once, kept.
- **The posterior labels; the method computes.** A method's solution answers
  `posterior.Solution` with unlabeled arrays in the problem's order;
  `Posterior` labels them and writes the rest (averaging kernel, innovation
  covariance, Desroziers, leverage, scalars) from them.
- **A sampled answer's mean and intervals are its draws'**: a solution that keeps draws (`kept()`: `"bounded"` with a
  bound, `"gauss_newton"` with a model) gives `mean` as their mean beside the mode `estimate`, and every interval
  (`uncertainty`'s and `trials`' `lower`, `upper`: `Posterior._interval`) their quantiles; any other's is `estimate +- z sd`.
- **Covariance models** are frozen dataclasses checked in `__init__`. The 0.1
  builders' covariances are pinned bit for bit in `tests/test_covariance.py`:
  keep the order of the products (`(std_i * C_ij) * std_j`).
- **`rtol=` conditions each matrix a kernel builds** (`_Kernel._conditioned`:
  the whole correlation, each `within=` group, a Kronecker factor on its own
  coordinates): eigenvalues below `rtol * max` are raised to that floor and
  the matrix is rescaled to a unit diagonal, with a WARNING if that shrinks
  correlations past 1%. Without `rtol` no value changes. **Only a solve warns
  of a nearly singular matrix**, on the final mismatch (`_warn_if_ill_conditioned`,
  above condition number `1e10`, of the correlation: standard deviations cost
  no digits), since a kernel cannot tell a prior from a mismatch or see a sum.
  `_solve_psd`'s `LDL^T` stays the last fallback.
- An aggregation has one row per group that holds a label; `Problem` and
  `Posterior` pickle with plain `pickle` (a posterior never stores an output).
- **Logging, not printing.** A warning goes through `_errors.warn(logger, msg,
  *args)`, which logs it and issues a `FipsWarning` at the user's line (never
  `logger.warning` alone). Tests check its log line with `caplog`. A report is
  returned (`summary` is a DataFrame); a plot returns its figure and axes.

## Adding a method

A method is a module `methods/<name>.py`: its options, its solution, and a
function `(problem, options) -> Posterior`. The contract and the tests that hold
it (the oracle, the docs tables, the pinned signatures): CONTRIBUTING.md,
"Adding a method". **A method's default options on a linear, unbounded problem
give the analytic posterior.**

## Dev commands

`just` lists the recipes, which CI runs; before a pull request, the checks in
CONTRIBUTING.md, "Development Workflow". `just test` skips `slow`, `reference`, and so does a bare `pytest` (`addopts`; a `-m` of its own replaces it):

- `just test-slow`: the long statistical checks, among them
  `tests/test_outside_sampler.py` (the sampled methods against emcee). CI runs
  them (`slow-tests.yml`) on a pull request that touches `src/fips/` (but the plotting module), `tests/` (but `tests/reference/`), `pyproject.toml`, the `justfile` or `uv.lock`.
- `just test-reference`: `tests/reference/`, never in CI; hours of solves, so
  submit `tests/reference/run.sbatch` as a job.

## Conventions

- Python 3.11+; ruff over the whole repo, tests and notebooks included; NumPy
  docstrings. pyrefly with no baseline: fix a type where it comes from, not with
  `cast` or `Any`; where pandas-stubs or SciPy are wrong,
  `# pyrefly: ignore[<code>]` on the line above, after a comment saying why.
- `docs/reference/` groups the API by topic; each class and each documented
  member gets a page (`docs/_ext/api_pages.py`), so a new public attribute needs
  a docstring. Examples run when the docs build: synthetic, seeded data only.

## Dependencies

fips owns the labeled solve and delegates factorizations and storage to SciPy.
pylops is read, not installed or copied (LGPL). GSTools only in an extra,
if `covariance/kernels.py` outgrows its kernels. fips writes the samplers its
methods need (HMC: exact for the bounded posterior, split at a Gaussian about the mode for a model) on NumPy and SciPy. The other inverse-problem libraries (pyOE, hippylib, pyemu, the
Yadav and Michalak code) are test oracles, not dependencies. emcee, in the `dev` group only, is the outside sampler `tests/test_outside_sampler.py` holds the sampled methods to. xarray is the `xarray` extra, imported only inside `Vector.to_xarray`. ArviZ (1.x, Python 3.12+) is the `arviz` extra, imported only by
`Posterior.to_inference_data`; fips computes its checks itself, and the tests hold them to `arviz-stats`. A new runtime
dependency needs a reason, proposed first.

## Gotchas

- **Never run `python` from inside `src/fips`**: `operator.py` there shadows
  the standard library's `operator`.
- **A draw is `form._root @ w`.** `LinearOperator._root` (cached, left out of
  `__getstate__`) is built by `_make_root`: the Cholesky factor of the dense
  matrix, or its `eigh` root when it is only semi-definite (one INFO line); a
  diagonal, sparse (one factor per connected group), block diagonal and
  Kronecker form (`n x N`, on the whole grid, then its rows) override it so a
  draw never forms `n x n`. A new form with a cheap root overrides `_make_root`,
  which returns the root and whether it is singular (`_root_singular`); `sqrt` is
  that root when it is square and not singular, and refuses a singular one. Each
  form `sqrt` can return has `_whiten`, the solve with it (`"ensemble"` whitens so).
  `Covariance(...)` builds the root (its positive semidefinite check), so its
  INFO line comes when the covariance is built, not at the first draw.
- **Docs:** an `.. ipython::` block runs only the first line of a multi-line
  statement that is its 10th (or 100th); napoleon reads a colon in an attribute
  docstring's first line as a type; give each `@overload` a one-liner (`# noqa: D418`);
  a `.. currentmodule::` goes after an `.. automodule::`.
- **Name no fips class in pyproject's `filterwarnings`**: pytest resolves those
  lines at startup, importing fips before pytest-cov measures, and coverage then
  misses every module-level line (`__init__.py` reads 0%). `tests/conftest.py`
  ignores `fips.FipsWarning` with a mark; `tests/test_pkg.py` checks the lines.
- **SciPy is not annotated**: pyrefly takes a `LinearOperator` default's private
  return class as the type an override must return. `linalg/forms.py` marks
  those lines; call `form._transpose()` rather than `form.T` to keep a fips form.
- **One `pd.Grouper(freq=...)` key numbers its bins in time order, empty bins
  included**: `aggregate._key_labels` reads each label's bin from
  `size().index`; do the same wherever one frequency key is grouped.
- **The analytic method has two forms and chooses by size, with no option.**
  With fewer state elements than observations (and an `S_z` that is dense,
  diagonal, sparse, block diagonal or Kronecker, applied through its
  factors), it takes the information form (`Information`): `S_0 = R R^T` by
  the form's own `sqrt` (through the factors for a Kronecker `S_0`), and it
  factors the `n x n` matrix `R^T H^T S_z^-1 H R`; the only `m x m` it reads
  is `S_z`'s own kept factorization (see the next item). Otherwise, or when `S_0` has no Cholesky factor, the whitened form. Both give the same
  posterior; the oracle and `tests/test_whitened.py` run every case in both
  (the `analytic_form` fixture replaces `_choose`).
- **A solve factors by Cholesky at its gamma; the first `with_gamma`
  eigendecomposes** (`_decompose`). Both forms need `(A + I/gamma)^-1` for
  their matrix `A` (`M` or `N`). `fips.solve` takes it from a Cholesky
  (eigenvalues None, weights 1, DOFS computed with it), after checking that
  `A` is positive semidefinite to roundoff with a second Cholesky of `A + tau I`
  (`_cholesky_inverse`); an `A` that fails is eigendecomposed, so `_clip`
  warns for the same priors as before. The first `with_gamma` eigendecomposes
  (`_eigh`: `evd`, redone with `evr` on `MemoryError`) and keeps it outside
  the frozen fields (not pickled). Every output of the Cholesky must equal the
  eigendecomposition's at the same gamma: `tests/test_whitened.py` holds them at 1e-10.
  Only a whitened solve with more than `_LARGE_M` observations and more
  than twice `n` logs a warning, saying why the information form was not used.
- **The whitened form whitens with the Cholesky factor of `S_z`**, so `S_z`
  must be positive-definite; it never factors `H S_0 H^T + S_z`. Other
  covariance solves go through `LinearOperator.solve` or `_solve_psd`
  (Cholesky, then `LDL^T` with a warning), never `scipy.linalg.solve` directly;
  a sparse form solves with SuperLU. A dense form keeps one Cholesky factor (`_upper_factor`, the transpose of its `Covariance`'s
  `_root`) that its `solve`, `logdet`, condition number and `_solver()` read, a sparse one its symmetric LU (`_lu`, read by `solve`,
  `_solver()` and `logdet`; both left out of a pickle), and Kronecker keeps its factors: a solve with `S_z` factors nothing again. `fips.solve` warns of an ill-conditioned `S_z` once, before the method runs.
- **A constructor refuses a labeled object.** `Operator(op, rows, cols)`,
  `Covariance(cov, space)` and `Vector(v, space)` refuse a pandas object, an
  `Operator` or a `Vector`, whose labels they would ignore: use `from_frame`,
  `align`, or `.data` / `.values`. The `fips.linalg` forms refuse a pandas
  object and complex data (`forms._refuse_labeled_or_complex`).
- Check an optional pandas index with `is None`: its truth value raises.
- **The bounded method needs `S_hat` only at some columns** (`_Columns`, from
  `analytic._cov_times`, kept; one cache for every `with_data`): the active set's
  and those the sampler's paths (or the rectified draws' active sets) reach. They are computed in fixed blocks of 64
  neighbors, since a product's last bits depend on its shape: a chain is then
  the same after a pickle. The draws are made at the first `variances`/`cov`
  and kept outside the frozen fields (not pickled). A draw costs one `O(n)`
  reflection per bound its path reaches, about as many as there are elements
  near a bound, so `trials` of a bounded posterior runs a sampler per trial.
- **A Gauss-Newton posterior holds the user's problem, with the model** (`modeled_obs`, `chi2`, the
  misfits: the model's at the mode; `with_data` solves again from the last linearization), and the
  Gaussian at the mode, the analytic solution linearized at the last iterate (gain, DOFS, the `H` of `A`
  and `innovation_cov`: `Posterior._linear`). `variances`, `cov(W)`, `sample`: draws (`_Sampler`, HMC split
  at that Gaussian only where it is the posterior, else at it solved at `0.03 * gamma`), kept as `"bounded"`'s;
  where the kept chains disagree (any element's split R-hat above 1.05), `kept()` refits that Gaussian from them
  (`_Sampler.refit`: `S' + U U^T`, `U = S' B`, Woodbury, so no `S'^-1`), retunes and draws again (`_redraw`).
  A `with_data` solution draws from its `parent`'s sampler (`_warm`; full path where `bends` or its chains differ). `cov(W)` checks the chains on `W x`
  (`_draws._warn_if_aggregates_unmixed`: any row's split R-hat above 1.1 warns); `uncertainty(W)` and `trials` read it first. Iterates and draws are `x_0 + S_0 y`:
  no `S_0^-1`. A draw is a few `F`, `J^T v` (`ForwardModel._gradient`), `S' v`. A step that raises the
  cost is halved. A transform's `_curvature` (diagonal; None for other models) adds Newton's step (CG
  preconditioned by `S_hat`), the lower cost taken; only a whole Gauss-Newton step (and Newton's) stops.
  `starts` (default 4) runs `_iterate` again from prior draws (`_starts`, quietly: `_errors._quietly`) and
  keeps the prior mean's solution unless another ends at a lower mode over one posterior sd away.
- **`hierarchical`'s fast path reads every step from one eigendecomposition** (`_Factors._evidence_terms`,
  `_draws_at`): at a prior-std factor `s` and a mismatch-covariance factor `c` the problem is the unscaled
  one at `gamma = s^2 / c`, with chi2 over `s^2` and `m ln c` in the evidence (the information form's chi2
  is `gamma q - gamma sum w b^2`, `q = d^T S_z^-1 d`). Its draws take each draw's normals in turn, as
  `sample(1)` would, so one seed gives the fast and the general path the same chain and draws
  (`tests/test_hierarchical.py`). The chains and the state's draws have their own streams (`spawn(2)`; the
  chains' stream spawns one per chain), the chains
  run one after another and draw the state in their order, and `_accept` takes one uniform a step, so the
  chains do not depend on how the state is drawn.

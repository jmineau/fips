.. _building-a-problem:

Building a problem
==================

A problem is five things: the prior and its covariance, the observations and
their covariance, and the forward operator that maps a state to the
observations it would produce (and, if needed, an offset). fips holds each of
them with its labels, and matches them by label, never by position. This
page builds each piece, then the :class:`~fips.Problem`.

.. contents:: On this page
   :local:
   :depth: 1


Spaces and vectors
------------------

**Every number in fips has a label.** A :class:`~fips.Space` is the labels of
a state, of the observations, or of one axis of a matrix: an ordered set of
named **blocks**, each labeled by its own pandas index. A state can have a
``field`` block labeled by ``(time, x, y)`` and a ``bias`` block labeled by
``site``; the observations a ``station`` block and a ``satellite`` block.

A :class:`~fips.Vector` is values on a space: a prior, the observations, an
estimate. Build one from a Series (one block) or from several (one per block):

.. ipython:: python

   import numpy as np
   import pandas as pd
   import fips

   cells = pd.Index([1, 2, 3], name="cell")
   sites = pd.Index(["north", "south"], name="site")
   prior = fips.Vector.from_blocks(
       {"field": pd.Series([1.0, 2.0, 0.5], index=cells), "bias": pd.Series(0.0, index=sites)},
       name="prior",
   )
   prior.to_series()
   prior["field"].to_series()

.. ipython:: python
   :suppress:

   pd.set_option("display.max_columns", None)  # show every column of a summary table
   pd.set_option("display.width", 110)

The blocks together are one :class:`pandas.MultiIndex` whose first level is
``block`` (``prior.space.index``). A level that one block has and another
lacks is NaN on the other's rows. :class:`~fips.Space` adds and removes those
levels, so a block comes back labeled as it was given: ``prior["field"]`` has
its integer cells. ``prior.space.select("field")`` gives a block's labels, and
:meth:`~fips.Vector.to_xarray` a DataArray on one block's levels (a Dataset
for several).

**Labels are kept as given.** fips does not convert strings to numbers or
round floats. Duplicate, missing (NaN) and unnamed labels raise a
:class:`ValueError` that names them. To match labels that agree only after
rounding, round them yourself with :meth:`~fips.Vector.round_labels` (also on
a :class:`~fips.Space` and an :class:`~fips.Operator`).

**Arithmetic is by label.** ``v + w``, ``v - w``, ``v * w`` and ``v / w`` put
``w`` in the order of ``v``'s labels first; a label on one side only raises,
naming it. A number or a 1D array combines by position. ``np.exp(v)`` and
``np.maximum(v, w)`` return vectors. A reduction such as ``np.sum(v)`` is not
defined: use ``v.values``.

**A vector is read-only**: a new value is a new vector.
:meth:`~fips.Vector.align` puts a vector in the order of a space with the same
labels, and :meth:`~fips.Vector.combine_first` fills the labels one vector
lacks from another (an estimate of part of the state, completed by the prior).


Operators
---------

**An** :class:`~fips.Operator` **is a matrix with a space on each axis**: the
forward operator (observations by state), an aggregation, a gain. The matrix
is kept in the cheapest exact form (a dense array, a SciPy sparse matrix, a
diagonal, Kronecker factors; :doc:`/reference/linalg`), with the labels beside
it. There are three ways to build one:

- ``Operator(matrix, rows, cols)`` labels a matrix you have, by position: its
  rows are the labels of the space ``rows`` in order, its columns those of
  ``cols``. A SciPy sparse matrix stays sparse.
- :meth:`Operator.from_frame <fips.Operator.from_frame>` reads a labeled
  DataFrame, dense or with pandas-sparse columns.
- :meth:`Operator.from_blocks <fips.Operator.from_blocks>` assembles one from
  blocks, each keyed by its row block and its column block: a DataFrame, or a
  tuple ``(matrix, row_labels, col_labels)``. Given the spaces (``rows=``,
  ``cols=``), it places each block by its labels. A label a block has no entry
  for is zero, as is a pair of blocks left out; a label the space lacks raises.

.. ipython:: python

   obs_id = pd.Index(["o1", "o2", "o3"], name="obs_id")
   obs = fips.Vector.from_series(pd.Series([2.0, 3.5, 1.0], index=obs_id), block="obs")
   H = fips.Operator.from_blocks(
       {
           ("obs", "field"): pd.DataFrame(np.eye(3), index=obs_id, columns=cells),
           ("obs", "bias"): pd.DataFrame([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], index=obs_id, columns=sites),
       },
       rows=obs.space,
       cols=prior.space,
   )
   H.to_frame()
   (H @ prior).to_series()

``H @ vector`` is a vector and ``H @ other`` an operator; ``+`` and ``-`` add
operators. Each first matches the labels the two sides meet on, in any order,
and a label on one side only raises. ``H["obs", "field"]`` is one block,
``H.T`` the transpose, and :meth:`~fips.Operator.to_frame` the dense
DataFrame.

**Sparse matrices stay sparse.** A forward operator is often mostly
zeros, such as one from a transport model. An operator built from a :mod:`scipy.sparse` matrix (or a
DataFrame with pandas-sparse columns) keeps it sparse, and so do products and
sums that stay mostly zeros. A product turns dense once more than a quarter of
its entries are filled, or when either side is dense. The forward operator and
both covariances can each be dense or sparse:

.. ipython:: python

   import scipy.sparse as sp

   J = sp.random(3, 3, density=0.4, random_state=0, format="csr")
   sparse_H = fips.Operator(J, obs.space, fips.Space({"field": cells}))
   sparse_H.data


.. _covariance-models:

Covariances and covariance models
---------------------------------

**A** :class:`~fips.Covariance` **is a symmetric operator from a space to
itself**: the prior covariance :math:`S_0` or the observation covariance
:math:`S_z`. It adds what a covariance needs, each done the way its form makes
cheap: :attr:`~fips.Covariance.variances`, :meth:`~fips.Covariance.solve`,
:meth:`~fips.Covariance.logdet`, :meth:`~fips.Covariance.quadratic_form` (of
its inverse), :meth:`~fips.Covariance.sqrt` and :meth:`~fips.Covariance.sample`.

There are two ways to write one: give the matrix, or write a **covariance
model**, a correlation model times standard deviations, and let the problem
put it on its labels. Most problems use models.

**Independent errors** are a diagonal, kept as its variances.
:meth:`Covariance.diagonal <fips.Covariance.diagonal>` takes one variance for
every element, an array (one each) or a vector. Independent parts go side by
side with :meth:`Covariance.block_diag <fips.Covariance.block_diag>`, each
keeping its form:

.. ipython:: python

   S_0 = fips.Covariance.block_diag(
       fips.Covariance.diagonal(0.25, fips.Space({"field": cells})),
       fips.Covariance.diagonal(0.01, fips.Space({"bias": sites})),
   )
   S_0.variances.to_series()
   S_0.data

**A correlation model** says how correlated two labels are from their values
on some levels:

- :class:`~fips.Exponential`, :class:`~fips.Gaussian` and :class:`~fips.Matern`
  decay with the distance along their levels. A datetime level takes a time
  scale (``Exponential("time", "30D")``). Numeric levels are measured in a
  straight line. Latitude and longitude are measured on the Earth:
  ``metric="haversine"`` is the great-circle distance in km, and
  ``metric="chordal"`` the distance through the Earth, which a Gaussian or a
  Matérn needs to stay positive definite. Levels named ``lat`` and ``lon`` (or
  ``latitude`` and ``longitude``) are read by name, in either order; with other
  names the first is latitude, and a value outside -90 to 90 there is an error:
  ``Exponential(["lat", "lon"], 10.0, metric="haversine")``.
- :class:`~fips.Constant` is 1 everywhere; :class:`~fips.Independent` is the
  identity (1 for a label with itself, 0 otherwise).
- :class:`~fips.Kronecker` multiplies models on separate levels and is kept as
  its factors.

``model.with_std(std)`` is the covariance model. ``std`` is a number or a
pandas Series on the block's labels (matched by label); a plain array is
refused, since it has no labels. A :class:`~fips.Problem` builds a covariance
model on the prior's or the observations' space itself, and ``build(space)``
does it by hand. With a :class:`~fips.Vector` of standard deviations the space
is known, and the result is a :class:`~fips.Covariance` at once. Covariance
models add (``a + b``), and :meth:`~fips.Covariance.block_diag` takes them by
block name.

``within=`` keeps a model inside groups of labels and makes it zero between
them, as a sparse matrix. ``within=["site", "obs_time.date"]`` correlates the
observations of one site on one day only (``"obs_time.date"`` is the date of
the ``obs_time`` level), and ``within="time.hour"`` the same hour of day only.
Here, an independent instrument error plus an error correlated over 2 hours
within a site's day:

.. ipython:: python

   hours = pd.date_range("2024-01-01 21:00", periods=4, freq="h")
   labels = pd.MultiIndex.from_product([["A", "B"], hours], names=["site", "obs_time"])
   obs_cov = fips.Independent().with_std(0.1) + fips.Exponential(
       "obs_time", "2h", within=["site", "obs_time.date"]
   ).with_std(0.5)
   obs_cov
   obs_cov.build(fips.Space({"obs": labels})).dense().round(3)

A :class:`~fips.Kronecker` model never forms the :math:`n \times n` matrix:
its covariance holds a :class:`~fips.linalg.KroneckerOperator`. Each factor is
evaluated once, on the unique values of its levels, and the labels can be any
subset of the product, in any order:

.. ipython:: python

   state = pd.MultiIndex.from_product(
       [pd.date_range("2024-01-01", periods=4, freq="7D"), [0.5, 1.5], [0.5, 1.5]],
       names=["time", "x", "y"],
   )
   prior_cov = fips.Kronecker(
       fips.Exponential("time", "14D"),
       fips.Exponential(["x", "y"], 1.0),
   ).with_std(0.5)
   S = prior_cov.build(fips.Space({"field": state}))
   [factor.shape for factor in S.data.factors]

A new kind of correlation is a subclass of
:class:`~fips.covariance.CorrelationModel`: a frozen dataclass with its
``levels`` and a ``correlation(coords)`` method.

**A matrix you give is checked once**, when the covariance is built
(``fips.Covariance(array, space)``, :meth:`~fips.Operator.from_frame`,
:meth:`~fips.Operator.from_blocks`, :meth:`Covariance.diagonal
<fips.Covariance.diagonal>`). It must be symmetric, to 1e-10 of its largest
entry, and positive semidefinite, with no eigenvalue below zero by more than
roundoff (``n * eps`` times the largest). One that fails raises and names its
smallest eigenvalue: a covariance estimated or tapered by hand often does. The
check builds the square root that :meth:`~fips.Covariance.sample` draws with,
and keeps it. A covariance one of fips's models builds is positive
semidefinite by construction and is not checked; the matrix a new model's
``correlation`` returns is checked the same way, when the covariance is built.


The problem
-----------

**A** :class:`~fips.Problem` **is the question**: the prior and its
covariance, the observations and theirs, the forward operator, and an
optional offset. It checks the labels once, when it is built. The forward
operator's rows and the observation covariance must have exactly the labels
of the observations, and its columns and the prior covariance exactly those
of the prior, in any order. A block or a label on one side only raises a
:class:`ValueError` naming it; nothing is filled with zeros or rounded unless
you ask. A prior, observation or offset value that is NaN or infinite raises
too, naming its labels (a :class:`~fips.Vector` itself accepts infinity, which
the bounds of ``"bounded"`` use for "no bound"). Each input is then held in
the order of the prior's and the observations' spaces, in its own form.

The **offset** :math:`c` is the part of the observations the state does not
explain (a background): a vector on the observations' space, or one number.
:meth:`~fips.Problem.predict` is :math:`H x + c` for any state, such as the
prior or a truth:

.. ipython:: python

   problem = fips.Problem(
       prior=prior,
       prior_cov=S_0,
       obs=obs,
       obs_cov=fips.Independent().with_std(0.2),
       forward=H,
       offset=0.5,
   )
   problem.predict(problem.prior).to_series()

A problem does not change. Solving it leaves it as it was, and each of the
methods below returns a new problem.

**Aggregated observations.** :meth:`Problem.aggregate
<fips.Problem.aggregate>` gives the problem of aggregated observations: the
observations, the forward operator, the observation covariance and the offset
each go through one aggregation :math:`W` (:math:`W z`, :math:`W H`,
:math:`W S_z W^T`, :math:`W c`). :func:`fips.aggregate.mean` and
:func:`fips.aggregate.sum` build :math:`W` from the labels, grouped by levels,
time bins, a whole block or a mapping. Here, hourly observations at two sites become daily
means:

.. ipython:: python

   rng = np.random.default_rng(0)
   hours = pd.date_range("2024-01-01", periods=48, freq="h")
   labels = pd.MultiIndex.from_product([["A", "B"], hours], names=["site", "obs_time"])
   readings = fips.Vector.from_series(pd.Series(rng.normal(2.0, 0.1, 96), index=labels), block="obs")
   field = fips.Vector.from_series(pd.Series(1.0, index=pd.Index(["c0", "c1", "c2"], name="cell")), block="field")
   hourly = fips.Problem(
       prior=field,
       prior_cov=fips.Independent().with_std(0.5),
       obs=readings,
       obs_cov=fips.Independent().with_std(0.05),
       forward=fips.Operator(rng.uniform(0, 0.1, (96, 3)), readings.space, field.space),
   )
   daily = hourly.aggregate(
       fips.aggregate.mean(readings.space, by=["site", pd.Grouper(level="obs_time", freq="1D")])
   )
   daily.obs.to_series()

**A bias**, an unknown the data should decide (a background that drifts, a
calibration error), is a block of the state instead: an offset is known.
:func:`fips.bias_block` gives one bias per group of observations, zeros as
their prior, and the forward block that adds each bias to its observations. Their prior covariance is any model
on their labels; here a site's days are correlated:

.. ipython:: python

   days = pd.interval_range(hours[0], periods=2, freq="1D", closed="left", name="obs_time")
   biases, H_biases = fips.bias_block(readings.space, by=[days, "site"])
   with_biases = fips.Problem(
       prior=fips.Vector.from_blocks({"field": field, "bias": biases}),
       prior_cov=fips.Covariance.block_diag(
           field=fips.Independent().with_std(0.5),
           bias=fips.Exponential("obs_time", "2D", within="site").with_std(0.1),
       ),
       obs=readings,
       obs_cov=fips.Independent().with_std(0.05),
       forward=fips.Operator.from_blocks(
           {("obs", "field"): hourly.forward, ("obs", "bias"): H_biases["obs", "bias"]}
       ),
   )
   fips.solve(with_biases).estimate["bias"].to_series().round(3)

**Part of the state held at its prior.** :meth:`Problem.restrict
<fips.Problem.restrict>` solves for part of the state (leaving out elements no
observation sees well) and holds the rest at its prior: their contribution
:math:`H x_0` moves into the offset. :meth:`~fips.Vector.combine_first` puts
the estimate back on the whole state:

.. ipython:: python

   small = hourly.restrict(fips.Space({"field": pd.Index(["c0", "c1"], name="cell")}))
   fips.solve(small).estimate.combine_first(hourly.prior).to_series().round(3)

**Looking at each observation before the solve.** An observation that the
prior, both covariances and the other observations cannot explain can pull a
solve away from the rest. :meth:`Problem.normalized_innovations
<fips.Problem.normalized_innovations>` divides each observation's departure
from the prior, :math:`z - H x_0 - c`, by the spread it is expected to have,
:math:`\sqrt{(H S_0 H^T + S_z)_{ii}}`, and gives a value on the observations.
Only that diagonal is computed, a block of rows at a time through each
covariance's own product, so no :math:`m \times m` matrix is formed and nothing
is solved (with a forward model, it is taken at the prior). Here one
observation of a synthetic problem is moved by several of its own standard
deviations, and the check finds it:

.. ipython:: python

   _, simulated = hourly.simulate(rng=1)
   values = simulated.to_series("obs")
   values.iloc[10] += 0.4
   spiked = fips.Problem(
       prior=hourly.prior,
       prior_cov=hourly.prior_cov,
       obs=fips.Vector.from_series(values, block="obs"),
       obs_cov=hourly.obs_cov,
       forward=hourly.forward,
   )
   d = spiked.normalized_innovations().to_series()
   d.abs().nlargest(3).round(1)

fips returns the numbers and sets no threshold: a large value says that the
observation, the prior and the two covariances disagree, not which of them is
wrong, and a prior covariance that is too small makes every value large.
Which observations to leave out is your choice. :meth:`Problem.keep_obs
<fips.Problem.keep_obs>` is the mirror of :meth:`~fips.Problem.restrict` for
the observations: given a :class:`~fips.Space` with some of their labels, it
cuts the observations, the forward operator's rows, the offset and the
observation covariance to them (the marginal covariance of the kept
observations, in the same form where it can be), and leaves the prior alone:

.. ipython:: python

   keep = fips.Space.from_index(d[d.abs() < 4].index)
   screened = spiked.keep_obs(keep)
   len(spiked.obs), len(screened.obs)
   fips.solve(screened).estimate.to_series().round(3)

**A screened problem reads low on** ``reduced_chi2``. Choosing observations by
how well the prior predicts them removes the large departures, so what is
left is no longer a random sample of the errors: the screened problem's
:attr:`~fips.Posterior.reduced_chi2` and chi-squared tests come out lower than
the errors deserve, and their p-values are not those of a fresh sample. Read
them as a description of the observations kept, not as a test of the
covariances.

**A forward model that is not linear** goes in the same place: ``forward=``
takes a :class:`~fips.ForwardModel` as well as an operator
(:doc:`nonlinear`).


Time labels
-----------

Time bins use the clock of the labels, not a separate calendar. UTC-labeled
observations are cut at 00:00 UTC, which is late afternoon or evening in the
Americas (17:00 in Mountain Standard Time): one local afternoon becomes two
daily means, and a correlation ``within="obs_time.date"`` is cut in the middle
of it. Convert the labels to the clock you mean before building the problem if
you want local days: for UTC labels stored without a time zone,
``times.tz_localize("UTC").tz_convert("America/Denver")``. (``tz_localize``
alone declares the labels to be local and moves every observation by seven
hours.)

A pandas Grouper takes its bins and their labels from pandas. A daily grouper
labels a bin by its start, while ``freq="ME"`` and ``freq="W"`` label by the
end (``2024-01-31``, ``2024-02-04``); check the labels a frequency produces
before relying on them in a ``within=`` model. The blocks are binned together,
from the first label of any of them, so every block shares its bins; a bin of
several days then moves if the first observation does (when you drop it with
``keep_obs``, say). Give ``origin=`` for bins that must not move:
``pd.Grouper(level="obs_time", freq="7D", origin="2024-01-01")``.

Labels must also agree on time zone to match: a time-zone-aware label never
equals a naive one when a covariance space is matched to a state. Use one
convention for all the blocks of a problem: a :class:`~fips.Space` refuses blocks
whose shared level has different time zones (UTC in one, ``America/Denver`` in
another, or naive in one), and the error says which, so convert one
(``tz_convert("UTC")``). Different resolutions (``datetime64[ns]`` and
``datetime64[us]``) are fine.

.. _flux-inversion:

Example: a flux inversion
-------------------------

fips knows no science domain. An atmospheric flux inversion is a
:class:`~fips.Problem` whose state has a ``flux`` block and whose observations
have a ``concentration`` block (any names will do), solved like any other:

.. code-block:: python

   import fips

   problem = fips.Problem(
       prior=fips.Vector.from_series(prior_fluxes, block="flux"),
       prior_cov=prior_cov,  # a Covariance or a covariance model
       obs=fips.Vector.from_series(concentrations, block="concentration"),
       obs_cov=obs_cov,  # a Covariance or a covariance model
       forward=jacobian,  # an Operator: the transport Jacobian
       offset=background,  # a Vector on the observations, or a number
   )
   post = fips.solve(problem)

   post.estimate["flux"].to_xarray()  # posterior fluxes on (time, lat, lon)
   post.cov()["flux", "flux"]  # their posterior covariance
   post.modeled_obs["concentration"]  # H x̂ + c
   problem.predict(problem.prior)  # H x₀ + c
   post.summary  # DOFS, chi-squared, R², RMSE, ... as one row

A transport model's Jacobian often has columns only for the cells its
footprints touched, while a problem needs the forward operator on exactly the
prior's labels. :meth:`Operator.from_blocks <fips.Operator.from_blocks>`
places it on the whole state by its labels, and keeps it sparse. For a STILT
Jacobian, PYSTILT's guide `Many footprints: the Jacobian
<https://jmineau.github.io/PYSTILT/stable/guides/aggregation.html#many-footprints-the-jacobian>`_
says how to build it and how its rows and columns are labeled.

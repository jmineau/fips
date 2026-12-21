.. _common-errors:

Common errors
=============

fips checks each input when it is built and raises at once, with a message
that names what it found: the labels on one side only, the entry that breaks
symmetry, the option it does not know. This page groups the errors you are
most likely to meet, with what each means and what to do next. The messages
below are made by the code as it is now. Warnings, which do not stop a solve,
are in :ref:`warnings`.

.. contents:: On this page
   :local:
   :depth: 1

The examples use the pieces of a toy problem: three state elements, two
observations, and a forward operator between them.

.. ipython:: python
   :suppress:

   %xmode Minimal

.. ipython:: python

   import numpy as np
   import pandas as pd
   import fips

   toy_prior = fips.Vector.from_series(pd.Series(1.0, index=pd.Index(["a", "b", "c"], name="element")), block="state")
   toy_obs = fips.Vector.from_series(pd.Series([2.0, 3.0], index=pd.Index(["o1", "o2"], name="obs_id")), block="obs")
   toy_H = fips.Operator(np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 2.0]]), toy_obs.space, toy_prior.space)


Labels on one side only
-----------------------

**"... do not have the same labels" is the error you will meet most.** A
:class:`~fips.Problem` matches every input by label: the forward operator's
rows and columns, each covariance and the offset must have exactly the labels
of the observations or of the prior, in any order. One that does not raises,
listing what is on each side only:

.. ipython:: python
   :okexcept:

   other = fips.Space({"state": pd.Index(["a", "b", "d"], name="element")})
   fips.Problem(
       prior=toy_prior,
       prior_cov=fips.Independent().with_std(0.5),
       obs=toy_obs,
       obs_cov=fips.Independent().with_std(0.1),
       forward=fips.Operator(np.ones((2, 3)), toy_obs.space, other),
   )

What the message lists says where to look:

- **Blocks on one side only**: a block named one way here and another there
  (``"flux"`` and ``"fluxes"``).
- **A block with other levels** ("has levels [...] here and [...]"): a level
  named differently; rename it with ``index.rename`` or ``index.set_names``.
- **Labels that look alike but differ**: floats that differ in their last
  digits (round both sides with :meth:`~fips.Vector.round_labels`), a time
  zone on one side only (the time labels section of :doc:`problem`), or
  strings against numbers. fips converts and rounds nothing.
- **Labels missing from a forward operator**: a Jacobian with columns only
  for the elements it touches. :meth:`Operator.from_blocks
  <fips.Operator.from_blocks>`, given the spaces, places it on the whole state
  and fills the rest with zeros.


Labels a block cannot have
--------------------------

Duplicate, missing (NaN) and unnamed labels raise when a
:class:`~fips.Vector` or a :class:`~fips.Space` is built, since a label must
say which element it is:

.. ipython:: python
   :okexcept:

   fips.Vector.from_series(pd.Series(1.0, index=pd.Index(["o1", "o1"], name="obs_id")), block="obs")

Combine repeated labels first (``series.groupby(level=...).mean()``), drop or
fill missing ones, and name every level.


Values that are NaN or infinite
-------------------------------

A prior, observation or offset value that is NaN or infinite raises when the
problem is built, naming its labels. Leave those observations out before
building it (``series.dropna()``), and build the forward operator and the
observation covariance on the labels that are left.


A matrix that is not a covariance
---------------------------------

A covariance given as a matrix is checked once, when it is built: it must be
symmetric, to 1e-10 of its largest entry, and positive semidefinite, to
roundoff. The message names the entries that differ, or the smallest
eigenvalue:

.. ipython:: python
   :okexcept:

   fips.Covariance(np.array([[1.0, 2.0], [2.0, 1.0]]), toy_obs.space)

A covariance estimated or tapered by hand often fails the second check. Build
it from a covariance model (:ref:`covariance-models`), whose covariances are
positive semidefinite by construction, or set its negative eigenvalues to
zero.

**Zero variances.** A prior covariance that is zero everywhere raises when the
problem is built: it says the state is known exactly, so there is nothing to
solve (:meth:`~fips.Problem.predict` gives the observations of a known
state). Some zero prior variances are fine. The observation covariance must
be positive definite for the solve: an observation with zero variance raises
a :class:`numpy.linalg.LinAlgError`. Give an observation you trust fully a
small variance instead.


A pandas object where an array goes, or the reverse
---------------------------------------------------

``Vector(values, space)``, ``Operator(matrix, rows, cols)`` and
``Covariance(matrix, space)`` take arrays in the order of their spaces, and
refuse a pandas object, a :class:`~fips.Vector` or an :class:`~fips.Operator`,
whose labels they would ignore, with a :class:`TypeError`. ``with_std``
refuses a plain array, which has no labels. Each message names the call that
reads the labels:

.. ipython:: python
   :okexcept:

   fips.Vector(pd.Series([2.0, 3.0], index=pd.Index(["o1", "o2"], name="obs_id")), toy_obs.space)


An unknown method or option
---------------------------

:func:`fips.solve` checks the method and its options against those it knows,
and the message lists them:

.. ipython:: python
   :okexcept:

   toy = fips.Problem(prior=toy_prior, prior_cov=fips.Independent().with_std(0.5), obs=toy_obs, obs_cov=fips.Independent().with_std(0.1), forward=toy_H)
   fips.solve(toy, gama=2.0)


An attribute the answer cannot give
-----------------------------------

A posterior attribute that its kind of answer cannot give raises
:class:`~fips.UnavailableError`, which says which method can. It is both an
:class:`AttributeError` and a :class:`TypeError`. The :ref:`attributes table
<posterior-members>` lists what each kind gives:

.. ipython:: python
   :okexcept:

   fips.solve(toy).at_bound


A solve that does not converge
------------------------------

An iterative method (``"gauss_newton"``, ``"variational"``, ``"bounded"``)
that stops at its limit before it converges raises
:class:`~fips.ConvergenceError`, a :class:`RuntimeError`. The message gives
the limit and, for ``"gauss_newton"`` and ``"variational"``, how far from
converged the last step was, the option that raises the limit, and what else
to check (``"bounded"``'s two limits are fixed, and its message gives them):

.. ipython:: python
   :okexcept:

   fips.solve(toy, "variational", max_cg_iterations=1)

.. ipython:: python
   :suppress:

   %xmode Context

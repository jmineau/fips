Terminology
===========

Each field that solves inverse problems has its own words and letters for the
same things. This page defines the words fips uses, once each, with the
symbol, the name in the code, and the other names you may know them by. The
rest of the documentation uses these words and no others.

.. _the-linear-model:

The model
---------

fips solves for a state :math:`x` from observations :math:`z`, where

.. math::

   z = F(x) + c + \varepsilon,

given a forward map :math:`F`, an offset :math:`c`, a prior :math:`x_0` with
its prior covariance :math:`S_0`, and the observation covariance :math:`S_z`
(the covariance of the observation error :math:`\varepsilon`). The prior and
the error are Gaussian. With :math:`n` state elements and :math:`m`
observations, the main case is a **linear** forward map, :math:`F(x) = H x`,
whose posterior is Gaussian and has a closed form:

.. math::

   \hat{x} = x_0 + K (z - H x_0 - c), \qquad
   \hat{S} = S_0 - K H S_0, \qquad
   K = S_0 H^T \left(H S_0 H^T + S_z / \gamma\right)^{-1}.

The estimate :math:`\hat{x}` is the point where the cost

.. math::

   (x - x_0)^T S_0^{-1} (x - x_0) + \gamma\, (z - F(x) - c)^T S_z^{-1} (z - F(x) - c)

is least. When :math:`F` is not linear, or the state is held to bounds, the
posterior is not Gaussian, and fips's other methods answer it
(:doc:`/user_guide/methods`).

The letters follow one convention: lowercase for vectors, uppercase for
matrices, a subscript :math:`0` for the prior, a subscript :math:`z` for the
observations, and a hat for the posterior.

.. _inverse-problem-terms:

The words
---------

.. list-table::
   :header-rows: 1
   :widths: 18 9 23 50

   * - Word
     - Symbol
     - In fips
     - What it is
   * - **state**
     - :math:`x`
     - the prior's labels (``problem.prior.space``)
     - The unknowns the problem solves for (fluxes, densities, slownesses),
       :math:`n` of them. Also called the control vector or the parameters.
   * - **observation**
     - :math:`z`
     - ``obs``
     - The measured data, :math:`m` of them. Also called the data or the
       measurement vector (Rodgers writes :math:`y`).
   * - **forward operator**
     - :math:`H`
     - ``forward`` (an :class:`~fips.Operator`)
     - The matrix that maps a state to the observations it would produce,
       :math:`m \times n`. Also called the Jacobian, the observation
       operator, the sensitivity matrix or, in atmospheric transport, the
       footprints. :meth:`Problem.predict <fips.Problem.predict>` gives
       :math:`H x + c` for any state.
   * - **forward model**
     - :math:`F`
     - ``forward`` (a :class:`~fips.ForwardModel`)
     - A forward map that is not linear, written with its Jacobian
       :math:`J(x) = \partial F / \partial x`, the forward operator of the
       problem linearized at :math:`x` (:meth:`Problem.linearized
       <fips.Problem.linearized>`). A forward operator is the forward model
       whose Jacobian is itself. :doc:`/user_guide/nonlinear`.
   * - **offset**
     - :math:`c`
     - ``offset``
     - The part of the observations the state does not explain, added to
       :math:`F(x)`: a background concentration, a known correction.
       Optional. It is known and fixed; an unknown term the data should
       decide is a bias, a block of the state (:func:`~fips.bias_block`).
   * - **prior**
     - :math:`x_0`
     - ``prior``
     - What is known of the state before the observations: an inventory, a
       climatology, a first guess. Also called the *a priori* or the
       background state.
   * - **prior covariance**
     - :math:`S_0`
     - ``prior_cov``
     - The covariance of the prior's error, :math:`n \times n`. Also called
       the prior error covariance (:math:`B` in data assimilation,
       :math:`S_a` in Rodgers, :math:`C_M` in Tarantola).
   * - **observation covariance**
     - :math:`S_z`
     - ``obs_cov``
     - The covariance of the observation error :math:`\varepsilon`, between
       the observations and what the forward map models, :math:`m \times m`:
       measurement error plus the errors of the model and of representing the
       state. Also called the model-data mismatch or the observation error
       covariance (:math:`R` in data assimilation, :math:`S_\epsilon` in
       Rodgers, :math:`C_D` in Tarantola).
   * - **innovation**
     - :math:`d`
     - ``post.innovation_cov`` (its covariance)
     - The observations less what the prior models, :math:`d = z - H x_0 -
       c`. Its covariance is :math:`H S_0 H^T + S_z / \gamma`,
       :math:`m \times m`.
   * - **posterior**
     - :math:`\hat{x}`, :math:`\hat{S}`
     - ``fips.solve(problem)``, a :class:`~fips.Posterior`
     - The answer: the distribution of the state given the observations.
       Also called the *a posteriori*, the analysis or the retrieval.
       ``post.modeled_obs`` is :math:`F(\hat{x}) + c`.
   * - **estimate**
     - :math:`\hat{x}`
     - ``post.estimate``
     - The posterior's point estimate: its **mean** for a Gaussian posterior,
       its **mode** (the most probable state, where the cost is least) for
       a method whose posterior is not Gaussian. The two differ when the
       posterior is skewed.
   * - **posterior covariance**
     - :math:`\hat{S}`
     - ``post.cov()``, ``post.variances``
     - The covariance of the state given the observations; its diagonal is
       ``post.variances``.
   * - **draws**
     -
     - ``post.sample(n)``
     - States drawn from the posterior, one column each: the way to answer a
       question a covariance cannot (the chance an aggregate is above a value,
       a non-linear function of the state). A *sampled* posterior keeps a set
       of draws from its solve (*kept draws*) and reads its mean, variances
       and intervals from them.
   * - **gain**
     - :math:`K`
     - ``post.kalman_gain``
     - The :math:`n \times m` matrix that weighs how much each observation
       moves the estimate (the Kalman gain, the contribution function).
   * - **averaging kernel**
     - :math:`A`
     - ``post.averaging_kernel()``
     - :math:`A = K H`, how the estimate responds to the true state: a
       diagonal near 1 is a state element the observations constrain, near 0
       one left at its prior.
   * - **DOFS**
     - :math:`\operatorname{tr}(A)`
     - ``post.dofs``
     - Degrees of freedom for signal: the number of independent pieces of
       information the observations give about the state.
       ``post.dofs_per_element`` is the diagonal of :math:`A`, each state
       element's share, which sums to DOFS.
   * - **information content**
     - :math:`-\tfrac{1}{2} \ln \lvert I - A \rvert`
     - ``post.information_content``
     - The Shannon information content, in nats (divide by :math:`\ln 2`
       for bits): how much the observations shrink the volume of the state's
       uncertainty, :math:`\tfrac{1}{2} \ln (\lvert S_0 \rvert /
       \lvert \hat{S} \rvert)`.
   * - **gamma**
     - :math:`\gamma`
     - ``gamma``, ``post.with_gamma(g)``
     - The regularization factor: the solve uses :math:`S_z / \gamma`, so a
       gamma above 1 trusts the observations more and below 1 the prior
       more. 1 by default.
   * - **hyperparameters**
     - :math:`s`
     - your own function's arguments
     - The numbers the covariances are built from: the prior's standard
       deviation and correlation length, the observation error's standard
       deviation. :doc:`/user_guide/hyperparameters` fits them;
       :doc:`/user_guide/hierarchical` carries their uncertainty.
   * - **evidence**
     - :math:`p(z)`
     - ``post.log_evidence``
     - The probability of the observations given the covariances, with the
       state integrated out. Also called the marginal likelihood. The
       hyperparameters that maximize it are the maximum-likelihood hyperparameters.

The posterior also has these statistics:

.. list-table::
   :header-rows: 1
   :widths: 27 23 50

   * - Statistic
     - In fips
     - What it is
   * - chi-squared
     - ``post.chi2``
     - The misfit of the estimate to the observations and to the prior, each
       weighed by its covariance: the cost above, at the estimate.
       ``post.reduced_chi2`` divides it by :math:`m`, and is near 1 when the
       covariances are right. ``post.data_misfit`` and ``post.state_misfit``
       are its two terms (the first on :math:`S_z` as given, without
       :math:`\gamma`), the two axes of an L-curve. ``post.chi2_tests()``
       turns it into a test with degrees of freedom and a p-value, beside
       the same test of the residual :math:`z - F(\hat{x}) - c`, the
       increment :math:`\hat{x} - x_0`, and the modeled increment
       :math:`H (\hat{x} - x_0)` (Rodgers' four tests).
   * - :math:`R^2`, RMSE
     - ``post.r2``, ``post.rmse``
     - The squared correlation of the observations less the offset,
       :math:`z - c`, with :math:`F(\hat{x})`, and the root mean square of
       the residual :math:`z - F(\hat{x}) - c`.
   * - uncertainty reduction
     - ``post.uncertainty_reduction``
     - :math:`1 - \sqrt{\operatorname{tr}(\hat{S})} / \sqrt{\operatorname{tr}(S_0)}`,
       with the prior the method used in place of :math:`S_0` (the prior
       with the bounds for ``"bounded"``, the prior members for
       ``"ensemble"``), so observations that tell nothing give 0.
   * - Desroziers diagnostic
     - ``post.desroziers(by=...)``
     - The observation error variances the residuals and the innovation
       diagnose, beside those the solve used.
   * - synthetic experiment (OSSE)
     - ``problem.simulate``, ``post.with_data``, ``post.recovery``,
       ``post.trials``
     - A test on data whose answer is known: a *world* makes a truth and its
       observations, the inversion solves them with its own assumptions, and
       the error of each aggregate is read as its bias, spread and coverage.
       Called an observing system simulation experiment (OSSE) in atmospheric
       science, a twin experiment in oceanography and a simulation study in
       statistics; :doc:`/user_guide/synthetic` is the guide.

.. _synthetic-terms:

The parts of a synthetic experiment
-----------------------------------

Every synthetic experiment has the same four parts, and fips uses the names
statistics gives them (:doc:`/user_guide/synthetic` is the guide):

.. list-table::
   :header-rows: 1
   :widths: 16 44 40

   * - Part
     - What it is
     - In fips
   * - **world**
     - What makes the data: a truth and the observations it gives. Also
       called the data-generating mechanism or the nature run.
     - A :class:`~fips.Problem`, through :meth:`~fips.Problem.simulate`; or
       any function of a generator that returns a truth and observations.
   * - **aggregates**
     - What you compare on: a monthly total, a regional mean, a difference
       between seasons, or each state element. Also called the estimands.
     - An aggregation ``W`` (:func:`fips.aggregate.sum`,
       :func:`~fips.aggregate.mean`), one row per aggregate.
   * - **inversion**
     - The method under test, with its own assumptions. Also called the
       estimator.
     - A :class:`~fips.Posterior`; ``post.with_data(obs)`` runs it on other
       data.
   * - **performance**
     - How the estimate's error behaves over worlds: its bias, its spread,
       the spread the inversion claims, and how often the claimed interval
       holds the truth.
     - The columns of :meth:`~fips.Posterior.recovery`, exactly; or the same
       columns summarized from the table of :meth:`~fips.Posterior.trials`.

.. _fips-words:

fips's own words
----------------

**label**
   What names one element of a vector or one row or column of a matrix: a
   time, a cell, a site and a time. A label is a row of a pandas index.

**block**
   A named part of a state or of the observations whose elements share their
   kind of label: the ``flux`` cells and the ``bias`` sites of a state, the
   ``station`` and ``satellite`` blocks of the observations.

**space** (:class:`~fips.Space`)
   The labels of a state, of the observations, or of one axis of a matrix: an
   ordered set of blocks, each with its own pandas index.

**vector** (:class:`~fips.Vector`)
   Values on a space: a prior, the observations, an estimate.

**operator** (:class:`~fips.Operator`)
   A matrix with a space on each axis: the forward operator, an aggregation, a
   gain. A covariance (:class:`~fips.Covariance`) is an operator from a space to
   itself.

**covariance model**
   A covariance written down before its labels exist: a correlation model
   (:class:`~fips.Exponential`, :class:`~fips.Kronecker`, ...) with standard
   deviations, which a :class:`~fips.Problem` puts on the prior's or the
   observations' space.

**aggregation** (:math:`W`), **aggregate**
   An aggregation is an operator from a space to groups of its labels (sums
   or means): hourly observations to daily means, the state to monthly totals
   (:mod:`fips.aggregate`). Each of its rows is an aggregate.

**method**
   How :func:`fips.solve` solves a problem: ``"analytic"`` (the default, the
   exact Gaussian posterior), ``"bounded"``, ``"gauss_newton"``,
   ``"ensemble"`` or ``"variational"`` (:doc:`/user_guide/methods`).

**kind of answer**
   What a posterior can give, which follows from its method: *Gaussian* (the
   estimate is the mean, the covariance is exact), *sampled* (the estimate is
   the mode; the spread comes from kept draws) or *low-rank* (the covariance
   is the prior's less a few directions). :ref:`posterior-members`.

**transform**
   A forward model that solves for a variable :math:`u` and makes the
   quantity a positive function of it (:class:`~fips.LogNormalForward`,
   :class:`~fips.SoftplusForward`); ``model.transform`` maps :math:`u` to the
   value. :doc:`/user_guide/positive`.

**the Gaussian at the mode**
   The analytic posterior of the problem linearized at the mode,
   ``fips.solve(problem.linearized(post.estimate))``: the gain, the averaging
   kernel and DOFS of a ``"gauss_newton"`` posterior are its.

.. seealso::

   - :doc:`first_problem`: a first problem, step by step
   - :doc:`/user_guide/index`: each object in more depth
   - :doc:`/reference/posterior`: the solve and the posterior it returns

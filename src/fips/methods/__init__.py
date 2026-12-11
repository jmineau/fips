"""
Solving an inverse problem: :func:`solve` and the methods it can use.

Each method is registered under a name with the dataclass of its options,
declared once: :func:`solve` checks the options a caller passes against it
before anything is computed, and an unknown method or option raises with the
names it knows. :func:`available_methods` lists the names, and the guide
(:ref:`methods`) says what each is for.

A method is a module here with three things, and a line in ``_METHODS``
below:

- its options, a frozen dataclass with a ``gamma`` field (the regularization
  factor; :class:`~fips.posterior.Options`) and any others it needs, each
  documented in its class;
- its solution, the object it keeps from a solve, which answers
  :class:`~fips.posterior.Solution`: the questions every solution answers and
  the optional members it may add (each documented there);
- a function from a :class:`~fips.Problem` and the options to
  ``Posterior(problem, solution, options)``.

On a linear problem with no bounds, every exact method gives the analytic
posterior: ``tests/test_oracle.py`` runs each registered method, with its
default options, against the closed form. A method registered with
``exact=False`` (the ensemble, which approaches it only as its members grow)
is left out of the oracle and has its own convergence test. One that is
exact only to the tolerance of its iterative solves (the variational method)
is registered with the options the oracle solves it with (``oracle``) and
the tolerance the oracle holds it to (``oracle_rtol``).

The :class:`~fips.Posterior` puts the labels on, keeps each output, and
writes everything else (the averaging kernel, the innovation covariance,
Desroziers, leverage, the scalars, the summary) from those answers and the
problem, so a new method gets them all. A method imports
:mod:`fips.posterior`; :mod:`fips.posterior` never imports a method.
"""

import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any

from fips.methods._shared import _refuse_indefinite, _warn_if_ill_conditioned
from fips.methods.analytic import AnalyticOptions, _analytic
from fips.methods.bounded import BoundedOptions, _bounded
from fips.methods.ensemble import EnsembleOptions, _ensemble
from fips.methods.gauss_newton import GaussNewtonOptions, _gauss_newton
from fips.methods.variational import VariationalOptions, _variational
from fips.posterior import Posterior
from fips.problem import Problem

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Method:
    """A registered method: the dataclass of its options, the function that solves, and whether it is exact."""

    options: type
    solve: Callable[[Problem, Any], Posterior]
    exact: bool = True
    """False for a method whose posterior approaches the analytic one only as a number of members grows (``tests/test_oracle.py`` holds the others to it)."""
    oracle: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    """The options ``tests/test_oracle.py`` solves with, for a method exact only to the tolerance of its iterative solves (none for a direct one)."""
    oracle_rtol: float = 1e-10
    """The relative tolerance ``tests/test_oracle.py`` holds the method to."""


_METHODS: dict[str, _Method] = {
    "analytic": _Method(AnalyticOptions, _analytic),
    "bounded": _Method(BoundedOptions, _bounded),
    "gauss_newton": _Method(GaussNewtonOptions, _gauss_newton),
    "ensemble": _Method(EnsembleOptions, _ensemble, exact=False),
    "variational": _Method(
        VariationalOptions,
        _variational,
        oracle=MappingProxyType({"cg_tol": 1e-13}),
        oracle_rtol=1e-8,
    ),
}
"""The methods by name."""


def available_methods() -> list[str]:
    """
    Return the names of the methods :func:`solve` can use.

    Returns
    -------
    list of str
        The registered names, such as ``"analytic"``.
    """
    return list(_METHODS)


def solve(problem: Problem, method: str = "analytic", **options: Any) -> Posterior:
    """
    Solve an inverse problem and return its posterior.

    The problem is not changed.

    Parameters
    ----------
    problem : Problem
        The problem to solve.
    method : str, default "analytic"
        The name of a method, one of :func:`available_methods`; the guide
        (:ref:`methods`) says which to use.
    **options
        The method's options, by name: the fields of its options class,
        :class:`~fips.methods.analytic.AnalyticOptions`,
        :class:`~fips.methods.bounded.BoundedOptions`,
        :class:`~fips.methods.gauss_newton.GaussNewtonOptions`,
        :class:`~fips.methods.ensemble.EnsembleOptions` or
        :class:`~fips.methods.variational.VariationalOptions`.

    Returns
    -------
    Posterior
        The labeled solution; its estimate is computed before it returns.

    Raises
    ------
    ValueError
        If `method` is not a registered name, or an option is unknown to the
        method or has a value it refuses; the message lists what it knows.
    TypeError
        If `problem` is not a :class:`~fips.Problem`.
    numpy.linalg.LinAlgError
        If the observation covariance is not positive-definite, which no
        method accepts.

    See Also
    --------
    fips.Posterior : What it returns.
    available_methods : The names `method` can be.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import fips
    >>> cells = pd.Index(["a", "b"], name="cell")
    >>> obs_id = pd.Index(["o1", "o2", "o3"], name="obs_id")
    >>> prior = fips.Vector.from_series(pd.Series(0.0, index=cells), block="flux")
    >>> obs = fips.Vector.from_series(
    ...     pd.Series([1.0, 2.0, 3.0], index=obs_id), block="co2"
    ... )
    >>> problem = fips.Problem(
    ...     prior=prior,
    ...     prior_cov=fips.Independent().with_std(1.0),
    ...     obs=obs,
    ...     obs_cov=fips.Independent().with_std(np.sqrt(0.1)),
    ...     forward=fips.Operator(
    ...         np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), obs.space, prior.space
    ...     ),
    ... )
    >>> post = fips.solve(problem, gamma=0.5)
    >>> post.options
    AnalyticOptions(gamma=0.5)
    >>> fips.solve(problem, gama=0.5)
    Traceback (most recent call last):
    ...
    ValueError: Method 'analytic' has no option 'gama'; its options are: gamma.
    """
    if not isinstance(problem, Problem):
        raise TypeError(f"solve takes a Problem, got {type(problem).__name__}.")
    if method not in _METHODS:
        raise ValueError(
            f"Unknown method {method!r}; the methods are: "
            f"{', '.join(available_methods())}."
        )
    registered = _METHODS[method]
    known = [f.name for f in fields(registered.options)]
    unknown = [name for name in options if name not in known]
    if unknown:
        raise ValueError(
            f"Method {method!r} has no option {', '.join(map(repr, unknown))}; "
            f"its options are: {', '.join(known)}."
        )
    chosen = registered.options(**options)
    # before the solve, so one the conditioning breaks fails with the reason said
    _refuse_indefinite(problem.obs_cov.data)
    condition = problem.obs_cov.data._correlation_condition()
    if math.isfinite(condition):
        _warn_if_ill_conditioned(condition)
    logger.info("Solving with the %s method...", method)
    posterior = registered.solve(problem, chosen)
    _ = posterior.estimate  # solve now
    return posterior

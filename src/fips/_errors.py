"""
fips's warning class, its error for an iteration that did not converge, its error for an attribute a posterior cannot give, the one helper that logs a warning and issues it, and the checks of a method's options.

A warning that changes how far an answer can be trusted goes to both places:
the ``fips`` logger, for a program that configures logging, and Python's
:mod:`warnings`, so that a user who never does still sees it. :func:`warn` does
both, so the two cannot drift apart. Inside :func:`_quietly` it logs at INFO
alone: a computation fips makes only to check another (Gauss-Newton from
another start) does not warn of its own steps.
"""

import contextlib
import contextvars
import inspect
import logging
import math
import numbers
import os
import warnings
from collections.abc import Iterator
from typing import Any

_PACKAGE = os.path.dirname(os.path.abspath(__file__)) + os.sep
"""The folder fips is imported from: a frame whose file is in it is fips's own."""

_QUIET: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "_QUIET", default=None
)
"""Inside :func:`_quietly`, the messages :func:`warn` logged at INFO alone; None outside."""


@contextlib.contextmanager
def _quietly() -> Iterator[list[str]]:
    """Make :func:`warn` log at INFO alone, with no Python warning, inside the block; yield the list of the messages it kept quiet."""
    quieted: list[str] = []
    token = _QUIET.set(quieted)
    try:
        yield quieted
    finally:
        _QUIET.reset(token)


class FipsWarning(UserWarning):
    """
    Warned when fips finds something that changes how far an answer can be trusted.

    A covariance close to singular, a negative variance, a prior wide against
    its bounds, draws that mix slowly, iterations that converge slowly, a
    ``rank`` too small for what the data inform: each says what it found and
    what to do. Python shows a warning once for each line of your code that
    leads to it; :func:`warnings.filterwarnings` with
    ``category=fips.FipsWarning`` turns them into errors or hides them. fips
    also logs each one, at WARNING, under the ``fips`` logger.

    See Also
    --------
    warnings.filterwarnings : Choose what Python does with a warning.

    Examples
    --------
    A rank too small for what the data inform makes the variances too large:

    >>> import warnings
    >>> import numpy as np
    >>> import pandas as pd
    >>> import fips
    >>> state = fips.Space({"x": pd.RangeIndex(10, name="i")})
    >>> observed = fips.Space({"z": pd.RangeIndex(6, name="j")})
    >>> H = np.random.default_rng(0).normal(size=(6, 10))
    >>> problem = fips.Problem(
    ...     prior=fips.Vector(np.zeros(10), state),
    ...     obs=fips.Vector(np.ones(6), observed),
    ...     forward=fips.Operator(H, observed, state),
    ...     prior_cov=fips.Independent().with_std(1.0),
    ...     obs_cov=fips.Independent().with_std(0.1),
    ... )
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always", fips.FipsWarning)
    ...     post = fips.solve(problem, "variational", rank=2)
    >>> [issubclass(w.category, fips.FipsWarning) for w in caught]
    [True]

    To make every fips warning an error (in a test suite, say):

    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("error", fips.FipsWarning)
    ...     fips.solve(
    ...         problem, "variational", rank=2
    ...     )  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ...
    fips.FipsWarning: The last of the 2 pairs of the low-rank posterior still has ...
    """


class ConvergenceError(RuntimeError):
    """
    Raised when an iterative solve stops at its limit before it converges.

    ``"gauss_newton"`` and ``"variational"`` raise it when their steps have
    not stopped after ``max_iterations``, and ``"variational"`` when its
    conjugate gradients have not reached ``cg_tol`` after
    ``max_cg_iterations`` or Lanczos does not find the eigenpairs;
    ``"bounded"`` raises it when its active set does not end or a truncated
    draw reflects off the bounds too often. The message
    says what each step did and what to change. It is a
    :class:`RuntimeError`, so code that catches that still catches it; catch
    ``fips.ConvergenceError`` to retry with more iterations without also
    catching what is not an iteration limit (a cost that rises along a step
    however short it is made, which points to a wrong Jacobian, stays a plain
    :class:`RuntimeError`).

    See Also
    --------
    FipsWarning : Warned when a solve converged slowly, among other things.

    Examples
    --------
    >>> import fips
    >>> issubclass(fips.ConvergenceError, RuntimeError)
    True
    """


class UnavailableError(AttributeError, TypeError):
    """
    Raised when a posterior is asked for an attribute the method that solved it cannot give.

    A :class:`~fips.Posterior` has every attribute for every method except those that
    need more of the method than a :class:`~fips.posterior.Solution` gives (its docstring
    lists them, and which method has which): :attr:`~fips.Posterior.mean` of a
    method whose estimate is a mode it keeps no draws of,
    :attr:`~fips.Posterior.at_bound` of one with
    no bounds, :attr:`~fips.Posterior.log_evidence` of one whose posterior is not
    the Gaussian at its estimate, and so on. It is an :class:`AttributeError`,
    so ``hasattr(post, "at_bound")`` is False and generic code can ask a
    posterior what it gives, and a :class:`TypeError`, so code that catches
    a TypeError catches it too.

    See Also
    --------
    fips.Posterior : The attributes, and which method gives which.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import fips
    >>> state = fips.Space({"flux": pd.Index(["a", "b"], name="cell")})
    >>> observed = fips.Space({"co2": pd.RangeIndex(1, name="obs_id")})
    >>> problem = fips.Problem(
    ...     prior=fips.Vector([0.5, 0.5], state),
    ...     prior_cov=fips.Independent().with_std(0.5),
    ...     obs=fips.Vector([-0.4], observed),
    ...     obs_cov=fips.Independent().with_std(0.1),
    ...     forward=fips.Operator(np.ones((1, 2)), observed, state),
    ... )
    >>> analytic = fips.solve(problem)
    >>> bounded = fips.solve(problem, "bounded", lower=0.0)
    >>> hasattr(analytic, "at_bound"), hasattr(bounded, "at_bound")
    (False, True)
    >>> hasattr(bounded, "log_evidence")  # no exact evidence with bounds
    False
    """


def warn(logger: logging.Logger, message: str, *args: object) -> None:
    """
    Log `message` at WARNING to `logger` and issue it as a :class:`FipsWarning`, at the first line outside fips.

    `message` and `args` are formatted as :mod:`logging` formats them
    (``message % args``). The warning points at the user's call that led to
    it, not at the line in fips that found it, so Python's once-per-line rule
    and a traceback under ``-W error`` name the user's code. Inside
    :func:`_quietly`, it logs at INFO alone.
    """
    quieted = _QUIET.get()
    if quieted is not None:
        quieted.append(message % args if args else message)
        logger.info(message, *args)
        return
    logger.warning(message, *args)
    frame, level = inspect.currentframe(), 1
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE):
        frame, level = frame.f_back, level + 1
    warnings.warn(message % args if args else message, FipsWarning, stacklevel=level)


_COUNTS = {
    0: "a nonnegative integer",
    1: "a positive integer",
    2: "an integer of at least 2 (a variance needs two draws)",
}
"""How an option's message names an integer of at least 0, 1 or 2."""


def _is_count(n: Any, least: int = 1) -> bool:
    """Return whether `n` is an integer of at least `least` (a bool is not)."""
    return (
        isinstance(n, numbers.Integral) and not isinstance(n, bool) and int(n) >= least
    )


def _count(value: Any, name: str, least: int) -> int:
    """Return the option `value` as an int, or raise unless it is an integer (not a bool) of at least `least` (0, 1 or 2)."""
    if not _is_count(value, least):
        raise ValueError(f"{name} must be {_COUNTS[least]}, got {value!r}.")
    return int(value)


def _positive(value: Any, name: str) -> float:
    """Return `value` as a float, or raise unless it is a positive, finite number (a string or a bool is not one)."""
    try:
        if isinstance(value, (bool, str)):
            raise TypeError
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}.") from None
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"{name} must be positive and finite, got {number}.")
    return number

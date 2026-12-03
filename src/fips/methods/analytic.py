r"""
The analytic method: the closed-form Gaussian posterior of a linear problem.

``_analytic`` factors the problem once (``_factor``, in the form its size
calls for) and returns a :class:`~fips.Posterior` that asks the factors for
everything it reports. :class:`AnalyticOptions` holds :math:`\gamma`. The
factors are in :mod:`fips.methods._shared`, which the other methods use too.
"""

from dataclasses import dataclass

from fips._errors import _positive
from fips.methods._shared import _factor
from fips.operator import Operator
from fips.posterior import Posterior
from fips.problem import Problem


@dataclass(frozen=True)
class AnalyticOptions:
    r"""
    The options of the ``"analytic"`` method.

    Parameters
    ----------
    gamma : float, default 1.0
        The regularization factor :math:`\gamma`, which multiplies the
        observation term of the cost:
        :math:`J(x) = (x - x_0)^T S_0^{-1} (x - x_0) + \gamma (z - H x - c)^T S_z^{-1} (z - H x - c)`.
        It is the same as dividing :math:`S_z` by :math:`\gamma`: above 1 the
        estimate fits the observations more closely, below 1 it stays closer
        to the prior. It must be positive and finite.

    Raises
    ------
    ValueError
        If `gamma` is not a positive, finite number.
    """

    gamma: float = 1.0
    """The regularization factor: the observation covariance is divided by it."""

    def __post_init__(self):
        object.__setattr__(self, "gamma", _positive(self.gamma, "gamma"))


def _analytic(problem: Problem, options: AnalyticOptions) -> Posterior:
    """Factor the problem once, in the form its size calls for; the posterior asks the factors for everything."""
    if not isinstance(problem.forward, Operator):
        raise TypeError(
            "The analytic method solves a linear problem, and this problem's "
            f"forward is a model, {type(problem.forward).__name__}. Find the "
            'posterior mode with fips.solve(problem, "gauss_newton"), which '
            "solves the problem linearized at each estimate in turn, or solve the "
            "linearization at one state x yourself, fips.solve(problem.linearized(x))."
        )
    return Posterior(problem, _factor(problem, options.gamma), options)

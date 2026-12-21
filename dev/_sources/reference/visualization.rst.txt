=============
Visualization
=============

.. currentmodule:: fips.visualization

fips draws two plots. :func:`plot_comparison` puts several vectors or Series
on one axes, with a band (or error bars) of one standard deviation from each
covariance, and an optional truth. :func:`plot_taylor_diagram` compares how
well several runs (posteriors, with their priors, or pairs of observed and
modeled values) fit their observations, by standard deviation, correlation and
centered RMS difference, with each run's mean bias in the legend. Both need
the ``viz`` extra (``pip install "fips[viz]"``, matplotlib). Maps and other
figures are drawn from :meth:`fips.Vector.to_series` and
:meth:`fips.Vector.to_xarray` with pandas, xarray or matplotlib.

.. autosummary::
   :toctree: api/

   plot_comparison
   plot_taylor_diagram

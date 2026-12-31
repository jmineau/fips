"""
Plotting of inverse problem results.

:func:`plot_comparison` draws several series (a prior, a posterior, the
observations) on one axes, with error bands or bars;
:func:`plot_taylor_diagram` compares how well several runs fit their
observations. Both need matplotlib, which the ``viz`` extra installs
(``pip install "fips[viz]"``). For anything else, a :class:`~fips.Vector`
gives pandas and xarray objects to plot (``post.estimate["flux"].to_series()``,
``.to_xarray()``).
"""

from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import pandas as pd

from fips.covariance import Covariance
from fips.operator import Operator
from fips.posterior import Posterior
from fips.space import _listed
from fips.vector import Vector


def _require_matplotlib():
    """Import and return ``matplotlib.pyplot``, with an install hint when missing."""
    try:
        import matplotlib.pyplot as plt

        return plt
    except ImportError as exc:
        raise ImportError(
            'matplotlib is required for plotting; install with `pip install "fips[viz]"`.'
        ) from exc


def _as_series(v: Vector) -> pd.Series:
    """
    Return a ``Vector`` as a Series.

    A vector of one block is the Series on the block's own labels, without
    the ``block`` level; one of several blocks keeps it.
    """
    series = v.to_series()
    return series.droplevel("block") if len(v.space.names) == 1 else series


def _unwrap(x: pd.Series | pd.DataFrame | Vector) -> pd.Series | pd.DataFrame:
    """Return a ``Vector`` as a Series; anything else as is."""
    return _as_series(x) if isinstance(x, Vector) else x


def _errors_on(
    err: pd.DataFrame | Operator | pd.Series | Vector | np.ndarray | list,
    name: Hashable,
    index: pd.Index,
    position: int,
) -> pd.Series | None:
    """
    Return the standard deviations ``err`` gives for the series ``name``, on ``index``.

    A Covariance or an Operator gives the square roots of its diagonal, on the
    labels of its rows. Every error with labels is matched to ``index`` by
    label, in any order, as the truth is; a plain array or list has none, so it
    is read by position. A DataFrame gives its column called ``name``, or None
    if it has none.

    Raises
    ------
    ValueError
        If the error has no value for some label of ``index``, or a plain
        array or list is not as long as ``index``.
    """
    if isinstance(err, (np.ndarray, list, tuple)):
        values = np.asarray(err, dtype=float)
        if values.shape != (len(index),):
            raise ValueError(
                f"errors[{position}] has {values.size} values for {len(index)} "
                "points; a plain array or list is read by position."
            )
        return pd.Series(values, index=index)
    if isinstance(err, Covariance):
        variances = err.variances
        e = _as_series(Vector(np.sqrt(variances.values), variances.space))
    elif isinstance(err, Operator):
        e = _as_series(Vector(np.sqrt(err.data.diagonal()), err.rows))
    else:
        given = _unwrap(err)
        if isinstance(given, pd.DataFrame):
            if name not in given:
                return None
            e = given[name]
        else:
            e = given

    e = e.reindex(index)
    if e.isna().any():
        raise ValueError(
            f"errors[{position}] has no value for some labels of the series: "
            f"{_listed(index[e.isna().to_numpy()])}."
        )
    return e


def plot_comparison(
    *series: pd.Series | Vector,
    x: str | int | None = None,
    truth: pd.Series | Vector | None = None,
    errors: Sequence[pd.DataFrame | Operator | pd.Series | None] | None = None,
    kind: str | None = None,
):
    """
    Compare multiple aligned series with optional errors and truth values.

    Plots multiple series (e.g., prior, posterior, observations) on the same axes
    with optional error bars/bands and truth values for comparison.

    Parameters
    ----------
    *series : pd.Series or Vector
        Variable number of series to compare. A series with no name is called
        ``"series 1"``, ``"series 2"``, ... (its position) in the legend, and
        series that share a name are told apart by it (``"estimate (2)"``).
    x : str or int, optional
        Name or level of the index to use for x-axis. Required if series have
        MultiIndex. It must identify each row: one point is drawn for each x.
    truth : pd.Series or Vector, optional
        True values to plot as reference, matched to the series by label (in
        any order), as the errors are.
    errors : Sequence of pd.DataFrame or Covariance or Operator or pd.Series or Vector or np.ndarray or list or None, optional
        Error estimates for each series, in the series' order. A Series, a
        Vector, a DataFrame column or an array is the standard deviations
        themselves, not the variances: the band is ``y - e`` to ``y + e``.
        If a Covariance or an Operator, its diagonal's square roots (the
        standard deviations) are used. An error with labels is matched to the
        series by label (in any order), as `truth` is, so a Series sorted
        differently from the series, or a Covariance on a reordered space,
        still gives each point its own error. A plain array or list has no
        labels: it is read by position, in the series' order. A DataFrame
        gives its column named like the series.
        Use None for a series with no error: it is plotted without a band or
        error bars.
    kind : {'line', 'bar'}, optional
        Plot type. If None, auto-detects based on x-axis data type.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.axes.Axes
        The axes object.

    Raises
    ------
    ValueError
        If `x` is not given for series with a MultiIndex, `x` is shared by
        more than one row (aggregate the series first, with
        :func:`fips.aggregate.mean`, or choose a level that identifies each
        row), `truth` or an error has no value for a label of the series, or a
        plain array or list of errors is not as long as the series.
    """
    plt = _require_matplotlib()

    # Unpack data; a series with no name is called "series 1", "series 2", ... by its position
    named = []
    for position, s in enumerate(series, start=1):
        s = _unwrap(s)
        if isinstance(s, pd.Series) and s.name is None:
            s = s.rename(f"series {position}")
        named.append(s)
    df = pd.concat(named, axis=1)

    # Standard deviations for the error bounds, each on the series' labels (as the
    # truth is): ``errors_on[i]`` is None for a series without an error
    errors_on: list[pd.Series | None] = [None] * len(series)
    for i, err in enumerate(errors[: len(series)] if errors else []):
        if err is not None:
            errors_on[i] = _errors_on(err, df.columns[i], df.index, i)

    # Determine X-axis values
    if isinstance(df.index, pd.MultiIndex):
        if x is None:
            raise ValueError("x must be specified when series have a MultiIndex")
        x_vals = df.index.get_level_values(x)
    else:
        x_vals = df.index
        x = x or str(df.index.name or "index")

    # One point for each x: a line drawn through rows that share an x is a zigzag
    if not x_vals.is_unique:
        repeated = x_vals[x_vals.duplicated()].unique()
        raise ValueError(
            f"x={x!r} does not identify the rows: {int(x_vals.isin(repeated).sum())} "
            f"rows share {len(repeated)} of its values (for example "
            f"{_listed(repeated)}), and one line cannot go through them. Aggregate "
            f"the series first (fips.aggregate.mean(space, by={x!r}) averages over "
            "the other levels), or choose a level that identifies each row."
        )

    # Auto-detect plot kind
    if kind is None:
        if pd.api.types.is_numeric_dtype(
            x_vals
        ) or pd.api.types.is_datetime64_any_dtype(x_vals):
            kind = "line"
        else:
            kind = "bar"

    # Plot
    fig, ax = plt.subplots()
    colors = plt.cm.tab10(np.linspace(0, 1, len(series)))
    x_pos = np.arange(len(x_vals))  # Used for bar chart offsets
    handles = []

    for i, col in enumerate(df.columns):
        y = df.iloc[:, i]  # by position: two series can share a name
        e = errors_on[i]
        if list(df.columns).count(col) > 1:
            col = f"{col} ({i + 1})"
        label = str(col)

        if kind == "line":
            (handle,) = ax.plot(x_vals, y, label=label, color=colors[i])
            if e is not None:
                ax.fill_between(x_vals, y - e, y + e, color=colors[i], alpha=0.3)
        else:
            handle = ax.bar(
                x_pos + i * 0.2,
                y,
                width=0.2,
                label=label,
                color=colors[i],
                yerr=e,
                capsize=5,
            )
        if label:
            handles.append(handle)

    if truth is not None:
        t_data = _unwrap(truth).reindex(df.index)
        if t_data.isna().any():
            raise ValueError(
                "truth has no value for some labels of the series: "
                f"{_listed(df.index[t_data.isna().to_numpy()])}."
            )
        if kind == "line":
            (line,) = ax.plot(
                x_vals, t_data, label="truth", color="black", linestyle="--"
            )
            handles.append(line)
        else:
            crosses = ax.scatter(
                x_pos + (len(series) / 2 - 0.5) * 0.2,
                t_data,
                label="truth",
                color="black",
                marker="x",
                s=100,
                zorder=5,
            )
            # Keep the order of the automatic legend: scatter before bars.
            handles = [crosses, *handles]

    if kind == "bar":
        ax.set_xticks(x_pos + (len(series) / 2 - 0.5) * 0.2)
        ax.set_xticklabels(x_vals)

    # Matplotlib before 3.10 drops names starting with "_" even for explicit
    # handles. Set the text after building the legend so every name survives.
    legend = ax.legend(handles, [""] * len(handles))
    for text, handle in zip(legend.get_texts(), handles, strict=True):
        text.set_text(handle.get_label())
    ax.set(xlabel=str(x), ylabel="value")

    return fig, ax


def _taylor_inputs(
    name: Hashable, run: Posterior | tuple[pd.Series | Vector, pd.Series | Vector]
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """
    Return the observations, the prior's modeled observations (None for a pair) and the run's, each less the offset.

    Raises
    ------
    TypeError
        If `run` is neither a Posterior nor a pair.
    ValueError
        If a pair's two sides do not have the same labels, or a value is not finite.
    """
    if isinstance(run, Posterior):
        problem = run.problem
        c = 0.0 if problem.offset is None else problem.offset.values
        return (
            problem.obs.values - c,
            problem.predict(problem.prior).values - c,
            run.modeled_obs.values - c,
        )
    if not (isinstance(run, tuple) and len(run) == 2):
        raise TypeError(
            f"runs[{name!r}] is a {type(run).__name__}; give a Posterior or a pair "
            "(observations, modeled observations) of Series or Vectors."
        )
    obs, modeled = (_unwrap(v) for v in run)
    only_one = obs.index.symmetric_difference(modeled.index)
    if len(only_one):
        raise ValueError(
            f"runs[{name!r}]: the observations and the modeled observations must "
            f"have the same labels; on one side only: {_listed(only_one)}."
        )
    o = obs.to_numpy(dtype=float).ravel()
    m = modeled.reindex(obs.index).to_numpy(dtype=float).ravel()
    if not (np.isfinite(o).all() and np.isfinite(m).all()):
        raise ValueError(f"runs[{name!r}] has values that are NaN or infinite.")
    return o, None, m


def _taylor_stats(
    obs: np.ndarray, modeled: np.ndarray, scale: float
) -> tuple[float, float, float]:
    """Return the standard deviation of `modeled` over `scale`, its correlation with `obs` and the mean of `modeled - obs` over `scale`."""
    o, m = obs - obs.mean(), modeled - modeled.mean()
    s_o, s_m = np.sqrt(np.mean(o**2)), np.sqrt(np.mean(m**2))
    # A constant model has no correlation; it sits at the origin, where the angle does not matter
    r = float(np.mean(o * m) / (s_o * s_m)) if s_m > 0 else 0.0
    bias = float(np.mean(modeled - obs))
    return float(s_m) / scale, float(np.clip(r, -1.0, 1.0)), bias / scale


def _mark(ax, shape, color, stats, label, zorder=4, face="none"):
    """Draw one marker of a run on a Taylor diagram, at the radius and angle of its `stats` (std, r, bias)."""
    ax.plot(
        np.arccos(stats[1]),
        stats[0],
        shape,
        color=color,
        markersize=9,
        markeredgewidth=1.5,
        markerfacecolor=face,
        zorder=zorder,
        label=label,
    )


def plot_taylor_diagram(
    runs: Mapping[Hashable, Posterior | tuple[pd.Series | Vector, pd.Series | Vector]],
    *,
    normalize: bool = False,
):
    r"""
    Compare how well several runs fit their observations, on a Taylor diagram.

    Each run is a point at the standard deviation of its modeled
    observations (the radius) and their correlation with the observations
    (the angle, :math:`\arccos r`). The observations sit on the horizontal
    axis at their own standard deviation, and a point's distance to them is
    the centered RMS difference of the run,
    :math:`\sqrt{s_m^2 + s_o^2 - 2 s_m s_o r}`, drawn as dashed arcs about
    the observations when every run has the same observations' standard
    deviation. Standard deviations are of the population (divided by the
    number of observations).

    A posterior gives two points: an open marker at the modeled observations
    of its prior, ``problem.predict(problem.prior)``, and a filled one at
    :attr:`~fips.Posterior.modeled_obs`, in the run's color and shape. Each
    run has its own shape, and every outline is drawn above the filled
    markers' see-through faces, so runs on one point (runs that share a
    prior) all show. Both points, and the observations, are taken less the
    problem's offset, as :attr:`~fips.Posterior.r2` takes them: an offset
    that varies (a background) would otherwise put every run near the
    observations' point.

    The diagram's statistics are centered, so a run that is low everywhere
    can sit on the observations' point; the legend gives each run's mean
    bias, the mean of the modeled minus the observed values, which the
    offset does not change.

    On the observations the runs assimilated, the diagram shows how well
    each fits the data it was given, not whether its state is right: give
    pairs of observations left out of the inversion and their modeled values
    for that check.

    Parameters
    ----------
    runs : Mapping of name to Posterior or (obs, modeled) pair
        The runs, by the name the legend gives them, in the order drawn. A
        Posterior gives its prior and its estimate. A pair of Series or
        Vectors (observations, modeled observations), matched by label, is
        drawn as given (take a background out first) with a filled marker.
    normalize : bool, default False
        Divide each run's standard deviations and its bias by the standard
        deviation of its observations, so that the observations sit at 1.
        Needed to compare runs on different observations; otherwise the
        raw standard deviations are easier to read.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object.
    ax : matplotlib.projections.polar.PolarAxes
        The axes object.

    Raises
    ------
    TypeError
        If a run is neither a Posterior nor a pair.
    ValueError
        If `runs` is empty, a pair's two sides do not have the same labels or
        have a value that is NaN or infinite, or a run's observations (less
        the offset) are constant.

    See Also
    --------
    fips.Posterior.r2 : The squared correlation of one posterior's fit.
    fips.Posterior.rmse : The root mean square of its residuals.

    Notes
    -----
    It pools every observation block, as :attr:`~fips.Posterior.r2` does,
    so it means something only when the blocks share units.
    """
    plt = _require_matplotlib()
    from matplotlib.colors import to_rgba  # the viz extra, as plt is
    from matplotlib.projections.polar import PolarAxes

    if not runs:
        raise ValueError("runs is empty; give at least one run.")

    # (name, the observations' std, the prior's (std, r, bias) or None, the run's)
    points = []
    for name, run in runs.items():
        obs, prior, modeled = _taylor_inputs(name, run)
        s_o = float(np.sqrt(np.mean((obs - obs.mean()) ** 2)))
        if s_o == 0:
            raise ValueError(
                f"runs[{name!r}]: the observations less the offset are constant, "
                "so no correlation can be computed."
            )
        scale = s_o if normalize else 1.0
        points.append(
            (
                name,
                s_o / scale,
                None if prior is None else _taylor_stats(obs, prior, scale),
                _taylor_stats(obs, modeled, scale),
            )
        )

    refs = np.array([p[1] for p in points])
    shared = np.allclose(refs, refs[0])
    stats = [s for p in points for s in p[2:] if s is not None]
    rmax = 1.15 * max(refs.max(), *(s[0] for s in stats))
    tmax = np.pi if any(s[1] < 0 for s in stats) else np.pi / 2

    half = tmax > np.pi / 2
    fig = plt.figure(figsize=(6.4, 3.6) if half else None, layout="constrained")
    ax = PolarAxes(fig, 111)  # built here, not by add_subplot, to keep its type
    fig.add_subplot(ax)
    ax.set_thetamin(0)
    ax.set_thetamax(np.degrees(tmax))
    ax.set_ylim(0, rmax)
    ax.yaxis.set_major_locator(plt.MaxNLocator(3 if half else 6))
    ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0]
    if half:
        ticks = [-t for t in ticks[:0:-1]] + ticks
    ax.set_thetagrids(np.degrees(np.arccos(ticks)), [f"{t:g}" for t in ticks])
    ax.annotate(
        "correlation",
        xy=(tmax / 2, rmax),
        xytext=(0, 30) if half else (22, 22),
        textcoords="offset points",
        rotation=0 if half else -45,
        ha="center",
        va="center",
    )
    ax.annotate(
        "normalized standard deviation" if normalize else "standard deviation",
        xy=(0, rmax / 2),
        xytext=(0, -22),
        textcoords="offset points",
        ha="center",
        va="top",
    )

    if shared:
        # The centered RMS difference, about the one observations' point
        t, r = np.meshgrid(np.linspace(0, tmax, 200), np.linspace(0, rmax, 200))
        rms = np.sqrt(r**2 + refs[0] ** 2 - 2 * r * refs[0] * np.cos(t))
        arcs = ax.contour(
            t, r, rms, levels=5, colors="0.6", linestyles="--", linewidths=0.8
        )
        ax.clabel(arcs, fontsize=8, fmt="%.2g")
        ax.plot(0, refs[0], "*", color="k", markersize=12, label="observations")
        # A legend entry that says what the dashed arcs are
        ax.plot(
            [], [], "--", color="0.6", linewidth=0.8, label="centered RMS difference"
        )
    else:
        # A legend entry for the stars, one in each run's color
        ax.plot([], [], "*", color="0.5", markersize=12, label="observations")

    # Runs that share a prior, or fit alike, land on one point: each run has its own
    # shape as well as its color, every outline is drawn above every see-through face,
    # so each run's outline shows on any point
    shapes = "osD^vPX<>p"
    for i, (name, ref, prior, run) in enumerate(points):
        color, shape = f"C{i}", shapes[i % len(shapes)]

        bias = f"{run[2]:+.2g}" if prior is None else f"{prior[2]:+.2g} → {run[2]:+.2g}"
        style = (ax, shape, color)
        _mark(*style, run, f"{name} ({bias})", zorder=3, face=to_rgba(color, 0.4))
        _mark(*style, run, f"_{name} outline")
        if prior is not None:
            _mark(*style, prior, f"_{name} prior")
        if not shared:
            ax.plot(
                0, ref, "*", color=color, markersize=12, label=f"_{name} observations"
            )

    title = "mean bias" + (" (normalized)" if normalize else "")
    if any(p[2] is not None for p in points):
        title = f"open: prior, filled: posterior\n{title}, prior → posterior"
    # Outside the axes, in the figure, so that a plain savefig keeps it
    fig.legend(title=title, loc="outside right upper")
    return fig, ax

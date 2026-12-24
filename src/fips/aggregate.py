"""
Aggregation: operators that sum or average the labels of a space by group.

:func:`sum` and :func:`mean` build an aggregation :math:`W`, an
:class:`~fips.Operator` from a :class:`~fips.Space` (its columns) to the groups
of its labels (its rows). The same operator works on both sides of a problem:

- on the observations, ``problem.aggregate(W)`` gives the problem of the
  aggregated observations, :math:`W z`, :math:`W H`, :math:`W S_z W^T` and
  :math:`W c` (hourly observations to daily means, say);
- on the state, ``post.cov(W)`` and ``post.averaging_kernel(W)`` give the
  posterior of the aggregates (a total per month, the mean over a region).

A sum is right for extensive quantities (a total, the columns of a Jacobian),
a mean for intensive ones (a flux, a concentration). A weighted sum, such as
fluxes per area to a total mass, is the sum times a diagonal of the weights:
``fips.aggregate.sum(space, by="time") @ Operator(scipy.sparse.diags(w),
space, space)``.

:func:`~fips.bias_block` uses the same groups for a block of biases in the state:
one unknown bias per group of observations (a site's background in a month),
with the forward block that adds each to its observations.

The groups are given by ``by``, one key or a list of keys, each of which gives
every label of a block a group label on one level:

- a level name: the labels' values on that level;
- ``"block"``: the block itself, so one group for each block holding all of its
  labels, on a level named ``group`` whose label is the block's name;
- a :class:`pandas.Grouper` with a ``level`` and a ``freq``: that (datetime)
  level binned at the frequency, labeled as pandas labels it: by the start of
  each bin, but by its end for ``freq="ME"`` and ``"W"``
  (``pd.Grouper(level="obs_time", freq="1D")``);
- a :class:`pandas.IntervalIndex` named after a level: that level binned into
  the intervals, labeled by the edge each holds: the left edge, or the
  right edge of one closed on the right (pandas' ``interval_range`` and
  ``cut`` close on the right unless given ``closed="left"``, which labels
  at the start of each period need);
- a :class:`pandas.Series` that maps the values of a level (its index, named
  after the level; an IntervalIndex maps the intervals) to group labels (its
  values), on a level named after the Series (or, unnamed, after the level it
  maps): sites to networks, cells to regions.

The group labels of every key together label the groups. A label a key cannot
place (outside every interval, missing from a mapping, mapped to NaN) raises,
unless ``dropna=True`` leaves it out of every group: then a key can pick part
of a block, such as the cells of one region (a Series that maps only those
cells) or one year of a longer record (an IntervalIndex of that year), and the
blocks not named in ``blocks`` are left out too, instead of passed through.
"""

from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from fips.linalg.forms import _adopt
from fips.operator import Operator
from fips.space import Space, _check_space, _listed, _sorted
from fips.vector import Vector

__all__ = ["sum", "mean", "bias_block"]


def _level(index: pd.Index, level: Hashable, block: str) -> pd.Index:
    """Return the values of `level` in the labels of `block`, or raise naming its levels."""
    if level not in index.names:
        raise ValueError(
            f"Block {block!r} has no level {level!r}; its levels are "
            f"{list(index.names)}."
        )
    return index.get_level_values(list(index.names).index(level))


def _key_labels(
    index: pd.Index, key: Any, block: str, dropna: bool = False
) -> tuple[pd.Index, np.ndarray]:
    """
    Return the group label one key gives each label of a block, as an Index named after its level, and which labels it placed.

    With `dropna`, a label the key cannot place is not placed (its group
    label is a stand-in) instead of raising.

    Raises
    ------
    TypeError
        If `key` is not one of the kinds the module docstring lists.
    ValueError
        If the block lacks the key's level, or the key cannot place a label.
    """
    if isinstance(key, str):
        # a block holds no level named "block", so its name labels its one group
        if key == "block":
            labels = pd.Index([block] * len(index), name="group")
        else:
            labels = _level(index, key, block)
        return labels, np.ones(len(labels), dtype=bool)
    if isinstance(key, pd.IntervalIndex):
        if key.name is None:
            raise ValueError(
                "An IntervalIndex in `by` must be named after the level it bins "
                '(bins.rename("obs_time")).'
            )
        # each bin is named by the edge it holds, as pandas' resample labels
        edges = key.right if key.closed == "right" else key.left
        return _mapped(index, key, pd.Index(edges), key.name, block, dropna)
    if isinstance(key, pd.Series):
        if key.index.name is None:
            raise ValueError(
                "A Series in `by` maps the values of a level: name its index "
                "after that level."
            )
        if not key.index.is_unique:
            raise ValueError(
                f"The Series in `by` that maps level {key.index.name!r} has "
                "duplicate entries in its index."
            )
        name = key.index.name if key.name is None else key.name
        return _mapped(index, key.index, pd.Index(key.array), name, block, dropna)
    raise TypeError(
        "Each key in `by` is a level name, a pandas Grouper, an IntervalIndex "
        f"or a Series, not {type(key).__name__}."
    )


def _binned(blocks: Sequence[tuple[str, pd.Index]], key: pd.Grouper) -> pd.Index:
    """
    Return the bin of each label of `blocks` (their labels in order) by the pandas Grouper `key`.

    The bins are made once, from every block's values: pandas starts them at
    the first value, so blocks binned one at a time would not share them.

    Raises
    ------
    ValueError
        If `key` has no `level` (by name) or no `freq`, or a block lacks the level.
    """
    level = key.level
    if not isinstance(level, str) or key.freq is None:
        raise ValueError(
            "A pandas Grouper in `by` needs a `level` (by name) and a "
            "`freq`; a level on its own is its name."
        )
    parts = [_level(index, level, name) for name, index in blocks]
    values = parts[0].append(parts[1:]) if len(parts) > 1 else parts[0]
    # pandas numbers the bins of one key in time order, empty bins
    # included (as size() lists them), whatever the order of the labels:
    # bin the labels sorted, then put the bins back in the labels' order
    order = np.argsort(values, kind="stable")
    groups = pd.Series(np.arange(len(values)), index=values[order]).groupby(key)
    bins = groups.size().index
    labels = np.empty(len(values), dtype=np.intp)
    labels[order] = groups.ngroup().to_numpy()
    return pd.Index(bins.take(labels), name=level)


def _mapped(
    index: pd.Index,
    lookup: pd.Index,
    to: pd.Index,
    name: Hashable,
    block: str,
    dropna: bool = False,
) -> tuple[pd.Index, np.ndarray]:
    """
    Return the entry of `to` at the position of each label's value in `lookup`, and which labels it placed.

    `lookup`'s name is the level read; the result is named `name`. With
    `dropna`, a value not in `lookup` is not placed instead of raising (its
    entry is the first of `to`, a stand-in that keeps the dtype, or NaN if `to`
    is empty); a value `to` maps to NaN is placed with a NaN group, which
    `_groups` leaves out.

    Raises
    ------
    ValueError
        If a value is not in `lookup` (outside every interval of an
        IntervalIndex), or `to` gives it a missing (NaN) group.
    """
    values = _level(index, lookup.name, block)
    # pandas cannot look up datetimes of one unit in intervals of another
    if (
        isinstance(lookup, pd.IntervalIndex)
        and isinstance(values, pd.DatetimeIndex)
        and isinstance(lookup.left, pd.DatetimeIndex)
    ):
        if (values.tz is None) != (lookup.left.tz is None):
            raise ValueError(
                f"Level {lookup.name!r} of block {block!r} and the intervals "
                "of the IntervalIndex are not both time-zone aware or both naive."
            )
        # the finer unit holds both sides exactly (a cast to the coarser one truncates)
        unit = max(values.unit, lookup.left.unit, key=("s", "ms", "us", "ns").index)
        values = values.as_unit(unit)
        lookup = pd.IntervalIndex.from_arrays(
            lookup.left.as_unit(unit),
            pd.DatetimeIndex(lookup.right).as_unit(unit),
            closed=lookup.closed,
            name=lookup.name,
        )
    positions = lookup.get_indexer(values)
    if dropna:
        # an empty mapping has nothing to take; nothing is placed, so NaN stands in
        groups = (
            to.take(np.maximum(positions, 0))
            if len(to)
            else pd.Index(np.full(len(positions), np.nan))
        )
        return pd.Index(groups, name=name), positions >= 0
    if (positions < 0).any():
        where = (
            "outside every interval"
            if isinstance(lookup, pd.IntervalIndex)
            else "not in the mapping"
        )
        raise ValueError(
            f"Labels of block {block!r} with a {lookup.name!r} {where}: "
            f"{_listed(values[positions < 0].unique())}."
        )
    groups = to.take(positions)
    missing = np.asarray(groups.isna())
    if missing.any():
        raise ValueError(
            f"The Series in `by` maps {lookup.name!r} "
            f"{_listed(values[missing].unique())} (on labels of block "
            f"{block!r}) to a missing (NaN) group. Give each a group, or leave "
            "their labels out of the space."
        )
    return pd.Index(groups, name=name), np.ones(len(groups), dtype=bool)


def _groups(
    blocks: Sequence[tuple[str, pd.Index]], by: Any, dropna: bool = False
) -> tuple[np.ndarray, pd.Index]:
    """
    Return the group of each label of `blocks` (their labels in order) and the groups, sorted.

    With `dropna`, a label that a key cannot place, or that has a missing (NaN)
    group, is in no group: its code is -1.

    Raises
    ------
    ValueError
        If `by` is empty, two keys label the same level, or a key cannot
        place a label.
    """
    keys = list(by) if isinstance(by, (list, tuple)) else [by]
    if not keys:
        raise ValueError("`by` needs at least one key.")
    columns = []
    keyed = []  # which labels each key placed
    for key in keys:
        if isinstance(key, pd.Grouper):
            columns.append(_binned(blocks, key))
            continue
        parts = [_key_labels(index, key, name, dropna) for name, index in blocks]
        labels = [part[0] for part in parts]
        columns.append(labels[0].append(labels[1:]) if len(labels) > 1 else labels[0])
        keyed.append(np.concatenate([part[1] for part in parts]))
    names = [column.name for column in columns]
    if len(set(names)) < len(names):
        raise ValueError(f"Two keys in `by` label the same level: {names}.")
    labels = columns[0] if len(columns) == 1 else pd.MultiIndex.from_arrays(columns)
    placed = ~np.logical_or.reduce([np.asarray(column.isna()) for column in columns])
    for key_placed in keyed:
        placed &= key_placed
    groups = _sorted(labels[placed].unique())
    codes = np.full(len(labels), -1, dtype=np.intp)
    codes[placed] = groups.get_indexer(labels[placed])
    return codes, groups


def _chosen(space: Space, blocks: "str | Sequence[str] | None") -> list[str]:
    """Return the names of `blocks` (every block of `space` by default), checked."""
    if blocks is None:
        return list(space.names)
    # names as the space keeps them (strings), each once
    chosen = list(
        dict.fromkeys(
            str(name) for name in ([blocks] if isinstance(blocks, str) else blocks)
        )
    )
    unknown = [name for name in chosen if name not in space]
    if unknown:
        raise KeyError(
            f"No block named {_listed(unknown)}; the blocks are {_listed(space.names)}."
        )
    if not chosen:
        raise ValueError("`blocks` names no block.")
    return chosen


def _aggregation(
    space: Space,
    by: Any,
    blocks: "str | Sequence[str] | None",
    average: bool,
    dropna: bool,
) -> Operator:
    """
    Return the sum (or the mean, if `average`) of each group of labels, block by block.

    Raises
    ------
    KeyError
        If `blocks` names a block `space` does not have.
    ValueError
        If `dropna` leaves out every label.
    """
    _check_space(space, "space")
    chosen = _chosen(space, blocks)
    # one grouping of every chosen block, so a Grouper's bins are shared; each
    # block then keeps the groups that hold one of its labels
    codes, groups = _groups(
        [(name, space.select(name)) for name in space.names if name in chosen],
        by,
        dropna,
    )
    rows, cols, weights = [], [], []
    labels: dict[str, pd.Index] = {}
    start = 0
    first = 0
    for name in space.names:
        index = space.select(name)
        if name in chosen:
            block = codes[first : first + len(index)]
            first += len(index)
            used = np.unique(block[block >= 0])
            block_groups = groups[used]
            block = np.where(block >= 0, np.searchsorted(used, block), -1)
        elif dropna:  # left out
            continue
        else:  # passed through, one row per label
            block, block_groups = np.arange(len(index)), index
        placed = block >= 0
        if not placed.any():  # dropna left out the whole block
            continue
        block = block[placed]
        counts = np.bincount(block, minlength=len(block_groups))
        weight = 1.0 / counts[block] if average else np.ones(len(block))
        rows.append(start + block)
        cols.append(space.slice(name).start + np.flatnonzero(placed))
        weights.append(weight)
        labels[name] = block_groups
        start += len(block_groups)
    if not labels:
        raise ValueError(
            "dropna=True left out every label: no key placed a label of the "
            f"blocks {_listed(chosen)} in a group."
        )
    matrix = sp.csr_array(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
        shape=(start, len(space)),
    )
    return Operator(_adopt(matrix), Space(labels), space)


def sum(
    space: Space,
    by: Any,
    blocks: "str | Sequence[str] | None" = None,
    dropna: bool = False,
) -> Operator:
    """
    Return the operator that sums the labels of `space` by group.

    Parameters
    ----------
    space : Space
        The labels to sum: the state's or the observations'.
    by : key or list of keys
        The groups: level names, ``"block"`` (one group for each block, holding
        all of its labels, labeled by the block's name on a level named
        ``group``), a :class:`pandas.Grouper` with a ``level`` and a ``freq``, an
        :class:`pandas.IntervalIndex` named after a level, or a
        :class:`pandas.Series` that maps a level's values to groups (see
        :mod:`fips.aggregate`). Every block summed must have the levels the
        keys read.
    blocks : str or list of str, optional
        The blocks to sum, each on its own; every block by default. A block
        not named is passed through, one row for each of its labels (left
        out with `dropna`).
    dropna : bool, default False
        Leave out the labels a key cannot place (outside every interval,
        missing from a mapping, mapped to NaN) and the blocks not named in
        `blocks`, instead of raising and passing them through: their
        columns of :math:`W` are zero. This picks part of the state, such as
        the cells of one region or the months of one year, as pandas'
        ``groupby(dropna=True)`` leaves out a missing key.

    Returns
    -------
    Operator
        :math:`W`, sparse, with one row per group (ones where a label is in
        the group) and `space` as its columns. Its rows are a space of the
        same blocks, each labeled by its groups in sorted order on the
        levels the keys name (a block passed through keeps its labels; a
        block `dropna` leaves out entirely is not there).

    Raises
    ------
    TypeError
        If `space` is not a Space, or a key is of another kind.
    KeyError
        If `blocks` names a block `space` does not have.
    ValueError
        If `by` is empty, a block summed lacks a level a key reads, a key
        cannot place a label (outside every interval, missing from a
        mapping or mapped to NaN) without `dropna`, `dropna` leaves out
        every label, two keys label one level, or `blocks` names no block.

    See Also
    --------
    mean : The operator that averages by group.
    fips.Posterior.cov : The posterior covariance of aggregates of the state.
    fips.Problem.aggregate : The problem of aggregated observations.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import fips
    >>> cells = pd.MultiIndex.from_product(
    ...     [pd.date_range("2020-01-01", periods=2, freq="MS"), ["a", "b", "c"]],
    ...     names=["time", "cell"],
    ... )
    >>> flux = fips.Vector.from_series(
    ...     pd.Series(np.arange(6.0), index=cells), block="flux"
    ... )
    >>> W = fips.aggregate.sum(flux.space, by="time")
    >>> W.rows
    Space(flux: 2 x ['time'])
    >>> (W @ flux).values
    array([ 3., 12.])

    The total of a whole block:

    >>> total = fips.aggregate.sum(flux.space, by="block")
    >>> total.rows
    Space(flux: 1 x ['group'])
    >>> (total @ flux).values
    array([15.])

    The total of a region in each month: a Series maps the region's cells,
    and `dropna` leaves out the others:

    >>> region = pd.Series(
    ...     "north", index=pd.Index(["a", "b"], name="cell"), name="region"
    ... )
    >>> W = fips.aggregate.sum(flux.space, by=["time", region], dropna=True)
    >>> W.rows.select("flux")
    MultiIndex([('2020-01-01', 'north'),
                ('2020-02-01', 'north')],
               names=['time', 'region'])
    >>> (W @ flux).values
    array([1., 7.])
    """
    return _aggregation(space, by, blocks, average=False, dropna=dropna)


def mean(
    space: Space,
    by: Any,
    blocks: "str | Sequence[str] | None" = None,
    dropna: bool = False,
) -> Operator:
    """
    Return the operator that averages the labels of `space` by group.

    Parameters
    ----------
    space : Space
        The labels to average: the observations' or the state's.
    by : key or list of keys
        The groups, as :func:`sum` takes them.
    blocks : str or list of str, optional
        The blocks to average, each on its own; every block by default. A
        block not named is passed through, one row for each of its labels
        (left out with `dropna`).
    dropna : bool, default False
        Leave out the labels a key cannot place and the blocks not named in
        `blocks`, as :func:`sum` does; a mean is over the labels kept.

    Returns
    -------
    Operator
        :math:`W`, sparse, with one row per group (``1/n`` for each of its
        ``n`` labels) and `space` as its columns, its rows labeled as
        :func:`sum` labels them. :math:`W S W^T` divides the variance of
        independent errors by ``n``.

    Raises
    ------
    TypeError
        If `space` is not a Space, or a key is of another kind.
    KeyError, ValueError
        As :func:`sum`.

    See Also
    --------
    sum : The operator that sums by group.
    fips.Problem.aggregate : The problem of aggregated observations.

    Examples
    --------
    Hourly observations at two sites, to daily means at each:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import fips
    >>> labels = pd.MultiIndex.from_product(
    ...     [["A", "B"], pd.date_range("2020-01-01", periods=4, freq="12h")],
    ...     names=["site", "obs_time"],
    ... )
    >>> obs = fips.Vector.from_series(
    ...     pd.Series(np.arange(8.0), index=labels), block="co2"
    ... )
    >>> W = fips.aggregate.mean(
    ...     obs.space, by=["site", pd.Grouper(level="obs_time", freq="1D")]
    ... )
    >>> W.rows.select("co2")
    MultiIndex([('A', '2020-01-01'),
                ('A', '2020-01-02'),
                ('B', '2020-01-01'),
                ('B', '2020-01-02')],
               names=['site', 'obs_time'])
    >>> (W @ obs).values
    array([0.5, 2.5, 4.5, 6.5])
    """
    return _aggregation(space, by, blocks, average=True, dropna=dropna)


def bias_block(
    obs_space: Space,
    by: Any,
    block: str = "bias",
    blocks: "str | Sequence[str] | None" = None,
) -> tuple[Vector, Operator]:
    """
    Return a block of biases for the state: one per group of observations, and the map to them.

    A bias is an unknown that adds to each observation of its group (the
    background at a site in a month, a calibration error of a network): it is
    solved for with the state, as a block of its own, where the problem's
    ``offset`` is known and fixed, and the observation covariance would leave
    it as noise. Its prior and its covariance are the caller's: the biases'
    labels are the groups, so a covariance model on their levels correlates
    them (an ``Exponential("obs_time", "30D")`` between the months of one
    site).

    Parameters
    ----------
    obs_space : Space
        The observations.
    by : key or list of keys
        The groups, as :func:`sum` takes them: one bias for each group of
        observations that has any (``[bins, "site"]`` for one per interval and
        site, with ``bins`` an IntervalIndex named after the time level).
    block : str, default "bias"
        The name of the biases' block in the state.
    blocks : str or list of str, optional
        The blocks of observations the biases apply to, every block by
        default; their observations share a bias when their groups have
        the same labels. Observations of another block get none. For separate
        biases per block, call this once per block with another `block`
        name.

    Returns
    -------
    prior : Vector
        Zeros on the biases' space: one block, `block`, labeled by the
        groups (sorted) on the levels the keys name.
    forward : Operator
        The forward block, from the biases (its columns) to `obs_space` (its
        rows): 1 where an observation has that bias, 0 elsewhere. Sparse.
        It is the transpose of :func:`sum`'s operator on the same groups.

    Raises
    ------
    TypeError
        If `obs_space` is not a Space, or a key is of another kind.
    KeyError, ValueError
        As :func:`sum`.

    See Also
    --------
    sum : The aggregation on the same groups.

    Examples
    --------
    One bias per site and month, for hourly observations at two sites:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import fips
    >>> labels = pd.MultiIndex.from_product(
    ...     [["A", "B"], pd.to_datetime(["2020-01-10", "2020-01-20", "2020-02-05"])],
    ...     names=["site", "obs_time"],
    ... )
    >>> obs = fips.Vector.from_series(pd.Series(400.0, index=labels), block="co2")
    >>> months = pd.interval_range(
    ...     pd.Timestamp("2020-01-01"),
    ...     periods=2,
    ...     freq="MS",
    ...     closed="left",
    ...     name="obs_time",
    ... )
    >>> prior, forward = fips.bias_block(obs.space, by=[months, "site"])
    >>> prior.space
    Space(bias: 4 x ['obs_time', 'site'])
    >>> forward.dense()
    array([[1., 0., 0., 0.],
           [1., 0., 0., 0.],
           [0., 0., 1., 0.],
           [0., 1., 0., 0.],
           [0., 1., 0., 0.],
           [0., 0., 0., 1.]])

    The biases go in the state beside the fluxes, with a prior covariance of
    their own:

    .. code-block:: python

        prior = fips.Vector.from_blocks({"flux": flux_prior, "bias": prior})
        H = fips.Operator.from_blocks(
            {("co2", "flux"): H_flux, ("co2", "bias"): forward["co2", "bias"]}
        )
        prior_cov = fips.Covariance.block_diag(
            flux=flux_cov, bias=fips.Independent().with_std(0.5)
        )
    """
    _check_space(obs_space, "obs_space")
    chosen = _chosen(obs_space, blocks)
    codes, groups = _groups([(name, obs_space.select(name)) for name in chosen], by)
    rows = np.concatenate(
        [
            obs_space.slice(name).start + np.arange(len(obs_space.select(name)))
            for name in chosen
        ]
    )
    biases = Space({block: groups})
    matrix = sp.csr_array(
        (np.ones(len(rows)), (rows, codes)), shape=(len(obs_space), len(groups))
    )
    prior = Vector(np.zeros(len(groups)), biases)
    return prior, Operator(_adopt(matrix), obs_space, biases)

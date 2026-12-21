"""Test suite for fips.visualization module."""

import numpy as np
import pandas as pd
import pytest

import fips
from fips import aggregate as fips_aggregate
from fips.covariance import Covariance
from fips.operator import Operator
from fips.space import Space
from fips.vector import Vector
from fips.visualization import plot_comparison, plot_taylor_diagram


def _block(series):
    """A vector of one block, named after the Series."""
    return Vector.from_series(series, block=series.name)


def _unwrapped_name(x):
    """The name of the Series or vector ``x``."""
    return x.name


class TestPlotComparison:
    """Tests for plot_comparison function."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        """Close every figure after a test."""
        plt = pytest.importorskip("matplotlib.pyplot")
        yield
        plt.close("all")

    @staticmethod
    def _lines(ax):
        """The y data of each line on ``ax``, by label."""
        return {line.get_label(): np.asarray(line.get_ydata()) for line in ax.lines}

    @staticmethod
    def _series(name, values, labels=(0.0, 1.0, 2.0)):
        """A named Series over a float index called ``x``."""
        return pd.Series(values, index=pd.Index(labels, name="x"), name=name)

    def test_one_block_is_plotted_on_its_own_labels(self):
        """A vector of one block is plotted as its Series without the block level, next to a Series."""
        a = self._series("a", [1.0, 2.0, 3.0])
        b = self._series("b", [1.5, 2.5, 3.5])

        _, ax = plot_comparison(_block(a), b)

        lines = self._lines(ax)
        assert list(lines) == ["a", "b"]
        np.testing.assert_array_equal(lines["a"], a.values)
        np.testing.assert_array_equal(lines["b"], b.values)

    def test_vectors_are_plotted_by_their_data(self):
        """A Vector is plotted as its Series, over the level named by ``x``."""
        a = self._series("a", [1.0, 2.0, 3.0])

        _, ax = plot_comparison(_block(a), x="x")

        np.testing.assert_array_equal(next(iter(self._lines(ax).values())), a.values)

    @pytest.mark.parametrize(
        ("name", "x", "label"),
        [
            pytest.param("time", None, "time", id="index-name"),
            pytest.param(None, None, "index", id="unnamed"),
            pytest.param(5, None, "5", id="integer-name"),
            pytest.param("time", "other", "other", id="given"),
        ],
    )
    def test_x_label(self, name, x, label):
        """The x label is ``x`` if given, else the name of the index, else "index"."""
        idx = pd.Index([0.0, 1.0, 2.0], name=name)
        a = pd.Series([1.0, 2.0, 3.0], index=idx, name="a")

        _, ax = plot_comparison(a, x=x)

        assert ax.get_xlabel() == label

    def test_x_label_of_a_multiindex_is_its_level(self):
        """With a MultiIndex, ``x`` names the level to plot against, and the label."""
        a = self._series("a", [1.0, 2.0, 3.0])

        _, ax = plot_comparison(_block(a).to_series(), x="x")

        assert ax.get_xlabel() == "x"

    def test_x_that_repeats_across_rows_raises(self):
        """Several levels with ``x`` naming one of them would draw a zigzag: the error says to aggregate or choose another level."""
        index = pd.MultiIndex.from_product(
            [[0.0, 1.0, 2.0], ["u", "v"]], names=["x", "group"]
        )
        a = pd.Series(np.arange(6.0), index=index, name="a")

        with pytest.raises(
            ValueError, match=r"x='x' does not identify.*aggregate\.mean"
        ):
            plot_comparison(a, x="x")

    def test_a_level_that_identifies_the_rows_is_drawn(self):
        """The same series is drawn when ``x`` is the level that is unique to a row; one point for each row."""
        index = pd.MultiIndex.from_arrays(
            [[0.0, 1.0, 2.0, 3.0], ["u", "u", "v", "v"]], names=["x", "group"]
        )
        a = pd.Series(np.arange(4.0), index=index, name="a")

        _, ax = plot_comparison(a, x="x")

        np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0.0, 1.0, 2.0, 3.0])

    def test_an_aggregated_series_is_drawn(self):
        """Averaging over the other level first (``fips.aggregate.mean``) leaves one row for each x, which draws."""
        space = Space(
            {
                "a": pd.MultiIndex.from_product(
                    [[0.0, 1.0], ["u", "v"]], names=["x", "g"]
                )
            }
        )
        W = fips_aggregate.mean(space, by="x")
        mean = W @ Vector(np.array([1.0, 3.0, 5.0, 7.0]), space)

        _, ax = plot_comparison(mean, x="x")

        np.testing.assert_array_equal(ax.lines[0].get_ydata(), [2.0, 6.0])

    def test_unnamed_series_are_named_by_position(self):
        """A Series with no name is "series 1", "series 2" in the legend, not "0" and "1"."""
        index = pd.Index([0.0, 1.0, 2.0], name="x")
        first = pd.Series([1.0, 2.0, 3.0], index=index)
        second = pd.Series([1.5, 2.5, 3.5], index=index)
        named = pd.Series([2.0, 3.0, 4.0], index=index, name="c")

        _, ax = plot_comparison(first, named, second)

        assert list(self._lines(ax)) == ["series 1", "c", "series 3"]

    @pytest.mark.parametrize("kind", ["line", "bar"])
    def test_series_that_share_a_name_are_each_drawn(self, kind):
        """Two posteriors' estimates share their name: each is drawn with its own values and error, told apart by position in the legend."""
        index = pd.Index([0.0, 1.0, 2.0], name="x")
        a = pd.Series([1.0, 2.0, 3.0], index=index, name="estimate")
        b = pd.Series([1.5, 2.5, 3.5], index=index, name="estimate")

        _, ax = plot_comparison(a, b, errors=[np.ones(3), 2 * np.ones(3)], kind=kind)

        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            "estimate (1)",
            "estimate (2)",
        ]
        if kind == "line":
            np.testing.assert_array_equal(ax.lines[1].get_ydata(), b.values)
        else:
            heights = [p.get_height() for p in ax.patches]
            np.testing.assert_array_equal(heights, np.concatenate([a.values, b.values]))

    def test_truth_is_drawn_as_a_line(self):
        """The truth of a line plot is a dashed black line."""
        a = self._series("a", [1.0, 2.0, 3.0])
        truth = self._series("t", [1.1, 2.1, 3.1])

        _, ax = plot_comparison(a, truth=_block(truth))

        line = ax.lines[-1]
        assert line.get_label() == "truth"
        np.testing.assert_array_equal(line.get_ydata(), truth.values)
        assert line.get_color() == "black"
        assert line.get_linestyle() == "--"

    def test_truth_is_drawn_as_crosses_on_bars(self):
        """The truth of a bar plot is a cross above each bar."""
        a = self._series("a", [1.0, 2.0, 3.0], labels=["u", "v", "w"])
        truth = self._series("t", [1.1, 2.1, 3.1], labels=["u", "v", "w"])

        _, ax = plot_comparison(a, truth=truth)

        (crosses,) = ax.collections
        assert crosses.get_label() == "truth"
        np.testing.assert_array_equal(crosses.get_offsets()[:, 1], truth.values)

    @pytest.mark.parametrize(
        "wrap",
        [pytest.param(lambda e: e, id="series"), pytest.param(_block, id="vector")],
    )
    def test_truth_is_matched_by_label(self, wrap):
        """A truth in another order is drawn at its labels, on a line and on bars."""
        a = self._series("a", [1.0, 2.0, 3.0])
        truth = wrap(self._series("t", [10.0, 20.0, 30.0]).iloc[::-1])

        _, ax = plot_comparison(a, truth=truth)

        np.testing.assert_array_equal(ax.lines[-1].get_ydata(), [10.0, 20.0, 30.0])

        b = self._series("b", [1.0, 2.0, 3.0], labels=["u", "v", "w"])
        t = self._series("t", [10.0, 20.0, 30.0], labels=["u", "v", "w"]).iloc[::-1]
        _, ax = plot_comparison(b, truth=wrap(t))
        (crosses,) = ax.collections
        np.testing.assert_array_equal(crosses.get_offsets()[:, 1], [10.0, 20.0, 30.0])

    def test_a_truth_missing_a_label_raises(self):
        """A label of the series the truth has no value for is named."""
        a = self._series("a", [1.0, 2.0, 3.0])
        truth = self._series("t", [10.0, 20.0], labels=(0.0, 1.0))

        with pytest.raises(ValueError, match="truth has no value .*2.0"):
            plot_comparison(a, truth=truth)

    @pytest.mark.parametrize(
        "wrap",
        [
            pytest.param(lambda e: e, id="series"),
            pytest.param(_block, id="vector"),
            pytest.param(lambda e: e.to_frame(), id="dataframe"),
        ],
    )
    def test_errors_are_a_band_around_a_line(self, wrap):
        """An error given for a line plot shades the series plus and minus it."""
        a = self._series("a", [1.0, 2.0, 3.0])
        err = self._series("a", [0.5, 0.5, 0.5])

        _, ax = plot_comparison(a, errors=[wrap(err)])

        (band,) = ax.collections
        y = band.get_paths()[0].vertices[:, 1]
        assert y.min() == pytest.approx(0.5)
        assert y.max() == pytest.approx(3.5)

    @pytest.mark.parametrize(
        "wrap",
        [
            pytest.param(lambda e: e, id="series"),
            pytest.param(_block, id="vector"),
            pytest.param(lambda e: e.to_frame(), id="dataframe"),
        ],
    )
    def test_errors_are_bars_on_a_bar_plot(self, wrap):
        """An error given for a bar plot is the length of the whisker on each bar."""
        a = self._series("a", [1.0, 2.0, 3.0], labels=["u", "v", "w"])
        err = self._series("a", [0.5, 0.25, 0.125], labels=["u", "v", "w"])

        _, ax = plot_comparison(a, errors=[wrap(err)])

        (whiskers,) = ax.containers[0].lines[2]
        lengths = [seg[1, 1] - seg[0, 1] for seg in whiskers.get_segments()]
        np.testing.assert_allclose(lengths, 2 * err.values)

    def test_a_series_labeled_data_is_plotted_as_a_series(self):
        """A Series whose index has the label ``data`` is not unpacked as ``s.data``."""
        labels = ["data", "b", "c"]
        a = self._series("a", [1.0, 2.0, 3.0], labels=labels)

        _, ax = plot_comparison(a)

        assert [bar.get_height() for bar in ax.patches] == [1.0, 2.0, 3.0]

    def test_a_truth_labeled_data_is_plotted_as_a_series(self):
        """The truth is not unpacked as ``truth.data`` when its index has that label."""
        a = self._series("a", [1.0, 2.0, 3.0], labels=["data", "b", "c"])
        truth = self._series("t", [1.1, 2.1, 3.1], labels=["data", "b", "c"])

        _, ax = plot_comparison(a, truth=truth)

        (crosses,) = ax.collections
        np.testing.assert_array_equal(crosses.get_offsets()[:, 1], truth.values)

    def test_errors_labeled_data_are_plotted_as_a_series(self):
        """An error Series is not unpacked as ``err.data`` when its index has that label."""
        a = self._series("a", [1.0, 2.0, 3.0], labels=["data", "b", "c"])
        err = self._series("a", [0.5, 0.25, 0.125], labels=["data", "b", "c"])

        _, ax = plot_comparison(a, errors=[err])

        (whiskers,) = ax.containers[0].lines[2]
        lengths = [seg[1, 1] - seg[0, 1] for seg in whiskers.get_segments()]
        np.testing.assert_allclose(lengths, 2 * err.values)

    def test_errors_in_a_column_data_are_not_replaced_by_it(self):
        """The error is the column named like its series, not a column named ``data``."""
        labels = ["u", "v", "w"]
        a = self._series("a", [1.0, 2.0, 3.0], labels=labels)
        errors = pd.DataFrame(
            {"data": [9.0, 9.0, 9.0], "a": [0.5, 0.25, 0.125]},
            index=pd.Index(labels, name="x"),
        )

        _, ax = plot_comparison(a, errors=[errors])

        (whiskers,) = ax.containers[0].lines[2]
        lengths = [seg[1, 1] - seg[0, 1] for seg in whiskers.get_segments()]
        np.testing.assert_allclose(lengths, 2 * errors["a"].values)

    @staticmethod
    def _band(ax):
        """The lowest and highest y of the one shaded band on ``ax``."""
        (band,) = ax.collections
        y = band.get_paths()[0].vertices[:, 1]
        return y.min(), y.max()

    @pytest.mark.parametrize("position", [0, 1])
    def test_a_series_with_no_error_has_no_band(self, position):
        """A None error leaves its series bare; the other series keeps its band."""
        values = [[1.0, 2.0, 3.0], [11.0, 12.0, 13.0]]
        a, b = (self._series(n, v) for n, v in zip("ab", values, strict=True))
        err = self._series("sigma", [0.5, 0.25, 0.125])
        errors = [err if i == position else None for i in range(2)]

        _, ax = plot_comparison(a, b, errors=errors)

        low, high = self._band(ax)
        assert low == pytest.approx((np.array(values[position]) - err.values).min())
        assert high == pytest.approx((np.array(values[position]) + err.values).max())
        assert list(self._lines(ax)) == ["a", "b"]

    def test_a_bar_with_no_error_has_no_whiskers(self):
        """On a bar plot, only the series that has an error gets whiskers."""
        labels = ["u", "v", "w"]
        a = self._series("a", [1.0, 2.0, 3.0], labels=labels)
        b = self._series("b", [1.5, 2.5, 3.5], labels=labels)
        err = self._series("sigma", [0.5, 0.25, 0.125], labels=labels)

        _, ax = plot_comparison(a, b, errors=[None, err])

        (whiskers,) = ax.collections
        segments = whiskers.get_segments()
        lengths = [seg[1, 1] - seg[0, 1] for seg in segments]
        np.testing.assert_allclose(lengths, 2 * err.values)
        # the second series' bars sit 0.2 to the right of the first's
        np.testing.assert_allclose([seg[0, 0] for seg in segments], [0.2, 1.2, 2.2])

    def test_unnamed_series_keep_their_own_errors(self):
        """Without names the series are told apart by position, errors included."""
        idx = pd.Index([0.0, 1.0, 2.0], name="x")
        a = pd.Series([1.0, 2.0, 3.0], index=idx)
        b = pd.Series([11.0, 12.0, 13.0], index=idx)
        err = pd.Series([0.5, 0.5, 0.5], index=idx)

        _, ax = plot_comparison(a, b, errors=[None, err])

        assert self._band(ax) == pytest.approx((10.5, 13.5))

    @pytest.mark.parametrize("errors", [[None], [None, None], None])
    def test_no_errors_no_bands(self, errors):
        """None for every series is the same as no errors."""
        a = self._series("a", [1.0, 2.0, 3.0])
        b = self._series("b", [1.5, 2.5, 3.5])

        _, ax = plot_comparison(a, b, errors=errors)

        assert len(ax.collections) == 0
        assert list(self._lines(ax)) == ["a", "b"]

    def test_one_error_for_two_series(self):
        """The same error object can serve two series: each gets its own band."""
        a = self._series("a", [1.0, 2.0, 3.0])
        b = self._series("b", [11.0, 12.0, 13.0])
        err = self._series("sigma", [0.5, 0.5, 0.5])

        _, ax = plot_comparison(a, b, errors=[err, err])

        lows = [band.get_paths()[0].vertices[:, 1].min() for band in ax.collections]
        assert lows == pytest.approx([0.5, 10.5])

    @pytest.mark.parametrize(
        "wrap",
        [pytest.param(lambda e: e, id="series"), pytest.param(_block, id="vector")],
    )
    def test_errors_keep_their_name(self, wrap):
        """The error is renamed for plotting, but the one the caller passed is not."""
        a = self._series("a", [1.0, 2.0, 3.0])
        err = wrap(self._series("sigma", [0.5, 0.5, 0.5]))
        before = _unwrapped_name(err)

        plot_comparison(a, errors=[err])

        assert _unwrapped_name(err) == before == "sigma"

    def test_errors_frame_gains_no_name(self):
        """A DataFrame of errors is read for its columns and left as it was."""
        a = self._series("a", [1.0, 2.0, 3.0])
        errors = self._series("a", [0.5, 0.5, 0.5]).to_frame()

        plot_comparison(a, errors=[errors])

        assert not hasattr(errors, "name")


class TestErrorsAreMatchedByLabel:
    """The errors of ``plot_comparison`` are read by label, in any order (issue 165)."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        """Close every figure after a test."""
        plt = pytest.importorskip("matplotlib.pyplot")
        yield
        plt.close("all")

    # labels in an order that is neither sorted nor reversed; std of each label
    X = [3.0, 1.0, 2.0]
    STD = {3.0: 1.0, 1.0: 2.0, 2.0: 3.0}
    Y = {3.0: 10.0, 1.0: 20.0, 2.0: 30.0}
    C = ["c", "a", "b"]
    STD_C = {"c": 1.0, "a": 2.0, "b": 3.0}

    @staticmethod
    def _series(labels, values, name="s"):
        """A Series of ``values`` on the labels, an index called ``x``."""
        return pd.Series(values, index=pd.Index(labels, name="x"), name=name)

    @classmethod
    def _est(cls, labels, by_label):
        """The estimate: a Series on the labels, in their order."""
        return cls._series(labels, [by_label[k] for k in labels], name="est")

    @staticmethod
    def _band(ax):
        """The (lower, upper) edge of the band at each x of the line, by x."""
        (band,) = ax.collections
        v = band.get_paths()[0].vertices
        return {
            x: (v[v[:, 0] == x, 1].min(), v[v[:, 0] == x, 1].max())
            for x in set(v[:, 0])
        }

    @staticmethod
    def _bar_lengths(ax):
        """The length of the whisker on each bar, in the order of the bars."""
        (whiskers,) = ax.containers[0].lines[2]
        return [seg[1, 1] - seg[0, 1] for seg in whiskers.get_segments()]

    def _std_in_orders(self, labels, by_label):
        """The same standard deviations as Series, Vector and DataFrame, in other orders."""
        for order in (sorted(labels), list(reversed(labels)), list(labels)):
            series = self._series(order, [by_label[k] for k in order], name="est")
            yield series
            yield series.to_frame()
            yield Vector.from_series(series, block="flux")

    def test_a_series_of_errors_in_another_order_on_a_line(self):
        """The band of a line plot is each label's own, whatever the errors' order."""
        est = self._est(self.X, self.Y)
        for err in self._std_in_orders(self.X, self.STD):
            _, ax = plot_comparison(est, errors=[err])
            band = self._band(ax)
            for x in self.X:
                assert band[x] == pytest.approx(
                    (self.Y[x] - self.STD[x], self.Y[x] + self.STD[x])
                )

    def test_a_series_of_errors_in_another_order_on_bars(self):
        """The whisker of each bar is its own label's, whatever the errors' order."""
        y = {"c": 10.0, "a": 20.0, "b": 30.0}
        est = self._est(self.C, y)
        for err in self._std_in_orders(self.C, self.STD_C):
            _, ax = plot_comparison(est, errors=[err])
            np.testing.assert_allclose(
                self._bar_lengths(ax), [2 * self.STD_C[k] for k in self.C]
            )

    def test_the_order_of_the_errors_changes_nothing(self):
        """Errors in the series' order and in another give the same picture."""
        est = self._est(self.X, self.Y)
        std = self._est(self.X, self.STD)

        _, same = plot_comparison(est, errors=[std])
        _, other = plot_comparison(est, errors=[std.sort_index()])

        assert self._band(other) == self._band(same)

    @pytest.mark.parametrize("form", ["covariance", "operator"])
    def test_errors_from_a_matrix_on_a_reordered_space(self, form):
        """A covariance or an operator whose space is in another order is matched by label."""
        est = Vector.from_series(self._est(self.X, self.Y), block="flux")
        order = list(reversed(self.X))
        space = Space({"flux": pd.Index(order, name="x")})
        variances = np.array([self.STD[k] ** 2 for k in order])
        cov = Covariance.diagonal(variances, space)
        err = cov if form == "covariance" else Operator(cov.dense(), space, space)

        _, ax = plot_comparison(est, errors=[err])

        band = self._band(ax)
        for x in self.X:
            assert band[x] == pytest.approx(
                (self.Y[x] - self.STD[x], self.Y[x] + self.STD[x])
            )

        labels = Vector.from_series(
            self._est(self.C, {"c": 10.0, "a": 20.0, "b": 30.0}), block="flux"
        )
        space = Space({"flux": pd.Index(["b", "c", "a"], name="x")})
        variances = np.array([self.STD_C[k] ** 2 for k in ["b", "c", "a"]])
        cov = Covariance.diagonal(variances, space)
        err = cov if form == "covariance" else Operator(cov.dense(), space, space)

        _, ax = plot_comparison(labels, errors=[err])

        np.testing.assert_allclose(
            self._bar_lengths(ax), [2 * self.STD_C[k] for k in self.C]
        )

    def test_errors_of_several_blocks_are_matched_by_label(self):
        """With a block level too, a covariance on reordered blocks and labels is matched."""
        xv = pd.Index([1.0, 2.0], name="x")
        xu = pd.Index([3.0, 4.0], name="x")
        est = Vector([10.0, 20.0, 30.0, 40.0], Space({"v": xv, "u": xu}))  # v1 v2 u3 u4
        std = {("u", 3.0): 1.0, ("u", 4.0): 2.0, ("v", 1.0): 3.0, ("v", 2.0): 4.0}
        order = {"u": xu[::-1], "v": xv}  # u4 u3 v1 v2
        variances = [std[(b, k)] ** 2 for b, idx in order.items() for k in idx]

        cov = Covariance.diagonal(variances, Space(order))
        _, ax = plot_comparison(est, x="x", errors=[cov])

        (band,) = ax.collections
        lower = band.get_paths()[0].vertices[1:5, 1]
        np.testing.assert_allclose(lower, [10 - 3, 20 - 4, 30 - 1, 40 - 2])

    def test_a_plain_array_or_list_is_read_by_position(self):
        """An array has no labels: it is the series' order."""
        est = self._est(self.X, self.Y)

        for err in (np.array([1.0, 2.0, 3.0]), [1.0, 2.0, 3.0], (1.0, 2.0, 3.0)):
            _, ax = plot_comparison(est, errors=[err])
            band = self._band(ax)
            assert band[3.0] == pytest.approx((9.0, 11.0))
            assert band[1.0] == pytest.approx((18.0, 22.0))
            assert band[2.0] == pytest.approx((27.0, 33.0))

    def test_a_plain_array_of_the_wrong_length_raises(self):
        """An array is read by position, so it must be as long as the series."""
        est = self._est(self.X, self.Y)

        with pytest.raises(ValueError, match=r"errors\[0\] has 2 values for 3 points"):
            plot_comparison(est, errors=[np.array([1.0, 2.0])])

    @pytest.mark.parametrize("kind", ["line", "bar"])
    def test_errors_missing_a_label_raise(self, kind):
        """An error with no value for a label of the series names the label."""
        est = self._est(self.X, self.Y)
        std = self._series([1.0, 2.0], [2.0, 3.0])

        with pytest.raises(ValueError, match=r"errors\[0\] has no value .*3\.0"):
            plot_comparison(est, errors=[std], kind=kind)

    def test_errors_on_other_labels_raise(self):
        """Errors that share no label with the series raise, rather than get read by position."""
        est = self._est(self.C, {"c": 10.0, "a": 20.0, "b": 30.0})
        std = self._series(["u", "v", "w"], [1.0, 2.0, 3.0])
        space = Space({"flux": pd.Index(["u", "v", "w"], name="x")})

        for err in (std, Covariance.diagonal([1.0, 4.0, 9.0], space)):
            with pytest.raises(ValueError, match=r"errors\[0\] has no value .*'c'"):
                plot_comparison(est, errors=[err])

    def test_the_error_of_the_second_series_is_named_by_its_position(self):
        """The message says which of the errors is wrong."""
        a = self._est(self.X, self.Y)
        b = self._est(self.X, self.Y)
        std = self._series([1.0, 2.0], [2.0, 3.0])

        with pytest.raises(ValueError, match=r"errors\[1\]"):
            plot_comparison(a, b, errors=[None, std])

    def test_errors_for_labels_the_series_lacks_are_left_out(self):
        """An error with more labels than the series is cut to the series', as truth is."""
        est = self._est([2.0, 1.0], {1.0: 20.0, 2.0: 30.0})
        std = self._est(self.X, self.STD)

        _, ax = plot_comparison(est, errors=[std])

        band = self._band(ax)
        assert band[1.0] == pytest.approx((18.0, 22.0))
        assert band[2.0] == pytest.approx((27.0, 33.0))


def _taylor_problem(offset=True, prior_value=1.0):
    """A problem of 30 observations of 3 elements, with a background that varies from one observation to the next as its offset."""
    rng = np.random.default_rng(0)
    state = Space({"x": pd.Index(["a", "b", "c"], name="element")})
    obs_space = Space({"z": pd.RangeIndex(30, name="obs_id")})
    H = rng.uniform(0, 1, (30, 3))
    background = 50 + np.cumsum(rng.normal(0, 1, 30))
    z = H @ [1.0, 2.0, 0.5] + rng.normal(0, 0.3, 30)
    return fips.Problem(
        prior=Vector(np.full(3, prior_value), state),
        prior_cov=Covariance.diagonal(1.0, state),
        obs=Vector(z + background if offset else z, obs_space),
        obs_cov=Covariance.diagonal(0.09, obs_space),
        forward=Operator(H, obs_space, state),
        offset=Vector(background, obs_space) if offset else None,
    )


def _centered(values):
    """``values`` less their mean."""
    return values - values.mean()


class TestPlotTaylorDiagram:
    """Tests for plot_taylor_diagram."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        """Close every figure after a test."""
        plt = pytest.importorskip("matplotlib.pyplot")
        yield
        plt.close("all")

    @staticmethod
    def _points(ax):
        """The (angle, radius) of each point on ``ax``, by label."""
        return {
            line.get_label(): (float(line.get_xdata()[0]), float(line.get_ydata()[0]))
            for line in ax.lines
            if len(line.get_xdata())
        }

    def test_distance_to_the_observations_is_the_centered_rms_difference(self):
        """Each point's distance to the observations' point is its centered RMS difference, offset taken out."""
        problem = _taylor_problem()
        post = fips.solve(problem)
        c = problem.offset.values
        obs = problem.obs.values - c

        _, ax = plot_taylor_diagram({"run": post})

        points = self._points(ax)
        ref = points["observations"]
        assert ref[0] == 0.0
        np.testing.assert_allclose(ref[1], _centered(obs).std())
        for label, modeled in [
            ("_run prior", problem.predict(problem.prior).values - c),
            (
                next(k for k in points if k.startswith("run (")),
                post.modeled_obs.values - c,
            ),
        ]:
            theta, radius = points[label]
            distance = np.hypot(radius * np.cos(theta) - ref[1], radius * np.sin(theta))
            rms = np.sqrt(np.mean((_centered(modeled) - _centered(obs)) ** 2))
            np.testing.assert_allclose(distance, rms, rtol=1e-12)
            np.testing.assert_allclose(radius, _centered(modeled).std())
            np.testing.assert_allclose(
                np.cos(theta), np.corrcoef(obs, modeled)[0, 1], rtol=1e-12
            )

    def test_the_offset_is_taken_out(self):
        """With the background as the offset, the observations' point is the spread of the observations less it."""
        with_offset = _taylor_problem(offset=True)
        without = _taylor_problem(offset=False)

        _, ax = plot_taylor_diagram({"run": fips.solve(with_offset)})
        _, ax_without = plot_taylor_diagram({"run": fips.solve(without)})

        points, expected = self._points(ax), self._points(ax_without)
        assert points.keys() == expected.keys()
        for label, point in points.items():
            np.testing.assert_allclose(point, expected[label], rtol=1e-10)

    def test_the_legend_gives_each_run_its_mean_bias(self):
        """The legend gives the prior's and the posterior's mean bias, modeled minus observed."""
        problem = _taylor_problem(prior_value=0.0)
        post = fips.solve(problem)
        before = np.mean(problem.predict(problem.prior).values - problem.obs.values)
        after = np.mean(post.modeled_obs.values - problem.obs.values)

        fig, _ = plot_taylor_diagram({"run": post})

        (legend,) = fig.legends
        labels = [t.get_text() for t in legend.get_texts()]
        assert f"run ({before:+.2g} → {after:+.2g})" in labels
        assert "open: prior" in legend.get_title().get_text()

    def test_a_prior_is_open_and_a_posterior_filled_in_one_color(self):
        """The prior's marker is open, the posterior's filled, both in the run's color."""
        _, ax = plot_taylor_diagram({"run": fips.solve(_taylor_problem())})

        lines = {line.get_label(): line for line in ax.lines}
        prior = lines["_run prior"]
        post = next(v for k, v in lines.items() if k.startswith("run ("))
        assert prior.get_markerfacecolor() == "none"
        assert post.get_markerfacecolor() != "none"
        assert prior.get_color() == post.get_color()

    def test_runs_that_share_a_prior_have_their_own_shape(self):
        """Two runs on one point are told apart by shape, and a filled marker's face lets the one under it show."""
        post = fips.solve(_taylor_problem())

        _, ax = plot_taylor_diagram({"one": post, "two": post})

        lines = {line.get_label(): line for line in ax.lines}
        priors = [lines["_one prior"], lines["_two prior"]]
        assert priors[0].get_xydata().tolist() == priors[1].get_xydata().tolist()
        assert priors[0].get_marker() != priors[1].get_marker()
        posts = [v for k, v in lines.items() if k.startswith(("one (", "two ("))]
        assert posts[0].get_marker() != posts[1].get_marker()
        assert all(p.get_markerfacecolor()[3] < 1 for p in posts)

    def test_normalize_puts_the_observations_at_one(self):
        """Normalized, the observations sit at 1 and each radius and bias is divided by their standard deviation."""
        problem = _taylor_problem()
        post = fips.solve(problem)
        c = problem.offset.values
        s_o = (problem.obs.values - c).std()

        _, raw = plot_taylor_diagram({"run": post})
        _, ax = plot_taylor_diagram({"run": post}, normalize=True)

        points, raw_points = self._points(ax), self._points(raw)
        assert points["observations"][1] == pytest.approx(1.0)
        assert points["_run prior"][1] == pytest.approx(
            raw_points["_run prior"][1] / s_o
        )
        after = np.mean(post.modeled_obs.values - problem.obs.values) / s_o
        assert any(f"→ {after:+.2g})" in k for k in points)

    @pytest.mark.parametrize(
        ("scale", "expected"),
        [
            (
                1.0,
                ["observations", "centered RMS difference", "_test (-0.5)", "b (+1)"],
            ),
            (2.0, ["observations", "_test (-0.5)", "b (-1.5)"]),
        ],
        ids=["shared observations", "own observations"],
    )
    def test_a_name_that_starts_with_an_underscore_is_in_the_legend(
        self, scale, expected
    ):
        """A run named with a leading underscore is in the legend, and nothing else that is hidden is."""
        mpl = pytest.importorskip("matplotlib")
        if mpl.__version_info__ < (3, 10):
            pytest.skip(
                "matplotlib before 3.10 drops a legend label that starts with _"
            )
        obs = pd.Series([1.0, 2.0, 4.0, 3.0])

        fig, _ = plot_taylor_diagram(
            {"_test": (obs, obs * 0.8), "b": (obs * scale, obs + 1)}
        )

        assert [t.get_text() for t in fig.legends[0].get_texts()] == expected

    def test_a_pair_is_matched_by_label_and_has_no_prior(self):
        """A pair (observations, modeled) is matched by label, in any order, and drawn with one filled marker."""
        index = pd.Index(list("abcdef"), name="site")
        obs = pd.Series([1.0, 3.0, 2.0, 5.0, 4.0, 6.0], index=index)
        modeled = pd.Series([1.5, 2.5, 2.0, 4.0, 4.5, 7.0], index=index)

        _, ax = plot_taylor_diagram({"withheld": (obs, modeled.iloc[::-1])})

        points = self._points(ax)
        label = f"withheld ({np.mean(modeled - obs):+.2g})"
        assert set(points) == {"observations", label, "_withheld outline"}
        theta, radius = points[label]
        assert np.cos(theta) == pytest.approx(np.corrcoef(obs, modeled)[0, 1])
        assert radius == pytest.approx(modeled.std(ddof=0))

    def test_a_pair_of_vectors(self):
        """A pair of Vectors is drawn as its Series."""
        index = pd.Index(list("abcd"), name="site")
        obs = pd.Series([1.0, 3.0, 2.0, 5.0], index=index, name="z")
        modeled = pd.Series([1.5, 2.5, 2.0, 4.0], index=index, name="z")

        _, from_vectors = plot_taylor_diagram({"w": (_block(obs), _block(modeled))})
        _, from_series = plot_taylor_diagram({"w": (obs, modeled)})

        assert self._points(from_vectors) == self._points(from_series)

    def test_a_constant_model_sits_at_the_origin(self):
        """A modeled series with no spread (a zero prior) has no correlation and is drawn at radius 0."""
        index = pd.RangeIndex(4, name="obs_id")
        obs = pd.Series([1.0, 3.0, 2.0, 5.0], index=index)

        _, ax = plot_taylor_diagram({"flat": (obs, pd.Series(0.0, index=index))})

        assert self._points(ax)["flat (-2.8)"][1] == 0.0

    def test_negative_correlation_opens_the_half_circle(self):
        """A run correlated negatively with the observations is drawn on a half circle."""
        index = pd.RangeIndex(4, name="obs_id")
        obs = pd.Series([1.0, 3.0, 2.0, 5.0], index=index)

        _, ax = plot_taylor_diagram({"anti": (obs, -obs)})

        assert ax.get_thetamax() == pytest.approx(180.0)
        assert np.cos(self._points(ax)["anti (-5.5)"][0]) == pytest.approx(-1.0)

    def test_different_observations_get_a_point_each(self):
        """Runs on observations of different spread each get their own observations' point and no RMS arcs, unless normalized."""
        index = pd.RangeIndex(4, name="obs_id")
        obs = pd.Series([1.0, 3.0, 2.0, 5.0], index=index)
        runs = {"a": (obs, obs + 0.5), "b": (2 * obs, obs)}

        _, ax = plot_taylor_diagram(runs)
        _, normalized = plot_taylor_diagram(runs, normalize=True)

        points = self._points(ax)
        assert points["_a observations"][1] == pytest.approx(obs.std(ddof=0))
        assert points["_b observations"][1] == pytest.approx(2 * obs.std(ddof=0))
        assert not ax.collections
        assert normalized.collections
        legends = [
            [t.get_text() for t in fig.legends[0].get_texts()]
            for fig in (ax.figure, normalized.figure)
        ]
        assert "centered RMS difference" not in legends[0]
        assert "centered RMS difference" in legends[1]
        assert self._points(normalized)["observations"][1] == pytest.approx(1.0)

    @pytest.mark.parametrize(
        ("runs", "error", "match"),
        [
            pytest.param({}, ValueError, "runs is empty", id="empty"),
            pytest.param(
                {"x": [1.0, 2.0]}, TypeError, "give a Posterior or a pair", id="list"
            ),
            pytest.param(
                {
                    "x": (
                        pd.Series([1.0, 2.0], index=["a", "b"]),
                        pd.Series([1.0, 2.0], index=["a", "c"]),
                    )
                },
                ValueError,
                r"same labels; on one side only: .*'b'.*'c'|same labels; on one side only: .*b.*c",
                id="labels",
            ),
            pytest.param(
                {"x": (pd.Series([1.0, np.nan]), pd.Series([1.0, 2.0]))},
                ValueError,
                "NaN or infinite",
                id="nan",
            ),
            pytest.param(
                {"x": (pd.Series([1.0, 1.0]), pd.Series([1.0, 2.0]))},
                ValueError,
                "constant",
                id="constant-obs",
            ),
        ],
    )
    def test_bad_runs_raise(self, runs, error, match):
        """An empty mapping, a run of the wrong type, a pair with other labels or non-finite values, and constant observations raise."""
        with pytest.raises(error, match=match):
            plot_taylor_diagram(runs)

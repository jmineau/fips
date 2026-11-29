"""
Conventions that hold today but no test would catch if they stopped.

Each test uses the input from issue #313 that would expose the bug: a clock
change, a local-midnight cut, a padded time level, naive against aware labels,
geographic levels by name, latitude before longitude, and a missing time.
"""

import numpy as np
import pandas as pd
import pytest

import fips
from fips import Exponential, Space
from fips.covariance.distances import haversine_matrix


def _dst_hours():
    """
    Eight hourly instants across the spring-forward change in Denver.

    Built in UTC and converted, so the instants are unambiguous: the local
    clock jumps from 01:59 to 03:00 while the elapsed time stays one hour.
    """
    utc = pd.date_range("2024-03-10 06:00", periods=8, freq="h", tz="UTC")
    return utc, utc.tz_convert("America/Denver")


def test_time_kernel_measures_elapsed_time_not_wall_clock():
    utc, local = _dst_hours()
    hours = ((utc - utc[0]) / pd.Timedelta("1h")).to_numpy()
    expected = np.exp(-np.abs(hours[:, None] - hours[None, :]))

    C = Exponential("t", "1h").correlation(pd.DataFrame({"t": local}))

    np.testing.assert_allclose(C, expected, rtol=1e-12)
    # The wall clock skips 02:00; the elapsed hour is still one hour.
    assert local[3].hour - local[2].hour == 2
    assert expected[3, 2] == expected[1, 0]


def test_within_date_cuts_at_local_midnight_and_keeps_the_time_zone():
    _, local = _dst_hours()
    C = Exponential("t", "2h", within="t.date").correlation(pd.DataFrame({"t": local}))
    day = np.asarray(local.date)
    assert (C[day[:, None] != day[None, :]] == 0).all()
    # Inside a day the correlation is the ordinary elapsed-time one.
    same = day[:, None] == day[None, :]
    assert (C[same] > 0).all()


def test_grouper_bins_aware_time_at_local_midnight():
    _, local = _dst_hours()
    obs = fips.Vector.from_series(
        pd.Series(np.arange(8.0), index=pd.DatetimeIndex(local, name="obs_time")),
        block="obs",
    )
    W = fips.aggregate.mean(obs.space, by=pd.Grouper(level="obs_time", freq="D"))
    bins = W.rows.select("obs")
    assert isinstance(bins.dtype, pd.DatetimeTZDtype)
    assert str(bins.tz) == "America/Denver"
    assert len(bins) == 2
    assert [b.hour for b in bins] == [0, 0]
    assert bins[1].date() == local[1].date()


def test_space_keeps_the_dtype_of_a_time_aware_level_through_padding():
    _, local = _dst_hours()
    space = Space(
        {
            "flux": pd.DatetimeIndex(local, name="time"),
            "bias": pd.Index(["A"], name="site"),
        }
    )
    padded = space.select("flux")
    assert padded.dtype == local.dtype
    np.testing.assert_array_equal(padded.to_numpy(), local.to_numpy())


def test_naive_and_aware_labels_never_match():
    """Aligning a naive label with an aware one refuses and names both labels."""
    aware = pd.DatetimeIndex(["2024-03-10 06:00"], tz="UTC", name="t")
    naive = pd.DatetimeIndex(["2024-03-10 06:00"], name="t")
    va = fips.Vector([1.0], Space({"x": aware}))
    vn = fips.Vector([2.0], Space({"x": naive}))
    with pytest.raises(ValueError, match="do not have the same labels") as exc:
        va + vn
    assert "2024-03-10 06:00:00+0000" in str(exc.value)
    assert "2024-03-10 06:00:00')" in str(exc.value)


def test_kernel_reads_geographic_levels_by_name_not_position():
    """Levels named lat and lon are read by name, whichever comes first."""
    idx = pd.MultiIndex.from_product(
        [[-112.0, -111.5], [40.0, 40.5]], names=["lon", "lat"]
    )
    coords = pd.DataFrame(index=idx).reset_index()
    d = haversine_matrix(coords["lat"], coords["lon"])
    expected = np.exp(-d / 20.0)
    np.testing.assert_allclose(
        Exponential(["lat", "lon"], 20.0, metric="haversine").correlation(coords),
        expected,
    )
    np.testing.assert_allclose(
        Exponential(["lon", "lat"], 20.0, metric="haversine").correlation(coords),
        expected,
    )


def test_latitude_precedes_longitude_in_a_geographic_kernel():
    """With levels not named lat and lon, the first name is the latitude."""
    idx = pd.MultiIndex.from_product([[-112.0, -111.5], [40.0, 40.5]], names=["x", "y"])
    coords = pd.DataFrame(index=idx).reset_index()
    d = haversine_matrix(coords["y"], coords["x"])
    np.testing.assert_allclose(
        Exponential(["y", "x"], 20.0, metric="haversine").correlation(coords),
        np.exp(-d / 20.0),
    )


def test_a_missing_time_is_a_missing_label():
    t = pd.DatetimeIndex([pd.Timestamp("2024-01-01", tz="UTC"), pd.NaT], name="t")
    C = Exponential("t", "1h").correlation(pd.DataFrame({"t": t}))
    assert np.isnan(C[0, 1]) and np.isnan(C[1, 0]) and np.isnan(C[1, 1])
    assert C[0, 0] == 1.0

"""Tests for fips.covariance.distances: the distances between coordinates."""

import numpy as np
import pytest

from fips.covariance.distances import chordal_matrix, haversine_matrix


def test_haversine_matrix_shape():
    """Test that haversine_matrix returns correct shape."""
    lats = [40.0, 41.0, 42.0]
    lons = [-110.0, -111.0, -112.0]

    dist = haversine_matrix(lats, lons)
    assert dist.shape == (3, 3)
    assert np.allclose(np.diag(dist), 0.0)


def test_haversine_matrix_values():
    """Test haversine calculation against known roughly correct values."""
    # Distance between (0,0) and (0,1) deg at equator is ~111km
    lats = [0.0, 0.0]
    lons = [0.0, 1.0]

    dist = haversine_matrix(lats, lons)
    assert np.isclose(dist[0, 1], 111.19, atol=1.0)  # approx 111 km


def test_haversine_antipodal_points_are_half_the_circumference():
    """Exactly antipodal points are pi times the radius apart, never NaN (#108)."""
    rng = np.random.default_rng(0)
    lat = rng.uniform(-80, 80, 300)
    lon = rng.uniform(-180, 180, 300)
    lats = np.concatenate([lat, -lat])
    lons = np.concatenate([lon, np.where(lon > 0, lon - 180, lon + 180)])

    dist = haversine_matrix(lats, lons)
    assert not np.isnan(dist).any()
    np.testing.assert_allclose(np.diag(dist[:300, 300:]), np.pi * 6371.0, rtol=1e-6)


def test_haversine_input_validation():
    """Coordinates must be one-dimensional."""
    with pytest.raises(ValueError, match="1D"):
        haversine_matrix(np.array([[1, 2]]), np.array([3, 4]))


@pytest.mark.parametrize("matrix", [haversine_matrix, chordal_matrix])
@pytest.mark.parametrize("nlat, nlon", [(1, 3), (3, 1), (2, 3)])
def test_unequal_coordinate_lengths_raise(matrix, nlat, nlon):
    """Each point needs both coordinates, even when NumPy could broadcast one."""
    with pytest.raises(ValueError, match="lats and lons must have the same length"):
        matrix([40.0] * nlat, [-111.9] * nlon)


def test_chordal_matrix():
    """The chord through the Earth: shorter than the great circle, equal near zero."""
    lats, lons = [0.0, 0.0, 40.0, 40.001], [0.0, 90.0, -112.0, -112.0]
    chord, arc = chordal_matrix(lats, lons), haversine_matrix(lats, lons)
    assert chord.shape == (4, 4) and np.all(np.diag(chord) == 0.0)
    np.testing.assert_allclose(chord, chord.T)
    assert chord[0, 1] == pytest.approx(6371.0 * np.sqrt(2.0))
    assert chord[2, 3] == pytest.approx(arc[2, 3], rel=1e-9)
    assert (chord <= arc + 1e-9).all()
    with pytest.raises(ValueError, match="1D"):
        chordal_matrix([[0.0]], [[0.0]])


@pytest.mark.parametrize("matrix", [haversine_matrix, chordal_matrix])
def test_latitude_outside_90_raises(matrix):
    """Longitudes given as latitudes are an error, not a different distance."""
    with pytest.raises(ValueError, match=r"lats must hold latitudes in \[-90, 90\]"):
        matrix([500.0, 40.7], [0.0, 0.0])

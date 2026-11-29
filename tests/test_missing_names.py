"""A level the labels lack is a ValueError and a block the space lacks a KeyError, wherever it is asked for."""

import numpy as np
import pandas as pd
import pytest

import fips
from fips import Operator, Space, Vector
from fips.covariance import Exponential
from fips.methods.bounded import _resolve

FLUX = pd.MultiIndex.from_product(
    [pd.date_range("2020-01-01", periods=2), ["a", "b"]], names=["time", "site"]
)
OBS = pd.Index(["o1", "o2"], name="id")
STATE = Space({"flux": FLUX})
OBS_SPACE = Space({"co2": OBS})
VECTOR = Vector(np.ones(len(FLUX)), STATE)
H = Operator(np.ones((2, 4)), OBS_SPACE, STATE)
BLOCK = np.ones((2, 4))

LEVEL_LOOKUPS = {
    "covariance model": lambda: Exponential("nolevel", 1.0).with_std(1.0).build(STATE),
    "aggregate.sum": lambda: fips.aggregate.sum(STATE, by="nolevel"),
    "aggregate.mean": lambda: fips.aggregate.mean(STATE, by="nolevel"),
    "aggregate.offset_block": lambda: fips.aggregate.offset_block(STATE, "nolevel"),
}

BLOCK_LOOKUPS = {
    "Space.select": lambda: STATE.select("nope"),
    "Space.slice": lambda: STATE.slice("nope"),
    "Vector[]": lambda: VECTOR["nope"],
    "Operator[]": lambda: H["co2", "nope"],
    "Operator.from_blocks rows": lambda: Operator.from_blocks(
        {("nope", "flux"): BLOCK}, rows=OBS_SPACE, cols=STATE
    ),
    "Operator.from_blocks cols": lambda: Operator.from_blocks(
        {("co2", "nope"): BLOCK}, rows=OBS_SPACE, cols=STATE
    ),
    "aggregate.sum": lambda: fips.aggregate.sum(STATE, by="site", blocks="nope"),
    "aggregate.mean": lambda: fips.aggregate.mean(STATE, by="site", blocks=["nope"]),
    "aggregate.offset_block": lambda: fips.aggregate.offset_block(
        STATE, "site", blocks="nope"
    ),
    "bounded bounds": lambda: _resolve({"nope": 0.0}, STATE, "lower"),
}


@pytest.mark.parametrize("lookup", LEVEL_LOOKUPS.values(), ids=LEVEL_LOOKUPS)
def test_a_missing_level_is_a_value_error_naming_the_levels(lookup):
    with pytest.raises(ValueError, match="'nolevel'.*time.*site"):
        lookup()


@pytest.mark.parametrize("lookup", BLOCK_LOOKUPS.values(), ids=BLOCK_LOOKUPS)
def test_a_missing_block_is_a_key_error_naming_the_blocks(lookup):
    with pytest.raises(KeyError, match="'nope'.*(flux|co2)"):
        lookup()

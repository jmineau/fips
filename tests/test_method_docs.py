"""
The docs that list the methods agree with the registry of methods.

The registry (``fips.methods._METHODS``) and the ``Solution`` protocol are the
single source of which methods exist, what their options are and what a
method's solution may answer. Each place the docs name them must keep up:
these tests fail when a method, an option or an optional member is added
without its documentation.
"""

import dataclasses
import inspect
import re
from pathlib import Path

import pytest

import fips
from fips import posterior
from fips.methods import _METHODS

DOCS = Path(__file__).parents[1] / "docs"


def _doc(name):
    """Return the text of a docs file; skip only when the tests run without the docs folder, so a renamed file fails."""
    if not DOCS.is_dir():
        pytest.skip("the docs are not here")
    return (DOCS / name).read_text()


def test_available_methods_are_the_registry():
    """``available_methods`` is the registry's keys, in order."""
    assert fips.available_methods() == list(_METHODS)


@pytest.mark.parametrize("name", list(_METHODS))
def test_the_methods_guide_names_each_method(name):
    """The guide's table of methods has a row for each registered name."""
    assert f'``"{name}"``' in _doc("user_guide/methods.rst")


@pytest.mark.parametrize("name", list(_METHODS))
def test_the_reference_and_solve_name_each_options_class(name):
    """The reference page lists each options class, and ``solve`` points to it."""
    cls = _METHODS[name].options
    assert f"   {cls.__name__}\n" in _doc("reference/posterior.rst")
    assert f"{cls.__module__}.{cls.__name__}`" in inspect.getdoc(fips.solve)


@pytest.mark.parametrize("name", list(_METHODS))
def test_each_option_is_documented_in_its_class(name):
    """Each field of an options dataclass has an entry under Parameters in the class docstring."""
    cls = _METHODS[name].options
    doc = inspect.getdoc(cls)
    for field in dataclasses.fields(cls):
        assert re.search(rf"^[\w, ]*\b{field.name}\b[\w, ]* :", doc, re.M), field.name


def test_each_optional_member_a_posterior_reads_is_in_the_contract():
    """Each optional member ``Posterior`` reads from a solution is described in the ``Solution`` docstring."""
    source = inspect.getsource(posterior)
    read = set(
        re.findall(r'(?:getattr\(self\._solution,\s*|_optional\(\s*)"(\w+)"', source)
    )
    assert {"kept", "lengths", "stats", "at_bound"} <= read  # the scan finds them
    contract = inspect.getdoc(posterior.Solution)
    assert [name for name in sorted(read) if f"``{name}" not in contract] == []

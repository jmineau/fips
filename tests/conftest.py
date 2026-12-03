"""Shared test fixtures and utilities for FIPS tests."""

import os

# Force a non-interactive matplotlib backend before any test imports pyplot, so
# the visualization tests never reach for an interactive backend (e.g. TkAgg)
# that may be missing on CI runners -- this caused flaky `_tkinter.TclError`
# failures on the Windows runners. matplotlib reads MPLBACKEND when it first
# selects a backend, and the viz modules import pyplot lazily, so setting it
# here is sufficient. Set via env var (rather than `matplotlib.use`) to avoid
# importing matplotlib in conftest, preserving its optional-dependency status.
# `setdefault` lets a developer still override the backend locally.
os.environ.setdefault("MPLBACKEND", "Agg")

import pytest


def pytest_collection_modifyitems(items):
    """
    Ignore fips's own warnings in every test and docstring example.

    Many tests reach one on purpose and check its log line with caplog;
    tests/test_warnings.py checks the Python warning itself. The filter is a
    mark, read when a test runs, and not a ``filterwarnings`` line in
    pyproject.toml: pytest resolves those at startup, which imports fips
    before pytest-cov starts measuring, so every module-level line of fips
    (each ``def``, ``class`` and import) is reported as never run.
    """
    for item in items:
        item.add_marker(pytest.mark.filterwarnings("ignore::fips.FipsWarning"))


@pytest.fixture
def constructors(monkeypatch):
    """
    The names of the forms whose public constructor is called.

    The public constructors of ``DenseOperator``, ``SparseOperator``,
    ``DiagonalOperator`` and ``KroneckerOperator`` copy their input. fips builds
    the forms it computes without them (``_adopt``), so a test that runs fips's
    own steps expects the list to stay empty.
    """
    from fips.linalg import (
        DenseOperator,
        DiagonalOperator,
        KroneckerOperator,
        SparseOperator,
    )

    calls: list[str] = []
    for cls in (DenseOperator, SparseOperator, DiagonalOperator, KroneckerOperator):
        original = cls.__init__

        def spy(self, *args, _original=original, **kwargs):
            calls.append(type(self).__name__)
            _original(self, *args, **kwargs)

        monkeypatch.setattr(cls, "__init__", spy)
    return calls


@pytest.fixture(params=["whitened", "information"])
def analytic_form(request, monkeypatch):
    """
    Force the analytic method to factor in one form, and return its class.

    The method chooses the form by size (``fips.methods.analytic._choose``);
    this replaces that choice, so a test holds both forms to the same
    outputs whatever the size of its problem. The other form's ``factor``
    raises, so a test cannot pass by falling back to it. A test of the
    ``"variational"`` method, which factors in neither form, runs once.
    """
    from fips.methods import analytic

    callspec = getattr(request.node, "callspec", None)
    method = callspec.params.get("method") if callspec else None
    if method == "variational" and request.param == "information":
        pytest.skip("variational factors in neither form: one run covers it")
    forms = {"whitened": analytic.Whitened, "information": analytic.Information}
    form = forms[request.param]
    (other,) = (cls for cls in forms.values() if cls is not form)

    def refuse(problem, gamma):
        raise AssertionError(
            f"{other.__name__} factored a problem forced to {form.__name__}"
        )

    monkeypatch.setattr(analytic, "_choose", lambda problem: (form, "forced by a test"))
    monkeypatch.setattr(other, "factor", staticmethod(refuse))
    return form

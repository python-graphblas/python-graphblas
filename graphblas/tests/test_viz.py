import importlib
import inspect
import math
import warnings

import numpy as np
import pytest

from graphblas import Matrix, Vector, backend, dtypes, viz
from graphblas.core import _supports_udfs as supports_udfs


def _importorskip(*modnames):
    """Skip if a module is missing, or is installed but raises ImportError.

    ``pytest.importorskip`` does the second only with ``exc_type``, which is new in pytest 8.2.
    """
    for modname in modnames:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                importlib.import_module(modname)
        except ImportError as exc:
            pytest.skip(f"could not import {modname!r}: {exc}", allow_module_level=True)


_importorskip("matplotlib", "matplotlib.pyplot", "networkx", "scipy.sparse")

import matplotlib as mpl  # noqa: E402 isort:skip
import matplotlib.pyplot as plt  # noqa: E402 isort:skip
import networkx as nx  # noqa: E402 isort:skip


@pytest.fixture(autouse=True)
def _agg_backend():
    """Draw without a display."""
    prev = mpl.get_backend()
    plt.switch_backend("Agg")
    yield
    plt.close("all")
    plt.switch_backend(prev)


@pytest.fixture
def hv():
    """Skip unless viz.datashade can run."""
    _importorskip("pandas", "datashader", "holoviews", "hvplot", "bokeh")
    import holoviews

    return holoviews


@pytest.fixture
def A():
    return Matrix.from_coo([0, 0, 1, 2], [1, 2, 2, 0], [1.0, 2.0, 3.0, 4.0], nrows=3, ncols=3)


def test_spy(A):
    assert viz.spy(A, show=False).axes[0].lines
    assert viz.spy(A, show=False, centered=True).axes[0].lines
    fig = mpl.figure.Figure()
    assert viz.spy(A, show=False, figure=fig) is fig
    assert fig.axes[0].lines
    fig = mpl.figure.Figure()
    axes = fig.subplots()
    assert viz.spy(A, show=False, axes=axes) is fig
    assert axes.lines


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
@pytest.mark.parametrize("can_curve", [True, False])
def test_draw(monkeypatch, can_curve):
    draw_labels = nx.draw_networkx_edge_labels
    if not can_curve:
        # As in networkx 3.2
        monkeypatch.setattr(
            nx,
            "draw_networkx_edge_labels",
            lambda g, pos, edge_labels: draw_labels(g, pos, edge_labels=edge_labels),
        )
    elif "connectionstyle" not in inspect.signature(draw_labels).parameters:
        pytest.skip("needs networkx 3.3")
    viz.draw(Matrix.from_coo([0, 1, 1], [1, 0, 2], [10, 20, 30], nrows=3, ncols=3))
    positions = {text.get_text(): text.get_position() for text in plt.gca().texts}
    assert positions.keys() == {"0", "1", "2", "10", "20", "30"}
    # The weights of 0 -> 1 and 1 -> 0 are in different places if the edges are curved
    distance = math.dist(positions["10"], positions["20"])
    assert (distance > 0.001 * math.dist(positions["0"], positions["1"])) is can_curve


def test_draw_raises():
    with pytest.raises(TypeError, match="Can only draw a Matrix"):
        viz.draw(Vector.from_coo([0, 1, 2], [1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="square Matrix"):
        viz.draw(Matrix.from_coo([0, 1], [1, 0], [1.0, 2.0], nrows=2, ncols=5))


def test_datashade(hv, A):
    assert isinstance(viz.datashade(A), hv.core.dimension.Dimensioned)
    assert isinstance(viz.datashade(A, agg=["count", "sum"]), hv.Layout)
    assert isinstance(viz.datashade(A, agg=[["count", "sum"], ["min", "max"]]), hv.Layout)
    assert viz.datashade(A, agg=[]) is None
    for shape in [(0, 0), (3, 0), (0, 4)]:
        with pytest.raises(ValueError, match="with rows and columns"):
            viz.datashade(Matrix(float, *shape))


@pytest.mark.parametrize("values", [[1.0, 0.0], [True, False]])
def test_datashade_positions(hv, values):
    A = Matrix.from_coo([0, 2], [3, 1], values, nrows=3, ncols=4)
    image = viz.datashade(A, agg="sum")[()]  # This computes the image
    values = image.data[image.vdims[0].name]
    assert values.dims == ("row", "col")
    # Each pixel is centered on the position of its element
    np.testing.assert_array_equal(values.coords["row"], [0, 1, 2])
    np.testing.assert_array_equal(values.coords["col"], [0, 1, 2, 3])
    nan = np.nan
    expected = [[nan, nan, nan, 1], [nan, nan, nan, nan], [nan, 0, nan, nan]]
    np.testing.assert_array_equal(values, expected)


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("FC64", marks=pytest.mark.skipif("not dtypes._supports_complex")),
        pytest.param(
            np.dtype([("x", np.int32), ("y", np.int8)]),
            marks=pytest.mark.skipif(
                not supports_udfs and backend == "suitesparse-vanilla",
                reason="to build this Matrix needs binary.any, which vanilla has only with Numba",
            ),
        ),
    ],
)
@pytest.mark.parametrize("name", ["draw", "datashade"])
def test_values_that_cannot_be_drawn(name, dtype, request):
    if name == "datashade":
        request.getfixturevalue("hv")
    values = np.zeros(2, dtypes.lookup_dtype(dtype).np_type)
    A = Matrix.from_coo([0, 1], [1, 0], values, nrows=2, ncols=2)
    with pytest.raises(TypeError, match="booleans or real numbers"):
        getattr(viz, name)(A)

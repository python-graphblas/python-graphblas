import functools
import gc
import itertools
import re
import sys
import types
import weakref
from io import BytesIO, StringIO

import numpy as np
import pytest

import graphblas as gb
from graphblas import Matrix, Vector, dtypes
from graphblas.exceptions import GraphblasException, OutputIsReadonly

from .conftest import emscripten

try:
    import networkx as nx
except ImportError:  # pragma: no cover (import)
    nx = None

try:
    import scipy.sparse as ss
except ImportError:  # pragma: no cover (import)
    ss = None

try:
    import sparse
except ImportError:  # pragma: no cover (import)
    sparse = None

try:
    import awkward._v2 as ak
except ImportError:
    try:
        import awkward as ak
    except ImportError:  # pragma: no cover (import)
        ak = None

try:
    import fast_matrix_market as fmm
except ImportError:  # pragma: no cover (import)
    fmm = None

suitesparse = gb.backend == "suitesparse"


@pytest.fixture
def _scipy_mm_in_one_thread():
    """Under Pyodide, run scipy's Matrix Market reader and writer in one thread.

    By default they start threads, which Pyodide lacks; the installation guide says to do this.
    scipy.io registers them with threadpoolctl when it is imported, so import it first: a
    limit set before then does not reach them.
    """
    if emscripten:  # pragma: no cover (pyodide)
        threadpoolctl = pytest.importorskip("threadpoolctl")
        pytest.importorskip("scipy.io")
        with threadpoolctl.threadpool_limits(1):
            yield
    else:
        yield


@pytest.mark.skipif("not ss")
def test_vector_to_from_numpy():
    a = np.array([0.0, 2.0, 4.1])
    v = Vector.from_dense(a, 0)
    assert v.isequal(gb.Vector.from_coo([1, 2], [2.0, 4.1]), check_dtype=True)
    a2 = v.to_dense(0)
    np.testing.assert_array_equal(a, a2)

    csr = gb.io.to_scipy_sparse(v, "csr")
    assert csr.nnz == 2
    assert isinstance(csr, ss.sparray)
    assert csr.format == "csr"
    np.testing.assert_array_equal(csr.toarray(), np.array([[0.0, 2.0, 4.1]]))

    csc = gb.io.to_scipy_sparse(v, "csc")
    assert csc.nnz == 2
    assert isinstance(csc, ss.sparray)
    assert csc.format == "csc"
    np.testing.assert_array_equal(csc.toarray(), np.array([[0.0, 2.0, 4.1]]).T)

    # default to csr-like
    coo = gb.io.to_scipy_sparse(v, "coo")
    assert coo.shape == csr.shape
    assert isinstance(coo, ss.sparray)
    assert coo.format == "coo"
    assert coo.nnz == 2
    np.testing.assert_array_equal(coo.toarray(), np.array([[0.0, 2.0, 4.1]]))


@pytest.mark.skipif("not ss")
@pytest.mark.parametrize("a", [np.array([7, 0]), np.array([0, 0]), np.array([])])
def test_vector_to_from_numpy_correct_size(a):
    # Make sure we use the right size
    v = Vector.from_dense(a, 0)
    assert v.shape == a.shape
    b = v.to_dense(0)
    np.testing.assert_array_equal(a, b)
    csr = gb.io.to_scipy_sparse(v, "csr")
    np.testing.assert_array_equal(a[None, :], csr.toarray())
    csc = gb.io.to_scipy_sparse(v, "csc")
    np.testing.assert_array_equal(a[:, None], csc.toarray())


@pytest.mark.skipif("not ss")
def test_matrix_to_from_numpy():
    a = np.array([[1.0, 0.0], [2.0, 3.7]])
    M = Matrix.from_dense(a, 0)
    assert M.isequal(gb.Matrix.from_coo([0, 1, 1], [0, 0, 1], [1.0, 2.0, 3.7]), check_dtype=True)
    a2 = M.to_dense(0)
    np.testing.assert_array_equal(a, a2)

    for format in ["csr", "csc", "coo"]:
        sparse = gb.io.to_scipy_sparse(M, format)
        assert isinstance(sparse, ss.sparray)
        assert sparse.format == format
        assert sparse.nnz == 3
        np.testing.assert_array_equal(sparse.toarray(), a)
        M2 = gb.io.from_scipy_sparse(sparse)
        assert M.isequal(M2, check_dtype=True)

    with pytest.raises(ValueError, match="Invalid format"):
        gb.io.to_scipy_sparse(M, "bad format")


@pytest.mark.skipif("not nx or not ss")
def test_matrix_to_from_networkx():
    M = gb.Matrix.from_coo([0, 1, 1], [0, 0, 1], [1, 2, 3])
    G = gb.io.to_networkx(M)
    a = np.array([[1, 0], [2, 3]])
    G2 = nx.from_numpy_array(a, create_using=nx.DiGraph)
    assert G.number_of_edges() == G2.number_of_edges() == 3
    assert G.number_of_nodes() == G2.number_of_nodes() == 2
    np.testing.assert_array_equal(nx.to_numpy_array(G), a)

    # No weights
    G3 = gb.io.to_networkx(M, edge_attribute=None)
    a2 = np.array([[1, 0], [1, 1]])
    G4 = nx.from_numpy_array(a2, create_using=nx.DiGraph)
    assert G3.number_of_edges() == G4.number_of_edges() == 3
    assert G3.number_of_nodes() == G4.number_of_nodes() == 2
    np.testing.assert_array_equal(nx.to_numpy_array(G3), a2)

    M2 = gb.io.from_networkx(G, dtype=int)
    assert M.isequal(M2, check_dtype=True)
    # Check iso-value
    G = nx.DiGraph()
    edges = [
        (1, 2),
        (1, 3),
        # 2 is a dangling node
        (3, 1),
        (3, 2),
        (3, 5),
        (4, 5),
        (4, 6),
        (5, 4),
        (5, 6),
        (6, 4),
    ]
    G.add_edges_from(edges)
    G.add_node(0)
    M = gb.io.from_networkx(G, nodelist=range(7))
    if suitesparse:
        assert M.ss.is_iso
    rows, cols = zip(*edges, strict=True)
    expected = gb.Matrix.from_coo(rows, cols, 1)
    assert expected.isequal(M)
    # Test empty
    G = nx.DiGraph()
    with pytest.raises(nx.NetworkXError):
        gb.io.from_networkx(G)
    G.add_node(0)
    M = gb.io.from_networkx(G)
    assert M.nvals == 0
    assert M.shape == (1, 1)


@pytest.mark.skipif("not nx")
def test_to_networkx_keeps_rows_without_entries():
    # Nodes 1 and 4 have no edges, and the entries name the others in the order
    # 0, 3, 2: every row is still a node, in index order, so the round trip gives
    # back the same matrix.
    M = gb.Matrix.from_coo([2, 0, 3], [0, 3, 3], [5, 6, 7], nrows=5, ncols=5)
    G = gb.io.to_networkx(M)
    assert list(G) == [0, 1, 2, 3, 4]
    # The dtype is given so the round trip does not depend on the one inferred
    assert gb.io.from_networkx(G, dtype=M.dtype).isequal(M, check_dtype=True)
    G = gb.io.to_networkx(M, edge_attribute=None)
    assert list(G) == [0, 1, 2, 3, 4]
    assert sorted(G.edges) == [(0, 3), (2, 0), (3, 3)]
    assert len(gb.io.to_networkx(Matrix(int, 3, 3))) == 3


@pytest.mark.skipif("not nx")
def test_to_networkx_without_isolates():
    # The nodes are the indices with entries, still in index order, so the round
    # trip gives back the matrix without its empty rows and columns.
    M = gb.Matrix.from_coo([2, 0, 3], [0, 3, 3], [5, 6, 7], nrows=5, ncols=5)
    G = gb.io.to_networkx(M, create_isolates=False)
    assert list(G) == [0, 2, 3]
    expected = M[[0, 2, 3], [0, 2, 3]].new()
    assert gb.io.from_networkx(G, dtype=M.dtype).isequal(expected, check_dtype=True)
    G = gb.io.to_networkx(M, edge_attribute=None, create_isolates=False)
    assert list(G) == [0, 2, 3]
    assert sorted(G.edges) == [(0, 3), (2, 0), (3, 3)]
    assert len(gb.io.to_networkx(Matrix(int, 3, 3), create_isolates=False)) == 0
    # Too many rows to make each a node, as in a hypersparse matrix
    n = 2**60
    M = gb.Matrix.from_coo([5, n - 1], [n - 1, 5], [1, 2], nrows=n, ncols=n)
    with pytest.raises(ValueError, match="create_isolates=False"):
        gb.io.to_networkx(M)
    G = gb.io.to_networkx(M, create_isolates=False)
    assert list(G) == [5, n - 1]
    assert dict(G.edges) == {(5, n - 1): {"weight": 1}, (n - 1, 5): {"weight": 2}}


@pytest.mark.skipif("not nx")
def test_to_networkx_limits(monkeypatch):
    for create_isolates in [True, False]:
        with pytest.raises(ValueError, match="square"):
            gb.io.to_networkx(Matrix(int, 2, 3), create_isolates=create_isolates)
    monkeypatch.setattr(gb.io._networkx, "_MAX_ISOLATES", 4)
    assert len(gb.io.to_networkx(Matrix(int, 4, 4))) == 4
    with pytest.raises(ValueError, match="create_isolates=False"):
        gb.io.to_networkx(Matrix(int, 5, 5))
    assert len(gb.io.to_networkx(Matrix(int, 5, 5), create_isolates=False)) == 0


def _nx_graph_classes():
    return [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph] if nx else []


_NX_LABELS = {
    "0 to n - 1": range(6),
    "far apart": [10**12 * (i - 3) for i in range(6)],
    "beyond 64 bits": [2**64 + i for i in range(6)],
    "strings": [f"n{i}" for i in range(6)],
    "ints and a string": [0, 1, 2, "three", 4, 5],
}


@pytest.mark.skipif("not nx or not ss")
@pytest.mark.parametrize("graph_cls", _nx_graph_classes())
@pytest.mark.parametrize("labels", _NX_LABELS)
@pytest.mark.parametrize("equal_weights", [False, True])
def test_from_networkx_matches_scipy(graph_cls, labels, equal_weights):
    # A graph is read from its adjacency and a view from its edges. Both give the same
    # Matrix as nx.to_scipy_sparse_array.
    a, b, c, d, e, f = _NX_LABELS[labels]
    wts = [2.5] * 7 if equal_weights else [3, -1.5, 4, 1, 5, 9, 2]
    G = graph_cls()
    G.add_node(f)  # an isolated node
    edges = [(a, a), (a, b), (b, c), (c, d), (d, d), (b, e), (c, b)]
    G.add_weighted_edges_from([(u, v, wt) for (u, v), wt in zip(edges, wts, strict=True)])
    if not equal_weights:
        G.add_edge(e, a)  # no weight
        G.add_weighted_edges_from([(a, b, 0.5), (d, d, 8)])  # parallel edges of a multigraph
    view = nx.subgraph_view(G)
    assert type(G._adj) is dict
    assert type(view._adj) is not dict
    for nodelist in [None, [f, e, d, c, b, a], [e, b, c], [b, d], [f]]:
        for weight in [None, "weight", "absent"]:
            for dtype in [None, "float32"]:
                sp = nx.to_scipy_sparse_array(G, nodelist=nodelist, dtype=dtype, weight=weight)
                if sp.dtype == np.int32:  # pragma: no cover (32-bit)
                    # NumPy's default integer there, but Python ints make INT64 for us
                    sp = sp.astype(np.int64)
                expected = gb.io.from_scipy_sparse(sp)
                for H in [G, view]:
                    M = gb.io.from_networkx(H, nodelist=nodelist, dtype=dtype, weight=weight)
                    assert M.isequal(expected, check_dtype=True)
                    if suitesparse and M.nvals > 0 and not G.is_multigraph():
                        assert M.ss.is_iso == expected.ss.is_iso


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize("weight", [None, "weight"])
def test_from_networkx_view_with_a_one_sided_edge_filter(weight):
    # The filter shows the edge 1 - 2 from node 1 only. The edge is still in the
    # view's edges, so it is stored in both directions.
    V = nx.subgraph_view(nx.path_graph(3), filter_edge=lambda u, v: u < v)
    assert 0 not in V[1]
    M = gb.io.from_networkx(V, weight=weight)
    expected = gb.Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], 1, nrows=3, ncols=3)
    assert M.isequal(expected, check_dtype=True)


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize(("wt", "dtype"), [(np.inf, None), (1e308, None), (5, "uint8")])
def test_from_networkx_undirected_selfloop_keeps_its_weight(wt, dtype):
    # Summing wt + wt - wt on the diagonal, as nx.to_scipy_sparse_array does, gives nan
    # for inf and inf for 1e308, and raises for an unsigned dtype.
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 1, wt)])
    expected = gb.Matrix.from_coo([0, 1, 1], [1, 0, 1], [1, 1, wt], dtype=dtype)
    for H in [G, nx.subgraph_view(G)]:
        M = gb.io.from_networkx(H, dtype=dtype)
        assert M.isequal(expected, check_dtype=True)


@pytest.mark.skipif("not nx")
def test_from_networkx_keeps_the_sign_of_zero():
    # -0.0 equals 0.0, but they must not be stored as one iso value
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 0.0), (1, 2, -0.0)])
    assert np.signbit(gb.io.from_networkx(G).to_coo()[2]).tolist() == [False, True]


@pytest.mark.skipif("not nx")
def test_from_networkx_int_and_float_nodes():
    # The node 2.5 is not the node 2, and the neighbor 2.0 is
    G = nx.Graph()
    G.add_edges_from([(0, 2.5), (0, 1), (1, 2.0)])
    M = gb.io.from_networkx(G, nodelist=[0, 1, 2])
    expected = gb.Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], 1, nrows=3, ncols=3)
    assert M.isequal(expected, check_dtype=True)


@pytest.mark.skipif("not nx")
def test_from_networkx_without_scipy(monkeypatch):
    # ``import scipy`` raises ImportError while its sys.modules entry is None
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.sparse", None)
    G = nx.MultiDiGraph()
    G.add_weighted_edges_from([(0, 1, 2.0), (0, 1, 3.0), (1, 1, 4.0), (1, 1, 0.5)])
    expected = gb.Matrix.from_coo([0, 1], [1, 1], [5.0, 4.5])
    assert gb.io.from_networkx(G).isequal(expected, check_dtype=True)


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize(
    ("weights", "got"),
    [
        ([[1, 2], [3, 4]], "arrays of shape (2,)"),
        (["a", "b"], "dtype <U1"),
        ([2**70, 1], "dtype object"),
        ([None, 1], "dtype object"),
        ([np.float16(1.5), np.float16(2)], "dtype float16"),
    ],
)
def test_from_networkx_rejects_weights_a_matrix_cannot_hold(weights, got):
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, weights[0]), (1, 2, weights[1])])
    with pytest.raises(ValueError, match=re.escape(f"attribute 'weight' gives {got}")) as info:
        gb.io.from_networkx(G)
    # Let the garbage collector clear the error with the variables of from_networkx. This
    # crashed Pyodide when one of them was an operator.methodcaller.
    cycle = [info.value]
    cycle.append(cycle)
    del cycle, info
    gc.collect()


@pytest.mark.skipif("not nx")
def test_from_networkx_rejects_udt_dtype():
    # numpy would read the two weights as one FP64[2] value
    G = nx.path_graph(3)
    with pytest.raises(ValueError, match="not the UDT"):
        gb.io.from_networkx(G, dtype="FP64[2]")


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize(
    ("nodelist", "message"),
    [
        ([], "nodelist has no nodes"),
        ([0, 0, 5], "Node 5 in nodelist is not in G"),
        ([0, 1, 0], "nodelist contains duplicates."),
    ],
)
def test_from_networkx_rejects_bad_nodelist(nodelist, message):
    with pytest.raises(nx.NetworkXError, match=message):
        gb.io.from_networkx(nx.path_graph(3), nodelist=nodelist)


@pytest.mark.skipif("not ss")
@pytest.mark.usefixtures("_scipy_mm_in_one_thread")
@pytest.mark.parametrize("engine", ["auto", "scipy", "fmm"])
def test_mmread_mmwrite(engine):
    if engine == "fmm" and fmm is None:  # pragma: no cover (import)
        pytest.skip("needs fast_matrix_market")
    try:
        # Importing this module evaluates ``pytest.mark.thread_unsafe``, which
        # fails unless the marker is registered; see the ``markers`` entry in
        # pyproject.toml.
        from scipy.io.tests import test_mmio
    except ImportError:
        # Test files are mysteriously missing from some conda-forge builds
        pytest.skip("scipy.io.tests.test_mmio unavailable :(")

    p31 = 2**31
    p63 = 2**63
    m31 = -p31
    m63 = -p63
    p311 = p31 - 1
    p312 = p31 - 2
    p631 = p63 - 1
    m631 = m63 + 1
    m632 = m63 + 2

    # Use example Matrix Market files from scipy
    examples = {
        "_32bit_integer_dense_example": (
            False,
            Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [p311, p311, p312, p312]),
        ),
        "_32bit_integer_sparse_example": (
            False,
            Matrix.from_coo([0, 1], [0, 1], [p311, p312]),
        ),
        "_64bit_integer_dense_example": (
            False,
            Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [p31, m31, m632, p631]),
        ),
        "_64bit_integer_sparse_general_example": (
            False,
            Matrix.from_coo([0, 0, 1], [0, 1, 1], [p31, p631, p631]),
        ),
        "_64bit_integer_sparse_symmetric_example": (
            False,
            Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [p31, m631, m631, p631]),
        ),
        "_64bit_integer_sparse_skew_example": (
            False,
            Matrix.from_coo([0, 0, 1, 1], [0, 1, 0, 1], [p31, m631, p631, p631]),
        ),
        "_over64bit_integer_dense_example": (True, None),
        "_over64bit_integer_sparse_example": (True, None),
        "_general_example": (
            False,
            Matrix.from_coo(
                [0, 0, 1, 2, 3, 3, 3, 4],
                [0, 3, 1, 2, 1, 3, 4, 4],
                [1, 6, 10.5, 0.015, 250.5, -280, 33.32, 12],
            ),
        ),
        "_skew_example": (
            False,
            Matrix.from_coo(
                [0, 1, 1, 2, 3, 3, 3, 4, 4],
                [0, 1, 3, 2, 1, 3, 4, 3, 4],
                [1, 10.5, -250.5, 0.015, 250.5, -280, 0, 0, 12],
            ),
        ),
        "_symmetric_example": (
            False,
            Matrix.from_coo(
                [0, 1, 1, 2, 3, 3, 3, 4, 4],
                [0, 1, 3, 2, 1, 3, 4, 3, 4],
                [1, 10.5, 250.5, 0.015, 250.5, -280, 8, 8, 12],
            ),
        ),
        "_symmetric_pattern_example": (
            False,
            Matrix.from_coo(
                [0, 1, 1, 2, 3, 3, 3, 4, 4],
                [0, 1, 3, 2, 1, 3, 4, 3, 4],
                [1, 1, 1, 1, 1, 1, 1, 1, 1],
            ),
        ),
        "_empty_lines_example": (
            False,
            Matrix.from_coo(
                [0, 0, 1, 2, 3, 3, 3, 4],
                [0, 3, 1, 2, 1, 3, 4, 4],
                [1, 6, 10.5, 0.015, 250.5, -280, 33.32, 12],
            ),
        ),
    }
    if dtypes._supports_complex:
        examples["_hermitian_example"] = (
            False,
            Matrix.from_coo(
                [0, 1, 1, 2, 3, 3, 3, 4, 4],
                [0, 1, 3, 2, 1, 3, 4, 3, 4],
                [1, 10.5, 250.5 - 22.22j, 0.015, 250.5 + 22.22j, -280, -33.32j, 33.32j, 12],
            ),
        )
    success = 0
    for example, (over64, expected) in examples.items():
        if not hasattr(test_mmio, example):  # pragma: no cover
            continue
        mm_in = StringIO(getattr(test_mmio, example))
        if over64:
            with pytest.raises((OverflowError, ValueError)):
                # fast_matrix_market v1.4.5 raises ValueError instead of OverflowError
                M = gb.io.mmread(mm_in, engine)
        else:
            M = gb.io.mmread(mm_in, engine)
            if not M.isequal(expected):  # pragma: no cover (debug)
                print(example)
                print("Expected:")
                print(expected)
                print("Got:")
                print(M)
                raise AssertionError("Matrix M not as expected.  See print output above")
            mm_out = BytesIO()
            gb.io.mmwrite(mm_out, M, engine)
            mm_out.flush()
            mm_out.seek(0)
            mm_out_str = b"".join(mm_out.readlines()).decode()
            mm_out.seek(0)
            M2 = gb.io.mmread(mm_out, engine)
            if not M2.isequal(expected):  # pragma: no cover (debug)
                print(example)
                print("Expected:")
                print(expected)
                print("Got:")
                print(M2)
                print("Matrix Market file:")
                print(mm_out_str)
                raise AssertionError("Matrix M2 not as expected.  See print output above")
        success += 1
    assert success > 0


@pytest.mark.skipif("not ss")
@pytest.mark.usefixtures("_scipy_mm_in_one_thread")
def test_mmread_asks_scipy_for_a_sparse_array(monkeypatch):
    """``mmread`` passes ``spmatrix=False`` to scipy unless the caller passes it.

    scipy's default for ``spmatrix`` is changing, so graphblas sets it. This test
    uses no scipy example files, which some conda-forge builds lack.
    """
    import inspect

    import scipy.io as sio

    if "spmatrix" not in inspect.signature(sio.mmread).parameters:  # pragma: no cover (old scipy)
        pytest.skip("scipy too old to accept spmatrix=")

    seen = []
    real = sio.mmread

    @functools.wraps(real)  # keep the signature the caller inspects
    def spy(source, **kwargs):
        seen.append(kwargs)
        return real(source, **kwargs)

    monkeypatch.setattr(sio, "mmread", spy)
    mm = StringIO("%%MatrixMarket matrix coordinate real general\n2 2 2\n1 1 3.0\n2 2 4.0\n")
    M = gb.io.mmread(mm)

    assert seen == [{"spmatrix": False}]
    assert M.isequal(Matrix.from_coo([0, 1], [0, 1], [3.0, 4.0]))

    # An explicit value wins: the guard only fills in a default.
    seen.clear()
    mm.seek(0)
    gb.io.mmread(mm, spmatrix=True)
    assert seen == [{"spmatrix": True}]


@pytest.mark.skipif("not ss")
def test_from_scipy_sparse_needs_two_dimensions():
    with pytest.raises(ValueError, match="must have 2 dimensions, not 1"):
        gb.io.from_scipy_sparse(ss.coo_array(np.array([0, 1, 2])))


@pytest.mark.skipif("not ss")
def test_from_scipy_sparse_duplicates():
    a = ss.coo_array(([1, 2, 3, 4], ([0, 1, 2, 2], [2, 1, 0, 0])))
    np.testing.assert_array_equal(a.toarray(), np.array([[0, 0, 1], [0, 2, 0], [7, 0, 0]]))
    with pytest.raises(ValueError, match="Duplicate indices found"):
        gb.io.from_scipy_sparse(a)
    a2 = gb.io.from_scipy_sparse(a, dup_op=gb.binary.plus)
    expected = gb.Matrix.from_coo([0, 1, 2], [2, 1, 0], [1, 2, 7])
    assert a2.isequal(expected)


@pytest.mark.skipif("not ss")
@pytest.mark.parametrize("format", ["csr", "csc"])
def test_from_scipy_sparse_compressed_duplicates(format):
    # Outside canonical format, an index may repeat within a row (column). Regression:
    # importing the arrays unchanged made an invalid Matrix (nvals 4, two entries at one
    # position).
    cls, shape = (ss.csr_array, (2, 3)) if format == "csr" else (ss.csc_array, (3, 2))
    a = cls(([1, 2, 3, 4], [1, 1, 0, 2], [0, 3, 4]), shape=shape)
    assert not a.has_canonical_format
    with pytest.raises(ValueError, match="Duplicate indices found"):
        gb.io.from_scipy_sparse(a)
    A = gb.io.from_scipy_sparse(a, dup_op=gb.binary.plus)
    assert A.nvals == 3
    np.testing.assert_array_equal(A.to_dense(fill_value=0), a.toarray())
    A = gb.io.from_scipy_sparse(a, dup_op=gb.binary.min)
    expected = np.array([[3, 1, 0], [0, 0, 4]])
    if format == "csc":
        expected = expected.T
    np.testing.assert_array_equal(A.to_dense(fill_value=0), expected)
    # Unsorted but distinct indices need no dup_op
    b = cls(([1, 2, 3], [2, 1, 0], [0, 3, 3]), shape=shape)
    assert not b.has_canonical_format
    B = gb.io.from_scipy_sparse(b)
    np.testing.assert_array_equal(B.to_dense(fill_value=0), b.toarray())


def _stored_by_col(A):
    ptr = gb.core.ffi.new("int32_t*")
    lib = gb.core.lib
    assert lib.GrB_Matrix_get_INT32(A.gb_obj[0], ptr, lib.GrB_STORAGE_ORIENTATION_HINT) == 0
    return ptr[0] == lib.GrB_COLMAJOR


@pytest.mark.skipif("not ss")
@pytest.mark.parametrize("global_format", [None, "by_col"])
def test_from_scipy_sparse_empty_compressed_orientation(global_format):
    """A csr array returns a Matrix stored by row, and a csc array by column, empty or not.

    This is for arrays in scipy's canonical format, as these are; others are built from coo.
    The test fails if an empty array returns ``Matrix(dtype, nrows, ncols)``. That Matrix is
    stored in the global format, which is by row by default (wrong for csc) and by column
    under a by-column global format (wrong for csr).
    """
    if global_format is not None:
        if gb.backend != "suitesparse":
            pytest.skip("the global format is in gb.ss")
        prev = gb.ss.config["format"]
        gb.ss.config["format"] = global_format
    try:
        for cls, by_col in [(ss.csr_array, False), (ss.csc_array, True)]:
            for a in [cls((3, 4)), cls((0, 0)), cls(np.eye(3, 4))]:
                A = gb.io.from_scipy_sparse(a)
                assert A.shape == a.shape
                assert A.nvals == a.nnz
                assert _stored_by_col(A) is by_col
    finally:
        if global_format is not None:
            gb.ss.config["format"] = prev


@pytest.mark.skipif("not ss")
@pytest.mark.parametrize("format", ["csr", "csc", "coo"])
def test_from_scipy_sparse_keeps_signed_zeros(format):
    """Values that compare equal but differ in their bits keep their bits.

    On suitesparse, the csr and csc imports store values that are all the same as one iso
    value. The test fails if they treat ``0.0`` and ``-0.0`` as the same value.
    """
    cases = [([0.0, -0.0], False), ([-0.0, 0.0], False), ([-0.0, -0.0], True)]
    if dtypes._supports_complex:
        cases.append(([0j, complex(0, -0.0)], False))
    for data, iso in cases:
        a = ss.coo_array((np.array(data), ([0, 1], [0, 1])), shape=(2, 2)).asformat(format)
        A = gb.io.from_scipy_sparse(a)
        _, _, values = A.to_coo()
        np.testing.assert_array_equal(np.signbit(values.real), np.signbit(np.real(data)))
        np.testing.assert_array_equal(np.signbit(values.imag), np.signbit(np.imag(data)))
        if suitesparse and format != "coo":  # only the csr and csc imports look for iso
            assert A.ss.is_iso is iso
    # Values with the same bits, NaNs included, are one iso value
    a = ss.coo_array((np.full(3, np.nan), ([0, 1, 2], [0, 1, 2])), shape=(3, 3))
    A = gb.io.from_scipy_sparse(a.asformat(format))
    assert np.isnan(A.to_coo()[2]).all()
    if suitesparse and format != "coo":
        assert A.ss.is_iso


# SuiteSparse 10 can read scipy's arrays in place
can_borrow = suitesparse and hasattr(gb.core.lib, "GxB_load_Matrix_from_Container")


@pytest.mark.skipif("not ss")
@pytest.mark.skipif("not can_borrow")
@pytest.mark.parametrize("format", ["csr", "csc"])
@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
def test_from_scipy_sparse_in_place(format, index_dtype):
    lib = gb.core.lib
    cls = getattr(ss, f"{format}_array")
    for dtype, shape in itertools.product([bool, np.int8, np.float64], [(3, 4), (0, 5), (5, 0)]):
        a = cls(np.arange(shape[0] * shape[1]).reshape(shape) % 3, dtype=dtype)
        a.indptr = a.indptr.astype(index_dtype)
        a.indices = a.indices.astype(index_dtype)
        for copy in [False, None]:
            A = gb.io.from_scipy_sparse(a, copy=copy)
            assert A.isequal(gb.io.from_scipy_sparse(a), check_dtype=True)
            assert A.ss.format.startswith(format)
            info = lib.GxB_Matrix_fprint(A.gb_obj[0], b"A", lib.GxB_SILENT, gb.core.NULL)
            assert info == lib.GrB_SUCCESS
    a = cls([[1.0, 0], [2, 3]])
    A = gb.io.from_scipy_sparse(a, copy=False, name="A")
    B = gb.io.from_scipy_sparse(a)
    assert A.name == "A"
    a.data[0] = 10
    assert A[0, 0].new() == 10
    assert B[0, 0].new() == 1
    # The Matrix keeps the arrays alive, and only as long as it needs them
    refs = [weakref.ref(x if x.base is None else x.base) for x in (a.indptr, a.indices, a.data)]
    del a
    gc.collect()
    assert all(ref() is not None for ref in refs)
    del A
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.skipif("not ss")
def test_from_scipy_sparse_cannot_read_in_place():
    a = ss.csr_array([[1.0, 0, 2], [0, 3, 0]])
    unsorted = ss.csr_array(([2.0, 1, 3], [2, 0, 1], [0, 2, 3]))
    strided = a.copy()
    strided.data = np.repeat(a.data, 2)[::2]
    for b, match in [
        (a.tocoo(), "only csr and csc"),
        (unsorted, "not sorted, or repeat"),
        (strided, "not all contiguous"),
    ]:
        if not can_borrow:
            match = "always copies|10.0 or later"
        with pytest.raises(ValueError, match=match):
            gb.io.from_scipy_sparse(b, copy=False)
        A = gb.io.from_scipy_sparse(b, copy=None)
        A[0, 1] = 4  # a copy is not read-only
        np.testing.assert_array_equal(A.to_dense(fill_value=0), [[1, 4, 2], [0, 3, 0]])


@pytest.mark.skipif("not ss")
@pytest.mark.skipif("not can_borrow")
def test_from_scipy_sparse_in_place_is_read_only():
    a = ss.csr_array([[1.0, 0], [2, 3]])
    original = a.copy()
    A = gb.io.from_scipy_sparse(a, copy=False)
    B = Matrix.from_dense([[1.0, 2], [3, 4]])

    def setitem():
        A[0, 0] = 5

    def delitem():
        del A[0, 0]

    for write in [
        setitem,
        delitem,
        lambda: A(B.S, accum=gb.binary.plus) << B,
        lambda: A.resize(3, 3),
        lambda: A.ss.config.__setitem__("format", "by_col"),
        A.ss.unpack,
        lambda: A.ss.pack_csr(**B.ss.export("csr")),
        # NumPy would free scipy's arrays
        lambda: A.ss.export("csr", give_ownership=True),
        lambda: A.ss.export("coor", give_ownership=True),
    ]:
        with pytest.raises(OutputIsReadonly, match="reads arrays it does not own"):
            write()
        assert (gb.io.to_scipy_sparse(A) != original).nnz == 0
        assert (a != original).nnz == 0
    C = A.dup()
    C[0, 0] = 5
    A.clear()
    A[0, 0] = 5
    assert (a != original).nnz == 0


@pytest.mark.skipif("not ss")
@pytest.mark.parametrize("format", ["csr_array", "csc_array"])
def test_from_scipy_sparse_invalid(format):
    """Scipy accepts these changes to its arrays, but they would make an invalid Matrix."""

    def change(attr, index, value):
        a = getattr(ss, format)([[1.0, 0, 2], [0, 3, 4], [5, 6, 0]])
        assert a.has_canonical_format  # scipy caches this
        getattr(a, attr)[index] = value
        return a

    for attr, index, value in [
        ("indices", -1, 3),  # past the last column (row)
        ("indices", 0, -1),
        ("indptr", 1, 5),  # more than the next index pointer
        ("indptr", 0, 1),
        ("indptr", -1, 7),  # more than the number of entries
    ]:
        a = change(attr, index, value)
        with pytest.raises(ValueError, match="ind"):
            gb.io.from_scipy_sparse(a)
        a.data[:] = 7  # imported as iso
        with pytest.raises(ValueError, match="ind"):
            gb.io.from_scipy_sparse(a)


@pytest.mark.skipif("not ss")
@pytest.mark.usefixtures("_scipy_mm_in_one_thread")
@pytest.mark.parametrize("engine", ["auto", "scipy", "fast_matrix_market"])
def test_matrix_market_sparse_duplicates(engine):
    if engine == "fast_matrix_market" and fmm is None:  # pragma: no cover (import)
        pytest.skip("needs fast_matrix_market")
    string = """%%MatrixMarket matrix coordinate real general
        3 3 4
        1 3 1
        2 2 2
        3 1 3
        3 1 4"""
    mm = StringIO(string)
    with pytest.raises(ValueError, match="Duplicate indices found"):
        gb.io.mmread(mm, engine)
    mm = StringIO(string)
    a = gb.io.mmread(mm, engine, dup_op=gb.binary.plus)
    expected = gb.Matrix.from_coo([0, 1, 2], [2, 1, 0], [1, 2, 7])
    assert a.isequal(expected)


@pytest.mark.skipif("not ss")
@pytest.mark.usefixtures("_scipy_mm_in_one_thread")
def test_matrix_market_bad_engine():
    A = gb.Matrix.from_coo([0, 0, 3, 5], [1, 4, 0, 2], [1, 0, 2, -1], nrows=7, ncols=6)
    with pytest.raises(ValueError, match="Bad engine value"):
        gb.io.mmwrite(BytesIO(), A, engine="bad_engine")
    mm_out = BytesIO()
    gb.io.mmwrite(mm_out, A)
    mm_out.seek(0)
    with pytest.raises(ValueError, match="Bad engine value"):
        gb.io.mmread(mm_out, engine="bad_engine")


@pytest.mark.skipif("not ss")
@pytest.mark.usefixtures("_scipy_mm_in_one_thread")
def test_mmwrite_mmread_round_trip():
    """Every stored value is written, whatever the format and symmetry of the Matrix."""
    S = Matrix.from_coo([0, 1], [2, 0], [1.5, -2.0], nrows=2, ncols=3)
    F = Matrix.from_dense(np.arange(6, dtype=np.int64).reshape(2, 3))
    iso = Matrix.from_scalar(1.5, 2, 3)
    matrices = [S, F, iso, S.T, F.T, iso.T]
    matrices += [Matrix.from_scalar(1.5, 0, 3), Matrix.from_scalar(1.5, 3, 0)]
    matrices += [
        # With each missing value read as 0, the first two look symmetric and skew-symmetric
        Matrix.from_coo([0, 1], [0, 3], [-1, 0], nrows=4, ncols=4),
        Matrix.from_coo([0, 0, 1], [0, 1, 0], [0, 3, -3]),
        Matrix.from_coo([0, 1], [1, 0], [True, True]),
    ]
    for A in matrices:
        f = BytesIO()
        gb.io.mmwrite(f, A, engine="scipy")
        f.seek(0)
        # A bool is written as an integer
        assert gb.io.mmread(f, engine="scipy").isequal(A, check_dtype=A.dtype != bool)


@pytest.mark.skipif("not ss")
@pytest.mark.usefixtures("_scipy_mm_in_one_thread")
def test_mmwrite_symmetry():
    A = Matrix.from_coo([0, 1, 1], [1, 0, 1], [3, 3, 4])
    for kwargs, symmetry in [
        ({}, "general"),
        ({"symmetry": "symmetric"}, "symmetric"),
        ({"symmetry": None}, "symmetric"),  # scipy chooses
    ]:
        f = BytesIO()
        gb.io.mmwrite(f, A, engine="scipy", **kwargs)
        assert f.getvalue().splitlines()[0].decode().endswith(f" integer {symmetry}")
        f.seek(0)
        assert gb.io.mmread(f, engine="scipy").isequal(A)


@pytest.mark.skipif("not ss")
@pytest.mark.skipif("fmm is not None")
def test_matrix_market_fmm_engine_unavailable():
    # Naming the deprecated engine warns before anything else, so the caller hears
    # about the deprecation even when the install that would satisfy it is missing.
    A = gb.Matrix.from_coo([0, 0, 3, 5], [1, 4, 0, 2], [1, 0, 2, -1], nrows=7, ncols=6)
    with (
        pytest.warns(DeprecationWarning, match="fast_matrix_market is no longer maintained"),
        pytest.raises(ImportError, match="required to write Matrix Market files"),
    ):
        gb.io.mmwrite(BytesIO(), A, engine="fmm")
    with (
        pytest.warns(DeprecationWarning, match="fast_matrix_market is no longer maintained"),
        pytest.raises(ImportError, match="required to read Matrix Market files"),
    ):
        gb.io.mmread(BytesIO(), engine="fast_matrix_market")


@pytest.mark.skipif("not ss")
def test_matrix_market_fmm_deprecations(monkeypatch):
    # CI does not install fast_matrix_market, so a stand-in checks that the engines
    # that use it warn and call it. Its mmread returns what its mmwrite was given.
    written = []
    read = []

    def mmwrite(target, a, **kwargs):
        written.append(a)

    def mmread(source, **kwargs):
        read.append(source)
        return written[-1]

    fake = types.ModuleType("fast_matrix_market")
    fake.mmread = mmread
    fake.mmwrite = mmwrite
    monkeypatch.setitem(sys.modules, "fast_matrix_market", fake)
    A = gb.Matrix.from_coo([0, 0, 3, 5], [1, 4, 0, 2], [1, 0, 2, -1], nrows=7, ncols=6)
    for engine, match in [
        ("auto", 'engine="auto" will stop using it'),
        ("fmm", '"fmm" and "fast_matrix_market" engines are deprecated'),
        ("fast_matrix_market", '"fmm" and "fast_matrix_market" engines are deprecated'),
    ]:
        with pytest.warns(DeprecationWarning, match=match):
            gb.io.mmwrite(BytesIO(), A, engine=engine)
        with pytest.warns(DeprecationWarning, match=match):
            B = gb.io.mmread(BytesIO(), engine=engine)
        assert B.isequal(A, check_dtype=True)
    assert len(written) == len(read) == 3


@pytest.mark.skipif("not ss")
def test_scipy_sparse():
    a = np.arange(12).reshape(3, 4)
    for a in [np.arange(12).reshape(3, 4), np.ones((3, 4)), np.zeros((3, 4))]:
        for fmt in ["bsr", "csr", "csc", "coo", "lil", "dia", "dok"]:
            sa = getattr(ss, f"{fmt}_array")(a)
            A = gb.io.from_scipy_sparse(sa)
            for M in [A, A.T.new().T]:
                if fmt == "dia" and M.nvals > 0:  # "dia" format is weird
                    assert sa.nnz == M.nrows * M.ncols
                else:
                    assert sa.nnz == M.nvals
                assert sa.shape == M.shape
                sa2 = gb.io.to_scipy_sparse(M, fmt)
                assert (sa != sa2).nnz == 0


@pytest.mark.skipif("not ak")
def test_awkward_roundtrip():
    # Vector
    v = gb.Vector.from_coo([1, 3, 5], [20, 21, -5], size=22)
    for dtype in ["int16", "float32", "bool"]:
        v1 = v.dup(dtype=dtype)
        kv = gb.io.to_awkward(v1)
        assert isinstance(kv, ak.Array)
        v2 = gb.io.from_awkward(kv)
        assert v2.isequal(v1)
    # Matrix
    m = gb.Matrix.from_coo([0, 0, 3, 5], [1, 4, 0, 2], [1, 0, 2, -1], nrows=7, ncols=6)
    for dtype in ["int16", "float32", "bool"]:
        for format in ["csr", "csc", "hypercsr", "hypercsc"]:
            m1 = m.dup(dtype=dtype)
            km = gb.io.to_awkward(m1, format=format)
            assert isinstance(km, ak.Array)
            m2 = gb.io.from_awkward(km)
            assert m2.isequal(m1)


@pytest.mark.skipif("not ak")
def test_awkward_iso_roundtrip():
    # Built iso with build_scalar, as from_coo with equal values is not iso on
    # SuiteSparse 10.5 (see ``_iso_vector`` in test_ss_utils.py)
    # Vector
    if suitesparse:
        v = gb.Vector(int, 22)
        v.ss.build_scalar([1, 3, 5], 20)
        assert v.ss.is_iso
    else:
        v = gb.Vector.from_coo([1, 3, 5], [20, 20, 20], size=22)
    kv = gb.io.to_awkward(v)
    assert isinstance(kv, ak.Array)
    v2 = gb.io.from_awkward(kv)
    assert v2.isequal(v)
    # Matrix
    if suitesparse:
        m = gb.Matrix(int, 7, 6)
        m.ss.build_scalar([0, 0, 3, 5], [1, 4, 0, 2], 1)
        assert m.ss.is_iso
    else:
        m = gb.Matrix.from_coo([0, 0, 3, 5], [1, 4, 0, 2], [1, 1, 1, 1], nrows=7, ncols=6)
    for format in ["csr", "csc", "hypercsr", "hypercsc"]:
        km = gb.io.to_awkward(m, format=format)
        assert isinstance(km, ak.Array)
        m2 = gb.io.from_awkward(km)
        assert m2.isequal(m)


@pytest.mark.skipif("not ak")
def test_awkward_errors():
    v = gb.Vector.from_coo([1, 3, 5], [20, 20, 20], size=22)
    m = gb.Matrix.from_coo([0, 0, 3, 5], [1, 4, 0, 2], [1, 1, 1, 1], nrows=7, ncols=6)
    with pytest.raises(ValueError, match="Missing parameters"):
        gb.io.from_awkward(ak.Array([1, 2, 3]))
    kv = gb.io.to_awkward(v)
    kv = ak.with_parameter(kv, "format", "csr")
    with pytest.raises(ValueError, match="Invalid format for Vector"):
        gb.io.from_awkward(kv)
    km = gb.io.to_awkward(m)
    km = ak.with_parameter(km, "format", "dcsr")
    with pytest.raises(ValueError, match="Invalid format for Matrix"):
        gb.io.from_awkward(km)
    with pytest.raises(ValueError, match="Invalid format for Vector"):
        gb.io.to_awkward(v, format="csr")
    with pytest.raises(ValueError, match="Invalid format for Matrix"):
        gb.io.to_awkward(m, format="dcsr")
    with pytest.raises(TypeError):
        gb.io.to_awkward(gb.Scalar.from_value(5))


@pytest.mark.skipif("not sparse")
@pytest.mark.slow
@pytest.mark.parametrize("format", ["coo", "dok", "gcxs"])
def test_to_pydata_sparse_keeps_stored_zeros(format):
    """Stored values of 0, -0.0 and False are kept, and pydata can compute with the result."""
    A = Matrix.from_coo([0, 0, 2], [3, 1, 0], [1.5, -0.0, 0.0], nrows=3, ncols=4)
    B = Matrix.from_coo([0, 1], [1, 0], [False, True])
    v = Vector.from_coo([1, 3, 4], [0.0, -0.0, 2.5], size=6)
    cases = [A, A.T, B, v]
    if suitesparse:
        by_col = A.dup()
        by_col.ss.config["format"] = "by_col"  # to_coo sorts it by column
        cases.append(by_col)
    for X in cases:
        s = gb.io.to_pydata_sparse(X, format=format)
        assert s.shape == X.shape
        assert s.nnz == X.nvals
        assert gb.io.from_pydata_sparse(s).isequal(X, check_dtype=True)
        # pydata cannot add arrays with unsigned coordinates, such as those of to_coo
        coo = s.asformat("coo")
        np.testing.assert_array_equal((coo + coo).todense(), coo.todense() + coo.todense())
    s = gb.io.to_pydata_sparse(A, format=format).asformat("coo")
    np.testing.assert_array_equal(np.signbit(s.data), [True, False, False])


@pytest.mark.skipif("not sparse")
@pytest.mark.slow
def test_vector_to_from_pydata_sparse():
    coords = np.array([0, 1, 2, 3, 4], dtype="int64")
    data = np.array([10, 20, 30, 40, 50], dtype="int64")
    s = sparse.COO(coords, data, shape=(5,))
    v = gb.io.from_pydata_sparse(s)
    assert v.isequal(gb.Vector.from_coo(coords, data, dtype=dtypes.INT64), check_dtype=True)

    t = gb.io.to_pydata_sparse(v)
    assert t.shape == s.shape
    assert (t == s).all()


@pytest.mark.skipif("not sparse")
@pytest.mark.slow
def test_matrix_to_from_pydata_sparse():
    coords = np.array([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]], dtype="int64")
    data = np.array([10, 20, 30, 40, 50], dtype="int64")
    s = sparse.COO(coords, data, shape=(5, 5))
    v = gb.io.from_pydata_sparse(s)
    assert v.isequal(gb.Matrix.from_coo(*coords, data, dtype=dtypes.INT64), check_dtype=False)

    t = gb.io.to_pydata_sparse(v)
    assert t.shape == s.shape
    assert (t == s).all()

    # test ndim
    e = sparse.random(shape=(5, 5, 5), density=0)
    with pytest.raises(GraphblasException):
        gb.io.from_pydata_sparse(e)

    # test GCXS array conversion
    indptr = np.array([0, 2, 3, 6], dtype="int64")
    indices = np.array([0, 2, 2, 0, 1, 2], dtype="int64")
    data = np.array([1, 2, 3, 4, 5, 6], dtype="int64")

    g = sparse.GCXS((data, indices, indptr), shape=(3, 3), compressed_axes=[0])
    w = gb.io.from_pydata_sparse(g)
    coords = g.asformat("coo").coords
    data = g.asformat("coo").data
    assert w.isequal(gb.Matrix.from_coo(*coords, data, dtype=dtypes.INT64), check_dtype=False)

    r = gb.io.to_pydata_sparse(w, format="gcxs")
    assert r.shape == g.shape
    assert (r == g).all()
    with pytest.raises(ValueError, match="format"):
        gb.io.to_pydata_sparse(w, format="badformat")
    with pytest.raises(TypeError, match="sparse.pydata"):
        gb.io.from_pydata_sparse(w)


@pytest.mark.skipif("not sparse")
@pytest.mark.slow
def test_from_pydata_sparse_fill_value():
    """An array whose fill value is not 0 raises, since GraphBLAS has no fill value.

    This catches an import that keeps only the stored entries and drops the fill value.
    """
    coords = np.array([[0, 1], [0, 1]])
    for s in [
        sparse.COO(coords, [5.0, 6.0], shape=(2, 2), fill_value=1.0),
        sparse.COO(coords[:1], [5.0, 6.0], shape=(3,), fill_value=np.nan),
        sparse.COO(coords, [False, False], shape=(2, 2), fill_value=True),
        sparse.DOK.from_coo(sparse.COO(coords, [5, 6], shape=(2, 2), fill_value=2)),
        sparse.GCXS.from_coo(sparse.COO(coords, [5.0, 6.0], shape=(2, 2), fill_value=1.0)),
    ]:
        with pytest.raises(ValueError, match="needs a fill value of 0; got"):
            gb.io.from_pydata_sparse(s)
    # A fill value equal to 0 is no value
    for fill_value, data in [(0.0, [5.0, 6.0]), (-0.0, [5.0, 6.0]), (False, [True, True])]:
        s = sparse.COO(coords, data, shape=(2, 2), fill_value=fill_value)
        A = gb.io.from_pydata_sparse(s)
        assert A.isequal(gb.Matrix.from_coo(*coords, data, nrows=2, ncols=2), check_dtype=True)


@pytest.mark.skipif("not sparse")
@pytest.mark.slow
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", ["int64", "float64", "bool"])
def test_from_pydata_sparse_gcxs_duplicates(axis, dtype):
    # pydata checks neither the order nor the distinctness of the indices in a GCXS row
    # (column), and todense sums a repeat. Regression: importing the arrays unchanged made
    # an invalid Matrix (nvals 4, two entries at one position).
    data = np.array([1, 2, 3, 4], dtype=dtype)
    indptr = np.array([0, 3, 4])
    shape = (2, 3) if axis == 0 else (3, 2)
    s = sparse.GCXS((data, np.array([1, 1, 0, 2]), indptr), shape=shape, compressed_axes=[axis])
    A = gb.io.from_pydata_sparse(s)
    assert A.nvals == 3
    assert A.dtype == dtype
    np.testing.assert_array_equal(A.to_dense(fill_value=0), s.todense())
    A = gb.io.from_pydata_sparse(s, dup_op=gb.binary.min)
    expected = np.array([[3, 1, 0], [0, 0, 4]], dtype=dtype)
    if axis == 1:
        expected = expected.T
    np.testing.assert_array_equal(A.to_dense(fill_value=0), expected)
    # Unsorted but distinct indices need no combining
    s = sparse.GCXS((data, np.array([2, 1, 0, 2]), indptr), shape=shape, compressed_axes=[axis])
    A = gb.io.from_pydata_sparse(s)
    assert A.nvals == 4
    np.testing.assert_array_equal(A.to_dense(fill_value=0), s.todense())
    # The default sum needs no binary op for the dtype (complex is a UDT on vanilla),
    # and it leaves the array alone
    cdata = data + 1j
    s = sparse.GCXS((cdata, np.array([1, 1, 0, 2]), indptr), shape=shape, compressed_axes=[axis])
    indices = s.indices.copy()
    A = gb.io.from_pydata_sparse(s)
    assert A.nvals == 3
    np.testing.assert_array_equal(A.to_dense(fill_value=0), s.todense())
    np.testing.assert_array_equal(s.indices, indices)

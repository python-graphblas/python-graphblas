import functools
import re
import sys
import types
from io import BytesIO, StringIO

import numpy as np
import pytest

import graphblas as gb
from graphblas import Matrix, Vector, dtypes
from graphblas.exceptions import GraphblasException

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


@pytest.mark.skipif("not nx")
def test_from_networkx_undirected():
    # An undirected graph stores each edge in both directions, and each self-loop once
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 2.0), (0, 0, 7.0), (1, 2, 3.0)])
    M = gb.io.from_networkx(G)
    expected = gb.Matrix.from_coo([0, 0, 1, 1, 2], [0, 1, 0, 2, 1], [7.0, 2.0, 2.0, 3.0, 3.0])
    assert M.isequal(expected, check_dtype=True)

    # weight=None ignores the weights: every entry is 1, as INT64
    M_none = gb.io.from_networkx(G, weight=None)
    expected_none = gb.Matrix.from_coo([0, 0, 1, 1, 2], [0, 1, 0, 2, 1], 1)
    assert M_none.isequal(expected_none, check_dtype=True)


def _uniform_adjacency(G, nodelist, value):
    # The adjacency of G over nodelist with every entry ``value``, built entry by
    # entry from coo arrays (not iso), to compare from_networkx against.
    index = {node: i for i, node in enumerate(nodelist)}
    coords = {(index[u], index[v]) for u, v, *_key in G.subgraph(nodelist).edges}
    if not G.is_directed():
        coords |= {(j, i) for i, j in coords}
    rows, cols = zip(*sorted(coords), strict=True)
    n = len(nodelist)
    return gb.Matrix.from_coo(rows, cols, [value] * len(rows), nrows=n, ncols=n)


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph] if nx else []
)
@pytest.mark.parametrize("selfloop", [False, True])
@pytest.mark.parametrize("weight", [None, "weight"])
def test_from_networkx_uniform_weights_are_iso(graph_cls, selfloop, weight):
    # Every entry is the same value, so the matrix is stored iso, as from_scipy_sparse
    # stores it, with or without an undirected self-loop.
    G = graph_cls()
    G.add_weighted_edges_from([(0, 1, 2.5), (1, 2, 2.5)])
    if selfloop:
        G.add_edge(1, 1, weight=2.5)
    value = 1 if weight is None else 2.5
    for nodelist in [None, [2, 1]]:  # all nodes; a subset in another order
        M = gb.io.from_networkx(G, nodelist=nodelist, weight=weight)
        expected = _uniform_adjacency(G, list(G) if nodelist is None else nodelist, value)
        assert M.isequal(expected, check_dtype=True)
        if suitesparse:
            assert M.ss.is_iso


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph] if nx else [])
@pytest.mark.parametrize("dtype", [None, bool, "float32"])
def test_from_networkx_weight_none_matches_an_absent_attribute(graph_cls, dtype):
    # weight=None gives every entry 1 without reading the edge data, and an attribute
    # no edge carries gives every entry the default 1, so the two agree.
    G = graph_cls()
    G.add_edges_from([("a", "b"), ("b", ("t", 1)), (("t", 1), ("t", 1)), ("b", "a")])
    G.add_node(frozenset({1}))
    edgeless = graph_cls()
    edgeless.add_nodes_from(range(3))
    cases = [
        (G, None),
        (G, list(G)[::-1]),
        (G, [("t", 1), "a"]),
        (G, [frozenset({1})]),
        (edgeless, None),
    ]
    for H, nodelist in cases:
        M = gb.io.from_networkx(H, nodelist=nodelist, weight=None, dtype=dtype)
        expected = gb.io.from_networkx(H, nodelist=nodelist, weight="absent", dtype=dtype)
        assert M.isequal(expected, check_dtype=True)
        if suitesparse and M.nvals > 0:
            assert M.ss.is_iso
    with pytest.raises(nx.NetworkXError, match="no nodes"):
        gb.io.from_networkx(graph_cls(), weight=None)
    with pytest.raises(nx.NetworkXError, match="not in G"):
        gb.io.from_networkx(G, nodelist=["a", "missing"], weight=None)


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize("weight", [None, "weight"])
def test_from_networkx_undirected_view_with_a_one_sided_edge_filter(weight):
    # The filter shows the edge 1 - 2 from node 1 only. The edge is still in the
    # view's edges, so it is stored in both directions, as nx.to_scipy_sparse_array
    # stores it.
    G = nx.path_graph(3)
    V = nx.subgraph_view(G, filter_edge=lambda u, v: u < v)
    assert list(V.edges()) == [(0, 1), (1, 2)]
    assert 0 not in V[1]
    M = gb.io.from_networkx(V, weight=weight)
    expected = gb.Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], 1, nrows=3, ncols=3)
    assert M.isequal(expected, check_dtype=True)


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize("weight", [None, "weight"])
@pytest.mark.parametrize("nedges", [1, 2, 3])
@pytest.mark.parametrize("dtype", ["record", "FP64[2]", "INT64[3]"])
def test_from_networkx_rejects_udt_dtype(weight, nedges, dtype):
    # Refused for every edge count. numpy would read the weights as the fields or
    # elements of one UDT value, so FP64[2] with two edges would give an FP64 Matrix.
    if dtype == "record":
        dtype = dtypes.register_anonymous(
            np.dtype([("from_networkx_x", np.int64), ("from_networkx_y", np.float64)])
        )
    G = nx.path_graph(nedges + 1)
    with pytest.raises(ValueError, match="not the UDT"):
        gb.io.from_networkx(G, weight=weight, dtype=dtype)


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize("wt", [np.inf, -np.inf, 1e308])
def test_from_networkx_undirected_selfloop_keeps_its_weight(wt):
    # Summing wt + wt - wt on the diagonal, as nx.to_scipy_sparse_array does,
    # gives nan for an infinite self-loop and inf for 1e308.
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 1, wt)])
    M = gb.io.from_networkx(G)
    expected = gb.Matrix.from_coo([0, 1, 1], [1, 0, 1], [1.0, 1.0, wt])
    assert M.isequal(expected, check_dtype=True)


@pytest.mark.skipif("not nx")
def test_from_networkx_undirected_selfloop_dtype():
    # A self-loop keeps its weight in an unsigned dtype, where the diagonal correction
    # -wt that nx.to_scipy_sparse_array computes cannot be written
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 2), (1, 1, 5)])
    M = gb.io.from_networkx(G, dtype="uint8")
    expected = gb.Matrix.from_coo([0, 1, 1], [1, 0, 1], [2, 2, 5], dtype="uint8")
    assert M.isequal(expected, check_dtype=True)
    # Bool weights with a self-loop stay BOOL
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, True), (1, 2, False), (1, 1, True)])
    M = gb.io.from_networkx(G)
    expected = gb.Matrix.from_coo(
        [0, 1, 1, 1, 2], [1, 0, 1, 2, 1], [True, True, True, False, False]
    )
    assert M.isequal(expected, check_dtype=True)
    # An np.uint8 self-loop weight among int weights (the values are INT64) stays 1;
    # negated, it would wrap to 255
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 2), (1, 1, np.uint8(1))])
    M = gb.io.from_networkx(G)
    expected = gb.Matrix.from_coo([0, 1, 1], [1, 0, 1], [2, 2, 1])
    assert M.isequal(expected, check_dtype=True)


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.DiGraph, nx.MultiDiGraph] if nx else [])
def test_from_networkx_rejects_weights_without_a_graphblas_type(graph_cls, monkeypatch):
    # float16 has no GraphBLAS type, so the Matrix would be a UDT. Refusing it
    # registers no UDT either. An earlier test may have registered float16 already,
    # and a lookup would then register nothing, so the check starts without it.
    from graphblas.core.dtypes import _registry

    monkeypatch.delitem(_registry, np.dtype(np.float16), raising=False)
    G = graph_cls()
    G.add_weighted_edges_from([(0, 1, np.float16(1.5)), (1, 2, np.float16(2.5))])
    registered = set(_registry)
    with pytest.raises(ValueError, match="attribute 'weight' gives dtype float16"):
        gb.io.from_networkx(G)
    assert set(_registry) == registered


@pytest.mark.skipif("not nx")
def test_from_networkx_int32_weights_like_from_coo():
    # np.int32 weights give INT32, as they do in from_coo
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, np.int32(2)), (1, 0, np.int32(3))])
    M = gb.io.from_networkx(G)
    expected = gb.Matrix.from_coo([0, 1], [1, 0], [np.int32(2), np.int32(3)])
    assert expected.dtype == dtypes.INT32
    assert M.isequal(expected, check_dtype=True)
    # A dtype given is kept
    assert gb.io.from_networkx(G, dtype="int32").dtype == dtypes.INT32
    # np.int16 weights give INT16, also as in from_coo
    H = nx.DiGraph()
    H.add_weighted_edges_from([(0, 1, np.int16(2))])
    assert gb.io.from_networkx(H).dtype == dtypes.INT16
    assert gb.Matrix.from_coo([0], [1], [np.int16(2)]).dtype == dtypes.INT16


def _block_scipy(monkeypatch):
    # ``import scipy`` (and ``import scipy.sparse``) raise ImportError while a
    # sys.modules entry is None; monkeypatch puts the real modules back after.
    for modname in ("scipy", "scipy.sparse"):
        monkeypatch.setitem(sys.modules, modname, None)


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph] if nx else []
)
@pytest.mark.parametrize(
    ("weights", "got"),
    [
        # Sequences that all have the same length give a 2-D numeric array, which
        # passes a dtype-kind test but which from_coo would read as a UDT.
        ([[1, 2], [3, 4]], "arrays of shape (2,)"),
        # Strings give a 1-D <U array, so a shape test alone would let them in.
        (["a", "b"], "dtype <U1"),
        ([2**70, 1], "dtype object"),  # beyond 64 bits
        ([object(), 1], "dtype object"),
    ],
)
@pytest.mark.parametrize("block_scipy", [False, True])
def test_from_networkx_rejects_weights_a_matrix_cannot_hold(
    graph_cls, weights, got, block_scipy, monkeypatch
):
    # The same ValueError with and without scipy
    if block_scipy:
        _block_scipy(monkeypatch)
    G = graph_cls()
    G.add_edge(0, 1, weight=weights[0])
    G.add_edge(1, 2, weight=weights[1])
    with pytest.raises(ValueError, match=re.escape(f"attribute 'weight' gives {got}")):
        gb.io.from_networkx(G)


@pytest.mark.skipif("not nx")
def test_from_networkx_converts_weights_to_dtype_first():
    # With dtype, numpy converts the weights before from_networkx checks them (see its
    # Notes). A None weight is refused without dtype, becomes nan with a float dtype,
    # and raises numpy's TypeError with an int dtype.
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=None)
    G.add_edge(1, 0, weight="3")
    with pytest.raises(ValueError, match="attribute 'weight' gives dtype object"):
        gb.io.from_networkx(G)
    M = gb.io.from_networkx(G, dtype="float64")
    assert np.isnan(M[0, 1].new().value)
    assert M[1, 0].new().value == 3.0
    with pytest.raises(TypeError):
        gb.io.from_networkx(G, dtype="int64")


@pytest.mark.skipif("not nx or not ss")
@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph] if nx else []
)
def test_from_networkx_matches_scipy(graph_cls):
    # The same Matrix as through nx.to_scipy_sparse_array, including the sums of
    # parallel edges and of parallel self-loops
    G = graph_cls()
    G.add_weighted_edges_from([(0, 1, 2.0), (1, 2, 3.0), (2, 0, 4.0), (0, 0, 5.0)])
    if G.is_multigraph():
        G.add_edge(0, 1, weight=1.5)  # parallel edge -> weights summed
        G.add_edge(0, 0, weight=2.5)  # parallel self-loop -> diagonal summed
    G.add_edge(3, 4)  # missing weight attr -> default 1
    G.add_node(9)  # isolated node

    A = nx.to_scipy_sparse_array(G, weight="weight")
    reference = gb.io.from_scipy_sparse(A)
    M = gb.io.from_networkx(G, weight="weight")
    assert M.isequal(reference, check_dtype=True)
    assert M.shape == reference.shape


@pytest.mark.skipif("not nx")
def test_from_networkx_rejects_bad_nodelist():
    # The checks and messages of nx.to_scipy_sparse_array, without scipy. A missing
    # node is reported before a duplicate.
    G = nx.path_graph(3)
    cases = [
        ([], "nodelist has no nodes"),
        ([0, 5], "Node 5 in nodelist is not in G"),
        ([0, 0, 5], "Node 5 in nodelist is not in G"),
        ([0, 1, 0], "nodelist contains duplicates."),
    ]
    for nodelist, message in cases:
        with pytest.raises(nx.NetworkXError, match=message):
            gb.io.from_networkx(G, nodelist=nodelist)


@pytest.mark.skipif("not nx")
def test_from_networkx_multigraph_is_scipy_free(monkeypatch):
    # A multigraph with numeric weights needs no scipy
    _block_scipy(monkeypatch)
    G = nx.MultiDiGraph()
    G.add_weighted_edges_from([(0, 1, 2.0), (0, 1, 3.0), (2, 0, 1.0), (1, 1, 4.0), (1, 1, 0.5)])
    M = gb.io.from_networkx(G)
    assert M[0, 1].new().value == 5.0  # parallel edges summed
    assert M[1, 1].new().value == 4.5  # parallel self-loops summed


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize("graph_cls", [nx.MultiGraph, nx.MultiDiGraph] if nx else [])
def test_from_networkx_equal_sums_of_parallel_edges_are_iso(graph_cls):
    # Parallel edges are summed, and the matrix is stored iso when every sum is the
    # same, as from_scipy_sparse stores it.
    G = graph_cls()
    G.add_weighted_edges_from([(0, 1, 2.5), (1, 2, 2.5)] * 2)
    M = gb.io.from_networkx(G)
    assert M.isequal(_uniform_adjacency(G, list(G), 5.0), check_dtype=True)
    if suitesparse:
        assert M.ss.is_iso
    G.add_edge(1, 2, weight=2.5)
    M = gb.io.from_networkx(G)
    assert M[1, 2].new() == 7.5
    assert M[0, 1].new() == 5.0
    if suitesparse:
        assert not M.ss.is_iso


def _edges_view(G):
    # A view of G with every node and edge. from_networkx reads a view edge by edge
    # (G.edges) and a graph through its adjacency, so the view gives a second answer.
    view = nx.subgraph_view(G)
    assert type(view._adj) is not dict
    return view


_LABELS = {
    "0 to n - 1": range(6),  # ids from a table indexed by label
    "far apart": [10**12 * (i - 3) for i in range(6)],  # ids from a binary search
    "beyond 64 bits": [2**64 + i for i in range(6)],  # ids from a dict
    "strings": [f"n{i}" for i in range(6)],
    "ints and a string": [0, 1, 2, "three", 4, 5],
}


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph] if nx else []
)
@pytest.mark.parametrize("labels", _LABELS)
@pytest.mark.parametrize("weights", ["ints", "floats", "all equal"])
def test_from_networkx_adjacency_matches_the_edges(graph_cls, labels, weights):
    # The Matrix read from the adjacency equals the one read from G.edges, with the
    # same dtype and iso storage, for every nodelist, dtype and weight. Each subset
    # in nodelist leaves out neighbors that lie inside its label range and outside it.
    a, b, c, d, e, f = _LABELS[labels]
    wts = {"ints": [3, -1, 4, 1, 5, 9, 2], "floats": [3, -1.5, 4, 1, 5, 9, 2]}.get(
        weights, [2.5] * 7
    )
    G = graph_cls()
    G.add_node(f)  # an isolated node
    G.add_weighted_edges_from(zip([a, a, b, c, d, b], [b, c, c, d, d, e], wts, strict=False))
    G.add_edge(e, a)  # no weight
    G.add_edge(c, b, weight=wts[6])
    if G.is_multigraph():
        G.add_weighted_edges_from([(a, b, wts[1]), (d, d, wts[2])])  # parallel edges
    nodelists = [None, [f, e, d, c, b, a], [e, b, c], [b, d], [a]]
    for nodelist in nodelists:
        for weight in [None, "weight", "absent"]:
            for dtype in [None, "float32", "int64", bool]:
                M = gb.io.from_networkx(G, nodelist=nodelist, dtype=dtype, weight=weight)
                expected = gb.io.from_networkx(
                    _edges_view(G), nodelist=nodelist, dtype=dtype, weight=weight
                )
                assert M.isequal(expected, check_dtype=True)
                if suitesparse:
                    assert M.ss.is_iso == expected.ss.is_iso


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize(
    "graph_cls", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph] if nx else []
)
def test_from_networkx_weight_none_ignores_edge_data(graph_cls):
    # Every edge counts 1, even one with an attribute named None
    G = graph_cls()
    G.add_edges_from([(0, 1), (1, 2)])
    data = G[0][1][0] if G.is_multigraph() else G[0][1]
    data[None] = 5
    for H in [G, _edges_view(G)]:
        M = gb.io.from_networkx(H, weight=None)
        assert M[0, 1].new().value == 1
        assert M.dtype == dtypes.INT64


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize("graph_cls", [nx.MultiGraph, nx.MultiDiGraph] if nx else [])
def test_from_networkx_sums_parallel_edges_in_key_order(graph_cls):
    # Float addition is not associative: (1e16 + 1) - 1e16 is 0, and (1e16 - 1e16) + 1
    # is 1. The edges are summed in the order of their keys, as G.edges lists them.
    G = graph_cls()
    G.add_weighted_edges_from([(0, 1, 1e16), (0, 1, 1.0), (0, 1, -1e16)])
    G.add_weighted_edges_from([(1, 2, 1e16), (1, 2, -1e16), (1, 2, 1.0)])
    for H in [G, _edges_view(G)]:
        M = gb.io.from_networkx(H)
        assert M[0, 1].new().value == 0.0
        assert M[1, 2].new().value == 1.0
        if not G.is_directed():
            assert M[1, 0].new().value == 0.0
            assert M[2, 1].new().value == 1.0


@pytest.mark.skipif("not nx")
def test_from_networkx_int_labels_beside_a_float_node():
    # numpy reads the float 2.5 as the int 2, so a subset of int nodes is looked up by
    # dict when the graph has other nodes. A neighbor 2.0 is the node 2.
    G = nx.Graph()
    G.add_edges_from([(0, 2.5), (0, 1), (1, 2.0)])
    G.add_node(3)
    assert 2 in G
    M = gb.io.from_networkx(G, nodelist=[0, 1, 2])
    expected = gb.Matrix.from_coo([0, 1, 1, 2], [1, 0, 2, 1], 1, nrows=3, ncols=3)
    assert M.isequal(expected, check_dtype=True)
    M = gb.io.from_networkx(G, nodelist=[0, 1, 2, 3, 2.5])
    expected = gb.Matrix.from_coo([0, 0, 1, 1, 2, 4], [1, 4, 0, 2, 1, 0], 1, nrows=5, ncols=5)
    assert M.isequal(expected, check_dtype=True)


@pytest.mark.skipif("not nx")
@pytest.mark.parametrize("graph_cls", [nx.Graph, nx.MultiDiGraph] if nx else [])
def test_from_networkx_reads_a_graph_without_its_edge_view(graph_cls):
    # A graph is read through its adjacency, not edge by edge through G.edges, which
    # is the slow part for large graphs
    class Graph(graph_cls):
        @property
        def edges(self):
            raise AssertionError("G.edges was read")

    G = Graph()
    G.add_weighted_edges_from([(0, 1, 2.0), (1, 1, 3.0), (1, 2, 4.0)])
    H = graph_cls(G)  # the same graph, with its edge view
    for kwargs in [{}, {"weight": None}, {"nodelist": [2, 1]}]:
        M = gb.io.from_networkx(G, **kwargs)
        assert M.isequal(gb.io.from_networkx(H, **kwargs), check_dtype=True)


@pytest.mark.skipif("not ss")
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


@pytest.mark.skipif("not ss")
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

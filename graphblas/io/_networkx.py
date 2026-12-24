from itertools import chain, compress, repeat

import numpy as np

from ..core.utils import _python_ints_as_int64
from ..dtypes import lookup_dtype
from ._scipy import _same_bits


def from_networkx(G, nodelist=None, dtype=None, weight="weight", name=None):
    """Create a square adjacency Matrix from a networkx Graph.

    Parameters
    ----------
    G : nx.Graph
        Graph to convert
    nodelist : list, optional
        List of nodes in the nx.Graph. If not provided, all nodes will be used.
    dtype : optional
        A built-in data type. If not provided, it is inferred from the weights.
    weight : str or None, default="weight"
        Edge attribute that gives the value of an edge; an edge without it is 1.
        If None, every edge is 1. Parallel edges of a multigraph are summed.
    name : str, optional
        Name of resulting Matrix

    Returns
    -------
    :class:`~graphblas.Matrix`

    Raises
    ------
    networkx.NetworkXError
        If the graph has no nodes, or ``nodelist`` is empty, repeats a node, or
        names one the graph does not have.
    ValueError
        If the weights do not have a built-in data type: bool, int (at most 64 bits),
        float, or, with the ``suitesparse`` backend, complex. Or if ``dtype`` is a
        user-defined type.

    Notes
    -----
    To convert part of a graph, pass ``nodelist``. This is faster than passing a view
    such as ``G.subgraph(nodes)``.

    """
    import networkx as nx

    from ..binary import plus
    from ..core.matrix import Matrix

    if dtype is not None:
        dtype = lookup_dtype(dtype)
        if dtype._is_udt:
            # numpy would read the weights as the fields or elements of one UDT value
            raise ValueError(f"dtype must be a built-in data type, not the UDT {dtype}")
        dtype = dtype.np_type

    # These checks and errors are the same as in nx.to_scipy_sparse_array
    if len(G) == 0:
        raise nx.NetworkXError("Graph has no nodes or edges")
    if nodelist is None:
        nodelist = list(G)
    else:
        if len(nodelist) == 0:
            raise nx.NetworkXError("nodelist has no nodes")
        if len(nodelist) != len(set(G.nbunch_iter(nodelist))):
            for n in nodelist:
                if n not in G:
                    raise nx.NetworkXError(f"Node {n} in nodelist is not in G")
            raise nx.NetworkXError("nodelist contains duplicates.")
    n = len(nodelist)

    # The rows of a view need not agree with each other: an edge filter can show an
    # undirected edge from one end only. So read the edges of a view one by one.
    is_view = type(getattr(G, "_adj", None)) is not dict
    rows, cols, values = (_read_edges if is_view else _read_adjacency)(G, nodelist, dtype, weight)
    if values.size == 0:
        # There is no weight to infer a dtype from. nx.to_scipy_sparse_array uses float64 too.
        return Matrix(np.float64 if dtype is None else dtype, n, n, name=name)
    if _same_bits(values):
        # from_coo stores a single value as iso
        A = Matrix.from_coo(rows, cols, values[0], nrows=n, ncols=n, name=name)
        if A.nvals == values.size:  # no parallel edges to sum
            return A
    return Matrix.from_coo(rows, cols, values, nrows=n, ncols=n, dup_op=plus, name=name)


def _read_adjacency(G, nodelist, dtype, weight):
    """Return the row, column and weight of each entry, read from the dicts of ``G._adj``.

    An undirected graph has each edge in the dicts of both its ends, and a self-loop
    once.
    """
    # ``map(methodcaller("values"), ...)`` is not faster, and if an error keeps a methodcaller
    # alive, the garbage collector crashes Pyodide with Python before 3.14.8
    # (https://github.com/python/cpython/issues/156762)
    n = len(nodelist)
    nbrs = list(map(G._adj.__getitem__, nodelist))
    # np.repeat raises TypeError for int64 counts on 32-bit platforms such as WebAssembly
    rows = np.repeat(np.arange(n), np.fromiter(map(len, nbrs), np.intp, n))
    cols = _neighbor_ids(G, nodelist, nbrs, rows.size)
    data = chain.from_iterable(nbr.values() for nbr in nbrs)
    if n < len(G):
        keep = cols >= 0
        rows, cols = rows[keep], cols[keep]
        data = compress(data, keep.tolist())
    if G.is_multigraph():
        # Each item of data is a dict of the parallel edges by key
        data = list(data)
        nparallel = np.fromiter(map(len, data), np.intp, len(data))
        rows, cols = np.repeat(rows, nparallel), np.repeat(cols, nparallel)
        data = chain.from_iterable(edges.values() for edges in data)
    if weight is None:
        weights = np.ones(rows.size, np.int64)
    else:
        weights = [attrs.get(weight, 1) for attrs in data]
    return rows, cols, _to_values(weights, dtype, weight)


def _neighbor_ids(G, nodelist, nbrs, nnz):
    """Return the position in nodelist of each neighbor in ``nbrs``, or -1 if not in it."""
    if set(map(type, G)) == {int}:
        lo, hi = min(G), max(G)
        if lo >= -(2**63) and hi < 2**63 and hi - lo < 4 * len(G) + 1024:
            # Look up ints that are close together, such as 0 to n - 1, in an array indexed
            # by node. This is more than twice as fast as a dict.
            table = np.full(hi - lo + 1, -1)
            table[np.fromiter(nodelist, np.int64, len(nodelist)) - lo] = np.arange(len(nodelist))
            return table[np.fromiter(chain.from_iterable(nbrs), np.int64, nnz) - lo]
    index = dict(zip(nodelist, range(len(nodelist)), strict=True))
    return np.fromiter(map(index.get, chain.from_iterable(nbrs), repeat(-1)), np.int64, nnz)


def _read_edges(G, nodelist, dtype, weight):
    """Return the row, column and weight of each entry, read from ``G.edges``."""
    if len(nodelist) < len(G):
        G = G.subgraph(nodelist)
    index = dict(zip(nodelist, range(len(nodelist)), strict=True))
    edges = [(index[u], index[v], wt) for u, v, wt in G.edges(data=weight, default=1)]
    rows, cols, weights = zip(*edges, strict=True) if edges else ((), (), ())
    rows = np.array(rows, dtype=np.int64)
    cols = np.array(cols, dtype=np.int64)
    values = _to_values(weights, dtype, weight)
    if not G.is_directed():
        # Mirror each edge. A self-loop is its own mirror, so keep it once.
        # nx.to_scipy_sparse_array sums ``wt + wt - wt`` instead, which turns an infinite
        # weight into nan and cannot be written in an unsigned dtype.
        off = rows != cols
        rows, cols = np.concatenate([rows, cols[off]]), np.concatenate([cols, rows[off]])
        values = np.concatenate([values, values[off]])
    return rows, cols, values


def _to_values(weights, dtype, weight):
    """Return the weights as a numpy array, or raise ValueError if a Matrix cannot hold them."""
    from ..core.udt import _builtin_dtype

    values = np.array(weights, dtype=dtype)
    if dtype is None:
        values = _python_ints_as_int64(values, weights)
    if values.ndim != 1:
        # Sequences of one length, which from_coo would read as a UDT
        got = f"arrays of shape {values.shape[1:]}"
    elif values.size > 0 and _builtin_dtype(values.dtype) is None:
        # Strings, objects (such as ints beyond 64 bits), or a numpy type that is not built
        # in, such as float16, or complex128 with the suitesparse-vanilla backend
        got = f"dtype {values.dtype}"
    else:
        return values
    raise ValueError(
        f"edge weights must have a built-in data type; attribute {weight!r} gives {got}"
    )


# A DiGraph spends about 350 bytes on each node, so a graph with this many nodes would
# need hundreds of terabytes. Refusing up front beats a long climb to out-of-memory,
# and it never refuses a graph that could have been built.
_MAX_ISOLATES = 2**40


# TODO: add parameters to allow different networkx classes and attribute names
def to_networkx(m, edge_attribute="weight", create_isolates=True):
    """Create a networkx DiGraph from a square adjacency Matrix.

    The nodes are the indices of the Matrix, in order.

    Parameters
    ----------
    m : Matrix
        Square adjacency Matrix
    edge_attribute : str, optional
        Name of edge attribute from values of Matrix. If None, values will be skipped.
        Default is "weight".
    create_isolates : bool, default=True
        Include the nodes with no edges (index i, where row i and column i are both empty).
        Every index then becomes a node, which costs memory for each one, so a Matrix
        with huge dimensions (often hypersparse) needs False. More than 2**40 rows raise
        ValueError unless this is False.

    Returns
    -------
    nx.DiGraph

    """
    import networkx as nx

    if m.nrows != m.ncols:
        # Row i and column i are both node i, so only a square Matrix is an adjacency matrix
        raise ValueError(f"to_networkx needs a square Matrix, not shape {m.shape}")
    if create_isolates and m.nrows > _MAX_ISOLATES:
        raise ValueError(
            f"Too many nodes to create: the Matrix has {m.nrows} rows. "
            "Use create_isolates=False to create only the nodes that have edges."
        )
    rows, cols, vals = m.to_coo()
    G = nx.DiGraph()
    # Added first and in index order, so the nodes iterate in that order and not in
    # the order the edges name them: from_networkx then gives back the same matrix
    # (without its empty rows and columns if create_isolates is False).
    if create_isolates:
        G.add_nodes_from(range(m.nrows))
    else:
        G.add_nodes_from(np.union1d(rows, cols).tolist())
    rows = rows.tolist()
    cols = cols.tolist()
    if edge_attribute is None:
        G.add_edges_from(zip(rows, cols, strict=True))
    else:
        G.add_weighted_edges_from(
            zip(rows, cols, vals.tolist(), strict=True), weight=edge_attribute
        )
    return G

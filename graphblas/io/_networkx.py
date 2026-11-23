from itertools import chain, compress, repeat
from operator import methodcaller

import numpy as np

from ..dtypes import lookup_dtype


def from_networkx(G, nodelist=None, dtype=None, weight="weight", name=None):
    """Create a square adjacency Matrix from a networkx Graph.

    Parameters
    ----------
    G : nx.Graph
        Graph to convert
    nodelist : list, optional
        List of nodes in the nx.Graph. If not provided, all nodes will be used.
    dtype : optional
        A built-in data type (bool, int, float or complex). If not provided, it
        is inferred from the weights.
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
        names one the graph does not have (as ``nx.to_scipy_sparse_array`` does).
    ValueError
        If a weight is not a bool, int (at most 64 bits), float or complex scalar,
        or ``dtype`` is a user-defined type.

    Notes
    -----
    When ``dtype`` is given, numpy converts the weights to it first, as
    ``np.array(weights, dtype=dtype)`` does. A weight it cannot convert raises
    numpy's TypeError, ValueError or OverflowError, and some weights convert without
    an error: None becomes nan in a float dtype, and the string ``"3"`` becomes 3.0.

    A graph is read row by row from its adjacency, and a view of one (such as
    ``G.subgraph(nodes)``) edge by edge, which is slower: to convert part of a graph,
    passing ``nodelist`` is faster than passing a subgraph view.

    """
    import networkx as nx

    if dtype is not None:
        dtype = lookup_dtype(dtype)
        if dtype._is_udt:
            # numpy would read the weights as the fields or elements of one value of
            # the type
            raise ValueError(
                f"dtype must be a built-in bool, int, float or complex type, not the UDT {dtype}"
            )
        dtype = dtype.np_type

    # The checks of the graph and nodelist below are nx.to_scipy_sparse_array's, so
    # the errors and the node order are the same. Reading the graph here, not
    # through scipy, skips scipy's coo -> csr conversion and the scipy.sparse import
    # (about 100 ms on its own).
    from .. import backend
    from ..core.matrix import Matrix

    if len(G) == 0:
        raise nx.NetworkXError("Graph has no nodes or edges")

    subset = False
    if nodelist is None:
        nodelist = list(G)
        nlen = len(G)
    else:
        nlen = len(nodelist)
        if nlen == 0:
            raise nx.NetworkXError("nodelist has no nodes")
        nodeset = set(G.nbunch_iter(nodelist))
        if nlen != len(nodeset):
            for n in nodelist:
                if n not in G:
                    raise nx.NetworkXError(f"Node {n} in nodelist is not in G")
            raise nx.NetworkXError("nodelist contains duplicates.")
        subset = nlen < len(G)

    if type(getattr(G, "_adj", None)) is dict:
        # A graph, not a view of one: read its adjacency row by row
        return _from_adjacency(G, nodelist, nlen, subset, dtype, weight, name)

    # A view, such as a subgraph view or an undirected view of a directed graph. Its
    # rows need not agree (an edge filter may show u -> v and hide v -> u), so read
    # each edge once from G.edges, as nx.to_scipy_sparse_array does, and mirror it.
    if subset:
        G = G.subgraph(nodelist)
    index = dict(zip(nodelist, range(nlen), strict=True))
    if weight is None:
        edges = ((u, v, 1) for u, v in G.edges())  # every edge counts 1
    else:
        edges = G.edges(data=weight, default=1)
    coefficients = zip(*((index[u], index[v], wt) for u, v, wt in edges), strict=True)
    try:
        row, col, data = coefficients
    except ValueError:
        # there is no edge in the (sub)graph
        row, col, data = (), (), ()

    values = _weights(data, dtype, weight)
    if values.size == 0:
        # With no edges there is no weight to infer a dtype from, and the values are
        # float64 when dtype is not given, as nx.to_scipy_sparse_array gives them.
        return Matrix(lookup_dtype(values.dtype), nrows=nlen, ncols=nlen, name=name)
    rows = np.array(row, dtype=np.uint64)
    cols = np.array(col, dtype=np.uint64)
    if not G.is_directed():
        # Mirror each edge into the other triangle. A self-loop is its own
        # mirror, so it is stored once with its own weight. (nx.to_scipy_sparse_array
        # mirrors every entry and sums ``wt + wt - wt`` on the diagonal instead,
        # which turns an infinite self-loop into nan, overflows a large finite one,
        # and cannot be written in an unsigned dtype.)
        offdiag = rows != cols
        rows, cols = np.concatenate([rows, cols[offdiag]]), np.concatenate([cols, rows[offdiag]])
        values = np.concatenate([values, values[offdiag]])
    if G.is_multigraph():
        return _sum_parallel_edges(rows, cols, values, nlen, name)
    if backend == "suitesparse" and (values[[0]] == values).all():
        # Every edge has the same weight, as in an unweighted graph, so store the value
        # once (iso), as ``from_scipy_sparse`` does. SuiteSparse 10.5.0 and later do not
        # find that out after a build.
        A = Matrix(lookup_dtype(values.dtype), nrows=nlen, ncols=nlen, name=name)
        A.ss.build_scalar(rows, cols, values[0])
        return A
    # A simple graph has no repeated coordinate, so it needs no accumulator
    return Matrix.from_coo(rows, cols, values, nrows=nlen, ncols=nlen, name=name)


def _weights(data, dtype, weight):
    """The weights ``data`` as a numpy array, or ValueError if a Matrix cannot hold them."""
    from ..core.udt import _builtin_dtype

    values = np.array(data, dtype=dtype)
    if values.ndim != 1 or values.dtype.kind not in "biufc":
        # Weights a Matrix cannot hold: objects (ints beyond 64 bits give an object
        # array too), strings (a <U array), and sequences that all have the same
        # length, which give a 2-D array that from_coo would read as a UDT.
        # nx.to_scipy_sparse_array rejects them too, but its error depends on the scipy
        # version, and without scipy it raises ImportError.
        got = f"dtype {values.dtype}" if values.ndim == 1 else f"arrays of shape {values.shape[1:]}"
        raise ValueError(
            "edge weights must be bool, int (at most 64 bits), float or complex scalars; "
            f"attribute {weight!r} gives {got}"
        )
    if values.size > 0 and _builtin_dtype(values.dtype) is None:
        # A numpy type that GraphBLAS has no type for, such as float16, would make the
        # Matrix a UDT. lookup_dtype would register one, so check without it.
        raise ValueError(
            f"edge weights must have a GraphBLAS type; attribute {weight!r} gives dtype "
            f"{values.dtype}"
        )
    return values


def _sum_parallel_edges(rows, cols, values, nlen, name):
    """The Matrix of a multigraph, from coo arrays with an entry for each parallel edge."""
    from .. import backend
    from ..binary import plus
    from ..core.matrix import Matrix

    # Parallel edges share a coordinate; summing them with ``plus`` matches
    # scipy's coo -> csr accumulation. SuiteSparse sums the entries of a coordinate
    # in the order they come, which is the order of their keys.
    A = Matrix.from_coo(rows, cols, values, nrows=nlen, ncols=nlen, dup_op=plus, name=name)
    if backend == "suitesparse":
        # The sums can all be the same, as when no edge is parallel to another. Then
        # store that value once (iso), as ``from_scipy_sparse`` does.
        sums = A.to_coo(rows=False, columns=False, sort=False)[2]
        if (sums[[0]] == sums).all():
            A(A.S) << sums[0]
    return A


def _from_adjacency(G, nodelist, nlen, subset, dtype, weight, name):
    """from_networkx for a graph that is not a view, whose ``_adj`` is a dict.

    Row ``u`` of the Matrix is ``G._adj[u]``. For an undirected graph the rows list
    each edge in both directions (both share one attribute dict) and each self-loop
    once, which is the mirrored edge list that from_networkx builds for a view. The
    rows are read with ``map`` and ``chain``, which run no Python code for each entry,
    and are already grouped, so a simple graph is imported as CSR with unsorted
    columns instead of being built from coo arrays, which sorts every entry.
    """
    from .. import backend
    from ..core.matrix import Matrix

    nbrs = list(map(G._adj.__getitem__, nodelist))
    indptr = np.zeros(nlen + 1, np.int64)
    np.cumsum(np.fromiter(map(len, nbrs), np.int64, nlen), out=indptr[1:])
    ids = _neighbor_ids(G, nodelist, nlen, subset, nbrs, int(indptr[-1]))
    # The data of each edge; for a multigraph, the dict of its parallel edges by key
    entries = chain.from_iterable(map(_values, nbrs))
    if subset:
        # Drop the neighbors outside nodelist, whose id is -1
        keep = ids >= 0
        ids = ids[keep]
        indptr = np.concatenate([[0], np.cumsum(keep)])[indptr]
        entries = compress(entries, keep.tolist())
    if ids.size == 0:
        # No edges: the dtype is FP64 if not given, as for a view
        dtype = lookup_dtype(np.float64 if dtype is None else dtype)
        return Matrix(dtype, nrows=nlen, ncols=nlen, name=name)
    get_weight = methodcaller("get", weight, 1)
    if G.is_multigraph():
        keydicts = list(entries)
        nparallel = np.fromiter(map(len, keydicts), np.int64, len(keydicts))
        if weight is None:
            data = np.ones(int(nparallel.sum()), np.int64)  # every edge counts 1
        else:
            data = list(map(get_weight, chain.from_iterable(map(_values, keydicts))))
        values = _weights(data, dtype, weight)
        rows = np.repeat(np.arange(nlen, dtype=np.uint64), np.diff(indptr))
        rows = np.repeat(rows, nparallel)
        cols = np.repeat(ids.astype(np.uint64), nparallel)
        return _sum_parallel_edges(rows, cols, values, nlen, name)
    if weight is None:
        # Every entry is 1, an INT64 if dtype is not given
        values = np.ones(1, np.int64 if dtype is None else dtype)
        is_iso = True
    else:
        values = _weights(list(map(get_weight, entries)), dtype, weight)
        # Store a value that every edge has once (iso), as ``from_scipy_sparse`` does
        is_iso = backend == "suitesparse" and bool((values[[0]] == values).all())
        if is_iso:
            values = values[:1]
    indptr = indptr.astype(np.uint64)
    cols = ids.astype(np.uint64)
    if backend == "suitesparse":
        return Matrix.ss.import_csr(
            nrows=nlen,
            ncols=nlen,
            indptr=indptr,
            col_indices=cols,
            values=values,
            is_iso=is_iso,
            sorted_cols=False,
            take_ownership=True,
            name=name,
        )
    values = values[0] if is_iso else values
    return Matrix.from_csr(indptr, cols, values, nrows=nlen, ncols=nlen, name=name)


_values = methodcaller("values")


def _neighbor_ids(G, nodelist, nlen, subset, nbrs, nnz):
    """The position in nodelist of each neighbor in ``nbrs``, in order, or -1 if none."""
    # Python int labels (not bool, numpy ints or floats), such as nx.path_graph and
    # nx.from_scipy_sparse_array make, are looked up with numpy instead of a dict.
    # numpy would read a neighbor 2.5 as 2, so for a subset every node of G must be an
    # int, not only those in nodelist.
    if all(type(u) is int for u in nodelist) and (not subset or all(type(u) is int for u in G)):
        try:
            labels = np.fromiter(nodelist, np.int64, nlen)
            raw = np.fromiter(chain.from_iterable(nbrs), np.int64, nnz)
        except (OverflowError, TypeError, ValueError):
            pass  # an int beyond 64 bits, or a neighbor that numpy cannot read as an int
        else:
            return _positions(labels, raw)
    index = dict(zip(nodelist, range(nlen), strict=True))
    return np.fromiter(map(index.get, chain.from_iterable(nbrs), repeat(-1)), np.int64, nnz)


def _positions(labels, raw):
    """The position of each of ``raw`` in ``labels``, or -1 if it is not one of them.

    ``labels`` are distinct int64 values.
    """
    lo, hi = int(labels.min()), int(labels.max())
    if hi - lo < 4 * labels.size + 1024:
        # Dense labels, such as 0 to n - 1: look the ids up in a table indexed by label
        table = np.full(hi - lo + 1, -1, np.int64)
        table[labels - lo] = np.arange(labels.size)
        inside = (raw >= lo) & (raw <= hi)
        if inside.all():
            return table[raw - lo]
        ids = np.full(raw.size, -1, np.int64)
        ids[inside] = table[raw[inside] - lo]
        return ids
    order = np.argsort(labels)
    ordered = labels[order]
    pos = np.searchsorted(ordered, raw)
    np.minimum(pos, labels.size - 1, out=pos)
    return np.where(ordered[pos] == raw, order[pos], -1)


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

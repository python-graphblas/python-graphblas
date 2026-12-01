import functools
import sys
import types
from io import BytesIO, StringIO

import numpy as np
import pytest

import graphblas as gb
from graphblas import Matrix, Vector, dtypes
from graphblas.exceptions import GraphblasException, OutputIsReadonly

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


# Reading scipy's arrays in place: ``from_scipy_sparse(A, copy=False)``
can_borrow = suitesparse and hasattr(gb.core.lib, "GxB_load_Matrix_from_Container")


def _is_readonly(A):
    lib = gb.core.lib
    val = gb.core.ffi.new("int32_t*")
    assert lib.GrB_Matrix_get_INT32(A.gb_obj[0], val, lib.GxB_IS_READONLY) == lib.GrB_SUCCESS
    return bool(val[0])


def _is_valid(A):
    lib = gb.core.lib
    info = lib.GxB_Matrix_fprint(A.gb_obj[0], gb.core.NULL, lib.GxB_SILENT, gb.core.NULL)
    return info == lib.GrB_SUCCESS


def _compressed(format, index_dtype=np.int32, dtype=np.float64, shape=(5, 7)):
    """A csr or csc array in canonical format, with empty rows and three entries in row 2
    and in column 2.
    """
    rng = np.random.default_rng(0)
    dense = 1 + rng.integers(0, 9, shape) * (rng.random(shape) < 0.4)
    dense[1::2] = 0
    dense[2, :3] = [1, 2, 3]
    dense[:3, 2] = [4, 5, 6]
    dense = dense.astype(dtype)
    a = (ss.csr_array if format == "csr" else ss.csc_array)(dense)
    a.indptr = a.indptr.astype(index_dtype)
    a.indices = a.indices.astype(index_dtype)
    assert a.has_canonical_format
    return a


def _arrays(a):
    return [a.indptr.copy(), a.indices.copy(), a.data.copy()]


def _same_arrays(a, arrays):
    return all(
        np.array_equal(x, y) for x, y in zip([a.indptr, a.indices, a.data], arrays, strict=True)
    )


@pytest.mark.skipif("not ss")
@pytest.mark.parametrize("format", ["csr", "csc"])
@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
def test_from_scipy_sparse_copy_false(format, index_dtype):
    """A csr or csc array in canonical format is read in place with ``copy=False``.

    The Matrix equals the one copied from it, is stored by row for csr and by column for
    csc, uses the arrays of ``a`` themselves, and is valid by SuiteSparse's full check.
    """
    dtypes_ = [bool, np.int8, np.uint16, np.int32, np.uint64, np.float32, np.float64]
    if dtypes._supports_complex:
        dtypes_.append(np.complex128)
    for dtype in dtypes_:
        a = _compressed(format, index_dtype, dtype)
        expected = gb.io.from_scipy_sparse(a)
        if not can_borrow:
            match = "backend always copies" if not suitesparse else "10.0 or later"
            with pytest.raises(ValueError, match=match):
                gb.io.from_scipy_sparse(a, copy=False)
            A = gb.io.from_scipy_sparse(a, copy=None)  # copies
            assert A.isequal(expected, check_dtype=True)
            continue
        for copy in [False, None]:
            A = gb.io.from_scipy_sparse(a, copy=copy, name="borrowed")
            assert A.name == "borrowed"
            assert _is_readonly(A)
            assert _is_valid(A)
            assert A.isequal(expected, check_dtype=True)
            assert A.ss.format == format
            np.testing.assert_array_equal(A.to_dense(fill_value=0), a.toarray())
    # A change to the values of ``a`` shows in A: they are the same memory
    a = _compressed(format, index_dtype)
    if can_borrow:
        A = gb.io.from_scipy_sparse(a, copy=False)
        a.data[0] = 100
        assert A.reduce_scalar(gb.monoid.max).new().value == 100
    # The default still copies
    A = gb.io.from_scipy_sparse(a)
    assert not can_borrow or not _is_readonly(A)


@pytest.mark.skipif("not ss")
@pytest.mark.skipif("not can_borrow")
def test_from_scipy_sparse_copy_false_empty():
    """Arrays with no entries, and shapes with no rows or columns, are read in place."""
    for format in ["csr", "csc"]:
        cls = ss.csr_array if format == "csr" else ss.csc_array
        for shape in [(3, 4), (0, 0), (0, 5), (5, 0)]:
            a = cls(shape)
            A = gb.io.from_scipy_sparse(a, copy=False)
            assert A.shape == shape
            assert A.nvals == 0
            assert _is_readonly(A)
            assert _is_valid(A)


@pytest.mark.skipif("not ss")
@pytest.mark.parametrize("format", ["csr", "csc"])
def test_from_scipy_sparse_copy_false_cannot(format):
    """``copy=False`` raises ValueError when the arrays cannot be read in place, and
    ``copy=None`` copies them instead.
    """
    a = _compressed(format)
    unsorted = a.copy()
    j = unsorted.indptr[2]  # the third row (column) has at least two entries
    assert unsorted.indptr[3] - j >= 2
    unsorted.indices[[j, j + 1]] = unsorted.indices[[j + 1, j]]
    unsorted.data[[j, j + 1]] = unsorted.data[[j + 1, j]]
    unsorted.has_sorted_indices = False
    repeated = a.copy()
    repeated.indices[j + 1] = repeated.indices[j]
    repeated.has_canonical_format = False
    strided = a.copy()
    strided.data = np.repeat(a.data, 2)[::2]
    small_index = a.copy()
    small_index.indices = a.indices.astype(np.int16)
    cases = [
        (a.tocoo(), "only csr and csc arrays"),
        (a.tolil(), "only csr and csc arrays"),
        (unsorted, "must be sorted with no repeats"),
        (repeated, "must be sorted with no repeats"),
        (strided, "data are not a contiguous"),
        (small_index, "indices have data type int16"),
    ]
    for b, match in cases:
        expected = gb.io.from_scipy_sparse(b, dup_op=gb.binary.plus)
        if can_borrow:
            with pytest.raises(ValueError, match=match):
                gb.io.from_scipy_sparse(b, copy=False)
        else:
            with pytest.raises(ValueError, match="backend always copies|10.0 or later"):
                gb.io.from_scipy_sparse(b, copy=False)
        if b is repeated:
            with pytest.raises(ValueError, match="Duplicate indices found"):
                gb.io.from_scipy_sparse(b, copy=None)
            A = gb.io.from_scipy_sparse(b, copy=None, dup_op=gb.binary.plus)
        else:
            A = gb.io.from_scipy_sparse(b, copy=None)
        assert A.isequal(expected, check_dtype=True)
        assert not can_borrow or not _is_readonly(A)


@pytest.mark.skipif("not ss")
@pytest.mark.skipif("not can_borrow")
@pytest.mark.parametrize("format", ["csr", "csc"])
def test_from_scipy_sparse_copy_false_invalid(format):
    """Arrays that would make SuiteSparse read out of bounds raise ValueError.

    scipy accepts each of these; its cached ``has_canonical_format`` stays True. The
    test fails if ``copy=False`` or ``copy=None`` returns a Matrix that reads them.
    """
    a = _compressed(format)
    nmajor, nminor = a.shape if format == "csr" else a.shape[::-1]
    too_big = a.copy()
    too_big.indices[-1] = nminor
    negative = a.copy()
    negative.indices[0] = -1
    decreasing = a.copy()
    decreasing.indptr[1] = decreasing.indptr[2] + 1
    nonzero_start = a.copy()
    nonzero_start.indptr = a.indptr + 1
    too_short = a.copy()
    too_short.indptr = a.indptr[:-1]
    too_few = a.copy()
    too_few.indices = a.indices[:-1]
    too_few.data = a.data[:-1]
    cases = [
        (too_big, "an index is out of range"),
        (negative, "an index is out of range"),
        (decreasing, "the index pointers decrease"),
        (nonzero_start, "the index pointers start at 1, not 0"),
        (too_short, f"there are {nmajor} index pointers, not {nmajor + 1}"),
        (too_few, f"the index pointers count {a.nnz} entries, more than the {a.nnz - 1}"),
    ]
    for b, reason in cases:
        b.has_canonical_format = True
        for copy in [False, None]:
            with pytest.raises(ValueError, match=f"scipy.sparse array are invalid: {reason}"):
                gb.io.from_scipy_sparse(b, copy=copy)


@pytest.mark.skipif("not ss")
@pytest.mark.skipif("not can_borrow")
@pytest.mark.parametrize("format", ["csr", "csc"])
def test_from_scipy_sparse_copy_false_is_read_only(format):
    """Every operation that would change a Matrix read in place raises OutputIsReadonly.

    The Matrix and scipy's arrays stay as they were. ``clear`` instead empties it,
    leaving an ordinary Matrix. The test fails if GraphBLAS writes to scipy's arrays,
    or if ``ss.export(give_ownership=True)`` hands them over (NumPy would free them).
    """
    a = _compressed(format, shape=(6, 6))
    arrays = _arrays(a)
    B = Matrix.from_dense(np.ones((6, 6)))
    v = Vector.from_dense(np.ones(6))
    coo = a.tocoo()
    r, c = int(coo.row[0]), int(coo.col[0])

    def setitem(A):
        A[0, 0] = 5.0

    def setrow(A):
        A[0, :] = v

    def delitem(A):
        del A[r, c]

    def update(A):
        A << A.mxm(B)

    def accum(A):
        A(gb.binary.plus) << B

    def masked(A):
        A(B.S) << B

    def iadd(A):
        A += B

    writes = [
        setitem,
        setrow,
        delitem,
        update,
        accum,
        masked,
        iadd,
        lambda A: A.update(A.apply(gb.unary.abs)),
        lambda A: A.resize(8, 8),
        lambda A: A.setdiag(3.0),
        lambda A: A.build([0], [0], [1.0]),
        lambda A: A.ss.config.__setitem__("format", "by_col"),
        lambda A: A.ss.config.__setitem__("sparsity_control", "bitmap"),
        lambda A: A.ss.unpack("csr"),
        lambda A: A.ss.pack_csr(**Matrix.from_dense(np.eye(6)).ss.export("csr")),
        lambda A: A.ss.export("csr", give_ownership=True),
        lambda A: A.ss.export(give_ownership=True),
        lambda A: A.ss.build_diag(v),
        lambda A: A.ss.build_scalar([0], [0], 1.0),
        lambda A: A.ss.concat([[B]]),
        lambda A: A.ss.reshape(4, 9, inplace=True),
    ]
    for write in writes:
        A = gb.io.from_scipy_sparse(a, copy=False)
        expected = A.dup()
        with pytest.raises(OutputIsReadonly):
            write(A)
        assert _is_readonly(A)
        assert A.isequal(expected, check_dtype=True)
        assert _same_arrays(a, arrays)
    # Reads, copies and exports that copy work, and leave A read-only
    A = gb.io.from_scipy_sparse(a, copy=False)
    expected = gb.io.from_scipy_sparse(a)
    A.wait()
    D = A.dup()
    assert not _is_readonly(D)
    D[0, 0] = 5.0
    info = A.ss.export("csr")
    assert info["values"].size == a.nnz
    assert (gb.io.to_scipy_sparse(A, format) != a).nnz == 0
    assert A.mxm(A.T).new().isequal(expected.mxm(expected.T).new())
    assert _is_readonly(A)
    assert A.isequal(expected, check_dtype=True)
    assert _same_arrays(a, arrays)
    # clear (as does build, which clears first) leaves an ordinary Matrix
    A.clear()
    assert not _is_readonly(A)
    A[0, 0] = 1.0
    assert A.nvals == 1
    assert _same_arrays(a, arrays)


@pytest.mark.skipif("not suitesparse")
@pytest.mark.skipif("not hasattr(gb.core.lib, 'GxB_Vector_load')")
def test_export_give_ownership_of_read_only_vector():
    """A Vector whose array GraphBLAS does not own refuses to give it away.

    SuiteSparse exports it as if it owned the array, and NumPy would then free it.
    """
    ffi, lib = gb.core.ffi, gb.core.lib
    buf = np.arange(1, 5, dtype=np.int64)
    v = Vector(int, 4)
    ptr = ffi.new("void**", ffi.cast("void*", buf.ctypes.data))
    info = lib.GxB_Vector_load(
        v._carg, ptr, lib.GrB_INT64, 4, buf.nbytes, lib.GxB_IS_READONLY, gb.core.NULL
    )
    assert info == lib.GrB_SUCCESS
    with pytest.raises(OutputIsReadonly, match="cannot give them away"):
        v.ss.export(give_ownership=True)
    assert v.ss.export()["values"].tolist() == [1, 2, 3, 4]
    v.clear()
    assert buf.tolist() == [1, 2, 3, 4]


@pytest.mark.skipif("not ss")
@pytest.mark.skipif("not can_borrow")
def test_from_scipy_sparse_copy_false_keeps_arrays_alive():
    """The Matrix keeps the arrays it reads alive until it is freed, and no longer.

    The arrays outlive the scipy array and a reassignment of its attributes. The test
    fails if a borrowed Matrix reads freed memory, or if it never lets the arrays go.
    """
    import gc
    import weakref

    a = _compressed("csr", np.int64)
    expected = gb.io.from_scipy_sparse(a)
    A = gb.io.from_scipy_sparse(a, copy=False)
    # scipy's arrays may be views: watch the arrays that own the memory
    refs = [weakref.ref(x if x.base is None else x.base) for x in [a.indptr, a.indices, a.data]]
    a.data = a.data.copy()  # scipy's array lets go of the old data array
    a.indices = a.indices.copy()
    del a
    gc.collect()
    assert all(ref() is not None for ref in refs)
    # Overwrite freed memory, if any, before reading
    junk = [np.full(1000, -1, dtype=np.int64) for _ in range(100)]
    assert A.isequal(expected, check_dtype=True)
    del junk
    T = A.T  # a view holds A
    del A
    gc.collect()
    assert all(ref() is not None for ref in refs)
    assert T.new().isequal(expected.T.new(), check_dtype=True)
    del T
    gc.collect()
    assert all(ref() is None for ref in refs)


_AT_EXIT_SCRIPT = """
import atexit, gc, weakref
import numpy as np
import scipy.sparse as ss
import graphblas as gb

state = {}


def at_exit():
    alive = [ref() is not None for ref in state["refs"]]
    # Reuse any memory freed so far, then read the Matrix
    junk = [np.full(size // 8, 12345.0) for size in state["sizes"] for _ in range(3)]
    total = state["M"].reduce_scalar().new().value
    print(alive, total == state["expected"], flush=True)


atexit.register(at_exit)  # before the first borrow
n = 100_000
indptr = np.arange(0, 10 * n + 1, 10, dtype=np.int64)
indices = np.tile(np.arange(10, dtype=np.int64) * (n // 10), n)
a = ss.csr_array((np.ones(10 * n), indices, indptr), shape=(n, n))
M = gb.io.from_scipy_sparse(a, copy=False)
state["M"] = M
state["expected"] = M.reduce_scalar().new().value
arrays = [a.indptr, a.indices, a.data]
state["refs"] = [weakref.ref(x if x.base is None else x.base) for x in arrays]
state["sizes"] = [x.nbytes for x in arrays]
del a, arrays, indptr, indices
gc.collect()
"""


@pytest.mark.skipif("not ss")
@pytest.mark.skipif("not can_borrow")
@pytest.mark.slow
def test_from_scipy_sparse_copy_false_keeps_arrays_at_exit(tmp_path):
    """An atexit hook registered before the first borrow can still read the Matrix.

    By default, ``weakref.finalize`` lets go of what it holds at exit, in an atexit hook
    that runs before every hook registered earlier. The test fails if the arrays are gone by
    the time such a hook runs, or if the Matrix then reads freed memory (a wrong sum or a
    crash).
    """
    import os
    import subprocess
    from pathlib import Path

    script = tmp_path / "borrow_at_exit.py"
    script.write_text(_AT_EXIT_SCRIPT)
    env = dict(os.environ)
    root = str(Path(gb.__file__).parent.parent)  # the graphblas under test
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[True, True, True] True"


@pytest.mark.skipif("not ss")
@pytest.mark.skipif("not can_borrow")
def test_from_scipy_sparse_copy_false_threads():
    """Threads can read one Matrix read in place while another tries to change it.

    Every read gives the right answer, every write raises, and scipy's arrays stay as they
    were. Loading the arrays happens once, before the threads start: nothing unloads the
    Matrix afterwards, so no thread can find it empty.
    """
    import threading

    a = _compressed("csr", shape=(40, 30))
    arrays = _arrays(a)
    A = gb.io.from_scipy_sparse(a, copy=False)
    x = Vector.from_dense(np.arange(30, dtype=np.float64))
    expected = gb.io.from_scipy_sparse(a).mxv(x).new()
    errors = []
    stop = threading.Event()

    def reader():
        try:
            for _ in range(200):
                if not A.mxv(x).new().isequal(expected):
                    errors.append("wrong mxv")  # pragma: no cover (fails the test)
                if A.nvals != a.nnz:
                    errors.append("wrong nvals")  # pragma: no cover (fails the test)
        except Exception as exc:  # pragma: no cover (fails the test)
            errors.append(repr(exc))

    def writer():
        while not stop.is_set():
            try:
                A[0, 0] = 1.0
            except OutputIsReadonly:
                pass
            else:  # pragma: no cover (fails the test)
                errors.append("a write did not raise")
            A.dup()

    prev = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        readers = [threading.Thread(target=reader) for _ in range(3)]
        w = threading.Thread(target=writer)
        w.start()
        for t in readers:
            t.start()
        for t in readers:
            t.join()
        stop.set()
        w.join()
    finally:
        sys.setswitchinterval(prev)
    assert errors == []
    assert _is_readonly(A)
    assert _same_arrays(a, arrays)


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

"""In-memory binsparse interchange (prototype of data-apis/array-api#912): round trips of
Matrix, Vector and graphblas.array_api Arrays through ``__binsparse__``.
"""

import numpy as np
import pytest

import graphblas as gb
from graphblas.core.tensor import _has_container
from graphblas.io import _binsparse

from .conftest import autocompute, supports_udfs

suitesparse = gb.backend == "suitesparse"
# graphblas.array_api makes Arrays with the suitesparse backend and SuiteSparse 10 or later
arrays = suitesparse and _has_container()


def _consistent(obj):
    d = obj.__binsparse_descriptor__()["binsparse"]
    arrays = obj.__binsparse__()
    assert d["data_types"].keys() == arrays.keys()
    for k, a in arrays.items():
        assert np.from_dlpack(a).ndim == 1, k  # binsparse arrays are 1-d
        if k not in {"values", "fill_value"}:
            assert d["data_types"][k] == a.dtype.name


@pytest.mark.skipif(not suitesparse, reason="SuiteSparse formats")
@autocompute
def test_matrix_and_vector_round_trips():
    rng = np.random.default_rng(0)
    M = gb.Matrix.from_coo(*rng.integers(0, 50, (2, 40)), rng.normal(size=40), nrows=50, ncols=60,
                           dup_op=gb.binary.plus)  # fmt: skip
    Mc = M.dup()
    Mc.ss.config["format"] = "by_col"
    cases = {
        "CSR": M,
        "CSC": Mc,
        "DCSR": gb.Matrix.from_coo([0, 10**9], [3, 10**10], [1.0, 2.0], nrows=2**40, ncols=2**40),
        "DMATR": gb.Matrix.from_dense(np.arange(6.0).reshape(2, 3)),
        "DMATC": gb.Matrix.from_dense(np.arange(6.0).reshape(2, 3)),
    }
    cases["DMATC"].ss.config["format"] = "by_col"
    for fmt, A in cases.items():
        assert A.__binsparse_descriptor__()["binsparse"]["format"] == fmt
        _consistent(A)
        assert gb.io.from_binsparse(A).isequal(A, check_dtype=True)
    iso = gb.Matrix.from_coo([0, 1, 2], [2, 1, 0], True, nrows=3, ncols=3)
    assert iso.__binsparse_descriptor__()["binsparse"]["data_types"]["values"] == "iso[bint8]"
    assert gb.io.from_binsparse(iso).isequal(iso, check_dtype=True)
    z = gb.Vector.from_coo([1, 5], [1 + 2j, -2.0], size=8)
    assert z.__binsparse_descriptor__()["binsparse"]["data_types"]["values"] == "complex[float64]"
    assert gb.io.from_binsparse(z).isequal(z, check_dtype=True)
    # A consumer may ask for another format
    want = _binsparse.descriptor(
        "COOR",
        (50, 60),
        M.nvals,
        {"indices_0": "uint64", "indices_1": "uint64", "values": "float64"},
    )
    assert sorted(M.__binsparse__(descriptor=want)) == ["indices_0", "indices_1", "values"]
    assert gb.io.from_binsparse(M, descriptor=want).isequal(M)
    with pytest.raises(TypeError, match="cannot write"):
        M.__binsparse__(descriptor={"binsparse": {**want["binsparse"], "format": "ELL"}})
    # Every 2-d format a consumer may ask for, of a full Matrix (the dense ones need it)
    F = cases["DMATR"]
    for fmt in ["CSR", "CSC", "DCSR", "DCSC", "DMATR", "DMATC", "DMAT", "COOR", "COOC", "COO"]:
        names = _binsparse._ARRAYS.get(fmt, ("indices_0", "indices_1"))
        types = dict.fromkeys(names, "uint64") | {"values": "float64"}
        want = _binsparse.descriptor(fmt, (2, 3), 6, types)
        assert gb.io.from_binsparse(F, descriptor=want).isequal(F), fmt


class _Exported:
    """An object that hands out given binsparse arrays, as another library would."""

    def __init__(self, desc, arrays):
        self.desc, self.arrays = desc, arrays

    def __binsparse_descriptor__(self):
        return self.desc

    def __binsparse__(self, *, descriptor=None):
        return self.arrays


def test_read_what_other_libraries_send():
    indptr, indices = np.array([0, 1, 2], np.int32), np.array([1, 0], np.int32)
    # (the vanilla backend has complex values only as a UDT, which needs Numba)
    if gb.dtypes._supports_complex or supports_udfs:
        # complex[float64] as interleaved float64 (the spec) or as complex128 (SciPy's PR
        # sends it)
        types = {"pointers_to_1": "int32", "indices_1": "int32", "values": "complex[float64]"}
        desc = _binsparse.descriptor("CSR", (2, 3), 2, types)
        values = np.array([1 + 2j, 3j])
        expected = gb.Matrix.from_coo([0, 1], [1, 0], values, nrows=2, ncols=3)
        for vals in [values, values.view(np.float64)]:
            arrays = {"pointers_to_1": indptr, "indices_1": indices, "values": vals}
            M = gb.io.from_binsparse(_Exported(desc, arrays))
            assert M.isequal(expected, check_dtype=True)
    # A structure this side does not expand must not be read as a general matrix
    types = {"pointers_to_1": "int32", "indices_1": "int32", "values": "float64"}
    desc = _binsparse.descriptor("CSR", (2, 3), 2, types)
    desc["binsparse"]["structure"] = "symmetric_lower"
    with pytest.raises(TypeError, match="structure 'symmetric_lower'"):
        gb.io.from_binsparse(_Exported(desc, {"pointers_to_1": indptr, "indices_1": indices,
                                              "values": np.array([1.0, 2.0])}))  # fmt: skip


@pytest.mark.skipif(not arrays, reason="graphblas.array_api needs SuiteSparse 10")
def test_array_round_trips_keep_the_fill():
    xp = pytest.importorskip("graphblas.array_api")
    rng = np.random.default_rng(1)
    for fill in [0.0, 1.0, np.nan]:
        a = np.where(rng.random((3, 4, 5)) < 0.3, rng.normal(size=(3, 4, 5)), fill)
        for x in [xp.asarray(a, fill_value=fill), xp.asarray(a[0], fill_value=fill),
                  xp.asarray(a[0, 0], fill_value=fill)]:  # fmt: skip
            _consistent(x)
            y = xp.sparse.from_binsparse(x)
            assert y.shape == x.shape
            assert np.array_equal(y.todense(), x.todense(), equal_nan=True)
            assert np.array_equal(y.fill_value, x.fill_value, equal_nan=True)
    x = xp.asarray(np.where(rng.random((4, 6)) < 0.3, 2.0, 1.0), fill_value=1.0)
    assert x.__binsparse_descriptor__()["binsparse"]["fill"] is True
    with pytest.raises(ValueError, match="no fill value"):
        gb.io.from_binsparse(x)
    with pytest.raises(BufferError):
        xp.sparse.from_binsparse(x, copy=False)


def test_requested_format_on_either_backend():
    """A Matrix writes the format a consumer asks for, or raises TypeError if it cannot.

    Without SuiteSparse's exports (suitesparse-vanilla) it writes CSR only: the arrays
    must be the ones the asked-for descriptor names.
    """
    M = gb.Matrix.from_coo([0, 1, 1], [2, 0, 1], [1.0, 2.0, 3.0], nrows=2, ncols=3)
    index_types = {"pointers_to_1": "uint64", "indices_1": "uint64"}
    csr = _binsparse.descriptor("CSR", (2, 3), 3, {**index_types, "values": "float64"})
    assert gb.io.from_binsparse(M, descriptor=csr).isequal(M, check_dtype=True)
    coo_types = {"indices_0": "uint64", "indices_1": "uint64", "values": "float64"}
    coo = _binsparse.descriptor("COO", (2, 3), 3, coo_types)
    if suitesparse:
        assert gb.io.from_binsparse(M, descriptor=coo).isequal(M, check_dtype=True)
    else:
        with pytest.raises(
            TypeError, match="cannot write format 'COO' with the suitesparse-vanilla"
        ):
            M.__binsparse__(descriptor=coo)
    int32 = _binsparse.descriptor(
        "CSR", (2, 3), 3, {"pointers_to_1": "int32", "indices_1": "int32", "values": "float64"}
    )
    with pytest.raises(TypeError, match="writes uint64 indices, not int32 for pointers_to_1"):
        M.__binsparse__(descriptor=int32)
    if suitesparse:
        dense = _binsparse.descriptor("DMATR", (2, 3), 3, {"values": "float64"})
        with pytest.raises(TypeError, match="a dense format needs every position stored"):
            M.__binsparse__(descriptor=dense)


def test_round_trips_on_either_backend():
    # Without SuiteSparse's formats, a Matrix writes CSR and a Vector CVEC
    M = gb.Matrix.from_coo([0, 1, 1], [2, 0, 1], [1.0, 2.0, 3.0], nrows=2, ncols=3)
    v = gb.Vector.from_coo([1, 4], [5, 6], size=6)
    if not suitesparse:
        assert M.__binsparse_descriptor__()["binsparse"]["format"] == "CSR"
        assert v.__binsparse_descriptor__()["binsparse"]["format"] == "CVEC"
    for x in [M, v]:
        _consistent(x)
        assert gb.io.from_binsparse(x).isequal(x, check_dtype=True)
    # A Vector writes only its own format
    assert v.__binsparse__(descriptor=v.__binsparse_descriptor__()).keys() == {
        "indices_0",
        "values",
    }
    dvec = _binsparse.descriptor("DVEC", (6,), 6, {"values": "int64"})
    with pytest.raises(TypeError, match="converting to another format is not supported yet"):
        v.__binsparse__(descriptor=dvec)


@pytest.mark.skipif(not suitesparse, reason="SuiteSparse formats")
def test_dense_vector_round_trips():
    v = gb.Vector.from_dense(np.arange(4.0))
    assert v.__binsparse_descriptor__()["binsparse"]["format"] == "DVEC"
    _consistent(v)
    assert gb.io.from_binsparse(v).isequal(v, check_dtype=True)


def test_read_csc():
    # A CSC from another library, as SuiteSparse imports it or as from_csc reads it
    indptr, indices = np.array([0, 1, 1, 2], np.int64), np.array([1, 0], np.int64)
    types = {"pointers_to_1": "int64", "indices_1": "int64", "values": "float64"}
    desc = _binsparse.descriptor("CSC", (2, 3), 2, types)
    arrays = {"pointers_to_1": indptr, "indices_1": indices, "values": np.array([1.0, 2.0])}
    expected = gb.Matrix.from_coo([1, 0], [0, 2], [1.0, 2.0], nrows=2, ncols=3)
    assert gb.io.from_binsparse(_Exported(desc, arrays)).isequal(expected, check_dtype=True)


_COO_LEVEL = {"level_desc": "sparse", "rank": 1, "level": {"level_desc": "element"}}


def test_read_refuses_what_it_cannot_read():
    types = {"indices_0": "uint64", "values": "float64"}
    arrays = {"indices_0": np.array([0, 2], np.uint64), "values": np.array([1.0, 2.0])}
    expected = gb.Vector.from_coo([0, 2], [1.0, 2.0], size=3)

    def read(arrays=arrays, **binsparse):
        desc = _binsparse.descriptor("CVEC", (3,), 2, types)
        desc["binsparse"].update(binsparse)
        return gb.io.from_binsparse(_Exported(desc, arrays))

    assert read().isequal(expected, check_dtype=True)
    assert read(format={"custom": {"level": _COO_LEVEL}}).isequal(expected, check_dtype=True)
    with pytest.raises(TypeError, match="unsupported version '0.2'"):
        read(version="0.2")
    with pytest.raises(TypeError, match="unsupported data type 'float16'"):
        read(data_types={**types, "values": "float16"})
    with pytest.raises(ValueError, match="differ from data_types"):
        read(arrays={"values": arrays["values"]})
    with pytest.raises(TypeError, match="unsupported format 'ELL'"):
        read(format="ELL")
    with pytest.raises(TypeError, match="one sparse root level"):
        read(format={"custom": {"level": {**_COO_LEVEL, "level_desc": "dense"}}})
    with pytest.raises(TypeError, match="must cover every dimension"):
        read(format={"custom": {"level": {**_COO_LEVEL, "rank": 2}}})
    # Three dimensions are an Array, not a Matrix or Vector
    types3 = dict.fromkeys(["indices_0", "indices_1", "indices_2"], "uint64")
    types3["values"] = "float64"
    desc3 = _binsparse.descriptor({"custom": {"level": {**_COO_LEVEL, "rank": 3}}}, (2, 2, 2), 1,
                                  types3)  # fmt: skip
    arrays3 = {k: np.array([1], np.uint64) for k in types3} | {"values": np.array([1.0])}
    with pytest.raises(TypeError, match="1 or 2 dimensions, not 3"):
        gb.io.from_binsparse(_Exported(desc3, arrays3))


def test_read_a_transposed_coo():
    # A custom format's "transpose" says which axis of the array each stored axis is
    rows, cols = np.array([0, 1, 1], np.uint64), np.array([2, 0, 1], np.uint64)
    values = np.array([1.0, 2.0, 3.0])
    expected = gb.Matrix.from_coo(rows, cols, values, nrows=2, ncols=3)
    fmt = {"custom": {"transpose": [1, 0], "level": {**_COO_LEVEL, "rank": 2}}}
    types = {"indices_0": "uint64", "indices_1": "uint64", "values": "float64"}
    desc = _binsparse.descriptor(fmt, (2, 3), 3, types)
    arrays = {"indices_0": cols, "indices_1": rows, "values": values}
    assert gb.io.from_binsparse(_Exported(desc, arrays)).isequal(expected, check_dtype=True)


class _DLPack:
    """An array that numpy reads only through DLPack, as one from another library."""

    def __init__(self, a):
        self._a = a

    def __dlpack__(self, **kwargs):
        return self._a.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self._a.__dlpack_device__()


def test_read_arrays_that_are_not_numpy():
    # The arrays come through DLPack, or as anything numpy.asarray takes
    types = {"indices_0": "uint64", "values": "float64"}
    desc = _binsparse.descriptor("CVEC", (3,), 2, types)
    expected = gb.Vector.from_coo([0, 2], [1.0, 2.0], size=3)
    for wrap in [_DLPack, list]:
        arrays = {
            "indices_0": wrap(np.array([0, 2], np.uint64)),
            "values": wrap(np.array([1.0, 2.0])),
        }
        assert gb.io.from_binsparse(_Exported(desc, arrays)).isequal(expected, check_dtype=True)


@pytest.mark.skipif(not arrays, reason="graphblas.array_api needs SuiteSparse 10")
def test_array_stored_by_column():
    """An Array stored by column (a transpose) writes CSC, DCSC or DMATC in its own shape."""
    xp = pytest.importorskip("graphblas.array_api")
    a = np.array([[0, 1.0, 0], [2.0, 0, 3.0]])
    H = gb.Matrix.from_coo([0, 10**9], [3, 10**10], [1.0, 2.0], nrows=2**40, ncols=2**40)
    F = gb.Matrix.from_dense(np.arange(6.0).reshape(2, 3))
    for x, fmt in [(xp.asarray(a).T, "CSC"), (xp.asarray(H).T, "DCSC"), (xp.asarray(F).T, "DMATC")]:
        b = x.__binsparse_descriptor__()["binsparse"]
        assert b["format"] == fmt
        assert b["shape"] == list(x.shape)
        _consistent(x)
        y = xp.sparse.from_binsparse(x)
        assert y.shape == x.shape
        assert xp.all(y == x)


@pytest.mark.skipif(not arrays, reason="graphblas.array_api needs SuiteSparse 10")
def test_array_writes_a_requested_format():
    xp = pytest.importorskip("graphblas.array_api")
    a = np.array([[1.0, 1.0, 5.0], [2.0, 1.0, 3.0]])
    x = xp.asarray(a, fill_value=1.0)
    names = {"pointers_to_1": "uint64", "indices_1": "uint64", "values": "float64"}
    want = _binsparse.descriptor("CSC", (2, 3), 3, names, fill_type="float64")
    assert sorted(x.__binsparse__(descriptor=want)) == sorted(want["binsparse"]["data_types"])
    y = xp.sparse.from_binsparse(x, descriptor=want)
    assert y.fill_value == 1.0
    assert xp.all(y == x)
    # Only a 2-d Array writes another format; 0-d has none
    v = xp.asarray(np.array([0.0, 2.0]))
    dvec = _binsparse.descriptor("DVEC", (2,), 2, {"values": "float64"})
    with pytest.raises(TypeError, match="cannot write a 1-d array as 'DVEC'"):
        v.__binsparse__(descriptor=dvec)
    with pytest.raises(TypeError, match="a 0-d array has no sparse format"):
        xp.asarray(5.0).__binsparse_descriptor__()


def test_sparse_from_binsparse_refuses_0d():
    # (it raises before making an Array, so on any backend)
    xp = pytest.importorskip("graphblas.array_api")
    desc = _binsparse.descriptor({"custom": {"level": {**_COO_LEVEL, "rank": 0}}}, (), 1,
                                 {"values": "float64"})  # fmt: skip
    with pytest.raises(TypeError, match="a 0-d array has no sparse format"):
        xp.sparse.from_binsparse(_Exported(desc, {"values": np.array([1.0])}))


@pytest.mark.skipif(not arrays, reason="graphblas.array_api needs SuiteSparse 10")
def test_asarray_of_binsparse():
    """Asarray reads an object with __binsparse__ with its fill, and checks or casts."""
    xp = pytest.importorskip("graphblas.array_api")
    types = {"indices_0": "uint64", "values": "float64"}
    desc = _binsparse.descriptor("CVEC", (3,), 2, types, fill_type="float64")
    arrays = {"indices_0": np.array([0, 2], np.uint64), "values": np.array([1.0, 2.0]),
              "fill_value": np.array([7.0])}  # fmt: skip
    x = xp.asarray(_Exported(desc, arrays))
    assert x.fill_value == 7.0
    assert np.array_equal(np.asarray(x.todense()), [1.0, 7.0, 2.0])
    assert xp.asarray(_Exported(desc, arrays), fill_value=7.0).fill_value == 7.0
    with pytest.raises(ValueError, match="fill_value=0 differs from the binsparse array's"):
        xp.asarray(_Exported(desc, arrays), fill_value=0)
    y = xp.asarray(_Exported(desc, arrays), dtype=xp.float32)
    assert y.dtype == xp.float32
    assert np.array_equal(np.asarray(y.todense()), np.array([1.0, 7.0, 2.0], np.float32))

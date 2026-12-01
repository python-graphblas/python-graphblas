"""In-memory binsparse interchange (a prototype of data-apis/array-api#912).

``__binsparse_descriptor__()`` returns a dict equal to a parsed binsparse JSON descriptor
(https://graphblas.org/binsparse-specification/), and ``__binsparse__()`` returns the named
arrays it describes. ``from_binsparse(x)`` reads any object with both methods.

Formats written: CVEC and DVEC for vectors; CSR, CSC, DCSR, DCSC, DMATR and DMATC for
matrices, as SuiteSparse stores them; a custom format with one sparse root level (COO) for
n-d arrays. Formats read: those, and COOR, COOC and COO. Value modifiers: ``iso[...]``,
``complex[...]`` and ``bint8``; a ``fill_value`` array when ``"fill": true``.
"""

import numpy as np

VERSION = "0.1"

# binsparse data type names and numpy's
_NAMES = {
    "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64", "float32", "float64",
}  # fmt: skip


def _encode_values(values, dtype, iso):
    """``(type name, array)`` for stored values of the numpy ``dtype``."""
    values = np.asarray(values)
    if iso:
        values = values[:1]
    if dtype.kind == "b":
        name, values = "bint8", values.astype(np.uint8)
    elif dtype.kind == "c":
        # (complex[float64]: real and imaginary parts alternate in a float64 array)
        name = f"complex[float{dtype.itemsize * 4}]"
        values = np.ascontiguousarray(values).view(np.dtype(f"float{dtype.itemsize * 4}"))
    else:
        name = dtype.name
    return (f"iso[{name}]" if iso else name), values


def _decode_values(name, values, nvals):
    """The stored values as numpy, from the binsparse type ``name``."""
    values = np.asarray(values)
    iso = name.startswith("iso[")
    if iso:
        name = name[4:-1]
    if name == "bint8":
        values = values.astype(bool)
    elif name.startswith("complex["):
        inner = np.dtype(name[8:-1])
        complex_dtype = np.dtype(f"complex{inner.itemsize * 16}")
        if values.dtype != complex_dtype:
            # The spec's interleaved reals; DLPack also carries complex arrays as they are,
            # which SciPy's and pydata/sparse's prototypes send (their open PRs).
            values = np.ascontiguousarray(values, inner).view(complex_dtype)
    elif name not in _NAMES:
        raise TypeError(f"binsparse: unsupported data type {name!r}")
    if iso:
        values = np.broadcast_to(values[:1], (nvals,))
    return values


def descriptor(fmt, shape, nvals, arrays_types, *, fill_type=None, source=None):
    desc = {
        "binsparse": {
            "version": VERSION,
            "format": fmt,
            "shape": [int(n) for n in shape],
            "number_of_stored_values": int(nvals),
            "data_types": dict(arrays_types),
        },
        "original_source": source or f"python-graphblas {_version()}",
    }
    if fill_type is not None:
        desc["binsparse"]["fill"] = True
        desc["binsparse"]["data_types"]["fill_value"] = fill_type
    return desc


def _version():
    import graphblas

    return graphblas.__version__


_SS_FORMATS = {"CSR": "csr", "CSC": "csc", "DCSR": "hypercsr", "DCSC": "hypercsc",
               "DMATR": "fullr", "DMATC": "fullc", "DMAT": "fullr", "COOR": "coor", "COO": "coor",
               "COOC": "cooc"}  # fmt: skip


def requested_format(descriptor, ndim):
    """The predefined format a consumer's ``descriptor`` asks for, if this side can write it."""
    b = descriptor["binsparse"]
    fmt = b["format"]
    if not isinstance(fmt, str) or (ndim == 2 and fmt not in _SS_FORMATS) or (
        ndim == 1 and fmt not in {"CVEC", "DVEC"}
    ):  # fmt: skip
        raise TypeError(f"binsparse: cannot write format {fmt!r}")
    for k, t in b["data_types"].items():
        if k not in {"values", "fill_value"} and t != "uint64":
            raise TypeError(f"binsparse: writes uint64 indices, not {t} for {k}")
    return fmt


def _matrix_parts(A, fmt=None):
    """``(format, arrays, nvals, iso)`` of the Matrix ``A`` as SuiteSparse stores it, or in the
    binsparse format ``fmt`` (a copy in another layout).
    """
    from .. import backend

    if backend == "suitesparse":
        if fmt is not None:
            fmt = _SS_FORMATS[fmt]
            if fmt.startswith("full") and A.nvals != A.nrows * A.ncols:
                raise TypeError("binsparse: a dense format needs every position stored")
        else:
            fmt = A.ss.format
        if fmt.startswith("bitmap"):
            fmt = "csr" if fmt == "bitmapr" else "csc"
        info = A.ss.export(fmt, sort=True)
        values, iso = info["values"], info["is_iso"]
        if fmt == "csr":
            arrays = {"pointers_to_1": info["indptr"], "indices_1": info["col_indices"]}
            return "CSR", arrays, values, iso
        if fmt == "csc":
            arrays = {"pointers_to_1": info["indptr"], "indices_1": info["row_indices"]}
            return "CSC", arrays, values, iso
        if fmt == "hypercsr":
            arrays = {
                "indices_0": info["rows"],
                "pointers_to_1": info["indptr"],
                "indices_1": info["col_indices"],
            }
            return "DCSR", arrays, values, iso
        if fmt == "hypercsc":
            arrays = {
                "indices_0": info["cols"],
                "pointers_to_1": info["indptr"],
                "indices_1": info["row_indices"],
            }
            return "DCSC", arrays, values, iso
        if fmt in {"coor", "cooc"}:
            first, second = ("rows", "cols") if fmt == "coor" else ("cols", "rows")
            arrays = {"indices_0": info[first], "indices_1": info[second]}
            return fmt.upper(), arrays, values, iso
        # full: every position as one 1-d array, in row-major or column-major order
        # (SuiteSparse exports a 2-d array, C or Fortran contiguous)
        if fmt == "fullr":
            return "DMATR", {}, values.ravel(order="C"), iso
        return "DMATC", {}, values.ravel(order="F"), iso
    if fmt not in {None, "CSR"}:
        # Without SuiteSparse's exports, this side writes CSR only
        raise TypeError(f"binsparse: cannot write format {fmt!r} with the {backend} backend")
    indptr, cols, values = A.to_csr(sort=True)
    return "CSR", {"pointers_to_1": indptr, "indices_1": cols}, values, False


_ARRAYS = {
    "CSR": ("pointers_to_1", "indices_1"),
    "CSC": ("pointers_to_1", "indices_1"),
    "DCSR": ("indices_0", "pointers_to_1", "indices_1"),
    "DCSC": ("indices_0", "pointers_to_1", "indices_1"),
    "DMATR": (),
    "DMATC": (),
    "DMAT": (),
    "CVEC": ("indices_0",),
    "DVEC": (),
}
_FORMATS = {
    "csr": "CSR", "bitmapr": "CSR", "csc": "CSC", "bitmapc": "CSC", "hypercsr": "DCSR",
    "hypercsc": "DCSC", "fullr": "DMATR", "fullc": "DMATC", "sparse": "CVEC", "bitmap": "CVEC",
    "full": "DVEC",
}  # fmt: skip


def matrix_descriptor(A, fill=None):
    """The descriptor of the Matrix ``A`` without exporting its arrays: O(1)."""
    from .. import backend

    fmt = _FORMATS[A.ss.format] if backend == "suitesparse" else "CSR"
    iso = backend == "suitesparse" and A.ss.is_iso
    return _descriptor_only(fmt, (A.nrows, A.ncols), A.nvals, A.dtype.np_type, iso, fill)


def vector_descriptor(v, fill=None):
    from .. import backend

    fmt = _FORMATS[v.ss.format] if backend == "suitesparse" else "CVEC"
    iso = backend == "suitesparse" and v.ss.is_iso
    return _descriptor_only(fmt, (v.size,), v.nvals, v.dtype.np_type, iso, fill)


def _descriptor_only(fmt, shape, nvals, dtype, iso, fill):
    dtype = np.dtype(dtype)
    # (SuiteSparse exports its pointers and indices as uint64)
    types = dict.fromkeys(_ARRAYS[fmt], "uint64")
    types["values"] = _value_type(dtype, iso)
    fill_type = None if fill is None else _value_type(dtype, False)
    return descriptor(fmt, shape, nvals, types, fill_type=fill_type)


def _value_type(dtype, iso):
    if dtype.kind == "b":
        name = "bint8"
    elif dtype.kind == "c":
        name = f"complex[float{dtype.itemsize * 4}]"
    else:
        name = dtype.name
    return f"iso[{name}]" if iso else name


def matrix_binsparse(A, fill=None, fmt=None):
    """``(descriptor, arrays)`` of the Matrix ``A``; ``fill`` is the value elsewhere, if any, and
    ``fmt`` a predefined format to write instead of SuiteSparse's.
    """
    fmt, arrays, values, iso = _matrix_parts(A, fmt)
    nvals = A.nvals
    return _finish(fmt, (A.nrows, A.ncols), nvals, arrays, values, A.dtype.np_type, iso, fill)


def vector_binsparse(v, fill=None):
    from .. import backend

    if backend == "suitesparse":
        fmt = v.ss.format
        if fmt == "bitmap":
            fmt = "sparse"
        info = v.ss.export(fmt, sort=True)
        values, iso = info["values"], info["is_iso"]
        arrays = {"indices_0": info["indices"]} if fmt == "sparse" else {}
        name = "CVEC" if fmt == "sparse" else "DVEC"
    else:
        indices, values = v.to_coo(sort=True)
        arrays, name, iso = {"indices_0": indices}, "CVEC", False
    return _finish(name, (v.size,), v.nvals, arrays, values, v.dtype.np_type, iso, fill)


def coo_binsparse(shape, coords, values, dtype, fill=None):
    """``(descriptor, arrays)`` of n-d coordinates in C order: one sparse root level."""
    fmt = {"custom": {"level": {"level_desc": "sparse", "rank": len(shape),
                                "level": {"level_desc": "element"}}}}  # fmt: skip
    arrays = {f"indices_{i}": np.asarray(c) for i, c in enumerate(coords)}
    return _finish(fmt, shape, len(values), arrays, values, dtype, False, fill)


def _finish(fmt, shape, nvals, arrays, values, dtype, iso, fill):
    dtype = np.dtype(dtype)
    vname, varr = _encode_values(values, dtype, iso)
    arrays = dict(arrays)
    arrays["values"] = varr
    types = {k: v.dtype.name for k, v in arrays.items() if k != "values"}
    types["values"] = vname
    fill_type = None
    if fill is not None:
        fill_type, farr = _encode_values(np.asarray([fill], dtype), dtype, False)
        arrays["fill_value"] = farr
    return descriptor(fmt, shape, nvals, types, fill_type=fill_type), arrays


# Reading
_PREDEFINED = {
    # name: (sparse root rank or None, transpose)
    "COO": ("coo", [0, 1]),
    "COOR": ("coo", [0, 1]),
    "COOC": ("coo", [1, 0]),
}


def parse(obj, descriptor=None):
    """``(shape, coords, values, fill, matrix)`` of an object with ``__binsparse__``.

    ``coords`` is one index array per axis (C order not required), and ``matrix`` is
    ``(format, arrays)`` for CSR, CSC, DCSR, DCSC, DMATR and DMATC, which a Matrix imports
    as they are; else None.
    """
    desc = obj.__binsparse_descriptor__() if descriptor is None else descriptor
    arrays = obj.__binsparse__() if descriptor is None else obj.__binsparse__(descriptor=descriptor)
    b = desc["binsparse"]
    if tuple(int(v) for v in b["version"].split(".")) != (0, 1):
        raise TypeError(f"binsparse: unsupported version {b['version']!r}")
    if b.get("structure", "general") != "general":
        raise TypeError(f"binsparse: structure {b['structure']!r} is not supported yet")
    shape = tuple(int(n) for n in b["shape"])
    nvals = int(b["number_of_stored_values"])
    types = b["data_types"]
    arrs = {k: _from_dlpack(v) for k, v in arrays.items()}
    if set(types) != set(arrs):
        raise ValueError(f"binsparse: arrays {sorted(arrs)} differ from data_types {sorted(types)}")
    values = _decode_values(types["values"], arrs["values"], nvals)
    fill = None
    if b.get("fill"):
        fill = _decode_values(types["fill_value"], arrs["fill_value"], 1)[0]
    fmt = b["format"]
    if isinstance(fmt, dict):
        coords = _custom_coords(fmt["custom"], shape, arrs, nvals)
        return shape, coords, values, fill, None
    if fmt in {"DVEC", "CVEC"}:
        if fmt == "DVEC":
            return shape, (np.arange(shape[0], dtype=np.uint64),), values, fill, None
        return shape, (arrs["indices_0"],), values, fill, None
    if fmt in {"CSR", "CSC", "DCSR", "DCSC", "DMAT", "DMATR", "DMATC"}:
        fmt = "DMATR" if fmt == "DMAT" else fmt
        return shape, None, values, fill, (fmt, arrs)
    if fmt in _PREDEFINED:
        _, transpose = _PREDEFINED[fmt]
        coords = [arrs["indices_0"], arrs["indices_1"]]
        if transpose == [1, 0]:
            coords = coords[::-1]
        return shape, tuple(coords), values, fill, None
    raise TypeError(f"binsparse: unsupported format {fmt!r}")


def _custom_coords(custom, shape, arrs, nvals):
    level = custom["level"]
    if level.get("level_desc") != "sparse" or level["level"].get("level_desc") != "element":
        raise TypeError("binsparse: only a custom format of one sparse root level (COO) is read")
    rank = level.get("rank", 1)
    if rank != len(shape):
        raise TypeError("binsparse: the sparse root level must cover every dimension")
    coords = [arrs[f"indices_{i}"] for i in range(rank)]
    if "transpose" in custom:
        perm = list(custom["transpose"])
        # A[i_1, ..., i_n] = B[i_(transpose[1]), ...]: B's axis k is A's axis perm[k]
        out = [None] * rank
        for k, a in enumerate(perm):
            out[a] = coords[k]
        coords = out
    return tuple(coords)


def _from_dlpack(a):
    if isinstance(a, np.ndarray):
        return a
    try:
        return np.from_dlpack(a)
    except (TypeError, AttributeError, BufferError):
        return np.asarray(a)


def matrix_from_parts(shape, coords, values, fmt_arrays, dtype):
    """A Matrix from what ``parse`` returned (2-d)."""
    from .. import Matrix
    from ..dtypes import lookup_dtype

    nrows, ncols = shape
    gdt = lookup_dtype(dtype)
    if fmt_arrays is None:
        return Matrix.from_coo(coords[0], coords[1], values, gdt, nrows=nrows, ncols=ncols)
    fmt, a = fmt_arrays
    values = np.ascontiguousarray(values)
    from .. import backend

    if fmt in {"CSR", "CSC"} and backend == "suitesparse":
        # (binsparse promises sorted indices, none repeated, so SuiteSparse need not check)
        if fmt == "CSR":
            return Matrix.ss.import_csr(nrows=nrows, ncols=ncols, indptr=a["pointers_to_1"],
                                        col_indices=a["indices_1"], values=values, dtype=gdt,
                                        sorted_cols=True)  # fmt: skip
        return Matrix.ss.import_csc(nrows=nrows, ncols=ncols, indptr=a["pointers_to_1"],
                                    row_indices=a["indices_1"], values=values, dtype=gdt,
                                    sorted_rows=True)  # fmt: skip
    if fmt == "CSR":
        return Matrix.from_csr(a["pointers_to_1"], a["indices_1"], values, gdt, ncols=ncols)
    if fmt == "CSC":
        return Matrix.from_csc(a["pointers_to_1"], a["indices_1"], values, gdt, nrows=nrows)
    if fmt in {"DCSR", "DCSC"}:
        rows = np.repeat(a["indices_0"], np.diff(a["pointers_to_1"]).astype(np.int64))
        cols = a["indices_1"]
        if fmt == "DCSC":
            rows, cols = cols, rows
        return Matrix.from_coo(rows, cols, values, gdt, nrows=nrows, ncols=ncols)
    dense = values.reshape(shape if fmt == "DMATR" else shape[::-1])
    return Matrix.from_dense(dense if fmt == "DMATR" else dense.T, dtype=gdt)


def from_binsparse(x, /, *, descriptor=None):
    """A Matrix or Vector from an object with ``__binsparse__`` (2-d or 1-d, no fill)."""
    from .. import Vector

    shape, coords, values, fill, fmt_arrays = parse(x, descriptor)
    if fill is not None:
        raise ValueError(
            "binsparse: a Matrix or Vector has no fill value; use graphblas.array_api for "
            f"an array whose unstored positions are {fill!r}"
        )
    if len(shape) == 1:
        return Vector.from_coo(coords[0], values, size=shape[0])
    if len(shape) == 2:
        return matrix_from_parts(shape, coords, values, fmt_arrays, values.dtype)
    raise TypeError(f"binsparse: a Matrix or Vector has 1 or 2 dimensions, not {len(shape)}")

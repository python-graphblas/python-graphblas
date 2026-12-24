"""Read-only Matrices and Vectors, which read arrays that NumPy owns."""

import sys
import weakref
from contextlib import contextmanager

import numpy as np
from suitesparse_graphblas.utils import claim_buffer, unclaim_buffer

from ...exceptions import OutputIsReadonly, check_status, check_status_carg
from .. import NULL, ffi, lib
from ..utils import _ownable, _ownable_copy

HAS_READONLY = hasattr(lib, "GxB_load_Matrix_from_Container")  # added in 10.0

# The arrays that a Matrix or Vector reads in place, by their names in a GxB_Container. They must
# live as long as it does, and a WeakKeyDictionary keeps them until its ``gb_obj`` is gone.
_arrays = weakref.WeakKeyDictionary()
# What a container calls "p", "h", "i" and "x", as ``ss.export`` names them for each format
_FORMATS = {
    "csr": {"p": "indptr", "i": "col_indices"},
    "csc": {"p": "indptr", "i": "row_indices"},
    "hypercsr": {"p": "indptr", "h": "rows", "i": "col_indices"},
    "hypercsc": {"p": "indptr", "h": "cols", "i": "row_indices"},
    "sparse": {"i": "indices"},
    "full": {},
}


def _kind(x):
    return "Vector" if x.ndim == 1 else "Matrix"  # also if it is of a subclass


def is_readonly(x):
    """Whether a Matrix or Vector reads arrays that it does not own."""
    if not HAS_READONLY:
        return False
    out = ffi.new("int32_t*")
    get = getattr(lib, f"GrB_{_kind(x)}_get_INT32")
    check_status(get(x.gb_obj[0], out, lib.GxB_IS_READONLY), x)
    return bool(out[0])


def check_owns_arrays(x):
    """Raise OutputIsReadonly if ``x`` cannot give its arrays away.

    SuiteSparse 10.5 would export such arrays as if it owned them, and NumPy would then free
    memory that something else owns.
    """
    if is_readonly(x):
        raise OutputIsReadonly(
            f"{x.name} reads arrays it does not own, so it cannot give them away: "
            "use give_ownership=False to export a copy"
        )


@contextmanager
def _container(x):
    """Take the content of ``x`` into a container. Afterwards ``x`` gets what the container has."""
    kind = _kind(x)
    container = ffi.new("GxB_Container*")
    check_status(lib.GxB_Container_new(container), x)
    c = container[0]
    try:
        check_status(getattr(lib, f"GxB_unload_{kind}_into_Container")(x.gb_obj[0], c, NULL), x)
        try:
            yield c
        finally:
            info = getattr(lib, f"GxB_load_{kind}_from_Container")(x.gb_obj[0], c, NULL)
            check_status(info, x)
    finally:
        lib.GxB_Container_free(container)


def _load(vector, array, type_, handling):
    """Let a Vector of a container use ``array``, whose elements are of the given GrB_Type."""
    data = ffi.cast("void*", array.ctypes.data)
    _load_data(vector, data, type_, len(array), array.nbytes, handling)


def _load_data(vector, data, *args):
    info = lib.GxB_Vector_load(vector, ffi.new("void**", data), *args, NULL)
    check_status_carg(info, "Vector", vector)


def _unload(vector):
    """Take the array out of a Vector of a container. Return the arguments of ``_load_data``."""
    out = [ffi.new(x) for x in ["void**", "GrB_Type*", "uint64_t*", "uint64_t*", "int*"]]
    check_status_carg(lib.GxB_Vector_unload(vector, *out, NULL), "Vector", vector)
    return [x[0] for x in out]


def borrow(x, arrays, types, **fields):
    """Let the empty ``x`` read ``arrays`` in place, given by their names in a container."""
    _arrays[x.gb_obj] = arrays
    with _container(x) as c:
        c.nrows_nonempty = c.ncols_nonempty = -1  # not known
        for name, value in fields.items():
            setattr(c, name, value)
        for (name, array), type_ in zip(arrays.items(), types, strict=True):
            _load(getattr(c, name), array, type_, lib.GxB_IS_READONLY)


def _change_format(x, format):
    """Store ``x`` in ``format``, and return the ``sparsity_control`` that it had."""
    config = x.ss.config
    control = config["sparsity_control"]
    x.wait()
    if x.ss.format != format:
        if x.ndim == 2:
            config["format"] = "by_col" if format.endswith("csc") else "by_row"
            sparsity = "hypersparse" if format.startswith("hyper") else "sparse"
        else:
            sparsity = format
        config["sparsity_control"] = sparsity
        x.wait()
        if (actual := x.ss.format) != format:
            config["sparsity_control"] = control
            raise ValueError(
                f"SuiteSparse:GraphBLAS stores this {_kind(x)} as {actual}, not {format}"
            )
    return control


def freeze(x, format):
    """See ``Matrix.ss.freeze``."""
    formats = [name for name in _FORMATS if (name in {"sparse", "full"}) == (x.ndim == 1)]
    if format not in formats:
        raise ValueError(f"format must be one of {', '.join(formats)}; got {format!r}")
    if not HAS_READONLY:
        raise NotImplementedError(
            "freeze needs SuiteSparse:GraphBLAS 10.0 or later. Use export to copy the arrays"
        )
    if is_readonly(x):
        if x.ss.format != format:
            raise ValueError(
                f"The {_kind(x)} is frozen as {x.ss.format}, so it cannot become {format}"
            )
        return _view(x, format)
    control = _change_format(x, format)
    arrays = _arrays[x.gb_obj] = {}  # before ``x`` reads the first one
    with _container(x) as c:
        x.ss.config["sparsity_control"] = control  # while x is empty, so this converts nothing
        parts = {name: _unload(getattr(c, name)) for name in ["p", "h", "i", "x"]}
        try:
            for name, (data, type_, size, _, _) in parts.items():
                if data != NULL:
                    dtype = x.dtype.np_type if name == "x" else _index_dtype(name, type_, c.nvals)
                    arrays[name] = claim_buffer(ffi, data, size, dtype)
        except BaseException:
            # Out of memory, or Ctrl-C: ``x`` gets back what it had
            for array in arrays.values():
                unclaim_buffer(array)
            arrays.clear()
            raise
        finally:
            for name, (data, type_, *args) in parts.items():
                if name in arrays:
                    arrays[name].flags.writeable = False
                    _load(getattr(c, name), arrays[name], type_, lib.GxB_IS_READONLY)
                else:
                    _load_data(getattr(c, name), data, type_, *args)
    return _view(x, format)


def _index_dtype(name, type_, nvals):
    """A signed dtype, since scipy needs that, and Numba makes a float of uint64 and int64."""
    if type_ in {lib.GrB_INT64, lib.GrB_UINT64}:
        return np.dtype(np.int64)
    return np.dtype(np.uint32 if name == "p" and nvals >= 2**31 else np.int32)


def _view(x, format):
    """Return the arrays that ``x`` reads, as ``ss.export`` gives them, but read-only."""
    arrays = _arrays[x.gb_obj]
    rv = {"format": format}
    if x.ndim == 1:
        rv["size"] = x._size
    else:
        rv["nrows"] = x._nrows
        rv["ncols"] = x._ncols
    for key, name in _FORMATS[format].items():
        rv[name] = arrays[key].view() if key in arrays else np.empty(0, np.int64)
    rv["is_iso"] = is_iso = x.ss.is_iso
    values = arrays["x"].view() if "x" in arrays else np.empty(0, x.dtype.np_type)
    if is_iso and len(values):
        # One value stands for all. This needs no memory, and any index is valid. If there are no
        # entries, there may be a value without an array of indices
        nvals = x._size if format == "full" else len(arrays.get("i", ()))
        values = np.broadcast_to(values[:1], (nvals, *values.shape[1:]))
    rv["values"] = values
    for array in rv.values():
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    return rv


def _count_references(arrays):
    if not hasattr(sys, "getrefcount"):  # pragma: no cover (PyPy)
        return dict.fromkeys(arrays, -1)
    return {name: sys.getrefcount(arrays[name]) for name in arrays}


_ALONE = _count_references({"x": np.empty(0)})["x"]  # for an array that only its dict refers to


def thaw(x):
    """See ``Matrix.ss.thaw``."""
    if not is_readonly(x):
        return
    arrays = _arrays[x.gb_obj]
    owned = {}
    for name, count in _count_references(arrays).items():
        array = arrays[name]
        if count == _ALONE != -1 and array.flags.owndata:
            array.flags.writeable = True
            owned[name] = _ownable(array, "C")
        else:
            owned[name] = _ownable_copy(array, "C")
    with _container(x) as c:
        for name, array in owned.items():
            vector = getattr(c, name)
            type_ = _unload(vector)[1]
            _load(vector, array, type_, lib.GrB_DEFAULT)
            unclaim_buffer(array)
    del _arrays[x.gb_obj]

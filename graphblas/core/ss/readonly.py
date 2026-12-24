"""Read-only Matrices and Vectors, which read arrays that NumPy owns."""

import operator
import sys
import weakref
from contextlib import contextmanager
from functools import partial
from itertools import chain, repeat

import numpy as np
from suitesparse_graphblas.utils import claim_buffer, unclaim_buffer

from ...exceptions import OutputIsReadonly, check_status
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


def _get(x, field):
    out = ffi.new("int32_t*")
    get = getattr(lib, f"GrB_{_kind(x)}_get_INT32")
    check_status(get(x.gb_obj[0], out, field), x)
    return out[0]


def is_readonly(x):
    """Whether a Matrix or Vector reads arrays that it does not own."""
    return HAS_READONLY and bool(_get(x, lib.GxB_IS_READONLY))


def forget(x):
    """Let go of the arrays that ``x`` read, after ``clear`` or ``thaw``."""
    if _arrays:
        _arrays.pop(x.gb_obj, None)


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
    container = ffi.new("GxB_Container*")
    check_status(lib.GxB_Container_new(container), x)
    try:
        yield container[0]
    finally:
        lib.GxB_Container_free(container)


def _rebuild(x, c, *steps):
    """Take ``x`` apart into the container ``c``, do ``steps``, and put it together again.

    In between, memory may have no owner or two, and ``x`` is not valid. So nothing may interrupt
    this, such as the KeyboardInterrupt from Ctrl-C. Python handles signals only between bytecodes,
    and there are none here: ``next`` makes all the calls, and each step is a ``map`` of a function
    that is written in C. It returns None, or a GrB_Info, which ends this if it is not 0
    (GrB_SUCCESS). What takes time or may fail is done before.
    """
    kind = _kind(x)
    args = [x.gb_obj[0]], [c], [NULL]
    unload = map(getattr(lib, f"GxB_unload_{kind}_into_Container"), *args)
    load = map(getattr(lib, f"GxB_load_{kind}_from_Container"), *args)
    check_status(next(filter(None, chain(unload, *steps, load)), lib.GrB_SUCCESS), x)


_first = operator.itemgetter(0)  # of a pointer, for what an earlier step has stored there


def _load(vectors, types, arrays, handling):
    """The step that lets Vectors of a container use ``arrays``."""
    return map(
        lib.GxB_Vector_load,
        vectors,
        [ffi.new("void**", ffi.cast("void*", array.ctypes.data)) for array in arrays],
        types,
        [len(array) for array in arrays],
        [array.nbytes for array in arrays],
        repeat(handling),
        repeat(NULL),
    )


def borrow(x, arrays, types, **fields):
    """Let the empty ``x`` read ``arrays`` in place, given by their names in a container."""
    _arrays[x.gb_obj] = arrays
    fields = {"nrows_nonempty": -1, "ncols_nonempty": -1, **fields}  # -1: not known
    with _container(x) as c:
        vectors = [getattr(c, name) for name in arrays]
        _rebuild(
            x,
            c,
            map(setattr, repeat(c), fields, fields.values()),
            _load(vectors, types, arrays.values(), lib.GxB_IS_READONLY),
        )


def _change_format(x, format):
    x.wait()
    if x.ss.format != format:
        config = x.ss.config
        if x.ndim == 2:
            config["format"] = "by_col" if format.endswith("csc") else "by_row"
            sparsity = "hypersparse" if format.startswith("hyper") else "sparse"
        else:
            sparsity = format
        config["sparsity_control"] = sparsity
        x.wait()
        if (actual := x.ss.format) != format:
            raise ValueError(
                f"SuiteSparse:GraphBLAS stores this {_kind(x)} as {actual}, not {format}"
            )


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
    set_field = getattr(lib, f"GrB_{_kind(x)}_set_INT32")
    control = _get(x, lib.GxB_SPARSITY_CONTROL)
    restore_control = partial(set_field, x.gb_obj[0], control, lib.GxB_SPARSITY_CONTROL)
    try:
        _change_format(x, format)
        _give_arrays_to_numpy(x, restore_control)
    except BaseException:
        restore_control()
        raise
    return _view(x, format)


def _give_arrays_to_numpy(x, restore_control):
    owner = x
    while owner._parent is not None:
        owner = owner._parent  # ``x`` is a view, such as ``v._as_matrix()``, and may be gone first
    owner.gb_obj[0]  # see DeletedEntries
    arrays = _arrays[owner.gb_obj] = {}  # before ``x`` reads the first one
    with _container(x) as c:
        vectors = {name: getattr(c, name) for name in ["p", "h", "i", "x"]}
        types = {name: ffi.new("GrB_Type*") for name in vectors}
        lengths = {name: ffi.new("GrB_Index*") for name in vectors}
        _rebuild(
            x,
            c,
            map(lib.GxB_Vector_type, types.values(), vectors.values()),
            map(lib.GrB_Vector_size, lengths.values(), vectors.values()),
        )
        nvals = lengths["i"][0]
        names = [name for name in vectors if lengths[name][0] > 0]
        vectors = [vectors[name] for name in names]
        types = [types[name][0] for name in names]
        lengths = [lengths[name][0] for name in names]
        dtypes = [
            x.dtype.np_type if name == "x" else _index_dtype(name, type_, nvals)
            for name, type_ in zip(names, types, strict=True)
        ]
        sizes = [n * dtype.itemsize for n, dtype in zip(lengths, dtypes, strict=True)]
        data = [ffi.new("void**") for _ in names]
        ctypes = ["GrB_Type*", "uint64_t*", "uint64_t*", "int*"]
        known = [repeat(ffi.new(ctype)) for ctype in ctypes]  # GxB_Vector_unload tells more
        claimed = map(claim_buffer, repeat(ffi), map(_first, data), lengths, dtypes)
        readonly = repeat(lib.GxB_IS_READONLY)
        try:
            _rebuild(
                x,
                c,
                map(operator.call, [restore_control]),  # while x is empty, so it converts nothing
                map(lib.GxB_Vector_unload, vectors, data, *known, repeat(NULL)),
                map(arrays.update, [zip(names, claimed, strict=True)]),
                map(np.ndarray.setflags, map(arrays.get, names), repeat(False)),
                map(
                    lib.GxB_Vector_load,
                    vectors,
                    data,
                    types,
                    lengths,
                    sizes,
                    readonly,
                    repeat(NULL),
                ),
            )
        except Exception:
            # There was no memory for an array object of NumPy, of about 100 bytes. The content is
            # lost, since claim_buffer has freed it. Make ``x`` empty, but valid
            getattr(lib, f"GrB_{_kind(x)}_resize")(x.gb_obj[0], *x.shape)
            raise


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
        forget(x)
        return
    arrays = _arrays[x.gb_obj]
    taken = [
        name
        for name, count in _count_references(arrays).items()
        if count == _ALONE != -1 and arrays[name].flags.owndata
    ]
    owned = {name: _ownable_copy(arrays[name], "C") for name in arrays if name not in taken}
    try:
        for name in taken:
            arrays[name].flags.writeable = True
            owned[name] = _ownable(arrays[name], "C")
        with _container(x) as c:
            vectors = [getattr(c, name) for name in owned]
            types = [ffi.new("GrB_Type*") for _ in owned]
            _rebuild(
                x,
                c,
                map(lib.GxB_Vector_type, types, vectors),
                _load(vectors, map(_first, types), owned.values(), lib.GrB_DEFAULT),
                map(unclaim_buffer, owned.values()),
            )
    except BaseException:
        for name in taken:
            arrays[name].flags.writeable = False
        raise
    forget(x)

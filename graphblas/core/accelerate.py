"""The optional C accelerator for small calls.

The Python code is the specification, and works alone. If the extension module ``_accel`` was
built, it changes two things:

- ``BaseType`` and ``AmbiguousAssignOrExtract`` get a base class in C. It has their attributes, and
  makes the costly ones (the cffi pointer ``gb_obj``, the name, ``resolved_indexes``) when they are
  first used.
- ``install`` puts a C function in front of some methods. It handles the common case, and calls the
  Python method for everything else.

The C code declares the GraphBLAS functions that it calls. ``_find_functions`` compares that with
what cffi knows, and if anything differs, the accelerator stays off with a warning.

The environment variable ``PYTHON_GRAPHBLAS_PURE`` chooses, here and in ``setup.py``: ``1`` means no
accelerator, and ``0`` that it is an error not to have it. By default, it is used if it was built.
"""

import copyreg
import os
import warnings

from . import ffi


def _address(cdata):
    return int(ffi.cast("uintptr_t", cdata))


def _find_functions(accel):
    """Return the address of each GraphBLAS function that the accelerator calls, by name.

    Raise ImportError if one is missing or has other parameters than ``_accel.c`` declares, or if a
    constant differs.
    """
    from suitesparse_graphblas import lib  # both backends use its functions

    if lib.GrB_SUCCESS != accel.SUCCESS or lib.GrB_NO_VALUE != accel.NO_VALUE:
        raise ImportError("the return codes of GraphBLAS are not those that it was written for")
    types = {name: name for name in accel.TYPE_NAMES}
    if not hasattr(lib, "GxB_FC64") and not hasattr(lib, "GrB_FC64"):
        del types["FC32"], types["FC64"]
    int_ = ffi.typeof("int")
    parameters = {}
    names = {}
    for name, args in accel.SIGNATURES.items():
        parameters[name] = [
            "pointer" if "*" in arg else ffi.typeof(arg.strip()) for arg in args[1:-1].split(",")
        ]
        if name.endswith("_"):
            names.update((f"{name}{type_}", name) for type_ in types)
        else:
            names[name] = name
    rv = {}
    for name, declared in names.items():
        ss_name = name if hasattr(lib, name) else f"GxB_{name[4:]}"  # as ``utils.libget`` does
        if not hasattr(lib, ss_name):
            raise ImportError(f"GraphBLAS has no function {name}")
        func = ffi.addressof(lib, ss_name)
        ctype = ffi.typeof(func)
        args = [
            "pointer" if arg.kind == "pointer" else int_ if arg.kind == "enum" else arg
            for arg in ctype.args
        ]
        if args != parameters[declared]:
            raise ImportError(
                f"{ss_name} is {ctype.cname} in GraphBLAS, "
                f"but was expected to take {accel.SIGNATURES[declared]}"
            )
        rv[name] = _address(func)
    return rv


def _load():
    """Return the module ``_accel`` when it is ready to hold GraphBLAS objects, or None."""
    choice = os.environ.get("PYTHON_GRAPHBLAS_PURE") or None
    if choice not in {None, "0"}:
        return None
    try:
        import _cffi_backend

        import graphblas.core._accel as accel

        functions = _find_functions(accel)
    except ImportError as exc:
        if choice == "0":
            raise ImportError(
                f"PYTHON_GRAPHBLAS_PURE=0 requires the C accelerator, but {exc}"
            ) from exc
        if not isinstance(exc, ModuleNotFoundError):  # else it was not built
            warnings.warn(
                f"The C accelerator is off, so small calls take longer: {exc}", stacklevel=2
            )
        return None
    kinds = ("Scalar", "Vector", "Matrix")
    objects = {f"GrB_{kind}*": ffi.typeof(f"GrB_{kind}*") for kind in kinds}
    objects["void*"] = ffi.typeof("void*")
    objects["ffi_new"] = ffi.new
    objects["CData"] = ffi.CData
    objects["cffi_api"] = _cffi_backend._C_API
    accel.setup(objects, functions)
    return accel


_accel = _load()


def _resolver_maker():
    """Return a function that makes the IndexerResolver of an element.

    It gets the indexed object, and an index in range and a size for each dimension.
    """
    from ..dtypes import _INDEX
    from .expr import AxisIndex, IndexerResolver
    from .scalar import _as_scalar

    def make_resolver(parent, *index_and_size):
        rv = object.__new__(IndexerResolver)
        rv.obj = parent
        rv.indices = [
            AxisIndex(None, _as_scalar(index, _INDEX, is_cscalar=True), None, size)
            for index, size in zip(index_and_size[::2], index_and_size[1::2], strict=True)
        ]
        rv.shape = ()
        return rv

    return make_resolver


def _reducer(*slots):
    """Return ``__reduce__`` for a class whose base class in C has these ``__slots__``."""

    def __reduce__(self):
        state = {name: getattr(self, name) for name in slots if hasattr(self, name)}
        return copyreg.__newobj__, (type(self),), (getattr(self, "__dict__", None), state)

    return __reduce__


def install():
    """Put the fast functions in front of the methods, when all classes are defined."""
    if _accel is None:
        return
    import numpy as np

    from .. import backend, config, dtypes
    from . import base, expr, recorder, suitesparse_bugs
    from .matrix import Matrix, TransposedMatrix
    from .scalar import Scalar, ScalarIndexExpr
    from .vector import Vector

    is_cscalar = Scalar.from_value.__func__.__kwdefaults__["is_cscalar"]
    objects = {
        "Scalar": Scalar,
        "Vector": Vector,
        "Matrix": Matrix,
        "TransposedMatrix": TransposedMatrix,
        "ScalarIndexExpr": ScalarIndexExpr,
        "np_integer": np.integer,
        "index_dtype": dtypes._INDEX,
        "finish_pending": base._finish_pending,
        "base_vars": vars(base),
        "get_recorder": base._recorder.get,
        "sole": base._sole,
        "config": config,
        "is_cscalar": is_cscalar,
        "make_resolver": _resolver_maker(),
        "numbers": (
            int(suitesparse_bugs.ss_lib.GxB_SPARSITY_STATUS),
            int(suitesparse_bugs.ss_lib.GxB_FORMAT),
        ),
    }
    types = {}
    aliases = {}  # the usual ways to give a dtype
    for name in _accel.TYPE_NAMES:
        if (dtype := getattr(dtypes, name, None)) is not None:
            types[name] = dtype, ffi.typeof(f"{dtype.c_type}*"), _address(dtype._carg)
            aliases |= dict.fromkeys((name, dtype.np_type.name, dtype.np_type.type))
    aliases |= dict.fromkeys((bool, int, float, complex, "bool", "int", "float", "complex"))
    objects["dtypes_by_key"] = {
        key: dtypes.lookup_dtype(key)
        for key in aliases
        if key not in {complex, "complex"} or "FC64" in types
    }
    ss = [None, None]  # not on the vanilla backend
    if backend == "suitesparse":
        from .ss import matrix as ss_matrix
        from .ss import vector as ss_vector

        ss = [ss_vector.ss, ss_matrix.ss]
    slot_owners = {
        "vss": ss[0],
        "mss": ss[1],
        "transposed": TransposedMatrix,
    }
    _accel.install(objects, types, slot_owners)

    where = {}  # the class and name of each fast method

    def wrap(cls, name, function, arg=0, *extra):
        method = _accel.method(function, getattr(cls, name), arg, *extra)
        setattr(cls, name, staticmethod(method) if name == "__new__" else method)
        where[method] = cls, name

    def wrap_property(cls, name, function, *extra):
        setattr(cls, name, _accel.property(function, vars(cls)[name], *extra))

    def wrap_classmethod(cls, name, function, arg=0):
        setattr(cls, name, _accel.classmethod(function, vars(cls)[name], cls, arg))
        where[getattr(cls, name)] = cls, name

    for cls in (Scalar, Vector, Matrix):
        del cls.__del__  # the base class frees the handle
    for cls, n_indices in [(Vector, 1), (Matrix, 2)]:
        wrap_property(cls, "nvals", "get_nvals")
        wrap_property(cls, "_nvals", "get_nvals")
        wrap(cls, "get", "get_element", n_indices)
        wrap(cls, "__getitem__", "get_item")
        wrap(cls, "__setitem__", "set_item")
        wrap(cls, "__new__", "new_object", n_indices - 1)
        wrap(cls, "dup", "dup_object")
        if ss[0] is not None:
            wrap_property(ss[n_indices - 1], "format", "ss_format", {}, n_indices - 1)
    wrap_classmethod(Scalar, "from_value", "scalar_from_value")
    wrap_property(Scalar, "value", "scalar_value")
    for name in ("nvals", "_nvals"):
        wrap_property(Scalar, name, "scalar_nvals")
    for name in ("is_empty", "_is_empty"):
        wrap_property(Scalar, name, "scalar_nvals", True)
    wrap_property(ScalarIndexExpr, "value", "index_value")
    if not is_cscalar:  # scripts/bizarro_scalars.sh changes this default as well
        wrap(ScalarIndexExpr, "new", "index_new")

    # Pickle and copy, as Python does without the accelerator
    copyreg.pickle(_accel.Method, lambda method: (getattr, where[method]))
    expr.AmbiguousAssignOrExtract.__reduce__ = _reducer("parent", "resolved_indexes", "_value")
    if recorder._recorder.get(base._prev_recorder) is not None:
        _accel.note_recorder()

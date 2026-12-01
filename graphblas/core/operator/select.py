import inspect
import math

import numpy as np

from ... import indexunary, select
from ...dtypes import BOOL, UINT64
from .. import _has_numba
from ..utils import output_type
from .base import OpBase, ParameterizedUdf, TypedOpBase, _call_op
from .indexunary import IndexUnaryOp, TypedBuiltinIndexUnaryOp

if _has_numba:
    from .udf import _compile_udf_for_udt, _finalize_udt_op, _get_udt_wrapper


_VALUE_OPS = {"valueeq", "valuene", "valuelt", "valuele", "valuegt", "valuege"}
_POSITIONAL_OPS = {"tril", "triu", "diag", "offdiag", "rowle", "rowgt", "colle", "colgt"}
# An index and a difference of two indices lie within +-2**60 (SuiteSparse:GraphBLAS's
# largest dimension), so a bound clamped to +-2**62 keeps the same elements.
_POSITIONAL_LIMIT = 2**62
# ``Scalar``, imported on the first call of ``_positional_thunk``: the scalar module imports
# this package, so it cannot be imported here
_Scalar = None


def _positional_thunk(op, thunk):
    """Return ``thunk`` for a built-in positional ``op`` as an int that compares exactly.

    GraphBLAS casts the thunk of ``tril``, ``triu``, ``diag``, ``offdiag``, ``rowle``,
    ``rowgt``, ``colle`` and ``colgt`` to INT64 by C's rules, so ``triu`` with 0.5 acted
    as ``triu`` with 0, NaN as 0, and a UINT64 of 2**63 or more as a negative number. Its
    arithmetic on the indices also overflows near INT64's ends: ``tril`` with -2**63 kept
    every element.

    The int returned keeps the elements that the comparison the op names keeps:
    ``j - i >= 0.5`` (``triu``) is ``j - i >= 1``, ``i <= -0.5`` (``rowle``) is
    ``i <= -1``, a fraction is on no diagonal, and nothing equals NaN. A lazy Scalar
    expression, such as ``s + t`` or ``A.reduce_scalar()``, is computed first and then
    compares as its Scalar does. A thunk that is already such an int, or that is not a
    real number, is returned unchanged, and so is the thunk of any other op.
    """
    global _Scalar
    parent = getattr(op, "parent", op)
    name = getattr(parent, "name", None)
    limit = _POSITIONAL_LIMIT
    if name not in _POSITIONAL_OPS or type(thunk) is int and -limit <= thunk <= limit:
        return thunk  # an int thunk is the common case, and exact
    if parent is not getattr(select, name) and parent is not getattr(indexunary, name):
        return thunk  # pragma: no cover (a user's op of the same name)
    if _Scalar is None:
        from ..scalar import Scalar as _Scalar

    Scalar = _Scalar
    if type(thunk) is not Scalar and output_type(thunk) is Scalar:
        # Left lazy, GraphBLAS would cast the value the expression computes to INT64
        thunk = thunk.new(name="s_thunk")
    value = thunk
    if type(thunk) is Scalar:
        np_type = thunk.dtype.np_type
        if (
            thunk._is_empty
            or thunk.dtype._is_udt
            or (np_type.kind in "biu" and np_type.itemsize < 8)
        ):
            return thunk
        value = thunk.value
    if isinstance(value, np.generic):
        value = value.item()
    if type(value) is int:
        if -limit <= value <= limit:
            return thunk
    elif type(value) is not float:
        return thunk
    if value != value:
        # NaN: only ``offdiag`` (``!=``) holds, and it holds for every element
        bound = -limit if name in {"tril", "rowle", "colle"} else limit
    elif math.isinf(value):
        bound = limit if value > 0 else -limit
    elif name in {"diag", "offdiag"}:
        # A fraction is on no diagonal: diag keeps nothing and offdiag everything
        bound = int(value) if value == math.floor(value) else limit
    elif name == "triu":
        bound = math.ceil(value)  # j - i >= t is j - i >= ceil(t)
    else:
        bound = math.floor(value)  # x <= t is x <= floor(t), and x > t is x > floor(t)
    return max(-limit, min(limit, bound))


def _value_select_in_own_type(op, dtype, thunk, given):
    """Return ``op`` and ``thunk`` for ``select`` on built-in ``dtype``, as a value op of ``dtype``.

    SuiteSparse:GraphBLAS before 10.5.2 (see the MAINT note below) runs ``select`` with
    a value op of another type than the input's by reading the thunk's bytes as the
    input's type. The spec casts both to the op's type instead. On an INT8 vector,
    ``valueeq`` with ``1.0`` compares with 0, and ``valuelt`` with ``300`` compares
    with 44. ``apply`` with the same op is right.

    So the comparison is made in the input's own type, with a thunk that selects the
    same elements:

    - For integers, ``x < 2.5`` becomes ``x < 3``. A thunk that no element can equal,
      or that every element or none passes, becomes a comparison that selects
      everything or nothing.
    - For floats, the thunk is rounded toward the side that keeps the comparison
      exact. For ``valueeq`` and ``valuene``, a thunk that does not convert exactly
      equals no element.
    - Complex numbers have no order, so only ``valueeq`` and ``valuene`` apply. As for
      floats, a thunk that does not convert exactly equals no element.

    ``given`` is the thunk as the caller gave it. Its value is exact where ``thunk``
    may have rounded it (an int beyond 64 bits is FP64). Other ops and types are
    returned unchanged.
    """
    # MAINT 2026-10-28: works around the SuiteSparse:GraphBLAS bug above (seen in
    # 8.0.2 through 10.5.1; fixed in 10.5.2 by DrTimothyAldenDavis/GraphBLAS#463).
    # The fix casts both to the op's type, which can round the thunk: with FP32
    # values, an INT64 thunk of 2**53 + 1 is FP64 2**53 and equals 2**53. Once
    # every supported version has the fix, keep only what makes the comparison exact.
    if op.type is dtype or dtype._is_udt or op.parent.name not in _VALUE_OPS:
        return op, thunk
    import math

    import numpy as np

    from ... import indexunary
    from ..scalar import Scalar

    parent = op.parent
    name = parent.name
    if (
        parent is not getattr(select, name)
        and parent is not getattr(indexunary, name)
        or dtype.np_type.kind not in "biufc"
        or thunk._is_empty
    ):
        return op, thunk
    value = given.value if type(given) is Scalar else given
    if isinstance(value, (np.generic, np.ndarray)):
        value = value.item()
    np_type = dtype.np_type
    if isinstance(value, complex) and np_type.kind != "c":
        if value.imag != 0:
            if name not in {"valueeq", "valuene"}:  # pragma: no cover (no complex order)
                return op, thunk
            value = math.nan  # no real number equals it, and nothing equals NaN
        else:
            value = value.real
    if np_type.kind == "c":
        # Only valueeq and valuene accept complex values. As for floats, a thunk that
        # does not convert exactly (2**53 + 1 to complex64, or one with a NaN part)
        # equals no element, as NaN does.
        with np.errstate(over="ignore", invalid="ignore"):
            near = np_type.type(value)
        real, imag = (value.real, value.imag) if isinstance(value, complex) else (value, 0)
        exact = float(near.real) == real and float(near.imag) == imag
        new_name, new_value = name, near if exact else np_type.type(complex(math.nan, math.nan))
    elif np_type.kind == "f":
        nan, ftype = np_type.type(np.nan), np_type.type
        if value != value:  # NaN: only ``!=`` holds, for every element
            new_name, new_value = name, nan
        else:
            # A finite value too large for ftype is infinity there, which still
            # compares right with every element, so numpy need not warn.
            with np.errstate(over="ignore"):
                near = ftype(value)
            above = near if float(near) >= value else np.nextafter(near, ftype(math.inf))
            below = near if float(near) <= value else np.nextafter(near, ftype(-math.inf))
            new_name = name
            if name in {"valueeq", "valuene"}:
                # No element equals NaN: == selects nothing and != everything.
                new_value = near if float(near) == value else nan
            else:
                new_value = above if name in {"valuelt", "valuege"} else below
    else:
        if np_type.kind == "b":
            lo, hi = 0, 1
        else:
            info = np.iinfo(np_type)
            lo, hi = int(info.min), int(info.max)
        keep_all, keep_none = ("valuege", lo), ("valuelt", lo)
        if value != value:
            new_name, new_value = keep_all if name == "valuene" else keep_none
        elif name in {"valueeq", "valuene"}:
            # An int is whole, and math.isfinite cannot take one too large for a float.
            exact = type(value) is int or (math.isfinite(value) and value == math.floor(value))
            if exact and lo <= value <= hi:
                new_name, new_value = name, int(value)
            else:
                new_name, new_value = keep_all if name == "valuene" else keep_none
        else:
            # Integers: x < t is x < ceil(t), x <= t is x <= floor(t), and so on.
            if type(value) is float and math.isinf(value):
                bound = value
            elif name in {"valuelt", "valuege"}:
                bound = math.ceil(value)
            else:
                bound = math.floor(value)
            passes_all = {
                "valuelt": bound > hi,
                "valuele": bound >= hi,
                "valuegt": bound < lo,
                "valuege": bound <= lo,
            }[name]
            passes_none = {
                "valuelt": bound <= lo,
                "valuele": bound < lo,
                "valuegt": bound >= hi,
                "valuege": bound > hi,
            }[name]
            if passes_all:
                new_name, new_value = keep_all
            elif passes_none:
                new_name, new_value = keep_none
            else:
                new_name, new_value = name, int(bound)
        if np_type.kind == "b":
            new_value = bool(new_value)
    module = select if isinstance(parent, SelectOp) else indexunary
    new_op = getattr(module, new_name)[dtype]
    new_thunk = Scalar.from_value(new_value, dtype, is_cscalar=thunk._is_cscalar, name="")
    return new_op, new_thunk


class TypedBuiltinSelectOp(TypedOpBase):
    __slots__ = ()
    opclass = "SelectOp"

    def __call__(self, val, thunk=None):
        if thunk is None:
            thunk = False  # most basic form of 0 when unifying dtypes
        return _call_op(self, val, thunk=thunk)

    thunk_type = TypedBuiltinIndexUnaryOp.thunk_type


class TypedUserSelectOp(TypedOpBase):
    __slots__ = ()
    opclass = "SelectOp"
    # The handle is a GrB_IndexUnaryOp. One made by ``_from_indexunary`` borrows the
    # IndexUnaryOp's handle and sets ``_gb_obj_owner``, so it is not freed here.
    # Freeing it from both ops would be a use-after-free that tests do not catch,
    # since a freed handle usually still reads as valid.
    _owns_gb_obj = True

    def __init__(self, parent, name, type_, return_type, gb_obj, dtype2=None):
        super().__init__(parent, name, type_, return_type, gb_obj, f"{name}_{type_}", dtype2=dtype2)

    @property
    def orig_func(self):
        return self.parent.orig_func

    @property
    def _numba_func(self):
        return self.parent._numba_func

    thunk_type = TypedBuiltinSelectOp.thunk_type
    __call__ = TypedBuiltinSelectOp.__call__


class ParameterizedSelectOp(ParameterizedUdf):
    __slots__ = "func", "__signature__", "_is_udt"

    def __init__(self, name, func, *, anonymous=False, is_udt=False):
        self.func = func
        self.__signature__ = inspect.signature(func)
        self._is_udt = is_udt
        if name is None:
            name = getattr(func, "__name__", name)
        super().__init__(name, anonymous)

    def _call(self, *args, **kwargs):
        sel = self.func(*args, **kwargs)
        sel._parameterized_info = (self, args, kwargs)
        return SelectOp.register_anonymous(sel, self.name, is_udt=self._is_udt)


class SelectOp(OpBase):
    """Identical to an :class:`IndexUnaryOp <graphblas.core.operator.IndexUnaryOp>`,
    but must have a Boolean return type.

    A SelectOp is used exclusively to select a subset of values from a collection where
    the function returns True.

    Built-in and registered SelectOps are located in the ``graphblas.select`` namespace.
    """

    __slots__ = "orig_func", "is_positional", "_is_udt", "_numba_func"
    _module = select
    _modname = "select"
    _custom_dtype = None
    _typed_class = TypedBuiltinSelectOp
    _typed_user_class = TypedUserSelectOp

    @classmethod
    def _from_indexunary(cls, iop):
        obj = cls(
            iop.name,
            iop.orig_func,
            anonymous=iop._anonymous,
            is_positional=iop.is_positional,
            is_udt=iop._is_udt,
            numba_func=iop._numba_func,
        )
        if not all(x == BOOL for x in iop.types.values()):
            raise ValueError("SelectOp must have BOOL return type")
        for type_, t in iop._typed_ops.items():
            if iop.orig_func is not None:
                op = cls._typed_user_class(
                    obj,
                    iop.name,
                    t.type,
                    t.return_type,
                    t.gb_obj,
                )
                # Borrow the IndexUnaryOp's handle. Holding ``t`` keeps it alive while
                # this op can use it: in ``register_anonymous``, ``iop`` is a temporary,
                # and once it is collected the handle would be freed, and every call
                # would raise UninitializedObject.
                op._gb_obj_owner = t
            else:
                op = cls._typed_class(
                    obj,
                    iop.name,
                    t.type,
                    t.return_type,
                    t.gb_obj,
                    t.gb_name,
                )
            # type is not always equal to t.type, so can't use op._add
            # but otherwise perform the same logic
            obj._typed_ops[type_] = op
            obj.types[type_] = op.return_type
        return obj

    def _compile_udt(self, dtype, dtype2):
        if dtype2 is None:  # pragma: no cover
            dtype2 = dtype
        dtypes = (dtype, dtype2)
        if dtypes in self._udt_types:
            return self._udt_ops[dtypes]
        from ..udt import _refuse_half

        _refuse_half(self, dtype, dtype2)
        if self._numba_func is None:
            raise KeyError(f"{self.name} does not work with {dtypes} types")

        # It would be nice if we could reuse compiling done for IndexUnaryOp
        numba_func = self._numba_func
        sig = (dtype.numba_type, UINT64.numba_type, UINT64.numba_type, dtype2.numba_type)
        _compile_udf_for_udt(
            numba_func, sig, op_kind="select", op_name=self.name, dtypes=(dtype, dtype2)
        )
        select_wrapper, wrapper_sig = _get_udt_wrapper(
            numba_func, BOOL, dtype, dtype2, include_indexes=True
        )
        return _finalize_udt_op(
            self, dtype, dtype2, BOOL, select_wrapper, wrapper_sig, TypedUserSelectOp
        )

    @classmethod
    def register_anonymous(cls, func, name=None, *, parameterized=False, is_udt=False):
        """Register a SelectOp without registering it in the ``graphblas.select`` namespace.

        Because it is not registered in the namespace, the name is optional.
        The return type must be Boolean.

        Parameters
        ----------
        func : FunctionType
            The function to compile. For all current backends, this must be able
            to be compiled with ``numba.njit``.
            ``func`` takes four input parameters (any dtype, uint64, uint64,
            any dtype) and returns boolean. The first argument (any dtype) is
            the value of the input Matrix or Vector, the second argument (uint64)
            is the row index of the Matrix or the index of the Vector, the third
            argument (uint64) is the column index of the Matrix or 0 for a Vector,
            and the fourth argument (any dtype) is the value of the input Scalar.
            A difference of two indices wraps when it would be negative; see
            :ref:`unsigned indices <udf_indices>`.
        name : str, optional
            The name of the operator. This *does not* show up as ``gb.select.{name}``.
        parameterized : bool, default False
            When True, create a parameterized user-defined operator, which means
            additional parameters can be "baked into" the operator when used.
            For example, ``gb.binary.isclose`` is a parameterized BinaryOp that
            optionally accepts ``rel_tol`` and ``abs_tol`` parameters, and it
            can be used as: ``A.ewise_mult(B, gb.binary.isclose(rel_tol=1e-5))``.
            When creating a parameterized user-defined operator, the ``func``
            parameter must be a callable that *returns* a function that will
            then get compiled.
        is_udt : bool, default False
            Whether the operator is intended to operate on user-defined types.
            If True, then the function will not be automatically compiled for
            builtin types, and it will be compiled "just in time" when used.
            Setting ``is_udt=True`` is also helpful when the left and right
            dtypes need to be different.

        Returns
        -------
        SelectOp or ParameterizedSelectOp

        """
        cls._check_supports_udf("register_anonymous")
        if parameterized:
            return ParameterizedSelectOp(name, func, anonymous=True, is_udt=is_udt)
        iop = IndexUnaryOp._build(name, func, anonymous=True, is_udt=is_udt)
        return SelectOp._from_indexunary(iop)

    @classmethod
    def register_new(cls, name, func, *, parameterized=False, is_udt=False, lazy=False):
        """Register a new SelectOp and save it to ``graphblas.select`` namespace.

        The function will also be registered as a IndexUnaryOp with the same name.
        The return type must be Boolean.

        Parameters
        ----------
        name : str
            The name of the operator. This will show up as ``gb.select.{name}``.
            The name may contain periods, ".", which will result in nested objects
            such as ``gb.select.x.y.z`` for name ``"x.y.z"``.
        func : FunctionType
            The function to compile. For all current backends, this must be able
            to be compiled with ``numba.njit``.
            ``func`` takes four input parameters (any dtype, uint64, uint64,
            any dtype) and returns boolean. The first argument (any dtype) is
            the value of the input Matrix or Vector, the second argument (uint64)
            is the row index of the Matrix or the index of the Vector, the third
            argument (uint64) is the column index of the Matrix or 0 for a Vector,
            and the fourth argument (any dtype) is the value of the input Scalar.
            A difference of two indices wraps when it would be negative; see
            :ref:`unsigned indices <udf_indices>`.
        parameterized : bool, default False
            When True, create a parameterized user-defined operator, which means
            additional parameters can be "baked into" the operator when used.
            For example, ``gb.binary.isclose`` is a parameterized BinaryOp that
            optionally accepts ``rel_tol`` and ``abs_tol`` parameters, and it
            can be used as: ``A.ewise_mult(B, gb.binary.isclose(rel_tol=1e-5))``.
            When creating a parameterized user-defined operator, the ``func``
            parameter must be a callable that *returns* a function that will
            then get compiled.
        is_udt : bool, default False
            Whether the operator is intended to operate on user-defined types.
            If True, then the function will not be automatically compiled for
            builtin types, and it will be compiled "just in time" when used.
            Setting ``is_udt=True`` is also helpful when the left and right
            dtypes need to be different.
        lazy : bool, default False
            If False (the default), then the function will be automatically
            compiled for builtin types (unless ``is_udt`` is True).
            Compiling functions can be slow, however, so you may want to
            delay compilation and only compile when the operator is used,
            which is done by setting ``lazy=True``.

        Examples
        --------
        >>> gb.select.register_new("upper_left_triangle", lambda x, i, j, thunk: i + j <= thunk)
        >>> dir(gb.select)
        [..., 'upper_left_triangle', ...]

        """
        cls._check_supports_udf("register_new")
        iop = IndexUnaryOp.register_new(
            name, func, parameterized=parameterized, is_udt=is_udt, lazy=lazy
        )
        module, funcname = cls._remove_nesting(name, strict=False)
        if lazy:
            module._delayed[funcname] = (
                cls._get_delayed,
                {"name": name},
            )
        elif parameterized:
            op = ParameterizedSelectOp(funcname, func, is_udt=is_udt)
            setattr(module, funcname, op)
            return op
        elif not all(x == BOOL for x in iop.types.values()):
            # Undo registration of indexunaryop
            imodule, funcname = IndexUnaryOp._remove_nesting(name, strict=False)
            delattr(imodule, funcname)
            raise ValueError("SelectOp must have BOOL return type")
        else:
            return getattr(module, funcname)

    @classmethod
    def _get_delayed(cls, name):
        imodule, funcname = IndexUnaryOp._remove_nesting(name, strict=False)
        iop = getattr(imodule, name)
        if not all(x == BOOL for x in iop.types.values()):
            raise ValueError("SelectOp must have BOOL return type")
        module, funcname = cls._remove_nesting(name, strict=False)
        return getattr(module, funcname)

    @classmethod
    def _initialize(cls):
        if cls._initialized:  # pragma: no cover (safety)
            return
        # IndexUnaryOp adds it boolean-returning objects to SelectOp
        IndexUnaryOp._initialize()
        cls._initialized = True

    def __init__(
        self,
        name,
        func=None,
        *,
        anonymous=False,
        is_positional=False,
        is_udt=False,
        numba_func=None,
    ):
        super().__init__(name, anonymous=anonymous)
        self.orig_func = func
        self._numba_func = numba_func
        self.is_positional = is_positional
        self._is_udt = is_udt
        if is_udt:
            self._udt_types = {}  # {(dtype, thunk_type): DataType}
            self._udt_ops = {}  # {(dtype, thunk_type): TypedUserSelectOp}

    __call__ = TypedBuiltinSelectOp.__call__


ParameterizedSelectOp._op_class = SelectOp

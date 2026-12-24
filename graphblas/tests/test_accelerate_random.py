"""Each method that the accelerator speeds up, on random input, against its Python original.

``ARGUMENTS`` has a function for each such method, by name. ``test_every_method_is_here`` fails if
one is missing, so a new fast function cannot be added without a comparison.
"""

import re

import numpy as np
import pytest

import graphblas as gb
from graphblas import Matrix, Scalar, Vector, agg, binary, dtypes, monoid, semiring, unary
from graphblas.core import _supports_udfs as supports_udfs
from graphblas.core import base, operator, ss
from graphblas.core.accelerate import _accel
from graphblas.core.expr import Updater
from graphblas.core.matrix import MatrixExpression, TransposedMatrix
from graphblas.core.scalar import ScalarExpression, ScalarIndexExpr
from graphblas.core.vector import VectorExpression

if _accel is None:
    pytest.skip("needs the accelerator", allow_module_level=True)

suitesparse = gb.backend == "suitesparse"
DTYPES = [dtypes.BOOL, dtypes.INT8, dtypes.INT32, dtypes.INT64, dtypes.UINT8, dtypes.UINT64]
DTYPES += [dtypes.FP32, dtypes.FP64, dtypes.FP64, dtypes.FP64]
if hasattr(dtypes, "FC64"):
    DTYPES += [dtypes.FC32, dtypes.FC64]
UDT = dtypes.register_anonymous(np.dtype([("accel_x", np.int64), ("accel_y", np.float64)]))
UNARY = [unary.ainv, unary.abs, unary.identity, unary.minv, unary.lnot, unary.one, unary.ainv[int]]
BINARY = [
    binary.plus,
    binary.minus,
    binary.first,
    binary.second,
    binary.lt,
    binary.eq,
    binary.times,
]
BINARY += [binary.lor, binary.pair, binary.plus[float], binary.max]
MONOID = [
    monoid.plus,
    monoid.min,
    monoid.max,
    monoid.lor,
    monoid.any,
    monoid.times,
    monoid.plus[int],
]
SEMIRING = [semiring.plus_times, semiring.min_plus, semiring.lor_land, semiring.any_pair]
SEMIRING += [semiring.plus_first, semiring.max_second, semiring.plus_times[float]]
if suitesparse:
    SEMIRING += [semiring.ss.min_firsti, semiring.ss.any_secondj1]
if supports_udfs:
    BINARY.append(binary.register_anonymous(lambda x, y: x - y)[int])
    MONOID.append(monoid.register_anonymous(binary.register_anonymous(lambda x, y: x + y), 0)[int])
    SEMIRING.append(semiring.register_anonymous(monoid.plus, binary.times)[int])
WRONG = [None, "nope", 1.5, "+", agg.sum, agg.mean, unary.exp, object]


class MyVector(Vector):
    pass


class MyMatrix(Matrix):
    pass


class Maker:
    """Makes random objects. Two with the same seed make equal ones."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.n = int(self.rng.choice([1, 3, 4, 6]))
        self.kept = []  # each Vector and Matrix, to see what a call changed
        self.can_export = suitesparse

    def pick(self, items):
        return items[int(self.rng.integers(len(items)))]

    def chance(self, p):
        return self.rng.random() < p

    def values(self, dtype, size):
        if dtype == UDT:
            rv = np.zeros(size, UDT.np_type)
            rv["accel_x"] = self.rng.integers(0, 4, size)
            return rv
        rv = self.rng.integers(0, 5, size)
        if dtype.np_type.kind in "fc":
            rv = rv / 2
            if self.chance(0.1):
                rv[:1] = np.nan
        return rv.astype(dtype.np_type)

    def dtype(self):
        return UDT if self.chance(0.06) else self.pick(DTYPES)

    def size(self):
        return self.pick([0, 1, 5]) if self.chance(0.08) else self.n

    def new(self, cls, dtype=None, shape=None):
        dtype = self.dtype() if dtype is None else dtype
        ndim = 1 if issubclass(cls, Vector) else 2
        shape = tuple(self.size() for _ in range(ndim)) if shape is None else shape
        rv = cls(dtype, *shape, name=f"x{len(self.kept)}")
        self.kept.append(rv)
        total = int(np.prod(shape))
        kind = self.pick(["sparse", "sparse", "sparse", "empty", "iso", "full"])
        if total > 0 and kind != "empty":
            chosen = np.arange(total)
            if kind == "sparse":
                chosen = chosen[self.rng.random(total) < 0.5]
            values = self.values(dtype, chosen.size)
            if kind == "iso":
                values[:] = values[0]
            indices = np.unravel_index(chosen, shape)
            rv.build(*indices, values)
            if kind == "iso" and dtype != UDT:
                rv << rv.dup(clear=True) if self.chance(0.1) else None
                rv[...] = values[0].item()
        if self.chance(0.15) and rv.nvals and dtype != UDT:  # leave work to be finished
            index = rv.to_coo()
            del rv[tuple(int(a[0]) for a in index[:ndim]) if ndim == 2 else int(index[0][0])]
        if self.chance(0.03) and self.can_export:
            rv.ss.export(give_ownership=True)  # its handle is NULL now
        return rv

    def vector(self, **kwargs):
        return self.new(MyVector if self.chance(0.04) else Vector, **kwargs)

    def matrix(self, **kwargs):
        return self.new(MyMatrix if self.chance(0.04) else Matrix, **kwargs)

    def operand(self, kind=None):
        kind = self.pick(["v", "A", "A", "T"]) if kind is None else kind
        if kind == "v":
            return self.vector()
        return self.matrix().T if kind == "T" else self.matrix()

    def scalar(self):
        dtype = self.dtype()
        rv = Scalar(dtype, is_cscalar=self.chance(0.5), name="s")
        if self.chance(0.8):
            value = self.values(dtype, 1)[0]
            rv.value = value if dtype == UDT else value.item()
        return rv

    def number(self):
        values = [0, 1, 7, -3, 200, 2**40, 2**63, 1.5, -2.25, np.nan, np.inf, 1e300, True, False]
        return self.pick([*values, 1 + 2j, np.float32(1.5), np.int8(3), np.bool_(True)])

    def index(self, wrong=0.1):
        if self.chance(wrong):
            return self.pick([self.n, -self.n - 1, 2**64, 1.0, None, True, "a", (0, 0), (0,)])
        i = int(self.rng.integers(-self.n, self.n))
        return self.pick([i, i, i, np.int64(i), np.int16(i), np.uint8(abs(i) % self.n)])

    def key(self, x):
        if x.ndim == 2 and not self.chance(0.05):
            return self.index(), self.index()
        return self.pick([slice(None), [0]]) if self.chance(0.05) else self.index()

    def op(self, ops):
        return self.pick(WRONG if self.chance(0.08) else ops)

    def mask(self, x):
        parent = x if self.chance(0.1) else self.operand("v" if x.ndim == 1 else "A")
        if self.chance(0.05):
            parent = self.operand()
        if self.chance(0.04):
            return parent
        mask = self.pick([parent.S, parent.V]) if not parent.dtype._is_udt else parent.S
        return ~mask if self.chance(0.4) else mask

    def updater_args(self, x):
        args = []
        kwargs = {}
        if self.chance(0.7):
            mask = self.mask(x)
            if self.chance(0.7):
                args.append(mask)
            else:
                kwargs["mask"] = mask
            if self.chance(0.4):
                if self.chance(0.5):
                    args.append(gb.replace)
                else:
                    kwargs["replace"] = self.chance(0.8)
        if self.chance(0.5):
            accum = self.op(BINARY + MONOID)
            if self.chance(0.7):
                args.append(accum)
            else:
                kwargs["accum"] = accum
        if self.chance(0.03):
            kwargs[self.pick(["nope", "nthreads", "input_mask"])] = 1
        return args, kwargs

    def expression(self, kind=None, x=None):
        """An expression of a kind of result (``v``, ``A`` or ``s``) that may use ``x``."""
        kind = self.pick(["v", "A", "s"]) if kind is None else kind

        def operand(kind):
            is_used = x is not None and x.ndim == (1 if kind == "v" else 2) and self.chance(0.15)
            return x if is_used else self.operand(kind)

        if kind == "s":
            self.can_export = False  # to reduce a NULL handle crashes in SuiteSparse
            if self.chance(0.6):
                return operand("v").reduce(self.op(MONOID))
            return operand(self.pick(["A", "T"])).reduce_scalar(self.op(MONOID))
        matrix = self.pick(["A", "A", "T"])
        how = self.pick(["apply", "or", "and", "matmul", "reduce"])
        if how == "apply":
            return operand("v" if kind == "v" else matrix).apply(self.op(UNARY))
        if how == "matmul" or (how == "reduce" and kind == "A"):
            op = self.op(SEMIRING)
            if kind == "A":
                return op(operand(matrix) @ operand(self.pick(["A", "T"])))
            return op(
                operand(matrix) @ operand("v")
                if self.chance(0.5)
                else operand("v") @ operand(matrix)
            )
        if how == "reduce":
            method = self.pick(["reduce_rowwise", "reduce_columnwise"])
            return getattr(operand(matrix), method)(self.op(MONOID + BINARY))
        kinds = ("v", "v") if kind == "v" else (matrix, self.pick(["A", "T"]))
        left, right = (operand(kind) for kind in kinds)
        op = self.op(BINARY + MONOID)
        return op(left | right) if how == "or" else op(left & right)

    def right_side(self, x):
        """What to store in ``x``."""
        how = self.pick(["expr", "expr", "expr", "object", "object", "number", "number", "other"])
        kind = "v" if x.ndim == 1 else "A"
        if how == "expr":
            return self.expression(self.pick(["v", "A", "s"]) if self.chance(0.05) else kind, x)
        if how == "object":
            return self.operand() if self.chance(0.1) else self.operand(kind)
        if how == "number":
            return self.number()
        return self.pick([self.scalar(), "a", None, self.expression("s"), [1, 2]])

    def name(self):
        return {"name": self.pick(["given", None])} if self.chance(0.3) else {}


def new_arguments(make, cls):
    ndim = 1 if cls is Vector else 2
    dtype = make.pick([make.dtype(), "FP64", "int", float, bool, np.int16, "nope", None, 5])
    sizes = [make.pick([0, 3, 3, 7, np.int64(3), -1, 2**60, 1.5, None, True]) for _ in range(ndim)]
    names = ["size"] if ndim == 1 else ["nrows", "ncols"]
    n = make.pick([ndim, ndim, ndim, 0, 1])
    kwargs = dict(zip(names[n:], sizes[n:], strict=True)) if make.chance(0.7) else {}
    if make.chance(0.05):
        kwargs["nope"] = 1
    return (cls, dtype, *sizes[:n]), kwargs | make.name()


def dup_arguments(make, cls):
    x = make.operand("v" if cls is Vector else "A")
    kwargs = make.name()
    if make.chance(0.4):
        kwargs["clear"] = make.pick([True, True, False, 1])
    if make.chance(0.3):
        kwargs["dtype"] = make.pick([make.dtype(), int, "FP32", "nope", None])
    return (x,), kwargs


def update_arguments(make, cls):
    x = make.operand("v" if cls is Vector else "A")
    return (x, make.right_side(x)), {}


def updater_arguments(make, cls):
    x = make.operand(make.pick(["v", "A"]))
    args, kwargs = make.updater_args(x)
    return (x(*args, **kwargs), make.right_side(x)), {}


def infix_arguments(make, cls):
    other = make.pick([make.operand(), make.scalar(), 1.5, "a"]) if make.chance(0.05) else None
    x = make.operand("v" if cls is Vector else "A")
    return (x, make.operand(make.pick(["v", "A", "T"])) if other is None else other), {}


def call_op_arguments(make, cls):
    ops = {"BinaryOp": BINARY, "Monoid": MONOID, "Semiring": SEMIRING}
    kind = getattr(cls, "opclass", cls.__name__)
    choices = [op for op in ops[kind] if type(op) is cls]
    if not choices:
        return None
    left = make.operand()
    right = make.operand("v" if left.ndim == 1 and make.chance(0.7) else None)
    infix = make.pick([lambda: left | right, lambda: left & right, lambda: left @ right])()
    args = (infix, 0, 0) if make.chance(0.05) else (infix,)
    return (make.pick(choices), *args), {}


def call_arguments(make, cls):
    if cls not in {Vector, Matrix}:
        return call_op_arguments(make, cls)
    x = make.operand("v" if cls is Vector else "A")
    args, kwargs = make.updater_args(x)
    return (x, *args), kwargs


def expression_arguments(make, cls):
    kinds = {VectorExpression: "v", MatrixExpression: "A", ScalarExpression: "s"}
    return (make.expression(kinds.get(cls)),), {}


def new_expression_arguments(make, cls):
    args, _ = expression_arguments(make, cls)
    kwargs = make.name()
    if make.chance(0.1):
        kwargs["dtype"] = make.dtype()
    return args, kwargs


def self_arguments(make, cls):
    if cls is Scalar:
        return (make.scalar(),), {}
    return (make.operand("v" if cls is Vector else "A"),), {}


def get_arguments(make, cls):
    x = make.scalar() if cls is Scalar else make.operand("v" if cls is Vector else "A")
    default = [make.pick([None, 7])] if make.chance(0.4) else []
    if cls is Scalar:
        return (x, *default), {}
    index = [make.index() for _ in range(x.ndim)]
    return (x, *index, *default), {}


def item_arguments(make, cls):
    x = make.operand("v" if cls is Vector else "A")
    return (x, make.key(x)), {}


def setitem_arguments(make, cls):
    x = make.operand("v" if cls is Vector else "A")
    value = make.number() if make.chance(0.8) else make.pick([make.scalar(), "a", None])
    return (x, make.key(x), value), {}


def method_arguments(ops):
    def rv(make, cls):
        make.can_export = False  # as in ``Maker.expression``
        x = make.operand("v" if cls is Vector else "A")
        args = [make.op(ops)] if make.chance(0.85) else []
        kwargs = {make.pick(["allow_empty", "right", "nope"]): False} if make.chance(0.05) else {}
        return (x, *args), kwargs

    return rv


def index_expr_arguments(make, cls):
    x = make.operand()
    index = tuple(int(make.rng.integers(n)) if n else 0 for n in x.shape)
    return (x[index if x.ndim == 2 else index[0]],), {}


def new_index_expr_arguments(make, cls):
    args, _ = index_expr_arguments(make, cls)
    return args, make.name()


def from_value_arguments(make, cls):
    value = make.pick([make.number(), make.number(), make.scalar(), "a", None])
    args = [make.pick([make.dtype(), int, None])] if make.chance(0.2) else []
    kwargs = {"is_cscalar": make.pick([True, False, None])} if make.chance(0.4) else {}
    return (value, *args), kwargs | make.name()


ARGUMENTS = {
    "__call__": call_arguments,
    "__and__": infix_arguments,
    "__getitem__": item_arguments,
    "__lshift__": lambda make, cls: (updater_arguments if cls is Updater else update_arguments)(
        make, cls
    ),
    "__matmul__": infix_arguments,
    "__new__": new_arguments,
    "__or__": infix_arguments,
    "__setitem__": setitem_arguments,
    "apply": method_arguments(UNARY),
    "dup": dup_arguments,
    "from_value": from_value_arguments,
    "get": get_arguments,
    "new": lambda make, cls: (
        new_index_expr_arguments if cls is ScalarIndexExpr else new_expression_arguments
    )(make, cls),
    "reduce": method_arguments(MONOID + BINARY),
    "reduce_columnwise": method_arguments(MONOID + BINARY),
    "reduce_rowwise": method_arguments(MONOID + BINARY),
    "reduce_scalar": method_arguments(MONOID + BINARY),
}
ARGUMENTS["update"] = ARGUMENTS["__lshift__"]
EXPRESSIONS = {VectorExpression, MatrixExpression, ScalarExpression}


def find_methods():
    """Return the class, name and wrapper of each method with a function in the accelerator."""
    classes = [Scalar, Vector, Matrix, TransposedMatrix, ScalarIndexExpr, Updater]
    classes += [base.BaseExpression, VectorExpression, MatrixExpression, ScalarExpression]
    for module in (operator.binary, operator.monoid, operator.semiring):
        classes += [val for val in vars(module).values() if isinstance(val, type)]
    if suitesparse:
        classes += [ss.vector.ss, ss.matrix.ss]
    kinds = {type(vars(Vector)[name]) for name in ("get", "nvals")}
    kinds.add(type(vars(Scalar)["from_value"]))
    rv = {}
    for cls in dict.fromkeys(classes):
        for name, val in vars(cls).items():
            if isinstance(val, staticmethod):
                val = val.__func__
            if type(val) in kinds:
                prefix = f"{cls.__module__.split('.')[-1]}." if cls.__name__ == "ss" else ""
                rv[f"{prefix}{cls.__name__}.{name}"] = cls, name, val
    return rv


METHODS = find_methods()


def get_arguments_for(make, cls, name):
    is_property = not callable(vars(cls)[name]) and name != "from_value"
    if name == "format":
        args, _ = self_arguments(make, Matrix if "matrix" in cls.__module__ else Vector)
        return (args[0].ss,), {}
    if cls is ScalarIndexExpr and is_property:
        return index_expr_arguments(make, cls)
    if cls in EXPRESSIONS and name != "new":
        return expression_arguments(make, cls)
    if is_property and name != "__new__":
        return self_arguments(make, cls)
    return ARGUMENTS[name](make, cls)


def describe(x):
    if isinstance(x, (tuple, list)):
        return [describe(val) for val in x]
    if isinstance(x, np.ndarray):
        return [str(x.dtype), str(x.tolist())]
    text = [type(x).__name__]
    try:
        if isinstance(x, (Vector, Matrix)):
            text += [x.dtype.name, str(x.shape), "" if re.match(r"[svM]_\d", x.name) else x.name]
            return text + [str(a.tolist()) for a in x.to_coo()]
        if isinstance(x, Scalar):
            name = "" if re.match(r"s_\d", x.name) else x.name
            return [*text, name, x.dtype.name, x.is_cscalar, repr(x.value)]
        if isinstance(x, base.BaseExpression):
            text += [x.method_name, x.cfunc_name, str(x.op), x.dtype.name, str(x.shape)]
            return [*text, x.at, x.bt, x.expr_repr, describe(x.args), describe(x._value)]
        if isinstance(x, Updater):
            kwargs = {key: describe(val) for key, val in x.kwargs.items()}
            return [*text, describe(x.parent), kwargs, x.opts]
        if hasattr(x, "resolved_indexes"):
            indices = [(i.index.value, i.size) for i in x.resolved_indexes.indices]
            return [*text, describe(x.parent), str(indices), describe(x._value)]
        if hasattr(x, "left"):
            return [*text, describe(x.left), describe(x.right), str(x.shape)]
        if hasattr(x, "__self__"):  # a bound method
            return [*text, x.__name__, describe(x.__self__)]
        if isinstance(x, gb.core.mask.Mask):
            return [*text, describe(x.parent)]
    except Exception as exc:
        return [*text, *describe_error(exc)]
    return [*text, re.sub(r"0x[0-9a-f]+", "0x", repr(x))]


def describe_error(exc):
    text = re.sub(r"\b([svM])_\d+", r"\1_N", str(exc))  # numbers of generated names
    return ["raises", type(exc).__name__, re.sub(r"0x[0-9a-f]+", "0x", text)]


def run(cls, name, func, seed, *, is_original, has_other_self=False):
    """Make random arguments and call ``func``. Return what it gave and what is in each object.

    With ``has_other_self``, a method of Vector gets a Matrix as ``self``, and the other way round.
    """
    make = Maker(seed)
    try:
        arguments = get_arguments_for(make, cls, name)
        if has_other_self:
            other = make.operand("v" if cls is Matrix else "A")
            arguments = (other, *arguments[0][1:]), arguments[1]
    except Exception as exc:
        return ["arguments", describe_error(exc)], None
    if arguments is None:
        return ["no arguments"], None
    args, kwargs = arguments
    try:
        if isinstance(func, property):
            result = func.fget(*args)
        elif not is_original and not callable(func):
            result = type(func).__get__(func, args[0], type(args[0]))
        else:
            result = func(*args, **kwargs)
        result = describe(result)
    except Exception as exc:
        result = describe_error(exc)
    return result, [describe(x) for x in make.kept]


def compare(method, seeds, **kwargs):
    cls, name, wrapper = METHODS[method]
    fast, original = wrapper, wrapper.__wrapped__
    if name.startswith("from_"):
        fast = getattr(cls, name)
        original = original.__get__(None, cls)
    n_results = 0
    for seed in seeds:
        with gb.config.set(autocompute=seed % 3 > 0):
            expected = run(cls, name, original, seed, is_original=True, **kwargs)
            # Twice, since the accelerator learns from the first call with an operator and dtypes
            result = run(cls, name, fast, seed, is_original=False, **kwargs)
            again = run(cls, name, fast, seed, is_original=False, **kwargs)
        assert result == expected, (method, seed)
        assert again == expected, (method, seed)
        n_results += result[1] is not None and "raises" not in result[0][:1]
    return n_results


def test_every_method_is_here():
    missing = {
        method
        for method, (cls, name, _) in METHODS.items()
        if callable(vars(cls)[name]) and name not in ARGUMENTS
    }
    assert missing == set()
    assert len(METHODS) > 50


@pytest.mark.parametrize("method", METHODS)
def test_random_calls(method):
    n_results = compare(method, range(60))
    assert n_results > 5 or "TypedUser" in method and not supports_udfs


@pytest.mark.parametrize(
    "method", [method for method in METHODS if re.match(r"(Vector|Matrix)\.(?!__new__)", method)]
)
def test_self_of_another_class(method):
    """``Vector.reduce(A, op)`` is wrong, and must not change what ``A.reduce_scalar(op)`` does."""
    _accel.forget_plans()
    compare(method, range(40), has_other_self=True)
    for other in METHODS:
        if re.search(r"\.(apply|reduce\w*|__call__)$", other):
            compare(other, range(5))


@pytest.mark.slow
@pytest.mark.parametrize("method", METHODS)
def test_more_random_calls(method):
    compare(method, range(60, 1500))

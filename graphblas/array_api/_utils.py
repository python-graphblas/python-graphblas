"""Private helpers shared by the modules of ``graphblas.array_api``."""

import math

import numpy as np

from .. import binary, config, monoid, unary
from ..core.scalar import Scalar
from ..core.tensor import Tensor
from ..core.tensor_ewise import _broadcast_factor, _lift_rank, _outer_plan
from ..dtypes import DataType, lookup_dtype


class DensifyError(ValueError):
    """An operation would allocate a dense array past ``array_api_densify_limit``.

    Raise the limit with ``gb.config.set(array_api_densify_limit=...)``.
    """


DensifyError.__module__ = "graphblas.array_api"  # (its public name, in tracebacks too)


class DensifyBufferError(DensifyError, BufferError):
    """The DensifyError of a DLPack export: also a BufferError, the standard's error for an
    array that cannot be exported, which a consumer catches to fall back to another
    conversion.
    """


def densify_limit():
    return config.get("array_api_densify_limit", 10**8)


def check_dense(n, what):
    """Raise DensifyError if ``what`` would store ``n`` elements densely, more than the limit."""
    if n > (limit := densify_limit()):
        raise DensifyError(
            f"{what} would hold {n} elements densely, more than the limit of {limit}. Raise "
            "`graphblas.config` option array_api_densify_limit "
            "(`with gb.config.set(array_api_densify_limit=...)`) to allow it."
        )


def gb_dtype(dtype):
    return lookup_dtype(np.dtype(dtype))


def np_dtype(gbdtype):
    return np.dtype(gbdtype.np_type)


def scalar(value, dtype):
    """``value`` as a numpy scalar of ``dtype`` (numpy's cast, warnings silenced)."""
    with np.errstate(all="ignore"):
        return np.asarray(value).astype(dtype, copy=False)[()]


_SCALARS = {}


def gb_scalar(value, dtype):
    """A GraphBLAS Scalar of the numpy ``dtype`` whose value is ``value``, cast as numpy casts it.

    The Scalars are only read (as operands), so they are cached by their bytes: making one
    costs about three times a cache hit.
    """
    value = scalar(value, dtype)
    key = (value.dtype.str, value.tobytes())
    if (s := _SCALARS.get(key)) is None:
        if len(_SCALARS) > 1024:
            _SCALARS.clear()
        s = _SCALARS[key] = Scalar.from_value(value, gb_dtype(dtype))
    return s


def same_value(a, b):
    """Whether two scalars are identical as values: NaN matches NaN, -0.0 differs from 0.0."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.dtype.kind == "c" or b.dtype.kind == "c":
        return same_value(a.real, b.real) and same_value(a.imag, b.imag)
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        if np.isnan(a) or np.isnan(b):
            return bool(np.isnan(a) and np.isnan(b))
        return bool(a == b and np.signbit(a) == np.signbit(b))
    return bool(np.equal(a, b))


def differs(values, fill):
    """Boolean array: where ``values`` is not identical to the scalar ``fill``, as ``same_value``
    compares them.
    """
    kind = values.dtype.kind
    if kind == "c":
        return differs(values.real, np.real(fill)) | differs(values.imag, np.imag(fill))
    if kind == "f":
        if np.isnan(fill):
            return ~np.isnan(values)
        return (values != fill) | (np.signbit(values) != np.signbit(fill))
    return values != fill


def expansion_check(Ta, Tb, shape, name=None, fills=None):
    """Raise DensifyError if a union of ``Ta`` and ``Tb`` broadcast to ``shape`` would
    replicate more entries than the limit.

    A union replicates each broadcast operand's entries along the axes it broadcasts over.
    ``name`` and ``fills``, of the function that takes the union, let the error say why, and
    how to keep such a result sparse.
    """
    if Ta.shape == Tb.shape:
        return
    replicated = 0
    repeated = []
    for T in (Ta, Tb):
        factor = _broadcast_factor(T.shape, shape)
        if factor > 1:
            replicated += factor * T.nvals
            repeated.append((T, factor))
    if replicated <= densify_limit():
        return
    if name is None:
        check_entries(
            replicated,
            f"broadcasting shapes {Ta.shape} and {Tb.shape} to {shape}",
            "copies of a broadcast operand's entries",
        )
    if len(repeated) == 1:
        [(T, factor)] = repeated
        entries = "1 entry" if T.nvals == 1 else f"{T.nvals} entries"
        stored = f"copies of the {T.shape} operand's {entries}"
        repeats = (
            f"each entry of the {T.shape} operand is repeated {factor} times, along the axes "
            "it broadcasts over"
        )
    else:
        stored = "copies of the broadcast operands' entries"
        repeats = "each broadcast operand's entries are repeated along the axes it broadcasts over"
    fa, fb = (np.asarray(f).item() for f in fills)
    why = (
        f"With fills {fa!r} and {fb!r}, the result stores an entry wherever either operand "
        f"does, so {repeats}."
    )
    if (hint := _product_hint(name, Ta, Tb, shape, repeated)) is not None:
        why += f" {hint}"
    check_entries(replicated, f"{name} of shapes {Ta.shape} and {Tb.shape}", stored, why)


def _product_hint(name, Ta, Tb, shape, repeated):
    """How to keep ``A + v`` or ``A - v`` sparse when it only feeds a product ``@ x``, or None
    where the form below does not give its values: ``A`` must be 2-d and ``v`` a row that
    broadcasts over it, the second operand for subtract.
    """
    if name not in {"add", "subtract"} or len(shape) != 2 or len(repeated) != 1:
        return None
    [(v, _)] = repeated
    A = Tb if v is Ta else Ta
    if A.shape != shape or v.shape not in {(shape[1],), (1, shape[1])}:
        return None
    if name == "subtract" and v is Ta:
        return None
    sign = "+" if name == "add" else "-"
    return (
        f"When it only feeds a product with a vector x, with A the {A.shape} operand and v the "
        f"{v.shape} one, A @ x {sign} xp.vecdot(v, x) gives the values of (A {sign} v) @ x "
        f"without storing A {sign} v, as a PageRank's correction for dangling nodes can be."
    )


def mult_expansion_check(Ta, Tb, shape):
    """Raise DensifyError if an intersection (``ewise_mult``) of ``Ta`` and ``Tb`` broadcast
    to ``shape`` would store more entries than the limit.

    Only when both operands broadcast does an intersection store more than either operand.
    If ``tensor_ewise._outer_plan`` takes the outer product as one kron, the result stores
    nnz(a) * nnz(b) entries; otherwise the Tensor replicates the cheaper operand. Both counts
    are the Tensor guard's own (``tensor_ewise._check_expansion``).
    """
    fa = _broadcast_factor(Ta.shape, shape)
    fb = _broadcast_factor(Tb.shape, shape)
    if fa > 1 and fb > 1:
        replicated = min(fa * Ta.nvals, fb * Tb.nvals)
        if replicated <= densify_limit():
            # The kron's count is never larger: it runs only where b varies on axes where a
            # has size 1, so nnz(b) <= fa
            return
        what = f"an outer product of shapes {Ta.shape} and {Tb.shape}"
        ndim = len(shape)
        if _outer_plan(_lift_rank(Ta, ndim), _lift_rank(Tb, ndim), shape) is not None:
            check_entries(Ta.nvals * Tb.nvals, what)
        else:
            check_entries(replicated, what)


def check_entries(n, what, stored="entries", why=None):
    """Raise DensifyError if ``what`` would store ``n`` entries, more than the limit;
    ``stored`` names them in the message, and ``why``, if given, follows that sentence.
    """
    if n > (limit := densify_limit()):
        why = "" if why is None else f" {why}"
        raise DensifyError(
            f"{what} would store {n} {stored}, more than the limit of {limit}.{why} Raise "
            "`graphblas.config` option array_api_densify_limit "
            "(`with gb.config.set(array_api_densify_limit=...)`) to allow it."
        )


def empty_tensor(dtype, shape):
    shape = tuple(shape)
    return empty_0d(dtype) if not shape else Tensor(gb_dtype(dtype), shape)


_EMPTY_0D = {}


def empty_0d(dtype):
    """An empty 0-d Tensor of ``dtype``, a numpy dtype or a graphblas one (a 0-d Array stores
    nothing: its value is its fill).

    It is an O(1) copy-on-write copy of one made once per dtype. Making a new one (a Matrix
    and a format setting) would about double the time of a 0-d operation, and time-stepping
    loops make one per operation.
    """
    gdt = dtype if isinstance(dtype, DataType) else gb_dtype(dtype)
    if (T := _EMPTY_0D.get(gdt)) is None:
        T = _EMPTY_0D[gdt] = Tensor(gdt, ())
    return T.dup()


def full_tensor(dtype, shape, value):
    """A Tensor storing ``value`` at every position, iso and full, so O(1) memory."""
    T = Tensor(gb_dtype(dtype), tuple(shape))
    if math.prod(shape) > 0:
        T << gb_scalar(value, dtype)
    return T


def union_pattern(tensors, shape):
    """A BOOL Tensor of ``shape`` with an entry wherever one of ``tensors``, broadcast to
    ``shape``, has one.
    """
    pair = binary.pair[lookup_dtype(bool)]
    P = None
    for T in tensors:
        if P is None:
            if T.shape == shape:
                P = T.apply(pair, right=True).new()
                continue
            P = Tensor(lookup_dtype(bool), shape)
        expansion_check(P, T, shape)
        P = P.ewise_add(T, pair, allow_expansion=True).new()
    return P


def aligned(arrays, shape):
    """Tensors of ``shape``, one per array, all with one pattern: the union of the arrays'
    entries, broadcast. Each stores its array's value at every position of the pattern, its
    entry or its fill.
    """
    tensors = [x._T() for x in arrays]
    if len(tensors) == 1 and tensors[0].shape == shape:
        return tensors
    P = union_pattern(tensors, shape)
    out = []
    for x, T in zip(arrays, tensors, strict=True):
        dt = x.dtype
        second = binary.second[gb_dtype(dt)]
        V = P.ewise_union(T, second, gb_scalar(0, dt), gb_scalar(x._fill, dt), allow_expansion=True)
        out.append(V.new())
    return out


def with_fill(x, fill):
    """``x`` with fill value ``fill`` and the same values everywhere; ``x`` itself when
    ``fill`` is its fill.

    Each position ``x`` does not store gets its old fill as an entry, so this costs O(size)
    and raises DensifyError past the limit.
    """
    from ._array import Array

    fill = scalar(fill, x.dtype)
    if same_value(fill, x._fill):
        return x
    check_dense(x.size, "giving an array another fill value")
    T = full_tensor(x.dtype, x.shape, x._fill)
    Tx = x._T()
    if Tx.nvals:
        T(accum=binary.second[gb_dtype(x.dtype)]) << Tx
    return Array._new(T, fill)


# The facts ``fact`` computes. For each: the unary op that tests one stored value (or a number,
# which tests equality with it), the monoid that combines the tests, and the fact for an Array
# that stores nothing.
_FACT_SCANS = {
    "finite": (unary.isfinite, monoid.land, True),
    "nan": (unary.isnan, monoid.lor, False),
    "zero": (0, monoid.lor, False),
    "posinf": (np.inf, monoid.lor, False),
    "neginf": (-np.inf, monoid.lor, False),
}


def fact(x, name):
    """A fact about the stored values of the Array ``x`` (not its fill), cached on ``x``.

    The facts: "finite" (every value is finite), "nan" (some value is NaN), "zero" (some value
    is 0 or -0.0), and "posinf" or "neginf" (some value is inf, or -inf). Integers and bools
    are finite, with no NaN or infinity, without a look. Each other fact needs one parallel
    GraphBLAS pass: an apply to bool, then a reduction that can stop at the first value that
    decides it.
    """
    if name not in _FACT_SCANS:  # pragma: no cover (safety)
        raise KeyError(name)
    return x._fact(name, lambda x: _compute_fact(x, name))


def _compute_fact(x, name):
    facts = x._facts
    if name != "zero" and x.dtype.kind not in "fc":
        return name == "finite"
    if name in {"nan", "posinf", "neginf"} and facts.get("finite"):
        return False
    if name == "finite" and facts.get("nan"):
        return False
    return tensor_fact(x._T(), name)


def tensor_fact(T, name):
    """``fact`` of the stored values of the Tensor ``T``, by one pass, not cached."""
    op, combine, empty = _FACT_SCANS[name]
    if T.nvals == 0:
        return empty
    dt = T.dtype
    # For "finite", a finite sum of the values means that every value is finite (inf and NaN
    # carry through a sum), in one reduction and no copy. A sum that is not finite may be an
    # overflow, or a NaN from overflows of both signs, so then the values are looked at one by
    # one: for an Array that stores an inf that costs about 1.4x the scan alone, once, since
    # the fact is cached.
    if name == "finite" and np.isfinite(T.reduce_scalar(monoid.plus[dt]).new().value):
        return True
    if not callable(op):
        B = T.apply(binary.eq[dt], right=gb_scalar(op, np_dtype(dt))).new()
    else:
        B = T.apply(op[dt]).new()
    return bool(B.reduce_scalar(combine[lookup_dtype(bool)]).new().value)


def note_fact(x, name, value):
    """Record ``fact(x, name)``, which the caller knows from how it made ``x``, without a pass."""
    if name not in _FACT_SCANS:  # pragma: no cover (safety)
        raise KeyError(name)
    if x._facts is None:
        x._facts = {}
    x._facts[name] = value


def keep_facts(src, dst, names=("finite", "nan", "zero")):
    """Give ``dst`` the facts among ``names`` that ``src`` already knows, for a result whose
    stored values keep them (the ``keeps`` of ``_elementwise._unary``).
    """
    if facts := src._facts:
        kept = {k: v for k, v in facts.items() if k in names}
        if kept:
            if dst._facts is None:
                dst._facts = {}
            dst._facts.update(kept)
    return dst


def map_values(func, tensors, dtype):
    """A Tensor with the entries of ``tensors`` (all of one shape and pattern) whose values
    are ``func(*value_arrays)`` in ``dtype``, computed by numpy over the stored values (see
    ``Tensor._map_values``).
    """
    return tensors[0]._map_values(func, tensors[1:], gb_dtype(dtype))


# numpy's largest array size: 2**63 - 1 on 64-bit platforms, but 2**31 - 1 on 32-bit ones such
# as WebAssembly, where an Array may have more positions. Past 2**63 - 1, numpy raises on every
# platform, so these helpers leave it to numpy there.
_MAX_INTP = np.iinfo(np.intp).max


def _numpy_holds(shape):
    size = math.prod(shape)
    return size <= _MAX_INTP or size > 2**63 - 1


def ravel(coords, shape):
    """``np.ravel_multi_index(coords, shape)`` (int64), also past numpy's largest size."""
    if _numpy_holds(shape):
        return np.ravel_multi_index(coords, shape)
    flat = np.zeros(np.broadcast_shapes(*(np.shape(c) for c in coords)), np.int64)
    for c, n in zip(coords, shape, strict=True):
        flat *= n
        flat += c
    return flat


def unravel(flat, shape):
    """``np.unravel_index(flat, shape)`` (int64), also past numpy's largest size."""
    if _numpy_holds(shape):
        return np.unravel_index(flat, shape)
    out = []
    for n in reversed(shape):
        flat, rest = np.divmod(flat, n)
        out.append(rest)
    return tuple(reversed(out))


def slice_length(k, n):
    """``len(range(*k.indices(n)))``, which overflows past ``sys.maxsize`` (2**31 - 1 on 32-bit
    platforms) though an axis may be longer.
    """
    start, stop, step = k.indices(n)
    return max(0, (stop - start + step - (1 if step > 0 else -1)) // step)

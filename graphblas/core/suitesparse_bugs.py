"""Workarounds for bugs in SuiteSparse:GraphBLAS.

``BaseType._update`` calls ``avoid_bugs`` just before the GraphBLAS call that updates an object,
and ``lacks_c_definition`` to ask whether to make that call without the JIT.
``_delete_element`` calls ``prepare_to_remove`` just before the one that removes an element.
``_assign_literal``, a shortcut that skips ``avoid_bugs``, calls ``mask_without_floats``.
Each bug has one function here, and a test in ``test_suitesparse_bugs.py`` that fails without it.
Both backends need them, since both use SuiteSparse:GraphBLAS, but the vanilla backend does not
have the semirings of ``_avoid_dot_product`` or operators with a C definition. 9.3.1 has all of
these bugs but those of ``_apply_mask_to_sparse`` and ``lacks_c_definition``, which came with 9.4.

=====================  =======================================================  ========
Function               What goes wrong without it                               Fixed in
=====================  =======================================================  ========
mask_without_floats    ``w(v.V) << u`` updates w where v is -0.0                not yet
_accum_in_two_steps    ``w(m.S, accum) << v`` crashes if v has every entry and  10.0.5
                       w and m are sparse
_apply_mask_to_sparse  ``(A @ B).new(mask=M.S)`` loses entries if few of its    10.3.1
                       rows have entries, and the JIT is on
_clear_iso_output      ``w[:] = 0; w << u + v`` gives wrong values or crashes;  10.6.0
                       the same for ``w(~m.V)`` if all values of m are false
_without_full_mask     ``C(M.S, accum) << A`` crashes if M has every entry      10.6.0
_is_empty_result       ``A.reduce_rowwise()`` has entries if A has 0 columns;   10.6.0
                       the same for ``A @ B``
_is_empty_result       ``(A @ B).new().reduce_rowwise()`` has entries if B      not yet
                       has none; the same for ``A.kronecker(B)``
_sort_indices          ``C(M.S) << A.apply(op)`` changes A, or ``A(M.S) <<``    not yet
                       is wrong, if A is a new product such as ``B @ B``
_sort_indices          ``semiring.ss.min_firstj(A @ B)`` and others like it    10.0.0
                       are wrong, if A is a new product and B is dense
_copy_output           ``C(M.S, replace=True) << C.ewise_mult(B)`` corrupts C   10.6.0
                       if few of its rows have entries
_turn_mask             ``C(M.S, accum) << A.ewise_mult(B)`` is wrong or        not yet
                       crashes if M is stored by column and C by row
_reads_mask_once       ``w(v.S) << binary.second(v | v)`` is wrong if few       not yet
                       elements of v have entries
_ignores_mask_value    ``w(v.V) << v`` adds an entry to w if v has exactly      not yet
                       one, which is False or 0
_without_old_values    ``v.reduce(allow_empty=False)`` is not 0 if equal        not yet
                       elements of v were set and all were deleted
_avoid_dot_product     ``semiring.ss.min_firsti`` and others that return an     not yet
                       index are wrong if few rows of an operand have entries
_cast_inputs           ``w(plus) << A @ v`` is wrong if A and v have            10.0.0
                       different types and w has every entry
_replace_ignored_udts  ``A.reduce_rowwise(agg.count)`` crashes if A has every   not yet
                       element, all with the same value of a large UDT
_avoid_hash_method     ``w(m.S) << v @ A`` never returns if m is bitmap and a   not yet
                       row of A has more than 256 entries
_fills_output          ``del w[0]; w[:] = 1`` leaves out an entry              10.6.0
_fills_output          ``C[:] = 0; del C[0, 0]`` crashes or never returns, if  10.6.0
                       C is a new product such as ``B @ B``
_avoid_empty_rows      ``A[1, :] << v; A.reduce_rowwise()`` is wrong or         not yet
                       crashes if v is empty, and A is empty after row 0
prepare_to_remove      ``w[1] = 1; del w[1]`` crashes if w[1] was the only     not yet
                       element missing from w
lacks_c_definition     ``w(accum) << v`` raises JitError and w is lost, if all  not yet
                       entries of w are equal and accum has a C definition;
                       ``A.kronecker(A, op)`` raises for such an A and op
=====================  =======================================================  ========

A workaround is skipped in versions that have the fix. Once we support only those, remove it and
its line above. The test can stay.
"""

import math
from contextlib import nullcontext

from suitesparse_graphblas import lib as ss_lib

from .. import backend
from ..dtypes import BOOL
from ..select import valuene
from ..unary import identity
from . import ffi
from .descriptor import lookup as descriptor_lookup
from .expr import _ALL_INDICES
from .ss import version_bug, version_major, version_minor
from .udt_deletes import HAS_BUG, jit_paused

_HAS_WRONG_MASK_KERNEL = (9, 4) <= (version_major, version_minor, version_bug) < (10, 3, 1)
_IS_BEFORE_9_4 = (version_major, version_minor) < (9, 4)
_IS_BEFORE_10_1 = (version_major, version_minor) < (10, 1)
_IS_BEFORE_10_4 = (version_major, version_minor) < (10, 4)
_IS_BEFORE_10_6 = (version_major, version_minor) < (10, 6)
_REDUCTIONS = {"reduce_columnwise", "reduce_rowwise"}
_SUMS = {"inner", "mxm", "mxv", "vxm"} | _REDUCTIONS
_EWISE = {"ewise_add", "ewise_mult", "ewise_union"}


def avoid_bugs(output, expr, mask, accum, replace, opts):
    """Return ``(args, mask, opts)`` for the GraphBLAS call of an update, changed to avoid bugs.

    The update is ``output(mask, accum, replace=replace, **opts) << expr``, and ``args`` starts
    as ``expr.args``. ``args`` is None if the update is already done.
    """
    args = expr.args
    method = expr.method_name
    if mask is not None:
        mask = mask_without_floats(mask)
    if _is_empty_result(method, args):
        _check_types(output, expr)
        output._update(expr.construct_output(), mask, accum, replace, opts=opts)
        return None, None, None
    if (
        _HAS_WRONG_MASK_KERNEL
        and mask is not None
        and output.ndim == 2
        and method != "__setitem__"  # an assign applies the mask in another way
        and _may_mask_hypersparse(output, replace)
    ):
        mask = _turn_mask(output, mask)
        if not _is_hypersparse(mask.parent):
            _apply_mask_to_sparse(output, expr, mask, accum, replace, opts)
            return None, None, None
    if _IS_BEFORE_10_6:
        if mask is not None and accum is not None:
            mask = _without_full_mask(output, expr, mask)
            if _IS_BEFORE_10_1 and _may_accum_full(output, expr, mask, replace):
                _accum_in_two_steps(output, expr, mask, accum, opts)
                return None, None, None
        elif (
            accum is None
            and method in _EWISE
            and not output._is_scalar
            and (mask is None or mask.complement and mask.value)  # GraphBLAS uses other masks
            and _clear_iso_output(output, expr, mask, opts)
        ):
            return args, None, opts
    if method in _SUMS:
        if any(x.dtype._is_udt for x in args) and method not in _REDUCTIONS:
            args = _replace_ignored_udts(output, expr)
        if _IS_BEFORE_10_1 and expr.op.is_positional:
            _sort_indices(args)
        elif _IS_BEFORE_10_1 and accum is not None:
            args = _cast_inputs(output, expr.op, args, mask)
        if expr.op._returns_output_index and (
            _get_method(opts) == "dot" or any(_is_hypersparse(arg) for arg in args)
        ):
            opts = _avoid_dot_product(opts)
    elif method in {"apply", "transpose"}:
        if not (mask is accum is None):
            _sort_indices(args)
    elif method == "ewise_mult":
        if accum is None:
            if (
                _IS_BEFORE_10_6
                and replace
                and (mask.parent is output or any(arg is output for arg in args))
                and _is_hypersparse(output)
            ):
                args, mask = _copy_output(output, args, mask)
        elif mask is not None and output.ndim == 2:
            mask = _turn_mask(output, mask)
    elif method == "__setitem__" and accum is None:
        if _removes_one_element(expr) and _has_no_mask(mask):
            prepare_to_remove(output, *(0 if i is _ALL_INDICES else i.array[0] for i in args[1::2]))
        elif _IS_BEFORE_10_6 and _fills_output(output, expr, mask):
            output.wait()
        elif output.ndim == 2 and _has_no_mask(mask):
            mask = _avoid_empty_rows(output, expr)
    elif method in {"reduce", "reduce_scalar"} and expr._is_cscalar:
        args = _without_old_values(args)
    if (method in _SUMS or method == "outer") and _may_never_return(
        output, method, args, mask, opts
    ):
        opts = _avoid_hash_method(output, expr, mask, accum, replace, opts)
        if opts is None:
            return None, None, None
    if (
        mask is not None
        and (mask.parent is args[0] or mask.parent is args[-1])  # the mask is also an input
        and (
            _reads_mask_once(output, method, args, mask, accum)
            or _ignores_mask_value(method, mask, accum)
        )
    ):
        mask = type(mask)(mask.parent.dup())
    return args, mask, opts


def mask_without_floats(mask):
    """Return ``mask``, or a BOOL copy of it if it is a value mask of real or complex floats.

    SuiteSparse:GraphBLAS looks at the bytes of the values, so -0.0 counts as true. But if it needs
    the mask stored by the other dimension, it makes a copy, where -0.0 is false. One call may do
    both. -0.0 is easy to get: ``-v`` and ``v.apply(unary.conj)`` have it where v is 0.
    """
    dtype = mask.parent.dtype
    if mask.value and dtype.np_type.kind in "fc" and not dtype._is_udt:
        return type(mask)(_cast(mask.parent, BOOL))
    return mask


def prepare_to_remove(x, *indices):
    """Look for an element of ``x``, so that ``GrB_*_removeElement`` is safe to call for it.

    An element that was just set may be pending: not yet stored with the others. If removeElement
    does not find the element, it stores all pending ones, and looks again. If ``x`` has every
    element by then, SuiteSparse:GraphBLAS drops the indices, and the second look reads through a
    null pointer. isStoredElement looks, stores, and looks again in the same way, but correctly.
    """
    # If a call here fails, so will the removal, which reports it
    handle = x.gb_obj[0]
    if _IS_BEFORE_10_4:
        _remove_element(x, handle, indices)
    elif x.ndim == 1:
        ss_lib.GxB_Vector_isStoredElement(handle, *indices)
    else:
        ss_lib.GxB_Matrix_isStoredElement(handle, *indices)


def _remove_element(x, handle, indices):
    """Remove an element of ``x`` by assigning an empty object to it, if ``x`` may be full.

    In versions before 10.4, isStoredElement finishes all deferred work, also that of earlier
    deletes, which makes a loop of deletes slow. This assignment only stores pending elements.

    That is still slow in a loop that also sets elements, so skip it if ``x`` is too small in
    memory to have every element. The index of an element takes at least four bytes, whether it
    is pending or not. The formats without indices, bitmap and full, have no pending elements.
    """
    memory = ffi.new("size_t*")
    if x.ndim == 1:
        ss_lib.GxB_Vector_memoryUsage(memory, handle)
        assign = ss_lib.GrB_Vector_assign
    else:
        ss_lib.GxB_Matrix_memoryUsage(memory, handle)
        assign = ss_lib.GrB_Matrix_assign
    if memory[0] >= 4 * math.prod(x.shape):
        empty = type(x)(x.dtype, *(1 for _ in indices))
        index_args = [arg for i in indices for arg in (ffi.new("GrB_Index*", i), 1)]
        mask = desc = ffi.NULL
        if x.ndim == 2 and 1 in x.shape:  # the element is a whole row; see _avoid_empty_rows
            no_mask = type(x)(bool, *x.shape)
            mask, desc = no_mask.gb_obj[0], ss_lib.GrB_DESC_SC
        # In blocking mode, this removes the entry at once, which needs care for a UDT
        with jit_paused() if HAS_BUG and x.dtype._is_udt else nullcontext():
            assign(handle, mask, ffi.NULL, empty.gb_obj[0], *index_args, desc)


def _removes_one_element(expr):
    """Whether ``expr`` assigns an empty Scalar to one element, which calls removeElement."""
    return (
        expr.cfunc_name.endswith("assign_Scalar")
        and all(count.value == 1 for count in expr.args[2::2])
        and expr.args[0]._is_empty
    )


def _may_mask_hypersparse(output, replace):
    """Whether GraphBLAS may apply a mask to a hypersparse output.

    With ``replace``, it clears a sparse output, and makes it hypersparse.
    """
    if _get_option(output, ss_lib.GxB_SPARSITY_STATUS) in {ss_lib.GxB_BITMAP, ss_lib.GxB_FULL}:
        return False  # nothing is unfinished in these formats, so there is no need to wait
    return replace or _is_hypersparse(output)


def _apply_mask_to_sparse(output, expr, mask, accum, replace, opts):
    """Perform the update with an output that is stored as sparse, not as hypersparse.

    A hypersparse Matrix has a list of the rows that have entries (or columns, if it is stored by
    column). If the output and the result of ``expr`` are hypersparse, SuiteSparse:GraphBLAS makes
    such a list for the masked result too. But a JIT kernel that counts the entries of each row
    takes a row's position in the list for the row, and so uses another row of the mask. Entries
    are then lost, or written past the end of an array. Only a hypersparse mask is safe.

    With ``replace``, the output would become hypersparse again, so use another one then. We do not
    know here whether the result of ``expr`` is hypersparse. Nor do we check whether the JIT is on,
    since its control does not tell which kernels are loaded.

    A sparse output needs memory for every row, but so does a mask that is not hypersparse.
    """
    result = output
    if replace:
        result = type(output)(output.dtype, *output.shape)
        _set_option(result, ss_lib.GxB_FORMAT, _get_option(output, ss_lib.GxB_FORMAT))
    sparsity = _get_option(result, ss_lib.GxB_SPARSITY_CONTROL)
    _set_option(result, ss_lib.GxB_SPARSITY_CONTROL, ss_lib.GxB_SPARSE)
    try:
        if replace and accum is not None:
            result._update(output, mask, None, False, opts={})
        result._update(expr, mask, accum, False, opts=opts)
    finally:
        _set_option(result, ss_lib.GxB_SPARSITY_CONTROL, sparsity)
    if replace:
        output._update(result, None, None, False, opts={})


def _clear_iso_output(output, expr, mask, opts):
    """Clear an iso ``output`` before ``expr``, an element-wise expression, replaces it.

    Return whether this was done. The update then needs no mask.

    SuiteSparse:GraphBLAS stores one value for an iso object, whose entries are all equal.
    For C = A + B (also eWiseMult and eWiseUnion) with full A and B that are not iso, it
    writes every result into the arrays of a C that has every entry, even an iso C, which
    has room for one value. That writes past the end, and each entry of C then reads as the
    first result. A cleared C gets new arrays.

    An output that is also an input must keep its values, and needs no clearing, since
    GraphBLAS does not do this for an iso input. The output keeps its values too if the call will
    raise: for a wrong shape or type, an empty default of an eWiseUnion, or an invalid option.
    """
    handle = output.gb_obj[0]
    if (
        _is_iso(output)
        and output.shape == expr.shape
        and all(x._carg != handle and not (x.ndim == 0 and x._is_empty) for x in expr.args)
        and _has_no_mask(mask)
    ):
        if opts:
            descriptor_lookup(**opts)  # raises for an invalid option
        _check_types(output, expr)
        output.clear()
        return True
    return False


def _has_no_mask(mask):
    """Whether SuiteSparse:GraphBLAS uses no mask if it is given ``mask``, which may be None.

    It ignores ``~m.V`` if ``m`` is iso and its value is false, since such a mask selects every
    element. The update then has the same bugs as one without a mask. GraphBLAS does not even check
    the shape of such a mask, but it raises for a UDT.
    """
    if mask is None:
        return True
    parent = mask.parent
    if not (mask.complement and mask.value) or parent.dtype._is_udt:
        return False
    parent.wait()  # its value cannot be read while another thread does this
    if not _is_iso(parent):
        return False
    reduce = ss_lib.GrB_Vector_reduce_BOOL if parent.ndim == 1 else ss_lib.GrB_Matrix_reduce_BOOL
    has_true = ffi.new("bool*", True)  # it stays true if this fails, and so will the call
    reduce(has_true, ffi.NULL, ss_lib.GrB_LOR_MONOID_BOOL, parent.gb_obj[0], ffi.NULL)
    return not has_true[0]


def _is_iso(x):
    """Whether ``x`` stores one value for all its entries. It may do so if it has none."""
    # The vanilla backend needs this too, but its ``lib`` leaves out GxB functions
    get_iso = ss_lib.GxB_Vector_iso if x.ndim == 1 else ss_lib.GxB_Matrix_iso
    is_iso = ffi.new("bool*")
    get_iso(is_iso, _get_matrix(x).gb_obj[0])  # if this fails, so will the call, which reports it
    return is_iso[0]


def lacks_c_definition(output, accum, expr=None):
    """Whether a JIT kernel for ``output(accum) << expr`` would lack a C definition it needs.

    If all entries of the output are equal before and after the update, or if those of a Kronecker
    product are, SuiteSparse:GraphBLAS stores only one value (the object is iso). The kernel then
    does not use the operator, so GraphBLAS leaves out its definition. But a function that checks
    the kernel still needs the definition. So the kernel does not compile, the call raises JitError,
    and the JIT compiles nothing from then on. An accumulate also leaves the output invalid.

    Only operators with a C definition have this bug: those on UDTs, and those that were registered
    with ``binary.ss.register_new``. We do not know here whether the output will stay iso.
    """
    if _IS_BEFORE_9_4:
        return False
    if accum is not None and accum.jit_c_name is not None and output.ndim > 0 and _is_iso(output):
        return True
    return (
        expr is not None
        and expr.method_name == "kronecker"
        and expr.op.jit_c_name is not None
        and all(map(_is_iso, expr.args))
    )


def _check_types(output, expr):
    """Let GraphBLAS raise if the types of the operands do not fit the operator of ``expr``.

    Call this before a workaround that skips the GraphBLAS call or changes the output before it.
    Built-in types cast to each other, so only a UDT may not fit. Whether it does depends on the
    operator, which may ignore an operand. So ask GraphBLAS, with objects that have no entries.
    """
    dtypes = [x.dtype for x in expr.args] + [expr.op.type, expr.op._type2]
    if not any(dtype is not None and dtype._is_udt for dtype in dtypes):
        return
    from .base import call

    output, *args = (
        x if x.ndim == 0 else type(x)(x.dtype, *x.shape)
        for x in map(_get_matrix, [output, *expr.args])
    )
    if output.ndim == 0:  # the result of an inner product
        output = type(output)(output.dtype)._as_vector()
    desc = descriptor_lookup(transpose_first=expr.at, transpose_second=expr.bt)
    call(expr.cfunc_name, [output, None, None, expr.op, *args, desc])


def _without_full_mask(output, expr, mask):
    """Return a mask equivalent to ``mask`` that is not full, or None if no mask is needed.

    ``C(M, accum) << A`` reads through a null pointer when M stores a value at every position
    and A is sparse. A structural M then selects every position, which is no mask, and a value M
    selects the same positions as the structure of its true values.

    A mask of the wrong shape is kept, so that GraphBLAS raises.
    """
    if mask.complement or not _is_full(mask.parent):
        return mask
    if mask.parent.shape != _get_mask_shape(output, expr):
        return mask
    if mask.value:
        if mask.parent.dtype._is_udt:
            return mask  # GraphBLAS raises for it
        mask = valuene(mask.parent).new().S  # faster than mask.new() for a full mask
        if not _is_full(mask.parent):
            return mask
    return None


def _get_mask_shape(output, expr):
    """Return the shape that a mask must have, or None for a scalar assigned as ``C[I, J](M) << 1``.

    This is not known here for the scalar, but then ``_without_full_mask`` is not needed.
    """
    if expr.method_name == "__setitem__":
        name = expr.cfunc_name
        if "subassign" in name:  # the mask is for C[I, J], which has the shape of the value
            return getattr(expr.args[0], "shape", None)
        if name == "GrB_Row_assign":
            return output.shape[1:]
        if name == "GrB_Col_assign":
            return output.shape[:1]
    return output.shape


def _is_full(x):
    return x._nvals == math.prod(x.shape)


def _may_accum_full(output, expr, mask, replace):
    """Whether the update may accumulate a full object under a mask that is not complemented.

    ``C(M, accum) << A`` reads through a null pointer when A stores a value at every position and
    C is sparse. The result of an expression, such as A.T, can also be full, which is not known
    here. But SuiteSparse:GraphBLAS uses the method with the bug for a result only if the output
    has at least as many entries. For a full result, that is an output with every entry.

    With ``replace``, it uses that method only for an output that has no entries to remove.
    """
    if mask is None or mask.complement or replace and output._nvals > 0:
        return False
    value = expr.args[0] if expr.method_name == "__setitem__" else None
    return getattr(value, "ndim", 0) > 0 and _is_full(value) or _is_full(output)


def _accum_in_two_steps(output, expr, mask, accum, opts):
    """Perform ``output(mask, accum) << expr``: apply the mask first, and then accumulate."""
    masked = type(output)(expr.dtype, *output.shape)
    masked._update(expr, mask, None, False, opts=opts)
    output._update(masked, None, accum, False, opts=opts)


def _is_empty_result(method, args):
    """Whether there is nothing to combine in a product or reduction, so it gives no entries.

    With a dimension of size 0, SuiteSparse:GraphBLAS returns entries if the operands are iso, and
    raises DimensionMismatch for some accumulates into a dense output.

    If a hypersparse Matrix is multiplied with one that has no entries, the product can still list
    the rows or columns of the first. A later sum over it, such as ``reduce_rowwise`` or ``mxv``,
    then gives a 0 for each of them.

    If the shapes of the operands do not fit, GraphBLAS must raise.
    """
    if method in {"kronecker", "mxm"}:
        is_empty = any(x._nvals == 0 for x in args)
    else:
        is_empty = _IS_BEFORE_10_6 and method in _SUMS and 0 in args[0].shape
    if not is_empty or method == "kronecker" or method in _REDUCTIONS:
        return is_empty
    return args[0].shape[-1] == args[1].shape[0]


def _sort_indices(args):
    """Sort the indices of the inputs. Products and some imports leave them unsorted.

    For a masked or accumulated apply or transpose, SuiteSparse:GraphBLAS shares the indices of
    the input with the result, and then sorts them for the mask or accumulator. Values of the
    input then belong to the wrong indices. Or the update fails with GxB_OUTPUT_IS_READONLY.

    For the smallest or largest index that a product combines, as with ``min_firstj``, it takes
    the first or last one of each row, which is right only if they are sorted.
    """
    for arg in args:
        if getattr(arg, "ndim", 0) > 0:  # a C scalar of a UDT has no ndim
            arg.wait()


def _replace_ignored_udts(output, expr):
    """Return the inputs of a product without UDTs that its operator ignores, as ``plus_pair`` does.

    If both inputs have every entry and are iso-valued, SuiteSparse:GraphBLAS multiplies only once.
    It first casts both values to the types of the operator, and copies all bytes of a UDT into the
    space for one built-in value. This crashes, or gives wrong results, also in version 10.5.3.
    """
    args, op = expr.args, expr.op
    dtypes = (op.type, op.type if op._type2 is None else op._type2)
    is_ignored = [
        x.dtype._is_udt and x.dtype != dtype for x, dtype in zip(args, dtypes, strict=True)
    ]
    if not any(is_ignored) or not all(map(_is_full, args)):
        return args
    _check_types(output, expr)  # raises if the operator does not ignore it
    return [_get_ones(x) if ignored else x for x, ignored in zip(args, is_ignored, strict=True)]


def _get_ones(x):
    """Return a full object with the shape of ``x``, whose values are all True."""
    parent = _get_matrix(x)
    ones = type(parent)(bool, *parent.shape)
    ones[...] = True
    return ones if parent is x else ones.T


def _cast_inputs(output, op, args, mask):
    """Cast the inputs of a product or reduction to the types of its operator.

    If ``C(accum) << A @ B`` uses the same operator to accumulate as to add, and C has every
    entry, SuiteSparse:GraphBLAS adds to C in place. That method reads the values of A and B as if
    they had the types of the operator. For example, it reads the integer 10 as the float 4.9e-323.

    A UDT cannot be cast. If it is not the type of the operator, then its values are not used, as in
    ``plus_pair``.
    """
    dtypes = (op.type, op.type if op._type2 is None else op._type2)
    casts = [
        x.dtype != dtype and not x.dtype._is_udt for x, dtype in zip(args, dtypes, strict=False)
    ]
    if not any(casts) or not _is_full(output) or not _has_no_mask(mask):
        return args
    return [
        _cast(x, dtype) if cast else x for x, dtype, cast in zip(args, dtypes, casts, strict=False)
    ]


def _cast(x, dtype):
    """Return a copy of ``x`` with another type, stored by row if ``x`` is, or by column."""
    from .base import call

    parent = _get_matrix(x)
    copy = type(parent)(dtype, *parent.shape)
    if x.ndim == 2:
        parent.wait()  # its format cannot be read while another thread does this
        _set_option(copy, ss_lib.GxB_FORMAT, _get_option(parent, ss_lib.GxB_FORMAT))
    # Faster for a small object than ``copy[...] = parent``
    cfunc_name = "GrB_Vector_apply" if x.ndim == 1 else "GrB_Matrix_apply"
    call(cfunc_name, [copy, None, None, identity[dtype], parent, None])
    return copy if parent is x else copy.T


def _copy_output(output, args, mask):
    """Replace ``output`` with a copy of it in the inputs and mask of an element-wise multiply.

    For ``C(M, replace=True) << C.ewise_mult(B)``, SuiteSparse:GraphBLAS frees C and then copies
    its list of non-empty rows from A, B or M. If that is C's own list, C is left invalid.
    """
    copy = output.dup()
    args = [copy if arg is output else arg for arg in args]
    if mask.parent is output:
        mask = type(mask)(copy)
    return args, mask


def _turn_mask(output, mask):
    """Return ``mask`` stored by row if ``output`` is, or by column if ``output`` is.

    For ``C(M, accum) << A.ewise_mult(B)``, SuiteSparse:GraphBLAS makes such a copy of M itself.
    The product may take over the copy's list of non-empty rows, and GraphBLAS then frees the
    product before it applies the mask.
    """
    mask.parent.wait()  # its format cannot be read while another thread does this
    orientation = _get_option(output, ss_lib.GxB_FORMAT)
    if _get_option(mask.parent, ss_lib.GxB_FORMAT) == orientation:
        return mask
    copy = mask.parent.dup()
    _set_option(copy, ss_lib.GxB_FORMAT, orientation)
    return type(mask)(copy)


def _reads_mask_once(output, method, args, mask, accum):
    """Whether an element-wise add may have the same object as its mask and as both operands.

    SuiteSparse:GraphBLAS then reads each value once, and gives it to the operator as both inputs.
    This goes wrong for ``second``, since it does not read the first input of ``second``, and for an
    operator of two types. A copy as the mask avoids it.

    An accumulator does an element-wise add of the output and the result of the expression. That
    result can be the output again, if ``apply`` or ``select`` returns its input unchanged.

    Call this only if the mask is also an input.
    """
    if method in {"ewise_add", "ewise_union"}:
        # The arguments are x and y, or x, left_default, y and right_default
        return args[0] is args[len(args) // 2]
    return accum is not None and method in {"apply", "select"} and mask.parent is output


def _ignores_mask_value(method, mask, accum):
    """Whether the update may copy the only entry of an object under its own value mask.

    SuiteSparse:GraphBLAS may treat an object with one entry as iso, and then as a structural mask,
    although it has not looked at the value. For a bitmap output that is empty, or whose entries
    all have that value, ``w(v.V) << v`` then copies the entry even if it is False or 0. Versions
    before 9.4 instead lose an entry that is True. A copy as the mask avoids both.

    Call this only if the mask is also an input.
    """
    return (
        mask.value
        and accum is None
        and method in {"__setitem__", "apply", "select"}
        and mask.parent._nvals == 1
    )


def _without_old_values(args):
    """Return the input of a reduction to a C scalar, or a new object if it has no entries.

    If all entries of a bitmap object had the same value and were deleted, SuiteSparse:GraphBLAS
    returns that value instead of the identity of the monoid. A result that can be empty, which is
    a GrB_Scalar, does not have the bug.
    """
    x = _get_matrix(args[0])
    return args if x._nvals else [type(x)(x.dtype, *x.shape)]


def _fills_output(output, expr, mask):
    """Whether ``expr`` assigns a scalar to every element of ``output``.

    If the output has deletions that are not finished, SuiteSparse:GraphBLAS subtracts them from
    the number of entries of the result. If the output is a new product, its indices may not be
    sorted yet, and SuiteSparse:GraphBLAS still tries to sort them when the result is updated,
    although a full object has none, and crashes. Waiting before the assign avoids both.

    A smaller assign does not have these bugs, and must not wait, since a loop of them is much
    faster when their work is finished once.

    A complemented value mask may select every element: it does if all its values are false.
    """
    return (
        "assign_" in expr.cfunc_name  # as in GxB_Vector_subassign_INT64, for a scalar
        and (mask is None or mask.complement and mask.value)
        and all(
            # A slice does not have the bugs. Its count is GxB_BACKWARDS or more
            index is _ALL_INDICES or size <= count.value < ss_lib.GxB_BACKWARDS
            for index, count, size in zip(
                expr.args[1::2], expr.args[2::2], output.shape, strict=True
            )
        )
    )


def _avoid_empty_rows(output, expr):
    """Return a mask that selects everything if ``expr`` may append rows without entries.

    A hypersparse Matrix has a list of the rows that have entries (or columns, if it is stored by
    column). For an assign to the rows right after the last one in the list, SuiteSparse:GraphBLAS
    appends all of them to the list, also those without entries. A later sum over such a row, as in
    ``reduce_rowwise`` or ``mxv``, uses entries of the next row, or reads past the end of an array.

    If there is a mask, it uses another method, which is right. That is slower for rows that have
    entries, so return None for them. The complement of an empty mask selects everything, and needs
    no memory for the rows, of which a hypersparse Matrix may have very many.

    A value that is wider than the output has repeated indices, as in ``C[0, [0, 0, 1]] << v``. Only
    the last of them counts, so a row of the output may be empty even if that of the value is not.
    """
    value = expr.args[0]
    ndim = getattr(value, "ndim", 0)  # a C scalar of a UDT has no ndim
    if ndim == 1:
        # This is quick, so check it first
        if value._nvals > 0 and value.shape <= _get_mask_shape(output, expr):
            return None
    elif ndim == 0 and not (expr.cfunc_name.endswith("assign_Scalar") and value._is_empty):
        return None
    if _get_option(output, ss_lib.GxB_SPARSITY_STATUS) in {ss_lib.GxB_BITMAP, ss_lib.GxB_FULL}:
        return None  # these formats have no list; the call may still change the others
    if ndim != 1:
        is_by_row = _get_option(output, ss_lib.GxB_FORMAT) == ss_lib.GxB_BY_ROW
        if expr.args[1 if is_by_row else 3] is _ALL_INDICES:
            return None  # there is nothing to append to
        if ndim == 2:
            if expr.at and not value._is_transposed:
                value = value.T  # for ``C(~M.V)[i, :] << v``, the value is v as a column
            width, output_width = (x.shape[1 if is_by_row else 0] for x in (value, output))
            if width < output_width:
                return None  # only whole rows are appended
            if width == output_width and not _has_empty_rows(value, is_by_row):
                return None
    return ~type(value if ndim == 1 else output)(bool, *_get_mask_shape(output, expr)).S


def _has_empty_rows(x, is_by_row):
    """Whether ``x`` has a row without entries, or a column if not ``is_by_row``."""
    from .vector import Vector

    size, width = x.shape if is_by_row else x.shape[::-1]
    nvals = x._nvals
    if nvals < size:
        return True
    if nvals > (size - 1) * width:
        return False  # there are too many entries for fewer rows
    # Multiply by a full Vector, which gives an entry for each row that has one. Call GraphBLAS
    # directly, since this is done for each assign in a loop. If a call fails, we return True.
    result = Vector(bool, size)
    ones = Vector(bool, width)
    handle = ones.gb_obj[0]
    null = ffi.NULL
    ss_lib.GrB_Vector_assign_BOOL(handle, null, null, True, ss_lib.GrB_ALL, width, null)
    desc = ss_lib.GrB_DESC_T0 if is_by_row == x._is_transposed else null
    ss_lib.GrB_mxv(
        result.gb_obj[0],
        null,
        null,
        ss_lib.GxB_ANY_PAIR_BOOL,
        _get_matrix(x).gb_obj[0],
        handle,
        desc,
    )
    return result._nvals < size


def _avoid_dot_product(opts):
    """Ask for the saxpy method, whatever ``axb_method`` the caller gave.

    A dot product with a hypersparse operand gives the index's position among the non-empty rows
    or columns instead of the index. The other methods are kinds of saxpy, and they are right.

    If the caller asks for a dot product, SuiteSparse:GraphBLAS may first transpose an operand that
    is not hypersparse, and the copy can be.
    """
    return _set_method(opts, "saxpy")


def _may_never_return(output, method, args, mask, opts):
    """Whether SuiteSparse:GraphBLAS may look forever for a free slot in a full hash table.

    It makes the hash table for a row of ``C(M) << A @ B`` as large as the work for the row needs.
    If M is bitmap, or a value mask that has every entry, it counts no work for a row of B that
    has more than 256 entries, but not all. The table is then too small for the results. This is
    the same by column, and a Vector or a reduction is a product too.

    We do not look for such a row, which would take too long, but only whether there can be one.

    What counts is the format during the product. If GraphBLAS needs a mask or operand stored by
    the other dimension, it makes a copy, and chooses its format anew: bitmap if the density is
    above ``bitmap_switch``, and not bitmap if it is at most half of that. The original may have
    another format, if it was imported or if entries were deleted from it one by one.
    """
    if mask is None or mask.complement or max(output.shape) <= 257:
        return False
    nvals = [x._nvals for x in args]
    if max(nvals) <= 256:
        return False  # no row can have more; this is quick, so check it first
    is_dense_mask = _is_dense(mask.parent) or _is_denser_than_switch(mask.parent, 1)
    if not (mask.value if _is_full(mask.parent) else is_dense_mask):
        return False
    if method not in _REDUCTIONS and _get_method(opts) in {"dot", "gustavson"}:
        return False  # these have no hash table
    sparse = [
        nval
        for nval, x in zip(nvals, args, strict=True)
        if not (_is_dense(x) and _is_denser_than_switch(x, 0.5))
    ]
    if not sparse or max(sparse) <= 256:
        return False
    # A reduction is a product with a full Vector. If an operand and the mask are dense, so is the
    # result, which needs no hash table, unless the other operand has very few entries.
    has_dense_result = len(sparse) == 1 and _is_dense(mask.parent)
    return not has_dense_result or sparse[0] < max(output.shape) / 20


def _avoid_hash_method(output, expr, mask, accum, replace, opts):
    """Return ``opts`` that ask for a method without a hash table, or None if the update is done.

    Gustavson's method uses memory for every element of a row of the output, which is slow if
    there is little to multiply. It is then faster to apply the mask after the product. A
    reduction needs this too, since it ignores ``axb_method``.
    """
    if expr.method_name not in _REDUCTIONS and backend == "suitesparse":
        method = _choose_method(output, expr)
        if method is not None:
            return _set_method(opts, method)
    result = expr.construct_output()
    result._update(expr, None, None, False, opts=opts)
    output._update(result, mask, accum, replace, opts=opts)
    return None


def _choose_method(output, expr):
    """Return the ``axb_method`` for a masked product, or None if there is little to multiply."""
    from .. import agg

    x, y = expr.args
    # Measured. Gustavson's method pays off sooner for a Vector, which is a single row
    much = math.prod(output.shape) / (20 if output.ndim == 1 else 4)
    if expr.method_name in {"mxv", "vxm"} and not expr.op._returns_output_index:
        # If a Matrix is stored by the dimension of the output, only a dot product can skip the
        # rows that the mask leaves out. The other methods transpose the Matrix first.
        is_first = expr.method_name == "mxv"
        matrix = x if is_first else y
        is_by_row = _get_option(_get_matrix(matrix), ss_lib.GxB_FORMAT) == ss_lib.GxB_BY_ROW
        if (is_by_row != matrix._is_transposed) == is_first and matrix._nvals > much:
            return "dot"
    inner_size = 1 if expr.method_name == "outer" else x.shape[-1]
    work = x._nvals * y._nvals / inner_size  # if the entries are spread evenly
    if expr.method_name == "mxm" and math.prod(output.shape) > 1_000_000:
        # Count, since a graph with a few large hubs may give a huge result without the mask
        x_counts = x.reduce_columnwise(agg.count).new()
        y_counts = y.reduce_rowwise(agg.count).new()
        work = (x_counts @ y_counts).new().value or 0
    return "gustavson" if work > much else None


def _get_method(opts):
    return next((str(val).lower() for key, val in opts.items() if key.lower() == "axb_method"), "")


def _set_method(opts, method):
    if opts:
        descriptor_lookup(**opts)  # raises for an invalid option
    opts = {key: val for key, val in opts.items() if key.lower() != "axb_method"}
    opts["axb_method"] = method
    return opts


def _is_hypersparse(x):
    return x.ndim == 2 and _get_sparsity(x) == ss_lib.GxB_HYPERSPARSE


def _is_dense(x):
    return _get_sparsity(x) in {ss_lib.GxB_BITMAP, ss_lib.GxB_FULL}


def _is_denser_than_switch(x, factor):
    x = _get_matrix(x)
    if x.ndim == 1:
        return factor < 1  # GraphBLAS does not turn a Vector
    switch = ffi.new("double*")
    ss_lib.GxB_Matrix_Option_get_FP64(x.gb_obj[0], ss_lib.GxB_BITMAP_SWITCH, switch)
    return x._nvals > factor * switch[0] * math.prod(x.shape)


def _get_matrix(x):
    return x._matrix if x.ndim == 2 and x._is_transposed else x


def _get_sparsity(x):
    x = _get_matrix(x)
    x.wait()  # GraphBLAS does this first, and it may change the format
    return _get_option(x, ss_lib.GxB_SPARSITY_STATUS)


def _get_option(x, option):
    # The vanilla backend has no ``ss.config``
    get = ss_lib.GxB_Vector_Option_get_INT32 if x.ndim == 1 else ss_lib.GxB_Matrix_Option_get_INT32
    value = ffi.new("int32_t*")
    get(x.gb_obj[0], option, value)
    return value[0]


def _set_option(matrix, option, value):
    ss_lib.GxB_Matrix_Option_set_INT32(matrix.gb_obj[0], option, value)

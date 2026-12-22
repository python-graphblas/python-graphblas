"""``graphblas.einsum``: sums of products of Tensors, with any semiring."""

from .. import semiring
from ..exceptions import DimensionMismatch
from . import tensor_layout as tl
from .operator import get_typed_op
from .tensor import TensorExpression, _as_tensor, _check_not_positional


def _parse(subscripts, operands):
    """``(terms, output, sizes)``: the letters of each operand and of the result, and
    ``{letter: size}``.
    """
    if not isinstance(subscripts, str):
        raise TypeError(f"einsum needs subscripts such as 'ij,jk->ik'; got {type(subscripts)}")
    inputs, arrow, output = subscripts.replace(" ", "").partition("->")
    terms = inputs.split(",")
    if "." in subscripts:
        raise NotImplementedError("einsum does not support '...'; name each axis with a letter")
    if len(terms) != len(operands):
        raise ValueError(f"einsum: {subscripts!r} is not for {len(operands)} operands")
    if len(terms) > 2:
        raise NotImplementedError("einsum takes one or two operands; call it once for each pair")
    sizes = {}
    for term, T in zip(terms, operands, strict=True):
        if len(term) != T.ndim or (term and not term.isalpha()):
            raise ValueError(f"einsum: {term!r} does not name the axes of an operand {T.shape}")
        if len(set(term)) != len(term):
            raise NotImplementedError(f"einsum does not support a repeated letter in {term!r}")
        for letter, n in zip(term, T.shape, strict=True):
            if sizes.setdefault(letter, n) != n:
                raise DimensionMismatch(f"einsum: {letter!r} has sizes {sizes[letter]} and {n}")
    if not arrow:  # as in numpy, the letters that appear once, sorted
        output = "".join(sorted(x for x in sizes if inputs.count(x) == 1))
    if len(set(output)) != len(output) or not sizes.keys() >= set(output):
        raise ValueError(f"einsum: bad output {output!r} in {subscripts!r}")
    return terms, output, sizes


def _can_sum_first(op):
    """Whether to sum an index of only one operand before the product, which has less to do then.

    This needs ``a*b + a*c == a*(b + c)``. It holds for these semirings, except that floats may
    round differently, and that infinities and NaN may give another result.
    """
    if op.parent in {semiring.min_plus, semiring.max_plus}:
        return op.type.np_type.kind == "f"  # the sum of two integers can wrap around
    return op.parent in {semiring.plus_times, semiring.lor_land}


def einsum(subscripts, *operands, op=semiring.plus_times):
    """Sum products of the entries of one or two Tensors, as ``numpy.einsum`` does.

    EXPERIMENTAL: it may change at any time.

    Each letter in ``subscripts`` names an axis. The multiply of the semiring ``op`` combines
    two entries that have the same index along every shared axis. The monoid of ``op`` sums
    the products along each axis that is not in the output. There is an entry in the result
    where there is at least one product. With one operand, nothing is multiplied, and only the
    monoid is used.

    Parameters
    ----------
    subscripts : str
        The letters for each operand and for the result, such as ``"ijk,kl->ijl"``.
    *operands : Tensor, Matrix, Vector or np.ndarray
        One or two operands. Every element of an array is an entry, also a 0. ``einsum`` copies
        an operand that is not a Tensor, so the result does not show later changes to it.
    op : Semiring, default semiring.plus_times

    Returns
    -------
    TensorExpression

    Examples
    --------
    .. code-block:: python

        gb.einsum("ijk,kl->ijl", T, A).new()  # multiply the last axis by a Matrix
        gb.einsum("bij,bjk->bik", S, T).new()  # one Matrix product for each b
        gb.einsum("ij,jk->ik", A, B, op=semiring.min_plus).new()
    """
    operands = [_as_tensor(x, "einsum") for x in operands]
    terms, output, sizes = _parse(subscripts, operands)
    op = get_typed_op(op, operands[0].dtype, operands[-1].dtype, kind="semiring")
    if op.opclass != "Semiring":
        raise TypeError(f"einsum needs a Semiring; got {op}")
    _check_not_positional(op)
    if len(operands) == 1 and op.return_type != operands[0].dtype:
        raise TypeError(
            f"einsum with one operand does not multiply, and {op} would change its values to "
            f"{op.return_type}; use a semiring that returns {operands[0].dtype}"
        )
    # Number the letters, so that the layouts of the operands can name the same axes
    number = {letter: i for i, letter in enumerate(sizes)}
    shape = tuple(sizes.values())
    kept = [number[x] for x in output]
    # Nothing is multiplied with one operand, so it can always be summed first
    sum_first = len(operands) == 1 or _can_sum_first(op)

    def compute(opts):
        stored = []
        for T, term in zip(operands, terms, strict=True):
            axes = [number[x] for x in term]
            layout = tl.Layout(*(tuple(axes[a] for a in group) for group in T._layout))
            M = T._M
            lone = {number[x] for x in term if x not in output and "".join(terms).count(x) == 1}
            if lone and sum_first:
                M, layout = tl.reduce(M, shape, layout, lone, op.monoid, opts)
            stored += [M, layout]
        if len(operands) == 1:
            M, layout = stored
        else:
            M, layout = tl.contract(*stored, shape, set(kept), op)
        summed = {*layout.rows, *layout.cols} - set(kept)
        if summed:
            M, layout = tl.reduce(M.new(**opts), shape, layout, summed, op.monoid, opts)
        return M, tl.renumber(layout, kept)

    names = ", ".join(f"{{{i}.name}}" for i in range(len(operands)))
    return TensorExpression(
        "einsum", compute, operands, dtype=op.return_type,
        shape=tuple(sizes[x] for x in output), op=op,
        expr_repr=f"einsum({subscripts!r}, {names}, op={{op}})",
    )  # fmt: skip

import warnings

from .. import backend
from ..core.matrix import Matrix
from ._scipy import to_scipy_sparse


def mmread(source, engine="auto", *, dup_op=None, name=None, **kwargs):
    """Create a GraphBLAS Matrix from the contents of a Matrix Market file.

    This uses `scipy.io.mmread
    <https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.mmread.html>`_
    or `fast_matrix_market.mmread
    <https://github.com/alugowski/fast_matrix_market/tree/main/python>`_.

    By default, ``fast_matrix_market`` will be used if available, because it
    is faster. Additional keyword arguments in ``**kwargs`` will be passed
    to the engine's ``mmread``. For example, ``parallelism=8`` will set the
    number of threads to use to 8 when using ``fast_matrix_market``.

    .. deprecated:: 2026.11.0
        The ``"fmm"`` and ``"fast_matrix_market"`` engines are deprecated, as is
        ``"auto"`` choosing ``fast_matrix_market`` when it is installed, because
        ``fast_matrix_market`` is no longer maintained. Use ``engine="scipy"`` instead.
        Will be removed in version 2027.7.0 or later.

    Parameters
    ----------
    source : str or file
        Filename (.mtx or .mtx.gz) or file-like object
    engine : {"auto", "scipy", "fmm", "fast_matrix_market"}, default "auto"
        How to read the matrix market file. "scipy" uses ``scipy.io.mmread``,
        "fmm" and "fast_matrix_market" uses ``fast_matrix_market.mmread``,
        and "auto" will use "fast_matrix_market" if available.
    dup_op : BinaryOp, optional
        Aggregation function for duplicate coordinates (if found)
    name : str, optional
        Name of resulting Matrix

    Returns
    -------
    :class:`~graphblas.Matrix`

    """
    try:
        # scipy is currently needed for *all* engines
        from scipy.io import mmread
    except ImportError:  # pragma: no cover (import)
        raise ImportError("scipy is required to read Matrix Market files") from None
    engine = engine.lower()
    using_scipy = True
    if engine in {"fmm", "fast_matrix_market"}:
        warnings.warn(
            'The "fmm" and "fast_matrix_market" engines are deprecated and will be removed '
            "in version 2027.7.0 or later: fast_matrix_market is no longer maintained. "
            'Use engine="scipy" instead.',
            DeprecationWarning,
            stacklevel=2,
        )
    if engine in {"auto", "fmm", "fast_matrix_market"}:
        try:
            from fast_matrix_market import mmread  # noqa: F811

            if engine == "auto":
                warnings.warn(
                    "fast_matrix_market is installed but is no longer maintained, so "
                    'engine="auto" will stop using it in version 2027.7.0 or later. '
                    'Uninstall it or use engine="scipy" to silence this warning.',
                    DeprecationWarning,
                    stacklevel=2,
                )
        except ImportError:  # pragma: no cover (import)
            if engine != "auto":
                raise ImportError(
                    "fast_matrix_market is required to read Matrix Market files "
                    f'using the "{engine}" engine'
                ) from None
        else:
            using_scipy = False
    elif engine != "scipy":
        raise ValueError(
            f'Bad engine value: {engine!r}. Must be "auto", "scipy", "fmm", or "fast_matrix_market"'
        )
    if using_scipy and "spmatrix" not in kwargs:
        # scipy's `mmread` still returns a sparse matrix by default, but 1.18
        # deprecated that default and 1.20 flips it to a sparse array. We only
        # read `.shape`, `.row`, `.col`, and `.data` below, which both types
        # provide, so ask for the future default and skip the warning.
        # MAINT: 2026-07-31 once we require scipy >= 1.20 this whole block goes
        # away, since False becomes the default.
        # Older scipy has no such argument; check rather than pin a version.
        import inspect

        if "spmatrix" in inspect.signature(mmread).parameters:
            kwargs["spmatrix"] = False
    array = mmread(source, **kwargs)
    if getattr(array, "format", None) == "coo":
        nrows, ncols = array.shape
        return Matrix.from_coo(
            array.row, array.col, array.data, nrows=nrows, ncols=ncols, dup_op=dup_op, name=name
        )
    return Matrix.from_dense(array, name=name)


def mmwrite(
    target,
    matrix,
    engine="auto",
    *,
    comment="",
    field=None,
    precision=None,
    symmetry=None,
    **kwargs,
):
    """Write a Matrix Market file from the contents of a GraphBLAS Matrix.

    This uses `scipy.io.mmwrite
    <https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.mmwrite.html>`_.

    .. deprecated:: 2026.11.0
        The ``"fmm"`` and ``"fast_matrix_market"`` engines are deprecated, as is
        ``"auto"`` choosing ``fast_matrix_market`` when it is installed, because
        ``fast_matrix_market`` is no longer maintained. Use ``engine="scipy"`` instead.
        Will be removed in version 2027.7.0 or later.

    Parameters
    ----------
    target : str or file target
        Filename (.mtx) or file-like object opened for writing
    matrix : Matrix
        Matrix to be written
    engine : {"auto", "scipy", "fmm", "fast_matrix_market"}, default "auto"
        How to read the matrix market file. "scipy" uses ``scipy.io.mmwrite``,
        "fmm" and "fast_matrix_market" uses ``fast_matrix_market.mmwrite``,
        and "auto" will use "fast_matrix_market" if available.
    comment : str, optional
        Comments to be prepended to the Matrix Market file
    field : str
        {"real", "complex", "pattern", "integer"}
    precision : int, optional
        Number of digits to write for real or complex values
    symmetry : str, optional
        {"general", "symmetric", "skew-symmetric", "hermetian"}

    """
    try:
        # scipy is currently needed for *all* engines
        from scipy.io import mmwrite
    except ImportError:  # pragma: no cover (import)
        raise ImportError("scipy is required to write Matrix Market files") from None
    engine = engine.lower()
    if engine in {"fmm", "fast_matrix_market"}:
        warnings.warn(
            'The "fmm" and "fast_matrix_market" engines are deprecated and will be removed '
            "in version 2027.7.0 or later: fast_matrix_market is no longer maintained. "
            'Use engine="scipy" instead.',
            DeprecationWarning,
            stacklevel=2,
        )
    if engine in {"auto", "fmm", "fast_matrix_market"}:
        try:
            from fast_matrix_market import mmwrite  # noqa: F811

            if engine == "auto":
                warnings.warn(
                    "fast_matrix_market is installed but is no longer maintained, so "
                    'engine="auto" will stop using it in version 2027.7.0 or later. '
                    'Uninstall it or use engine="scipy" to silence this warning.',
                    DeprecationWarning,
                    stacklevel=2,
                )
        except ImportError:  # pragma: no cover (import)
            if engine != "auto":
                raise ImportError(
                    "fast_matrix_market is required to write Matrix Market files "
                    f'using the "{engine}" engine'
                ) from None
    elif engine != "scipy":
        raise ValueError(
            f'Bad engine value: {engine!r}. Must be "auto", "scipy", "fmm", or "fast_matrix_market"'
        )
    if backend == "suitesparse" and matrix.ss.format in {"fullr", "fullc"}:
        array = matrix.ss.export()["values"]
    else:
        array = to_scipy_sparse(matrix, format="coo")
    mmwrite(
        target,
        array,
        comment=comment,
        field=field,
        precision=precision,
        symmetry=_symmetry(matrix) if symmetry is None else symmetry,
        **kwargs,
    )


def _symmetry(matrix):
    """The Matrix Market symmetry that keeps every stored entry of ``matrix``.

    scipy chooses one from the values alone and reads a missing entry as 0, so it wrote an
    off-diagonal stored 0 whose mirror was missing as "symmetric", and the 0 was lost. Here
    the stored entries decide, and no symmetry that would leave one of them out is chosen.
    """
    from .. import agg, unary

    if matrix._nrows != matrix._ncols or matrix.dtype._is_udt:
        return "general"
    # Each symmetry needs a symmetric pattern, whose row and column counts agree. Counting
    # sends most other matrices to "general" faster than comparing with the transpose does.
    row_counts = matrix.reduce_rowwise(agg.count).new()
    if not row_counts.isequal(matrix.reduce_columnwise(agg.count).new()):
        return "general"
    if matrix.isequal(matrix.T):
        return "symmetric"
    kind = matrix.dtype.np_type.kind
    if kind == "c" and matrix.isequal(matrix.T.apply(unary.conj).new()):
        return "hermitian"
    # The skew-symmetric format leaves out the diagonal, so it is used only when none is stored
    if (
        kind in "ifc"
        and matrix.diag().nvals == 0
        and matrix.isequal(matrix.T.apply(unary.ainv).new())
    ):
        return "skew-symmetric"
    return "general"

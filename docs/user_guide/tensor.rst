.. _tensor:

Tensors (experimental)
======================

.. warning::

    ``Tensor`` and ``einsum`` are experimental. They may change in any release.

A Tensor is a sparse array with any number of dimensions. It has one data type, as a Matrix does,
and a position may have no entry. Shapes and axes work as they do in numpy.

The examples on this page use:

.. code-block:: python

    >>> import numpy as np
    >>> import graphblas as gb
    >>> from graphblas import Matrix, Tensor, agg, binary, monoid, semiring

Create and convert
------------------

.. code-block:: python

    >>> X = Tensor.from_coo(
    ...     [[0, 0, 1], [1, 2, 0], [3, 0, 2]], [1.0, 2.0, 3.0], shape=(2, 3, 4), name="X"
    ... )
    >>> X
    gb.Tensor  "X"  nvals 3  shape (2, 3, 4)  dtype FP64
      (0, 1, 3): 1.0
      (0, 2, 0): 2.0
      (1, 0, 2): 3.0
    >>> empty = Tensor(int, 2, 3, 4)
    >>> D = Tensor.from_dense([[0, 5], [6, 0]], missing_value=0)
    >>> D.to_dense(fill_value=0).tolist()
    [[0, 5], [6, 0]]

The first argument of ``from_coo`` has one array of indices for each axis, as ``np.nonzero``
returns them. ``to_coo`` returns the indices and the values in the same form.

``from_matrix``, ``from_vector`` and ``from_scalar`` copy a Matrix, a Vector or a Scalar.
``to_matrix``, ``to_vector`` and ``to_scalar`` copy a Tensor with 2, 1 or 0 dimensions back. For a
Tensor with more dimensions, tell ``to_matrix`` which axes become the rows. The other axes
become the columns:

.. code-block:: python

    >>> X.to_matrix(rows=(0, 1)).shape
    (6, 4)

Change the shape
----------------

.. code-block:: python

    >>> X.permute_dims((2, 0, 1)).shape
    (4, 2, 3)
    >>> X.T.shape, X.mT.shape  # all axes reversed; the last two axes swapped
    ((4, 3, 2), (2, 4, 3))
    >>> X.expand_dims(0).shape, X.expand_dims(0).squeeze().shape
    ((1, 2, 3, 4), (2, 3, 4))
    >>> X.reshape(6, -1).shape
    (6, 4)

Reduce
------

``reduce`` takes a monoid or an aggregator, and the axes to reduce over. Like
other operations, it returns an expression, and ``.new()`` computes it.

.. code-block:: python

    >>> X.reduce(monoid.plus, axis=0).new().to_dense(fill_value=0)
    array([[0., 0., 3., 0.],
           [0., 0., 0., 1.],
           [2., 0., 0., 0.]])
    >>> X.reduce(agg.mean, axis=(1, 2)).new().to_coo()
    ((array([0, 1]),), array([1.5, 3. ]))
    >>> X.reduce(monoid.max).new().to_scalar().value
    3.0

The result has no entry where there was none to reduce. An aggregator that returns an index,
such as ``agg.argmin``, takes one axis.

Contract with einsum
--------------------

``gb.einsum`` uses the subscripts of ``numpy.einsum``, with any semiring. Each letter names an
axis. An axis that is not in the output is summed.

.. code-block:: python

    >>> A = Matrix.from_coo([0, 2, 3], [0, 1, 1], [10, 20, 30], nrows=4, ncols=2)
    >>> gb.einsum("ijk,kl->ijl", X, A).new().shape  # multiply the last axis by a Matrix
    (2, 3, 2)
    >>> gb.einsum("ijk,ijk->ijk", X, X).new().to_coo()[1]  # multiply entry by entry
    array([1., 4., 9.])
    >>> gb.einsum("bij,bjk->bik", X.mT, X, op=semiring.max_plus).new().shape  # for each b
    (2, 4, 4)

An operand may be a Tensor, a Matrix, a Vector or a numpy array. Every element of a numpy array
is an entry, also a 0.

``einsum`` takes one or two operands. For more, call it for one pair at a time, and choose the
order that keeps the results in between small. For example, this is the MTTKRP of a CP
decomposition, ``"ijk,jr,kr->ir"``:

.. code-block:: python

    >>> B = np.ones((3, 5))
    >>> C = np.ones((4, 5))
    >>> Y = gb.einsum("ijk,kr->ijr", X, C).new()
    >>> gb.einsum("ijr,jr->ir", Y, B).new().shape
    (2, 5)

If only one operand has an index that is summed, such as ``k`` in ``"ij,jk->i"``, it can be much
faster to sum it before the product. ``einsum`` does so for ``plus_times`` and ``lor_land``, and for
``min_plus`` and ``max_plus`` with floats. If the values have infinities or NaN, this may give
another result than a sum after the product.

With every other semiring, ``einsum`` sums after the product. If your semiring allows it, such as
``min_second``, reduce that operand yourself first. Do not do this for a semiring such as
``plus_pair``, where it gives another result.

Update with a mask and an accumulator
-------------------------------------

These mean what they mean for a Matrix. ``T.S`` is the mask of the entries of ``T``, ``T.V`` is the
mask of its true values, and ``~`` is the complement.

.. code-block:: python

    >>> T = Tensor(float, 2, 3, 4, name="T")
    >>> T << X
    >>> T(binary.plus) << X  # add
    >>> T.to_coo()[1]
    array([2., 4., 6.])
    >>> M = Tensor.from_coo([[0], [1], [3]], True, shape=(2, 3, 4))
    >>> T(M.S, replace=True) << 7
    >>> T
    gb.Tensor  "T"  nvals 1  shape (2, 3, 4)  dtype FP64
      (0, 1, 3): 7.0
    >>> gb.einsum("ijk,ijk->ijk", X, X).new(mask=~M.S).nvals
    2

How a Tensor is stored
----------------------

A Tensor has its entries in one Matrix. Its **layout** says which axes the rows of this Matrix
hold, and which axes the columns hold, in C order. With the layout ``(0,1|2)``, the entry
``X[i, j, k]`` is in row ``i * 3 + j`` and column ``k``:

.. code-block:: python

    >>> X.layout
    Layout(rows=(0, 1), cols=(2,))
    >>> print(X.T.layout)
    (2,1|0)

``permute_dims``, ``T``, ``mT``, ``expand_dims`` and ``squeeze`` only change the shape and the
layout. They take the same time for a Tensor of any size.

Other operations need a certain layout. For example, ``einsum`` needs the summed axes of one operand
in the columns. If the Tensor has another layout, the operation moves the entries first. This takes
one transpose if the new order of the axes is a rotation of the old one, such as ``0,1,2`` to
``1,2,0``. It takes longer for any other order, such as ``0,2,1``, because the Matrix is built
again.
If a loop uses a Tensor in the same way many times, ``T.relayout(((0, 2), (1,)))`` moves the entries
once, before the loop.

An update puts a new Matrix in the place of the old one, so it takes time for all entries of the
Tensor. A Tensor that shares the old Matrix does not change. Several threads can read the same
Tensor.

Limits
------

- A Matrix has at most 2**60 rows and 2**60 columns. So a Tensor may have up to 2**120 positions,
  but only if its axes can be split into two groups of at most 2**60 positions each. An operation
  raises ``ValueError`` if it needs a layout that is too large.
- There is no indexing, ``apply``, ``select`` or infix operator. Use ``to_matrix`` and the methods
  of Matrix.
- ``einsum`` does not support ``...`` or a repeated letter such as ``"ii->i"``.
- Operators that use the position of an entry, such as ``semiring.ss.min_firsti``, raise
  ``NotImplementedError``.

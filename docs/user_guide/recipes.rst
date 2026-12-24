.. _recipes:

Recipes
=======

Short answers to common tasks. Each needs the SuiteSparse backend, the default.

.. _recipe_top_k:

Keep the k largest values in each row
-------------------------------------

For example, keep each user's two highest ratings, or each node's two heaviest edges.
``Matrix.ss.compactify`` with ``how="largest"`` and ``k`` returns the ``k`` largest values in
each row, largest first, in a Matrix with ``k`` columns. With ``asindex=True`` it returns
the columns they came from instead.

.. code-block:: python

    from graphblas import Matrix, binary

    A = Matrix.from_coo(
        [0, 0, 0, 0, 1, 1, 1, 2],
        [0, 1, 2, 3, 0, 2, 3, 1],
        [5, 9, 5, 1, 2, 7, 7, 4],
        nrows=3,
        ncols=4,
    )
    top = A.ss.compactify("largest", 2)

.. csv-table:: A
    :class: inline matrix
    :header: ,0,1,2,3
    :stub-columns: 1

    **0**,5,9,5,1
    **1**,2,,7,7
    **2**,,4,,

.. csv-table:: top
    :class: inline matrix
    :header: ,0,1
    :stub-columns: 1

    **0**,9,5
    **1**,7,7
    **2**,4,

To keep the values where they are, in a Matrix the shape of ``A``, make a mask from
their columns:

.. code-block:: python

    rows, _, cols = A.ss.compactify("largest", 2, asindex=True).to_coo()
    keep = Matrix.from_coo(rows, cols, True, nrows=A.nrows, ncols=A.ncols)
    B = A.dup(mask=keep.S)

Ties are broken arbitrarily. Row 0 has two 5s for its second place: ``top`` has a 5
either way, but which of them ``B`` keeps is not specified.

To break ties by column instead, as SQL's ``ORDER BY value DESC, column`` does, sort each
row with ``Matrix.ss.sort``. It breaks ties by index, smaller first. Then take the first
``k`` columns of its permutation:

.. code-block:: python

    _, P = A.ss.sort(binary.gt, values=False)  # each row's columns, largest value first
    rows, _, cols = P[:, :2].new().to_coo()
    keep = Matrix.from_coo(rows, cols, True, nrows=A.nrows, ncols=A.ncols)
    B = A.dup(mask=keep.S)

.. csv-table:: P
    :class: inline matrix
    :header: ,0,1,2,3
    :stub-columns: 1

    **0**,1,0,2,3
    **1**,2,3,0,
    **2**,1,,,

.. csv-table:: B
    :class: inline matrix
    :header: ,0,1,2,3
    :stub-columns: 1

    **0**,5,9,,
    **1**,,,7,7
    **2**,,4,,

For the ``k`` smallest values, use ``how="smallest"`` or ``binary.lt``. For each column
instead of each row, pass ``order="columnwise"`` to either method, take ``P[:2, :]``, and
unpack ``_, cols, rows`` from ``to_coo()``. For a Vector, ``v.ss.selectk("largest", k)``
returns a Vector with only its ``k`` largest values, at their indices, breaking ties
arbitrarily.

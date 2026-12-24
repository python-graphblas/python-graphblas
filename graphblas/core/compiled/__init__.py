"""GraphBLAS objects inside functions compiled by Numba.

With ``graphblas.compiled.njit``, a function can use Matrix, Vector and operators::

    @njit
    def bfs_level(A, source):
        levels = Vector(int, A.nrows)
        q = Vector(bool, A.nrows)
        q[source] = True
        depth = 0
        while q.nvals > 0:
            levels(q.S) << depth
            q(~levels.S, replace) << semiring.any_pair(q @ A)
            depth += 1
        return levels

The same function without ``njit`` is ordinary python-graphblas and gives the same result.
A compiled call of GraphBLAS costs about as much as the same call in C, since the types of the
objects, the operators and the descriptors are all known when the function is compiled.

- ``pipeline.py`` has ``njit``, and what it changes in the steps of Numba's compiler.
- ``types.py`` has the Numba types, and the rules for the type of each expression.
- ``lower.py`` makes the machine code: objects in and out of Python, and the calls of GraphBLAS.
- ``runtime.py`` has the Python functions that compiled code calls for rare cases: errors,
  a new object returned to Python, and updates that python-graphblas must do itself.
"""

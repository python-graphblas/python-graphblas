"""``njit`` for functions that use GraphBLAS, and what it changes in Numba's compiler.

Numba removes code that seems to have no effect before it knows any types: ``w << expr``, since
nothing uses its result, and ``w[i] = x``, if nothing uses ``w`` later. Both change an object that
something else may use. So ``njit`` compiles with one more step, which makes them calls of
functions, or adds one. Numba keeps every call of a function that it does not know.

A function that ``numba.njit`` compiles lacks this step, so it cannot use GraphBLAS objects.
"""

import operator
from itertools import zip_longest

import numba
from numba.core import compiler, ir, ir_utils
from numba.core.caching import FunctionCache
from numba.core.compiler_machinery import FunctionPass, register_pass
from numba.core.errors import UnsupportedError
from numba.core.inline_closurecall import InlineClosureCallPass
from numba.core.targetconfig import Option
from numba.core.unsafe import eh
from numba.core.untyped_passes import InlineInlinables, WithLifting

from . import types

if types.IS_SUPPORTED:
    from . import lower  # noqa: F401


def njit(func=None, *, cache=False, **options):
    """Compile a function that uses Matrix, Vector and operators, with Numba.

    This is ``numba.njit`` for functions that use GraphBLAS. What such a function can use is
    described in :doc:`/user_guide/compiled`. This is experimental.

    Parameters
    ----------
    func : function
        The function to compile. Numba compiles it when it is first called with new types.
    cache : bool, default False
        Whether to keep the compiled code on disk for other processes.
    **options
        Other options of ``numba.njit``, such as ``nogil`` and ``fastmath``. ``parallel`` is not
        supported.

    Examples
    --------
    >>> @njit
    ... def count_steps(A, source):
    ...     q = Vector(bool, A.nrows)
    ...     q[source] = True
    ...     visited = q.dup()
    ...     steps = 0
    ...     while q.nvals > 0:
    ...         q(~visited.S, replace) << semiring.any_pair(q @ A)
    ...         visited(q.S) << True
    ...         steps += 1
    ...     return steps
    """
    if options.get("parallel"):
        raise ValueError(
            "Functions that use GraphBLAS cannot have parallel=True. Compile the loop with "
            "`prange` as a function of its own with numba.njit"
        )

    def compile_later(func):
        rv = numba.njit(pipeline_class=Compiler, **options)(func)
        if cache and rv is not func:  # they are the same if Numba is disabled
            rv._cache = _Cache(func)
        return rv

    return compile_later if func is None else compile_later(func)


class _Cache(FunctionCache):
    """Numba does not notice a new version of SuiteSparse or of this package, so add them."""

    def _index_key(self, sig, codegen):
        return *super()._index_key(sig, codegen), types.VERSION


class _Flags(compiler.Flags):
    uses_graphblas = Option(type=bool, default=False, doc="Compiled by graphblas.compiled.njit")


class Compiler(compiler.Compiler):
    def __init__(self, typingctx, targetctx, library, args, return_type, flags, *more):
        flags = _Flags(flags)
        flags.uses_graphblas = True
        super().__init__(typingctx, targetctx, library, args, return_type, flags, *more)

    def define_pipelines(self):
        pipelines = super().define_pipelines()
        if not self.state.flags.force_pyobject:
            (pipeline,) = pipelines
            pipeline.add_pass_after(_KeepUpdates, WithLifting)
            # This would run the steps of ``numba.njit`` for a function that is called here and has
            # the option inline="always". Without it, that function is compiled by itself
            pipeline.passes = [x for x in pipeline.passes if x[0] is not InlineInlinables]
            pipeline.finalize()
        return pipelines


@register_pass(mutates_CFG=True, analysis_only=False)
class _KeepUpdates(FunctionPass):
    _name = "graphblas_keep_updates"

    def __init__(self):
        super().__init__()

    def run_pass(self, state):
        keep_updates(state.func_ir)
        # Numba removes code as soon as it has inlined the functions that are defined in this one.
        # So do that here, with their updates. The same step of Numba then finds nothing to do
        diagnostics = state.parfor_diagnostics.replaced_fns
        _Inliner(state.func_ir, state.flags.auto_parallel, diagnostics, True).run()
        return True


class _Inliner(InlineClosureCallPass):
    def _inline_closure(self, *args):
        super()._inline_closure(*args)
        keep_updates(self.func_ir)
        return True


def keep_updates(func_ir):
    """Turn each ``x << y`` into ``types.update(x, y)``, and add ``types.keep(x)`` to ``x[i] = y``.

    This does it for all types, since Numba does not know them yet. For others than ours,
    ``update`` is ``operator.lshift``. ``keep`` never does anything.

    This also refuses ``try``, because of two bugs in Numba (at least 0.65.1 to 0.68.1). If ``try``
    catches a second error, in a loop or in another ``try``, that error can leave the function. And
    an object can be freed twice, which crashes: ``fanout_raise``, a step that removes needless
    reference counting, assumes that the function ends where one of our calls raises.
    """
    for block in func_ir.blocks.values():
        body = []
        for stmt, following in zip_longest(block.body, block.body[1:]):
            value = getattr(stmt, "value", None)
            if isinstance(value, ir.Global) and value.value is eh.mark_try_block:
                raise UnsupportedError(
                    "Functions that use GraphBLAS cannot have `try`. Catch the error in "
                    "Python, around the call of the compiled function",
                    stmt.loc,
                )
            if isinstance(value, ir.Expr) and value.op == "binop" and value.fn is operator.lshift:
                body += _call(func_ir, types.update, [value.lhs, value.rhs], stmt.target)
                continue
            body.append(stmt)
            if isinstance(stmt, (ir.SetItem, ir.StaticSetItem)) and not _is_keep(following):
                result = ir.Var(stmt.target.scope, ir_utils.mk_unique_var("$kept"), stmt.loc)
                body += _call(func_ir, types.keep, [stmt.target], result)
        block.body = body


def _is_keep(stmt):
    value = getattr(stmt, "value", None)
    return isinstance(value, ir.Global) and value.value is types.keep


def _call(func_ir, func, args, target):
    """The statements for ``target = func(*args)``."""
    loc = target.loc
    var = ir.Var(target.scope, ir_utils.mk_unique_var("$graphblas"), loc)
    statements = [
        ir.Assign(ir.Global(func.__name__, func, loc), var, loc),
        ir.Assign(ir.Expr.call(var, args, (), loc), target, loc),
    ]
    for stmt in statements:
        func_ir._definitions[stmt.target.name] = [stmt.value]
    return statements

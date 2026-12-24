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
from numba.core.compiler_machinery import AnalysisPass, FunctionPass, register_pass
from numba.core.errors import NumbaTypeError, UnsupportedError
from numba.core.rewrites import Rewrite, register_rewrite
from numba.core.targetconfig import Option
from numba.core.typed_passes import InlineOverloads, NopythonTypeInference
from numba.core.types import BoundFunction, IteratorType, List, Pair, SliceType
from numba.core.unsafe import eh
from numba.core.untyped_passes import InlineInlinables, IRProcessing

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
    if func is not None and not callable(func):
        raise TypeError("njit takes no signature. It compiles when the function is first called")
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
        types.check_support()
        super().__init__(typingctx, targetctx, library, args, return_type, flags, *more)

    def _compile_bytecode(self):
        """Skip the hidden ``try`` of ``[f(i) for i in x]``. Numba skips most of these, but not all.

        Python 3.12 and later compile this into the function. The handler only restores ``i`` and
        raises the error again, so it does nothing in a compiled function. It begins with SWAP, and
        the handlers of ``try`` and ``with`` do not. A local function does not come here.
        """
        code = self.state.bc
        entries = getattr(code, "exception_entries", ())  # Python 3.10 has none
        code.exception_entries = tuple(x for x in entries if code[x.target].opname != "SWAP")
        return super()._compile_bytecode()

    def define_pipelines(self):
        (pipeline,) = pipelines = super().define_pipelines()
        # This comes before WithLifting, which compiles each block ``with numba.objmode()``
        pipeline.add_pass_after(_KeepUpdates, IRProcessing)
        pipeline.add_pass_after(_CheckVariables, NopythonTypeInference)
        # These would run the steps of ``numba.njit`` for a function that is called here and has the
        # option inline="always". Without them, that function is compiled by itself
        inline = {InlineInlinables, InlineOverloads}
        pipeline.passes = [x for x in pipeline.passes if x[0] not in inline]
        pipeline.finalize()
        return pipelines


@register_pass(mutates_CFG=False, analysis_only=False)
class _KeepUpdates(FunctionPass):
    _name = "graphblas_keep_updates"

    def __init__(self):
        super().__init__()

    def run_pass(self, state):
        for block in state.func_ir.blocks.values():
            keep_updates(state.func_ir, block)
        return True


@register_rewrite("before-inference")
class _KeepUpdatesOfLocalFunctions(Rewrite):
    """Numba inlines a local function, but removes code from it before that. This comes before both.

    Numba runs this for every function that it compiles, so do nothing for those of others.
    """

    def match(self, func_ir, block, typemap, calltypes):
        if types.is_ours():
            keep_updates(func_ir, block)
        return False  # do not call ``apply``


@register_pass(mutates_CFG=False, analysis_only=True)
class _CheckVariables(AnalysisPass):
    _name = "graphblas_check_variables"

    def __init__(self):
        super().__init__()

    def run_pass(self, state):
        # Refuse what could take an object, unseen, to a function that another decorator compiles.
        # A loop makes iterators and pairs of such types, and ``x.append`` has the type of a bound
        # function. These are fine if no function gets them
        blocks = state.func_ir.blocks.values()
        calls = [expr for block in blocks for expr in block.find_exprs("call")]
        given = [x for expr in calls for x in [*expr.args, *dict(expr.kws).values(), expr.vararg]]
        given = {state.typemap[var.name] for var in given if var is not None}
        given.update(state.args, [state.return_type])
        for ty in given.union(state.typemap.values()):
            if (
                ty in given or not isinstance(ty, (BoundFunction, IteratorType, Pair))
            ) and types.hides_objects(ty, state.targetctx.data_model_manager):
                raise NumbaTypeError(
                    f"A Matrix or a Vector cannot be in this {type(ty).__name__} in compiled "
                    "functions. It can be in a tuple, or in a list that has nothing else"
                )
        for block in blocks:
            for stmt in block.body:
                if _can_crash_in_numba(stmt, state.typemap):
                    raise UnsupportedError(
                        "Numba can crash after `x.pop(i)`, `del x[i]`, `del x[i:j]` and "
                        "`x[i:j] = y` for a list with a Matrix or a Vector. Use `x.pop()`, or a "
                        "new list such as `x[1:]`",
                        stmt.loc,
                    )
        # A variable without a value is a null pointer, where Python raises UnboundLocalError
        for block in blocks:
            for stmt in block.find_insts(ir.Assign):
                if (
                    isinstance(stmt.value, ir.Expr)
                    and stmt.value.op == "phi"
                    and ir.UNDEFINED in stmt.value.incoming_values
                    and types.has_object(state.typemap[stmt.target.name])
                ):
                    name = stmt.target.unversioned_name
                    raise UnsupportedError(
                        f"The variable `{name}` may have no value here, after a branch or a loop "
                        "that did not run. Set it before that",
                        stmt.loc,
                    )
        return False


def _can_crash_in_numba(stmt, typemap):
    """Whether this removes items of a list with objects, other than its last item.

    Numba (at least 0.65.1 to 0.68.1) moves the items after them, and leaves a second copy of the
    last one behind the end of the list. ``append`` then releases it, which is once too often:
    https://github.com/numba/numba/issues/4250
    """
    if isinstance(stmt, (ir.DelItem, ir.SetItem, ir.StaticSetItem)):
        ty = typemap[stmt.target.name]
        index = stmt.index_var if isinstance(stmt, ir.StaticSetItem) else stmt.index
        is_risky = isinstance(stmt, ir.DelItem) or isinstance(typemap[index.name], SliceType)
        return is_risky and isinstance(ty, List) and types.has_object(ty)
    value = getattr(stmt, "value", None)
    if not isinstance(value, ir.Expr) or value.op != "call":
        return False
    func = typemap[value.func.name]
    is_pop = isinstance(func, BoundFunction) and func.typing_key == "list.pop"
    return is_pop and bool(value.args or value.vararg) and types.has_object(func.this)


def keep_updates(func_ir, block):
    """Turn each ``x << y`` into ``types.update(x, y)``, and add ``types.keep(x)`` to ``x[i] = y``.

    This does it for all types, since Numba does not know them yet. For others than ours,
    ``update`` is ``operator.lshift``. ``keep`` never does anything.

    This also refuses ``try``, because of two bugs in Numba (at least 0.65.1 to 0.68.1). If ``try``
    catches a second error, in a loop or in another ``try``, that error can leave the function. And
    an object can be freed twice, which crashes: ``fanout_raise``, a step that removes needless
    reference counting, assumes that the function ends where one of our calls raises. A generator
    also frees twice what it yields, even arrays, if Python runs it to its end.
    """
    if func_ir.is_generator:
        raise UnsupportedError(
            "Functions that use GraphBLAS cannot have `yield`, or a generator expression",
            func_ir.loc,
        )
    body = []
    for stmt, following in zip_longest(block.body, block.body[1:]):
        value = getattr(stmt, "value", None)
        if isinstance(value, ir.Global) and value.value is eh.mark_try_block:
            raise UnsupportedError(
                "Functions that use GraphBLAS cannot have `try`. Catch the error in "
                "Python, around the call of the compiled function. If this is a comprehension in "
                "a local function, use a loop with `append`",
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
    return isinstance(value, ir.Const) and value.value is types.keep


def _call(func_ir, func, args, target):
    """The statements for ``target = func(*args)``."""
    loc = target.loc
    var = ir.Var(target.scope, ir_utils.mk_unique_var("$graphblas"), loc)
    statements = [
        # A block ``with numba.objmode()`` would look for an ir.Global in the module of the user
        ir.Assign(ir.Const(func, loc), var, loc),
        ir.Assign(ir.Expr.call(var, args, (), loc), target, loc),
    ]
    for stmt in statements:
        func_ir._definitions[stmt.target.name] = [stmt.value]
    return statements

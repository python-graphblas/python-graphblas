from .base import UNKNOWN_OPCLASS, OpBase, OpPath, ParameterizedUdf, TypedOpBase, find_opclass
from .binary import BinaryOp, ParameterizedBinaryOp
from .indexbinary import IndexBinaryOp, ParameterizedIndexBinaryOp
from .indexunary import IndexUnaryOp, ParameterizedIndexUnaryOp
from .monoid import Monoid, ParameterizedMonoid
from .select import ParameterizedSelectOp, SelectOp
from .semiring import ParameterizedSemiring, Semiring
from .unary import ParameterizedUnaryOp, UnaryOp
from .utils import (
    _get_typed_op_from_exprs,
    aggregator_from_string,
    binary_from_string,
    get_semiring,
    get_typed_op,
    indexunary_from_string,
    monoid_from_string,
    op_from_string,
    select_from_string,
    semiring_from_string,
    unary_from_string,
)

from .agg import Aggregator  # isort:skip


def _publish_namespaces():
    """Make the operator namespaces attributes of graphblas, now that they are filled.

    Until here graphblas._Module.__setattr__ keeps them off, so that other threads go
    through graphblas.__getattr__ and wait for this import instead of reading a namespace
    half filled.
    """
    import sys

    gb = sys.modules["graphblas"]
    gb._namespaces_ready = True
    for name in gb._NAMESPACES:
        setattr(gb, name, sys.modules[f"graphblas.{name}"])


_publish_namespaces()
del _publish_namespaces

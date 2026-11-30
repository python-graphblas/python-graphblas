from .. import backend, monoid
from ..binary import land, lor, pair
from ..dtypes import BOOL
from ..select import valuene
from ..unary import one
from . import utils


class Mask:
    __slots__ = "parent", "__weakref__"
    complement = False
    structure = False
    value = False

    def __init__(self, mask):
        self.parent = mask

    def __eq__(self, other):
        raise TypeError(f"__eq__ not defined for objects of type {type(self)}.")

    __hash__ = None

    def __bool__(self):
        raise TypeError(f"__bool__ not defined for objects of type {type(self)}.")

    def __repr__(self):
        return self.parent.__repr__(mask=self)

    def _repr_html_(self):
        return self.parent._repr_html_(mask=self)

    @property
    def _carg(self):
        return self.parent.gb_obj[0]

    def new(self, dtype=None, *, complement=False, mask=None, name=None, **opts):
        """Return a new object with True values determined by the mask(s).

        By default, the result is True wherever the mask(s) would have been applied,
        and empty otherwise.  If ``complement`` is True, then these are switched:
        the result is empty where the mask(s) would have been applied, and True otherwise.

        In other words, these are equivalent if complement is False (and mask keyword is None):

        >>> C(self) << expr
        >>> C(result.S) << expr  # equivalent when complement is False

        And these are equivalent if complement is True (and mask keyword is None):

        >>> C(self) << expr
        >>> C(~result.S) << expr  # equivalent when complement is True

        This can also efficiently merge two masks by using the ``mask=`` argument.
        This is equivalent to the following (but uses more efficient recipes):

        >>> val = Matrix(...)
        >>> val(self) << True
        >>> val(mask, replace=True) << val

        If ``complement=`` argument is True, then the *complement* will be returned.
        This is equivalent to the following (but uses more efficient recipes):

        >>> val = Matrix(...)
        >>> val(~self) << True
        >>> val(~mask) << True

        """
        if dtype is None:
            dtype = BOOL
        if mask is None:
            val = type(self.parent)(dtype, *self.parent.shape, name=name)
            if complement:
                val(~self, **opts) << True
            else:
                val(self, **opts) << True
            return val

        mask = _check_mask(mask)
        d = _COMPLEMENT_MASKS if complement else _COMBINE_MASKS
        func = d[type(self), type(mask)]
        return func(self, mask, dtype, name, opts)

    def __and__(self, other, **opts):
        """Return the intersection of two masks as a new mask.

        ``new_mask = mask1 & mask2`` is equivalent to the following:

        >>> val = Matrix(bool, nrows, ncols)
        >>> val(mask1) << True
        >>> val(mask2, replace=True) << val
        >>> new_mask = val.S

        This uses faster recipes than the above for all combinations of input mask types,
        and aims to be memory efficient when operating on complemented masks.
        """
        other = _check_mask(other)
        complement = self.complement or other.complement
        d = _COMPLEMENT_MASKS if complement else _COMBINE_MASKS
        func = d[type(self), type(other)]
        val = func(self, other, bool, None, opts)
        if complement:
            return ComplementedStructuralMask(val)
        return StructuralMask(val)

    __rand__ = __and__

    def __or__(self, other, **opts):
        """Return the union of two masks as a new mask.

        ``new_mask = mask1 | mask2`` is equivalent to the following:

        >>> val = Matrix(bool, nrows, ncols)
        >>> val(mask1) << True
        >>> val(mask2) << True
        >>> new_mask = val.S

        This uses faster recipes than the above for all combinations of input mask types,
        and aims to be memory efficient when operating on complemented masks.
        """
        other = _check_mask(other)
        func = _MASK_OR[type(self), type(other)]
        return func(self, other, opts)

    __ror__ = __or__


class StructuralMask(Mask):
    __slots__ = ()
    complement = False
    structure = True
    value = False

    def __invert__(self):
        return ComplementedStructuralMask(self.parent)

    @property
    def name(self):
        return f"{self.parent.name}.S"

    @property
    def _name_html(self):
        return f"{self.parent._name_html}.S"


class ValueMask(Mask):
    __slots__ = ()
    complement = False
    structure = False
    value = True

    def __invert__(self):
        return ComplementedValueMask(self.parent)

    @property
    def name(self):
        return f"{self.parent.name}.V"

    @property
    def _name_html(self):
        return f"{self.parent._name_html}.V"


class ComplementedStructuralMask(Mask):
    __slots__ = ()
    complement = True
    structure = True
    value = False

    def __invert__(self):
        return StructuralMask(self.parent)

    @property
    def name(self):
        return f"~{self.parent.name}.S"

    @property
    def _name_html(self):
        return f"~{self.parent._name_html}.S"


class ComplementedValueMask(Mask):
    __slots__ = ()
    complement = True
    structure = False
    value = True

    def __invert__(self):
        return ValueMask(self.parent)

    @property
    def name(self):
        return f"~{self.parent.name}.V"

    @property
    def _name_html(self):
        return f"~{self.parent._name_html}.V"


def _stores_every_position(obj):
    """Whether a Vector or Matrix stores a value at every position; finishes pending tuples."""
    size = obj._size if obj.ndim == 1 else obj._nrows * obj._ncols
    return obj._nvals == size


def _mask_for_accum(mask, accum, output, cfunc_name):
    """The mask to use for ``output(mask, accum) << expr``, or None for no mask.

    SuiteSparse:GraphBLAS segfaults on a full mask with an accumulator and no complement,
    with or without replace (assign method 08n, once a vector of the mask has more than 32
    times the entries of the update's). Checked on 10.5.3; the code is the same in every
    supported release. So a mask that stores a value at every position is changed here;
    any other mask is returned as it is:

    - a structural one selects every position, which is no mask (None);
    - a valued one selects the positions whose value is true. They become a structural
      mask, or no mask if they are every position.

    Replace keeps its meaning: with no mask it removes nothing, and with the structural
    mask it removes what the valued one would. Counting the mask's values finishes its
    pending tuples, which every masked GraphBLAS call does anyway; only a valued mask
    that stores every position costs a pass over its values (a select for bool and
    integer types, an assign of True through the mask for others; see _select_through).

    Remove this function and its call in ``BaseType._update`` once every supported
    SuiteSparse:GraphBLAS has the fix to ``GB_subassign_08n_template.c`` (``mjdense`` for a
    full mask); ``test_full_mask_with_accum`` checks either way.
    """
    if accum is None or mask.complement:
        return mask
    parent = mask.parent
    if not _stores_every_position(parent):
        return mask
    if not mask.structure:
        if parent.dtype._is_udt:
            return mask  # GraphBLAS rejects it as a valued mask
        if parent.dtype.np_type.kind in "biu":
            selected = parent.select("!=", 0).new()  # faster than mask.new() here
        else:
            selected = _select_through(mask, output, cfunc_name)
        if not _stores_every_position(selected):
            return selected.S
    return None


def _select_through(mask, output, cfunc_name):
    """A BOOL object that is true where the value ``mask`` selects for ``output``.

    SuiteSparse 10.5.3 reads -0.0 in a non-iso value mask as true when the mask runs along
    the output's orientation (it tests the bytes) and as false when it runs across it (it
    casts to bool); an iso -0.0 mask reads as true either way. So this assigns True through
    the mask into an object stored as the output is, and GraphBLAS reads it the same way.
    A Vector mask on a Matrix output is a row or column assign (``cfunc_name`` says which):
    it is read along that row or column of the output.
    """
    parent = mask.parent
    if backend != "suitesparse" or output.ndim == 1:
        selected = type(parent)(BOOL, *parent.shape)
        selected(mask) << True
        return selected
    from .matrix import Matrix
    from .vector import Vector

    orientation = "by_row" if output.ss.orientation == "rowwise" else "by_col"
    if parent.ndim == 2:
        selected = Matrix(BOOL, *parent.shape)
        selected.ss.config["format"] = orientation
        selected(mask) << True
        return selected
    size = parent._size
    true = Vector.from_scalar(True, size)
    if "_Row_" in cfunc_name:
        line = Matrix(BOOL, 1, size)
        line.ss.config["format"] = orientation
        line(mask)[0, :] << true
        return line[0, :].new()
    if "_Col_" in cfunc_name:
        line = Matrix(BOOL, size, 1)
        line.ss.config["format"] = orientation
        line(mask)[:, 0] << true
        return line[:, 0].new()
    selected = Vector(BOOL, size)  # pragma: no cover (a Vector mask is for a row or column)
    selected(mask) << True
    return selected


def _check_mask(mask, output=None, strict_kind=False):
    if not isinstance(mask, Mask):
        # Convert bool objects to value masks
        if utils.output_type(mask).__name__ in {"Vector", "Matrix"}:
            if mask.dtype != BOOL:
                raise TypeError(
                    f"Mask must be boolean objects (got {mask.dtype}) "
                    "or indicate values (M.V) or structure (M.S)"
                )
            mask = mask.V  # auto-compute (will raise if disabled)
        else:
            raise TypeError(f"Invalid mask: {type(mask)}")
    if output is not None:
        if output.ndim == 1 and mask.parent.ndim != 1:
            raise TypeError(f"Mask object must be type Vector; got {type(mask.parent)}")
        # A whole-object op (ewise, mxm, apply, extract, ...) into a Matrix needs a
        # Matrix mask. Assignment is exempt (`strict_kind` is False for it): a Vector
        # mask on a Matrix row or column assign is valid, and Matrix._prep_for_assign
        # checks it. Without this check, cffi rejects a Vector mask on another op with
        # a TypeError about "struct GB_Matrix_opaque *".
        if strict_kind and output.ndim == 2 and mask.parent.ndim != 2:
            raise TypeError(f"Mask object must be type Matrix; got {type(mask.parent)}")
    return mask


# Recipes to combine two masks.
# Legend:
#    A: any
#    S: structural
#    V: value
#    CS: complemented structural
#    CV: complemented value
def _combine_S_S(m1, m2, dtype, name, opts):
    """S-S."""
    return pair(m1.parent & m2.parent).new(dtype, name=name, **opts)


def _combine_S_A(m1, m2, dtype, name, opts):
    """S-S, S-V, S-CS, S-CV."""
    return one(m1.parent).new(dtype, mask=m2, name=name, **opts)


def _combine_A_S(m1, m2, dtype, name, opts):
    """S-S, V-S, CS-S, CV-S."""
    return one(m2.parent).new(dtype, mask=m1, name=name, **opts)


def _combine_V_A(m1, m2, dtype, name, opts):
    """V-S, V-V, V-CS, V-CV."""
    if isinstance(m2, ValueMask) and m1.parent._nvals > m2.parent._nvals:
        m1, m2 = m2, m1
    val = valuene(m1.parent).new(dtype, mask=m2, name=name, **opts)
    if dtype != BOOL or backend != "suitesparse" or not val.ss.is_iso:
        val(val.S, **opts) << True
    return val


def _combine_A_V(m1, m2, dtype, name, opts):
    """S-V, V-V, CS-V, CV-V."""
    val = valuene(m2.parent).new(dtype, mask=m1, name=name, **opts)
    if dtype != BOOL or backend != "suitesparse" or not val.ss.is_iso:
        val(val.S, **opts) << True
    return val


def _combine_CS_CS(m1, m2, dtype, name, opts):
    """CS-CS."""
    val = pair(m1.parent | m2.parent).new(dtype, name=name, **opts)
    val(~val.S, replace=True, **opts) << True
    return val


def _combine_CS_CV(m1, m2, dtype, name, opts):
    """CS-CV."""
    val = pair(one(m1.parent).new(**opts) | m2.parent).new(dtype, name=name, **opts)
    val(~val.V, replace=True, **opts) << True
    return val


def _combine_CV_CS(m1, m2, dtype, name, opts):
    """CV-CS."""
    val = pair(m1.parent | one(m2.parent).new(**opts)).new(dtype, name=name, **opts)
    val(~val.V, replace=True, **opts) << True
    return val


def _combine_CV_CV(m1, m2, dtype, name, opts):
    """CV-CV."""
    val = lor(m1.parent | m2.parent).new(dtype, name=name, **opts)
    val(~val.V, replace=True, **opts) << True
    return val


_COMBINE_MASKS = {
    # S-S
    (StructuralMask, StructuralMask): _combine_S_S,
    # S-V, V-S
    (StructuralMask, ValueMask): _combine_S_A,
    (ValueMask, StructuralMask): _combine_A_S,
    # S-CS, CS-S
    (StructuralMask, ComplementedStructuralMask): _combine_S_A,
    (ComplementedStructuralMask, StructuralMask): _combine_A_S,
    # S-CV, CV-S
    (StructuralMask, ComplementedValueMask): _combine_S_A,
    (ComplementedValueMask, StructuralMask): _combine_A_S,
    # V-V
    (ValueMask, ValueMask): _combine_V_A,
    # V-CS, CS-V
    (ValueMask, ComplementedStructuralMask): _combine_V_A,
    (ComplementedStructuralMask, ValueMask): _combine_A_V,
    # V-CV, CV-V
    (ValueMask, ComplementedValueMask): _combine_V_A,
    (ComplementedValueMask, ValueMask): _combine_A_V,
    # CS-CS
    (ComplementedStructuralMask, ComplementedStructuralMask): _combine_CS_CS,
    # CS-CV, CV-CS
    (ComplementedStructuralMask, ComplementedValueMask): _combine_CS_CV,
    (ComplementedValueMask, ComplementedStructuralMask): _combine_CV_CS,
    # CV-CV
    (ComplementedValueMask, ComplementedValueMask): _combine_CV_CV,
}


# Recipes to return the *complement* of combining two masks
def _complement_S_S(m1, m2, dtype, name, opts):
    """S-S."""
    val = pair(m1.parent & m2.parent).new(dtype, name=name, **opts)
    val(~val.S, replace=True, **opts) << True
    return val


def _complement_S_A(m1, m2, dtype, name, opts):
    """S-S, S-V, S-CS, S-CV."""
    val = one(m1.parent).new(dtype, mask=m2, name=name, **opts)
    val(~val.S, replace=True, **opts) << True
    return val


def _complement_A_S(m1, m2, dtype, name, opts):
    """S-S, V-S, CS-S, CV-S."""
    val = one(m2.parent).new(dtype, mask=m1, name=name, **opts)
    val(~val.S, replace=True, **opts) << True
    return val


def _complement_V_V(m1, m2, dtype, name, opts):
    """V-V."""
    val = land(m1.parent & m2.parent).new(dtype, name=name, **opts)
    val(~val.V, replace=True, **opts) << True
    return val


def _complement_CS_CS(m1, m2, dtype, name, opts):
    """CS-CS."""
    return pair(one(m1.parent).new(**opts) | one(m2.parent).new(**opts)).new(
        dtype, name=name, **opts
    )


def _complement_CS_A(m1, m2, dtype, name, opts):
    """CS-S, CS-V, CS-CS, CS-CV."""
    val = one(m1.parent).new(dtype, name=name, **opts)
    val(~m2, **opts) << True
    return val


def _complement_A_CS(m1, m2, dtype, name, opts):
    """S-CS, V-CS, CS-CS, CV-CS."""
    val = one(m2.parent).new(dtype, name=name, **opts)
    val(~m1, **opts) << True
    return val


def _complement_CS_CV(m1, m2, dtype, name, opts):
    """CS-CV."""
    val = pair(one(m1.parent).new(**opts) | m2.parent).new(dtype, name=name, **opts)
    val(val.V, replace=True, **opts) << True
    return val


def _complement_CV_CS(m1, m2, dtype, name, opts):
    """CV-CS."""
    val = pair(m1.parent | one(m2.parent).new(**opts)).new(dtype, name=name, **opts)
    val(val.V, replace=True, **opts) << True
    return val


def _complement_CV_CV(m1, m2, dtype, name, opts):
    """CV-CV."""
    val = lor(m1.parent | m2.parent).new(dtype, name=name, **opts)
    val(val.V, replace=True, **opts) << True
    return val


def _complement_CV_A(m1, m2, dtype, name, opts):
    """CV-S, CV-V, CV-CS, CV-CV."""
    val = one(m1.parent).new(dtype, mask=~m1, name=name, **opts)
    val(~m2, **opts) << True
    return val


def _complement_A_CV(m1, m2, dtype, name, opts):
    """S-CV, V-CV, CS-CV, CV-CV."""
    val = one(m2.parent).new(dtype, mask=~m2, name=name, **opts)
    val(~m1, **opts) << True
    return val


_COMPLEMENT_MASKS = {
    # S-S
    (StructuralMask, StructuralMask): _complement_S_S,
    # S-V, V-S
    (StructuralMask, ValueMask): _complement_S_A,
    (ValueMask, StructuralMask): _complement_A_S,
    # S-CS, CS-S
    (StructuralMask, ComplementedStructuralMask): _complement_A_CS,  # or _complement_S_A
    (ComplementedStructuralMask, StructuralMask): _complement_CS_A,  # or _complement_A_S
    # S-CV, CV-S
    (StructuralMask, ComplementedValueMask): _complement_A_CV,  # or _complement_S_A
    (ComplementedValueMask, StructuralMask): _complement_CV_A,  # or _complement_A_S
    # V-V
    (ValueMask, ValueMask): _complement_V_V,
    # V-CS, CS-V
    (ValueMask, ComplementedStructuralMask): _complement_A_CS,
    (ComplementedStructuralMask, ValueMask): _complement_CS_A,
    # V-CV, CV-V
    (ValueMask, ComplementedValueMask): _complement_A_CV,
    (ComplementedValueMask, ValueMask): _complement_CV_A,
    # CS-CS
    (ComplementedStructuralMask, ComplementedStructuralMask): _complement_CS_CS,
    # CS-CV, CV-CS
    (ComplementedStructuralMask, ComplementedValueMask): _complement_CS_CV,
    (ComplementedValueMask, ComplementedStructuralMask): _complement_CV_CS,
    # CV-CV
    (ComplementedValueMask, ComplementedValueMask): _complement_CV_CV,
}


def _combine_S_S_mask_or(m1, m2, opts):
    """S-S."""
    val = monoid.any(one(m1.parent).new(bool, **opts) | one(m2.parent).new(bool, **opts)).new(
        **opts
    )
    return StructuralMask(val)


def _combine_S_SV_mask_or(m1, m2, opts):
    """S-V."""
    val = monoid.any(
        one(m1.parent).new(bool, **opts) | one(m2.parent).new(bool, mask=m2, **opts)
    ).new(**opts)
    return StructuralMask(val)


def _combine_SV_S_mask_or(m1, m2, opts):
    """V-S."""
    val = monoid.any(
        one(m1.parent).new(bool, mask=m1, **opts) | one(m2.parent).new(bool, **opts)
    ).new(**opts)
    return StructuralMask(val)


def _complement_A_CS_mask_or(m1, m2, opts):
    """~S-CS, ~V-CS, ~CV-CS."""
    val = one(m2.parent).new(bool, mask=~m1, **opts)
    return ComplementedStructuralMask(val)


def _complement_CS_A_mask_or(m1, m2, opts):
    """~CS-S, ~CS-V, ~CS-CV."""
    val = one(m1.parent).new(bool, mask=~m2, **opts)
    return ComplementedStructuralMask(val)


def _complement_A_CV_mask_or(m1, m2, opts):
    """~S-CV, ~V-CV."""
    val = valuene(m2.parent).new(bool, mask=~m1, **opts)
    return ComplementedStructuralMask(val)


def _complement_CV_A_mask_or(m1, m2, opts):
    """~CV-S, ~CV-V."""
    val = valuene(m1.parent).new(bool, mask=~m2, **opts)
    return ComplementedStructuralMask(val)


def _combine_V_V_mask_or(m1, m2, opts):
    """V-V."""
    val = monoid.any(valuene(m1.parent).new(**opts) | valuene(m2.parent).new(**opts)).new(
        bool, **opts
    )
    return StructuralMask(val)


def _complement_CS_CS_mask_or(m1, m2, opts):
    """~CS-CS."""
    val = pair(m1.parent & m2.parent).new(bool, **opts)
    return ComplementedStructuralMask(val)


def _complement_CV_CV_mask_or(m1, m2, opts):
    """~CV-CV."""
    val = valuene(land(m1.parent & m2.parent).new(bool, **opts)).new(**opts)
    return ComplementedStructuralMask(val)


_MASK_OR = {
    # S-S
    (StructuralMask, StructuralMask): _combine_S_S_mask_or,
    # S-V, V-S
    (StructuralMask, ValueMask): _combine_S_SV_mask_or,
    (ValueMask, StructuralMask): _combine_SV_S_mask_or,
    # S-CS, CS-S
    (StructuralMask, ComplementedStructuralMask): _complement_A_CS_mask_or,
    (ComplementedStructuralMask, StructuralMask): _complement_CS_A_mask_or,
    # S-CV, CV-S
    (StructuralMask, ComplementedValueMask): _complement_A_CV_mask_or,
    (ComplementedValueMask, StructuralMask): _complement_CV_A_mask_or,
    # V-V
    (ValueMask, ValueMask): _combine_V_V_mask_or,
    # V-CS, CS-V
    (ValueMask, ComplementedStructuralMask): _complement_A_CS_mask_or,
    (ComplementedStructuralMask, ValueMask): _complement_CS_A_mask_or,
    # V-CV, CV-V
    (ValueMask, ComplementedValueMask): _complement_A_CV_mask_or,
    (ComplementedValueMask, ValueMask): _complement_CV_A_mask_or,
    # CS-CS
    (ComplementedStructuralMask, ComplementedStructuralMask): _complement_CS_CS_mask_or,
    # CS-CV, CV-CS
    (ComplementedStructuralMask, ComplementedValueMask): _complement_CS_A_mask_or,
    (ComplementedValueMask, ComplementedStructuralMask): _complement_A_CS_mask_or,
    # CV-CV
    (ComplementedValueMask, ComplementedValueMask): _complement_CV_CV_mask_or,
}

utils._output_types[StructuralMask] = StructuralMask
utils._output_types[ValueMask] = ValueMask
utils._output_types[ComplementedStructuralMask] = ComplementedStructuralMask
utils._output_types[ComplementedValueMask] = ComplementedValueMask

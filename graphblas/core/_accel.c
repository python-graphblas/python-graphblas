/* Optional accelerator for small GraphBLAS calls.
 *
 * The Python code is the specification, and works without this module. ``accelerate.py`` puts the
 * functions here in front of chosen methods. Each handles the common case of its method, and
 * returns FALLBACK for anything else, before it has changed anything: the wrapper then calls the
 * original Python method with the same arguments. So user-defined types, options, recording,
 * subclasses, and all errors take the Python path. If a GraphBLAS call fails, the Python method
 * makes it again and raises the error, unless the call may have changed an object that existed
 * before (see ``update_failed``).
 *
 * What the C code knows about operators it learned from Python: the first time a method gets an
 * operator with some dtypes, the Python method builds the expression, and a ``Plan`` keeps what
 * it chose (see ``make_plan`` in accelerate.py).
 *
 * This module does not link to GraphBLAS. ``setup`` gets the addresses of the functions that
 * suitesparse_graphblas has loaded.
 */
#define PY_SSIZE_T_CLEAN
#ifndef Py_LIMITED_API
#define Py_LIMITED_API 0x030C0000 /* one binary works for Python 3.12 and later */
#endif
#include <Python.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* What a fast function returns when it leaves the call to the Python method */
#define FALLBACK ((PyObject *)&fallback_marker)
static char fallback_marker;

#ifndef SOURCE_HASH /* of this file, from setup.py. accelerate.py compares it with the file. */
#define SOURCE_HASH 0
#endif

/* The limited API lacks these. All types here are heap types with GC, so ``PyType_GenericAlloc``
 * and ``PyObject_GC_Del`` are what ``tp_alloc`` and ``tp_free`` are. */
#define TYPE_OF(obj) Py_TYPE((PyObject *)(obj))
#define REPLACE(var, val)                                                                         \
    do {                                                                                          \
        PyObject *old_ = (PyObject *)(var);                                                       \
        *(PyObject **)&(var) = (PyObject *)(val);                                                 \
        Py_XDECREF(old_);                                                                         \
    } while (0)

static PyObject *method_type; /* types.MethodType */

static inline PyObject *
call_one(PyObject *func, PyObject *arg)
{
    return PyObject_Vectorcall(func, &arg, 1, NULL);
}

static inline PyObject *
call_method(PyObject *obj, PyObject *name)
{
    return PyObject_VectorcallMethod(name, &obj, 1, NULL);
}

static inline PyObject *
bind(PyObject *func, PyObject *obj)
{
    PyObject *args[2] = {func, obj};
    return PyObject_Vectorcall(method_type, args, 2, NULL);
}

static inline PyObject *
call_descr_get(PyObject *descr, PyObject *obj, PyObject *type)
{
    return ((descrgetfunc)PyType_GetSlot(TYPE_OF(descr), Py_tp_descr_get))(descr, obj, type);
}

/* accelerate.py compares these with GraphBLAS. Errors from -1 to LAST_API_ERROR change nothing. */
typedef int Info;
enum { SUCCESS = 0, NO_VALUE = 1, LAST_API_ERROR = -99 };

/* ------------------------------------------------------------------------------------------- */
/* State. There is one GraphBLAS per process, so one state                                      */

/* The GraphBLAS functions that are called here, with handles as void*. No other place has their
 * parameters, and accelerate.py compares them with what cffi knows (``SIGNATURES``). */
#define VALUE_FUNCTIONS(X, TYPE, type)                                                            \
    X(GrB_Scalar_setElement_##TYPE, (void *, type))                                               \
    X(GrB_Vector_setElement_##TYPE, (void *, type, uint64_t))                                     \
    X(GrB_Matrix_setElement_##TYPE, (void *, type, uint64_t, uint64_t))                           \
    X(GrB_Vector_assign_##TYPE, (void *, void *, void *, type, void *, uint64_t, void *))         \
    X(GrB_Matrix_assign_##TYPE,                                                                   \
      (void *, void *, void *, type, void *, uint64_t, void *, uint64_t, void *))
#define FUNCTIONS(X)                                                                              \
    X(GrB_Scalar_new, (void **, void *))                                                          \
    X(GrB_Vector_new, (void **, void *, uint64_t))                                                \
    X(GrB_Matrix_new, (void **, void *, uint64_t, uint64_t))                                      \
    X(GrB_Scalar_free, (void **))                                                                 \
    X(GrB_Vector_free, (void **))                                                                 \
    X(GrB_Matrix_free, (void **))                                                                 \
    X(GrB_Vector_nvals, (uint64_t *, void *))                                                     \
    X(GrB_Matrix_nvals, (uint64_t *, void *))                                                     \
    X(GrB_Vector_extractElement_Scalar, (void *, void *, uint64_t))                               \
    X(GrB_Matrix_extractElement_Scalar, (void *, void *, uint64_t, uint64_t))                     \
    X(GrB_Vector_dup, (void **, void *))                                                          \
    X(GrB_Matrix_dup, (void **, void *))                                                          \
    X(GrB_Vector_wait, (void *, int))                                                             \
    X(GrB_Matrix_wait, (void *, int))                                                             \
    X(GrB_Vector_assign, (void *, void *, void *, void *, void *, uint64_t, void *))              \
    X(GrB_Matrix_assign,                                                                          \
      (void *, void *, void *, void *, void *, uint64_t, void *, uint64_t, void *))               \
    X(GxB_Vector_iso, (bool *, void *))                                                           \
    X(GxB_Matrix_iso, (bool *, void *))                                                           \
    X(GxB_Vector_Option_get_INT32, (void *, int, int32_t *))                                      \
    X(GxB_Matrix_Option_get_INT32, (void *, int, int32_t *))                                      \
    VALUE_FUNCTIONS(X, BOOL, bool)                                                                \
    VALUE_FUNCTIONS(X, INT64, int64_t)                                                            \
    VALUE_FUNCTIONS(X, FP64, double)
/* These exist for each type, whose name comes last */
#define TYPED_FUNCTIONS(X)                                                                        \
    X(GrB_Scalar_extractElement_, (void *, void *))                                               \
    X(GrB_Vector_extractElement_, (void *, void *, uint64_t))                                     \
    X(GrB_Matrix_extractElement_, (void *, void *, uint64_t, uint64_t))
/* What a Plan calls: a reduction to a Scalar, and the methods with one or two operands. All but
 * ``ToScalar`` have a mask. ``_FUNCTIONS`` in accelerate.py has the names. */
#define PLAN_FUNCTIONS(X)                                                                         \
    X(ToScalar, (void *, void *, void *, void *, void *))                                         \
    X(Unary, (void *, void *, void *, void *, void *, void *))                                    \
    X(Binary, (void *, void *, void *, void *, void *, void *, void *))

#define DECLARE(name, args) static Info(*name) args;
FUNCTIONS(DECLARE)
#undef DECLARE
#define DECLARE(name, args) typedef Info(*name) args;
PLAN_FUNCTIONS(DECLARE)
#undef DECLARE

/* The built-in types, in the order of ``TYPE_NAMES`` */
enum {
    T_BOOL, T_INT8, T_INT16, T_INT32, T_INT64, T_UINT8, T_UINT16, T_UINT32, T_UINT64,
    T_FP32, T_FP64, T_FC32, T_FC64, T_COUNT
};
static const char *const TYPE_NAMES[T_COUNT] = {
    "BOOL", "INT8", "INT16", "INT32", "INT64", "UINT8", "UINT16", "UINT32", "UINT64",
    "FP32", "FP64", "FC32", "FC64"};
static const unsigned char TYPE_SIZES[T_COUNT] = {1, 1, 2, 4, 8, 1, 2, 4, 8, 4, 8, 8, 16};

typedef void (*AnyFunction)(void); /* of a Plan */
static struct {
    PyObject *dtype; /* NULL if this GraphBLAS or backend does not have the type */
    PyObject *ctype; /* cffi type of a pointer to a value */
    void *grb;       /* GrB_Type */
#define DECLARE(name, args) Info(*name) args;
    TYPED_FUNCTIONS(DECLARE)
#undef DECLARE
} types[T_COUNT];

enum { K_UNKNOWN, K_SCALAR, K_VECTOR, K_MATRIX, K_TRANSPOSED };

static PyTypeObject *Handle_Type, *Index_Type, *Method_Type, *ClassMethod_Type, *Property_Type;
static PyTypeObject *Plan_Type, *Updater_Type;

/* From ``setup`` in accelerate.py */
static PyTypeObject *cdata_base;
static PyObject *ffi_new, *ct_voidp, *ct_handles[4]; /* by kind */
static char *(*cffi_to_c_pointer)(PyObject *, PyObject *);

/* From ``install`` in accelerate.py, by their names there */
#define OBJECTS(X)                                                                                \
    X(PyTypeObject, Scalar) X(PyTypeObject, Vector) X(PyTypeObject, Matrix)                       \
    X(PyObject, index_dtype) X(PyObject, dtypes_by_key)                                           \
    X(PyObject, base_vars) X(PyObject, get_recorder)                                              \
    X(PyTypeObject, TransposedMatrix) X(PyTypeObject, ScalarIndexExpr)                            \
    X(PyTypeObject, np_integer) X(PyObject, make_resolver) X(PyObject, config)                    \
    X(PyObject, sole) X(PyObject, finish_pending)                                                 \
    X(PyTypeObject, VectorExpression) X(PyTypeObject, MatrixExpression)                           \
    X(PyTypeObject, ScalarExpression) X(PyObject, make_plan)                                      \
    X(PyTypeObject, Updater) X(PyObject, make_accum) X(PyObject, check_status)                    \
    X(PyObject, replace_)
#define DECLARE(type, name) static type *name;
OBJECTS(DECLARE)
#undef DECLARE
static int is_cscalar_default, is_cscalar_if_none; /* what ``is_cscalar=None`` means */
static int GxB_SPARSITY_STATUS, GxB_FORMAT;
static PyTypeObject *ss_types[2]; /* of a Vector and a Matrix; None on the vanilla backend */
static PyTypeObject *infix_types[3][2]; /* [method][is_matrix] */
static void *descriptors[32]; /* see ``descriptor_index`` */
static PyTypeObject *mask_types[2][2]; /* [is_complement][is_structure] */
static void *GrB_ALL;
static int GrB_MATERIALIZE, assign_checks;

/* The strings ``str_*`` */
#define STRINGS(X)                                                                                \
    X(ndim) X(gb_obj) X(name) X(is_cscalar) X(_name_counter) X(_prev_recorder)                    \
    X(dtype) X(size) X(nrows) X(ncols)                                                            \
    X(config) X(autocompute) X(resolved_indexes) X(_value)                                        \
    X(mxv) X(vxm) X(new)                                                                          \
    X(mask) X(accum) X(replace) X(input_mask)
#define DECLARE(name) static PyObject *str_##name;
STRINGS(DECLARE)
#undef DECLARE

/* Offsets of the ``__slots__`` of Python classes, whose objects are made or read here */
#define SLOTS(X)                                                                                  \
    X(transposed, _matrix) X(vss, _parent) X(mss, _parent)                                        \
    X(expr, method_name) X(expr, cfunc_name) X(expr, args) X(expr, at) X(expr, bt) X(expr, op)    \
    X(expr, expr_repr) X(expr, dtype) X(expr, _value) X(expr, _right_literal) X(expr, _plan)      \
    X(vexpr, _size) X(mexpr, _nrows) X(mexpr, _ncols)                                             \
    X(sexpr, _is_cscalar) X(sexpr, _scalar_as_vector)                                             \
    X(infix, left) X(infix, right) X(infix, _expr) X(vinfix, _size) X(minfix, _nrows)             \
    X(minfix, _ncols) X(vmatmul, method_name)                                                     \
    X(mask, parent)
#define DECLARE(owner, name) static Py_ssize_t owner##_##name;
SLOTS(DECLARE)
#undef DECLARE
#define SLOT(obj, offset) (*(PyObject **)((char *)(obj) + (offset)))

/* Whether a Recorder is active, as ``base._is_recording``. This runs no Python code, so there is no
 * signal handler whose exception could get lost here. */
static int may_record; /* whether there ever was a Recorder */

static int
recording(void)
{
    if (!may_record)
        return 0;
    PyObject *previous = PyDict_GetItemWithError(base_vars, str__prev_recorder); /* borrowed */
    PyObject *rv = previous == NULL ? NULL : call_one(get_recorder, previous);
    if (rv == NULL) {
        PyErr_Clear(); /* out of memory; let Python find out */
        return 1;
    }
    Py_DECREF(rv);
    return rv != Py_None;
}

/* ------------------------------------------------------------------------------------------- */
/* Values                                                                                       */

typedef union {
    void *handle;
    bool b;
    int8_t i8;
    int16_t i16;
    int32_t i32;
    int64_t i64;
    uint8_t u8;
    uint16_t u16;
    uint32_t u32;
    uint64_t u64;
    float f32;
    double f64;
    float fc32[2];
    double fc64[2];
} Store;

static PyObject *
value_to_python(int code, const Store *x)
{
    switch (code) {
    case T_BOOL: return PyBool_FromLong(x->b);
    case T_INT8: return PyLong_FromLong(x->i8);
    case T_INT16: return PyLong_FromLong(x->i16);
    case T_INT32: return PyLong_FromLong(x->i32);
    case T_INT64: return PyLong_FromLongLong(x->i64);
    case T_UINT8: return PyLong_FromLong(x->u8);
    case T_UINT16: return PyLong_FromLong(x->u16);
    case T_UINT32: return PyLong_FromUnsignedLong(x->u32);
    case T_UINT64: return PyLong_FromUnsignedLongLong(x->u64);
    case T_FP32: return PyFloat_FromDouble(x->f32);
    case T_FP64: return PyFloat_FromDouble(x->f64);
    case T_FC32: return PyComplex_FromDoubles(x->fc32[0], x->fc32[1]);
    case T_FC64: return PyComplex_FromDoubles(x->fc64[0], x->fc64[1]);
    }
    PyErr_SetString(PyExc_SystemError, "unknown type");
    return NULL;
}

/* The code of a built-in DataType; -1 for a UDT, or anything else */
static inline int
type_code(PyObject *dtype)
{
    if (dtype == NULL)
        return -1;
    if (dtype == types[T_FP64].dtype)
        return T_FP64;
    for (int i = 0; i < T_COUNT; i++)
        if (dtype == types[i].dtype)
            return i;
    return dtype == index_dtype ? T_UINT64 : -1;
}

/* Get a size, such as ``v._size``. Return 0 if it is not a plain int in range. */
static inline int
get_size(PyObject *obj, uint64_t *size)
{
    if (obj == NULL || !PyLong_CheckExact(obj))
        return 0;
    long long val = PyLong_AsLongLong(obj);
    if (val < 0) {
        PyErr_Clear();
        return 0;
    }
    *size = (uint64_t)val;
    return 1;
}

static inline int
same_size(PyObject *x, PyObject *y)
{
    uint64_t a, b;
    return x == y ? x != NULL : get_size(x, &a) && get_size(y, &b) && a == b;
}

/* Get an index in range from an int or a NumPy integer, not a bool. Return 0 for others. */
static inline int
get_index(PyObject *key, PyObject *size, int64_t *index)
{
    uint64_t n;
    long long i;
    if (!get_size(size, &n))
        return 0;
    if (PyLong_CheckExact(key))
        i = PyLong_AsLongLong(key);
    else if (PyObject_TypeCheck(key, np_integer)) {
        PyObject *val = PyNumber_Index(key);
        if (val == NULL) {
            PyErr_Clear();
            return 0;
        }
        i = PyLong_AsLongLong(val);
        Py_DECREF(val);
    }
    else
        return 0;
    if (i == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        return 0;
    }
    if (i < 0)
        i += (long long)n;
    if (i < 0 || (uint64_t)i >= n)
        return 0;
    *index = i;
    return 1;
}

/* Get the ``name`` keyword, if there are no others */
static inline int
only_name(PyObject *kwnames, PyObject *const *values, PyObject **name)
{
    if (kwnames != NULL) {
        if (PyTuple_Size(kwnames) != 1 || PyTuple_GetItem(kwnames, 0) != str_name)
            return 0;
        if (values[0] != Py_None)
            *name = values[0];
    }
    return 1;
}

/* ------------------------------------------------------------------------------------------- */
/* Handle: the base class of BaseType, so of Scalar, Vector and Matrix                          */

/* Python reads ``gb_obj`` and ``name`` all the time, so they are plain slots, which CPython reads
 * fast. They are NULL until they are used: ``__getattr__`` makes them then. Python also writes them
 * without a call here, so ``where`` is only right for the ``gb_obj`` in ``seen``. */
typedef struct {
    PyObject_HEAD
    void *where;      /* the handle or C scalar in the memory of ``seen``; NULL: ask Python */
    Store store;      /* the handle or C scalar of an object made here, if ``has_store`` */
    PyObject *gb_obj; /* a cffi pointer to the handle, or DeletedEntries */
    PyObject *seen;
    PyObject *dtype;
    PyObject *name;
    PyObject *number; /* of a generated name */
    PyObject *parent; /* ``_parent`` */
    PyObject *a;      /* ``_size``, ``_nrows`` or ``_empty`` */
    PyObject *b;      /* ``_ncols`` or ``_is_cscalar`` */
    PyObject *weakrefs;
    char kind;
    char has_store;   /* until Python uses ``gb_obj`` */
} Handle;

static inline int
handle_kind(Handle *self)
{
    if (self->kind == K_UNKNOWN) {
        PyObject *ndim = PyObject_GetAttr((PyObject *)TYPE_OF(self), str_ndim);
        long val = ndim == NULL ? -1 : PyLong_AsLong(ndim);
        Py_XDECREF(ndim);
        PyErr_Clear();
        if (val >= 0 && val <= 2)
            self->kind = (char)(K_SCALAR + val);
    }
    return self->kind;
}

/* The address in a cffi pointer; NULL if it is NULL, or not a cffi object */
static void *
cdata_address(PyObject *cdata)
{
    if (cdata_base == NULL || !PyObject_TypeCheck(cdata, cdata_base))
        return NULL;
    void *rv = cffi_to_c_pointer(cdata, ct_voidp);
    if (rv == NULL)
        PyErr_Clear();
    return rv;
}

static void
free_handle(int kind, void **where)
{
    Info (*func)(void **) = kind == K_VECTOR   ? GrB_Vector_free
                            : kind == K_MATRIX ? GrB_Matrix_free
                            : kind == K_SCALAR ? GrB_Scalar_free
                                               : NULL;
    if (func == NULL || where == NULL || *where == NULL)
        return;
    if (kind == K_SCALAR)
        func(where);
    else {
        Py_BEGIN_ALLOW_THREADS
        func(where);
        Py_END_ALLOW_THREADS
    }
}

/* Free the handle in ``store``, which nobody else can have */
static void
drop_store(Handle *self)
{
    void *handle = self->store.handle;
    int has_store = self->has_store;
    self->has_store = 0;
    if (has_store && !(self->kind == K_SCALAR && self->b == Py_True))
        free_handle(self->kind, &handle);
}

/* Python has set ``gb_obj`` since the last time */
static void
look_at_gb_obj(Handle *self)
{
    self->where = cdata_address(self->gb_obj);
    REPLACE(self->seen, Py_NewRef(self->gb_obj));
    drop_store(self);
}

/* Where the handle (or the value of a C scalar) is, or NULL if only Python knows */
static inline void *
handle_where(Handle *self)
{
    if (self->gb_obj == NULL)
        return self->has_store ? &self->store : NULL;
    if (self->gb_obj != self->seen)
        look_at_gb_obj(self);
    return self->where;
}

/* The GraphBLAS object, or NULL */
static inline void *
get_handle(Handle *self)
{
    void **where = handle_where(self);
    return where == NULL ? NULL : *where;
}

static inline int
is_same_name(PyObject *name, PyObject *interned)
{
    return name == interned || (PyUnicode_Check(name) && PyUnicode_Compare(name, interned) == 0);
}

static PyObject *
missing(const char *name)
{
    PyErr_SetString(PyExc_AttributeError, name);
    return NULL;
}

/* Move what is in ``store`` to memory of cffi, so that no pointer outlives what it points to */
static PyObject *
make_gb_obj(Handle *self)
{
    size_t size = sizeof(void *);
    PyObject *ctype = ct_handles[(int)self->kind];
    if (self->kind == K_SCALAR && self->b == Py_True) {
        int code = type_code(self->dtype);
        if (code < 0)
            return missing("gb_obj");
        size = TYPE_SIZES[code];
        ctype = types[code].ctype;
    }
    PyObject *cdata = call_one(ffi_new, ctype);
    if (cdata == NULL)
        return NULL;
    void *where = cdata_address(cdata);
    if (where == NULL) {
        Py_DECREF(cdata);
        PyErr_SetString(PyExc_SystemError, "no address in cffi pointer");
        return NULL;
    }
    memcpy(where, &self->store, size);
    self->has_store = 0;
    self->where = where;
    REPLACE(self->seen, Py_NewRef(cdata));
    REPLACE(self->gb_obj, cdata);
    return Py_NewRef(cdata);
}

/* ``__getattr__(name)``, which Python calls for an attribute that it does not find */
static PyObject *
handle_getattr(PyObject *op, PyObject *name)
{
    Handle *self = (Handle *)op;
    if (self->gb_obj == NULL && self->has_store && is_same_name(name, str_gb_obj))
        return make_gb_obj(self);
    if (self->name == NULL && self->number != NULL && is_same_name(name, str_name)) {
        PyObject *rv = PyUnicode_FromFormat("%c_%S", " svM"[(int)self->kind], self->number);
        if (rv == NULL)
            return NULL;
        Py_CLEAR(self->number);
        REPLACE(self->name, Py_NewRef(rv));
        return rv;
    }
    return PyObject_GenericGetAttr(op, name); /* it raises */
}

/* The parent stays, since it says that the handle is not ours to free. It cannot be all of a
 * cycle: that also needs the ``__dict__`` of a subclass, which is cleared. */
static int
handle_clear(PyObject *op)
{
    Handle *self = (Handle *)op;
    Py_CLEAR(self->dtype);
    Py_CLEAR(self->name);
    Py_CLEAR(self->number);
    Py_CLEAR(self->seen);
    return 0;
}

static int
handle_traverse(PyObject *op, visitproc visit, void *arg)
{
    Handle *self = (Handle *)op;
    Py_VISIT(TYPE_OF(op));
    Py_VISIT(self->gb_obj);
    Py_VISIT(self->seen);
    Py_VISIT(self->dtype);
    Py_VISIT(self->name);
    Py_VISIT(self->number);
    Py_VISIT(self->parent);
    Py_VISIT(self->a);
    Py_VISIT(self->b);
    return 0;
}

static void
handle_dealloc(PyObject *op)
{
    Handle *self = (Handle *)op;
    PyTypeObject *type = TYPE_OF(op);
    PyObject_GC_UnTrack(op);
    if (self->weakrefs != NULL)
        PyObject_ClearWeakRefs(op);
    PyObject *exc = PyErr_GetRaisedException();
    int kind = handle_kind(self);
    if (self->gb_obj != NULL)
        drop_store(self);
    int is_cscalar = kind == K_SCALAR && (self->b == NULL || PyObject_IsTrue(self->b));
    if ((self->parent == NULL || self->parent == Py_None) && !is_cscalar) {
        void **where = handle_where(self);
        PyObject *inner = NULL;
        if (where == NULL && self->gb_obj != NULL) {
            /* ``DeletedEntries`` holds the pointer */
            inner = PyObject_GetAttr(self->gb_obj, str_gb_obj);
            if (inner != NULL)
                where = cdata_address(inner);
            PyErr_Clear();
        }
        free_handle(kind, where);
        Py_XDECREF(inner);
    }
    PyErr_SetRaisedException(exc);
    handle_clear(op);
    Py_CLEAR(self->gb_obj);
    Py_CLEAR(self->parent);
    Py_CLEAR(self->a);
    Py_CLEAR(self->b);
    PyObject_GC_Del(op);
    Py_DECREF(type);
}

static PyMemberDef handle_members[] = {
    {"gb_obj", Py_T_OBJECT_EX, offsetof(Handle, gb_obj), 0, NULL},
    {"dtype", Py_T_OBJECT_EX, offsetof(Handle, dtype), 0, NULL},
    {"name", Py_T_OBJECT_EX, offsetof(Handle, name), 0, NULL},
    {"__weaklistoffset__", Py_T_PYSSIZET, offsetof(Handle, weakrefs), Py_READONLY, NULL},
    {NULL}};
static PyMethodDef handle_methods[] = {
    {"__getattr__", handle_getattr, METH_O, "Make ``gb_obj`` or ``name`` when it is first used."},
    {NULL}};
static PyType_Slot handle_slots[] = {
    {Py_tp_doc, "Holds a GraphBLAS object, and frees it."},
    {Py_tp_dealloc, handle_dealloc},
    {Py_tp_traverse, handle_traverse},
    {Py_tp_clear, handle_clear},
    {Py_tp_members, handle_members},
    {Py_tp_methods, handle_methods},
    {0, NULL}};
static PyType_Spec handle_spec = {
    .name = "graphblas.core._accel.Handle",
    .basicsize = sizeof(Handle),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_GC,
    .slots = handle_slots};

/* The attributes that only some of the classes have. The Python classes take the descriptors. */
static PyMemberDef class_members[] = {
    {"_size", Py_T_OBJECT_EX, offsetof(Handle, a), 0, NULL},
    {"_nrows", Py_T_OBJECT_EX, offsetof(Handle, a), 0, NULL},
    {"_ncols", Py_T_OBJECT_EX, offsetof(Handle, b), 0, NULL},
    {"_empty", Py_T_OBJECT_EX, offsetof(Handle, a), 0, NULL},
    {"_is_cscalar", Py_T_OBJECT_EX, offsetof(Handle, b), 0, NULL},
    {"_parent", Py_T_OBJECT_EX, offsetof(Handle, parent), 0, NULL},
    {NULL}};

/* Make a Scalar, Vector or Matrix, which owns ``handle``. A NULL ``name`` generates one. */
static PyObject *
new_handle(int kind, void *handle, PyObject *dtype, PyObject *a, PyObject *b, PyObject *name)
{
    PyTypeObject *type = kind == K_VECTOR ? Vector : kind == K_MATRIX ? Matrix : Scalar;
    PyObject *number = NULL;
    if (name == NULL) {
        PyObject *counter = PyObject_GetAttr((PyObject *)type, str__name_counter);
        if (counter == NULL)
            goto error;
        number = PyIter_Next(counter);
        Py_DECREF(counter);
        if (number == NULL)
            goto error;
    }
    Handle *self = (Handle *)PyType_GenericAlloc(type, 0);
    if (self == NULL)
        goto error;
    self->kind = (char)kind;
    self->store.handle = handle;
    self->has_store = 1;
    self->dtype = Py_NewRef(dtype);
    self->name = Py_XNewRef(name);
    self->number = number;
    self->a = Py_XNewRef(a);
    self->b = Py_XNewRef(b);
    if (kind != K_SCALAR)
        self->parent = Py_NewRef(Py_None);
    return (PyObject *)self;
error:
    Py_XDECREF(number);
    free_handle(kind, &handle);
    return NULL;
}

/* Make a C scalar from ``value``, or an empty one if it is NULL */
static PyObject *
new_cscalar(PyObject *dtype, const Store *value, PyObject *name)
{
    PyObject *rv =
        new_handle(K_SCALAR, NULL, dtype, value == NULL ? Py_True : Py_False, Py_True, name);
    if (rv != NULL && value != NULL)
        ((Handle *)rv)->store = *value;
    return rv;
}

/* A Vector, Matrix or TransposedMatrix with a built-in dtype */
typedef struct {
    Handle *obj; /* the Matrix of a TransposedMatrix; borrowed */
    PyObject *nrows, *ncols; /* borrowed */
    int kind, code;
} Operand;

static inline int
get_operand(PyObject *x, Operand *rv)
{
    PyTypeObject *type = TYPE_OF(x);
    rv->obj = (Handle *)x;
    if (type == Vector) {
        rv->kind = K_VECTOR;
        rv->nrows = rv->ncols = rv->obj->a;
    }
    else if (type == Matrix) {
        rv->kind = K_MATRIX;
        rv->nrows = rv->obj->a;
        rv->ncols = rv->obj->b;
    }
    else if (type == TransposedMatrix) {
        x = SLOT(x, transposed__matrix);
        if (x == NULL || TYPE_OF(x) != Matrix)
            return 0;
        rv->obj = (Handle *)x;
        rv->kind = K_TRANSPOSED;
        rv->nrows = rv->obj->b;
        rv->ncols = rv->obj->a;
    }
    else
        return 0;
    rv->code = type_code(rv->obj->dtype);
    return rv->code >= 0 && rv->nrows != NULL && rv->ncols != NULL;
}

/* ------------------------------------------------------------------------------------------- */
/* Reads. See ``_sole`` and ``_finish_pending`` in base.py                                      */

static PyObject *sole_seen;        /* the last ``_sole[0]`` */
static unsigned long sole_ident;   /* its value, or 0 */
static long unlocked_reads;        /* those of the first thread that run now; under the GIL */

static inline int
is_sole_thread(void)
{
    PyObject *now = PyList_GetItem(sole, 0); /* borrowed */
    if (now != sole_seen) {
        sole_ident = now == NULL || now == Py_None ? 0 : PyLong_AsUnsignedLong(now);
        PyErr_Clear();
        REPLACE(sole_seen, Py_XNewRef(now));
    }
    return sole_ident != 0 && sole_ident == PyThread_get_thread_ident();
}

/* Begin to read ``n`` objects, of which some may be NULL. Return what ``end_read`` needs, or -1
 * with an exception.
 * No Python code may run between this and the release of the GIL for the C call, so a second
 * thread sees each read of the first in ``unlocked_reads`` (``_wait_for_reads``). */
static inline int
begin_read(PyObject *const *objs, int n)
{
    if (!is_sole_thread()) {
        PyObject *arg = PyTuple_New(n);
        if (arg == NULL)
            return -1;
        for (int i = 0; i < n; i++)
            PyTuple_SetItem(arg, i, Py_NewRef(objs[i] == NULL ? Py_None : objs[i]));
        PyObject *rv = call_one(finish_pending, arg);
        Py_DECREF(arg);
        if (rv == NULL)
            return -1;
        Py_DECREF(rv);
        if (!is_sole_thread())
            return 0;
    }
    unlocked_reads++;
    return 1;
}

static inline void
end_read(int is_unlocked)
{
    unlocked_reads -= is_unlocked;
}

/* Make a C call that reads one object */
#define READ(info, obj, call)                                                                     \
    do {                                                                                          \
        int is_unlocked = begin_read(&obj, 1);                                                    \
        if (is_unlocked < 0)                                                                      \
            return NULL;                                                                          \
        Py_BEGIN_ALLOW_THREADS                                                                    \
        info = call;                                                                              \
        Py_END_ALLOW_THREADS                                                                      \
        end_read(is_unlocked);                                                                    \
    } while (0)

/* ------------------------------------------------------------------------------------------- */
/* Index: the base class of AmbiguousAssignOrExtract, so of ``v[i]`` and ``A[i, j]``             */

/* ``resolved_indexes`` and ``_value`` are plain slots that are NULL until they are used; see
 * ``Handle``. ``i`` and ``j`` are the index only as long as Python has not set another. */
typedef struct {
    PyObject_HEAD
    PyObject *parent;
    PyObject *resolver;      /* ``resolved_indexes`` */
    PyObject *made_resolver; /* the one that was made here */
    PyObject *value;         /* ``_value`` */
    PyObject *weakrefs;
    PyObject *nrows, *ncols; /* the shape of the parent when it was indexed */
    int64_t i, j;
    Store store;
    char is_made_here;
    char has_value;          /* 1 if ``store`` has the value, 2 if there is none; 0: not read */
    char code;
} Index;

static inline int
has_index(Index *self)
{
    return self->is_made_here
           && (self->resolver == self->made_resolver || self->resolver == NULL);
}

static int
index_traverse(PyObject *op, visitproc visit, void *arg)
{
    Index *self = (Index *)op;
    Py_VISIT(TYPE_OF(op));
    Py_VISIT(self->parent);
    Py_VISIT(self->resolver);
    Py_VISIT(self->made_resolver);
    Py_VISIT(self->value);
    return 0;
}

static int
index_clear(PyObject *op)
{
    Index *self = (Index *)op;
    Py_CLEAR(self->parent);
    Py_CLEAR(self->resolver);
    Py_CLEAR(self->made_resolver);
    Py_CLEAR(self->value);
    return 0;
}

static void
index_dealloc(PyObject *op)
{
    Index *self = (Index *)op;
    PyTypeObject *type = TYPE_OF(op);
    PyObject_GC_UnTrack(op);
    if (self->weakrefs != NULL)
        PyObject_ClearWeakRefs(op);
    index_clear(op);
    Py_CLEAR(self->nrows);
    Py_CLEAR(self->ncols);
    PyObject_GC_Del(op);
    Py_DECREF(type);
}

static PyObject *
make_resolved_indexes(Index *self)
{
    PyObject *rv = self->ncols == NULL
                       ? PyObject_CallFunction(make_resolver, "OLO", self->parent,
                                               (long long)self->i, self->nrows)
                       : PyObject_CallFunction(make_resolver, "OLOLO", self->parent,
                                               (long long)self->i, self->nrows, (long long)self->j,
                                               self->ncols);
    if (rv == NULL)
        return NULL;
    REPLACE(self->made_resolver, Py_NewRef(rv));
    REPLACE(self->resolver, Py_NewRef(rv));
    return rv;
}

/* ``__getattr__(name)``, which Python calls for an attribute that it does not find */
static PyObject *
index_getattr(PyObject *op, PyObject *name)
{
    Index *self = (Index *)op;
    if (self->is_made_here && self->parent != NULL) {
        if (self->resolver == NULL && self->made_resolver == NULL
            && is_same_name(name, str_resolved_indexes))
            return make_resolved_indexes(self);
        if (self->value == NULL && is_same_name(name, str__value)) {
            PyObject *rv = self->has_value == 0
                               ? Py_NewRef(Py_None)
                               : new_cscalar(types[(int)self->code].dtype,
                                             self->has_value == 1 ? &self->store : NULL, NULL);
            if (rv != NULL)
                REPLACE(self->value, Py_NewRef(rv));
            return rv;
        }
    }
    return PyObject_GenericGetAttr(op, name); /* it raises */
}

static PyMemberDef index_members[] = {
    {"parent", Py_T_OBJECT_EX, offsetof(Index, parent), 0, NULL},
    {"resolved_indexes", Py_T_OBJECT_EX, offsetof(Index, resolver), 0, NULL},
    {"_value", Py_T_OBJECT_EX, offsetof(Index, value), 0, NULL},
    {"__weaklistoffset__", Py_T_PYSSIZET, offsetof(Index, weakrefs), Py_READONLY, NULL},
    {NULL}};
static PyMethodDef index_methods[] = {
    {"__getattr__", index_getattr, METH_O,
     "Make ``resolved_indexes`` or ``_value`` when it is first used."},
    {NULL}};
static PyType_Slot index_slots[] = {
    {Py_tp_doc, "An object and an index into it."},
    {Py_tp_dealloc, index_dealloc},
    {Py_tp_traverse, index_traverse},
    {Py_tp_clear, index_clear},
    {Py_tp_members, index_members},
    {Py_tp_methods, index_methods},
    {0, NULL}};
static PyType_Spec index_spec = {
    .name = "graphblas.core._accel.Index",
    .basicsize = sizeof(Index),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_GC,
    .slots = index_slots};

/* ------------------------------------------------------------------------------------------- */
/* Wrappers: a fast function in front of a Python method, classmethod or property               */

typedef struct Wrapper Wrapper;
typedef PyObject *(*FastFunction)(Wrapper *, PyObject *const *, Py_ssize_t, PyObject *);
typedef PyObject *(*FastGetter)(Wrapper *, PyObject *);

struct Wrapper {
    PyObject_HEAD
    vectorcallfunc vectorcall;
    PyObject *fallback; /* the Python function, classmethod or property */
    PyObject *bound;    /* ClassMethod: what ``owner.name`` is */
    PyObject *owner;    /* the class; others, also subclasses, use ``fallback``. NULL for any */
    PyObject *extra;    /* what the function needs, such as the default of an argument */
    FastFunction function;
    FastGetter getter;
    int arg;
};

static int
wrapper_traverse(PyObject *op, visitproc visit, void *arg)
{
    Py_VISIT(TYPE_OF(op));
    Py_VISIT(((Wrapper *)op)->fallback);
    Py_VISIT(((Wrapper *)op)->bound);
    Py_VISIT(((Wrapper *)op)->owner);
    Py_VISIT(((Wrapper *)op)->extra);
    return 0;
}

static int
wrapper_clear(PyObject *op)
{
    Py_CLEAR(((Wrapper *)op)->fallback);
    Py_CLEAR(((Wrapper *)op)->bound);
    Py_CLEAR(((Wrapper *)op)->owner);
    Py_CLEAR(((Wrapper *)op)->extra);
    return 0;
}

static void
wrapper_dealloc(PyObject *op)
{
    PyTypeObject *type = TYPE_OF(op);
    PyObject_GC_UnTrack(op);
    wrapper_clear(op);
    PyObject_GC_Del(op);
    Py_DECREF(type);
}

static PyObject *
wrapper_vectorcall(PyObject *op, PyObject *const *args, size_t nargsf, PyObject *kwnames)
{
    Wrapper *self = (Wrapper *)op;
    Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
    /* ``Vector.reduce(A, op)`` with a Matrix must raise as in Python, and leave no Plan */
    if (self->owner == NULL || (nargs > 0 && (PyObject *)TYPE_OF(args[0]) == self->owner)) {
        PyObject *rv = self->function(self, args, nargs, kwnames);
        if (rv != FALLBACK)
            return rv;
    }
    return PyObject_Vectorcall(self->fallback, args, nargsf, kwnames);
}

static PyObject *
method_get(PyObject *op, PyObject *obj, PyObject *type)
{
    if (obj == NULL || obj == Py_None)
        return Py_NewRef(op);
    return bind(op, obj);
}

static PyObject *
classmethod_get(PyObject *op, PyObject *obj, PyObject *type)
{
    Wrapper *self = (Wrapper *)op;
    if (type == self->owner)
        return Py_NewRef(self->bound);
    return call_descr_get(self->fallback, obj, type);
}

static PyObject *
property_get(PyObject *op, PyObject *obj, PyObject *type)
{
    Wrapper *self = (Wrapper *)op;
    if (obj == NULL || obj == Py_None)
        return Py_NewRef(op);
    if (self->owner == NULL || (PyObject *)TYPE_OF(obj) == self->owner) {
        PyObject *rv = self->getter(self, obj);
        if (rv != FALLBACK)
            return rv;
    }
    return call_descr_get(self->fallback, obj, type);
}

static int
property_set(PyObject *op, PyObject *obj, PyObject *val)
{
    PyObject *fallback = ((Wrapper *)op)->fallback;
    return ((descrsetfunc)PyType_GetSlot(TYPE_OF(fallback), Py_tp_descr_set))(fallback, obj, val);
}

/* ``__doc__``, ``__name__``, ``fget`` and so on are those of the Python method */
static PyObject *
wrapper_getattro(PyObject *op, PyObject *name)
{
    PyObject *fallback = ((Wrapper *)op)->fallback;
    if (PyUnicode_CompareWithASCIIString(name, "__wrapped__") == 0)
        return Py_NewRef(fallback);
    if (PyUnicode_CompareWithASCIIString(name, "__class__") == 0)
        return PyObject_GenericGetAttr(op, name);
    return PyObject_GetAttr(fallback, name);
}

static PyMemberDef method_members[] = {
    {"__vectorcalloffset__", Py_T_PYSSIZET, offsetof(Wrapper, vectorcall), Py_READONLY, NULL},
    {NULL}};
static PyType_Slot method_slots[] = {
    {Py_tp_dealloc, wrapper_dealloc},
    {Py_tp_traverse, wrapper_traverse},
    {Py_tp_clear, wrapper_clear},
    {Py_tp_getattro, wrapper_getattro},
    {Py_tp_descr_get, method_get},
    {Py_tp_call, PyVectorcall_Call},
    {Py_tp_members, method_members},
    {0, NULL}};
static PyType_Spec method_spec = {
    .name = "graphblas.core._accel.Method",
    .basicsize = sizeof(Wrapper),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_HAVE_VECTORCALL
             | Py_TPFLAGS_METHOD_DESCRIPTOR | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = method_slots};
static PyType_Slot classmethod_slots[] = {
    {Py_tp_dealloc, wrapper_dealloc},
    {Py_tp_traverse, wrapper_traverse},
    {Py_tp_clear, wrapper_clear},
    {Py_tp_getattro, wrapper_getattro},
    {Py_tp_descr_get, classmethod_get},
    {0, NULL}};
static PyType_Spec classmethod_spec = {
    .name = "graphblas.core._accel.ClassMethod",
    .basicsize = sizeof(Wrapper),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = classmethod_slots};
static PyType_Slot property_slots[] = {
    {Py_tp_dealloc, wrapper_dealloc},
    {Py_tp_traverse, wrapper_traverse},
    {Py_tp_clear, wrapper_clear},
    {Py_tp_getattro, wrapper_getattro},
    {Py_tp_descr_get, property_get},
    {Py_tp_descr_set, property_set},
    {0, NULL}};
static PyType_Spec property_spec = {
    .name = "graphblas.core._accel.Property",
    .basicsize = sizeof(Wrapper),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = property_slots};

/* ------------------------------------------------------------------------------------------- */
/* Scalars and elements                                                                         */

/* The number in ``value`` as a type that needs no conversion. Return -1 for anything else. */
static int
exact_value(PyObject *value, Store *x)
{
    if (PyFloat_CheckExact(value)) {
        x->f64 = PyFloat_AsDouble(value);
        return T_FP64;
    }
    if (PyBool_Check(value)) {
        x->b = value == Py_True;
        return T_BOOL;
    }
    if (PyLong_CheckExact(value)) {
        int overflow;
        x->i64 = PyLong_AsLongLongAndOverflow(value, &overflow);
        return overflow ? -1 : T_INT64;
    }
    return -1;
}

static Info
set_scalar(void *handle, int code, const Store *x)
{
    switch (code) {
    case T_FP64: return GrB_Scalar_setElement_FP64(handle, x->f64);
    case T_BOOL: return GrB_Scalar_setElement_BOOL(handle, x->b);
    case T_INT64: return GrB_Scalar_setElement_INT64(handle, x->i64);
    }
    return -1;
}

/* Scalar.from_value(value, dtype=None, *, is_cscalar=False, name=None) */
static PyObject *
scalar_from_value(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    Store x;
    PyObject *name = NULL;
    int is_cscalar = is_cscalar_default;
    if (nargs < 1 || nargs > 2 || recording())
        return FALLBACK;
    int code = exact_value(args[0], &x);
    if (code < 0)
        return FALLBACK;
    if (nargs == 2 && args[1] != Py_None && args[1] != types[code].dtype)
        return FALLBACK;
    Py_ssize_t nkw = kwnames == NULL ? 0 : PyTuple_Size(kwnames);
    for (Py_ssize_t i = 0; i < nkw; i++) {
        PyObject *key = PyTuple_GetItem(kwnames, i), *val = args[nargs + i];
        if (key == str_name) {
            if (val != Py_None)
                name = val;
        }
        else if (key == str_is_cscalar && (val == Py_False || val == Py_True || val == Py_None))
            is_cscalar = val == Py_None ? is_cscalar_if_none : val == Py_True;
        else
            return FALLBACK;
    }
    PyObject *dtype = types[code].dtype;
    if (is_cscalar)
        return new_cscalar(dtype, &x, name);
    void *handle = NULL;
    if (GrB_Scalar_new(&handle, types[code].grb) != SUCCESS)
        return FALLBACK;
    if (set_scalar(handle, code, &x) != SUCCESS) {
        GrB_Scalar_free(&handle);
        return FALLBACK;
    }
    return new_handle(K_SCALAR, handle, dtype, NULL, Py_False, name);
}

/* Scalar.value */
static PyObject *
scalar_value(Wrapper *w, PyObject *obj)
{
    Handle *self = (Handle *)obj;
    if (TYPE_OF(obj) != Scalar || recording())
        return FALLBACK;
    int code = type_code(self->dtype);
    void *where = code < 0 ? NULL : handle_where(self);
    if (where == NULL)
        return FALLBACK;
    if (self->b == Py_True) {
        if (self->a == Py_True)
            Py_RETURN_NONE;
        return self->a == Py_False ? value_to_python(code, where) : FALLBACK;
    }
    void *handle = *(void **)where;
    if (self->b != Py_False || handle == NULL)
        return FALLBACK;
    Store x;
    Info info = types[code].GrB_Scalar_extractElement_(&x, handle);
    if (info == NO_VALUE)
        Py_RETURN_NONE;
    return info == SUCCESS ? value_to_python(code, &x) : FALLBACK;
}

/* Read ``v[i]`` or ``A[i, j]`` into ``x``. Return NULL if ``*info`` says how it went. */
static PyObject *
extract(PyObject *parent, int64_t i, int64_t j, int *code, Store *x, Info *info)
{
    Handle *obj = (Handle *)parent;
    if ((TYPE_OF(parent) != Vector && TYPE_OF(parent) != Matrix) || recording())
        return FALLBACK;
    *code = type_code(obj->dtype);
    void *handle = *code < 0 ? NULL : get_handle(obj);
    if (handle == NULL)
        return FALLBACK;
    if (TYPE_OF(parent) == Vector)
        READ(*info, parent, types[*code].GrB_Vector_extractElement_(x, handle, (uint64_t)i));
    else
        READ(*info, parent,
             types[*code].GrB_Matrix_extractElement_(x, handle, (uint64_t)i, (uint64_t)j));
    return *info == SUCCESS || *info == NO_VALUE ? NULL : FALLBACK;
}

/* Vector.get(index, default=None) and Matrix.get(row, col, default=None) */
static PyObject *
get_element(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    int64_t i, j = 0;
    int code, n = w->arg; /* the number of indices */
    Store x;
    Info info;
    if (kwnames != NULL || nargs < n + 1 || nargs > n + 2)
        return FALLBACK;
    Handle *self = (Handle *)args[0];
    if (TYPE_OF(self) != (n == 1 ? Vector : Matrix) || !get_index(args[1], self->a, &i)
        || (n == 2 && !get_index(args[2], self->b, &j)))
        return FALLBACK;
    PyObject *rv = extract(args[0], i, j, &code, &x, &info);
    if (rv != NULL)
        return rv;
    if (PyErr_Occurred())
        return NULL;
    if (info == NO_VALUE)
        return Py_NewRef(nargs == n + 2 ? args[n + 1] : Py_None);
    return value_to_python(code, &x);
}

/* Vector.__getitem__(i) and Matrix.__getitem__((i, j)) for one element */
static PyObject *
get_item(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    int64_t i, j = 0;
    if (kwnames != NULL || nargs != 2)
        return FALLBACK;
    Handle *parent = (Handle *)args[0];
    PyObject *key = args[1];
    if (TYPE_OF(parent) == Vector) {
        if (!get_index(key, parent->a, &i))
            return FALLBACK;
    }
    else if (TYPE_OF(parent) != Matrix || !PyTuple_CheckExact(key) || PyTuple_Size(key) != 2
             || !get_index(PyTuple_GetItem(key, 0), parent->a, &i)
             || !get_index(PyTuple_GetItem(key, 1), parent->b, &j))
        return FALLBACK;
    if (type_code(parent->dtype) < 0)
        return FALLBACK; /* only Python can read it */
    Index *self = (Index *)PyType_GenericAlloc(ScalarIndexExpr, 0);
    if (self == NULL)
        return NULL;
    self->parent = Py_NewRef(args[0]);
    self->nrows = Py_NewRef(parent->a);
    if (TYPE_OF(parent) == Matrix)
        self->ncols = Py_NewRef(parent->b);
    self->i = i;
    self->j = j;
    self->is_made_here = 1;
    return (PyObject *)self;
}

/* Whether ``config["autocompute"]`` is True */
static int
autocomputes(void)
{
    PyObject *options = PyObject_GetAttr(config, str_config);
    PyObject *val = NULL;
    if (options != NULL && PyDict_Check(options))
        val = PyDict_GetItemWithError(options, str_autocompute); /* borrowed */
    Py_XDECREF(options);
    PyErr_Clear();
    return val == Py_True;
}

/* ScalarIndexExpr.value, which also keeps the value, as ``_get_value`` does */
static PyObject *
index_value(Wrapper *w, PyObject *obj)
{
    Index *self = (Index *)obj;
    if (TYPE_OF(obj) != ScalarIndexExpr || !autocomputes())
        return FALLBACK;
    if (self->value != NULL && self->value != Py_None)
        return FALLBACK; /* Python has it */
    if (self->value != NULL || self->has_value == 0) {
        int code;
        Info info;
        if (!has_index(self) || self->parent == NULL)
            return FALLBACK;
        Py_CLEAR(self->value); /* None, so ``_get_value`` reads it again */
        self->has_value = 0;
        PyObject *rv = extract(self->parent, self->i, self->j, &code, &self->store, &info);
        if (rv != NULL)
            return rv;
        if (PyErr_Occurred())
            return NULL;
        self->code = (char)code;
        self->has_value = info == SUCCESS ? 1 : 2;
    }
    if (self->has_value == 2)
        Py_RETURN_NONE;
    return value_to_python(self->code, &self->store);
}

/* ScalarIndexExpr.new(*, name=None), into a GrB_Scalar */
static PyObject *
index_new(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *name = NULL;
    if (nargs != 1)
        return FALLBACK;
    Index *self = (Index *)args[0];
    if (TYPE_OF(self) != ScalarIndexExpr || !has_index(self)
        || !only_name(kwnames, args + 1, &name) || recording())
        return FALLBACK;
    PyObject *parent = self->parent;
    Handle *obj = (Handle *)parent;
    if (parent == NULL || (TYPE_OF(parent) != Vector && TYPE_OF(parent) != Matrix))
        return FALLBACK;
    int code = type_code(obj->dtype);
    void *handle = code < 0 ? NULL : get_handle(obj);
    void *scalar = NULL;
    Info info;
    if (handle == NULL || GrB_Scalar_new(&scalar, types[code].grb) != SUCCESS)
        return FALLBACK;
    int is_unlocked = begin_read(&parent, 1);
    if (is_unlocked < 0) {
        GrB_Scalar_free(&scalar);
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    info = TYPE_OF(parent) == Vector
               ? GrB_Vector_extractElement_Scalar(scalar, handle, (uint64_t)self->i)
               : GrB_Matrix_extractElement_Scalar(scalar, handle, (uint64_t)self->i,
                                                  (uint64_t)self->j);
    Py_END_ALLOW_THREADS
    end_read(is_unlocked);
    if (info != SUCCESS) {
        GrB_Scalar_free(&scalar);
        return FALLBACK;
    }
    return new_handle(K_SCALAR, scalar, obj->dtype, NULL, Py_False, name);
}

/* Vector.nvals, Matrix.nvals */
static PyObject *
get_nvals(Wrapper *w, PyObject *obj)
{
    uint64_t n = 0;
    Info info;
    Info (*func)(uint64_t *, void *) = TYPE_OF(obj) == Vector   ? GrB_Vector_nvals
                                       : TYPE_OF(obj) == Matrix ? GrB_Matrix_nvals
                                                                : NULL;
    if (func == NULL || recording())
        return FALLBACK;
    void *handle = get_handle((Handle *)obj);
    if (handle == NULL)
        return FALLBACK;
    READ(info, obj, func(&n, handle));
    return info == SUCCESS ? PyLong_FromUnsignedLongLong(n) : FALLBACK;
}

/* Scalar.nvals and _nvals; Scalar.is_empty and _is_empty if ``extra`` is given */
static PyObject *
scalar_nvals(Wrapper *w, PyObject *obj)
{
    Handle *self = (Handle *)obj;
    int nvals;
    if (TYPE_OF(obj) != Scalar || recording())
        return FALLBACK;
    if (self->b == Py_True) {
        if (self->a != Py_True && self->a != Py_False)
            return FALLBACK;
        nvals = self->a == Py_False;
    }
    else {
        Store x;
        int code = type_code(self->dtype);
        void *handle = code < 0 || self->b != Py_False ? NULL : get_handle(self);
        if (handle == NULL)
            return FALLBACK;
        Info info = types[code].GrB_Scalar_extractElement_(&x, handle);
        if (info != SUCCESS && info != NO_VALUE)
            return FALLBACK;
        nvals = info == SUCCESS;
    }
    return w->extra == NULL ? PyLong_FromLong(nvals) : PyBool_FromLong(!nvals);
}

/* Whether a Python number converts into a built-in type as ``_literal_store_dtype`` allows
 * without a look at the value. ``x`` has it as ``exact_value`` gives it, with its own code. */
static inline int
is_storable(int code, int value_code, const Store *x)
{
    if (value_code == T_FP64)
        return code == T_BOOL || code >= T_FP32;
    if (value_code == T_INT64)
        return code == T_BOOL || code == T_INT64 || code >= T_FP32 || (x->i64 >= 0 && x->i64 < 128);
    return value_code == T_BOOL;
}

/* Vector.__setitem__(i, number) and Matrix.__setitem__((i, j), number) */
static PyObject *
set_item(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    int64_t i, j = 0;
    Store x;
    Info info;
    if (kwnames != NULL || nargs != 3 || recording())
        return FALLBACK;
    Handle *self = (Handle *)args[0];
    PyObject *key = args[1];
    int value_code = exact_value(args[2], &x);
    int code = type_code(self->dtype);
    if (value_code < 0 || code < 0 || !is_storable(code, value_code, &x))
        return FALLBACK;
    if (TYPE_OF(self) == Vector) {
        if (!get_index(key, self->a, &i))
            return FALLBACK;
    }
    else if (TYPE_OF(self) != Matrix || !PyTuple_CheckExact(key) || PyTuple_Size(key) != 2
             || !get_index(PyTuple_GetItem(key, 0), self->a, &i)
             || !get_index(PyTuple_GetItem(key, 1), self->b, &j))
        return FALLBACK;
    void *handle = get_handle(self);
    if (handle == NULL)
        return FALLBACK;
    int is_vector = TYPE_OF(self) == Vector;
#define SET(TYPE, value)                                                                          \
    (is_vector ? GrB_Vector_setElement_##TYPE(handle, value, (uint64_t)i)                         \
               : GrB_Matrix_setElement_##TYPE(handle, value, (uint64_t)i, (uint64_t)j))
    Py_BEGIN_ALLOW_THREADS
    info = value_code == T_FP64    ? SET(FP64, x.f64)
           : value_code == T_INT64 ? SET(INT64, x.i64)
                                   : SET(BOOL, x.b);
    Py_END_ALLOW_THREADS
#undef SET
    if (info != SUCCESS)
        return FALLBACK;
    Py_RETURN_NONE;
}

/* ------------------------------------------------------------------------------------------- */
/* New Vectors and Matrices                                                                     */

/* Get a DataType and its code from a DataType or the usual ways to name one. Borrowed. */
static inline int
get_dtype(PyObject *arg, PyObject **dtype)
{
    int code = type_code(arg);
    if (code < 0 && (TYPE_OF(arg) == &PyType_Type || PyUnicode_CheckExact(arg))) {
        arg = PyDict_GetItemWithError(dtypes_by_key, arg);
        PyErr_Clear();
        code = type_code(arg);
    }
    *dtype = arg;
    return code;
}

static PyObject *
make_empty(int is_matrix, int code, PyObject *dtype, PyObject *a, PyObject *b, PyObject *name)
{
    uint64_t n, m = 0;
    void *handle = NULL;
    if (!get_size(a, &n) || (is_matrix && !get_size(b, &m)))
        return FALLBACK;
    Info info = is_matrix ? GrB_Matrix_new(&handle, types[code].grb, n, m)
                          : GrB_Vector_new(&handle, types[code].grb, n);
    if (info != SUCCESS)
        return FALLBACK;
    return new_handle(is_matrix ? K_MATRIX : K_VECTOR, handle, dtype, a, b, name);
}

/* Vector(dtype=FP64, size=0, *, name=None) and Matrix(dtype=FP64, nrows=0, ncols=0, *, name=None),
 * as ``__new__`` */
static PyObject *
new_object(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    int is_matrix = w->arg;
    PyObject *vals[3] = {NULL, NULL, NULL}, *name = NULL, *dtype = types[T_FP64].dtype;
    if (nargs < 1 || nargs > 3 + is_matrix || recording()
        || args[0] != (PyObject *)(is_matrix ? Matrix : Vector))
        return FALLBACK;
    for (Py_ssize_t i = 1; i < nargs; i++)
        vals[i - 1] = args[i];
    Py_ssize_t nkw = kwnames == NULL ? 0 : PyTuple_Size(kwnames);
    for (Py_ssize_t k = 0; k < nkw; k++) {
        PyObject *key = PyTuple_GetItem(kwnames, k), *val = args[nargs + k];
        int i = key == str_dtype                              ? 0
                : key == (is_matrix ? str_nrows : str_size) ? 1
                : is_matrix && key == str_ncols             ? 2
                                                              : -1;
        if (key == str_name)
            name = val == Py_None ? NULL : val;
        else if (i < 0 || vals[i] != NULL)
            return FALLBACK;
        else
            vals[i] = val;
    }
    int code = vals[0] == NULL ? T_FP64 : get_dtype(vals[0], &dtype);
    if (code < 0)
        return FALLBACK;
    PyObject *zero = PyLong_FromLong(0);
    if (zero == NULL)
        return NULL;
    PyObject *rv = make_empty(is_matrix, code, dtype, vals[1] == NULL ? zero : vals[1],
                              !is_matrix ? NULL : vals[2] == NULL ? zero : vals[2], name);
    Py_DECREF(zero);
    return rv;
}

/* Vector.dup(*, name=None) and Matrix.dup(*, name=None) */
static PyObject *
dup_object(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    Operand x;
    PyObject *name = NULL;
    Info info;
    if (nargs != 1 || !only_name(kwnames, args + 1, &name) || recording()
        || !get_operand(args[0], &x) || x.kind == K_TRANSPOSED)
        return FALLBACK;
    int is_matrix = x.kind == K_MATRIX;
    void *handle = get_handle(x.obj), *out = NULL;
    if (handle == NULL)
        return FALLBACK;
    READ(info, args[0], is_matrix ? GrB_Matrix_dup(&out, handle) : GrB_Vector_dup(&out, handle));
    if (info != SUCCESS)
        return FALLBACK;
    /* Another thread may have resized ``x`` meanwhile, so ``x.nrows`` may be gone */
    PyObject *a = Py_XNewRef(x.obj->a), *b = is_matrix ? Py_XNewRef(x.obj->b) : NULL;
    PyObject *rv = new_handle(x.kind, out, x.obj->dtype, a, b, name);
    Py_XDECREF(a);
    Py_XDECREF(b);
    return rv;
}

/* ``v.ss.format`` and ``A.ss.format``. ``extra`` has the names that Python has given so far. */
static PyObject *
ss_format(Wrapper *w, PyObject *ss)
{
    if (TYPE_OF(ss) != ss_types[w->arg])
        return FALLBACK;
    PyObject *parent = SLOT(ss, w->arg ? mss__parent : vss__parent);
    if (parent == NULL || TYPE_OF(parent) != (w->arg ? Matrix : Vector))
        return FALLBACK;
    void *handle = get_handle((Handle *)parent);
    int32_t status = 0, by_row = 0;
    Info info;
    if (handle == NULL)
        return FALLBACK;
    if (w->arg) {
        READ(info, parent, GxB_Matrix_Option_get_INT32(handle, GxB_SPARSITY_STATUS, &status));
        if (info == SUCCESS)
            info = GxB_Matrix_Option_get_INT32(handle, GxB_FORMAT, &by_row);
    }
    else
        READ(info, parent, GxB_Vector_Option_get_INT32(handle, GxB_SPARSITY_STATUS, &status));
    if (info != SUCCESS)
        return FALLBACK;
    PyObject *key = PyLong_FromLong((long)status * 1024 + by_row);
    if (key == NULL)
        return NULL;
    PyObject *name = Py_XNewRef(PyDict_GetItemWithError(w->extra, key));
    if (name == NULL && !PyErr_Occurred()) {
        name = call_descr_get(w->fallback, ss, (PyObject *)TYPE_OF(ss));
        if (name != NULL && PyDict_SetItem(w->extra, key, name) < 0)
            Py_CLEAR(name);
    }
    Py_DECREF(key);
    return name;
}

/* ------------------------------------------------------------------------------------------- */
/* Plans: what Python chose for a method, an operator and the dtypes of the operands            */

enum {
    M_EWISE_ADD, M_EWISE_MULT, M_MATMUL, /* these index infix_types */
    M_APPLY, M_REDUCE_ROWWISE, M_REDUCE_COLUMNWISE, M_REDUCE, M_ACCUM
};

/* What to look at before an update, since it needs a workaround in some cases. The rules are in
 * ``suitesparse_bugs.quick_checks``, which gives the flags for each plan. */
enum {
    CHECK_ISO_OUTPUT = 1, CHECK_FULL_MASK = 2, CHECK_REPLACED_INPUT = 4, CHECK_LARGE_PRODUCT = 8,
    WAIT_FOR_INPUTS = 16, LEAVE_TO_PYTHON = 32
};

typedef struct {
    PyObject_HEAD
    PyTypeObject *expr_type;
    PyObject *method_name, *cfunc_name, *op, *expr_repr, *dtype, *at, *bt;
    AnyFunction function; /* NULL: leave this one to Python */
    void *op_handle;
    int transposes;       /* 1 for the first operand, 2 for the second */
    int code;             /* of the result's type */
    int nargs;
    int is_vector[2];     /* each operand; otherwise it is a Matrix or TransposedMatrix */
    int is_mxm;
    int checks[2][2];     /* [has_mask][has_accum] */
} Plan;

static int
plan_traverse(PyObject *op, visitproc visit, void *arg)
{
    Plan *self = (Plan *)op;
    Py_VISIT(TYPE_OF(op));
    Py_VISIT(self->expr_type);
    Py_VISIT(self->method_name);
    Py_VISIT(self->cfunc_name);
    Py_VISIT(self->op);
    Py_VISIT(self->expr_repr);
    Py_VISIT(self->dtype);
    Py_VISIT(self->at);
    Py_VISIT(self->bt);
    return 0;
}

static int
plan_clear(PyObject *op)
{
    Plan *self = (Plan *)op;
    self->function = NULL;
    Py_CLEAR(self->expr_type);
    Py_CLEAR(self->method_name);
    Py_CLEAR(self->cfunc_name);
    Py_CLEAR(self->op);
    Py_CLEAR(self->expr_repr);
    Py_CLEAR(self->dtype);
    Py_CLEAR(self->at);
    Py_CLEAR(self->bt);
    return 0;
}

static void
plan_dealloc(PyObject *op)
{
    PyTypeObject *type = TYPE_OF(op);
    PyObject_GC_UnTrack(op);
    plan_clear(op);
    PyObject_GC_Del(op);
    Py_DECREF(type);
}

/* Plan(expr, nargs, function, op_handle, checks), or Plan() for "ask Python each time" */
static PyObject *
plan_new(PyTypeObject *type, PyObject *args, PyObject *kwargs)
{
    PyObject *expr = NULL;
    unsigned long long function = 0, op_handle = 0;
    int nargs = 0, checks[4] = {0};
    if (!PyArg_ParseTuple(args, "|OiKK(iiii):Plan", &expr, &nargs, &function, &op_handle,
                          &checks[0], &checks[1], &checks[2], &checks[3]))
        return NULL;
    Plan *self = (Plan *)PyType_GenericAlloc(type, 0);
    if (self == NULL || expr == NULL)
        return (PyObject *)self;
    if (TYPE_OF(expr) != VectorExpression && TYPE_OF(expr) != MatrixExpression
        && TYPE_OF(expr) != ScalarExpression) {
        PyErr_SetString(PyExc_TypeError, "Plan needs an expression");
        goto error;
    }
    self->expr_type = (PyTypeObject *)Py_NewRef((PyObject *)TYPE_OF(expr));
    self->method_name = Py_XNewRef(SLOT(expr, expr_method_name));
    self->cfunc_name = Py_XNewRef(SLOT(expr, expr_cfunc_name));
    self->op = Py_XNewRef(SLOT(expr, expr_op));
    self->expr_repr = Py_XNewRef(SLOT(expr, expr_expr_repr));
    self->dtype = Py_XNewRef(SLOT(expr, expr_dtype));
    self->at = Py_XNewRef(SLOT(expr, expr_at));
    self->bt = Py_XNewRef(SLOT(expr, expr_bt));
    self->code = type_code(self->dtype);
    self->nargs = nargs;
    PyObject *operands = SLOT(expr, expr_args);
    for (int i = 0; i < 2 && operands != NULL && PyList_CheckExact(operands); i++)
        self->is_vector[i] = i < PyList_Size(operands)
                             && TYPE_OF(PyList_GetItem(operands, i)) == Vector;
    self->is_mxm = self->method_name != NULL
                   && PyUnicode_CompareWithASCIIString(self->method_name, "mxm") == 0;
    self->op_handle = (void *)(uintptr_t)op_handle;
    self->transposes = (self->at == Py_True) | (self->bt == Py_True) << 1;
    memcpy(self->checks, checks, sizeof(checks));
    if (self->code < 0 || nargs < 1 || nargs > 2 || op_handle == 0) {
        PyErr_SetString(PyExc_ValueError, "Plan needs a built-in dtype, 1 or 2 args and an op");
        goto error;
    }
    self->function = (AnyFunction)(uintptr_t)function;
    return (PyObject *)self;
error:
    Py_DECREF(self);
    return NULL;
}

/* The typed operator of an accumulator, as ``accum_plan(op, handle)`` */
static PyObject *
module_accum_plan(PyObject *module, PyObject *args)
{
    PyObject *op;
    unsigned long long handle;
    if (!PyArg_ParseTuple(args, "OK:accum_plan", &op, &handle))
        return NULL;
    Plan *self = (Plan *)PyType_GenericAlloc(Plan_Type, 0);
    if (self == NULL)
        return NULL;
    self->op = Py_NewRef(op);
    self->op_handle = (void *)(uintptr_t)handle;
    return (PyObject *)self;
}

static PyType_Slot plan_slots[] = {
    {Py_tp_doc, "How to build and compute an expression."},
    {Py_tp_new, plan_new},
    {Py_tp_dealloc, plan_dealloc},
    {Py_tp_traverse, plan_traverse},
    {Py_tp_clear, plan_clear},
    {0, NULL}};
static PyType_Spec plan_spec = {
    .name = "graphblas.core._accel.Plan",
    .basicsize = sizeof(Plan),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .slots = plan_slots};

/* The plans that were used last. An entry holds its op, so the address of the op is not reused. */
#define CACHE_SIZE 1024
static struct {
    PyObject *op;
    Plan *plan;
    uint32_t key;
} cache[CACHE_SIZE];

static inline size_t
cache_slot(PyObject *op, uint32_t key)
{
    return (((uintptr_t)op >> 4) ^ ((uintptr_t)op >> 14) ^ (key * 2654435761u >> 16)) % CACHE_SIZE;
}

static inline Plan *
find_plan(PyObject *op, uint32_t key)
{
    size_t i = cache_slot(op, key);
    return cache[i].op == op && cache[i].key == key ? cache[i].plan : NULL;
}

/* Remember what Python answered; steals ``plan``. Return -1 if Python raised. */
static int
keep_plan(PyObject *op, uint32_t key, PyObject *plan)
{
    if (plan == NULL)
        return -1;
    if (TYPE_OF(plan) != Plan_Type) { /* None: do not remember anything */
        Py_DECREF(plan);
        return 0;
    }
    size_t i = cache_slot(op, key);
    PyObject *old_op = cache[i].op;
    Plan *old_plan = cache[i].plan;
    cache[i].op = Py_NewRef(op);
    cache[i].plan = (Plan *)plan;
    cache[i].key = key;
    Py_XDECREF(old_op);
    Py_XDECREF((PyObject *)old_plan);
    return 0;
}

/* Call the Python method, which makes an expression with ``op``, and ask Python how to make such
 * expressions */
static PyObject *
learn_plan(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *op, uint32_t key,
           PyObject *left, PyObject *right)
{
    PyObject *expr = PyObject_Vectorcall(w->fallback, args, nargs, NULL);
    if (expr == NULL)
        return NULL;
    PyObject *plan = PyObject_CallFunctionObjArgs(make_plan, op, expr, left,
                                                  right == NULL ? Py_None : right, NULL);
    if (plan != NULL && TYPE_OF(plan) == Plan_Type && ((Plan *)plan)->expr_type == TYPE_OF(expr))
        REPLACE(SLOT(expr, expr__plan), Py_NewRef((PyObject *)plan)); /* this one can use it, too */
    if (keep_plan(op, key, plan) < 0)
        Py_CLEAR(expr);
    return expr;
}

static PyObject *
forget_plans(PyObject *module, PyObject *ignored)
{
    for (size_t i = 0; i < CACHE_SIZE; i++) {
        PyObject *op = cache[i].op;
        Plan *plan = cache[i].plan;
        cache[i].op = NULL;
        cache[i].plan = NULL;
        Py_XDECREF(op);
        Py_XDECREF((PyObject *)plan);
    }
    Py_RETURN_NONE;
}

/* Make the expression that Python makes for ``left`` and ``right`` */
static PyObject *
new_expression(Plan *plan, PyObject *left, PyObject *right, PyObject *nrows, PyObject *ncols)
{
    PyObject *args = PyList_New(right == NULL ? 1 : 2);
    if (args == NULL)
        return NULL;
    PyList_SetItem(args, 0, Py_NewRef(left));
    if (right != NULL)
        PyList_SetItem(args, 1, Py_NewRef(right));
    PyObject *rv = PyType_GenericAlloc(plan->expr_type, 0);
    if (rv == NULL) {
        Py_DECREF(args);
        return NULL;
    }
    SLOT(rv, expr_method_name) = Py_NewRef(plan->method_name);
    SLOT(rv, expr_cfunc_name) = Py_NewRef(plan->cfunc_name);
    SLOT(rv, expr_args) = args;
    SLOT(rv, expr_at) = Py_NewRef(plan->at);
    SLOT(rv, expr_bt) = Py_NewRef(plan->bt);
    SLOT(rv, expr_op) = Py_NewRef(plan->op);
    SLOT(rv, expr_expr_repr) = Py_NewRef(plan->expr_repr);
    SLOT(rv, expr_dtype) = Py_NewRef(plan->dtype);
    SLOT(rv, expr__value) = Py_NewRef(Py_None);
    SLOT(rv, expr__right_literal) = Py_NewRef(Py_None);
    SLOT(rv, expr__plan) = Py_NewRef((PyObject *)plan);
    if (plan->expr_type == VectorExpression)
        SLOT(rv, vexpr__size) = Py_NewRef(nrows);
    else if (plan->expr_type == ScalarExpression) {
        SLOT(rv, sexpr__is_cscalar) = Py_NewRef(Py_False);
        SLOT(rv, sexpr__scalar_as_vector) = Py_NewRef(Py_False);
    }
    else {
        SLOT(rv, mexpr__nrows) = Py_NewRef(nrows);
        SLOT(rv, mexpr__ncols) = Py_NewRef(ncols);
    }
    return rv;
}

/* Build the expression of ``op`` on two operands. ``*key`` is 0 if there is nothing to learn. */
static PyObject *
binary_expression(int method, PyObject *op, PyObject *left, PyObject *right, uint32_t *key)
{
    Operand x, y;
    *key = 0;
    if (!get_operand(left, &x) || !get_operand(right, &y))
        return FALLBACK;
    PyObject *nrows, *ncols;
    if (method == M_MATMUL) {
        if (!same_size(x.ncols, y.nrows))
            return FALLBACK;
        nrows = x.kind == K_VECTOR ? y.ncols : x.nrows; /* the size of a Vector, too */
        ncols = y.ncols;
    }
    else {
        if (!same_size(x.nrows, y.nrows) || !same_size(x.ncols, y.ncols))
            return FALLBACK;
        nrows = x.nrows;
        ncols = x.ncols;
    }
    *key = 1u | (uint32_t)method << 1 | (uint32_t)x.kind << 4 | (uint32_t)y.kind << 7
           | (uint32_t)x.code << 10 | (uint32_t)y.code << 14;
    Plan *plan = find_plan(op, *key);
    if (plan == NULL)
        return FALLBACK;
    *key = 0;
    if (plan->function == NULL)
        return FALLBACK;
    return new_expression(plan, left, right, nrows, ncols);
}

/* The methods with one operand and an operator, which has the default ``extra``: ``apply(op)``,
 * ``reduce(op)``, ``reduce_scalar(op)``, ``reduce_rowwise(op)`` and ``reduce_columnwise(op)`` */
static PyObject *
unary_method(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    Operand x;
    PyObject *op = nargs == 2 ? args[1] : w->extra;
    if (kwnames != NULL || nargs < 1 || nargs > 2 || op == NULL || !get_operand(args[0], &x))
        return FALLBACK;
    uint32_t key = 1u | (uint32_t)w->arg << 1 | (uint32_t)x.kind << 4 | (uint32_t)x.code << 10;
    Plan *plan = find_plan(op, key);
    if (plan != NULL)
        return plan->function == NULL
                   ? FALLBACK
                   : new_expression(plan, args[0], NULL,
                                    w->arg == M_REDUCE_COLUMNWISE ? x.ncols : x.nrows, x.ncols);
    return learn_plan(w, args, nargs, op, key, args[0], NULL);
}

/* ``op(x | y)``, ``op(x & y)`` and ``op(A @ B)`` */
static PyObject *
call_op(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    int method;
    if (kwnames != NULL || nargs != 2)
        return FALLBACK;
    PyObject *op = args[0], *infix = args[1];
    PyTypeObject *type = TYPE_OF(infix);
    for (method = 0; method < 3; method++)
        if (type == infix_types[method][0] || type == infix_types[method][1])
            break;
    if (method == 3)
        return FALLBACK;
    PyObject *left = SLOT(infix, infix_left), *right = SLOT(infix, infix_right);
    if (left == NULL || right == NULL)
        return FALLBACK;
    uint32_t key;
    PyObject *rv = binary_expression(method, op, left, right, &key);
    return key == 0 ? rv : learn_plan(w, args, nargs, op, key, left, right);
}

/* ``x | y``, ``x & y`` and ``A @ B`` for Vectors and Matrices of matching shapes */
static PyObject *
infix(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    int method = w->arg;
    Operand x, y;
    if (kwnames != NULL || nargs != 2 || !get_operand(args[0], &x) || !get_operand(args[1], &y))
        return FALLBACK;
    int is_matrix;
    PyObject *nrows = x.nrows, *ncols = x.ncols, *name = NULL;
    if (method == M_MATMUL) {
        if ((x.kind == K_VECTOR && y.kind == K_VECTOR) || !same_size(x.ncols, y.nrows))
            return FALLBACK;
        is_matrix = x.kind != K_VECTOR && y.kind != K_VECTOR;
        if (!is_matrix) {
            name = x.kind == K_VECTOR ? str_vxm : str_mxv;
            nrows = x.kind == K_VECTOR ? y.ncols : x.nrows;
        }
        ncols = y.ncols;
    }
    else {
        is_matrix = x.kind != K_VECTOR;
        if (is_matrix != (y.kind != K_VECTOR) || !same_size(x.nrows, y.nrows)
            || !same_size(x.ncols, y.ncols))
            return FALLBACK;
    }
    PyTypeObject *type = infix_types[method][is_matrix];
    PyObject *rv = PyType_GenericAlloc(type, 0);
    if (rv == NULL)
        return NULL;
    SLOT(rv, infix_left) = Py_NewRef(args[0]);
    SLOT(rv, infix_right) = Py_NewRef(args[1]);
    SLOT(rv, infix__expr) = Py_NewRef(Py_None);
    if (is_matrix) {
        SLOT(rv, minfix__nrows) = Py_NewRef(nrows);
        SLOT(rv, minfix__ncols) = Py_NewRef(ncols);
    }
    else {
        SLOT(rv, vinfix__size) = Py_NewRef(nrows);
        if (name != NULL)
            SLOT(rv, vmatmul_method_name) = Py_NewRef(name);
    }
    return rv;
}

/* The handle of an operand of an expression, or NULL if it is not of the class in the plan, since
 * GraphBLAS may take a Vector for a Matrix, or crash */
static inline void *
operand_handle(Plan *plan, PyObject *args, Py_ssize_t i, PyObject **obj)
{
    Operand x;
    if (!get_operand(PyList_GetItem(args, i), &x) || (x.kind == K_VECTOR) != plan->is_vector[i])
        return NULL;
    *obj = (PyObject *)x.obj;
    return get_handle(x.obj);
}

/* The plan of an expression, or NULL if it has none, or if Python code has changed what the plan
 * says since */
static inline Plan *
expression_plan(PyObject *expr)
{
    Plan *plan = (Plan *)SLOT(expr, expr__plan);
    if (plan == NULL || TYPE_OF(plan) != Plan_Type || plan->function == NULL)
        return NULL;
    PyObject *operands = SLOT(expr, expr_args);
    if (SLOT(expr, expr_op) != plan->op || SLOT(expr, expr_cfunc_name) != plan->cfunc_name
        || SLOT(expr, expr_dtype) != plan->dtype || SLOT(expr, expr_at) != plan->at
        || SLOT(expr, expr_bt) != plan->bt || SLOT(expr, expr_method_name) != plan->method_name
        || operands == NULL || !PyList_CheckExact(operands)
        || PyList_Size(operands) != plan->nargs)
        return NULL;
    return plan;
}

static inline int
descriptor_index(int replace, int complement, int structure, int transposes)
{
    return replace | complement << 1 | structure << 2 | transposes << 3;
}

/* Whether a Vector or Matrix has no dimension of 0 */
static inline int
has_room(PyObject *obj)
{
    uint64_t n;
    return get_size(((Handle *)obj)->a, &n) && n > 0
           && (TYPE_OF(obj) != Matrix || (get_size(((Handle *)obj)->b, &n) && n > 0));
}

/* VectorExpression.new(*, name=None) and MatrixExpression.new(*, name=None).
 *
 * The output is new, so ``suitesparse_bugs.avoid_bugs`` has nothing to do except for a product
 * without entries, or with a dimension of 0, which ``make_plan`` and the checks here leave to
 * it. */
static PyObject *
expression_new(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *name = NULL;
    if (nargs != 1)
        return FALLBACK;
    PyObject *expr = args[0];
    if ((TYPE_OF(expr) != VectorExpression && TYPE_OF(expr) != MatrixExpression)
        || !only_name(kwnames, args + 1, &name) || recording())
        return FALLBACK;
    Plan *plan = expression_plan(expr);
    if (plan == NULL || SLOT(expr, expr__value) != Py_None)
        return FALLBACK;
    PyObject *operands = SLOT(expr, expr_args), *objs[2] = {NULL, NULL};
    void *x = operand_handle(plan, operands, 0, &objs[0]), *y = NULL;
    if (x == NULL)
        return FALLBACK;
    if (plan->nargs == 2 && (y = operand_handle(plan, operands, 1, &objs[1])) == NULL)
        return FALLBACK;
    int is_matrix = TYPE_OF(expr) == MatrixExpression;
    PyObject *nrows = SLOT(expr, is_matrix ? mexpr__nrows : vexpr__size);
    PyObject *ncols = is_matrix ? SLOT(expr, mexpr__ncols) : NULL;
    void *descriptor = descriptors[descriptor_index(0, 0, 0, plan->transposes)];
    uint64_t n, m = 1;
    if (!get_size(nrows, &n) || (is_matrix && !get_size(ncols, &m)) || n == 0 || m == 0
        || !has_room(objs[0]))
        return FALLBACK;

    int is_unlocked = begin_read(objs, plan->nargs);
    if (is_unlocked < 0)
        return NULL;
    void *out = NULL;
    Info info;
    Py_BEGIN_ALLOW_THREADS
    info = is_matrix ? GrB_Matrix_new(&out, types[plan->code].grb, n, m)
                     : GrB_Vector_new(&out, types[plan->code].grb, n);
    if (info == SUCCESS && plan->is_mxm) {
        uint64_t x_nvals = 0, y_nvals = 0;
        info = GrB_Matrix_nvals(&x_nvals, x);
        if (info == SUCCESS)
            info = GrB_Matrix_nvals(&y_nvals, y);
        if (x_nvals == 0 || y_nvals == 0)
            info = NO_VALUE;
    }
    if (info == SUCCESS)
        info = plan->nargs == 1
                   ? ((Unary)plan->function)(out, NULL, NULL, plan->op_handle, x, descriptor)
                   : ((Binary)plan->function)(out, NULL, NULL, plan->op_handle, x, y, descriptor);
    if (info != SUCCESS && out != NULL) {
        if (is_matrix)
            GrB_Matrix_free(&out);
        else
            GrB_Vector_free(&out);
    }
    Py_END_ALLOW_THREADS
    end_read(is_unlocked);
    if (info != SUCCESS)
        return FALLBACK;
    return new_handle(is_matrix ? K_MATRIX : K_VECTOR, out, plan->dtype, nrows, ncols, name);
}

/* ScalarExpression.new(*, name=None) of a reduction, into a GrB_Scalar */
static PyObject *
scalar_expression_new(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *name = NULL, *obj = NULL;
    if (nargs != 1)
        return FALLBACK;
    PyObject *expr = args[0];
    if (TYPE_OF(expr) != ScalarExpression || !only_name(kwnames, args + 1, &name) || recording())
        return FALLBACK;
    Plan *plan = expression_plan(expr);
    if (plan == NULL || SLOT(expr, expr__value) != Py_None
        || SLOT(expr, sexpr__is_cscalar) != Py_False
        || SLOT(expr, sexpr__scalar_as_vector) != Py_False)
        return FALLBACK;
    void *x = operand_handle(plan, SLOT(expr, expr_args), 0, &obj), *out = NULL;
    void *descriptor = descriptors[descriptor_index(0, 0, 0, plan->transposes)];
    if (x == NULL || GrB_Scalar_new(&out, types[plan->code].grb) != SUCCESS)
        return FALLBACK;
    int is_unlocked = begin_read(&obj, 1);
    if (is_unlocked < 0) {
        GrB_Scalar_free(&out);
        return NULL;
    }
    Info info;
    Py_BEGIN_ALLOW_THREADS
    info = ((ToScalar)plan->function)(out, NULL, plan->op_handle, x, descriptor);
    Py_END_ALLOW_THREADS
    end_read(is_unlocked);
    if (info != SUCCESS) {
        GrB_Scalar_free(&out);
        return FALLBACK;
    }
    return new_handle(K_SCALAR, out, plan->dtype, NULL, Py_False, name);
}

/* An attribute of an expression that computes it: ``expr.nvals`` is ``expr.new().nvals``, and the
 * result is kept. ``extra`` is the name. See ``automethods._get_value``. */
static PyObject *
computed_attribute(Wrapper *w, PyObject *expr)
{
    PyTypeObject *type = TYPE_OF(expr);
    if ((type != VectorExpression && type != MatrixExpression && type != ScalarExpression)
        || SLOT(expr, expr__value) == NULL || !autocomputes())
        return FALLBACK;
    if (SLOT(expr, expr__value) == Py_None) {
        PyObject *value = call_method(expr, str_new);
        if (value == NULL)
            return NULL;
        REPLACE(SLOT(expr, expr__value), value);
    }
    PyObject *value = Py_NewRef(SLOT(expr, expr__value));
    PyObject *rv = PyObject_GetAttr(value, w->extra);
    Py_DECREF(value);
    return rv;
}

/* ------------------------------------------------------------------------------------------- */
/* Updates: ``C(mask, accum, replace) << expr``                                                 */

/* The base class of expr.Updater. ``kwargs`` and ``opts`` are made when they are used. */
typedef struct {
    PyObject_HEAD
    PyObject *parent;
    PyObject *mask;   /* NULL: none */
    Plan *accum;      /* its typed operator; NULL: none */
    PyObject *kwargs;
    PyObject *opts;
    PyObject *weakrefs;
    char replace;
    char is_plain;    /* whether the fields above say it all, without kwargs */
} UpdaterObject;

static int
updater_traverse(PyObject *op, visitproc visit, void *arg)
{
    UpdaterObject *self = (UpdaterObject *)op;
    Py_VISIT(TYPE_OF(op));
    Py_VISIT(self->parent);
    Py_VISIT(self->mask);
    Py_VISIT(self->accum);
    Py_VISIT(self->kwargs);
    Py_VISIT(self->opts);
    return 0;
}

static int
updater_clear(PyObject *op)
{
    UpdaterObject *self = (UpdaterObject *)op;
    self->is_plain = 0;
    Py_CLEAR(self->parent);
    Py_CLEAR(self->mask);
    Py_CLEAR(self->accum);
    Py_CLEAR(self->kwargs);
    Py_CLEAR(self->opts);
    return 0;
}

static void
updater_dealloc(PyObject *op)
{
    PyTypeObject *type = TYPE_OF(op);
    PyObject_GC_UnTrack(op);
    if (((UpdaterObject *)op)->weakrefs != NULL)
        PyObject_ClearWeakRefs(op);
    updater_clear(op);
    PyObject_GC_Del(op);
    Py_DECREF(type);
}

static PyObject *
updater_get_kwargs(PyObject *op, void *closure)
{
    UpdaterObject *self = (UpdaterObject *)op;
    if (self->kwargs == NULL) {
        if (!self->is_plain)
            return missing("kwargs");
        PyObject *rv = PyDict_New();
        if (rv == NULL || PyDict_SetItem(rv, str_mask, self->mask ? self->mask : Py_None) < 0
            || PyDict_SetItem(rv, str_accum, self->accum ? self->accum->op : Py_None) < 0
            || PyDict_SetItem(rv, str_replace, self->replace ? Py_True : Py_False) < 0
            || PyDict_SetItem(rv, str_input_mask, Py_None) < 0) {
            Py_XDECREF(rv);
            return NULL;
        }
        self->kwargs = rv;
        self->is_plain = 0; /* it may be changed now */
    }
    return Py_NewRef(self->kwargs);
}

static int
updater_set_kwargs(PyObject *op, PyObject *val, void *closure)
{
    UpdaterObject *self = (UpdaterObject *)op;
    self->is_plain = 0;
    REPLACE(self->kwargs, Py_XNewRef(val));
    return 0;
}

static PyObject *
updater_get_opts(PyObject *op, void *closure)
{
    UpdaterObject *self = (UpdaterObject *)op;
    if (self->opts == NULL && (self->is_plain || self->kwargs != NULL))
        self->opts = PyDict_New();
    if (self->opts == NULL)
        return PyErr_Occurred() ? NULL : missing("opts");
    return Py_NewRef(self->opts);
}

static int
updater_set_opts(PyObject *op, PyObject *val, void *closure)
{
    REPLACE(((UpdaterObject *)op)->opts, Py_XNewRef(val));
    return 0;
}

static PyMemberDef updater_members[] = {
    {"parent", Py_T_OBJECT_EX, offsetof(UpdaterObject, parent), 0, NULL},
    {"__weaklistoffset__", Py_T_PYSSIZET, offsetof(UpdaterObject, weakrefs), Py_READONLY, NULL},
    {NULL}};
static PyGetSetDef updater_getset[] = {
    {"kwargs", updater_get_kwargs, updater_set_kwargs, NULL, NULL},
    {"opts", updater_get_opts, updater_set_opts, NULL, NULL},
    {NULL}};
static PyType_Slot updater_slots[] = {
    {Py_tp_doc, "What ``C(mask, accum, replace)`` returns."},
    {Py_tp_dealloc, updater_dealloc},
    {Py_tp_traverse, updater_traverse},
    {Py_tp_clear, updater_clear},
    {Py_tp_members, updater_members},
    {Py_tp_getset, updater_getset},
    {0, NULL}};
static PyType_Spec updater_spec = {
    .name = "graphblas.core._accel.Updater",
    .basicsize = sizeof(UpdaterObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE | Py_TPFLAGS_HAVE_GC,
    .slots = updater_slots};

/* Get what a mask reads, and how. Return 0 if it is not one of the four Mask classes. */
static inline int
get_mask(PyObject *mask, PyObject **parent, int *complement, int *structure)
{
    PyTypeObject *type = TYPE_OF(mask);
    for (int i = 0; i < 4; i++)
        if (type == mask_types[i >> 1][i & 1]) {
            *complement = i >> 1;
            *structure = i & 1;
            *parent = SLOT(mask, mask_parent);
            return *parent != NULL;
        }
    return 0;
}

/* ``C(mask, accum, replace, *, mask=None, accum=None, replace=False)`` for a Vector or Matrix, as
 * ``__call__`` */
static PyObject *
make_updater(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    PyObject *mask = NULL, *accum = NULL, *parent;
    int replace = 0, complement, structure;
    if (nargs < 1 || nargs > 4 || (TYPE_OF(args[0]) != Vector && TYPE_OF(args[0]) != Matrix))
        return FALLBACK;
    int code = type_code(((Handle *)args[0])->dtype);
    if (code < 0)
        return FALLBACK;
    for (Py_ssize_t i = 1; i < nargs; i++) {
        if (args[i] == replace_)
            replace = 1;
        else if (get_mask(args[i], &parent, &complement, &structure)) {
            if (mask != NULL)
                return FALLBACK;
            mask = args[i];
        }
        else if (accum != NULL)
            return FALLBACK;
        else
            accum = args[i];
    }
    Py_ssize_t nkw = kwnames == NULL ? 0 : PyTuple_Size(kwnames);
    for (Py_ssize_t k = 0; k < nkw; k++) {
        PyObject *key = PyTuple_GetItem(kwnames, k), *val = args[nargs + k];
        if (key == str_mask) {
            if (val == Py_None)
                continue;
            if (mask != NULL || !get_mask(val, &parent, &complement, &structure))
                return FALLBACK;
            mask = val;
        }
        else if (key == str_accum) {
            if (val == Py_None)
                continue;
            if (accum != NULL)
                return FALLBACK;
            accum = val;
        }
        else if (key == str_replace && (val == Py_True || val == Py_False))
            replace |= val == Py_True;
        else
            return FALLBACK;
    }
    if (replace && mask == NULL)
        return FALLBACK;
    Plan *plan = NULL;
    if (accum != NULL) {
        uint32_t key = 1u | M_ACCUM << 1 | (uint32_t)code << 10;
        plan = find_plan(accum, key);
        if (plan == NULL) {
            PyObject *rv = PyObject_Vectorcall(w->fallback, args, nargs, kwnames);
            if (rv != NULL
                && keep_plan(accum, key,
                             PyObject_CallFunctionObjArgs(make_accum, accum, rv, NULL)) < 0)
                Py_CLEAR(rv);
            return rv;
        }
        if (plan->op_handle == NULL)
            return FALLBACK;
    }
    UpdaterObject *self = (UpdaterObject *)PyType_GenericAlloc(Updater, 0);
    if (self == NULL)
        return NULL;
    self->parent = Py_NewRef(args[0]);
    self->mask = Py_XNewRef(mask);
    self->accum = (Plan *)Py_XNewRef((PyObject *)plan);
    self->replace = (char)replace;
    self->is_plain = 1;
    return (PyObject *)self;
}

/* What an update passes besides the expression */
typedef struct {
    PyObject *output, *mask, *mask_parent;
    void *out, *mask_handle, *accum;
    int is_matrix, code, replace, complement, structure;
    uint64_t n, m; /* the shape; m is 1 for a Vector */
} Update;

/* Whether the ``checks`` of a plan find nothing that needs a workaround. Called without the GIL. */
static bool
is_safe(const Update *u, int checks, void *x, void *y, int same_input, int x_matrix, int y_matrix)
{
    uint64_t nvals = 0, y_nvals = 0;
    bool is_iso = false;
    if (checks & LEAVE_TO_PYTHON)
        return false;
    if (checks & CHECK_ISO_OUTPUT) {
        Info info =
            u->is_matrix ? GxB_Matrix_iso(&is_iso, u->out) : GxB_Vector_iso(&is_iso, u->out);
        if (info != SUCCESS || is_iso)
            return false;
    }
    if ((checks & CHECK_FULL_MASK) && !u->complement) {
        Info info = u->is_matrix ? GrB_Matrix_nvals(&nvals, u->mask_handle)
                                 : GrB_Vector_nvals(&nvals, u->mask_handle);
        /* as doubles, since the number of elements may not fit in 64 bits */
        if (info != SUCCESS || (double)nvals >= (double)u->n * (double)u->m)
            return false;
    }
    if ((checks & CHECK_REPLACED_INPUT) && u->replace
        && (same_input || u->mask_parent == u->output))
        return false;
    if ((checks & CHECK_LARGE_PRODUCT) && !u->complement && (u->n > 257 || u->m > 257)) {
        Info info = x_matrix ? GrB_Matrix_nvals(&nvals, x) : GrB_Vector_nvals(&nvals, x);
        if (info == SUCCESS && y != NULL)
            info = y_matrix ? GrB_Matrix_nvals(&y_nvals, y) : GrB_Vector_nvals(&y_nvals, y);
        if (info != SUCCESS || nvals > 256 || y_nvals > 256)
            return false;
    }
    return true;
}

/* After an update in place failed. GraphBLAS returns an API error before it changes anything, so
 * Python may make the call again, and raise. */
static PyObject *
update_failed(Info info, PyObject *output)
{
    if (info >= LAST_API_ERROR && info < 0)
        return FALLBACK;
    PyObject *args = PyList_New(1);
    if (args == NULL)
        return NULL;
    PyList_SetItem(args, 0, Py_NewRef(output));
    PyObject *rv = PyObject_CallFunction(check_status, "iO", info, args);
    Py_DECREF(args);
    return rv; /* it raises, but for a warning */
}

/* ``output(mask, accum, replace) << expr`` for an expression with a plan */
static PyObject *
update_with_expression(const Update *u, PyObject *expr)
{
    Plan *plan = expression_plan(expr);
    if (plan == NULL || SLOT(expr, expr__value) == NULL)
        return FALLBACK;
    PyObject *operands = SLOT(expr, expr_args), *objs[3] = {NULL, NULL, u->mask_parent};
    void *x = operand_handle(plan, operands, 0, &objs[0]), *y = NULL;
    if (x == NULL)
        return FALLBACK;
    if (plan->nargs == 2 && (y = operand_handle(plan, operands, 1, &objs[1])) == NULL)
        return FALLBACK;
    if (!has_room(u->output) || !has_room(objs[0]))
        return FALLBACK;
    int checks = plan->checks[u->mask != NULL][u->accum != NULL];
    int same_input = objs[0] == u->output || objs[1] == u->output;
    int x_matrix = TYPE_OF(objs[0]) == Matrix;
    int y_matrix = objs[1] != NULL && TYPE_OF(objs[1]) == Matrix;
    void *descriptor =
        descriptors[descriptor_index(u->replace, u->complement, u->structure, plan->transposes)];
    Info info = SUCCESS;
    Py_INCREF(operands); /* it holds the operands while other threads run */
    int is_unlocked = begin_read(objs, 3);
    if (is_unlocked < 0) {
        Py_DECREF(operands);
        return NULL;
    }
    bool safe;
    Py_BEGIN_ALLOW_THREADS
    safe = is_safe(u, checks, x, y, same_input, x_matrix, y_matrix);
    if (safe && plan->is_mxm) {
        uint64_t x_nvals = 0, y_nvals = 0;
        safe = GrB_Matrix_nvals(&x_nvals, x) == SUCCESS && x_nvals > 0
               && GrB_Matrix_nvals(&y_nvals, y) == SUCCESS && y_nvals > 0;
    }
    if (safe && (checks & WAIT_FOR_INPUTS))
        info = x_matrix ? GrB_Matrix_wait(x, GrB_MATERIALIZE) : GrB_Vector_wait(x, GrB_MATERIALIZE);
    if (safe && info == SUCCESS)
        info = plan->nargs == 1
                   ? ((Unary)plan->function)(u->out, u->mask_handle, u->accum, plan->op_handle, x,
                                             descriptor)
                   : ((Binary)plan->function)(u->out, u->mask_handle, u->accum, plan->op_handle, x,
                                              y, descriptor);
    Py_END_ALLOW_THREADS
    end_read(is_unlocked);
    Py_DECREF(operands);
    if (!safe)
        return FALLBACK;
    return info == SUCCESS ? Py_NewRef(Py_None) : update_failed(info, u->output);
}

/* ``output(mask, accum, replace) << x`` for an object of the same class and shape */
static PyObject *
update_with_object(const Update *u, PyObject *obj)
{
    Operand x;
    PyObject *objs[2] = {obj, u->mask_parent};
    Info info = SUCCESS;
    bool safe;
    Handle *output = (Handle *)u->output;
    if (!get_operand(obj, &x) || !same_size(x.nrows, output->a)
        || (u->is_matrix && !same_size(x.ncols, output->b)))
        return FALLBACK;
    void *handle = get_handle(x.obj);
    void *descriptor = descriptors[descriptor_index(u->replace, u->complement, u->structure, 0)];
    if (handle == NULL)
        return FALLBACK;
    int is_unlocked = begin_read(objs, 2);
    if (is_unlocked < 0)
        return NULL;
    Py_BEGIN_ALLOW_THREADS
    safe = is_safe(u, u->mask != NULL && u->accum != NULL ? assign_checks : 0, handle, NULL, 0,
                   u->is_matrix, 0);
    if (safe)
        info = u->is_matrix ? GrB_Matrix_assign(u->out, u->mask_handle, u->accum, handle, GrB_ALL,
                                                u->n, GrB_ALL, u->m, descriptor)
                            : GrB_Vector_assign(u->out, u->mask_handle, u->accum, handle, GrB_ALL,
                                                u->n, descriptor);
    Py_END_ALLOW_THREADS
    end_read(is_unlocked);
    if (!safe)
        return FALLBACK;
    return info == SUCCESS ? Py_NewRef(Py_None) : update_failed(info, u->output);
}

/* ``output(mask, accum, replace) << number``; see ``base._assign_literal`` */
static PyObject *
update_with_number(const Update *u, int value_code, const Store *val)
{
    /* the output is waited for, so it counts as read */
    int waits = u->accum == NULL && (u->mask == NULL || (u->complement && !u->structure));
    PyObject *objs[2] = {waits ? u->output : NULL, u->mask_parent};
    void *descriptor = descriptors[descriptor_index(u->replace, u->complement, u->structure, 0)];
    Info info = SUCCESS;
    int is_unlocked = begin_read(objs, 2);
    if (is_unlocked < 0)
        return NULL;
#define ASSIGN(TYPE, x)                                                                           \
    (u->is_matrix ? GrB_Matrix_assign_##TYPE(u->out, u->mask_handle, u->accum, x, GrB_ALL, u->n,  \
                                             GrB_ALL, u->m, descriptor)                           \
                  : GrB_Vector_assign_##TYPE(u->out, u->mask_handle, u->accum, x, GrB_ALL, u->n,  \
                                             descriptor))
    Py_BEGIN_ALLOW_THREADS
    if (waits)
        info = u->is_matrix ? GrB_Matrix_wait(u->out, GrB_MATERIALIZE)
                            : GrB_Vector_wait(u->out, GrB_MATERIALIZE);
    if (info == SUCCESS)
        info = value_code == T_FP64    ? ASSIGN(FP64, val->f64)
               : value_code == T_INT64 ? ASSIGN(INT64, val->i64)
                                       : ASSIGN(BOOL, val->b);
    Py_END_ALLOW_THREADS
#undef ASSIGN
    end_read(is_unlocked);
    return info == SUCCESS ? Py_NewRef(Py_None) : update_failed(info, u->output);
}

/* ``C << expr``, ``C.update(expr)``, and with ``arg`` 1, the same for the Updater ``C(...)`` */
static PyObject *
update(Wrapper *w, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)
{
    Update u = {0};
    Store x;
    if (kwnames != NULL || nargs != 2)
        return FALLBACK;
    u.output = args[0];
    if (w->arg) {
        UpdaterObject *self = (UpdaterObject *)args[0];
        if (TYPE_OF(self) != Updater || !self->is_plain || self->parent == NULL
            || (self->opts != NULL && PyDict_Size(self->opts) != 0))
            return FALLBACK;
        u.output = self->parent;
        u.mask = self->mask;
        u.accum = self->accum == NULL ? NULL : self->accum->op_handle;
        u.replace = self->replace;
    }
    PyTypeObject *type = TYPE_OF(u.output);
    if ((type != Vector && type != Matrix) || recording())
        return FALLBACK;
    Handle *output = (Handle *)u.output;
    u.is_matrix = type == Matrix;
    u.code = type_code(output->dtype);
    u.m = 1;
    if (u.code < 0 || (u.out = get_handle(output)) == NULL || !get_size(output->a, &u.n)
        || (u.is_matrix && !get_size(output->b, &u.m)))
        return FALLBACK;
    if (u.mask != NULL) {
        if (!get_mask(u.mask, &u.mask_parent, &u.complement, &u.structure)
            || TYPE_OF(u.mask_parent) != type)
            return FALLBACK;
        /* GraphBLAS accepts some masks of the wrong size; ``_without_full_mask`` does not */
        Handle *mask = (Handle *)u.mask_parent;
        if (type_code(mask->dtype) < 0 || !same_size(mask->a, output->a)
            || (u.is_matrix && !same_size(mask->b, output->b))
            || (u.mask_handle = get_handle(mask)) == NULL)
            return FALLBACK;
    }
    PyObject *expr = args[1];
    if (TYPE_OF(expr) == (u.is_matrix ? MatrixExpression : VectorExpression))
        return update_with_expression(&u, expr);
    if (TYPE_OF(expr) == type)
        return update_with_object(&u, expr);
    int value_code = exact_value(expr, &x);
    if (value_code >= 0 && is_storable(u.code, value_code, &x))
        return update_with_number(&u, value_code, &x);
    return FALLBACK;
}

/* ------------------------------------------------------------------------------------------- */
/* Module                                                                                       */

#define FAST_FUNCTIONS(X)                                                                         \
    X(scalar_from_value) X(new_object)                                                            \
    X(get_element) X(get_item) X(set_item) X(index_new) X(dup_object)                             \
    X(unary_method) X(call_op) X(infix) X(expression_new) X(scalar_expression_new)                \
    X(make_updater) X(update)
#define FAST_GETTERS(X)                                                                           \
    X(scalar_value) X(scalar_nvals)                                                               \
    X(index_value) X(get_nvals) X(ss_format)                                                      \
    X(computed_attribute)

static PyObject *
new_wrapper(PyTypeObject *type, PyObject *fallback, PyObject *owner, int arg, PyObject *extra)
{
    Wrapper *self = (Wrapper *)PyType_GenericAlloc(type, 0);
    if (self == NULL)
        return NULL;
    self->vectorcall = wrapper_vectorcall;
    self->fallback = Py_NewRef(fallback);
    self->owner = owner == Py_None ? NULL : Py_XNewRef(owner);
    self->arg = arg;
    self->extra = Py_XNewRef(extra);
    return (PyObject *)self;
}

/* method(name, python_function, owner=None, arg=0, extra=None) */
static PyObject *
module_method(PyObject *module, PyObject *args)
{
    const char *name;
    PyObject *fallback, *owner = NULL, *extra = NULL;
    int arg = 0;
    FastFunction function = NULL;
    if (!PyArg_ParseTuple(args, "sO|OiO:method", &name, &fallback, &owner, &arg, &extra))
        return NULL;
#define FIND(func)                                                                                \
    if (strcmp(name, #func) == 0)                                                                 \
        function = func;
    FAST_FUNCTIONS(FIND)
#undef FIND
    if (function == NULL)
        return PyErr_Format(PyExc_ValueError, "no fast function %s", name);
    PyObject *rv = new_wrapper(Method_Type, fallback, owner, arg, extra);
    if (rv != NULL)
        ((Wrapper *)rv)->function = function;
    return rv;
}

/* classmethod(name, python_classmethod, cls, arg=0) */
static PyObject *
module_classmethod(PyObject *module, PyObject *args)
{
    const char *name;
    PyObject *fallback, *cls;
    int arg = 0;
    if (!PyArg_ParseTuple(args, "sOO|i:classmethod", &name, &fallback, &cls, &arg))
        return NULL;
    PyObject *bound = call_descr_get(fallback, NULL, cls);
    if (bound == NULL)
        return NULL;
    PyObject *method = PyObject_CallMethod(module, "method", "sOOi", name, bound, Py_None, arg);
    Py_DECREF(bound);
    if (method == NULL)
        return NULL;
    PyObject *rv = new_wrapper(ClassMethod_Type, fallback, cls, 0, NULL);
    if (rv == NULL) {
        Py_DECREF(method);
        return NULL;
    }
    ((Wrapper *)rv)->bound = method;
    return rv;
}

/* property(name, python_property, owner=None, extra=None, arg=0) */
static PyObject *
module_property(PyObject *module, PyObject *args)
{
    const char *name;
    PyObject *fallback, *owner = NULL, *extra = NULL;
    int arg = 0;
    FastGetter getter = NULL;
    if (!PyArg_ParseTuple(args, "sO|OOi:property", &name, &fallback, &owner, &extra, &arg))
        return NULL;
#define FIND(func)                                                                                \
    if (strcmp(name, #func) == 0)                                                                 \
        getter = func;
    FAST_GETTERS(FIND)
#undef FIND
    if (getter == NULL)
        return PyErr_Format(PyExc_ValueError, "no fast getter %s", name);
    PyObject *rv = new_wrapper(Property_Type, fallback, owner, arg, extra);
    if (rv != NULL)
        ((Wrapper *)rv)->getter = getter;
    return rv;
}

static int
get_item_as(PyObject *dict, const char *name, PyObject **var)
{
    PyObject *val = PyDict_GetItemString(dict, name); /* borrowed */
    if (val == NULL) {
        PyErr_Format(PyExc_KeyError, "%s", name);
        return -1;
    }
    REPLACE(*var, Py_NewRef(val));
    return 0;
}

/* Set the function pointer at ``var`` to the address in ``functions``, if there is one */
static int
get_address(PyObject *functions, const char *name, const char *type, void *var)
{
    PyObject *key = PyUnicode_FromFormat("%s%s", name, type);
    PyObject *val = key == NULL ? NULL : PyDict_GetItemWithError(functions, key); /* borrowed */
    Py_XDECREF(key);
    uintptr_t address = val == NULL ? 0 : (uintptr_t)PyLong_AsUnsignedLongLong(val);
    if (PyErr_Occurred())
        return -1;
    memcpy(var, &address, sizeof(address));
    return 0;
}

/* setup(objects, functions): before the first Handle is made. ``functions`` has the address of each
 * function in ``SIGNATURES``. */
static PyObject *
module_setup(PyObject *module, PyObject *args)
{
    PyObject *objects, *functions, *capsule = NULL;
    if (!PyArg_ParseTuple(args, "O!O!:setup", &PyDict_Type, &objects, &PyDict_Type, &functions))
        return NULL;
#define GET(name, args)                                                                           \
    if (get_address(functions, #name, "", &name) < 0)                                             \
        return NULL;
    FUNCTIONS(GET)
#undef GET
    for (int i = 0; i < T_COUNT; i++) {
#define GET(name, args)                                                                           \
    if (get_address(functions, #name, TYPE_NAMES[i], &types[i].name) < 0)                         \
        return NULL;
        TYPED_FUNCTIONS(GET)
#undef GET
    }
    if (get_item_as(objects, "ffi_new", &ffi_new) < 0
        || get_item_as(objects, "void*", &ct_voidp) < 0
        || get_item_as(objects, "GrB_Scalar*", &ct_handles[K_SCALAR]) < 0
        || get_item_as(objects, "GrB_Vector*", &ct_handles[K_VECTOR]) < 0
        || get_item_as(objects, "GrB_Matrix*", &ct_handles[K_MATRIX]) < 0
        || get_item_as(objects, "CData", (PyObject **)&cdata_base) < 0
        || get_item_as(objects, "cffi_api", &capsule) < 0)
        return NULL;
    /* The functions that every module made with cffi uses; see _cffi_include.h of cffi */
    void **api = PyCapsule_GetPointer(capsule, "cffi");
    Py_DECREF(capsule);
    if (api == NULL)
        return NULL;
    memcpy(&cffi_to_c_pointer, &api[11], sizeof(void *));
    Py_RETURN_NONE;
}

/* Get the offset of a slot of a Python class. No function gives it, so set the slot of a new
 * object, and look where it is. */
static int
slot_offset(PyObject *cls, const char *name, Py_ssize_t *offset)
{
    PyObject *mark = PyDict_New(), *obj = PyType_GenericAlloc((PyTypeObject *)cls, 0);
    PyObject *size = PyObject_GetAttrString(cls, "__basicsize__");
    Py_ssize_t end = size == NULL ? 0 : PyLong_AsSsize_t(size), i = sizeof(PyObject);
    if (mark != NULL && obj != NULL && PyObject_SetAttrString(obj, name, mark) == 0)
        while (i < end && SLOT(obj, i) != mark)
            i += sizeof(PyObject *);
    else
        i = end;
    Py_XDECREF(mark);
    Py_XDECREF(obj);
    Py_XDECREF(size);
    if (i >= end) {
        if (!PyErr_Occurred())
            PyErr_Format(PyExc_TypeError, "%R has no slot %s", cls, name);
        return -1;
    }
    *offset = i;
    return 0;
}

/* install(objects, types, slots): when all classes are defined */
static PyObject *
module_install(PyObject *module, PyObject *args)
{
    PyObject *objects, *type_info, *slot_owners;
    if (!PyArg_ParseTuple(args, "O!O!O!:install", &PyDict_Type, &objects, &PyDict_Type, &type_info,
                          &PyDict_Type, &slot_owners))
        return NULL;
#define GET(type, name)                                                                           \
    if (get_item_as(objects, #name, (PyObject **)&name) < 0)                                      \
        return NULL;
    OBJECTS(GET)
#undef GET
    PyObject *numbers = PyDict_GetItemString(objects, "numbers"); /* borrowed */
    if (numbers == NULL)
        return PyErr_Format(PyExc_KeyError, "numbers");
    unsigned long long all;
    if (!PyArg_ParseTuple(numbers, "ppiiKii", &is_cscalar_default, &is_cscalar_if_none,
                          &GxB_SPARSITY_STATUS, &GxB_FORMAT, &all, &GrB_MATERIALIZE,
                          &assign_checks))
        return NULL;
    GrB_ALL = (void *)(uintptr_t)all;
    if (get_item_as(objects, "VectorEwiseAddExpr", (PyObject **)&infix_types[0][0]) < 0
        || get_item_as(objects, "MatrixEwiseAddExpr", (PyObject **)&infix_types[0][1]) < 0
        || get_item_as(objects, "VectorEwiseMultExpr", (PyObject **)&infix_types[1][0]) < 0
        || get_item_as(objects, "MatrixEwiseMultExpr", (PyObject **)&infix_types[1][1]) < 0
        || get_item_as(objects, "VectorMatMulExpr", (PyObject **)&infix_types[2][0]) < 0
        || get_item_as(objects, "MatrixMatMulExpr", (PyObject **)&infix_types[2][1]) < 0)
        return NULL;
    if (get_item_as(objects, "StructuralMask", (PyObject **)&mask_types[0][1]) < 0
        || get_item_as(objects, "ValueMask", (PyObject **)&mask_types[0][0]) < 0
        || get_item_as(objects, "ComplementedStructuralMask", (PyObject **)&mask_types[1][1]) < 0
        || get_item_as(objects, "ComplementedValueMask", (PyObject **)&mask_types[1][0]) < 0)
        return NULL;
    PyObject *addresses = PyDict_GetItemString(objects, "descriptors"); /* borrowed */
    if (addresses == NULL || !PyList_CheckExact(addresses) || PyList_Size(addresses) != 32)
        return PyErr_Format(PyExc_ValueError, "needs 32 descriptors");
    for (int i = 0; i < 32; i++)
        descriptors[i] =
            (void *)(uintptr_t)PyLong_AsUnsignedLongLong(PyList_GetItem(addresses, i));
    if (PyErr_Occurred())
        return NULL;
#define GET(owner, name)                                                                          \
    {                                                                                             \
        PyObject *cls = PyDict_GetItemString(slot_owners, #owner);                                \
        if (cls == NULL)                                                                          \
            return PyErr_Format(PyExc_KeyError, "%s", #owner);                                    \
        if (cls != Py_None && slot_offset(cls, #name, &owner##_##name) < 0)                       \
            return NULL;                                                                          \
    }
    SLOTS(GET)
#undef GET
    if (get_item_as(slot_owners, "vss", (PyObject **)&ss_types[0]) < 0
        || get_item_as(slot_owners, "mss", (PyObject **)&ss_types[1]) < 0)
        return NULL;
    for (int i = 0; i < T_COUNT; i++) {
        PyObject *info = PyDict_GetItemString(type_info, TYPE_NAMES[i]); /* borrowed */
        PyObject *dtype, *ctype;
        unsigned long long grb;
        if (info == NULL)
            continue; /* no complex types on the vanilla backend */
        if (!PyArg_ParseTuple(info, "OOK", &dtype, &ctype, &grb))
            return NULL;
        types[i].dtype = Py_NewRef(dtype);
        types[i].ctype = Py_NewRef(ctype);
        types[i].grb = (void *)(uintptr_t)grb;
    }
    Py_RETURN_NONE;
}

static PyObject *
module_note_recorder(PyObject *module, PyObject *ignored)
{
    may_record = 1;
    Py_RETURN_NONE;
}

static PyObject *
module_reinit_after_fork(PyObject *module, PyObject *ignored)
{
    unlocked_reads = 0;
    Py_RETURN_NONE;
}

static PyObject *
module_unlocked_reads(PyObject *module, PyObject *ignored)
{
    return PyLong_FromLong(unlocked_reads);
}

static PyMethodDef module_methods[] = {
    {"setup", module_setup, METH_VARARGS, "Give the functions and cffi objects."},
    {"install", module_install, METH_VARARGS, "Give the classes and dtypes."},
    {"method", module_method, METH_VARARGS, "Put a fast function in front of a method."},
    {"classmethod", module_classmethod, METH_VARARGS,
     "Put a fast function in front of a classmethod."},
    {"accum_plan", module_accum_plan, METH_VARARGS, "The Plan of an accumulator."},
    {"property", module_property, METH_VARARGS, "Put a fast function in front of a property."},
    {"forget_plans", forget_plans, METH_NOARGS, "Forget what was learned about operators."},
    {"note_recorder", module_note_recorder, METH_NOARGS, "From now on, look for a Recorder."},
    {"reinit_after_fork", module_reinit_after_fork, METH_NOARGS,
     "Forget the reads of threads that a forked child does not have."},
    {"unlocked_reads", module_unlocked_reads, METH_NOARGS,
     "How many reads of the first thread run without a lock."},
    {NULL}};

static int
add_type(PyObject *module, PyType_Spec *spec, PyTypeObject **type)
{
    *type = (PyTypeObject *)PyType_FromModuleAndSpec(module, spec, NULL);
    return *type == NULL ? -1 : PyModule_AddType(module, *type);
}

static int
module_exec(PyObject *module)
{
    PyObject *types_module = PyImport_ImportModule("types");
    if (types_module == NULL)
        return -1;
    method_type = PyObject_GetAttrString(types_module, "MethodType");
    Py_DECREF(types_module);
    if (method_type == NULL)
        return -1;
#define INTERN(name)                                                                              \
    if ((str_##name = PyUnicode_InternFromString(#name)) == NULL)                                 \
        return -1;
    STRINGS(INTERN)
#undef INTERN
    if (add_type(module, &handle_spec, &Handle_Type) < 0
        || add_type(module, &index_spec, &Index_Type) < 0
        || add_type(module, &method_spec, &Method_Type) < 0
        || add_type(module, &classmethod_spec, &ClassMethod_Type) < 0
        || add_type(module, &property_spec, &Property_Type) < 0
        || add_type(module, &plan_spec, &Plan_Type) < 0
        || add_type(module, &updater_spec, &Updater_Type) < 0)
        return -1;
    PyObject *names = PyList_New(0), *signatures = PyDict_New();
    if (names == NULL || signatures == NULL
        || PyModule_AddObjectRef(module, "TYPE_NAMES", names) < 0
        || PyModule_AddObjectRef(module, "SIGNATURES", signatures) < 0)
        return -1;
    Py_DECREF(names); /* the module has them now */
    Py_DECREF(signatures);
    for (int i = 0; i < T_COUNT; i++) {
        PyObject *name = PyUnicode_FromString(TYPE_NAMES[i]);
        if (name == NULL || PyList_Append(names, name) < 0)
            return -1;
        Py_DECREF(name);
    }
#define ADD(name, args)                                                                           \
    {                                                                                             \
        PyObject *text = PyUnicode_FromString(#args);                                             \
        if (text == NULL || PyDict_SetItemString(signatures, #name, text) < 0)                    \
            return -1;                                                                            \
        Py_DECREF(text);                                                                          \
    }
    FUNCTIONS(ADD) TYPED_FUNCTIONS(ADD) PLAN_FUNCTIONS(ADD)
#undef ADD
#define CONSTANT(name)                                                                            \
    if (PyModule_AddIntConstant(module, #name, name) < 0)                                         \
        return -1;
    CONSTANT(SOURCE_HASH)
    CONSTANT(SUCCESS) CONSTANT(NO_VALUE) CONSTANT(LAST_API_ERROR)
    CONSTANT(M_APPLY) CONSTANT(M_REDUCE) CONSTANT(M_REDUCE_ROWWISE) CONSTANT(M_REDUCE_COLUMNWISE)
    CONSTANT(CHECK_ISO_OUTPUT) CONSTANT(CHECK_FULL_MASK) CONSTANT(CHECK_REPLACED_INPUT)
    CONSTANT(CHECK_LARGE_PRODUCT) CONSTANT(WAIT_FOR_INPUTS) CONSTANT(LEAVE_TO_PYTHON)
#undef CONSTANT
    for (PyMemberDef *member = class_members; member->name != NULL; member++) {
        PyObject *descr = PyDescr_NewMember(Handle_Type, member);
        if (descr == NULL || PyModule_AddObjectRef(module, member->name, descr) < 0)
            return -1;
        Py_DECREF(descr);
    }
    return 0;
}

static PyModuleDef_Slot module_slots[] = {
    {Py_mod_exec, module_exec},
    {Py_mod_multiple_interpreters, Py_MOD_MULTIPLE_INTERPRETERS_NOT_SUPPORTED},
    {0, NULL}};
static struct PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    .m_name = "graphblas.core._accel",
    .m_doc = "Fast versions of common methods; see accelerate.py.",
    .m_size = 0,
    .m_methods = module_methods,
    .m_slots = module_slots,
};

PyMODINIT_FUNC
PyInit__accel(void)
{
    return PyModuleDef_Init(&module_def);
}

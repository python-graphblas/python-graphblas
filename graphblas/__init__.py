import sys as _sys
import threading as _threading
from importlib import import_module as _import_module


class replace:
    """Singleton to indicate ``replace=True`` when updating objects.

    >>> C(mask, replace) << A.mxm(B)

    """

    def __repr__(self):
        return "replace"

    def __reduce__(self):
        return "replace"


replace = replace()


def get_config():
    from pathlib import Path

    import donfig
    import yaml

    class Config(donfig.Config):
        """donfig Config that rejects silent attribute writes.

        Options are set with ``config.set(name=value)`` (optionally as a
        ``with config.set(name=value):`` block) and read with ``config[name]``.
        Plain attribute assignment (``config.name = value``) would otherwise
        create a dead instance attribute and leave the real option unchanged,
        so we raise instead.
        """

        def __init__(self, *args, **kwargs):
            # Writes are unrestricted until donfig's own __init__ finishes, and
            # the attributes it set there become the allowlist. Deriving that
            # list beats hardcoding donfig's internals: a donfig release that
            # adds or renames a field can't then break attribute access here.
            object.__setattr__(self, "_initializing", True)
            super().__init__(*args, **kwargs)
            object.__setattr__(self, "_donfig_attrs", frozenset(self.__dict__) - {"_initializing"})
            object.__setattr__(self, "_initializing", False)

        def __setattr__(self, key, value):
            # An instance built without running __init__ has no allowlist yet,
            # so stay permissive rather than raising a confusing AttributeError
            # from the guard.
            if self.__dict__.get("_initializing", True) or key in self._donfig_attrs:
                object.__setattr__(self, key, value)
                return
            if key in self.config:
                raise AttributeError(
                    f"Cannot set config option {key!r} by attribute assignment. "
                    f"Use `graphblas.config.set({key}=...)` to change it (optionally "
                    f"in a `with` block for a scoped change) and "
                    f"`graphblas.config[{key!r}]` to read it."
                )
            raise AttributeError(
                f"Unknown config option {key!r}; known options are {sorted(self.config)}."
            )

    config = Config("graphblas")
    path = Path(__file__).parent / "graphblas.yaml"
    with path.open() as f:
        defaults = yaml.safe_load(f)
    config.update_defaults(defaults)
    return config


config = get_config()
del get_config

# None until a backend is initialized. Touching a special attribute such as
# gb.Matrix auto-initializes, as does an explicit init(), and sets this to
# "suitesparse" or "suitesparse-vanilla". Reading gb.backend is not itself a
# special-attribute access, so it never triggers initialization.
backend = None
_init_params = None
# Serializes initialization. Held only around C calls, assignments and imports that cannot
# wait for a graphblas module: a thread inside an import that reads ``core.lib`` waits
# here, and a thread holding this lock while it waits for that import would never be woken.
_init_lock = _threading.RLock()
_initializing = False  # True while the thread that holds _init_lock initializes
_SPECIAL_ATTRS = {
    "MAX_SIZE",  # The maximum size of Vector and Matrix dimensions (GrB_INDEX_MAX + 1)
    "Matrix",
    "Recorder",
    "Scalar",
    "Vector",
    "agg",
    "binary",
    "core",
    "dtypes",
    "exceptions",
    "indexbinary",
    "indexunary",
    "io",
    "monoid",
    "op",
    "select",
    "semiring",
    "ss",
    "unary",
    "viz",
}
# The special names whose import does not reach graphblas.core.operator, and those whose
# import also reaches graphblas.core.matrix (see _load)
_OFF_CYCLE = {"MAX_SIZE", "core", "dtypes", "exceptions"}
_COLLECTIONS = {"Matrix", "Recorder", "Scalar", "Vector", "io", "ss", "viz"}
# The operator namespaces, which graphblas.core.operator fills as it is imported. They are
# attributes of graphblas only once it has (see _load and core.operator._publish_namespaces).
_NAMESPACES = {"agg", "binary", "indexbinary", "indexunary", "monoid", "op", "select", "semiring",
               "unary"}  # fmt: skip
# True once graphblas.core.operator has filled them, which it already has when graphblas is
# reloaded
_namespaces_ready = "graphblas.core.operator" in _sys.modules


def __getattr__(name):
    """Auto-initialize if special attrs used without explicit init call by user."""
    if name in _SPECIAL_ATTRS:
        if _init_params is None:
            _init("suitesparse", None, automatic=True)
            # _init("suitesparse-vanilla", None, automatic=True)
        if name == "ss" and backend != "suitesparse":
            raise AttributeError(
                f'module {__name__!r} only has attribute "ss" when backend is "suitesparse"'
            )
        return _load(name)
    if name == "_autoinit":
        if _init_params is None:
            _init("suitesparse", None, automatic=True)
        return
    if name == "__version__":
        from importlib.metadata import version

        try:
            return globals().setdefault("__version__", version("python-graphblas"))
        except Exception as exc:  # pragma: no cover (safety)
            raise AttributeError(
                "`graphblas.__version__` not available. This may mean python-graphblas was "
                "incorrectly installed or not installed at all. For local development, you may "
                "want to do an editable install via `python -m pip install -e path/to/graphblas`."
            ) from exc
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    names = globals().keys() | _SPECIAL_ATTRS
    if backend is not None and backend != "suitesparse":
        names.remove("ss")
    names.add("__version__")
    return list(names)


def init(backend="suitesparse", blocking=False):
    """Initialize the chosen backend.

    Parameters
    ----------
    backend : str, one of {"suitesparse", "suitesparse-vanilla"}
    blocking : bool
        Whether to call GrB_init with GrB_BLOCKING or GrB_NONBLOCKING

    """
    _init(backend, blocking)


def _init(backend_arg, blocking, automatic=False):
    if (error := _init_locked(backend_arg, blocking, automatic)) is not None:
        # Raised here, outside _init_lock: importing graphblas.exceptions reads core.lib
        from .exceptions import GraphblasException

        raise GraphblasException(error)


def _init_locked(backend_arg, blocking, automatic):
    """Initialize once, however many threads call at once; return an error message or None."""
    global _init_params, _initializing, backend

    passed_params = {"backend": backend_arg, "blocking": blocking, "automatic": automatic}
    if backend_arg in {"suitesparse", "suitesparse-vanilla"}:
        # Imported before taking _init_lock (see there). None of these reads core.lib.
        try:
            from suitesparse_graphblas import ffi, initialize, is_initialized, lib
        except ImportError:  # pragma: no cover (import)
            raise ImportError(
                f"suitesparse_graphblas is required for {backend_arg!r} backend. "
                "It may be installed with pip or conda:\n\n"
                "    $ pip install suitesparse-graphblas\n"
                "    $ conda install -c conda-forge python-suitesparse-graphblas\n\n"
                "SuiteSparse:GraphBLAS is the primary C implementation and backend of "
                "python-graphblas and is what we recommend to most users. If you are "
                "installing python-graphblas with pip, we recommend installing with one "
                "of the following to automatically include suitespare-graphblas:\n\n"
                "    $ pip install python-graphblas[suitesparse]\n"
                "    $ pip install python-graphblas[default]"
            ) from None
        # Not ``from . import core``, which asks __getattr__ for "core" and so calls _init
        core = _import_module(".core", __name__)
        if backend_arg == "suitesparse":
            from .core.ss.jit_config import _set_jit_c_control_at_init
    with _init_lock:
        if _init_params is not None:
            if automatic:
                # Another thread initialized after this one saw _init_params unset
                return None
            if blocking is None:
                passed_params["blocking"] = _init_params["blocking"]
            if _init_params != passed_params:
                if _init_params.get("automatic"):
                    return "graphblas objects accessed prior to manual initialization"
                return "graphblas initialized multiple times with different init parameters"
            # Already initialized with these parameters; nothing more to do
            return None

        if _initializing:
            # Called again by the initialization below (an RLock lets this thread in), as
            # it was before _init_params was set last: core.lib is set by then
            return None
        _initializing = True
        try:
            if backend_arg == "suitesparse":
                # Checked before anything is initialized, so a bad value changes nothing
                jit_c_control = _jit_c_control_config()
            backend = backend_arg
            if backend in {"suitesparse", "suitesparse-vanilla"}:
                if is_initialized():
                    mode = ffi.new("int32_t*")
                    if lib.GxB_Global_Option_get_INT32(lib.GxB_MODE, mode) != 0:
                        raise RuntimeError("Could not get GraphBLAS mode")  # pragma: no cover
                    is_blocking = mode[0] == lib.GrB_BLOCKING
                    if blocking is None:
                        passed_params["blocking"] = is_blocking
                    elif is_blocking != blocking:
                        raise RuntimeError(
                            f"GraphBLAS has already been initialized with `blocking={is_blocking}`"
                        )
                else:
                    if blocking is None:
                        blocking = False
                        passed_params["blocking"] = blocking
                    initialize(blocking=blocking, memory_manager="numpy")
                if backend == "suitesparse-vanilla":
                    # Exclude functions that start with GxB

                    class Lib:
                        pass

                    orig_lib = lib
                    lib = Lib()
                    for key, val in vars(orig_lib).items():
                        # TODO: handle GxB objects
                        if (
                            callable(val)
                            and key.startswith("GxB")
                            or "FC32" in key
                            or "FC64" in key
                        ):
                            continue
                        setattr(lib, key, getattr(orig_lib, key))
                    for key in ["GxB_BACKWARDS", "GxB_STRIDE"]:
                        delattr(lib, key)
            else:
                raise ValueError(
                    "Bad backend name.  Must be "
                    f'"suitesparse" or "suitesparse-vanilla".  Got: {backend}'
                )
            core.ffi = ffi
            core.lib = lib
            core.NULL = ffi.NULL
            if backend == "suitesparse":
                _set_jit_c_control_at_init(jit_c_control)
            # Last: another thread that sees _init_params set uses core.lib without the lock
            _init_params = passed_params
        finally:
            _initializing = False
    return None


_TRUE_STRINGS = frozenset({"true", "yes", "on", "1"})
_FALSE_STRINGS = frozenset({"false", "no", "off", "0", "null", "none", ""})


def _config_bool(key):
    """Return a boolean option such as ``config["autocompute"]`` as a bool.

    donfig reads an environment variable with ``ast.literal_eval`` and keeps the string
    when that fails, so ``GRAPHBLAS_AUTOCOMPUTE=false`` gives ``'false'``, which is truthy.
    This accepts the usual spellings of true and false in any case. None (YAML null, or
    the variable set to None), the empty string, and the strings "none" and "null" are
    false. Anything else raises ValueError.
    """
    val = config.get(key)
    if val is True or val is False:
        return val
    if val is None:
        return False
    if val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        if val.lower() in _TRUE_STRINGS:
            return True
        if val.lower() in _FALSE_STRINGS:
            return False
    raise ValueError(
        f"Bad value for graphblas.config[{key!r}] (or the GRAPHBLAS_{key.upper()} environment "
        f"variable): {val!r}. Must be True or False"
    )


_JIT_C_CONTROLS = ("on", "load", "run", "pause", "off")


def _jit_c_control_config():
    """Return ``config["jit_c_control"]``, checked and lowercased, for init (see graphblas.yaml).

    None when it is not set, which means the default ``'run'``. A bad value raises
    ValueError.
    """
    val = config.get("jit_c_control")
    if val is None:
        return None
    # YAML 1.1 reads an unquoted on/off as a bool, so a config file saying
    # ``jit_c_control: off`` arrives here as False.
    if val is True or val is False:
        return "on" if val else "off"
    if isinstance(val, str) and val.lower() in _JIT_C_CONTROLS:
        return val.lower()
    raise ValueError(
        "Bad value for graphblas.config['jit_c_control'] (or the GRAPHBLAS_JIT_C_CONTROL "
        f"environment variable): {val!r}. Must be one of: "
        + ", ".join(repr(x) for x in _JIT_C_CONTROLS)
        + ", or unset"
    )


# Ideally this is in operator.py, but lives here to avoid circular references
_STANDARD_OPERATOR_NAMES = set()


def _load(name):
    """Import and return the special attribute ``name``.

    Two groups of modules import each other: the operator namespaces (graphblas.binary,
    graphblas.unary, ...) with graphblas.core.operator, and graphblas.core.matrix with
    vector, scalar, infix and recorder. Python raises _DeadlockError when two threads enter
    such a cycle through different modules at once. So a name whose import reaches a cycle
    first imports the module that pulls in all of it, graphblas.core.operator (and then
    graphblas.core.matrix): one thread imports the cycle, and the others wait for it
    before they hold any module of it. import_module waits for a module another thread is
    importing, and returns this thread's own unfinished module during the cycle, where a
    lookup in sys.modules would hand other threads unfinished modules too.
    """
    if name in globals():  # another thread finished this load since __getattr__ was called
        return globals()[name]
    if name not in _OFF_CYCLE:
        _import_module(".core.operator", __name__)
        if name in _COLLECTIONS:
            _import_module(".core.matrix", __name__)
    if name in {"Matrix", "Vector", "Scalar", "Recorder"}:
        module = _import_module(f".core.{name.lower()}", __name__)
        rv = globals()[name] = getattr(module, name)
    elif name == "MAX_SIZE":
        from .core import lib

        rv = globals()[name] = lib.GrB_INDEX_MAX + 1
    else:
        # A module. The import system sets the attribute when its import finishes, except
        # for a namespace before it is filled (see _Module).
        rv = _import_module(f".{name}", __name__)
    return rv


class _Module(type(_threading)):
    def __setattr__(self, name, value):
        # The import system makes each operator namespace an attribute as soon as its own
        # module is imported, while the import of graphblas.core.operator that fills it
        # is still running; another thread reading it then would see it half filled. So
        # a namespace becomes an attribute only when core.operator publishes it.
        d = self.__dict__  # read with get: a reload, such as IPython's, may have cleared it
        if name in d.get("_NAMESPACES", ()) and not d.get("_namespaces_ready", True):
            return
        super().__setattr__(name, value)

    def __reduce__(self):
        # cloudpickle and dill pickle a module by its name, but choose that by the exact
        # type, which is no longer ModuleType
        return _import_module, (self.__name__,)


_sys.modules[__name__].__class__ = _Module


__all__ = [key for key in __dir__() if not key.startswith("_")]

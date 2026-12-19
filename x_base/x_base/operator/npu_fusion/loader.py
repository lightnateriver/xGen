"""Lazy access to the installed xgen_ops package for xGen and Omni."""
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def backend():
    # Importing the framework must still work on non-Ascend hosts.
    try:
        import xgen_ops
    except ModuleNotFoundError as exc:
        if exc.name != "xgen_ops":
            raise
        raise ImportError(
            "H3 NPU fusion requires xgen_ops. Install its wheel or run "
            "python -m pip install -e ../xgen_ops in the xGen environment."
        ) from exc
    if not hasattr(xgen_ops, "loaded_libraries") or not hasattr(xgen_ops, "loader"):
        raise ImportError("Expected an installed xgen_ops package. Check PYTHONPATH and x_base/NPU_FUSION.md.")
    installed = getattr(xgen_ops, "__version__", "unversioned")
    if installed != "0.7.3":
        raise ImportError(f"xGen V0.7.3 requires xgen-ops==0.7.3, found {installed}. "
                          "Install the matching wheel or the v0.7.3 checkout and restart Python.")
    return xgen_ops


def load(name):
    """Share registration, de-duplication and ABI errors with direct package callers."""
    return backend().loader.load(name)


def library_path(name):
    ops = backend()
    loaded = ops.loaded_libraries().get(name)
    if loaded:
        return Path(loaded)
    return Path(ops.__file__).resolve().parent / ops.loader.LIBRARIES[name].path


def loaded_libraries():
    return tuple(sorted(backend().loaded_libraries().values()))

"""Keeping JAX's compiled programs between runs.

A JAX case compiles its physics on every run -- a minute or two for a large
one, the same programs each time if nothing changed. JAX can keep them on disk
and load them instead (its persistent compilation cache), keyed on the compiled
program itself, so a change to the case is a miss and never a stale hit.

It is a process-wide JAX setting, so it is switched on by an explicit call, at
the top of a driver, and never by importing this package: no module of
`manta.jax` changes global state at import (see `manta/jax/__init__.py`).
Setting JAX's own environment variable, JAX_COMPILATION_CACHE_DIR, before
JAX is imported does the same without code.

It cuts the time of a rerun of unchanged code, not the first run's, and not
the peak memory a first compile needs.
"""

import os
import pathlib

import jax


def default_cache_dir():
    """$MANTA_JAX_CACHE, else the user's cache directory's manta/jax."""
    if os.environ.get("MANTA_JAX_CACHE"):
        return pathlib.Path(os.environ["MANTA_JAX_CACHE"])
    base = os.environ.get("XDG_CACHE_HOME") or pathlib.Path.home() / ".cache"
    return pathlib.Path(base) / "manta" / "jax"


def enable_compilation_cache(path=None, min_compile_time_secs=1.0):
    """Keep every program that took at least `min_compile_time_secs` to compile
    in `path` (`default_cache_dir()` when None), and load it from there on
    later runs. Returns the directory."""
    path = pathlib.Path(path) if path is not None else default_cache_dir()
    path.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(path))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", float(min_compile_time_secs))
    return path

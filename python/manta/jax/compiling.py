"""Compiling a batched case's programs once, and before they are needed.

A compiled program is good for one batch shape. The solver evaluates most of what
it asks for at the physics nodes, but not all: the Diffusive tau's faces and the
enriched nodes of the discretisation estimate are batches of other sizes, and
each would compile every program again. `in_one_shape` runs them at the physics
nodes' shape instead.

`compile_programs` compiles several programs at once. Tracing is Python and runs
one program at a time; XLA's compilation releases the interpreter and does not.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import jax
import numpy as np


def in_one_shape(program, m, states, positions, t):
    """program(states, positions, t) for a batch of any size, in calls of `m`
    points. A call that runs past the end repeats the last point, a state the
    case is asked for anyway, and those rows are dropped. `states` is a State
    whose Scalars are shared by every point, and the result a pytree whose
    leaves all carry the point first."""
    n = len(positions)
    if n == m:
        return program(states, positions, t)
    host = jax.tree_util.tree_map(lambda a: a if a is states.Scalars else np.asarray(a), states)
    x = np.asarray(positions)
    parts = []
    for start in range(0, n, m):
        take = np.minimum(np.arange(start, start + m), n - 1)
        chunk = jax.tree_util.tree_map(lambda a: a if a is host.Scalars else a[take], host)
        out = program(chunk, x[take], t)
        parts.append(jax.tree_util.tree_map(lambda a: np.asarray(a)[: n - start], out))
    return jax.tree_util.tree_map(lambda *a: np.concatenate(a), *parts)


def compile_programs(programs):
    """Compile [(name, jitted function, arguments)], none of which is run. A later
    call with arguments of the same shapes finds its program compiled.

    A program that fails is left for the call that needs it, which raises the
    same error from where it can be understood."""
    start = time.perf_counter()
    lowered = []
    for name, program, args in programs:
        try:
            lowered.append((name, program.lower(*args)))
        except Exception:
            pass

    def compile_one(item):
        try:
            item[1].compile()
            return item[0]
        except Exception:
            return None

    if not lowered:
        return
    with ThreadPoolExecutor(min(len(lowered), os.cpu_count() or 1)) as pool:
        done = [name for name in pool.map(compile_one, lowered) if name is not None]
    elapsed = time.perf_counter() - start
    if elapsed > 1.0:
        print(f"Compiled {len(done)} JAX programs in {elapsed:.1f} s: {', '.join(done)}", flush=True)

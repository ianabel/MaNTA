"""What both JAX bases do to a subclass's hooks: jit the pointwise ones, and key a
cache on a hook's inputs.

**The pointwise initial hooks are jitted.** The solver calls `InitialValue` and
`InitialAuxValue` at every point, outside any traced program. Run eagerly, a
`lax.scan` or `fori_loop` in them whose body is a closure compiles anew on
every call -- JAX caches compiled loops by the function object, and a closure
is a new one each time -- so a case can compile thousands of programs before
its first step without anything saying so. Jitted with the instance and the
index static, each compiles once. `InitialDerivative` already differentiates
`InitialValue` in x, so a hook branching in Python on x never worked here, and
jitting it changes nothing a case could rely on. A subclass that must keep a
hook eager sets `jit_initial_hooks = False`.

**A cache keyed on a hook's inputs.** The solver calls several hooks on the
same states in turn -- ComputePhysicsDerivatives, then
ComputeSourceTimeDerivatives at the same nodes; ScalarG once per scalar -- and each can be answered from one evaluation
if the inputs are recognised as the same. Comparing them costs a copy of a few
small arrays, against an evaluation of the whole physics.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

INITIAL_HOOKS = ("InitialValue", "InitialAuxValue")

# The three trampoline methods derived from one pure `boundary_value`.
BOUNDARY_VALUE_HOOKS = ("BoundaryValue", "dBoundaryValue_dt", "dBoundaryValue_dGeometry")


def jit_initial_hooks(cls):
    """Wrap the initial hooks `cls` itself defines in jax.jit, the instance and
    the index static, unless it opts out with `jit_initial_hooks = False`."""
    if not getattr(cls, "jit_initial_hooks", True):
        return
    for name in INITIAL_HOOKS:
        f = cls.__dict__.get(name)
        if f is None or getattr(f, "_manta_jitted", False):
            continue
        setattr(cls, name, _jitted_hook(f))


def _jitted_hook(f):
    """f jitted with the instance and the index static when the index is a
    Python integer -- the solver's call, outside any trace -- and called as
    it stands when the index is traced: the base's InitialDerivative
    differentiates InitialValue inside a jitted program, where the index is a
    tracer, cannot be static, and the call is compiled with that program
    anyway."""
    jitted = jax.jit(f, static_argnums=(0, 1))

    @functools.wraps(f)
    def hook(self, index, *args):
        if isinstance(index, (int, np.integer)):
            return jitted(self, int(index), *args)
        return f(self, index, *args)

    hook._manta_jitted = True
    return hook


def derive_boundary_value(cls, base):
    """Give `cls` the three boundary hooks, if it supplies `boundary_value`.

    The pure function is ``boundary_value(index, side, t, geometry, params)``,
    and the other two are its gradients: ``jax.grad`` in ``t`` is the datum's
    time derivative at fixed geometry, which is what MaNTA means by
    dBoundaryValue_dt, and ``jax.grad`` in ``geometry`` is the row of the
    coupled Jacobian the boundary contributes. Writing them out by hand is the
    thing manta.jax exists to avoid.

    Installed on the class and only when the subclass writes the pure function,
    for two reasons. pybind11 caches "this type has no override of that name"
    keyed on the *type*, so an instance attribute installed later would be
    looked for once and never again; and a case that writes LowerBoundary and
    UpperBoundary, which is every JAX case written so far, must not acquire a
    BoundaryValue that raises.

    `index` and `side` are static: `side` is a manta.BoundarySide, which is
    hashable and is not a JAX type, so it can be a jit constant and cannot be
    a traced argument.
    """
    if getattr(cls, "boundary_value", None) is getattr(base, "boundary_value", None):
        return
    for name in BOUNDARY_VALUE_HOOKS:
        if name in cls.__dict__:  # written by hand: leave it alone
            continue
        setattr(cls, name, _BOUNDARY_VALUE_HOOKS[name])


def _boundary_programs(self):
    """The jitted value and its two gradients, built once per instance."""
    programs = self.__dict__.get("_manta_boundary_programs")
    if programs is None:
        value = jax.jit(type(self).boundary_value, static_argnums=(0, 1, 2))
        programs = (
            value,
            jax.jit(jax.grad(type(self).boundary_value, argnums=3), static_argnums=(0, 1, 2)),
            jax.jit(jax.grad(type(self).boundary_value, argnums=4), static_argnums=(0, 1, 2)),
        )
        self.__dict__["_manta_boundary_programs"] = programs
    return programs


def _BoundaryValue(self, index, side, t, geometry):
    value = _boundary_programs(self)[0]
    return float(value(self, int(index), side, float(t), jnp.asarray(geometry), self.params))


def _dBoundaryValue_dt(self, index, side, t, geometry):
    d_dt = _boundary_programs(self)[1]
    return float(d_dt(self, int(index), side, float(t), jnp.asarray(geometry), self.params))


def _dBoundaryValue_dGeometry(self, index, side, t, geometry):
    d_dg = _boundary_programs(self)[2]
    return np.asarray(
        d_dg(self, int(index), side, float(t), jnp.asarray(geometry), self.params)
    )


_BOUNDARY_VALUE_HOOKS = {
    "BoundaryValue": _BoundaryValue,
    "dBoundaryValue_dt": _dBoundaryValue_dt,
    "dBoundaryValue_dGeometry": _dBoundaryValue_dGeometry,
}


def input_key(*trees):
    """A key equal for equal inputs: every array leaf's bytes, shape and dtype,
    and every other leaf as itself."""
    out = []
    for leaf in jax.tree_util.tree_leaves(trees):
        if hasattr(leaf, "shape"):
            a = np.asarray(leaf)
            out.append((a.shape, a.dtype.str, a.tobytes()))
        else:
            out.append(leaf)
    return tuple(out)


class InputCache:
    """The last value a function gave, keyed on its inputs (`input_key`)."""

    def __init__(self):
        self.key = None
        self.value = None

    def get(self, compute, *inputs):
        key = input_key(*inputs)
        if self.key is None or key != self.key:
            self.value = compute(*inputs)
            self.key = key
        return self.value

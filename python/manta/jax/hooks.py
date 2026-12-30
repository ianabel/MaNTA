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

import equinox as eqx
import jax
import jax.numpy as jnp
import manta as MaNTA
import numpy as np

from .integrator import scalar_integrator
from .state import State

INITIAL_HOOKS = ("InitialValue", "InitialAuxValue")

# The three trampoline methods derived from one pure `boundary_value`.
BOUNDARY_VALUE_HOOKS = ("BoundaryValue", "dBoundaryValue_dt", "dBoundaryValue_dGeometry")

# The two derived from the pure `output` and `output_total`.
OUTPUT_HOOKS = ("ComputeOutputs", "ComputeOutputTotals")

# The two derived from the pure `initial_profiles` and `initial_state`.
INITIAL_STATE_HOOKS = ("InitialProfilesAt", "InitialState")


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



def derive_outputs(cls, base):
    """Give `cls` the declared-output hooks it has the pure functions for.

    A case declares its outputs as data and writes one of::

        def output(self, index, state, x, t, params): ...        # a Profile
        def output_total(self, index, states, integrator, t, params): ...  # a Total

    ``output`` is pointwise and vmapped over the output grid, the shape every
    other pointwise hook on this base has; ``output_total`` is handed the whole
    nodal state and the run's own quadrature, exactly as ``scalar`` is, because
    a total *is* a functional of the state and integrating it with a private
    rule is the mistake ScalarG's signature exists to prevent.

    The hooks MaNTA calls return a dict keyed by output name, and the names
    come from the spec -- ``declaredOutputs``, not the class attribute, so a
    case that builds its spec in ``__init__`` is served too. Each kind is
    indexed within itself, so ``index`` is the position among the profiles or
    among the totals and not in the declaration as a whole.

    Installed on the class, and only where the subclass writes the pure
    function, for `derive_boundary_value`'s two reasons: pybind11 caches the
    miss by type, and a case that writes ``ComputeOutputs`` by hand must keep
    it.
    """
    for pure, hook in (("output", "ComputeOutputs"), ("output_total", "ComputeOutputTotals")):
        if getattr(cls, pure, None) is getattr(base, pure, None):
            continue
        if hook in cls.__dict__:  # written by hand: leave it alone
            continue
        setattr(cls, hook, _OUTPUT_HOOKS[hook])


def derive_initial_state(cls, base):
    """Give `cls` the three-stage initial-condition hooks it has the pure
    functions for.

    A case that sets ``initialStateReadsGeometry = True`` writes one or both
    of::

        def initial_profiles(self, x, t0, params): ...            # {name: value}
        def initial_state(self, x, geometry, t0, params): ...     # {"Variable": ...}

    Both are pointwise and vmapped over the basis nodes, the shape every other
    pointwise hook on this base has: inside them `x` is one position and
    `geometry` is that point's slots, ``(nGeometry,)``, empty when nothing is
    attached.

    Both return a dict, where GEOMETRY-IO-PLAN's §4.3 sketched a `State` for
    the second. A `State` here would be two fields of answer and five of
    padding -- Flux, VariableDot and Scalars do not exist at t0 and Geometry is
    an argument -- and the dict is the hook's own contract one rank down, so a
    case writes the same keys whether it goes through this base or writes
    `InitialState` by hand. ``"Variable"`` is required; ``"Aux"`` is required
    when the case has auxiliary variables; ``"Derivative"`` is optional and
    leaving it out is how a case asks MaNTA for the derivative of the
    interpolated u0, which is what one whose u0 is a product of the geometry
    wants.

    Installed on the class, and only where the subclass writes the pure
    function, for `derive_boundary_value`'s two reasons.
    """
    for pure, hook in (("initial_profiles", "InitialProfilesAt"),
                       ("initial_state", "InitialState")):
        if getattr(cls, pure, None) is getattr(base, pure, None):
            continue
        if hook in cls.__dict__:  # written by hand: leave it alone
            continue
        setattr(cls, hook, _INITIAL_STATE_HOOKS[hook])


def _output_names(self, kind):
    return [o.name for o in self.declaredOutputs if o.kind == kind]


def _batched(states):
    """The State a batched hook is handed, with its empty fields partitioned
    away -- the same shape `MaNTA_Decorator` gives a pointwise one."""
    return eqx.partition(State.from_manta(states), lambda a: a is not None and a.size > 0)[0]


@functools.partial(jax.jit, static_argnums=(0, 1))
def _output_profile(self, index, states, positions, t, params):
    """One declared profile at every output point.

    The vmap is over the points, which is axis 0 of every per-point field --
    the caster hands (nPoints, nVars) dicts across, transposing the solver's
    (nVars, nPoints) -- so inside `output` the state is one point's: Variable
    is (nVars,) and Geometry (nGeometry,), as in every other pointwise hook.
    Scalars are global and `State.vmap_axes()` maps None over them.
    """
    f = type(self).output
    return jax.vmap(lambda s, x: f(self, index, s, x, t, params),
                    in_axes=(State.vmap_axes(), 0))(states, positions)


@functools.partial(jax.jit, static_argnums=(0, 1))
def _output_sum(self, index, states, integrator, t, params):
    return type(self).output_total(self, index, states, integrator, t, params)


def _ComputeOutputs(self, states, points, t):
    y = _batched(states)
    xs = jnp.asarray(points)
    return {
        name: np.asarray(_output_profile(self, i, y, xs, float(t), self.params))
        for i, name in enumerate(_output_names(self, MaNTA.OutputKind.Profile))
    }


def _ComputeOutputTotals(self, states, points, weights, phi_boundary, t):
    del points  # the nodal positions; a case integrates with `integrator`
    y = _batched(states)
    integrator = scalar_integrator(self, np.asarray(weights), np.asarray(phi_boundary))
    return {
        name: float(_output_sum(self, i, y, integrator, float(t), self.params))
        for i, name in enumerate(_output_names(self, MaNTA.OutputKind.Total))
    }


_OUTPUT_HOOKS = {
    "ComputeOutputs": _ComputeOutputs,
    "ComputeOutputTotals": _ComputeOutputTotals,
}


@functools.partial(jax.jit, static_argnums=(0,))
def _initial_profiles(self, positions, t0, params):
    f = type(self).initial_profiles
    return jax.vmap(lambda x: f(self, x, t0, params))(positions)


@functools.partial(jax.jit, static_argnums=(0,))
def _initial_state(self, positions, geometry, t0, params):
    """The vmap is over the points, which is axis 0 of the geometry the caster
    hands across -- (nPoints, nGeometry), transposing the solver's own."""
    f = type(self).initial_state
    return jax.vmap(lambda x, g: f(self, x, g, t0, params))(positions, geometry)


def _InitialProfilesAt(self, points, t0):
    out = _initial_profiles(self, jnp.asarray(points), float(t0), self.params)
    return {name: np.asarray(v) for name, v in out.items()}


def _InitialState(self, at, points, t0):
    out = _initial_state(self, jnp.asarray(points), jnp.asarray(at["Geometry"]),
                         float(t0), self.params)
    # A key left None is a key the case did not answer, which for "Derivative"
    # is how it asks for the derived q0. Dropping it here is what makes that
    # reach MaNTA as an absence rather than as a block of zeros.
    return {name: np.asarray(v) for name, v in out.items() if v is not None}


_INITIAL_STATE_HOOKS = {
    "InitialProfilesAt": _InitialProfilesAt,
    "InitialState": _InitialState,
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

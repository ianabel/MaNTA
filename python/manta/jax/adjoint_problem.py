import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx
import manta as MaNTA

from .integrator import scalar_integrator
from .state import State, MaNTA_Decorator, Physics_Decorator

from jax.flatten_util import ravel_pytree


def _identity(params):
    return params


class JAXAdjointProblem(MaNTA.AdjointProblem):
    """The adjoint problem of a JAX transport system, its parameters any pytree.

    ``params`` -- the transport system's by default -- may be a NamedTuple, an
    ``eqx.Module`` or any other pytree. ``param_filter`` picks the leaves that
    are parameters (default: every inexact array or Python float); the rest is
    held fixed. With spatial parameters each selected leaf is one parameter,
    one value per point; otherwise each element of each selected leaf is one,
    in ``ravel_pytree`` order, which is also the order of ``getName``.

    ``rebuild`` maps the pytree being differentiated to what the physics is
    handed, for a case whose physics reads quantities derived from its
    parameters (normalisations, say) when it is built: a gradient taken through
    ``rebuild`` sees how they move, one taken straight into the stored, derived
    values does not.

    The C++ adjoint interface carries no time, so the physics derivatives are
    taken at ``self.t`` (default 0, which is right for a time-independent
    case). A case whose physics depends on t sets it -- ``setTime(tFinal)`` --
    before the adjoint is solved.
    """

    def __init__(
        self,
        transport_system: MaNTA.TransportSystem,
        g,
        spatialParameters=False,
        params=None,
        param_filter=eqx.is_inexact_array_like,
        rebuild=None,
        t=0.0,
    ):
        MaNTA.AdjointProblem.__init__(self)
        self.g = g
        self.spatialParameters = spatialParameters
        self.ng = 1
        self.param_filter = param_filter
        self.rebuild = rebuild if rebuild is not None else _identity
        self.t = t

        self.nVars = transport_system.nVars
        self.nAux = transport_system.nAux

        self.sigma = transport_system.sigma
        self.source = transport_system.source
        # dAux() differentiates this the way dSigma()/dSources() do the other
        # two; reachable only with nAux > 0.
        self.aux = transport_system.aux

        # The scalar constraints, when the case writes them as a function of
        # the parameters; see manta.jax.scalars. None for a case that writes
        # ScalarG itself, which leaves dScalarG_dp nothing to differentiate.
        self.transport_system = transport_system
        self.nScalars = transport_system.nScalars
        self.scalar = getattr(transport_system, "scalar", None)

        self.UpperBoundarySensitivities = {}
        self.LowerBoundarySensitivities = {}
        self.np_boundary = 0
        # Fixed for the life of the problem: new parameters, a new problem.
        params = transport_system.params if params is None else params
        self.params = params
        diff, self._static = eqx.partition(params, self.param_filter)
        # arrays, not Python floats: the jitted cores below take them as
        # traced arguments, so a new value is not a new trace
        self._diff = jax.tree_util.tree_map(jnp.asarray, diff)
        leaves = jax.tree_util.tree_leaves(self._diff)
        if self.spatialParameters:
            n_internal = len(leaves)
        else:
            n_internal = sum(int(np.size(leaf)) for leaf in leaves)
        self.np = n_internal
        self._names = self._leaf_names()

    # ------------------------------------------------------ parameters --

    def setTime(self, t):
        """The time the physics derivatives are taken at."""
        self.t = t

    def _leaf_names(self):
        names = []
        for path, leaf in jax.tree_util.tree_flatten_with_path(self._diff)[0]:
            name = jax.tree_util.keystr(path).lstrip(".")
            size = int(np.size(leaf))
            if self.spatialParameters or size == 1:
                names.append(name)
            else:
                names.extend(f"{name}[{i}]" for i in range(size))
        return names

    def _physics_params(self, diff, static):
        return self.rebuild(eqx.combine(diff, static))

    @property
    def _diff_axis(self):
        return 0 if self.spatialParameters else None

    def _rows(self, grads):
        """vmapped gradient pytrees -> (np_internal, nPoints).

        Spatial: each leaf is (nPoints,), one row each. Otherwise each leaf is
        (nPoints, *leaf_shape), flattened per point.
        """
        leaves = jax.tree_util.tree_leaves(grads)
        if not leaves:
            return jnp.zeros((0, 0))
        nPoints = leaves[0].shape[0]
        return jnp.concatenate(
            [jnp.reshape(leaf, (nPoints, -1)) for leaf in leaves], axis=1
        ).T

    def _param_grad(self, f, states, positions, diff, static):
        """d f(state, x, params) / d params at every point, (np_internal, nPoints).

        Everything that can change between calls -- diff, static, and the time
        f closes over -- is an argument of the jitted caller, never read off
        self: filter_jit holds self static, so its attributes are baked into
        the first trace.
        """

        def at(state, x, d):
            return f(state, x, self._physics_params(d, static))

        grads = jax.vmap(
            jax.grad(at, argnums=2), in_axes=(State.vmap_axes(), 0, self._diff_axis)
        )(states, positions, diff)
        return self._rows(grads)

    # ------------------------------------------------------- objective --

    @MaNTA_Decorator
    def gFn(self, i, states, positions):
        return self._gFn(states, positions, self._diff, self._static)

    @eqx.filter_jit
    def _gFn(self, states, positions, diff, static):
        return jax.vmap(
            lambda s, x, d: self.g(s, x, self._physics_params(d, static)),
            in_axes=(State.vmap_axes(), 0, self._diff_axis),
        )(states, positions, diff)

    @MaNTA_Decorator
    def dgFndp(self, gIndex, states, positions):
        return self._dgFndp(states, positions, self._diff, self._static)

    @eqx.filter_jit
    def _dgFndp(self, states, positions, diff, static):
        g = self._param_grad(self.g, states, positions, diff, static)
        # Rows only: a boundary parameter is not read by g.
        return jnp.pad(g, pad_width=((0, self.np_boundary), (0, 0)))

    @MaNTA_Decorator
    def dg(self, i, states, positions):
        out = self._dg_pointwise(states, positions, self._diff, self._static)
        if self.nScalars > 0:
            # The pointwise dg/dmu, integrated: MaNTA wants dG/dmu, the
            # derivative of the objective itself, and G is weights . g over
            # these points.
            weights = jnp.asarray(self._objective_weights(len(positions)))
            out = eqx.tree_at(lambda s: s.Scalars, out, weights @ out.Scalars)
        return out

    @eqx.filter_jit
    def _dg_pointwise(self, states, positions, diff, static):
        return jax.vmap(
            lambda s, x, d: jax.grad(self.g, argnums=0)(
                s, x, self._physics_params(d, static)
            ),
            in_axes=(State.vmap_axes(), 0, self._diff_axis),
        )(states, positions, diff)

    def _objective_weights(self, nPoints):
        """The quadrature G is integrated with, over the physics nodes of the
        level the case was last handed a plan for."""
        plan = self.transport_system.evaluationPlan
        weights = np.asarray(
            MaNTA.getPhysicsWeights(plan.grid.cellBoundaries(), plan.k, plan.superconvergent)
        )
        if len(weights) != nPoints:
            raise RuntimeError(
                f"dg was handed {nPoints} points, but the evaluation plan's physics "
                f"nodes number {len(weights)}"
            )
        return weights

    def dScalarG_dp(self, s, states, states_dot, abscissae, weights, phi_boundary, t):
        """dG_s/dp, the gradient of the case's `scalar` in its parameters.

        A length-np vector, or (np, nPoints) with spatial parameters, in the
        order dgFndp uses, with zero rows for the boundary parameters a scalar
        constraint cannot read.
        """
        if self.scalar is None:
            raise NotImplementedError(
                f"{type(self.transport_system).__name__} has global scalars but writes "
                "ScalarG itself, so their parameter derivative cannot be derived: "
                "define scalar(index, states, states_dot, integrator, t, params) on "
                "it instead, or override dScalarG_dp on its adjoint problem."
            )
        states_, _ = eqx.partition(State.from_manta(states), lambda x: x.size > 0)
        states_dot_, _ = eqx.partition(State.from_manta(states_dot), lambda x: x.size > 0)
        integrator = scalar_integrator(
            self.transport_system, jnp.asarray(weights), jnp.asarray(phi_boundary)
        )
        static = self._static
        dp = jax.grad(
            lambda d: self.scalar(
                s, states_, states_dot_, integrator, t, self._physics_params(d, static)
            )
        )(self._diff)
        leaves = jax.tree_util.tree_leaves(dp)
        if self.spatialParameters:
            flat = jnp.stack([jnp.ravel(leaf) for leaf in leaves]) if leaves else jnp.zeros((0, 0))
            out = jnp.pad(flat, pad_width=((0, self.np_boundary), (0, 0)))
        else:
            flat, _ = ravel_pytree(dp)
            out = jnp.pad(flat, pad_width=(0, self.np_boundary))
        return np.asarray(out, dtype=float)

    # ------------------------------------------------- physics derivatives --

    @Physics_Decorator
    def ComputePhysicsDerivatives(self, states, positions):
        fluxes = [self.dSigma(i, states, positions) for i in range(self.nVars)]
        sources = [self.dSources(i, states, positions) for i in range(self.nVars)]
        aux = [self.dAux(i, states, positions) for i in range(self.nAux)]
        return [fluxes, sources, aux]

    def _physics_args(self):
        return jnp.asarray(self.t, dtype=float), self._diff, self._static

    @eqx.filter_jit
    def _physics_grad(self, fn, i, states, positions, t, diff, static):
        return self._param_grad(
            lambda s, x, p: fn(i, s, x, t, p), states, positions, diff, static
        )

    def dSigma(self, i, states, positions):
        return self._physics_grad(self.sigma, i, states, positions, *self._physics_args())

    def dSources(self, i, states, positions):
        return self._physics_grad(self.source, i, states, positions, *self._physics_args())

    def dAux(self, i, states, positions):
        return self._physics_grad(self.aux, i, states, positions, *self._physics_args())

    # --------------------------------------------- boundary sensitivities --

    def computeUpperBoundarySensitivity(self, i, pIndex):
        return (i, pIndex) in self.UpperBoundarySensitivities

    def computeLowerBoundarySensitivity(self, i, pIndex):
        return (i, pIndex) in self.LowerBoundarySensitivities

    def getName(self, pIndex):
        if pIndex < len(self._names):
            return self._names[pIndex]
        return "BoundaryCondition" + str(pIndex)

    def addUpperBoundarySensitivity(self, i):
        self.UpperBoundarySensitivities[(i, self.np)] = True
        self.np += 1
        self.np_boundary += 1

    def addLowerBoundarySensitivity(self, i):
        self.LowerBoundarySensitivities[(i, self.np)] = True
        self.np += 1
        self.np_boundary += 1

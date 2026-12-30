import jax
import jax.numpy as jnp
import numpy as np
import manta as MaNTA
from .adjoint_problem import JAXAdjointProblem
from typing import NamedTuple, Any
from functools import partial
from .state import MaNTA_Decorator, Physics_Decorator, State
from .scalars import ScalarConstraints
from .hooks import (InputCache, derive_boundary_value, derive_initial_state,
                    derive_outputs, jit_initial_hooks)
from .compiling import compile_programs, in_one_shape
from abc import abstractmethod
import equinox as eqx

"""
JAX-based transport system base class that overloads MaNTA TransportSystem.
Enables automatic differentiation of sigma and source terms using JAX.

A case writes its physics in one of two ways.

**The whole vector at a point** (`physics`), the form to prefer:

    def physics(self, state, x, t, params):
        return jnp.concatenate([fluxes, sources, aux])   # (2 nVars + nAux,)

Everything is then derived from it in two compiled programs: the values
(`ComputePhysics`, one vmap) and one reverse-mode Jacobian of the whole vector
(`ComputePhysicsDerivatives`), whose source rows carry the scalar coupling in
their Scalars block and which also answers `ComputeSourceTimeDerivatives` (its
VariableDot slice) from the same evaluation -- the solver asks for both on the
same states in turn, and the Jacobian is kept, keyed on its inputs
(`hooks.InputCache`). A quantity several fluxes
and sources share is computed once, in the case's own code, and traced once.
`sigma`, `source` and `aux` by index are the vector's components.

Either way each program compiles once, at the shape of the physics nodes, and
before the first residual: see `one_batch_shape` and `compile_ahead` on the class.

**Channel by channel** (`sigma`, `source`, `aux`, each with a traced `index`).
Every hook is then its own compiled program -- the values of each kind, and
their gradients -- and a case that writes its channels as a `lax.switch`
traces every branch in each. Kept for the cases written so; their scalar
coupling is batched too, from the `dSources` program they compile anyway.
"""


_BATCHED = (
    MaNTA.EvaluationEntry.ComputePhysics,
    MaNTA.EvaluationEntry.ComputePhysicsDerivatives,
    MaNTA.EvaluationEntry.ComputeSourceTimeDerivatives,
)


def _with_udot(states, udot):
    return eqx.tree_at(lambda s: s.VariableDot, states, udot, is_leaf=lambda leaf: leaf is None)


# Base class for JAX-based transport systems
class VectorizedTransportSystem(ScalarConstraints, MaNTA.TransportSystem):
    # A subclass may define physics(state, x, t, params) -> (2 nVars + nAux,):
    # the module docstring says what it buys.
    physics = None

    # Evaluate every batch at the shape of the physics nodes, a smaller one
    # padded by repeating its last point and a larger one split, so each program
    # compiles once. The exceptions are in `_batch_shape`.
    one_batch_shape = True

    # Compile the programs side by side at the first call of a run, rather than
    # each at the call that first needs it.
    compile_ahead = True

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        jit_initial_hooks(cls)
        # A case whose boundary data read the geometry writes one pure
        # `boundary_value(index, side, t, geometry, params)`; the three hooks
        # MaNTA calls are its value and two of its gradients. Installed only
        # when the case writes it, so a case with LowerBoundary/UpperBoundary
        # is untouched.
        derive_boundary_value(cls, VectorizedTransportSystem)
        # The same for the declared outputs: a case writing the pure
        # `output(index, state, x, t, params)` or
        # `output_total(index, states, integrator, t, params)` gets
        # ComputeOutputs and ComputeOutputTotals derived from them.
        derive_outputs(cls, VectorizedTransportSystem)
        derive_initial_state(cls, VectorizedTransportSystem)

    def __init__(self, spec, spatialParameters=False):
        MaNTA.TransportSystem.__init__(self, spec)
        self._check_scalar_hooks()
        self._jacobian_cache = InputCache()
        self._reads_udot = any(v.source_reads_time_derivatives for v in self.spec.variables)
        self._compiled_ahead = None

        self.dSourcedstate = jax.jit(jax.grad(self.source, argnums=1))
        self.dSigmadstate = jax.jit(jax.grad(self.sigma, argnums=1))

        self.dAuxdvars = jax.jit(jax.grad(self.aux, argnums=1))

        self.dInitialValue = jax.jit(jax.grad(self.InitialValue, argnums=1))

        self.vmap_axes = (State.vmap_axes(), 0, 0 if spatialParameters else None)

    @abstractmethod
    def LowerBoundary(self, index, t):
        raise NotImplementedError("LowerBoundary not implemented in derived class")

    @abstractmethod
    def UpperBoundary(self, index, t):
        raise NotImplementedError("UpperBoundary not implemented in derived class")

    """
    Base methods for vectorizing 
    """

    @property
    def _vector(self):
        """Whether the case writes its physics as one vector (`physics`)."""
        return callable(getattr(type(self), "physics", None))

    # The programs take the parameters as an argument. `self` is static, so
    # anything read off it is a constant of the first trace: read there,
    # self.params would go on giving the old physics after a driver replaced it.
    # filter_jit traces the arrays among them and keeps the rest -- a Python
    # float, a flag -- constant, compiling again when one changes. It would do
    # that to a Python index or time too, hence `_index` and jnp.asarray(t).

    @eqx.filter_jit
    def _physics_program(self, states, positions, t, params):
        return jax.vmap(lambda s, p, params: self.physics(s, p, t, params), in_axes=self.vmap_axes)(
            states, positions, params
        )

    @eqx.filter_jit
    def _jacobian_program(self, states, positions, t, params):
        return jax.vmap(
            lambda s, p, params: jax.jacrev(self.physics, argnums=0)(s, p, t, params), in_axes=self.vmap_axes
        )(states, positions, params)

    @eqx.filter_jit
    def _channel_program(self, kind, index, states, positions, t, params):
        """`kind` -- "sigma", "source" or "aux" -- of one index at every point."""
        f = getattr(self, kind)
        return jax.vmap(lambda s, p, params: f(index, s, p, t, params), in_axes=self.vmap_axes)(
            states, positions, params
        )

    @eqx.filter_jit
    def _channel_gradient_program(self, kind, index, states, positions, t, params):
        f = jax.grad(getattr(self, kind), argnums=1)
        return jax.vmap(lambda s, p, params: f(index, s, p, t, params), in_axes=self.vmap_axes)(
            states, positions, params
        )

    @staticmethod
    def _index(index):
        return jnp.asarray(index, dtype=jnp.int_)

    def _physics_v(self, states, positions, t):
        return self._physics_program(states, positions, jnp.asarray(t), self.params)

    def _jacobian_v(self, states, positions, t):
        """d(physics)/d(state) at every point: a State whose leaves carry the
        output's index after the point's, (points, outputs, ...)."""
        return self._jacobian_program(states, positions, jnp.asarray(t), self.params)

    # ------------------------------------------- one shape, compiled ahead --

    def _answers_the_solver(self):
        """Whether the solver's batched calls reach the hooks below. A case that
        overrides them may hand on batches of its own making, which are its to
        shape and to compile."""
        cls, base = type(self), VectorizedTransportSystem
        return (
            cls.ComputePhysics is base.ComputePhysics
            and cls.ComputePhysicsDerivatives is base.ComputePhysicsDerivatives
        )

    def _batch_shape(self, n):
        """The points per call to evaluate a batch of `n` at.

        The physics nodes' count, for any batch size the plan announces, unless:

        - it is visited on every residual. Padding costs run time in proportion
          to the points added, against one compile saved: for a large case the
          two break even after of order a hundred calls;
        - the parameters are spatial, one value per physics node, so that a
          batch elsewhere has none.
        """
        if not self.one_batch_shape or self.vmap_axes[2] == 0 or not self._answers_the_solver():
            return n
        plan = self.evaluationPlan
        if plan is None:
            return n
        nodes, announced = n, False
        for site in plan.sites:
            if site.kind == MaNTA.EvaluationKind.Residual:
                nodes = site.batchSize()
            if site.entry in _BATCHED and site.batchSize() == n:
                if site.cadence == MaNTA.EvaluationCadence.PerResidual:
                    return n
                announced = True
        return nodes if announced else n

    def _evaluate(self, program, states, positions, t):
        """program(states, positions, t), whose result carries the point first,
        in calls of `_batch_shape` points."""
        # The calls that build the initial condition come before there is a
        # du/dt and carry none. Zero is what the pointwise state reads there, and
        # it keeps the call to the residual's shape.
        filled = self._reads_udot and states.VariableDot is None
        if filled:
            states = _with_udot(states, jnp.zeros_like(states.Variable))
        self._compile_ahead(states, positions, t)
        out = in_one_shape(program, self._batch_shape(len(positions)), states, positions, t)
        return _with_udot(out, None) if filled and isinstance(out, State) else out

    def _compile_ahead(self, states, positions, t):
        """Compile what a run will call, once for each new set of physics nodes."""
        if not self.compile_ahead or not self._answers_the_solver():
            return
        plan = self.evaluationPlan
        if plan is None:
            return
        n = len(positions)
        if n == self._compiled_ahead or n != len(plan.points(MaNTA.EvaluationKind.Residual)):
            return
        self._compiled_ahead = n
        cls, t = type(self), jnp.asarray(t)
        rest = (states, positions, t, self.params)
        if self._vector:
            programs = [("values", cls._physics_program, rest), ("derivatives", cls._jacobian_program, rest)]
        else:
            kinds = ["sigma", "source"] + (["aux"] if self.nAux > 0 else [])
            programs = [
                (name.format(kind), program, (kind, self._index(0)) + rest)
                for kind in kinds
                for name, program in (("{}", cls._channel_program), ("d {}", cls._channel_gradient_program))
            ]
        programs += self._scalar_programs(states, float(t), plan)
        compile_programs([(name, program, (self,) + args) for name, program, args in programs])

    def _jacobian(self, states, positions, t):
        """`_jacobian_v`, kept until the inputs change: the solver asks for the
        physics derivatives and the time-derivative block on the same states in
        turn. The parameters are part of the key: a driver
        may change them between solves that revisit the same states."""
        return self._jacobian_cache.get(
            lambda s, p, t, params: self._evaluate(self._jacobian_v, s, p, t), states, positions, t, self.params
        )

    def _rows(self, values):
        """The vector's rows by kind, [fluxes, sources, aux], each a list over
        the index: arrays (points,) for values, States for derivatives."""
        nV = self.nVars
        rows = [jax.tree_util.tree_map(lambda a, i=i: a[:, i], values) for i in range(2 * nV + self.nAux)]
        return [rows[:nV], rows[nV : 2 * nV], rows[2 * nV :]]

    @Physics_Decorator
    def ComputePhysics(self, states, positions, t):
        if self._vector:
            return self._rows(self._evaluate(self._physics_v, states, positions, t))
        index = jnp.arange(0, self.nVars)
        fluxes = []
        sources = []
        aux = []
        for i in index:
            fluxes.append(self._evaluate(partial(self.SigmaFn_v, i), states, positions, t))
            sources.append(self._evaluate(partial(self.Sources_v, i), states, positions, t))

        for i in range(0, self.nAux):
            aux.append(self._evaluate(partial(self.AuxG_v, i), states, positions, t))

        return [fluxes, sources, aux]

    @Physics_Decorator
    def ComputePhysicsDerivatives(self, states, positions, t):
        if self._vector:
            return self._rows(self._jacobian(states, positions, t))
        index = jnp.arange(0, self.nVars)
        fluxes = []
        sources = []
        aux = []
        for i in index:
            fluxes.append(self._evaluate(partial(self.dSigma, i), states, positions, t))
            sources.append(self._evaluate(partial(self.dSources, i), states, positions, t))

        for i in range(0, self.nAux):
            aux.append(self._evaluate(partial(self.AuxGPrime_v, i), states, positions, t))

        return [fluxes, sources, aux]

    def SigmaFn_v(self, index, states, positions, t):
        return self._channel_program("sigma", self._index(index), states, positions, jnp.asarray(t), self.params)

    def Sources_v(self, index, states, positions, t):
        return self._channel_program("source", self._index(index), states, positions, jnp.asarray(t), self.params)

    def AuxG_v(self, index, states, positions, t):
        return self._channel_program("aux", self._index(index), states, positions, jnp.asarray(t), self.params)

    def dSigma(self, index, states, positions, t):
        return self._channel_gradient_program("sigma", self._index(index), states, positions, jnp.asarray(t), self.params)

    def dSources(self, index, states, positions, t):
        return self._channel_gradient_program("source", self._index(index), states, positions, jnp.asarray(t), self.params)

    def AuxGPrime_v(self, index, states, positions, t):
        return self._channel_gradient_program("aux", self._index(index), states, positions, jnp.asarray(t), self.params)

    def ComputeSourceTimeDerivatives(self, states, positions, t):
        """dS_i/d(udot_j) for every variable, one GlobalState dict each.

        The solver asks for this separately from ComputePhysicsDerivatives, and
        only when some variable declares `source_reads_time_derivatives`. It
        reads the block out of the **Variable** slice of each dict, because
        dS_i/d(udot_j) has the shape dS_i/du_j has and lands in the same block
        of the cell matrix, one factor of alpha apart.

        With `physics` it is the VariableDot slice of the one Jacobian, which
        ComputePhysicsDerivatives has usually just computed on these states
        (`_jacobian`). Channel by channel it is the gradient `dSources` already
        computes -- State.VariableDot is d(variable)/dt, so grad(source) carries
        this component beside the other four -- evaluated a second time, since
        the two are separate calls from the solver and nothing guarantees their
        order or that both happen.

        Physics_Decorator is not used: it walks a list of *lists* of States, and
        this returns one State per variable.
        """
        states_, empty = eqx.partition(State.from_manta(states), lambda x: x.size > 0)
        positions_ = jnp.array(positions)
        J = self._jacobian(states_, positions_, t) if self._vector else None

        out = []
        for i in range(0, self.nVars):
            grad = (
                jax.tree_util.tree_map(lambda a: a[:, self.nVars + i], J)
                if J is not None
                else self._evaluate(partial(self.dSources, i), states_, positions_, t)
            )
            block = eqx.combine(grad, empty).to_manta()
            out.append(
                {
                    "Variable": block["VariableDot"],
                    "Derivative": np.zeros_like(block["Derivative"]),
                    "Flux": np.zeros_like(block["Flux"]),
                    "Aux": np.zeros_like(block["Aux"]),
                    "Scalars": np.zeros_like(block["Scalars"]),
                }
            )
        return out

    @MaNTA_Decorator
    def dSources_dScalars(self, index, state, x, t):
        """dS_index/dmu, the Scalars component of `source`'s state gradient.

        The solver asks for this pointwise, at each physics node. With spatial
        parameters the node's own values are taken by position from the plan's
        residual points, which are the points the parameters are defined on.
        """
        params = self.params
        if self.vmap_axes[2] == 0:
            points = np.asarray(self.evaluationPlan.points(MaNTA.EvaluationKind.Residual))
            j = int(np.argmin(np.abs(points - float(x))))
            params = jax.tree_util.tree_map(lambda a: a[j], params)
        return self.dSourcedstate(index, state, x, t, params).Scalars

    def _node_params(self, x):
        """The parameters at physics node x: by position in the plan's residual
        points with spatial parameters, the shared ones otherwise."""
        params = self.params
        if self.vmap_axes[2] == 0:
            points = np.asarray(self.evaluationPlan.points(MaNTA.EvaluationKind.Residual))
            j = int(np.argmin(np.abs(points - float(x))))
            params = jax.tree_util.tree_map(lambda a: a[j], params)
        return params

    # d(flux, source, aux)/d(geometry), pointwise: the batched derivatives carry
    # no geometry component, so the coupled Jacobian asks for these per node,
    # for a case declaring geometryDerivatives = Analytic.
    @MaNTA_Decorator
    def dSigmaFn_dGeometry(self, index, state, x, t):
        return self.dSigmadstate(index, state, x, t, self._node_params(x)).Geometry

    @MaNTA_Decorator
    def dSources_dGeometry(self, index, state, x, t):
        return self.dSourcedstate(index, state, x, t, self._node_params(x)).Geometry

    @MaNTA_Decorator
    def dAuxG_dGeometry(self, index, state, x, t):
        return self.dAuxdvars(index, state, x, t, self._node_params(x)).Geometry

    """
    Sigma and source, and auxiliary functions to be overloaded in derived classes

    Parameters
    ----------
    index : int
        Variable index
    state : dict
        Dictionary containing "Variable", "Derivative", "Flux", "Aux" and "Scalars"
        arrays, plus "VariableDot" -- d(variable)/dt, which is an empty array
        unless some variable declares source_reads_time_derivatives
    x : float
        Spatial location
    t : float
        Time
    params : NamedTuple
        Transport system parameters, passed for JAX PyTree compatibility
    Returns
    -------
    float
        Computed sigma, source, or aux term
    """

    def sigma(self, index, state, x, t, params):
        """The flux of variable `index`: the case's own, or with `physics` the
        vector's component."""
        if self._vector:
            return self.physics(state, x, t, params)[index]
        raise NotImplementedError("sigma function not implemented in derived class")

    def source(self, index, state, x, t, params):
        """The source of variable `index`, as `sigma`."""
        if self._vector:
            return self.physics(state, x, t, params)[self.nVars + index]
        raise NotImplementedError("source function not implemented in derived class")

    def aux(self, index, state, x, t, params):
        """Aux constraint `index`, as `sigma`."""
        if self._vector:
            return self.physics(state, x, t, params)[2 * self.nVars + index]
        raise NotImplementedError("aux function not implemented in derived class")

    @abstractmethod
    def InitialValue(self, index, x):
        raise NotImplementedError("InitialValue must be implemented in derived class")

    @abstractmethod
    def InitialScalarValue(self, s):
        raise NotImplementedError("InitialScalarValue not implemented in derived class")

    @abstractmethod
    @partial(jax.jit, static_argnames=("self",))
    def InitialDerivative(self, index, x):
        return self.dInitialValue(index, x)

    @abstractmethod
    def InitialAuxValue(self, index, x):
        raise NotImplementedError("InitialAuxValue not implemented in derived class")

    @abstractmethod
    def InitialScalarDerivative(self, i, states, states_dot, integrator):
        raise NotImplementedError(
            "InitialScalarDerivative not implemented in derived class"
        )

    @abstractmethod
    def isScalarDifferential(self, s) -> bool:
        raise NotImplementedError(
            "isScalarDifferential not implemented in derived class"
        )

    """
    Create the adjoint problem associated with this transport system
    
    Returns
    -------
    JAXAdjointProblem
        The adjoint problem object
    """

    @abstractmethod
    def createAdjointProblem(self):
        raise NotImplementedError(
            "createAdjointProblem not implemented in derived class"
        )

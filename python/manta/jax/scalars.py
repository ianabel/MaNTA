"""Global scalar constraints for the JAX base classes, derived from one function.

A JAX case writes its physics as pure functions of the parameters -- `sigma`,
`source`, `aux` -- and the base classes derive every derivative MaNTA asks for
from them. `scalar` is the same thing for a global scalar constraint G_s:

    def scalar(self, index, states, states_dot, integrator, t, params): ...

`states` and `states_dot` are the State on the k+1 basis nodes (Scalars is the
(nScalars,) vector of global unknowns), `integrator` the quadrature over them,
and the return is G_s for scalar `index`. From it the base classes provide
`ScalarG` and `ScalarGPrime`, and `JAXAdjointProblem` provides `dScalarG_dp` --
the one derivative MaNTA has no default for.

`scalar` is optional, so a case that writes `ScalarG` and `ScalarGPrime` itself
goes on working: its methods override these. Such a case's adjoint has no
`params` to differentiate, and `dScalarG_dp` says so rather than assume zero.

**Every scalar at once** (`scalars`), the form to prefer when the constraints
share work -- a controller integrating the sources, say:

    def scalars(self, states, states_dot, integrator, t, params): ...  # (nScalars,)

`ScalarG` then reads one component of one compiled evaluation, kept for the
solver's calls on the same inputs (it asks once per scalar), and
`ScalarGPrime` is one reverse-mode Jacobian of the vector rather than a
gradient per scalar. `scalar(index, ...)` is derived from it, so the adjoint's
`dScalarG_dp` is unchanged.
"""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import manta as MaNTA
import numpy as np

from .hooks import InputCache
from .integrator import scalar_integrator
from .state import ScalarG_Decorator, ScalarGPrime_Decorator, State


class ScalarConstraints:
    """ScalarG and ScalarGPrime from a case's `scalar` or `scalars`, for either
    JAX base."""

    # A subclass may define scalars(states, states_dot, integrator, t, params)
    # -> (nScalars,): the module docstring says what it buys.
    scalars = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # `scalar` from `scalars`, for the adjoint and for anything wanting one
        # constraint, unless the case writes its own.
        if callable(getattr(cls, "scalars", None)) and not callable(getattr(cls, "scalar", None)):
            cls.scalar = lambda self, index, *args: self.scalars(*args)[index]

    @property
    def _scalars_vector(self):
        return callable(getattr(type(self), "scalars", None))

    def _check_scalar_hooks(self):
        # At construction rather than at the first residual: without either form
        # there is nothing to evaluate, and the trampoline's own check for the
        # hook would be satisfied by the defaults below.
        if self.nScalars == 0 or hasattr(self, "scalar"):
            return
        if type(self).ScalarG is ScalarConstraints.ScalarG:
            raise TypeError(
                f"{type(self).__name__} declares {self.nScalars} global scalar(s) "
                "but defines neither scalar(index, states, states_dot, integrator, "
                "t, params) nor ScalarG and ScalarGPrime."
            )

    @ScalarG_Decorator
    def ScalarG(self, index, states, states_dot, integrator, t):
        if self._scalars_vector:
            if not hasattr(self, "_scalars_cache"):
                self._scalars_cache = InputCache()
            values = self._scalars_cache.get(
                self._scalars_values, states, states_dot, integrator, t, self.params
            )
            return values[index]
        return self.scalar(index, states, states_dot, integrator, t, self.params)

    @partial(jax.jit, static_argnames=("self",))
    def _scalars_values(self, states, states_dot, integrator, t, params):
        return self.scalars(states, states_dot, integrator, t, params)

    @ScalarGPrime_Decorator
    def ScalarGPrime(self, states, states_dot, integrator, t):
        """d G_s / d state and d G_s / d state_dot, for every scalar.

        A pair of lists, each of nScalars States: the gradient of `scalar` with
        respect to the state, which carries the weights `scalar` integrates
        with, and with respect to its time derivative (identically zero for an
        algebraic scalar).
        """
        return self._scalar_gradients(states, states_dot, integrator, t, self.params)

    # Compiled once per shape, gradients and all. Taking jax.grad of `scalar`
    # afresh on every call re-transforms it each time -- even a jitted `scalar`
    # -- instead of running compiled code, and ScalarGPrime is called on every
    # Jacobian build.
    @partial(jax.jit, static_argnames=("self",))
    def _scalar_gradients(self, states, states_dot, integrator, t, params):
        if self._scalars_vector:
            # One Jacobian of the vector: leaves carry the scalar's index first.
            dG, dGdot = jax.jacrev(self.scalars, argnums=(0, 1))(states, states_dot, integrator, t, params)
            split = lambda tree, s: jax.tree_util.tree_map(lambda a: a[s], tree)  # noqa: E731
            return [[split(dG, s) for s in range(self.nScalars)], [split(dGdot, s) for s in range(self.nScalars)]]
        grad = jax.grad(self.scalar, argnums=(1, 2))
        dG, dGdot = [], []
        for s in range(self.nScalars):
            d, ddot = grad(s, states, states_dot, integrator, t, params)
            dG.append(d)
            dGdot.append(ddot)
        return [dG, dGdot]

    def _scalar_programs(self, states, t, plan):
        """What ScalarG and ScalarGPrime will call, as `compile_programs` takes
        it: on the basis nodes, with the fields `states` has there but du/dt,
        which arrives as a state of its own and without the geometry."""
        cls, base = type(self), ScalarConstraints
        if self.nScalars == 0 or not callable(getattr(self, "scalar", None)):
            return []
        n = len(plan.points(MaNTA.EvaluationKind.ScalarJacobian))

        def zeros(geometry):
            at = lambda a: None if a is None else jnp.zeros((n,) + a.shape[1:], a.dtype)  # noqa: E731
            y = State(
                at(states.Variable), at(states.Derivative), at(states.Flux), at(states.Aux),
                states.Scalars, None, at(states.Geometry) if geometry else None,
            )  # fmt: skip
            return eqx.partition(y, lambda a: a is not None and a.size > 0)[0]

        integrator = scalar_integrator(self, np.zeros(n), np.zeros((plan.k + 1, 2)))
        args = (zeros(True), zeros(False), integrator, t, self.params)
        programs = []
        if self._scalars_vector and cls.ScalarG is base.ScalarG:
            programs.append(("scalars", cls._scalars_values, args))
        if cls.ScalarGPrime is base.ScalarGPrime:
            programs.append(("d scalars", cls._scalar_gradients, args))
        return programs

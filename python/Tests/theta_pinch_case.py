"""ThetaPinchDiffusion, written again as a Python case reading the geometry.

The C++ case (PhysicsCases/ThetaPinchDiffusion.cpp) is an
AutodiffTransportSystem; this one writes its derivatives by hand, geometry
derivatives included, so that a run of it against the C++ field model checks
the Python half of the coupling: ``state.geom`` by slot name, and the three
``d*_dGeometry`` hooks the coupled Jacobian is built from.

Isothermal density transport on the normalised flux x, evolving N = V' n:

    sigma_hat = V' D <|grad x|^2> dn/dx,   n = N / V',
                dn/dx = (q - n dV'/dx) / V',   D = D0 (Bref / B)^gamma
    S         = V' S0 exp(-x^2 / w^2)
    G         = p - T N / V' = 0          (the pressure, as the aux variable)

With n eliminated, sigma_hat = D g2 (q - N V'_x / V').
"""

import math

import numpy as np

import manta


class PythonThetaPinch(manta.TransportSystem):
    variables = [
        manta.Field(
            "N",
            "particles per unit flux per unit length, V' n",
            "n0 a^2",
            lower=manta.Neumann,
            upper=manta.Dirichlet,
        )
    ]
    aux = [manta.Aux("p", "pressure, in units where 2 mu0 = 1", "B0^2")]
    regrid = manta.Regrid.InPlace
    readsGeometry = True
    geometryDerivatives = manta.GeometryDerivatives.Analytic

    def __init__(self, temperature=0.3, D0=0.5, gamma=2.0, Bref=1.0,
                 source=1.0, width=0.3, edge=0.1, centre=1.0, wall_radius=1.0):
        super().__init__()
        self.T, self.D0, self.gamma, self.Bref = temperature, D0, gamma, Bref
        self.S0, self.width = source, width
        self.edge, self.centre = edge, centre
        self.wallA = math.pi * wall_radius**2
        self.slots_seen = None

    # By name: the field model's slot names, which this case was never told
    # except through the state.
    def metric(self, state):
        g = state.geom
        if self.slots_seen is None:
            self.slots_seen = len(g)
        return g["Vprime"], g["dVprime_dx"], g["gradx2"], g["B"]

    def D(self, B):
        return self.D0 * (self.Bref / B) ** self.gamma

    def SigmaFn(self, i, state, x, t):
        Vp, dVp, g2, B = self.metric(state)
        N, q = state.u[0], state.q[0]
        return self.D(B) * g2 * (q - N * dVp / Vp)

    def dSigmaFn_du(self, i, state, x, t):
        Vp, dVp, g2, B = self.metric(state)
        return np.array([-self.D(B) * g2 * dVp / Vp])

    def dSigmaFn_dq(self, i, state, x, t):
        Vp, dVp, g2, B = self.metric(state)
        return np.array([self.D(B) * g2])

    def dSigmaFn_dGeometry(self, i, state, x, t):
        Vp, dVp, g2, B = self.metric(state)
        N, q = state.u[0], state.q[0]
        D = self.D(B)
        sigma = D * g2 * (q - N * dVp / Vp)
        return np.array([
            D * g2 * N * dVp / Vp**2,
            -D * g2 * N / Vp,
            D * (q - N * dVp / Vp),
            -self.gamma * sigma / B,
        ])

    def profile(self, x):
        return math.exp(-x * x / (self.width * self.width))

    def Sources(self, i, state, x, t):
        Vp = self.metric(state)[0]
        return Vp * self.S0 * self.profile(x)

    def dSources_dGeometry(self, i, state, x, t):
        return np.array([self.S0 * self.profile(x), 0.0, 0.0, 0.0])

    def AuxG(self, i, state, x, t):
        Vp = self.metric(state)[0]
        return state.phi[0] - self.T * state.u[0] / Vp

    def AuxGPrime(self, i, out, state, x, t):
        Vp = self.metric(state)[0]
        out.u[0] = -self.T / Vp
        out.phi[0] = 1.0

    def dAuxG_dGeometry(self, i, state, x, t):
        Vp = self.metric(state)[0]
        return np.array([self.T * state.u[0] / Vp**2, 0.0, 0.0, 0.0])

    def dSources_dPhi(self, i, state, x, t):
        return np.zeros(1)

    def dSigma_dPhi(self, i, state, x, t):
        return np.zeros(1)

    def LowerBoundary(self, i, t):
        return 0.0

    def UpperBoundary(self, i, t):
        return self.wallA * self.edge

    def InitialValue(self, i, x):
        return self.wallA * (self.edge + (self.centre - self.edge) * (1.0 - x * x))

    def InitialDerivative(self, i, x):
        return self.wallA * (self.centre - self.edge) * (-2.0 * x)

    def InitialAuxValue(self, i, x):
        return self.T * (self.edge + (self.centre - self.edge) * (1.0 - x * x))


def jax_theta_pinch(scalars=False, vectorized=False, pointwise_scalar_hook=True,
                    boundary_geometry=False, declare_outputs=False,
                    declare_initial_state=False, **kwargs):
    """The same case on manta.jax, its geometry derivatives by autodiff.

    Built in a function so the module imports without JAX; the caller needs
    float64 enabled.

    With ``scalars``, two global scalars that read the geometry, the shape of a
    mirror's controllers: an algebraic M = Int n B dx (n = N / V', the density
    read through the geometry) feeding back into the source, and a differential
    H with dH/dt = M, whose initial derivative is Int n B dx again -- read off
    the geometry InitialScalarDerivative is handed. The geometry each hook saw
    is recorded, by shape.

    With ``vectorized``, the case is a ``VectorizedTransportSystem``, whose
    batched source derivative carries dS/dmu at every node. Without
    ``pointwise_scalar_hook`` it then has no ``dSources_dScalars`` at all, as
    pybind11's lookup sees it, so the source–scalar coupling can come only from
    that batched block.

    With ``boundary_geometry``, the wall holds a density rather than a value of
    N: the datum is ``V'(1) n_edge``, written as the pure ``boundary_value``
    that manta.jax derives ``BoundaryValue`` and its two gradients from. The
    gradient in the geometry is the one that matters -- it is the boundary's
    factor of the coupled Jacobian, and nothing else in the case produces it.

    With ``declare_outputs``, the density ``n = N / V'`` as a declared profile
    and ``Int V' dx`` as a declared total, written as the pure ``output`` and
    ``output_total`` that manta.jax derives ``ComputeOutputs`` and
    ``ComputeOutputTotals`` from. The shapes each hook is handed are recorded,
    which is how the vmap's orientation is checked from inside the call.

    With ``declare_initial_state``, the whole initial condition is formed from the
    geometry: the density ``n`` as a physical profile and ``N = V' n`` on the
    equilibrium solved from it, written as the pure ``initial_profiles`` and
    ``initial_state`` that manta.jax derives ``InitialProfilesAt`` and
    ``InitialState`` from, with the shapes recorded for the same reason. With
    ``scalars`` as well, ``InitialScalarValueFromState`` is written by hand --
    there is no pure form of it -- and gives H the quarter of ``Int n B dx``
    that makes it tell its geometry-free guess of 0 apart on sight.
    """
    from typing import NamedTuple

    import jax.numpy as jnp

    from manta.jax import JAXTransportSystem, VectorizedTransportSystem

    assert pointwise_scalar_hook or vectorized, "only a vectorised case may omit the hook"

    class Params(NamedTuple):
        D0: float
        T: float

    class JAXThetaPinch(VectorizedTransportSystem if vectorized else JAXTransportSystem):
        readsGeometry = True
        geometryDerivatives = manta.GeometryDerivatives.Analytic
        regrid = manta.Regrid.InPlace
        boundaryReadsGeometry = boundary_geometry

        def __init__(self, D0=0.5, T=0.3, scalars=False):
            self.with_scalars = scalars
            super().__init__(
                manta.SystemSpec(
                    variables=list(PythonThetaPinch.variables),
                    scalars=[
                        manta.Scalar("M", "Int n B dx"),
                        manta.Scalar("H", "Int M dt", differential=True),
                    ]
                    if scalars
                    else [],
                    aux=list(PythonThetaPinch.aux),
                )
            )
            self.scalar_geometry, self.initial_derivative_geometry = [], []
            self.output_shapes, self.total_shapes = [], []
            self.profile_shapes, self.state_shapes = [], []
            self.scalar_from_state = []
            self.params = Params(D0=D0, T=T)
            self.gamma, self.S0, self.width = 2.0, 1.0, 0.3
            self.edge, self.centre, self.wallA = 0.1, 1.0, math.pi

        def sigma(self, index, state, x, t, params):
            Vp, dVp, g2, B = (state.Geometry[s] for s in range(4))
            D = params.D0 * (1.0 / B) ** self.gamma
            return D * g2 * (state.Derivative[0] - state.Variable[0] * dVp / Vp)

        def source(self, index, state, x, t, params):
            S = state.Geometry[0] * self.S0 * jnp.exp(-x * x / (self.width * self.width))
            return S * (1.0 + 0.1 * state.Scalars[0]) if self.with_scalars else S

        # Only with `scalars`: G_M = M - Int n B dx, G_H = dH/dt - M.
        def scalar(self, index, states, states_dot, integrator, t, params):
            self.scalar_geometry.append(tuple(states.Geometry.shape))
            if index == 0:
                n = states.Variable[:, 0] / states.Geometry[:, 0]
                return states.Scalars[0] - integrator(n * states.Geometry[:, 3])
            return states_dot.Scalars[1] - states.Scalars[0]

        def InitialScalarValue(self, s):
            return 1.0 if s == 0 else 0.0

        def InitialScalarDerivative(self, s, states, states_dot, weights):
            g = np.asarray(states["Geometry"])
            self.initial_derivative_geometry.append(g.shape)
            n = np.asarray(states["Variable"])[:, 0] / g[:, 0]
            return float(np.dot(n * g[:, 3], np.asarray(weights)))

        def aux(self, index, state, x, t, params):
            return state.Aux[0] - params.T * state.Variable[0] / state.Geometry[0]

        def LowerBoundary(self, index, t):
            return 0.0

        def UpperBoundary(self, index, t):
            return self.wallA * self.edge

        # Only with `boundary_geometry`: the wall value is V' there times the
        # edge density. One pure function; manta.jax turns it into
        # BoundaryValue, dBoundaryValue_dt and dBoundaryValue_dGeometry.
        if boundary_geometry:

            def boundary_value(self, index, side, t, geometry, params):
                if side == manta.BoundarySide.Upper:
                    return geometry[0] * self.edge
                return jnp.asarray(0.0)

        # Only with `declare_outputs`: one profile and one total, written as
        # pure functions. The shapes are appended at trace time -- `self` is a
        # jit constant, so each program traces once -- which is all a check of
        # the vmap's orientation needs.
        if declare_outputs:
            outputs = [
                manta.Output("n", "density, N / V'", "n0"),
                manta.Output("area", "Int V' dx", "", kind=manta.OutputKind.Total),
            ]

            def output(self, index, state, x, t, params):
                self.output_shapes.append(
                    (tuple(state.Variable.shape), tuple(state.Geometry.shape))
                )
                return state.Variable[0] / state.Geometry[0]

            def output_total(self, index, states, integrator, t, params):
                self.total_shapes.append(tuple(states.Geometry.shape))
                return integrator(states.Geometry[:, 0])

        if declare_initial_state:
            initialStateReadsGeometry = True

            def initial_profiles(self, x, t0, params):
                self.profile_shapes.append(jnp.shape(x))
                n = self.edge + (self.centre - self.edge) * (1.0 - x * x)
                return {"n": n, "p": params.T * n}

            def initial_state(self, x, geometry, t0, params):
                self.state_shapes.append((jnp.shape(x), jnp.shape(geometry)))
                n = self.edge + (self.centre - self.edge) * (1.0 - x * x)
                # No "Derivative": q0 is the derivative of the interpolated
                # V' n, which this cannot write -- dV'/dx is not here.
                return {
                    "Variable": jnp.atleast_1d(geometry[0] * n),
                    "Aux": jnp.atleast_1d(params.T * n),
                }

            if scalars:
                # Written by hand: there is no pure form, and a controller
                # reading the state it starts from is exactly what the hook is
                # for. M is algebraic and IDACalcIC would correct any guess;
                # H is differential and keeps what it is given, so H at t0 is
                # the one place the returned number is visible from outside.
                def InitialScalarValueFromState(self, s, at, points, weights, t0):
                    g = np.asarray(at["Geometry"])
                    n = np.asarray(at["Variable"])[:, 0] / g[:, 0]
                    whole = float(np.dot(n * g[:, 3], np.asarray(weights)))
                    self.scalar_from_state.append((s, g.shape, len(points),
                                                   len(weights), t0, whole))
                    return whole if s == 0 else 0.25 * whole

        def InitialValue(self, index, x):
            return self.wallA * (self.edge + (self.centre - self.edge) * (1.0 - x * x))

        def InitialAuxValue(self, index, x):
            return 0.3 * (self.edge + (self.centre - self.edge) * (1.0 - x * x))

        # An objective reading the geometry: the density weighted by the field,
        # so dG/dD0 reaches G through B as well as through N.
        def g(self, state, x, params):
            return state.Geometry[3] * state.Variable[0]

        def createAdjointProblem(self):
            from manta.jax import JAXAdjointProblem

            return JAXAdjointProblem(self, self.g)

    if pointwise_scalar_hook:
        return JAXThetaPinch(scalars=scalars, **kwargs)

    class WithoutPointwiseCoupling(JAXThetaPinch):
        def __getattribute__(self, name):
            if name == "dSources_dScalars":
                raise AttributeError(name)
            return super().__getattribute__(name)

    return WithoutPointwiseCoupling(scalars=scalars, **kwargs)

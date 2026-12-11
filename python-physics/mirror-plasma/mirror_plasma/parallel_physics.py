import jax.numpy as jnp
from .plasma_state import (
    MirrorPlasmaParams,
    MirrorPlasmaState,
)
import optimistix as optx
import jax
import equinox as eqx


@jax.jit
def InitialPhiValue(state: MirrorPlasmaState, x, t, params: MirrorPlasmaParams):
    def func(phi, args):
        state_new = eqx.tree_at(lambda s: s.phi, state, phi)
        return AmbipolarConstraint(state_new, x, t, params)

    solver = optx.Newton(rtol=1e-4, atol=1e-4)
    sol = optx.root_find(func, solver, 0.0)
    phi_g = sol.value
    return phi_g


def ParallelCurrent(state: MirrorPlasmaState, x, t, params: MirrorPlasmaParams):
    return (
        IonPastukhovLossRate(state, x, t, params)
        / params.Constants.DensityEquationNormalization()
        - ElectronPastukhovLossRate(state, x, t, params)
        / params.Constants.DensityEquationNormalization()
    )


def CentrifugalPotential(state: MirrorPlasmaState, x, t, params: MirrorPlasmaParams):
    tau = state.Ti / state.Te
    return (
        1.0
        / (1.0 + tau)
        * (1.0 - 1.0 / params.MagneticField.MirrorRatio(x))
        * state.M**2
        / 2
    )


def Xi_i(state: MirrorPlasmaState, x, t, params: MirrorPlasmaParams):
    return CentrifugalPotential(state, x, t, params) + state.phi


def Xi_e(state: MirrorPlasmaState, x, t, params: MirrorPlasmaParams):
    return CentrifugalPotential(state, x, t, params) - state.Ti / state.Te * state.phi


def LogElectronPastukhovLossRate(
    state: MirrorPlasmaState, x, t, params: MirrorPlasmaParams
):
    """ln of ElectronPastukhovLossRate, formed in logs: the rate itself
    underflows where the confinement is strong, its log does not."""
    tau_ee = (
        params.Constants.ElectronCollisionTime(state.n, state.Te)
        * params.Constants.ReferenceElectronCollisionTime()
    )
    Sigma = 1 + params.Constants.Z_eff
    Xi = Xi_e(state, x, t, params)
    n = params.Constants.n0 * state.n
    prefactor = (
        2 * n * Sigma
        / (jnp.sqrt(jnp.pi) * tau_ee * jnp.log(params.MagneticField.MirrorRatio(x) * Sigma))
    )
    return jnp.log(prefactor) - Xi - jnp.log(Xi)


def ElectronPastukhovLossRate(
    state: MirrorPlasmaState, x, t, params: MirrorPlasmaParams
):
    return jnp.exp(LogElectronPastukhovLossRate(state, x, t, params))


def LogIonPastukhovLossRate(state: MirrorPlasmaState, x, t, params: MirrorPlasmaParams):
    """ln of IonPastukhovLossRate, formed in logs."""
    tau_i = (
        params.Constants.IonCollisionTime(state.n, state.Ti)
        * params.Constants.ReferenceIonCollisionTime()
    )
    Sigma = 1.0
    Xi = Xi_i(state, x, t, params)
    n = params.Constants.n0 * state.n
    prefactor = (
        2 * n * Sigma
        / (jnp.sqrt(jnp.pi) * tau_i * jnp.log(params.MagneticField.MirrorRatio(x) * Sigma))
    )
    return jnp.log(prefactor) - Xi - jnp.log(Xi)


def IonPastukhovLossRate(state: MirrorPlasmaState, x, t, params: MirrorPlasmaParams):
    return jnp.exp(LogIonPastukhovLossRate(state, x, t, params))


def AmbipolarConstraint(state: MirrorPlasmaState, x, t, params: MirrorPlasmaParams):
    """Zero parallel current, as ln(ion loss rate) - ln(electron loss rate) = 0:
    the same root as ParallelCurrent's, since both rates are positive, but
    with d/dphi = -(1 + 1/Xi_i) - (Ti/Te)(1 + 1/Xi_e), of order one however
    strong the confinement. The difference of the rates is exponentially
    flat in phi where both are exponentially small -- at the outer edge of
    the Fusion runs, 5e7 below the bulk -- and that near-singular pivot sent
    single Newton corrections to 1e8 and NaN, failing IDA at parameter
    values that depended only on its step-size history."""
    return LogIonPastukhovLossRate(state, x, t, params) - LogElectronPastukhovLossRate(
        state, x, t, params
    )

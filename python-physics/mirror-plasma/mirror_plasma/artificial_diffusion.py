"""Artificial diffusion, diagonal in the classical transport's forces.

Each flux adds ``geometry * coefficient * force`` inside its bracket, so the
term is scaled by that flux's own normalising constant (Gamma0, Pi0, qi0,
qe0). The force is the one the classical flux is driven by:

    Gamma  n U, with U the friction force of (3.4) (MirrorPlasma.Uei)
    Pi     d omega / d psi
    qi     d Ti / d psi
    qe     d Te / d psi

so the added transport matrix is diagonal and non-negative in the forces
(U, d omega, d Ti, d Te), and its entropy production is non-negative: it is
Onsager-symmetric, as the classical matrix is. Driving the density by n U
rather than d n / d psi matters: U carries the inertial and thermal forces
the classical Gamma is driven by, and a d n / d psi diffusion fights them
wherever they point up the density gradient. A coefficient for Gamma is
correspondingly ~100x below what a d n / d psi one needed.

The coefficient is ``ADCoefficient * exp(-t / ADDecayRates) + w * ADFinalCoeffs``
per channel (``ADCoefficient`` may be one number for all four). The decaying
part is a start-up aid, uniform in space. The constant part is what is left
at late times, and w says where:

  ADLarmor = 0   w = 1: uniform, as everywhere at start-up.
  ADLarmor > 0   w = (rho_i / (ADLarmor L))^2, L = |X / dX/dR| the gradient
                 length of the channel's own variable X (n, omega, Ti, Te)
                 and rho_i the ion Larmor radius at the local B. Uncapped, so
                 a gradient steepening toward the Larmor scale always meets
                 more diffusion; ~0 in a core whose gradient lengths are many
                 Larmor radii, so the core is left classical.

With the Larmor weight the density's late-time part drives the diffusive part
of n U alone, (1 + Ti / (Z Te)) dn/dpsi: the temperature and rotation parts of
n U pinch toward the inner wall, and a weight that grows at the wall would
steepen the layer it is there to spread.

Without the density's term classical transport at supersonic rotation forms
density filaments; the angular momentum's spreads the viscous heating of the
inner-edge layer, which classical viscosity alone is far too small to do.
"""

import jax.numpy as jnp

from .plasma_state import Channel, MirrorPlasmaParams, MirrorPlasmaState


def larmor_weight(state: MirrorPlasmaState, channel: Channel, x, params: MirrorPlasmaParams):
    """w = (rho_i |dX/dR| / (ADLarmor |X|))^2 for the channel's variable X;
    1 when ADLarmor is 0 (the uniform coefficient)."""
    cfg = params.Config
    X, dXdpsi = {
        Channel.Density: (state.n, state.dndpsi),
        Channel.AngularMomentum: (state.omega, state.domegadpsi),
        Channel.IonEnergy: (state.Ti, state.dTidpsi),
        Channel.ElectronEnergy: (state.Te, state.dTedpsi),
    }[channel]
    rho = params.Constants.rho_i(state.Ti) * params.Constants.B0 / params.MagneticField.B(x)
    # d/dpsi = VPrime d/dx and d/dR = (d/dx) / (dR/dx)
    s_L = rho * dXdpsi / (state.VPrime * params.MagneticField.dRdx(x) * X)
    on = cfg.ADLarmor > 0
    return jnp.where(on, (s_L / jnp.where(on, cfg.ADLarmor, 1.0)) ** 2, 1.0)


def coefficient(channel: Channel, t, params: MirrorPlasmaParams, weight=1.0):
    """The channel's diffusion coefficient at time t; weight multiplies the
    late-time part only."""
    cfg = params.Config
    return (
        cfg.ADCoefficient[channel] * jnp.exp(-t / cfg.ADDecayRates[channel])
        + weight * cfg.ADFinalCoeffs[channel]
    )


def _geometry(state, channel):
    return state.R ** (4 if channel == Channel.AngularMomentum else 2) * state.VPrime


def bracket(state: MirrorPlasmaState, channel: Channel, force, x, t, params: MirrorPlasmaParams):
    """The artificial diffusion a flux adds inside its bracket: that flux's
    classical force (d omega, d Ti or d Te per psi) times the coefficient and
    the flux's own geometric factor, R^4 V' for Pi and R^2 V' for the rest.
    Gamma's is density_bracket."""
    w = larmor_weight(state, channel, x, params)
    return _geometry(state, channel) * coefficient(channel, t, params, w) * force


def density_bracket(state: MirrorPlasmaState, Uei, x, t, params: MirrorPlasmaParams):
    """Gamma's artificial diffusion: the start-up part on n U; the late-time
    part on n U when uniform (ADLarmor = 0), on (1 + Ti / (Z Te)) dn/dpsi
    with the Larmor weight."""
    cfg = params.Config
    ch = Channel.Density
    nU = state.n * Uei
    tau = state.Ti / (params.IonSpecies.Charge * state.Te)
    late = jnp.where(
        cfg.ADLarmor > 0,
        larmor_weight(state, ch, x, params) * (1.0 + tau) * state.dndpsi,
        nU,
    )
    return _geometry(state, ch) * (
        cfg.ADCoefficient[ch] * jnp.exp(-t / cfg.ADDecayRates[ch]) * nU
        + cfg.ADFinalCoeffs[ch] * late
    )

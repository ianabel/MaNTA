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

The coefficient is ``ADCoefficient * exp(-t / ADDecayRates) + ADFinalCoeffs``
per channel (``ADCoefficient`` may be one number for all four), uniform in
space. The decaying part is a start-up aid; the constant part is what is
left at late times. Without the density's term classical transport at
supersonic rotation forms density filaments; the angular momentum's spreads
the viscous heating of the inner-edge layer, which classical viscosity alone
is far too small to do.
"""

import jax.numpy as jnp

from .plasma_state import Channel, MirrorPlasmaParams, MirrorPlasmaState


def coefficient(channel: Channel, t, params: MirrorPlasmaParams):
    """The channel's diffusion coefficient at time t."""
    cfg = params.Config
    return (
        cfg.ADCoefficient[channel] * jnp.exp(-t / cfg.ADDecayRates[channel])
        + cfg.ADFinalCoeffs[channel]
    )


def bracket(state: MirrorPlasmaState, channel: Channel, force, t, params: MirrorPlasmaParams):
    """The artificial diffusion a flux adds inside its bracket: that flux's
    classical force (n U, d omega, d Ti or d Te per psi) times the
    coefficient and the flux's own geometric factor, R^4 V' for Pi and
    R^2 V' for the rest."""
    G = state.R ** (4 if channel == Channel.AngularMomentum else 2) * state.VPrime
    return G * coefficient(channel, t, params) * force

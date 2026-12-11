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
per channel (``ADCoefficient`` may be one number for all four). With
``ADResolution = 0`` the weight w is 1 and the coefficient is uniform in
space; otherwise w is resolution_weight, a measure of how badly the local
cell resolves the channel's own gradient, so the late-time AD lives where
the grid needs it -- the walls -- and the core is left classical. The decaying part is a start-up aid; the constant part is what is
left at late times. Without the density's term classical transport at
supersonic rotation forms density filaments; the angular momentum's spreads
the viscous heating of the inner-edge layer, which classical viscosity alone
is far too small to do.
"""

import jax.numpy as jnp

from .plasma_state import Channel, MirrorPlasmaParams, MirrorPlasmaState


def _weights(state: MirrorPlasmaState, channel: Channel, x, params: MirrorPlasmaParams):
    """(grid, Larmor) parts of the channel's weight, as resolution_weight
    describes; (1, 0) when both thresholds are 0, the uniform coefficient."""
    cfg = params.Config
    X, dXdpsi = {
        Channel.Density: (state.n, state.dndpsi),
        Channel.AngularMomentum: (state.omega, state.domegadpsi),
        Channel.IonEnergy: (state.Ti, state.dTidpsi),
        Channel.ElectronEnergy: (state.Te, state.dTedpsi),
    }[channel]
    inv_L = dXdpsi / (state.VPrime * X)  # (1/X) dX/dx; d/dpsi = VPrime d/dx
    h = jnp.interp(x, cfg.ADCellCentres, cfg.ADCellWidths)
    on_g = cfg.ADResolution > 0
    S = jnp.where(on_g, (h * inv_L / jnp.where(on_g, cfg.ADResolution, 1.0)) ** 2, 0.0)
    rho = params.Constants.rho_i(state.Ti) * params.Constants.B0 / params.MagneticField.B(x)
    s_L = jnp.abs(rho * inv_L / params.MagneticField.dRdx(x))  # d/dR = (d/dx) / (dR/dx)
    on_l = cfg.ADLarmor > 0
    larmor = jnp.where(on_l, (s_L / jnp.where(on_l, cfg.ADLarmor, 1.0)) ** cfg.ADLarmorPower, 0.0)
    grid = jnp.where(on_g | on_l, S / (1.0 + S), 1.0)
    return grid, larmor


def resolution_weight(state: MirrorPlasmaState, channel: Channel, x, params: MirrorPlasmaParams):
    """How close the channel's variable X (n, omega, Ti, Te) is to a gradient
    the model cannot carry, on two counts:

      grid     s   = (h / k) |dX/dx| / |X|, the cell width per polynomial
                     degree over the gradient length (threshold ADResolution)
      Larmor   s_L = rho_i |dX/dR| / |X|, the ion Larmor radius at the local
                     B over the gradient length in metres (threshold ADLarmor)

    combined as w = S / (1 + S) + (s_L / ADLarmor)^p with S = (s / ADResolution)^2
    and p = ADLarmorPower (2 by default). The grid part saturates at 1; the
    Larmor part does not, so a gradient steepening toward the Larmor radius
    always meets more diffusion, and a larger p makes that wall stiffer. ~0
    where both lengths are resolved. A threshold of 0 drops its term; both 0
    gives w = 1. h is interpolated between cell centres, so w is continuous."""
    g, l = _weights(state, channel, x, params)
    return g + l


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
    classical force (n U, d omega, d Ti or d Te per psi) times the
    coefficient and the flux's own geometric factor, R^4 V' for Pi and
    R^2 V' for the rest."""
    w = resolution_weight(state, channel, x, params)
    return _geometry(state, channel) * coefficient(channel, t, params, w) * force


def _electron_cross_weight(state, x, params):
    """Weight of the Gamma-qe cross terms: sqrt(w_n w_e), so the 2x2 block
    stays positive definite whatever the two channels' weights are."""
    return jnp.sqrt(
        resolution_weight(state, Channel.Density, x, params)
        * resolution_weight(state, Channel.ElectronEnergy, x, params)
    )


def density_bracket(state: MirrorPlasmaState, Uei, x, t, params: MirrorPlasmaParams):
    """Gamma's artificial diffusion. By default bracket(..., n U, ...).

    ADLarmorDensityGradient: the Larmor part of the weight drives the
    diffusive part of n U alone, (1 + Ti / (Z Te)) dn/dpsi, rather than n U,
    whose temperature and rotation parts pinch toward the inner wall.

    ADElectronOffDiagonal: adds the classical electron thermal coupling,
    -3/2 n sqrt(w_n w_e) dln Te/dpsi, with c_n; electron_bracket carries the
    symmetric partner. (Pi and qi need none: their m omega R^2 Gamma and
    -m (omega R)^2 Gamma / 2 terms already pair with U's d omega and d Ti
    parts, through the total Gamma.)"""
    cfg = params.Config
    ch = Channel.Density
    G = _geometry(state, ch)
    nU = state.n * Uei
    g, l = _weights(state, ch, x, params)
    tau = state.Ti / (params.IonSpecies.Charge * state.Te)
    larmor_force = jnp.where(cfg.ADLarmorDensityGradient, (1.0 + tau) * state.dndpsi, nU)
    c_n = cfg.ADFinalCoeffs[ch]
    out = G * (
        cfg.ADCoefficient[ch] * jnp.exp(-t / cfg.ADDecayRates[ch]) * nU
        + c_n * (g * nU + l * larmor_force)
    )
    cross = -1.5 * c_n * state.n * _electron_cross_weight(state, x, params) * state.dTedpsi / state.Te
    return out + jnp.where(cfg.ADElectronOffDiagonal, G * cross, 0.0)


def electron_bracket(state: MirrorPlasmaState, Uei, x, t, params: MirrorPlasmaParams):
    """qe's artificial diffusion: bracket(..., d Te, ...), plus, with
    ADElectronOffDiagonal, the partner of density_bracket's cross term and
    the classical 4.66 diagonal at the density coefficient:
    c_n n (4.66 w_e dTe/dpsi - 3/2 sqrt(w_n w_e) Te U). With Gamma's, the
    block in (Gamma, qe / Te) against (U, dln Te) is
    c_n n [[w_n, -3/2 s], [-3/2 s, 4.66 w_e]] with s^2 = w_n w_e: symmetric
    and positive definite, as the classical one is."""
    cfg = params.Config
    ch = Channel.ElectronEnergy
    G = _geometry(state, ch)
    base = bracket(state, ch, state.dTedpsi, x, t, params)
    c_n = cfg.ADFinalCoeffs[Channel.Density]
    w_e = resolution_weight(state, ch, x, params)
    s = _electron_cross_weight(state, x, params)
    extra = c_n * state.n * (4.66 * w_e * state.dTedpsi - 1.5 * s * state.Te * Uei)
    return base + jnp.where(cfg.ADElectronOffDiagonal, G * extra, 0.0)

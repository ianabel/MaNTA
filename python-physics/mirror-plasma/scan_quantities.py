"""Scalars for scan.py, and examples of writing one.

A quantity is any function ``f(final, params) -> float``:

    final.plasma   MirrorPlasmaState at the final time, each field an array
                   over final.x: n, pi, pe, Ti, Te, omega, R, VPrime, dndpsi, ...
    final.x        the output nodes, x in [0, 1], linear in volume
    final.t        the final time
    final.history  the global scalars over time, by name (RadialCurrent,
                   VoltageError, ...), and final.times their times
    params         MirrorPlasmaParams: .Config, .Constants, .MagneticField

Everything is normalised as the case normalises it; params.Constants has the
factors back to SI. Name one on the command line as ``module:function``, or
by bare name for one defined here:

    python scan.py plot NAME --quantity Q mystuff:edge_shear
"""

import numpy as np
import jax.numpy as jnp

FUSION_MEV, ALPHA_MEV = 17.6, 3.5


def average(final, f):
    """The volume average of a profile: x is linear in volume."""
    return float(np.trapezoid(np.broadcast_to(np.asarray(f), final.x.shape), final.x))


def P_alpha(final, params):
    """Alpha power, MW: the 3.5 MeV of each reaction that stays."""
    C = params.Constants
    s = final.plasma
    density = np.asarray(C.TotalAlphaPower(jnp.asarray(s.n), jnp.asarray(s.pi))) * float(C.HeatEquationNormalization())
    return average(final, density) * float(params.MagneticField.dV) / 1e6


def P_fus(final, params):
    """Total fusion power, MW: 17.6 MeV per reaction, neutrons included."""
    return P_alpha(final, params) * FUSION_MEV / ALPHA_MEV


def I_r(final, params):
    """Radial current, A."""
    return float(final.history["RadialCurrent"][-1]) * float(params.Constants.I0())


def P_in(final, params):
    """I_r V, MW: the power the voltage drives in."""
    return I_r(final, params) * float(params.Config.PlasmaVoltage) / 1e6


def Q(final, params):
    """P_fus / (I_r V)."""
    return P_fus(final, params) / P_in(final, params)


def n(final, params):
    """Volume-averaged density, 1e20 m^-3."""
    return average(final, final.plasma.n)


def Ti(final, params):
    """Density-weighted average Ti, keV."""
    return average(final, final.plasma.pi) / n(final, params)


def Te(final, params):
    """Density-weighted average Te, keV."""
    return average(final, final.plasma.pe) / n(final, params)


def Ti_peak(final, params):
    """Peak Ti over its average: the inner-edge layer."""
    return float(np.max(final.plasma.Ti)) / Ti(final, params)


def drift(final, params):
    """Relative change of the radial current over the last quarter of the
    run: how far from steady."""
    I, t = final.history["RadialCurrent"], final.times
    return float((I[-1] - np.interp(0.75 * t[-1], t, I)) / abs(I[-1]))


DEFAULT = ["Q", "P_fus", "P_in", "n", "Ti", "Ti_peak"]

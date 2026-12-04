"""DESC's profiles from MaNTA's: what self-consistency, in an optimisation or
by fixed-point iteration, sets DESC's pressure and current from.

* fit_even_pressure: an even power series in rho with p(1) = 0, the form the
  consistency runs give DESC's pressure (smooth -- a spline's slope rule
  switches branch inside a DESC step -- and dp/drho = 0 at the axis built in).
* current_from_JdotB: the current profile whose <J.B> is a given one, by
  Landreman & Catto (2012) eq. C3; iterated with equilibrium solves.
* JdotB_at: DESC's own <J.B> at given rho.
"""

import numpy as np
from desc.grid import LinearGrid
from desc.profiles import PowerSeriesProfile

# rho^0 .. rho^16, even
PRESSURE_MODES = np.arange(0, 17, 2)


def fit_even_pressure(rho, p, rho_edge=None, p_edge=None, modes=PRESSURE_MODES):
    """The even power series with p(1) = 0 closest to p at rho, in least
    squares; and, given them, to p_edge at rho_edge as well (the profile
    beyond MaNTA's last node, which nothing else pins). Returns the profile
    and the rms misfit at rho over max |p|."""
    rho = np.asarray(rho, dtype=float)
    p = np.asarray(p, dtype=float)
    if rho_edge is not None:
        rho_all = np.concatenate([rho, np.asarray(rho_edge, dtype=float)])
        p_all = np.concatenate([p, np.asarray(p_edge, dtype=float)])
    else:
        rho_all, p_all = rho, p
    A = np.stack([rho_all**m for m in modes], 1)
    B = A[:, 1:] - A[:, :1]  # c_0 = -sum c_k: p(1) = 0
    c = np.linalg.lstsq(B, p_all, rcond=None)[0]
    c = np.concatenate([[-c.sum()], c])
    fit = np.stack([rho**m for m in modes], 1) @ c
    misfit = float(np.sqrt(np.mean((fit - p) ** 2)) / np.abs(p).max())
    return PowerSeriesProfile(c, modes=modes), misfit


def linear_edge(rho_last, p_last, n=4):
    """n points strictly between MaNTA's last node and rho = 1, and a straight
    fall from p_last there to zero at rho = 1: what the consistency runs pull
    DESC's pressure to beyond MaNTA's domain. Unconstrained, the profile
    dipped negative there."""
    rho_edge = np.linspace(rho_last, 1.0, n + 2)[1:-1]
    return rho_edge, p_last * (1.0 - rho_edge) / (1.0 - rho_last)


def current_from_JdotB(e, jb, rho, rho_min=0.0, rho_max=np.inf):
    """Current profile coefficients [c_0, ..., c_L] (DESC's 2 pi / mu_0 I, A)
    whose parallel current is <J.B> = jb at rho: Landreman & Catto (2012) eq.
    C3, as DESC's "current Redl" uses it with the Redl <J.B>, fitted with
    c_0 = c_1 = 0. Its perpendicular term reads the current itself, so it is
    iterated with equilibrium solves.

    Only points in [rho_min, rho_max] are used: near the axis jb and DESC's
    averages are both noise, and so is MaNTA's jb in its last cell.

    C3 gives dI/drho at each point. That is integrated over the points
    (trapezoid) and the polynomial fitted to I itself, not to dI/drho:
    integration averages away point-to-point noise in jb that a fit to the
    derivative weighs in full, and it pins c_2 -- which alone sets the
    on-axis <J.B> -- by the current enclosed, not by a fitted slope. The
    integral starts at the first point used, so I there is one more unknown
    of the fit (zero when that point is the axis)."""
    rho, jb = np.asarray(rho, dtype=float), np.asarray(jb, dtype=float)
    keep = (rho >= rho_min) & (rho <= rho_max)
    rho, jb = rho[keep], jb[keep]
    g = LinearGrid(rho=rho, M=e.M_grid, N=e.N_grid, NFP=e.NFP, sym=e.sym)
    d = e.compute(["psi_r", "p_r", "current", "<|B|^2>"], grid=g)
    c = lambda k: np.asarray(g.compress(d[k]))
    mu_0 = 4e-7 * np.pi
    current_r = -mu_0 * c("current") / c("<|B|^2>") * c("p_r") + 2 * np.pi * c(
        "psi_r"
    ) * jb / c("<|B|^2>")
    # I(rho) - I(rho[0]), by the trapezoid rule over the points
    dI = np.concatenate(
        ([0.0], np.cumsum(0.5 * (current_r[1:] + current_r[:-1]) * np.diff(rho)))
    )
    # sum_k c_k rho^k - I(rho[0]) = dI, for c_2 .. c_L and I(rho[0])
    XX = np.fliplr(np.vander(rho, e.L + 1)[:, :-2])  # rho^2 .. rho^L
    XX = np.column_stack([XX, -np.ones_like(rho)])
    coeffs = np.linalg.lstsq(XX, dI, rcond=None)[0][:-1]
    return np.pad(coeffs, (2, 0))


def JdotB_at(e, rho):
    """DESC's <J.B> at rho: a surface average, so on a grid with angles."""
    g = LinearGrid(rho=rho, M=e.M_grid, N=e.N_grid, NFP=e.NFP, sym=e.sym)
    return np.asarray(g.compress(e.compute("<J*B>", grid=g)["<J*B>"]))


def free_current(eq):
    """A current DESC can move: the full power series to rho^L, zero."""
    return PowerSeriesProfile(np.zeros(eq.L + 1), sym=False)

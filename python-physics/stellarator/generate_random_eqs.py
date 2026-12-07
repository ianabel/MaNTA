"""Random boundaries for the paper's random-start optimisations (configs.py's
eq_random*), solved and filtered, saved as random_equilibria2.h5 in the
working directory (run it from paper/, where those configs read it).

Surfaces come from desc.random.random_surface, which draws boundary
coefficients X_mn ~ exp(-alpha (|m| + |n|)) N(1, exp(-beta)). Its defaults
(alpha, beta from 1-4, either symmetry, NFP to 10) give a share of wild
shapes, so SURFACE narrows them: fast spectral decay, little scatter,
stellarator symmetry (which GX's field-line folding, yancc and the ITG
builder assume). One equilibrium is made for each NFP in NFPS, so the set
spans the field-period counts rather than clustering where the filter is
easiest to pass. Each draw is then solved and kept only if it
passes LIMITS -- nested surfaces, a converged force balance, an aspect
ratio, a rotational transform bounded away from zero, and a mirror ratio
the optimiser's constraint does not already reject -- and redrawn
otherwise. The generator is seeded, so the set is reproducible.
"""

import desc
import desc.compat
import desc.random
from desc.equilibrium import EquilibriaFamily, Equilibrium
from desc.grid import LinearGrid
from desc.plotting import plot_boundaries
import matplotlib.pyplot as plt
import numpy as np

# one equilibrium per field-period count, in this order: equilibrium i of the
# file has NFP = NFPS[i] (configs.py's eq_random<i>)
NFPS = (2, 3, 4, 5, 6)
N_CROSS_SECTIONS = 4
SEED = 0
MAX_DRAWS = 30  # per NFP, with FILTER

# desc.random.random_surface's arguments, NFP aside (NFPS sets it); a tuple
# is a range drawn from
SURFACE = dict(
    M=3,
    N=3,
    R0=10.0,
    R_scale=(1.0, 2.0),
    Z_scale=(1.0, 2.0),
    alpha=(3, 4),
    beta=(2, 4),
    sym=True,
)
B_AVG = 5.87  # <B> each equilibrium is rescaled to, configuration A's

# False: keep every draw (metrics are still printed), so SURFACE's bounds
# alone shape the set
FILTER = True
LIMITS = dict(
    aspect=(5.0, 12.0),  # R0 / a
    iota_min=0.15,  # min over rho of |iota|
    mirror_max=0.3,  # max over rho of (Bmax - Bmin) / (Bmax + Bmin)
    force_max=1e-2,  # volume-averaged force error, normalised
)


def metrics(eq):
    """What LIMITS tests, from a solved equilibrium."""
    rho = np.linspace(0.1, 1.0, 10)
    grid = LinearGrid(rho=rho, M=2 * eq.M_grid, N=2 * eq.N_grid, NFP=eq.NFP)
    d = eq.compute(["iota", "mirror ratio"], grid=grid)
    v = eq.compute(["R0/a", "<|F|>_vol", "<|grad(|B|^2)|/2mu0>_vol"])
    return {
        "aspect": float(v["R0/a"]),
        "iota_min": float(np.min(np.abs(grid.compress(d["iota"])))),
        "mirror_max": float(np.max(grid.compress(d["mirror ratio"]))),
        "force": float(v["<|F|>_vol"] / v["<|grad(|B|^2)|/2mu0>_vol"]),
    }


def rejection(eq, m):
    """Why eq fails LIMITS, or None."""
    if not eq.is_nested():
        return "surfaces not nested"
    lo, hi = LIMITS["aspect"]
    if not lo <= m["aspect"] <= hi:
        return f"aspect {m['aspect']:.2f} outside [{lo}, {hi}]"
    if m["iota_min"] < LIMITS["iota_min"]:
        return f"min |iota| {m['iota_min']:.3f}"
    if m["mirror_max"] > LIMITS["mirror_max"]:
        return f"mirror ratio {m['mirror_max']:.3f}"
    if m["force"] > LIMITS["force_max"]:
        return f"force error {m['force']:.2e}"
    return None


rng = np.random.default_rng(SEED)
eqs = EquilibriaFamily()
for nfp in NFPS:
    for draw in range(1, MAX_DRAWS + 1):
        surf = desc.random.random_surface(**SURFACE, NFP=nfp, rng=rng)
        eq = Equilibrium(M=8, N=8, Psi=0.1, surface=surf)
        eq = desc.compat.rescale(eq, B=("<B>", B_AVG))
        eq = eq.solve(x_scale="ess", verbose=0)[0]
        m = metrics(eq)
        why = rejection(eq, m) if FILTER else None
        print(
            f"NFP {nfp} draw {draw:2d}  A {m['aspect']:5.2f}  "
            f"min|iota| {m['iota_min']:.3f}  mirror {m['mirror_max']:.3f}  "
            f"F {m['force']:.1e}  "
            + (f"rejected: {why}" if why else f"kept as {len(eqs)}"),
            flush=True,
        )
        if why is None:
            eqs.append(eq)
            break
    else:
        raise SystemExit(
            f"NFP {nfp}: nothing accepted in {MAX_DRAWS} draws; loosen LIMITS or "
            "SURFACE, or drop it from NFPS"
        )
eqs.save("random_equilibria2.h5")


def cross_section_phis(eq, n=N_CROSS_SECTIONS):
    """Toroidal angles of n distinct cross sections within one field period.

    A stellarator-symmetric boundary repeats (mirrored) after half a period, so
    the sections span [0, pi/NFP] inclusive; otherwise they span the full
    period [0, 2pi/NFP) without its endpoint, which is phi = 0 again.
    """
    if eq.sym:
        return np.linspace(0, np.pi / eq.NFP, n)
    return np.linspace(0, 2 * np.pi / eq.NFP, n, endpoint=False)


# One panel per equilibrium, each with its own field period's cross sections,
# coloured by fraction of the field period so panels read the same for any NFP.
ncols = min(len(eqs), 3)
nrows = int(np.ceil(len(eqs) / ncols))
fig, axes = plt.subplots(
    nrows, ncols, figsize=(4 * ncols, 4 * nrows), squeeze=False
)
colors = plt.get_cmap("viridis")(np.linspace(0, 0.9, N_CROSS_SECTIONS))
for i, (eq, ax) in enumerate(zip(eqs, axes.flat)):
    phis = cross_section_phis(eq)
    for phi, color in zip(phis, colors):
        frac = phi * eq.NFP / (2 * np.pi)
        plot_boundaries(
            [eq],
            phi=phi,
            ax=ax,
            color=[color],
            labels=[rf"$\phi = {frac:.3g}\cdot 2\pi/N_{{fp}}$"],
            legend=False,
        )
    ax.set_title(f"equilibrium {i} (NFP = {eq.NFP})")
for ax in axes.flat[len(eqs):]:
    ax.set_visible(False)
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=N_CROSS_SECTIONS)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig("random_equilibrium.png", dpi=300)
plt.show()

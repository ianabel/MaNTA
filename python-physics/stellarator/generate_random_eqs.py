import desc
from desc.plotting import plot_boundaries
from desc.equilibrium import Equilibrium, EquilibriaFamily
import matplotlib.pyplot as plt
import numpy as np

# NFP is drawn uniformly from this inclusive range for each equilibrium.
NFP_RANGE = (1, 10)
N_EQS = 5
N_CROSS_SECTIONS = 4

eqs = EquilibriaFamily()
for i in range(0, N_EQS):
    surf = desc.random.random_surface(
        M=4, N=4, R0=10, NFP=NFP_RANGE, R_scale=(1.0, 2.0), Z_scale=(1.0, 2.0)
    )
    eq = Equilibrium(M=8, N=8, Psi=0.1, surface=surf)
    eq = desc.compat.rescale(eq, B=("<B>", 5.87))
    eq = eq.solve(x_scale="ess")[0]
    eqs.append(eq)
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

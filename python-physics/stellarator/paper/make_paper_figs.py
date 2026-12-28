"""
Script for putting together plots of equilibria
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import paper_style

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aux_setup
import desc
import desc.io
import desc.plotting
from desc.plotting import plot_boozer_surface, plot_boundaries, plot_qs_error, plot_1d
from desc import set_device

set_device("cpu")

paper_style.use()

# DESC switches every figure it plots into to the tight layout (and turns on
# figure.autolayout at import), which ignores subfigure titles and cannot be
# undone once a colorbar exists: keep the figure's own layout instead
desc.plotting._set_tight_layout = lambda fig: None


# eq_names = ["eq_random0", "eq_random2", "eq_random3"]
# output_name = "random"
eq_names = ["eq_aux_high_col", "eq_aux"]
# eq_names = [f"eq_random{i}" for i in range(0, 5)]
# print(eq_names)
# eq_names = ["eq_aux_itg_test", "eq_aux_itg_mdke2"]
output_name = "nc_regimes"  # eq_names[0]
# output_name = "itg"
# output_name = "random"  # eq_names[0]
# a title over each row, one per eq_names entry; None for no titles
row_titles = None
row_titles = ["Config A", "Config B"]
# row_titles = ["ITG only", "ITG w/ neoclassical"]
# row_titles = [f"NFP = {i}" for i in range(2, 7)]

if row_titles is not None and len(row_titles) != len(eq_names):
    raise ValueError(f"{len(row_titles)} row_titles for {len(eq_names)} eq_names")

# the size first: the layout is worked out for the figure's size, and one set
# after plotting leaves labels cut off and rows overlapping. "constrained",
# not "compressed": compressed does not lay out subfigures reliably
fig = plt.figure(figsize=(5.0, 2.5 * len(eq_names)), layout="constrained")
# the colorbar plot_boozer_surface adds (make_axes_locatable) is invisible to
# the layout, so leave the right edge free for its tick labels
fig.get_layout_engine().set(rect=(0, 0, 0.9, 1))
# one subfigure per row, so a row's title is centred over both its panels
subfigs = fig.subfigures(len(eq_names), 1, squeeze=False)[:, 0]
ax_lists = [subfig.subplots(1, 2) for subfig in subfigs]

# one per equilibrium, then the two reference devices
colors = paper_style.CYCLE[: len(eq_names)] + ["k", "0.5"]
markers = paper_style.MARKERS[: len(eq_names)]
fig_ripple, ax_ripple = plt.subplots(figsize=(8.0, 8.0), layout="constrained")


rho = np.linspace(0.01, 1, 20)
if row_titles is not None:
    for subfig, title in zip(subfigs, row_titles):
        subfig.suptitle(title)


def plot_effective_ripple(eq, c, label, linespecs, **marker):
    eps = aux_setup.effective_ripple(eq, rho)
    ax_ripple.semilogy(rho, eps, color=c, label=label, linestyle=linespecs, **marker)


def same_boundary(eq1, eq2):
    return all(
        getattr(eq1, k).shape == getattr(eq2, k).shape
        and np.allclose(getattr(eq1, k), getattr(eq2, k), atol=1e-10)
        for k in ("Rb_lmn", "Zb_lmn")
    )


families = [desc.io.load(eq_name + "_all_equilibria.h5") for eq_name in eq_names]
# runs from one initial equilibrium share one curve for it in the ripple plot;
# otherwise each has its own, dashed in the run's colour
shared_initial = len(families) > 1 and all(
    same_boundary(eqs[0], families[0][0]) for eqs in families
)
if shared_initial:
    plot_effective_ripple(
        families[0][0], paper_style.INITIAL["color"], "Initial", "--"
    )

for eqs, label, ax, c, marker in zip(
    families, row_titles or eq_names, ax_lists, colors, markers
):
    if not shared_initial:
        plot_effective_ripple(eqs[0], c, None, "--", **marker)
    plot_effective_ripple(eqs[-1], c, label, "-", **marker)

    plot_boundaries(
        eqs=[eqs[0], eqs[-1]],
        labels=["Initial", "Optimized"],
        ax=ax[0],
        # above the panel: the boundaries fill it
        legend_kw={
            "loc": "lower center",
            "bbox_to_anchor": (0.5, 1.0),
            "ncol": 2,
            "fontsize": 7,
            "frameon": False,
            "columnspacing": 1.0,
        },
        **paper_style.boundaries(c),
    )
    paper_style.final_on_top(ax[0], c)
    plot_boozer_surface(
        eqs[-1], rho=1.0, fieldlines=4, ax=ax[1], fill=False, ncontours=20
    )


# fig.tight_layout()

eq_w7x = desc.examples.get("W7-x")
plot_effective_ripple(eq_w7x, colors[-2], "W7-X", "-")

eq_qh = desc.examples.get("precise_QH")
plot_effective_ripple(eq_qh, colors[-1], "Precise QH", "-")

ax_ripple.legend()
paper_style.ripple_axes(ax_ripple)

fig.savefig("figs/" + output_name + "_fields.pdf", dpi=500)
fig_ripple.savefig("figs/" + output_name + "_ripple.pdf", dpi=500)
plt.show()

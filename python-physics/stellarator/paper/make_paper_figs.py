"""
Script for putting together plots of equilibria
"""

import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.size": 10})
import desc
import desc.io
import desc.plotting
from desc.plotting import plot_boozer_surface, plot_boundaries, plot_qs_error, plot_1d

# DESC switches every figure it plots into to the tight layout (and turns on
# figure.autolayout at import), which ignores subfigure titles and cannot be
# undone once a colorbar exists: keep the figure's own layout instead
desc.plotting._set_tight_layout = lambda fig: None
plt.rcParams["figure.autolayout"] = False


# eq_names = ["eq_random0", "eq_random2", "eq_random3"]
# output_name = "random"
# eq_names = ["eq_aux_high_col", "eq_aux"]
eq_names = [f"eq_random{i}" for i in range(0, 5)]
print(eq_names)
# eq_names = ["eq_aux_itg_test", "eq_aux_itg"]
# output_name = "nc_regimes"  # eq_names[0]
output_name = "random"  # eq_names[0]
# a title over each row, one per eq_names entry; None for no titles
# row_titles = None
# row_titles = ["ITG w/o neoclassical", "ITG w/ neoclassical"]
row_titles = [f"NFP = {i}" for i in range(2, 7)]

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
if row_titles is not None:
    for subfig, title in zip(subfigs, row_titles):
        subfig.suptitle(title)

for eq_name, ax in zip(eq_names, ax_lists):
    eqs = desc.io.load(eq_name + "_all_equilibria.h5")

    plot_boundaries(eqs=[eqs[0], eqs[-1]], labels=["Initial", "Optimized"], ax=ax[0])
    plot_boozer_surface(eqs[-1], rho=1.0, fieldlines=4, ax=ax[1], fill=True)


# fig.tight_layout()


fig.savefig("figs/" + output_name + "_fields.pdf", dpi=500)
plt.show()

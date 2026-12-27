"""The paper figures' colours, line width and font, in one place.

    import paper_style
    paper_style.use()
    ax.plot(rho, y0, label="Initial", **paper_style.INITIAL)
    ax.plot(rho, y1, label="Final", **paper_style.WITH_NC)

A colour means one equilibrium throughout the paper. Curves that are not one of
the cases below take STYLES in order, which use() makes matplotlib's default.

The colours are ColorBrewer's Set1. Under red-green colour blindness its blue and
purple, and its green and orange, are hard to tell apart, so the fourth and fifth
curves differ in line style too. Where the line style already means something
else, take CYCLE's colours with MARKERS instead.
"""

RED = "#e41a1c"
BLUE = "#377eb8"
GREEN = "#4daf4a"
PURPLE = "#984ea3"
ORANGE = "#ff7f00"
CYCLE = [RED, BLUE, GREEN, PURPLE, ORANGE]

# plot() keywords for the paper's cases
INITIAL = {"color": "k", "ls": "--"}
WITHOUT_NC = {"color": RED, "ls": "-"}  # optimised w/o neoclassical transport
WITH_NC = {"color": BLUE, "ls": "-"}  # optimised with it
THIRD = {"color": GREEN, "ls": "-"}
FOURTH = {"color": PURPLE, "ls": "-."}
FIFTH = {"color": ORANGE, "ls": ":"}
STYLES = [WITHOUT_NC, WITH_NC, THIRD, FOURTH, FIFTH]

# plot() keywords to go with CYCLE where the line style is taken
MARKERS = [
    {},
    {},
    {},
    {"marker": "o", "ms": 3.5, "markevery": 0.15},
    {"marker": "s", "ms": 3.5, "markevery": 0.15},
]

LINE_WIDTH = 1.5


def final(cfg):
    """The style of a desc-optimize.py configuration's final equilibrium: a run
    on the test flux has no neoclassical transport."""
    return WITHOUT_NC if cfg["test_flux"] else WITH_NC


def boundaries(color):
    """desc.plotting.plot_boundaries keywords for [initial, final], the final one
    in `color`. Both solid: dashes are hard to follow where the cross-sections
    overlap."""
    return {"color": [INITIAL["color"], color], "ls": "-", "lw": LINE_WIDTH}


def final_on_top(ax, color):
    """Lift what plot_boundaries drew in `color` above the initial equilibrium.
    The outlines are in order already, but matplotlib puts every axis marker, the
    final equilibrium's too, under every line."""
    from matplotlib.colors import same_color

    for line in ax.lines:
        if same_color(line.get_color(), color):
            line.set_zorder(3)
    for points in ax.collections:
        if same_color(points.get_facecolor()[0], color):
            points.set_zorder(4)


# the effective ripple below which neoclassical losses are usually called acceptable
RIPPLE_THRESHOLD = 1e-2


def ripple_axes(ax):
    """Labels for eps_eff against rho on a log axis, and RIPPLE_THRESHOLD marked
    and kept in view. Call it once the curves are drawn."""
    ax.axhline(RIPPLE_THRESHOLD, color="0.4", ls=":", lw=1.0, zorder=0)
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, 0.5 * RIPPLE_THRESHOLD), max(hi, 2 * RIPPLE_THRESHOLD))
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel(r"$\epsilon_\mathrm{eff}(\rho)$")


def use(font_size=10):
    """Set matplotlib's defaults. After desc.plotting is imported, if it is:
    that turns figure.autolayout on, which breaks constrained layouts."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": font_size,
            "lines.linewidth": LINE_WIDTH,
            "axes.prop_cycle": plt.cycler(
                color=[s["color"] for s in STYLES], ls=[s["ls"] for s in STYLES]
            ),
            "figure.autolayout": False,
        }
    )

#!/usr/bin/env python
"""The final profiles of desc-optimize.py runs against each other: density,
temperatures, radial electric field and bootstrap current, on a 2x2 grid.

    python compare_result.py eq_aux_high_col=A eq_aux=B
    python compare_result.py eq_random{0..4} --run-dir runs/ --out figs/random.pdf

Each run is CONFIG[:STAGE][=LABEL], a configuration of the configs file
(--configs, default paper/configs.py), as sources_table.py takes them; the
label (default the name) is its legend entry. The stage (default the last) is
only the configuration read: every stage of a run writes the same files.
--run-dir is where the runs' outputs are, once for all or once per run.

Each run's profiles are the last slice of its stellarator_opt<eq_name>_acc.nc,
the accepted point the optimisation ended on, with V' from the last member of
its family. In physical units, by the normalisation the optimiser ran at:
n0_norm, and a and B0 of the family's first member. Er is MaNTA's E_rho over
the final equilibrium's minor radius, the bootstrap current <J_|| B>.

A run with the density fixed transports only the ions: it has T_i and the
density it was given, and is left out of the Er and bootstrap panels.
"""

import argparse
import os
import sys

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # the stellarator modules

import base_config  # noqa: E402
import paper_style  # noqa: E402

p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
p.add_argument("runs", nargs="+", help="CONFIG[:STAGE][=LABEL]")
p.add_argument("--configs", help="the configs file (default paper/configs.py)")
p.add_argument(
    "--run-dir",
    action="append",
    help="where the runs' outputs are: once for every run, or once per run",
)
p.add_argument("--out", default="figs/optimized_profiles.pdf")
p.add_argument("--title", help="a title over the figure")
p.add_argument(
    "--twin-density",
    action="store_true",
    help="two runs only: a density axis each, in units of its own n0_norm",
)
p.add_argument("--show", action="store_true", help="also open the figure")
args = p.parse_args()

if len(args.runs) > len(paper_style.CYCLE):
    p.error(f"at most {len(paper_style.CYCLE)} runs, one per colour of paper_style")
if args.twin_density and len(args.runs) != 2:
    p.error("--twin-density needs exactly two runs")
run_dirs = args.run_dir or ["."]
if len(run_dirs) not in (1, len(args.runs)):
    p.error(f"--run-dir: once, or once per run ({len(args.runs)}), not {len(run_dirs)}")
run_dirs = run_dirs * len(args.runs) if len(run_dirs) == 1 else run_dirs
if args.configs:
    base_config.use_configs(args.configs)

import numpy as np  # noqa: E402
import desc.io  # noqa: E402
import matplotlib  # noqa: E402

if not args.show:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from desc.grid import LinearGrid  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from netCDF4 import Dataset  # noqa: E402

import aux_setup  # noqa: E402
import manta  # noqa: E402
from config import field_norm_from_eq, plasma_constants  # noqa: E402
from stellarator_state import StellaratorState  # noqa: E402


def load(arg, run_dir):
    """One run's final profiles: n [m^-3], Ti, Te [keV], Er [kV/m] and the
    bootstrap current jb [kA T m^-2]; None for what it does not carry."""
    spec, _, label = arg.partition("=")
    cfg = base_config.get_config(*base_config.split_run(spec))
    files = aux_setup.run_files(cfg, run_dir)
    for f in (files["equilibrium"], files["manta"]):
        if not os.path.exists(f):
            sys.exit(f"{spec}: no {f} (see --run-dir)")
    fam = desc.io.load(files["equilibrium"])
    eq = fam[-1]
    c = plasma_constants({"n0": cfg["n0_norm"], **field_norm_from_eq(fam[0])})

    with Dataset(files["manta"]) as d:
        x = np.asarray(d["x"][:])
        keep = x > 0  # V' = 0 on the axis
        x = x[keep]

        def last(name):
            return np.asarray(d[name][-1, :])[keep]

        u = {
            g: last(g + "/u")
            for g in ("Density", "IonEnergy", "ElectronEnergy", "Er")
            if g in d.groups
        }
        aux = {v: last(v) for v in ("Er", "BootstrapCurrent") if v in d.variables}
        points = manta.getNodes(
            np.asarray(d["Grid/CellBoundaries"][:]), int(d["Grid/PolyOrder"][...])
        )

    # V' = V_r / V(the last physics node), as the drivers normalise it
    def volume(rho, key):
        grid = LinearGrid(rho=rho, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
        return np.asarray(grid.compress(eq.compute(key, grid=grid)[key]))

    Vp = volume(x, "V_r(r)") / volume(np.array([points[-1]]), "V(r)")[0]

    if files["density"] is None:
        n = u["Density"] / Vp
    else:
        f = files["density"]
        n = np.asarray(
            StellaratorState.initial_profile(
                x, f["EdgeDensity"], f["n0"], cfg["grid"]["rho_upper"], f["alpha"]
            )
        )
    keV = c.T0eV / 1e3

    def temperature(energy):
        return 2.0 / 3.0 * u[energy] / Vp / n * keV if energy in u else None

    # transported (V' Er) under ErModel = Diffusive, else an auxiliary; in T0/e
    # per unit rho either way
    Er = u["Er"] / Vp if "Er" in u else aux.get("Er")
    jb = aux.get("BootstrapCurrent")
    return {
        "label": label or spec,
        "n0": cfg["n0_norm"],
        "x": x,
        "n": n * c.n0,
        "Ti": temperature("IonEnergy"),
        "Te": temperature("ElectronEnergy"),
        "Er": None if Er is None else Er * keV / float(eq.compute("a")["a"]),
        "jb": None
        if jb is None
        else jb * float(c.BootstrapCurrentNormalization()) / 1e3,
    }


runs = [load(arg, d) for arg, d in zip(args.runs, run_dirs)]
for r in runs:
    missing = [k for k in ("Te", "Er", "jb") if r[k] is None]
    if missing:
        print(f"{r['label']}: its output has no {', '.join(missing)}")

# after desc, whose plotting module changes the figure layout
paper_style.use(font_size=8)
styles = [
    {"color": color, "ls": "-", **marker}
    for color, marker in zip(paper_style.CYCLE, paper_style.MARKERS)
]

fig, axes = plt.subplots(2, 2, figsize=(5.0, 5.0), sharex=True, layout="constrained")
(ax_n, ax_T), (ax_Er, ax_jb) = axes


def density_axis(ax, n0, **kwargs):
    ax.set_ylabel(rf"$n$ ($10^{{{np.log10(n0):.3g}}}$ m$^{{-3}}$)", **kwargs)


if args.twin_density:
    for ax, r, style in zip((ax_n, ax_n.twinx()), runs, styles):
        ax.plot(r["x"], r["n"] / r["n0"], **style)
        density_axis(ax, r["n0"], color=style["color"])
        ax.tick_params(axis="y", labelcolor=style["color"])
        ax.set_box_aspect(1)
else:
    for r, style in zip(runs, styles):
        ax_n.plot(r["x"], r["n"] / 1e20, **style)
    density_axis(ax_n, 1e20)

for r, style in zip(runs, styles):
    ax_T.plot(r["x"], r["Ti"], **{**style, "ls": "--"})
    for ax, key in ((ax_T, "Te"), (ax_Er, "Er"), (ax_jb, "jb")):
        if r[key] is not None:
            ax.plot(r["x"], r[key], **style)
    if r["jb"] is not None:
        ax_jb.plot(r["x"], r["jb"], **style)

ax_T.set_ylabel(r"$T$ (keV)")
ax_Er.set_ylabel(r"$E_r$ (kV/m)")
ax_jb.set_ylabel(r"$\langle J_\parallel B \rangle$ (kA T m$^{-2}$)")
for ax in axes.flat:
    ax.set_box_aspect(1)
for ax in axes[1]:
    ax.set_xlabel(r"$\rho$")

# the runs once, and the line styles where they mean something
ax_n.legend(handles=[Line2D([], [], label=r["label"], **s) for r, s in zip(runs, styles)])
ax_T.legend(
    handles=[
        Line2D([], [], color="k", ls="--", label=r"$T_i$"),
        Line2D([], [], color="k", ls="-", label=r"$T_e$"),
    ]
)
if args.title:
    fig.suptitle(args.title)

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
fig.savefig(args.out, dpi=500)
print(f"wrote {args.out}")
if args.show:
    plt.show()

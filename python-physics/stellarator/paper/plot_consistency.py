#!/usr/bin/env python
"""The final pressure and parallel current of a desc-optimize.py run, MaNTA's
against DESC's: how self-consistent the run ended up.

    python plot_consistency.py eq_aux_low_col
    python plot_consistency.py eq_aux:1 --run-dir runs/ --out figs/eq_aux.pdf

The run is CONFIG[:STAGE], a configuration of the configs file (--configs, default
paper/configs.py). The stage (default the last) is only the configuration read:
every stage of a run writes the same files. From --run-dir (default here):

* MaNTA: the last slice of stellarator_opt<eq_name>_acc.nc, the accepted point the
  optimisation ended on, at the normalisation it ran at (n0_norm, and a and B0 of
  the family's first member). It stops at grid.rho_upper, the dotted line.
* DESC: the last member of <eq_name>_all_equilibria.h5.

The pressure is ions plus electrons, or with the density fixed the ions' alone, the
one MaNTA transports and pressure_consistency matches. The current is <J.B>, which
is what bootstrap_consistency matches: MaNTA's is the bootstrap current. With the
density fixed it has none, and only DESC's is drawn. The current's axis is scaled to
MaNTA's domain. In a DESC equilibrium with no net current <J.B> would be zero if the
force balance were exact, so what is drawn there is its error.

Prints the relative L2 difference |DESC - MaNTA| / |MaNTA| of each over MaNTA's
nodes, as desc-optimize.py does, the current's leaving out what
bootstrap_consistency's rho_min and exclude_edge_cell do. A profile whose
consistency the configuration leaves off is still drawn, and said to be.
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

DESC = {"color": paper_style.BLUE, "ls": "-", "label": "DESC"}
MANTA = {"color": paper_style.RED, "ls": "--", "label": "MaNTA"}


def manta_profiles(nc_file, eq, c, last_node):
    """(rho, pressure [Pa], <J.B> [A T m^-2] or None) at a MaNTA output's last
    slice, on eq's V'. c: the run's PlasmaConstants."""
    import numpy as np
    from desc.grid import LinearGrid
    from netCDF4 import Dataset

    with Dataset(nc_file) as d:
        x = np.asarray(d["x"][:])
        keep = x > 0  # V' = 0 on the axis
        x = x[keep]
        # the variables are V' (3/2) p
        energy = sum(
            np.asarray(d[g + "/u"][-1, :])[keep]
            for g in ("IonEnergy", "ElectronEnergy")
            if g in d.groups
        )
        jb = None
        if "BootstrapCurrent" in d.variables:
            jb = np.asarray(d["BootstrapCurrent"][-1, :])[keep]
            jb = jb * float(c.BootstrapCurrentNormalization())

    def volume(rho, key):
        grid = LinearGrid(rho=rho, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
        return np.asarray(grid.compress(eq.compute(key, grid=grid)[key]))

    # V' = V_r / V(the last physics node), as the drivers normalise it
    Vp = volume(x, "V_r(r)") / volume(np.array([last_node]), "V(r)")[0]
    return x, 2.0 / 3.0 * energy / Vp * float(c.n0 * c.T0), jb


def desc_pressure(eq, rho):
    import numpy as np
    from desc.grid import LinearGrid

    grid = LinearGrid(rho=rho, M=0, N=0, NFP=eq.NFP)
    return np.asarray(grid.compress(eq.compute("p", grid=grid)["p"]))


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("run", help="CONFIG[:STAGE]")
    p.add_argument("--configs", help="the configs file (default paper/configs.py)")
    p.add_argument("--run-dir", default=".", help="where the run's outputs are")
    p.add_argument("--out", help="default figs/<eq_name>_consistency.pdf")
    p.add_argument("--title", help="a title over the figure")
    p.add_argument("--show", action="store_true", help="also open the figure")
    args = p.parse_args()
    if args.configs:
        base_config.use_configs(args.configs)
    cfg = base_config.get_config(*base_config.split_run(args.run))

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import desc.io
    import matplotlib.pyplot as plt
    import numpy as np

    import aux_setup
    from config import field_norm_from_eq, plasma_constants
    from consistency import JdotB_at

    files = aux_setup.run_files(cfg, args.run_dir)
    for f in (files["equilibrium"], files["manta"]):
        if not os.path.exists(f):
            sys.exit(f"{args.run}: no {f} (see --run-dir)")
    fam = desc.io.load(files["equilibrium"])
    eq = fam[-1]
    c = plasma_constants({"n0": cfg["n0_norm"], **field_norm_from_eq(fam[0])})
    nodes, points = aux_setup.grid(cfg)
    points = np.asarray(points)
    x, p_manta, jb_manta = manta_profiles(files["manta"], eq, c, points[-1])

    bc = cfg["bootstrap_consistency"]
    print(f"{args.run}: {files['manta']} against the last of {files['equilibrium']}")
    if not cfg["pressure_consistency"]["enabled"]:
        print("  pressure_consistency is off: nothing held DESC's pressure to MaNTA's")
    if not bc["enabled"]:
        print("  bootstrap_consistency is off: DESC's current was held as it started")

    def difference(name, manta, desc_at, at):
        m = np.interp(at, x, manta)
        d = desc_at(at)
        print(
            f"  {name}: |DESC - MaNTA| / |MaNTA| = "
            f"{np.linalg.norm(d - m) / np.linalg.norm(m):.3e} over {len(at)} nodes"
        )

    difference("pressure", p_manta, lambda r: desc_pressure(eq, r), points)
    if jb_manta is None:
        print("  no bootstrap current in MaNTA's output (density fixed)")
    else:
        rho_max = nodes[-2] if bc["exclude_edge_cell"] else np.inf
        keep = (points >= bc["rho_min"]) & (points <= rho_max)
        difference("<J.B>", jb_manta, lambda r: JdotB_at(eq, r), points[keep])

    # after desc, whose plotting module changes the figure layout
    paper_style.use()
    rho = np.linspace(0.01, 1.0, 100)
    fig, (ax_p, ax_j) = plt.subplots(1, 2, figsize=(5.2, 2.8), layout="constrained")
    ax_p.plot(rho, desc_pressure(eq, rho) / 1e3, **DESC)
    ax_p.plot(x, p_manta / 1e3, **MANTA)
    ax_p.set_ylabel(r"$p$ (kPa)" if cfg["evolve_density"] else r"$p_i$ (kPa)")
    ax_p.legend(fontsize=8)
    jb_desc = JdotB_at(eq, rho)
    ax_j.plot(rho, jb_desc / 1e3, **DESC)
    inside = [jb_desc[rho <= points[-1]] / 1e3]
    if jb_manta is not None:
        ax_j.plot(x, jb_manta / 1e3, **MANTA)
        inside.append(jb_manta / 1e3)
    # scaled to MaNTA's domain: DESC's can be several times larger outside it
    lo, hi = min(map(np.min, inside)), max(map(np.max, inside))
    ax_j.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
    ax_j.set_ylabel(r"$\langle \mathbf{J}\cdot\mathbf{B} \rangle$ (kA T m$^{-2}$)")
    for ax in (ax_p, ax_j):
        ax.set_xlabel(r"$\rho$")
        ax.set_xlim(0, 1)
        ax.axvline(cfg["grid"]["rho_upper"], color="0.4", ls=":", lw=1.0, zorder=0)
        ax.set_box_aspect(1)
    if args.title:
        fig.suptitle(args.title)

    out = args.out or f"figs/{cfg['eq_name']}_consistency.pdf"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=500)
    print(f"wrote {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()

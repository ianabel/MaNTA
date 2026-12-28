#!/usr/bin/env python
"""Scan boundary coefficients: the auxiliary heating that holds the target plasma,
and its gradient by adjoint and by finite difference, with and without the ITG
flux and with and without density evolution.

    python scan.py eq_aux_itg --mode R:1:1 --mode Z:0:1
    python scan.py eq_aux_itg:2 --itg on --density fixed --npts 8
    python scan.py eq_aux_itg --mode R:1:1 --plot-only

NAME is a desc-optimize.py configuration (configs.py, or --configs), and every case
is that configuration -- equilibrium, targets, grid, solver, yancc's resolution --
with only these two changed:

    --itg      on, off or both (the default): use_itg
    --density  evolving, fixed or both (the default): evolve_density. The plasma
               held is the same either way, going by the initial profile: a fixed
               density's axis and edge values become the evolving one's target and
               edge, and the other way round.

All cases start from one equilibrium. The sweeps are ../sweep_boundary_mode.py's,
which says how each point is solved and what --frac, --npts, --fd-step, --step-tol
and --eq do; the objective is always aux_power, whatever the configuration's.

G is the volume-averaged heating in MW m^-3, over the volume inside MaNTA's last
node: the residual the optimiser minimises, before its weight. With the density
fixed only the ion energy is transported and held, so its G is not comparable with
the evolving density's, which heats the electrons through the ions.

Written to the working directory, a case at a time, so that a failure or a job
limit keeps the cases already done:

    scan_<name>_<eq>_<case>_<R|Z><M>_<N>.npz   the numbers
    figs/scan_<name>_<eq>_<R|Z><M>_<N>.pdf     a column per case: G above its gradient

<case> being itg or noitg, then evolving or fixed. --plot-only draws the figure
from the .npz files there are, so the cases can be separate jobs. A case that does
not converge, or that the configuration does not allow (useMDKE has no evolving
density), is reported and left out. Four cases are four optimiser starts and,
per point and mode, an equilibrium solve and two MaNTA solves each: run it where
the optimisation runs.
"""

import argparse
import copy
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(HERE))  # the stellarator modules

import base_config  # noqa: E402
import sweep_boundary_mode as sbm  # noqa: E402


def case_name(itg, evolving):
    return ("itg" if itg else "noitg") + "-" + ("evolving" if evolving else "fixed")


def case_title(itg, evolving):
    return (
        ("With ITG" if itg else "Without ITG")
        + ",\n"
        + ("density evolving" if evolving else "density fixed")
    )


def case_config(cfg, itg, evolving):
    """cfg with the ITG flux on or off and the density evolving or fixed, for the
    aux_power objective."""
    cfg = copy.deepcopy(cfg)
    cfg["objective"]["function"] = "aux_power"
    cfg["source_scalars"] = None  # the objective's own: the heights are unknowns
    cfg["use_itg"] = itg
    st, ip = cfg["stellarator"], cfg["initial_profile"]
    if evolving and not cfg["evolve_density"]:
        axis, edge = st.pop("n0"), st.pop("EdgeDensity")
        cfg["target_density"] = axis
        ip["density"], ip["edge_density"] = 1.0, edge / axis
    elif not evolving and cfg["evolve_density"]:
        st["n0"] = cfg["target_density"]
        st["EdgeDensity"] = ip["edge_density"] * cfg["target_density"]
        cfg["target_density"] = None
        # the objective is run without either
        cfg["bootstrap_consistency"]["enabled"] = False
        cfg["fixed_point"]["bootstrap"] = None
    cfg["evolve_density"] = evolving
    base_config._check(cfg)
    return cfg


def plot(results, which, M, N, path):
    """results: [(title, sweep_mode's dict)], a column each."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import paper_style

    paper_style.use()
    n = len(results)
    fig, axes = plt.subplots(
        2, n, figsize=(2.4 * n + 0.4, 4.6), sharex=True, squeeze=False, layout="constrained"
    )
    lab = rf"{which}^b_{{{M},{N}}}"
    for (title, r), (top, bottom) in zip(results, axes.T):
        top.plot(r["sweep"], r["value"], "o-", ms=4, color=paper_style.RED)
        top.set_title(title, fontsize=9)
        sbm.gradients(bottom, r)
        for ax in (top, bottom):
            sbm.sweep_axis(ax, r, lab)
        top.set_xlabel("")
    axes[0, 0].set_ylabel(r"$G$ (MW m$^{-3}$)")
    axes[1, 0].set_ylabel(rf"$\partial G/\partial {lab}$ (MW m$^{{-4}}$)")
    axes[1, 0].legend(fontsize=7)
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sbm.add_sweep_arguments(p)
    p.add_argument("--itg", choices=["on", "off", "both"], default="both")
    p.add_argument("--density", choices=["evolving", "fixed", "both"], default="both")
    p.add_argument(
        "--test-flux",
        action="store_true",
        help="the analytic test flux in place of yancc, whatever the configuration says",
    )
    p.add_argument(
        "--plot-only", action="store_true", help="draw the .npz files already here"
    )
    args = p.parse_args()

    cfg = sbm.configuration(args)
    cfg["test_flux"] = cfg["test_flux"] or args.test_flux
    modes = [sbm.parse_mode(m) for m in args.mode or ["R:1:1"]]
    cases = [
        (itg, evolving)
        for evolving in (False, True)
        for itg in (False, True)
        if args.itg in ("both", "on" if itg else "off")
        and args.density in ("both", "evolving" if evolving else "fixed")
    ]
    configs = {}
    for case in cases:
        try:
            configs[case] = case_config(cfg, *case)
            sbm.set_step_tolerance(configs[case], args.step_tol)
        except ValueError as e:  # useMDKE with the density evolving, say
            print(f"{case_name(*case)}: {e}; left out")
    cases = list(configs)
    if not cases:
        sys.exit("no case to run")

    name = cfg["eq_name"]
    if args.plot_only:
        path = (args.eq or "").partition(":")
        tag = "start"
        if args.eq is not None:
            tag = os.path.splitext(os.path.basename(path[0]))[0] + path[2]
    else:
        base_config.apply_test_flux(cfg)
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
        eq, tag = sbm.load_equilibrium(cfg, args.eq)

    def file(case, mode):
        which, M, N = mode
        return f"scan_{name}_{tag}_{case_name(*case)}_{which}{M}_{N}.npz"

    if not args.plot_only:
        for case, c in configs.items():
            print(f"\n=== {case_name(*case)} ===", flush=True)
            # names of its own, so neither the run's files nor another case's
            # are touched
            c["eq_name"] = f"scan_{name}_{case_name(*case)}"
            try:
                problem = sbm.build(c, eq.copy())
            except RuntimeError as e:
                print(f"{case_name(*case)}: {e}; left out", flush=True)
                continue
            for mode in modes:
                r = sbm.sweep_mode(problem, *mode, args.frac, args.npts, args.fd_step)
                if r is not None:
                    np.savez(file(case, mode), **r)

    os.makedirs("figs", exist_ok=True)
    print()
    for mode in modes:
        which, M, N = mode
        results = []
        for case in cases:
            if not os.path.exists(file(case, mode)):
                print(f"{which}({M},{N}) {case_name(*case)}: no {file(case, mode)}")
                continue
            with np.load(file(case, mode)) as d:
                r = dict(d)
            results.append((case_title(*case), r))
            median, worst = sbm.agreement(r)
            print(
                f"{which}({M},{N}) {case_name(*case)}: G = {float(r['G0']):.4e}, adjoint "
                f"vs FD median {median:.1e}, max {worst:.1e}"
            )
        if results:
            out = f"figs/scan_{name}_{tag}_{which}{M}_{N}.pdf"
            plot(results, which, M, N, out)
            print(f"wrote {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Overlay GX ion heat fluxes on the NN ITG proxy's, along a MaNTA profile.

The GX runs are the ones `gx_inputs_from_manta.py` set up: a flux tube per rho
from the DESC equilibrium, with the gradients of a MaNTA run. This reads the
same equilibrium and MaNTA output, so the network is evaluated at exactly the
gradients the GX inputs were written with, and plots

* the network's Q/Q_gB along the MaNTA profile, as a curve in rho -- raw
  (`floor="keep"`, what the network predicts GX would give) and floored
  (`floor="subtract"`, what MaNTA transports);
* each GX run's time-averaged Q_i/Q_gB, with its standard deviation over the
  averaging window, at its rho;
* the network at each GX run's *own* tprim/fprim, read from the GX output, so a
  gap between the curve and a GX point can be told apart from a gap between
  the gradients (a GX run made from another MaNTA slice, say);
* the GX time traces with the averaging window, as `heat_flux.py` plots them.

    python compare_gx_nn.py eq_itg_flux_all_equilibria.h5 \\
        stellarator_opteq_itg_flux.nc gx_runs/rho* --out figs/gx_vs_nn.pdf

    python compare_gx_nn.py eq_itg_flux_all_equilibria.h5 \\
        stellarator_opteq_itg_flux.nc gx_runs --out figs/gx_vs_nn.pdf

    python compare_gx_nn.py eq.h5 run.nc 0.85="~/sample gx/gx.out.nc"

    python compare_gx_nn.py --config eq_aux_low_col:2 gx_runs

With --config, a desc-optimize.py run's equilibrium, MaNTA output and (with
the density fixed) density profile are the configuration's, as
`gx_inputs_from_manta.py --config` reads them, and every argument is a GX one.

Each GX argument is one of

* a directory of `rhoX.XXX/` run directories, as `gx_inputs_from_manta.py
  --out` writes them: every one holding a `*.out.nc` is read, and one without
  (a run not yet made, or still going) is skipped with a note;
* a run directory holding one `*.out.nc` (rho is read from its `rhoX.XXX` name);
* a `*.out.nc` file;

and a run directory or file may be given as `RHO=PATH` when the path does not
carry rho. All the runs found are overlaid on the one plot.

Conventions, and what is and is not checked:

* GX's ion species is the one with `species_type == 0`. Its `HeatFlux_st` is
  averaged exactly as the training database was
  (`20241119-02-extract_heat_flux_from_gx_runs_and_tprim_fprim.py` in the zenodo
  archive's data_generation_and_analysis/): over `t > --t-start` (150), with
  samples of `|Q| >= 1e6` dropped, and the last value if the run ended before
  `t_start`. `--navgfac f` averages over the last `1 - f` of the run instead,
  as `heat_flux.py` does.
* The network's training target is `Q_avgs_without_FSA_grad_x`, which that
  script forms as `HeatFlux_st * <|grad x|>` -- "removing the division by
  fluxDenom" -- with `<|grad x|>` = mean(jacobian grho) / mean(jacobian) from
  the run's own Geometry group. That is what is plotted; `--raw-gx` plots
  `HeatFlux_st` as it is, and the table prints both. The factor is ~1.01 on
  the sample rho = 0.85 run.
* `--nn-tube per-rho` (the default) re-solves the network's tube at every rho
  for `--length`, as `gx_inputs_from_manta.py` does for GX. `fixed` is what the
  optimisation uses (solved at the innermost rho, toroidal extent held), whose
  tubes drift from the target length with iota -- a few percent in Q.
* Field lines: the network is averaged over the optimiser's N lines
  (`--field-lines`, by default the configuration's `itg_field_lines`; else
  the one `--alpha`), and GX over the runs `gx_inputs_from_manta.py` wrote
  for them -- the lines in [0, pi], each weighted by how many of the N it
  stands for, its mirror 2 pi - alpha having the same GX Q by stellarator
  symmetry. Each GX run's line is read from its `Geometry/alpha`; one that is
  none of the N is warned about and left out of the averages, and a rho
  missing a line gets no average. The middle panel shows each line: GX at
  alpha and (open) at its mirror, and the network at all N, which is not
  mirror-invariant.
* A run with the density held fixed has no density in its output: its profile
  is the configuration's with --config, else `--edge-density`, `--n0` and
  `--density-exponent`, which must be the run's st_config (defaults:
  `gx_inputs_from_manta.DENSITY_PROFILE`). A flag given beside --config wins.
* The GX run's tprim/fprim are compared with the MaNTA profile at its rho and a
  difference above 0.5% is warned about: it means the GX input did not come
  from this MaNTA output (or slice, or density profile).

Needs DESC and the NN models: `--model-dir`, else ITG_MODEL_DIR / ITG_NN_DIR,
else the itg-proxy demo's `neural_networks/`. Runs no transport solve.
"""

import argparse
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(HERE))  # the stellarator modules

from gx_inputs_from_manta import (  # noqa: E402
    A_OVER_LN_RANGE,
    DENSITY_PROFILE,
    A_OVER_LT_RANGE,
    add_config_args,
    field_line_runs,
    load_equilibrium,
    manta_profiles,
    resolve_inputs,
)

PROJECTS = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
COMMON = os.path.abspath("/global/cfs/cdirs/mp217/eatocco")
DEFAULT_MODEL_DIR = os.path.join(COMMON, "itg-proxy", "demo", "neural_networks")
RHO_IN_NAME = re.compile(r"rho(\d+(?:\.\d*)?)")


# --- GX output ----------------------------------------------------------------


def _one_output(path):
    """The single `*.out.nc` in a run directory, or None if there is none."""
    found = sorted(glob.glob(os.path.join(path, "*.out.nc")))
    if len(found) > 1:
        raise ValueError(f"{path}: expected one *.out.nc, found {len(found)}")
    return found[0] if found else None


def _rho_from_path(path, arg):
    m = RHO_IN_NAME.search(os.path.abspath(path))
    if m is None:
        raise ValueError(f"no rho in {path!r}: give it as RHO={arg}")
    return float(m.group(1).rstrip("."))


def _runs_in(rho_dir):
    """The outputs of a rho directory: its own, or one per alpha*/ field-line
    directory inside it (a run not yet made is skipped with a note)."""
    own = _one_output(rho_dir)
    if own is not None:
        return [own]
    out = []
    for d in sorted(glob.glob(os.path.join(rho_dir, "alpha*"))):
        if not os.path.isdir(d):
            continue
        o = _one_output(d)
        if o is None:
            print(f"{d}: no *.out.nc yet, skipping")
        else:
            out.append(o)
    return out


def parse_gx_arg(arg):
    """A GX argument -> [(rho, path to the .out.nc), ...].

    `RHO=PATH`, a run directory or an `.out.nc` give one run; a rho directory
    of `alpha*` field-line directories gives each that has an output; a
    directory of `rho*` directories gives every run in them.
    """
    rho = None
    m = re.match(r"^(\d*\.?\d+)=(.+)$", arg)
    if m:
        rho, arg = float(m.group(1)), m.group(2)
    path = os.path.expanduser(arg)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if not os.path.isdir(path):
        return [(rho if rho is not None else _rho_from_path(path, arg), path)]

    here = _runs_in(path)
    if here or glob.glob(os.path.join(path, "alpha*")):
        r = rho if rho is not None else _rho_from_path(path, arg)
        return [(r, o) for o in here]
    if rho is not None:
        raise ValueError(f"{path}: RHO= needs a run directory or file")
    subdirs = sorted(d for d in glob.glob(os.path.join(path, "rho*")) if os.path.isdir(d))
    if not subdirs:
        raise ValueError(f"{path}: no *.out.nc and no rho* run directories")
    runs = [(_rho_from_path(d, d), o) for d in subdirs for o in _runs_in(d)]
    if not runs:
        raise ValueError(f"{path}: no GX output under its {len(subdirs)} rho* directories")
    print(f"{path}: {len(runs)} GX run(s) under {len(subdirs)} rho* directories")
    return runs


Q_CUTOFF = 1.0e6  # the database's: samples at or above are dropped


def read_gx(path, t_start=150.0, navgfac=None):
    """Time-averaged ion heat flux and the run's own inputs from a GX output."""
    from netCDF4 import Dataset

    with Dataset(path) as d:
        species = np.asarray(d["Inputs/Species/species_type"][:])
        ions = np.nonzero(species == 0)[0]
        if len(ions) == 0:
            raise ValueError(f"{path}: no ion species (species_type == 0)")
        i = int(ions[0])
        if "HeatFlux_st" not in d["Diagnostics"].variables:
            raise ValueError(f"{path}: no HeatFlux_st; run GX with fluxes = true")
        t = np.asarray(d["Grids/time"][:])
        Q = np.asarray(d["Diagnostics/HeatFlux_st"][:, i])
        geo = d["Geometry"]
        J = np.asarray(geo["jacobian"][:])
        grho = np.asarray(geo["grho"][:])
        out = {
            "path": path,
            "t": t,
            "Q_t": Q,
            "tprim": float(d["Inputs/Species/T0_prime"][i]),
            "fprim": float(d["Inputs/Species/n0_prime"][i]),
            "grad_x": float(np.sum(J * grho) / np.sum(J)),
            "alpha": float(geo["alpha"][...]),
            "shat": float(geo["shat"][...]),
            "q": float(geo["q"][...]),
        }
    keep = np.abs(Q) < Q_CUTOFF
    if not np.all(keep):
        print(f"{path}: dropping {np.sum(~keep)} samples with |Q| >= {Q_CUTOFF:g}")
    t_k, Q_k = t[keep], Q[keep]
    if navgfac is not None:
        window = np.arange(len(t_k)) >= int(len(t_k) * navgfac)
    else:
        window = t_k > t_start
    if not np.any(window):
        print(f"{path}: run ended before the averaging window; using its last Q")
        out["t_avg_start"] = t_k[-1]
        out["Q"], out["Q_std"] = float(Q_k[-1]), float(np.std(Q_k))
    else:
        out["t_avg_start"] = t_k[window][0]
        out["Q"] = float(np.mean(Q_k[window]))
        out["Q_std"] = float(np.std(Q_k[window]))
    return out


# --- NN -----------------------------------------------------------------------


def nn_fluxes(eq, rho_table, length, alpha, per_rho, model_dir, n_ensemble):
    """The proxy built once on `rho_table`, as (raw, floored) ITGFlux. Over
    several field lines `alpha` its Q is their average, as in the optimiser."""
    from itg_wrapper import ITGFluxBuilder, build_itg_proxy

    proxy = build_itg_proxy(
        eq,
        rho_table,
        ensemble_dir=os.path.join(model_dir, "cyclic_invariant_models"),
        ensemble_csv=os.path.join(model_dir, "deephyper_exp", "results.csv"),
        n_ensemble=n_ensemble,
        alpha=np.atleast_1d(alpha),
        target_flux_tube_length=length,
        solve_length_at_compute=per_rho,
    )
    params = eq.params_dict
    return ITGFluxBuilder(proxy, floor="keep")(params), ITGFluxBuilder(
        proxy, floor="subtract"
    )(params)


def evaluate(itg, rho, aLT, aLn):
    import jax
    import jax.numpy as jnp

    f = jax.jit(jax.vmap(itg.normalized_heat_flux))
    return np.asarray(f(jnp.asarray(rho), jnp.asarray(aLT), jnp.asarray(aLn)))


def in_box(aLT, aLn):
    return (A_OVER_LT_RANGE[0] < aLT <= A_OVER_LT_RANGE[1]) and (
        A_OVER_LN_RANGE[0] <= aLn <= A_OVER_LN_RANGE[1]
    )


# --- driver -------------------------------------------------------------------


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "paths",
        nargs="+",
        help="EQUILIBRIUM MANTA GX..., or with --config GX... alone: the DESC "
        ".h5, the MaNTA netCDF output the GX inputs were made from, and each "
        "GX argument a directory of rho* GX runs, a GX run directory or "
        ".out.nc, or RHO=PATH",
    )
    add_config_args(p)
    p.add_argument("--eq-index", type=int, default=-1, help="member of a family")
    p.add_argument("--time-index", type=int, default=-1, help="MaNTA output slice")
    p.add_argument(
        "--edge-density",
        type=float,
        default=None,
        help="fixed-density runs: st_config's EdgeDensity",
    )
    p.add_argument(
        "--n0",
        type=float,
        default=None,
        help="fixed-density runs: st_config's n0",
    )
    p.add_argument(
        "--density-exponent",
        type=float,
        default=None,
        help="fixed-density runs: st_config's alpha",
    )
    p.add_argument(
        "--t-start",
        type=float,
        default=150.0,
        help="average GX over t > this, as the training database did",
    )
    p.add_argument(
        "--navgfac",
        type=float,
        default=None,
        help="instead average over the run after this fraction of it",
    )
    p.add_argument(
        "--raw-gx",
        action="store_true",
        help="plot HeatFlux_st itself, not times <|grad x|>",
    )
    p.add_argument("--length", type=float, default=75.4, help="tube length / a")
    p.add_argument(
        "--alpha",
        type=float,
        default=0.0,
        help="the one field line, without --field-lines or --config",
    )
    p.add_argument(
        "--field-lines",
        type=int,
        default=None,
        help="the optimiser's N field lines (itg_field_lines), as "
        "gx_inputs_from_manta.py ran them; default the configuration's with --config",
    )
    p.add_argument("--nn-tube", choices=["per-rho", "fixed"], default="per-rho")
    p.add_argument("--n-rho", type=int, default=25, help="NN curve points")
    p.add_argument("--rho-min", type=float, default=0.1)
    p.add_argument("--model-dir", default=None)
    p.add_argument("--n-ensemble", type=int, default=10)
    p.add_argument("--out", default=os.path.join(HERE, "figs", "gx_vs_nn.pdf"))
    p.add_argument("--show", action="store_true")
    args = p.parse_args(argv)
    eq_file, manta_file, config_density, gx_args = resolve_inputs(p, args, None)
    # a flag given wins; then the configuration's profile; then the default
    base_density = config_density or DENSITY_PROFILE
    density = {
        "EdgeDensity": (
            args.edge_density
            if args.edge_density is not None
            else base_density["EdgeDensity"]
        ),
        "n0": args.n0 if args.n0 is not None else base_density["n0"],
        "alpha": (
            args.density_exponent
            if args.density_exponent is not None
            else base_density["alpha"]
        ),
    }

    model_dir = (
        args.model_dir
        or os.environ.get("ITG_MODEL_DIR")
        or os.environ.get("ITG_NN_DIR")
        or DEFAULT_MODEL_DIR
    )
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"no NN model directory {model_dir}; pass --model-dir")

    n_lines = args.field_lines
    if n_lines is None and args.config is not None:
        import base_config

        n_lines = base_config.get_config(args.config)["itg_field_lines"]
    lines = field_line_runs(n_lines, args.alpha)  # [(alpha in [0, pi], weight)]
    # every label the optimiser averages over: each run line and its mirror
    labels = (
        [args.alpha]
        if n_lines is None
        else list((np.arange(n_lines) + 0.5) * 2.0 * np.pi / n_lines)
    )
    print("field lines: " + ", ".join(f"{a:.4f} (x{w})" for a, w in lines))

    def line_of(alpha):
        """The run line (index into `lines`) a GX alpha is, folded by symmetry."""
        a = float(np.mod(alpha, 2.0 * np.pi))
        a = min(a, 2.0 * np.pi - a)
        for k, (la, _) in enumerate(lines):
            # loose: a run's alpha may be recorded rounded; lines are >= pi/8
            # apart for N <= 16
            if abs(a - la) < 5e-3:
                return k
        return None

    runs = []
    found = [rp for a in gx_args for rp in parse_gx_arg(a)]
    seen = set()
    for r, path in found:
        key = os.path.realpath(path)
        if key in seen:  # gx_runs and gx_runs/rho0.500 both given, say
            continue
        seen.add(key)
        run = read_gx(path, args.t_start, args.navgfac)
        run["rho"] = r
        run["line"] = line_of(run["alpha"])
        if run["line"] is None:
            print(
                f"WARNING {path}: GX alpha = {run['alpha']:g} is none of the field "
                f"lines {[round(a, 4) for a, _ in lines]}; left out of the averages"
            )
        run["Q_nn_target"] = run["Q"] if args.raw_gx else run["Q"] * run["grad_x"]
        run["Q_std_target"] = (
            run["Q_std"] if args.raw_gx else run["Q_std"] * run["grad_x"]
        )
        runs.append(run)
    runs.sort(key=lambda r: (r["rho"], r["alpha"]))
    rho_gx = np.unique([r["rho"] for r in runs])

    from netCDF4 import Dataset

    with Dataset(manta_file) as f:
        x = np.asarray(f.variables["x"][:])
    lo, hi = max(args.rho_min, x[0]), x[-1]
    if np.any(rho_gx < lo) or np.any(rho_gx > hi):
        raise ValueError(
            f"GX rho {rho_gx} outside the comparable range [{lo:g}, {hi:g}]"
        )
    rho_curve = np.linspace(lo, hi, args.n_rho)
    rho_all = np.unique(np.concatenate([rho_curve, rho_gx]))

    eq = load_equilibrium(eq_file, args.eq_index)
    prof = manta_profiles(
        manta_file, rho_all, eq, time_index=args.time_index, density=density
    )

    for run in runs:
        j = int(np.searchsorted(rho_all, run["rho"]))
        run["aLT_manta"], run["aLn_manta"] = prof["a/LTi"][j], prof["a/Ln"][j]
        for name, gx, mt in (
            ("tprim", run["tprim"], run["aLT_manta"]),
            ("fprim", run["fprim"], run["aLn_manta"]),
        ):
            if abs(gx - mt) > 5e-3 * max(abs(mt), 1e-3):
                print(
                    f"WARNING rho = {run['rho']:g}: GX {name} = {gx:.5g} but MaNTA "
                    f"gives {mt:.5g} -- is this GX run from this MaNTA output?"
                )

    # the network as the optimiser evaluates it: averaged over every label
    print(
        f"\nbuilding the NN proxy on {len(rho_all)} surfaces, {len(labels)} field "
        f"line(s) (tube: {args.nn_tube}, length {args.length:g})"
    )
    nn = dict(
        length=args.length,
        per_rho=args.nn_tube == "per-rho",
        model_dir=model_dir,
        n_ensemble=args.n_ensemble,
    )
    itg_raw, itg_floor = nn_fluxes(eq, rho_all, alpha=labels, **nn)
    Q_raw = evaluate(itg_raw, rho_all, prof["a/LTi"], prof["a/Ln"])
    Q_floor = evaluate(itg_floor, rho_all, prof["a/LTi"], prof["a/Ln"])

    # GX averaged over the lines with their weights, at each rho that has them all
    avg = []
    for r in rho_gx:
        at = [run for run in runs if run["rho"] == r and run["line"] is not None]
        have = {run["line"] for run in at}
        if len(have) < len(lines) or len(at) != len(have):
            missing = [round(lines[k][0], 4) for k in range(len(lines)) if k not in have]
            print(
                f"rho = {r:g}: no line average ("
                + (f"missing {missing}" if missing else "a line given twice")
                + ")"
            )
            continue
        w = np.array([lines[run["line"]][1] for run in at], dtype=float)
        q = np.array([run["Q_nn_target"] for run in at])
        sd = np.array([run["Q_std_target"] for run in at])
        avg.append(
            {
                "rho": r,
                "Q": float(w @ q / w.sum()),
                "Q_std": float(np.sqrt(np.sum((w * sd) ** 2)) / w.sum()),
                "tprim": at[0]["tprim"],
                "fprim": at[0]["fprim"],
            }
        )
    rho_avg = np.array([a["rho"] for a in avg])
    if avg:
        Q_nn_own_avg = evaluate(
            itg_raw, rho_avg, [a["tprim"] for a in avg], [a["fprim"] for a in avg]
        )
        for a, qo in zip(avg, Q_nn_own_avg):
            a["Q_nn_own"] = float(qo)

    # the network line by line, at the GX rho and gradients, for every label
    print(f"building the NN proxy per field line on {len(rho_gx)} surfaces")
    first = {r: next(run for run in runs if run["rho"] == r) for r in rho_gx}
    tp = [first[r]["tprim"] for r in rho_gx]
    fp = [first[r]["fprim"] for r in rho_gx]
    Q_line = np.array(
        [evaluate(nn_fluxes(eq, rho_gx, alpha=[a], **nn)[0], rho_gx, tp, fp) for a in labels]
    )  # (labels, rho_gx)

    gx_label = "HeatFlux_st" if args.raw_gx else "HeatFlux_st*<|grad x|>"
    print(f"\nper field line (GX Q as {gx_label}; NN at GX's gradients):")
    print("  rho    alpha   a/LT    a/Ln   GX Q            NN(alpha)  NN(2pi-alpha)")
    for run in runs:
        i = int(np.searchsorted(rho_gx, run["rho"]))
        a = run["alpha"]
        k1 = int(np.argmin(np.abs(np.mod(np.array(labels) - a + np.pi, 2 * np.pi) - np.pi)))
        k2 = int(np.argmin(np.abs(np.mod(np.array(labels) + a + np.pi, 2 * np.pi) - np.pi)))
        box = "" if in_box(run["tprim"], run["fprim"]) else "  [outside training box]"
        print(
            f"  {run['rho']:.3f}  {a:6.4f}  {run['tprim']:6.3f}  {run['fprim']:6.3f}  "
            f"{run['Q_nn_target']:7.3f}+/-{run['Q_std_target']:<6.3f}  "
            f"{Q_line[k1, i]:9.3f}  {Q_line[k2, i]:13.3f}{box}"
        )
    if avg:
        print(f"\naveraged over the {len(labels)} field lines (what the optimiser saw):")
        print("  rho    GX Q            NN(MaNTA)  NN(GX grads)  NN/GX")
        for a in avg:
            j = int(np.searchsorted(rho_all, a["rho"]))
            print(
                f"  {a['rho']:.3f}  {a['Q']:7.3f}+/-{a['Q_std']:<6.3f}  "
                f"{Q_raw[j]:9.3f}  {a['Q_nn_own']:12.3f}  {a['Q_nn_own'] / a['Q']:5.2f}"
            )

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import paper_style

    paper_style.use()
    fig, (ax, axl, axt) = plt.subplots(1, 3, figsize=(13, 3.6))

    on_curve = np.isin(rho_all, rho_curve)
    ax.semilogy(rho_all[on_curve], Q_raw[on_curve], "-", color=paper_style.BLUE, label="NN (raw)")
    ax.semilogy(
        rho_all[on_curve],
        Q_floor[on_curve],
        "--",
        color=paper_style.BLUE,
        lw=1,
        label="NN (floored, as transported)",
    )
    if avg:
        ax.errorbar(
            rho_avg,
            [a["Q"] for a in avg],
            yerr=[a["Q_std"] for a in avg],
            fmt="ko",
            capsize=3,
            label="GX",
        )
        ax.semilogy(rho_avg, [a["Q_nn_own"] for a in avg], "x", ms=7,
                    color=paper_style.RED,
                    label="NN at GX's gradients")
    ax.set_title(f"averaged over {len(labels)} field line(s)", fontsize=9)
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel(r"$Q_i / Q_\mathrm{GB}$")
    ax.legend(fontsize=7)

    # per field line: GX at alpha and, by symmetry, at 2 pi - alpha (open)
    lab = np.array(labels)
    order = np.argsort(lab)
    for i, r in enumerate(rho_gx):
        (line,) = axl.semilogy(lab[order], Q_line[order, i], "-", lw=1,
                               label=rf"NN, $\rho$ = {r:g}")
        c = line.get_color()
        for run in (run for run in runs if run["rho"] == r):
            a = float(np.mod(run["alpha"], 2 * np.pi))
            axl.errorbar(a, run["Q_nn_target"], yerr=run["Q_std_target"],
                         fmt="o", color=c, capsize=2, ms=4)
            if abs(a - (2 * np.pi - a)) > 1e-6 and abs(a) > 1e-9:
                axl.errorbar(2 * np.pi - a, run["Q_nn_target"],
                             yerr=run["Q_std_target"], fmt="o", mfc="none",
                             color=c, capsize=2, ms=4)
    axl.set_xlim(0, 2 * np.pi)
    axl.set_xlabel(r"field line $\alpha$")
    axl.set_ylabel(r"$Q_i / Q_\mathrm{GB}$")
    axl.set_title("GX (dots; open: mirrored) and NN per line", fontsize=9)
    axl.legend(fontsize=7)

    for run in runs:
        (line,) = axt.plot(
            run["t"],
            run["Q_t"] * (1.0 if args.raw_gx else run["grad_x"]),
            lw=0.8,
            label=rf"$\rho$ = {run['rho']:g}, $\alpha$ = {run['alpha']:.2f}",
        )
        axt.axvspan(
            run["t_avg_start"], run["t"][-1], color=line.get_color(), alpha=0.08
        )
        axt.axhline(run["Q_nn_target"], color=line.get_color(), ls=":", lw=0.8)
    axt.set_xlabel(r"$t\ (v_{ti}/a)$")
    axt.set_ylabel(r"GX $Q_i / Q_\mathrm{GB}$")
    axt.set_xlim(0)
    axt.set_ylim(0)
    axt.legend(fontsize=6)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print(f"\nwrote {args.out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()

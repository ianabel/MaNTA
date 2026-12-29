#!/usr/bin/env python
"""Radial profiles of the two geometric features Landreman et al. (2025) single out.

    f_Q    = mean([Theta(B x kappa . grad y) + 0.2] |grad x|^3 / B)         (5.1)
    f_stab = mean([Theta(B x grad B . grad y) + 0.4] |grad x| / sqrt(B))    (5.2)

f_Q is the one that best predicts the heat flux, f_stab the one that best predicts
the stability boundary; both increase with ITG drive. Plotted against rho for the
initial equilibrium the given runs share and each run's final one (its last member):

    python geometric_features_profile.py \
        eq_aux_itg_test_all_equilibria.h5="Final, w/o neoclassical" \
        eq_aux_itg_mdke_all_equilibria.h5="Final, w/ neoclassical" \
        --initial eq_aux_itg_initial_resolved.h5 --out figs/geometric_features_profile.pdf

A family's first member is the equilibrium before the optimiser re-solves it at
desc.resolution, which moves these features by up to 4%, as much as an optimisation
moves f_stab. --initial names the re-solved one: read if the file exists, else
solved as --config's run does (aux_setup.optimiser_start, a few minutes) and
written there. Without it the first member is used as it is.

The geometry is the NN ITG proxy's own (`itg_wrapper.build_itg_proxy`): every
radius and field line in one batch, on the training set's 96-point, 75.4 a tubes.
Each value is the mean over --n-alpha field lines, the average the proxy takes of Q.
geometric_features.py builds one tube at a time through gx_geometry instead;
--check RHO compares the two there, on one field line of each equilibrium.

--set drifts plots instead what lowered the network's Q in the eq_aux_itg_test run,
which neither feature sees (both keep only the sign of the bad curvature, and
neither holds the radial drift):

    geodesic_curvature  rms along the tube of a B x grad B . grad psi / (B^2 |grad psi|)
    bad_curvature       mean of cvdrift, the B x kappa . grad y drift, where it is > 0

and, between them, the geodesic curvature along the field line alpha = 0 at
--line-rho, as in Roberg-Clark et al. (2026), figure 6(d), under |B| over its mean on
the line, both heavier where |B| is within 5% (NEAR_MIN) of its minimum there: it vanishes about the minimum of |B| when that contour is poloidally
straight. Printed and not plotted:

    geodesic_low_field  its rms where |B| is within 5% of the least on the radius's tubes
    radial_drift        rms of gbdrift0/shat, the B x grad B . grad x drift, which is
                        what the network sees: 2 |grad x| / B times the curvature

The drifts are in GX's normalisation, 2 a B_ref / B^3 B x grad B . grad x and
2 a B_ref / B^2 B x kappa . grad y, x and y lengths and B in B_ref.

Beside the features, a panel of what they multiply: the ion temperature gradient
a/L_T = -d ln Ti / d rho that MaNTA found, the network's own input. It needs the
runs' MaNTA output beside their families (stellarator_opt<name>_acc.nc for a family
<name>_all_equilibria.h5, <name> being the configuration), and is left out, with a
message, when a run has none; --no-gradient leaves it out regardless. Each run has a
start of its own there, dashed in its colour: they share the initial equilibrium and
not the transport on it. That is the run's _initial.nc, or where that is missing the
solve sources_table.py makes in its place, and is not drawn if its heating against
the final state's is not what the run's history has (an _initial.nc overwritten by a
later solve).
"""

import argparse
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(HERE))  # the stellarator modules

SETS = {
    "landreman": {"f_Q": r"$f_Q$", "f_stab": r"$f_\mathrm{stab}$"},
    "drifts": {
        "geodesic_curvature": r"$\kappa_g a$ (rms)",
        "bad_curvature": r"Bad curvature (mean)",
    },
}


NEAR_MIN = 0.05  # "at the minimum of |B|" is |B| <= (1 + NEAR_MIN) B_min
# in the table, not in the figure
PRINTED = {"drifts": ["geodesic_low_field", "radial_drift"]}
GRADIENT = r"$a/L_{T_i}$"
# relative difference between a run's initial/final heating in its MaNTA files and
# in its history, above which the initial file is not the initial state
# (sources_table.py's)
MISMATCH = 0.25


def geodesic(T):
    """a kappa_g along the tubes: gbdrift0/shat is 2 |grad x| / B of it."""
    B, _, _, gb0, _, _, gds22 = np.moveaxis(np.asarray(T), -2, 0)
    return gb0 * B / (2 * np.sqrt(gds22))


def low_field(T):
    """rms a kappa_g near the least |B| of a radius, over all its tubes, (n_rho, 1)."""
    B, k = np.asarray(T)[..., 0, :], geodesic(T)
    low = B <= (1 + NEAR_MIN) * np.min(B, axis=(1, 2), keepdims=True)
    return np.sqrt(np.sum(low * k**2, axis=(1, 2)) / np.sum(low, axis=(1, 2)))[:, None]


def geodesic_line(eq, rho, alpha=0.0, n=1601):
    """(phi / pi, a kappa_g, |B|) over a toroidal turn of a field line."""
    from desc.equilibrium.coords import get_rtz_grid

    phi = np.linspace(-np.pi, np.pi, n)
    grid = get_rtz_grid(
        eq, np.array([rho]), np.array([alpha]), phi, coordinates="raz", jitable=False
    )
    data = eq.compute(["|B|", "B", "grad(|B|)", "grad(psi)"], grid=grid)
    B, gradpsi = np.asarray(data["|B|"]), np.asarray(data["grad(psi)"])
    drift = np.sum(np.cross(data["B"], data["grad(|B|)"]) * gradpsi, axis=-1)
    a = float(eq.compute("a")["a"])
    return phi / np.pi, a * drift / (B**2 * np.linalg.norm(gradpsi, axis=-1)), B


def features(T):
    """The field-line features of a geometry tensor (..., 7, n_z), channels as
    geometric_features.Z_FUNCTIONS."""
    B, gb, cv, gb0, _, _, gds22 = np.moveaxis(np.asarray(T), -2, 0)
    grad_x = np.sqrt(gds22)  # gds22 / shat^2 = |grad x|^2
    return {
        "f_Q": np.mean((np.heaviside(cv, 0.0) + 0.2) * grad_x**3 / B, axis=-1),
        "f_stab": np.mean((np.heaviside(gb, 0.0) + 0.4) * grad_x / np.sqrt(B), axis=-1),
        "radial_drift": np.sqrt(np.mean(gb0**2, axis=-1)),
        "geodesic_curvature": np.sqrt(np.mean(geodesic(T) ** 2, axis=-1)),
        "bad_curvature": np.sum(np.maximum(cv, 0.0), axis=-1)
        / np.maximum(np.sum(cv > 0, axis=-1), 1),
    }


def signals(eq, rho, alpha, model_dir, nz_internal):
    """The proxy's geometry signals, (n_rho, n_alpha, 7, 96)."""
    from itg_wrapper import ITGFluxBuilder, build_itg_proxy

    proxy = build_itg_proxy(
        eq,
        rho,
        alpha=alpha,
        ensemble_dir=os.path.join(model_dir, "cyclic_invariant_models"),
        ensemble_csv=os.path.join(model_dir, "deephyper_exp", "results.csv"),
        n_ensemble=1,  # the network is not evaluated for its Q here
        nz_internal=nz_internal,
    )
    return np.asarray(ITGFluxBuilder(proxy)(eq.params_dict).signals)


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("family", nargs="+", help="a run's EquilibriaFamily, FILE[=LABEL]")
    p.add_argument("--set", choices=SETS, default="landreman", help="what to plot")
    p.add_argument("--n-rho", type=int, default=17)
    p.add_argument("--rho-min", type=float, default=0.1)
    p.add_argument("--rho-max", type=float, default=0.9, help="the runs' rho_upper")
    p.add_argument("--n-alpha", type=int, default=8, help="field lines averaged over")
    p.add_argument("--line-rho", type=float, default=0.5, help="--set drifts' field line")
    p.add_argument("--nz-internal", type=int, default=301)
    p.add_argument(
        "--model-dir",
        default=os.environ.get("ITG_MODEL_DIR", os.environ.get("ITG_NN_DIR")),
        help="the itg-proxy demo's neural_networks/ (default $ITG_MODEL_DIR, $ITG_NN_DIR)",
    )
    p.add_argument("--initial", metavar="FILE", help="the re-solved initial equilibrium")
    p.add_argument("--config", default="eq_aux_itg_test", help="for making --initial")
    p.add_argument("--configs", help="the configs file (default paper/configs.py)")
    p.add_argument("--no-gradient", action="store_true", help="leave a/L_T out")
    p.add_argument("--check", type=float, metavar="RHO", help="compare with gx_geometry")
    p.add_argument("--gx-geometry", help="for --check: the directory holding gx_geometry")
    p.add_argument("--out", default="figs/geometric_features_profile.pdf")
    args = p.parse_args(argv)
    if args.model_dir is None:
        p.error("pass --model-dir, or set ITG_MODEL_DIR")

    if args.configs:
        import base_config

        base_config.use_configs(args.configs)

    import desc.io
    from itg_wrapper import itg_field_lines

    rho = np.linspace(args.rho_min, args.rho_max, args.n_rho)
    alpha = itg_field_lines(args.n_alpha)

    first = None
    finals = []  # (label, file, member)
    for spec in args.family:
        path, _, label = spec.partition("=")
        eq0 = desc.io.load(path)[0]
        first = first or eq0
        if not all(
            getattr(eq0, k).shape == getattr(first, k).shape
            and np.allclose(getattr(eq0, k), getattr(first, k), atol=1e-10)
            for k in ("R_lmn", "Z_lmn", "L_lmn")
        ):
            sys.exit(f"{path} does not start from the first file's equilibrium")
        label = label or os.path.basename(path).removesuffix("_all_equilibria.h5")
        finals.append((label, path, -1))
    if args.initial and not os.path.exists(args.initial):
        resolve_initial(first, args.config, args.initial)
    initial = (args.initial, None) if args.initial else (finals[0][1], 0)
    curves = [("Initial", *initial), *finals]
    # before the features, which take minutes
    gradients = None if args.no_gradient else run_gradients(finals, initial, args)

    print(f"{len(rho)} radii x {len(alpha)} field lines", flush=True)
    # a process per equilibrium: most of the time is single-threaded tracing
    with ProcessPoolExecutor(len(curves), mp_context=get_context("spawn")) as pool:
        jobs = {c[0]: pool.submit(profile, *c[1:], rho, alpha, args) for c in curves}
        profiles = {label: job.result() for label, job in jobs.items()}
    labels = list(profiles)

    for name in [*SETS[args.set], *PRINTED.get(args.set, [])]:
        print(f"\n{name}, mean over field lines (min..max)")
        print("  rho " + "".join(f"{label:>28}" for label in labels))
        for i, r in enumerate(rho):
            row = [profiles[label][name][i] for label in labels]
            print(
                f"{r:5.2f} "
                + "".join(f"{f'{v.mean():.3f} ({v.min():.3f}..{v.max():.3f})':>28}" for v in row)
            )

    if gradients:
        print("\na/L_T, initial -> final")
        print("  rho " + "".join(f"{label:>28}" for label in gradients))
        for r in rho:
            cells = []
            for g in gradients.values():
                a, b = (
                    f"{np.interp(r, *g[when]):.2f}" if when in g else "--"
                    for when in ("initial", "final")
                )
                cells.append(f"{a} -> {b}")
            print(f"{r:5.2f} " + "".join(f"{c:>28}" for c in cells))

    if args.check is not None:
        check(curves, args)
    plot(rho, profiles, SETS[args.set], args.out, gradients, args.line_rho)


def load(path, member):
    import desc.io

    eq = desc.io.load(path)
    return eq if member is None else eq[member]


def profile(path, member, rho, alpha, args):
    """The features of one equilibrium, each (n_rho, n_alpha)."""
    eq = load(path, member)
    T = signals(eq, rho, alpha, args.model_dir, args.nz_internal)
    out = features(T)
    if args.set == "drifts":
        out["geodesic_low_field"] = low_field(T)
        out["line"] = geodesic_line(eq, args.line_rho)
    return out


def a_over_LT(nc_file, eq, density, rho_upper, rho_min, rho_max):
    """(rho, a/L_T) of the ions at the last slice of a MaNTA output, at its own
    points in [rho_min, rho_max]. The variables are V' n and (3/2) V' n T: with the
    density evolving V' and n drop out of the logarithmic derivative, and with it
    fixed (`density`, aux_setup.run_files') V''/V' is eq's and n'/n the profile's."""
    import jax
    from desc.grid import LinearGrid
    from netCDF4 import Dataset
    from stellarator_state import StellaratorState

    with Dataset(nc_file) as d:
        x = np.asarray(d["x"][:])
        keep = (x >= rho_min) & (x <= rho_max)
        x = x[keep]

        def dln(name):
            u, q = (np.asarray(d[f"{name}/{v}"][-1, :])[keep] for v in "uq")
            return q / u

        dlnT = dln("IonEnergy")
        if density is None:
            return x, dln("Density") - dlnT

    def n(r):
        return StellaratorState.initial_profile(
            r, density["EdgeDensity"], density["n0"], rho_upper, density["alpha"]
        )

    grid = LinearGrid(rho=x, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
    data = eq.compute(["V_r(r)", "V_rr(r)"], grid=grid)
    Vp, Vpp = (np.asarray(grid.compress(data[k])) for k in ("V_r(r)", "V_rr(r)"))
    return x, Vpp / Vp + np.asarray(jax.vmap(jax.grad(n))(x) / n(x)) - dlnT


def initial_state(cfg, out, run_dir, label):
    """The MaNTA output of the run's first solve, or None."""
    from netCDF4 import Dataset

    name = "NBIPower" if cfg["heating_channel"] == "Ion" else "ECHPower"

    def height(path):
        with Dataset(path) as d:
            return float(d[name][-1]) if name in d.variables else None

    final = height(os.path.join(run_dir, out["fname"] + "_acc.nc"))
    history = os.path.join(run_dir, out["history_file"])
    ratio = None
    if final and cfg["objective"]["function"] == "aux_power" and os.path.exists(history):
        h = np.atleast_1d(np.load(history))
        ratio = h[0] / h[-1]
    for path in (
        os.path.join(run_dir, out["fname"] + "_initial.nc"),
        os.path.join(run_dir, f"stellarator_optsources_{cfg['eq_name']}_initial_acc.nc"),
    ):
        if not os.path.exists(path):
            continue
        if ratio is None:
            print(f"{label}: no heating history to check {path} against")
            return path
        got = height(path) / final
        if abs(got - ratio) <= MISMATCH * abs(ratio):
            return path
        print(
            f"{label}: WARNING: {path} has {got:.3g} times the final heating where the "
            f"history has {ratio:.3g}: not the initial state (overwritten?). Not used"
        )
    print(f"{label}: no initial MaNTA state, so no initial a/L_T")
    return None


def run_gradients(finals, initial, args):
    """{label: {"initial", "final": (rho, a/L_T)}}, or None if a run has no output."""
    import aux_setup
    import base_config

    result = {}
    for label, path, member in finals:
        run_dir = os.path.dirname(path) or "."
        name = os.path.basename(path).removesuffix("_all_equilibria.h5")
        try:
            cfg = base_config.get_config(*base_config.split_run(name))
        except (KeyError, FileNotFoundError) as e:
            print(f"no a/L_T panel: {label}: {e}")
            return None
        files = aux_setup.run_files(cfg, run_dir)
        if not os.path.exists(files["manta"]):
            print(f"no a/L_T panel: {label}: no {files['manta']}")
            return None
        rest = (files["density"], cfg["grid"]["rho_upper"], args.rho_min, args.rho_max)
        result[label] = {"final": a_over_LT(files["manta"], load(path, member), *rest)}
        start = initial_state(cfg, aux_setup.outputs(cfg), run_dir, label)
        if start:
            result[label]["initial"] = a_over_LT(start, load(*initial), *rest)
    return result


def resolve_initial(eq, config, path):
    import aux_setup
    import base_config

    cfg = base_config.get_config(config, None)
    _, points = aux_setup.grid(cfg)
    print(f"re-solving the initial equilibrium into {path}", flush=True)
    aux_setup.optimiser_start(eq, cfg, points).save(path)


def check(curves, args):
    """Both geometry paths on one field line of each equilibrium."""
    from geometric_features import tube_tensor
    from gx_inputs_from_manta import DEFAULT_GX_GEOMETRY

    sys.path.insert(0, os.path.abspath(args.gx_geometry or DEFAULT_GX_GEOMETRY))
    import gx_geometry

    a = np.pi / args.n_alpha
    print(f"\ncheck against gx_geometry at rho = {args.check:g}, alpha = {a:.3f}")
    with tempfile.TemporaryDirectory() as work:
        for label, path, member in curves:
            eq = load(path, member)
            here = features(
                signals(eq, [args.check], [a], args.model_dir, args.nz_internal)
            )
            T, _ = tube_tensor(gx_geometry, eq, args.check, 75.4, 97, a, work)
            gx = features(np.swapaxes(T, -1, -2))
            for n in here:
                u, v = float(here[n].squeeze()), float(gx[n].squeeze())
                print(f"  {label}: {n} {u:.4f}, gx_geometry {v:.4f} ({u / v - 1:+.2%})")


def plot(rho, profiles, names, out, gradients=None, line_rho=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import paper_style

    paper_style.use()
    line = all("line" in v for v in profiles.values())
    widths = [1.0] * (len(names) + bool(gradients))
    if line:
        widths.insert(1, 1.6)
    fig, axs = plt.subplots(
        1,
        len(widths),
        figsize=(2.75 * sum(widths), 2.8),
        width_ratios=widths,
        layout="constrained",
    )
    axs = list(axs)
    along = axs.pop(1) if line else None
    # in the order the runs are given: w/o neoclassical, with it, then others
    styles = [
        paper_style.INITIAL,
        paper_style.WITHOUT_NC,
        paper_style.WITH_NC,
        paper_style.THIRD,
        paper_style.FOURTH,
    ]
    for ax, (name, tex) in zip(axs, names.items()):
        for label, style in zip(profiles, styles):
            ax.plot(rho, profiles[label][name].mean(axis=1), label=label, **style)
        ax.set_xlabel(r"$\rho$")
        ax.set_ylabel(tex)
        ax.set_xlim(0, 1)
        if name not in SETS["landreman"]:
            ax.set_ylim(bottom=0)
    if line:
        field = along.twinx()
        for v, style in zip(profiles.values(), styles):
            x, k, B = v["line"]
            low_B = B <= (1 + NEAR_MIN) * B.min()
            for ax, y in ((along, k), (field, B / B.mean())):
                ax.plot(x, y, **{**style, "lw": 0.7})
                ax.plot(
                    x,
                    np.where(low_B, y, np.nan),
                    color=style["color"],
                    lw=2.4,
                    solid_capstyle="butt",
                )
        field.yaxis.set_major_locator(plt.MultipleLocator(0.1))
        # one frame, |B| in the top third of it and the curvature below
        share = 0.36
        for ax, low, high in ((along, 0.03, 0.97 - share), (field, 1.03 - share, 0.97)):
            y = np.concatenate([curve.get_ydata() for curve in ax.lines])
            y = y[np.isfinite(y)]
            scale = np.ptp(y) / (high - low)
            bottom = y.min() - low * scale
            ticks = [t for t in ax.get_yticks() if y.min() <= t <= y.max()]
            ax.set_ylim(bottom, bottom + scale)
            ax.set_yticks(ticks)
        along.axhline(0, color="0.7", lw=0.5, zorder=0)
        along.plot([0, 1], [1 - share] * 2, "-", color="0.7", lw=0.5, transform=along.transAxes)
        along.set_xlabel(rf"$\phi/\pi$ along the field line, $\rho = {line_rho:g}$")
        along.set_ylabel(r"$\kappa_g a$", y=(1 - share) / 2)
        field.set_ylabel(r"$|B|/\langle|B|\rangle$", y=1 - share / 2)
        # the other half mirrors it: on alpha = 0, |B| is even and kappa_g odd
        along.set_xlim(0, 1)
    if gradients:
        ax = axs[-1]
        for (label, g), style in zip(gradients.items(), styles[1:]):
            if "initial" in g:
                ax.plot(*g["initial"], **{**style, "ls": "--"})
            ax.plot(*g["final"], **style)
        ax.set_xlabel(r"$\rho$")
        ax.set_ylabel(GRADIENT)
        ax.set_xlim(0, 1)
        # the edge's is tens of times the core's, where the runs differ too
        if all(np.all(y > 0) for g in gradients.values() for _, y in g.values()):
            ax.set_yscale("log")
        if any("initial" in g for g in gradients.values()):
            ax.legend(
                handles=[
                    plt.Line2D([], [], color="0.4", ls=ls, label=when)
                    for ls, when in (("--", "Initial"), ("-", "Final"))
                ],
                fontsize=8,
            )
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside upper center", ncol=len(labels), fontsize=8, frameon=False
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

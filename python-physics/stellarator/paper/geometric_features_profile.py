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

    radial_drift   rms along the tube of gbdrift0/shat, the B x grad B . grad x drift
    bad_curvature  mean of cvdrift, the B x kappa . grad y drift, where it is > 0

Both are in GX's normalisation, 2 a B_ref / B^3 B x grad B . grad x and
2 a B_ref / B^2 B x kappa . grad y, x and y lengths and B in B_ref.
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
        "radial_drift": r"Radial $\nabla B$ drift (rms)",
        "bad_curvature": r"Bad curvature (mean)",
    },
}


def features(T):
    """The field-line features of a geometry tensor (..., 7, n_z), channels as
    geometric_features.Z_FUNCTIONS."""
    B, gb, cv, gb0, _, _, gds22 = np.moveaxis(np.asarray(T), -2, 0)
    grad_x = np.sqrt(gds22)  # gds22 / shat^2 = |grad x|^2
    return {
        "f_Q": np.mean((np.heaviside(cv, 0.0) + 0.2) * grad_x**3 / B, axis=-1),
        "f_stab": np.mean((np.heaviside(gb, 0.0) + 0.4) * grad_x / np.sqrt(B), axis=-1),
        "radial_drift": np.sqrt(np.mean(gb0**2, axis=-1)),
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
    p.add_argument("--nz-internal", type=int, default=301)
    p.add_argument(
        "--model-dir",
        default=os.environ.get("ITG_MODEL_DIR", os.environ.get("ITG_NN_DIR")),
        help="the itg-proxy demo's neural_networks/ (default $ITG_MODEL_DIR, $ITG_NN_DIR)",
    )
    p.add_argument("--initial", metavar="FILE", help="the re-solved initial equilibrium")
    p.add_argument("--config", default="eq_aux_itg_test", help="for making --initial")
    p.add_argument("--check", type=float, metavar="RHO", help="compare with gx_geometry")
    p.add_argument("--gx-geometry", help="for --check: the directory holding gx_geometry")
    p.add_argument("--out", default="figs/geometric_features_profile.pdf")
    args = p.parse_args(argv)
    if args.model_dir is None:
        p.error("pass --model-dir, or set ITG_MODEL_DIR")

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

    print(f"{len(rho)} radii x {len(alpha)} field lines", flush=True)
    # a process per equilibrium: most of the time is single-threaded tracing
    with ProcessPoolExecutor(len(curves), mp_context=get_context("spawn")) as pool:
        jobs = {c[0]: pool.submit(profile, *c[1:], rho, alpha, args) for c in curves}
        profiles = {label: job.result() for label, job in jobs.items()}
    labels = list(profiles)

    for name in SETS[args.set]:
        print(f"\n{name}, mean over field lines (min..max)")
        print("  rho " + "".join(f"{label:>28}" for label in labels))
        for i, r in enumerate(rho):
            row = [profiles[label][name][i] for label in labels]
            print(
                f"{r:5.2f} "
                + "".join(f"{f'{v.mean():.3f} ({v.min():.3f}..{v.max():.3f})':>28}" for v in row)
            )

    if args.check is not None:
        check(curves, args)
    plot(rho, profiles, SETS[args.set], args.out)


def load(path, member):
    import desc.io

    eq = desc.io.load(path)
    return eq if member is None else eq[member]


def profile(path, member, rho, alpha, args):
    """The features of one equilibrium, each (n_rho, n_alpha)."""
    eq = load(path, member)
    return features(signals(eq, rho, alpha, args.model_dir, args.nz_internal))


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


def plot(rho, profiles, names, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import paper_style

    paper_style.use()
    fig, axs = plt.subplots(1, len(names), figsize=(2.75 * len(names), 2.8), layout="constrained")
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
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside upper center", ncol=len(labels), fontsize=8, frameon=False
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

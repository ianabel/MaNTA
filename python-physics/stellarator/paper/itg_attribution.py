#!/usr/bin/env python
"""Which geometry signals lower the NN ITG proxy's heat flux between two equilibria.

The network reads seven signals along each flux tube. Every combination of them is
swapped from a run's final equilibrium into the initial one, and the change in ln Q
is split between them by Shapley value: a signal's effect averaged over the orders in
which the swaps can be made, so that the shares add up to the whole change.

    python itg_attribution.py \
        eq_aux_itg_test_all_equilibria.h5="w/o neoclassical" \
        eq_aux_itg_mdke_all_equilibria.h5="w/ neoclassical" \
        --initial eq_aux_itg_initial_resolved.h5

--initial is the re-solved initial equilibrium that geometric_features_profile.py
makes, whose docstring says why it is wanted; without it each run is compared with
its family's first member. It has to be the run's own: a family that starts from
another boundary is refused. Q is the network's own output, floor included, as the
mean over --n-alpha field lines, and ln Q is averaged over --rho.

Printed for each run and each a/L_T, at the one a/L_n:

    shapley   the signal's part of the change in ln Q, and its share of the total
    alone     the change from swapping that signal only
    last      the change from swapping it when all the others have been

Where alone and last are far apart, the signal's effect depends on what the others
are, and its share should be quoted with that in mind.

Then the two drifts are split into size and shape: the initial signal rescaled to the
final one's rms on each tube, and the final signal rescaled to the initial's.

No share is given ("--") where the parts mostly cancel, the total being under half the
sum of their magnitudes: a share of a small difference says nothing.

--tex FILE writes the same as a LaTeX table, a column for each run and a/L_T (two or
three of them fit a page: --a-lt 2 3).

What this does and does not say:

  * The gradients are held fixed, so this is the geometry's effect on Q and not the
    change in a run's flux, whose profiles move too.
  * gbdrift and cvdrift are swapped together. They differ by a pressure term only,
    and one without the other belongs to no equilibrium.
  * That group is the whole binormal drift, good curvature as well as bad. It is not
    a test of geometric_features_profile.py's bad_curvature, a mean over the bad
    part alone.
  * A tube with some signals from each equilibrium is no equilibrium's either. The
    network is evaluated off the geometries it was trained on, and nothing here
    checks it there against GX.
"""

import argparse
import os
import sys
from itertools import combinations
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(HERE))  # the stellarator modules

# channels of the signals, ordered as geometric_features.Z_FUNCTIONS
GROUPS = {
    "|B|": [0],
    "binormal drifts": [1, 2],  # gbdrift, cvdrift: B x kappa . grad y
    "radial drift": [3],  # gbdrift0 / shat: B x grad B . grad x
    "|grad y|^2": [4],
    "grad x . grad y": [5],
    "|grad x|^2": [6],
}
DRIFTS = ("radial drift", "binormal drifts")
TEX = {
    "|B|": r"$|\mathbf{B}|$",
    "binormal drifts": r"Binormal drifts, $\nabla y$",
    "radial drift": r"Radial drift, $\nabla x$",
    "|grad y|^2": r"$|\nabla y|^2$",
    "grad x . grad y": r"$\nabla x \cdot \nabla y$",
    "|grad x|^2": r"$|\nabla x|^2$",
}
# largest difference between the boundaries of --initial and a family's first member,
# over the minor radius, for them to be one equilibrium. Re-solving leaves the
# boundary alone, but for what a lower resolution cuts off
SAME_BOUNDARY = 1e-2


def swapped(initial, final, names):
    """`initial`'s signals (..., 7, n_z) with the groups `names` taken from `final`."""
    out = initial.copy()
    for name in names:
        out[..., GROUPS[name], :] = final[..., GROUPS[name], :]
    return out


def shapley(value, players):
    """{player: Shapley value} of `value`, a dict over every frozenset of `players`."""
    n = len(players)
    result = {}
    for p in players:
        rest = [q for q in players if q != p]
        result[p] = sum(
            (value[frozenset(c) | {p}] - value[frozenset(c)]) / (n * comb(n - 1, k))
            for k in range(n)
            for c in combinations(rest, k)
        )
    return result


def size_and_shape(initial, final, name):
    """`initial` with the group's signals given the final rms on each tube, and with
    the final signals given the initial rms."""

    def rms(f):
        return np.sqrt(np.mean(f**2, axis=-1, keepdims=True))

    ch = GROUPS[name]
    a, b = initial[..., ch, :], final[..., ch, :]
    size, shape = initial.copy(), initial.copy()
    size[..., ch, :] = a * rms(b) / rms(a)
    shape[..., ch, :] = b * rms(a) / rms(b)
    return size, shape


def boundary_difference(a, b):
    """The largest difference between two equilibria's boundary coefficients [m]. Their
    resolutions may differ: a mode one of them lacks is zero there."""

    def modes(eq, name):
        basis = getattr(eq.surface, name[0] + "_basis")
        return dict(zip(map(tuple, basis.modes.tolist()), np.asarray(getattr(eq, name))))

    worst = 0.0
    for name in ("Rb_lmn", "Zb_lmn"):
        u, v = modes(a, name), modes(b, name)
        worst = max(worst, *(abs(u.get(m, 0.0) - v.get(m, 0.0)) for m in {*u, *v}))
    return worst


def make_flux(eq, rho, alpha, args):
    """The proxy's ITGFlux on `eq`, with the network's floor left in."""
    from itg_wrapper import ITGFluxBuilder, build_itg_proxy

    proxy = build_itg_proxy(
        eq,
        rho,
        alpha=alpha,
        ensemble_dir=os.path.join(args.model_dir, "cyclic_invariant_models"),
        ensemble_csv=os.path.join(args.model_dir, "deephyper_exp", "results.csv"),
        n_ensemble=args.n_ensemble,
        nz_internal=args.nz_internal,
    )
    return ITGFluxBuilder(proxy, floor="keep")(eq.params_dict)


def make_ln_q(flux, batch=32):
    """ln Q of signals (..., n_alpha, 7, n_z), averaged over the field lines."""
    import jax
    import jax.numpy as jnp

    @jax.jit
    def f(signals, a_over_LT, a_over_Ln):
        def one(s):
            return jnp.log(flux._Q(s, a_over_LT, a_over_Ln))

        return jax.lax.map(one, signals, batch_size=batch)

    def ln_q(signals, a_over_LT, a_over_Ln):
        lead = signals.shape[:-3]
        flat = jnp.asarray(signals.reshape(-1, *signals.shape[-3:]))
        return np.asarray(f(flat, float(a_over_LT), float(a_over_Ln))).reshape(lead)

    return ln_q


def attribute(ln_q, initial, final, a_over_LT, a_over_Ln):
    """The change in ln Q from `initial` to `final`, signals (n_rho, n_alpha, 7, n_z):
    its total, and by group the Shapley value and the change from swapping the group
    alone and last. Each has shape (n_rho,)."""
    names = list(GROUPS)
    subsets = [frozenset(c) for k in range(len(names) + 1) for c in combinations(names, k)]
    tubes = np.stack([swapped(initial, final, s) for s in subsets])
    value = dict(zip(subsets, ln_q(tubes, a_over_LT, a_over_Ln)))
    none, every = frozenset(), frozenset(names)
    return (
        value[every] - value[none],
        shapley(value, names),
        {n: value[frozenset([n])] - value[none] for n in names},
        {n: value[every] - value[every - {n}] for n in names},
    )


def shares(total, part):
    """{group: share of the total}, or None where the parts mostly cancel."""
    parts = {n: v.mean() for n, v in part.items()}
    if abs(total.mean()) < 0.5 * sum(abs(v) for v in parts.values()):
        return None
    return {n: v / total.mean() for n, v in parts.items()}


def report(ln_q, initial, final, rho, a_over_LT, a_over_Ln):
    """Print one run at one gradient, and return what the table needs of it."""
    total, part, alone, last = attribute(ln_q, initial, final, a_over_LT, a_over_Ln)
    share = shares(total, part)
    print(
        f"\n  a/L_T = {a_over_LT:g}, a/L_n = {a_over_Ln:g}: ln Q changes by "
        f"{total.mean():+.3f} (Q by {np.expm1(total.mean()):+.0%})"
    )
    print(
        f"    {'':16s}{'shapley':>9s}{'share':>7s}{'alone':>8s}{'last':>8s}   shapley at rho = "
        + " ".join(f"{r:<6g}" for r in rho)
    )
    for n in GROUPS:
        print(
            f"    {n:16s}{part[n].mean():+9.3f}{f'{share[n]:.0%}' if share else '--':>7s}"
            f"{alone[n].mean():+8.3f}{last[n].mean():+8.3f}"
            + " " * 21
            + " ".join(f"{v:+.3f}" for v in part[n])
        )
    base = ln_q(initial, a_over_LT, a_over_Ln)
    split = {}
    for n in DRIFTS:
        split[n] = size, shape = [
            (ln_q(s, a_over_LT, a_over_Ln) - base).mean()
            for s in size_and_shape(initial, final, n)
        ]
        print(f"    {n} alone: size only {size:+.3f}, shape only {shape:+.3f}")
    return {
        "a_over_LT": a_over_LT,
        "total": total.mean(),
        "part": {n: v.mean() for n, v in part.items()},
        "share": share,
        "split": split,
    }


def latex(results, caption, label):
    """`results`, {run: [report()'s, one for each a/L_T]}, as a table."""
    columns = [c for run in results.values() for c in run]
    n = len(columns) // len(results)

    def row(name, cell):
        return f"    {name} & " + " & ".join(cell(c) for c in columns) + r" \\"

    def part(name):
        def cell(c):
            share = f"${100 * c['share'][name]:.0f}\\%$" if c["share"] else "--"
            return f"${c['part'][name]:+.2f}$ ({share})"

        return cell

    def heading(run):
        return rf"\multicolumn{{{n}}}{{c}}{{{run.replace('_', chr(92) + '_')}}}"

    lines = [
        r"\begin{table}",
        r"  \begin{center}",
        r"  \begin{tabular}{l" + "c" * len(columns) + "}",
        "    & " + " & ".join(heading(run) for run in results) + r" \\",
        row("$a/L_{T_i}$", lambda c: f"${c['a_over_LT']:g}$"),
        r"    \hline",
        *(row(tex, part(name)) for name, tex in TEX.items()),
        r"    \hline",
        row(r"Total $\Delta \ln Q$", lambda c: f"${c['total']:+.2f}$"),
        row("Change in $Q$", lambda c: rf"${100 * np.expm1(c['total']):+.0f}\%$"),
        r"    \hline",
    ]
    for name in DRIFTS:
        for i, what in enumerate(("magnitude", "shape")):
            lines.append(
                row(
                    f"{name.split()[0].capitalize()}, {what} only",
                    lambda c, name=name, i=i: f"${c['split'][name][i]:+.2f}$",
                )
            )
    lines += [
        r"  \end{tabular}",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        r"  \end{center}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("family", nargs="+", help="a run's EquilibriaFamily, FILE[=LABEL]")
    p.add_argument("--initial", metavar="FILE", help="the re-solved initial equilibrium")
    p.add_argument("--rho", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8])
    p.add_argument(
        "--rho-min",
        type=float,
        default=0.1,
        help="where the tubes are 75.4 a long: their toroidal extent there is every "
        "radius' (geometric_features_profile.py's innermost radius)",
    )
    p.add_argument("--a-lt", type=float, nargs="+", default=[2.0, 3.0, 4.0, 6.0])
    p.add_argument("--a-ln", type=float, default=1.0)
    p.add_argument("--n-alpha", type=int, default=8, help="field lines averaged over")
    p.add_argument("--n-ensemble", type=int, default=10)
    p.add_argument("--nz-internal", type=int, default=301)
    p.add_argument(
        "--model-dir",
        default=os.environ.get("ITG_MODEL_DIR", os.environ.get("ITG_NN_DIR")),
        help="the itg-proxy demo's neural_networks/ (default $ITG_MODEL_DIR, $ITG_NN_DIR)",
    )
    p.add_argument("--tex", metavar="FILE", help="write the table here (.tex)")
    p.add_argument(
        "--caption",
        default="Change in $\\ln Q$ from the initial to the final equilibrium at fixed "
        "gradients, attributed to the geometry the network reads by Shapley value, with "
        "each part's share of the total. Below, the change from replacing only the "
        "magnitude or only the shape along the field line of each drift.",
    )
    p.add_argument("--label", default="tab:itg-attribution")
    args = p.parse_args(argv)
    if args.model_dir is None:
        p.error("pass --model-dir, or set ITG_MODEL_DIR")
    rho = np.unique(args.rho)
    if rho[0] < args.rho_min:
        p.error("--rho goes below --rho-min")

    from geometric_features_profile import load
    from itg_wrapper import A_OVER_LN_RANGE, A_OVER_LT_RANGE, itg_field_lines

    # the network would clip these silently
    for name, values, (lo, hi) in (
        ("--a-lt", args.a_lt, A_OVER_LT_RANGE),
        ("--a-ln", [args.a_ln], A_OVER_LN_RANGE),
    ):
        if not all(lo <= v <= hi for v in values):
            p.error(f"{name} is outside the network's training range, {lo:g} to {hi:g}")

    specs = []
    for spec in args.family:
        path, _, label = spec.partition("=")
        label = label or os.path.basename(path).removesuffix("_all_equilibria.h5")
        if label in [other for _, other in specs]:
            p.error(f"two runs are labelled {label!r}")
        specs.append((path, label))
    # before the geometry, which takes a while
    reference = load(args.initial, None) if args.initial else load(specs[0][0], 0)
    minor_radius = float(reference.compute("a")["a"])
    for path, _ in specs if args.initial else specs[1:]:
        d = boundary_difference(reference, load(path, 0))
        if d <= SAME_BOUNDARY * minor_radius:
            continue
        if args.initial:
            sys.exit(
                f"{path} does not start from {args.initial}: their boundaries differ by "
                f"{d:.3g} m. Give it its own --initial, in a run of its own"
            )
        print(f"note: {path} and {specs[0][0]} start from different equilibria")

    table = np.unique([args.rho_min, *rho])
    keep = np.searchsorted(table, rho)
    alpha = itg_field_lines(args.n_alpha)

    fluxes = {}

    def signals(path, member):
        if (path, member) not in fluxes:
            print(f"geometry of {path}" + ("" if member is None else f"[{member}]"), flush=True)
            fluxes[path, member] = make_flux(load(path, member), table, alpha, args)
        return np.asarray(fluxes[path, member].signals)[keep]

    runs = []
    for path, label in specs:
        start = (args.initial, None) if args.initial else (path, 0)
        runs.append((label, signals(*start), signals(path, -1)))
    # the network is the same in every one of them
    ln_q = make_ln_q(next(iter(fluxes.values())))

    print(f"\n{len(rho)} radii x {len(alpha)} field lines, {args.n_ensemble} networks")
    results = {}
    for label, initial, final in runs:
        print(f"\n{label}")
        results[label] = [
            report(ln_q, initial, final, rho, a_over_LT, args.a_ln) for a_over_LT in args.a_lt
        ]
    if args.tex:
        os.makedirs(os.path.dirname(os.path.abspath(args.tex)), exist_ok=True)
        with open(args.tex, "w") as f:
            f.write(latex(results, args.caption, args.label))
        print(f"\nwrote {args.tex}")


if __name__ == "__main__":
    main()

"""The neoclassical fluxes of several equilibria against collisionality, from
the full drift-kinetic equation: the density scan of Conlin et al., Plasma
Phys. Control. Fusion 68, 115001 (2026), Fig. 7, for a MaNTA run's plasma.

compare_nc_regimes.py's monoenergetic D11 leaves the reader to integrate over
a band of nu*, with a collision operator that does not conserve momentum. Here
each point is one solve_dke over the whole Maxwellian, of the ions and
electrons together, with the Fokker-Planck operator: the solve the optimiser
makes, and the fluxes it reduces.

For each run and rho the plasma is the run's own: T_i, T_e, E_rho and the
gradient scale lengths, all held while the density is scaled by 10^-1 to 10^2.
That moves the collisionality and nothing else (E_rho / T fixes the normalised
Er). Every equilibrium is solved with the same plasmas, so at a given abscissa
the curves differ by geometry alone, and the scan passes exactly through the
run's own density (dotted line).

The abscissa is therefore one number per plasma, the ions' nu* = nu_D R0 /
(iota v) at v_th in the run's own equilibrium; another equilibrium has its own
R0 / iota, and its own nu* is in the .npz.

What is plotted is <Q> / (n T) and <Gamma> / n, the rate the flux empties the
plasma at. The raw flux (--raw, as their figure has it) carries the density
that is being scanned: it is flat where D11 falls as 1/nu, and rises everywhere
else, so it has no minimum to look for. With the scale lengths held, dividing
by n T leaves the shape the diffusivities give, Er drive and off-diagonal terms
included -- which is still not D11's, nor need its minimum be at the run's nu*:
the optimiser lowers the flux at the plasma it has, and does not move the
plasma to a minimum. An optimum tailored to its own plasma is the lowest curve
at the dotted line. A table gives the fluxes there, for every run's plasma.

Er is held at the run's value, so away from the run's own equilibrium and
density the plasma is not ambipolar: this is the response of the geometry to a
given plasma, not a set of self-consistent states.

A case is name=equilibrium[@run.nc,n0]: a DESC file (:i picks from a family,
the last by default) or an example name, which is rescaled as the drivers
rescale it, and a MaNTA run on it with its n0 [m^-3]. One figure per run.

    python compare_nc_fluxes.py
    python compare_nc_fluxes.py --quantity Qi,Qe,Gi,Vi --decades 2,2

The results go to --out before anything is plotted, and --from plots them again
without a solve. Several files, a radius or a run in each say, are joined by
the names of their cases and runs into one figure per run:

    python compare_nc_fluxes.py --from nc_fluxes_*.npz --quantity Qi,Qe,Gi

Real drift-kinetic solves: one point per device at a time, forward only. With
TEST_STELLARATOR set they are replaced by dke_sol's mock fluxes, to try the
script without a solve; the numbers then mean nothing, and the plot says so.
"""

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STELLARATOR = os.path.dirname(HERE)
sys.path[:0] = [STELLARATOR, os.path.join(STELLARATOR, "diagnostics"), HERE]

from paper_style import INITIAL, STYLES, use as use_paper_style

MOCK = "TEST_STELLARATOR" in os.environ

# in the order `solve` returns them: labels raw, and per particle
QUANTITIES = {
    "Gi": (
        r"$\langle \Gamma_i \rangle$ [m$^{-3}$ s$^{-1}$]",
        r"$\langle \Gamma_i \rangle / n$ [s$^{-1}$]",
    ),
    "Ge": (
        r"$\langle \Gamma_e \rangle$ [m$^{-3}$ s$^{-1}$]",
        r"$\langle \Gamma_e \rangle / n$ [s$^{-1}$]",
    ),
    "Qi": (
        r"$\langle Q_i \rangle$ [W m$^{-3}$]",
        r"$\langle Q_i \rangle / n T_i$ [s$^{-1}$]",
    ),
    "Qe": (
        r"$\langle Q_e \rangle$ [W m$^{-3}$]",
        r"$\langle Q_e \rangle / n T_e$ [s$^{-1}$]",
    ),
    "Vi": (r"$\langle V_{\parallel,i} B \rangle$ [T m s$^{-1}$]",) * 2,
}
ELEMENTARY_CHARGE = 1.602176634e-19

DEFAULT_CASES = [
    "initial=eq_aux_high_col_all_equilibria.h5:0",
    "A=eq_aux_high_col_all_equilibria.h5@stellarator_opteq_aux_high_col.nc,1e20",
    "B=eq_aux_all_equilibria.h5@stellarator_opteq_aux.nc,1e19",
    "W7-X=W7-X",
]


def parse_case(text):
    name, sep, rest = text.partition("=")
    if not sep:
        raise SystemExit(f"a case is name=equilibrium[@run.nc,n0], got {text}")
    eq, _, run = rest.partition("@")
    if not run:
        return name, eq, None
    nc, sep, n0 = run.rpartition(",")
    if not sep:
        raise SystemExit(f"a run is run.nc,n0 with n0 in m^-3, got {run}")
    return name, eq, (nc, float(n0))


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--case",
        action="append",
        help="name=equilibrium[@run.nc,n0]; repeat for more (up to "
        f"{len(STYLES)}). Default: "
        + " ".join(DEFAULT_CASES),
    )
    p.add_argument("--T0", type=float, default=1000.0, help="the runs' T0 [eV]")
    p.add_argument("--rho", default="0.1,0.5,0.8")
    p.add_argument(
        "--decades", default="1,2", help="of density, below and above the run's"
    )
    p.add_argument("--per-decade", type=int, default=5, help="points")
    p.add_argument(
        "--resolution",
        default="85g,7,43,77",
        help="na,nx,ntheta,nzeta; g is the adaptive pitch grid (pitch_grids.py)",
    )
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument("--grids", type=int, default=3, help="multigrid max_grids")
    p.add_argument(
        "--quantity", default="Qi,Qe", help="to plot, from " + ",".join(QUANTITIES)
    )
    p.add_argument("--raw", action="store_true", help="plot the fluxes themselves")
    p.add_argument("--out", default="nc_fluxes.npz")
    p.add_argument(
        "--from",
        dest="files",
        nargs="+",
        metavar="NPZ",
        help="plot these --out files, joined, instead of solving",
    )
    p.add_argument(
        "--plot", default="figs/nc_fluxes.pdf", help="the run's name is added to it"
    )
    args = p.parse_args()
    quantities = args.quantity.split(",")
    if not set(quantities) <= set(QUANTITIES):
        raise SystemExit("quantities are " + ", ".join(QUANTITIES))
    if args.files:
        if args.case:
            raise SystemExit("--from takes its cases from the files, not --case")
        show(load(args.files), quantities, args.raw, args.plot)
        return

    cases = [parse_case(c) for c in (args.case or DEFAULT_CASES)]
    names = [c[0] for c in cases]
    if len(cases) > len(STYLES) or len(set(names)) < len(names):
        raise SystemExit(f"up to {len(STYLES)} cases, each with its own name")
    runs = [c for c, (*_, run) in enumerate(cases) if run]
    if not runs:
        raise SystemExit("no case has a run: name=equilibrium@run.nc,n0")
    below, above = (int(d) for d in args.decades.split(","))
    # the run's own density is one of the points
    steps = np.arange(-below * args.per_decade, above * args.per_decade + 1)
    factors = 10.0 ** (steps / args.per_decade)
    here = below * args.per_decade

    # first: the devices, their mesh and XLA's flags
    from jax_setup import data_sharding, devices

    import jax

    jax.config.update("jax_enable_x64", True)
    import equinox as eqx
    import jax.numpy as jnp
    from yancc import Field
    from yancc.solve import solve_dke
    from yancc.species import Electron, LocalMaxwellian, _nustar
    from yancc.velocity_grids import MaxwellSpeedGrid, UniformPitchAngleGrid
    from yancc_collisionality_scan import (
        adaptive_flags,
        load_equilibrium,
        parse_resolutions,
    )

    from dke_sol import physical_test_moments
    from manta_state import Ion, manta_local_gradients, manta_local_state
    from pitch_grids import AdaptivePitchGrid, resolve_pitchgrid

    ((na, nx, nt, nz),) = parse_resolutions(args.resolution)
    adaptive = adaptive_flags(args.resolution)[0]
    pitch = AdaptivePitchGrid(na) if adaptive else UniformPitchAngleGrid(na)
    speed = MaxwellSpeedGrid(nx)

    def plasma(n, state):
        """[ions, electrons], as dke_sol orders them."""
        _, Te, Ti, _, dlnn, dlnTe, dlnTi = state
        return [
            LocalMaxwellian.from_scale_lengths(s, T, n, -dlnT, -dlnn)
            for s, T, dlnT in ((Ion, Ti, dlnTi), (Electron, Te, dlnTe))
        ]

    def solve(n, state, field):
        species, Erho = plasma(n, state), state[3]
        if MOCK:
            G, Q, _, flow = physical_test_moments(
                species, Erho, field, None, None, True
            )
            return jnp.stack([*G, *Q, flow / (n * Ion.charge)]), 0.0, True
        # as dke_sol.yancc_moments solves it, keeping the solver's verdict
        sol, info = solve_dke(
            field,
            resolve_pitchgrid(pitch, field, species, Erho),
            speed,
            species,
            Erho=Erho,
            rtol=args.rtol,
            throw=False,
            verbose=0,
            multigrid_options={"smooth_solver": "dense", "max_grids": args.grids},
        )
        G, Q = sol.get("<particle_flux>"), sol.get("<heat_flux>")
        out = jnp.stack([*G, *Q, sol.get("<V||B>")[0]])
        return out, info["res"], info["success"]

    batch = eqx.filter_jit(eqx.filter_vmap(solve, in_axes=(0, None, None)))

    rhos = [float(r) for r in args.rho.split(",")]
    ndev, nnu = len(devices), len(factors)
    eqs = [load_equilibrium(eq) for _, eq, _ in cases]
    print(f"{ndev} device(s), na,nx,ntheta,nzeta = {args.resolution}, {nnu} densities")
    if MOCK:
        print("TEST_STELLARATOR is set: MOCK fluxes, no drift-kinetic solve")

    # [run, rho]: n, Te, Ti, E_rho, and the log gradients of n, Te, Ti
    states = np.full((len(runs), len(rhos), 7), np.nan)
    for r, c in enumerate(runs):
        nc, n0 = cases[c][2]
        for b, rho in enumerate(rhos):
            try:
                states[r, b, :4] = manta_local_state(
                    nc, eqs[c], rho, {"n0": n0, "T0": args.T0}
                )
                states[r, b, 4:] = manta_local_gradients(nc, eqs[c], rho)
            except (KeyError, IndexError) as e:
                raise SystemExit(
                    f"{nc} has no {e}: a case's run has to evolve the density, "
                    "both temperatures and Er"
                ) from e

    shape = (len(runs), len(cases), len(rhos), nnu)
    F = np.full(shape + (len(QUANTITIES),), np.nan)
    residual, ok = np.full(shape, np.nan), np.zeros(shape, bool)
    nustar = np.full(shape, np.nan)  # the ions', in each equilibrium
    for b, rho in enumerate(rhos):
        fields = [Field.from_desc(eq, rho, nt, nz) for eq in eqs]
        for r, own in enumerate(runs):
            n, Te, Ti, Erho, dlnn, dlnTe, dlnTi = states[r, b]
            density = n * factors
            print(
                f"\nrho = {rho}, {names[own]}'s plasma: n = {n:.2e} m^-3, "
                f"T_i = {Ti:.0f} eV, T_e = {Te:.0f} eV, E_rho = {Erho:.2e} V, "
                f"a/L_n = {-dlnn:.2f}, a/L_Ti = {-dlnTi:.2f}, a/L_Te = {-dlnTe:.2f}",
                flush=True,
            )
            for c, field in enumerate(fields):
                t = time.perf_counter()
                for i, ni in enumerate(density):
                    ions, electrons = plasma(ni, states[r, b])
                    nustar[r, c, b, i] = float(_nustar(ions, field, 1.0, electrons))
                for i in range(0, nnu, ndev):
                    # a point per device; the last batch is padded
                    s = np.minimum(np.arange(i, i + ndev), nnu - 1)
                    ns = jax.device_put(jnp.asarray(density[s]), data_sharding)
                    out = batch(ns, jnp.asarray(states[r, b]), field)
                    F[r, c, b, s], residual[r, c, b, s], ok[r, c, b, s] = map(
                        np.asarray, out
                    )
                bad = (~ok[r, c, b]).sum()
                print(
                    f"  {names[c]:>10s}: {time.perf_counter() - t:7.1f}s, "
                    f"nu*_i = {nustar[r, c, b, here]:.3g} at the run's density"
                    + (f", {bad} of {nnu} NOT CONVERGED" if bad else ""),
                    flush=True,
                )

    results = dict(
        cases=np.array(names),
        equilibria=np.array([eq for _, eq, _ in cases]),
        runs=np.array([names[c] for c in runs]),
        rho=np.array(rhos),
        density_factor=factors,
        states=states,
        state_columns=np.array("n Te Ti Erho dlnn dlnTe dlnTi".split()),
        nustar_i=nustar,
        quantities=np.array(list(QUANTITIES)),
        fluxes=F,
        residual=residual,
        converged=ok,
        resolution=args.resolution,
        mock=MOCK,
    )
    if args.out:
        np.savez(args.out, **results)
        print(f"\nwrote {args.out}")
    show(results, quantities, args.raw, args.plot)


def load(paths):
    """The results in `paths`, joined: every run, case and rho that any of them
    has. What no file has is NaN."""
    files = []
    for path in paths:
        with np.load(path) as f:
            if not {"fluxes", "nustar_i", "density_factor"} <= set(f.files):
                print(f"skipping {path}: not from this script")
                continue
            files.append((path, {k: f[k] for k in f.files}))
    if not files:
        raise SystemExit("none of the files is from this script")

    first, factors = files[0][0], files[0][1]["density_factor"]
    names, runs, equilibria = [], [], {}
    for path, d in files:
        f = d["density_factor"]
        if f.shape != factors.shape or not np.allclose(f, factors):
            raise SystemExit(f"{path} and {first} scan different densities")
        if list(d["quantities"]) != list(QUANTITIES):
            raise SystemExit(f"{path} has other quantities than this script")
        for name, eq in zip(d["cases"].tolist(), d["equilibria"].tolist()):
            if equilibria.setdefault(name, eq) != eq:
                raise SystemExit(f"{name} is {eq} in {path}, but {equilibria[name]}")
            names += [name] * (name not in names)
        runs += [r for r in d["runs"].tolist() if r not in runs]
    # one radius, however it was rounded on its way here
    rhos = np.unique(np.concatenate([d["rho"] for _, d in files]).round(9))
    resolutions = sorted({str(d["resolution"]) for _, d in files})
    if len(resolutions) > 1:
        print("the files differ in resolution: " + "; ".join(resolutions))

    shape = (len(runs), len(names), len(rhos), len(factors))
    states = np.full((len(runs), len(rhos), 7), np.nan)
    F = np.full(shape + (len(QUANTITIES),), np.nan)
    nustar, ok = np.full(shape, np.nan), np.zeros(shape, bool)
    source = {}
    for path, d in files:
        for r0, run in enumerate(d["runs"].tolist()):
            for b0, rho in enumerate(d["rho"].round(9)):
                r, b = runs.index(run), int(np.searchsorted(rhos, rho))
                state = d["states"][r0, b0]
                if np.isfinite(states[r, b]).all() and not np.allclose(
                    states[r, b], state, rtol=1e-6
                ):
                    raise SystemExit(
                        f"{path} has another plasma for {run} at rho = {rho} "
                        "than the files before it"
                    )
                states[r, b] = state
                for c0, name in enumerate(d["cases"].tolist()):
                    c = names.index(name)
                    other = source.setdefault((r, c, b), path)
                    if other != path:
                        raise SystemExit(
                            f"{other} and {path} both have {name} in {run}'s "
                            f"plasma at rho = {rho}: leave one out"
                        )
                    F[r, c, b] = d["fluxes"][r0, c0, b0]
                    nustar[r, c, b] = d["nustar_i"][r0, c0, b0]
                    ok[r, c, b] = d["converged"][r0, c0, b0]
    if len(names) > len(STYLES):
        raise SystemExit(f"up to {len(STYLES)} cases, not " + ", ".join(names))
    print(f"{len(files)} file(s): cases {', '.join(names)}; runs {', '.join(runs)}")
    return dict(
        cases=np.array(names),
        runs=np.array(runs),
        rho=rhos,
        density_factor=factors,
        states=states,
        nustar_i=nustar,
        fluxes=F,
        converged=ok,
        mock=any(bool(d["mock"]) for _, d in files),
    )


def show(results, quantities, raw, path):
    """The table of heat fluxes at the runs' own densities, and a figure per run
    if there is a `path` for it."""
    names, runs = results["cases"].tolist(), results["runs"].tolist()
    rhos, factors = results["rho"].tolist(), results["density_factor"]
    states, nustar = results["states"], results["nustar_i"]
    F, ok = results["fluxes"], results["converged"]
    here = int(np.argmin(np.abs(np.log(factors))))

    print(
        "\nHeat fluxes <Q . grad rho> [kW m^-3] of each equilibrium (row) holding\n"
        "each run's plasma (column); * the smallest of its column"
    )
    for q in ("Qi", "Qe"):
        for b, rho in enumerate(rhos):
            table = F[:, :, b, here, list(QUANTITIES).index(q)] / 1e3
            print(f"\n  {q}, rho = {rho}")
            print(" " * 12 + "".join(f"{run + ' plasma':>16s}" for run in runs))
            for c, name in enumerate(names):
                row = ""
                for column in table:
                    finite = np.isfinite(column).any()
                    best = finite and c == np.nanargmin(np.abs(column))
                    row += f"{column[c]:15.4g}" + ("*" if best else " ")
                print(f"{name:>12s}{row}")

    if not path:
        return
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    stem, ext = os.path.splitext(path)
    labels = {q: QUANTITIES[q][0 if raw else 1] for q in quantities}
    for r, run in enumerate(runs):
        y = F[r]
        if not raw:
            n = states[r, :, 0, None] * factors  # [rho, density]
            Te, Ti = states[r, :, 1:3].T[..., None] * ELEMENTARY_CHARGE
            y = y / np.stack([n, n, n * Ti, n * Te, np.ones_like(n)], axis=-1)
        c = names.index(run)
        b = np.isfinite(nustar[r, c]).all(axis=-1)  # joined files: the radii it has
        plot(
            f"{stem}_{run}{ext}",
            names,
            c,
            [rho for rho, has in zip(rhos, b) if has],
            nustar[r, c, b],
            here,
            labels,
            y[:, b],
            ok[r][:, b],
            results["mock"],
        )


def plot(path, names, own, rhos, nustar, here, quantities, F, ok, mock):
    """One run's plasma: a row per quantity and a column per rho, or a column per
    quantity for a single rho. `quantities` maps each to its label, `nustar` is
    [rho, density], F [case, rho, density, quantity]."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    use_paper_style()
    # "initial" as in the other figures, and the other cases in STYLES' order
    others = iter(STYLES)
    styles = [INITIAL if n.lower() == "initial" else next(others) for n in names]
    single = len(rhos) == 1
    rows, cols = (1, len(quantities)) if single else (len(quantities), len(rhos))
    fig, axs = plt.subplots(
        rows,
        cols,
        figsize=(3.2 * cols + 0.4, 2.8 * rows + 0.7),
        sharex="col",
        squeeze=False,
        layout="constrained",
    )
    if single:
        axs = axs.T  # [quantity, rho] either way
    for e, q in enumerate(quantities):
        k = list(QUANTITIES).index(q)
        for b, rho in enumerate(rhos):
            ax = axs[e, b]
            ax.set_box_aspect(1)
            x = nustar[b]
            for c, name in enumerate(names):
                if np.isnan(F[c]).all():
                    continue  # joined files: not solved in this plasma
                y, bad = F[c, b, :, k], ~ok[c, b]
                color = styles[c]["color"]
                ax.loglog(x, np.abs(y), label=name, **styles[c])
                # on a log axis a flux that changes sign has to say so
                ax.plot(
                    x[y < 0], np.abs(y[y < 0]), "o", color=color, mfc="w", ms=5
                )
                ax.plot(x[bad], np.abs(y[bad]), "x", color=color, ms=7)
            ax.axvline(x[here], color="0.3", ls=":", lw=1.3, zorder=0)
            if single or e == 0:
                ax.set_title(rf"$\rho={rho}$", fontsize=10)
            if single or e == len(quantities) - 1:
                ax.set_xlabel(rf"$\nu^*_i$ (in {names[own]})")
        axs[e, 0].set_ylabel(quantities[q])
    handles, labels = axs[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="0.3", ls=":", lw=1.3))
    labels.append(f"{names[own]}'s plasma")
    if (F[..., [list(QUANTITIES).index(q) for q in quantities]] < 0).any():
        handles.append(
            plt.Line2D([], [], color="0.3", ls="", marker="o", mfc="w", ms=5)
        )
        labels.append("negative")
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncols=min(len(labels), 3 * cols),
        frameon=False,
        fontsize=9,
    )
    if mock:
        fig.text(
            0.5,
            0.5,
            "MOCK FLUXES",
            color="0.8",
            fontsize=40,
            rotation=30,
            ha="center",
            va="center",
            zorder=0,
        )
    fig.savefig(path, dpi=300)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

"""compare_nc_regimes.py's collisionality scan on one MaNTA run, repeated at
several yancc resolutions, to see how well each resolves the 1/nu branch.

The plasma is a MaNTA run's, at each rho (manta_state.manta_local_state): its
density, temperatures and Er, as compare_nc_regimes.py reads them. Er drives
the monoenergetic DKE, normalised at the thermal speed of --species, and the
pitch grid is what the optimiser's solves use:

* "a" (adaptive): yancc's DKEGaussianPitchAngleGrid, clustered in the
  collisional layers of the run's ions and electrons at this rho and Er, as
  pitch_grids.resolve_pitchgrid builds it. It is built once per rho and
  resolution, for the plasma, and then held fixed over the nu* scan -- as a
  DKE solve holds one grid for every speed -- so the scan shows how far below
  the plasma's own collisionality that grid still resolves the boundary layer.
* "u" (uniform): a uniform grid in pitch angle.

For each rho and resolution (na, ntheta, nzeta, grid) this solves the
monoenergetic DKE over a range of nu* and plots D11; the bottom row is D11
over the last (reference) resolution's. A resolution that has not converged
shows up as a ratio moving away from 1, usually at low nu*, where the layer
narrows. The shaded band is the nu* the species' heat flux samples (the
middle 80% of its energy weight, manta_state.X_HEAT), so the part of the scan
that matters for the run is marked. An x marks a solve that did not converge.

The scan is in nu* = nu R0 / (iota v); solve_mdke takes nuhat = nu / v
[1/m], so each surface converts with its own R0 / iota (from the reference
resolution's field), and every resolution solves at the same nuhat.

    python compare_nc_regimes_resolution.py
    python compare_nc_regimes_resolution.py \\
        --nc stellarator_opteq_aux_high_col.nc \\
        --eq eq_aux_high_col_all_equilibria.h5 --n0 1e20 \\
        --resolutions 45,17,17,u:45,17,17:171,43,71 --rho 0.1,0.5,0.8
"""

import argparse
import time

import numpy as np


def parse_resolutions(text, default_grid):
    out = []
    for part in text.split(":"):
        fields = part.split(",")
        if len(fields) not in (3, 4):
            raise SystemExit(f"na,ntheta,nzeta[,a|u], got {part}")
        na, nt, nz = (int(v) for v in fields[:3])
        grid = fields[3] if len(fields) == 4 else default_grid
        if grid not in ("a", "u"):
            raise SystemExit(f"the grid is a (adaptive) or u (uniform), got {part}")
        if nt % 2 == 0 or nz % 2 == 0:
            raise SystemExit(f"ntheta and nzeta must be odd, got {part}")
        out.append((na, nt, nz, grid))
    return out


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    # the run: by default B, the low-collisionality one, where 1/nu matters
    p.add_argument("--nc", default="stellarator_opteq_aux.nc", help="MaNTA output")
    p.add_argument(
        "--eq", default="eq_aux_all_equilibria.h5", help="the run's DESC family"
    )
    p.add_argument(
        "--eq-index",
        type=int,
        default=-1,
        help="the family's equilibrium the MaNTA output was solved on",
    )
    p.add_argument("--n0", type=float, default=1e19, help="the run's n0 [m^-3]")
    p.add_argument("--T0", type=float, default=1000.0, help="the run's T0 [eV]")
    p.add_argument(
        "--species",
        choices=("electron", "ion"),
        default="electron",
        help="whose thermal speed normalises Er, and whose heat-flux band is shown",
    )
    p.add_argument("--rho", default="0.1,0.5,0.8")
    p.add_argument(
        "--resolutions",
        default="45,17,17:45,33,53:91,43,71:171,43,71",
        help="na,ntheta,nzeta[,a|u][:...]; the last is the reference",
    )
    p.add_argument(
        "--grid",
        choices=("a", "u"),
        default="a",
        help="the pitch grid of a resolution that does not name one",
    )
    p.add_argument("--floor", type=float, default=0.2, help="adaptive grid floor")
    p.add_argument("--nu-min", type=float, default=1e-5, help="nu* = nu R0/(iota v)")
    p.add_argument("--nu-max", type=float, default=10.0)
    p.add_argument("--nnu", type=int, default=24)
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument("--grids", type=int, default=3, help="multigrid max_grids")
    p.add_argument("--out", help=".npz to write the results to")
    p.add_argument("--plot", default="figs/nc_mdke_resolution.pdf")
    args = p.parse_args()

    import jax

    jax.config.update("jax_enable_x64", True)
    import desc.io
    import equinox as eqx
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec
    from yancc import Field, UniformPitchAngleGrid, solve_mdke
    from yancc.species import Electron, LocalMaxwellian, _Estar, _nustar
    from yancc.velocity_grids import DKEGaussianPitchAngleGrid

    from manta_state import X_HEAT, Ion, manta_local_state

    rhos = [float(r) for r in args.rho.split(",")]
    resolutions = parse_resolutions(args.resolutions, args.grid)
    tags = [
        f"{na},{nt},{nz} {'adaptive' if g == 'a' else 'uniform'}"
        for na, nt, nz, g in resolutions
    ]

    # the nu axis is sharded over devices, as in compare_nc_regimes.py; the
    # count has to divide evenly
    ndev = jax.device_count()
    nnu = -(-args.nnu // ndev) * ndev
    nustars = np.logspace(np.log10(args.nu_min), np.log10(args.nu_max), nnu)
    mesh = jax.make_mesh((ndev,), ("axis",), axis_types=(jax.sharding.AxisType.Auto,))
    sharding = NamedSharding(mesh, PartitionSpec("axis"))
    mg = {"smooth_solver": "dense", "max_grids": args.grids}

    def d11(nu, field, pitchgrid, erhohat):
        sol, info = solve_mdke(
            field,
            pitchgrid,
            erhohat,
            nu,
            verbose=0,
            rtol=args.rtol,
            multigrid_options=mg,
        )
        return sol.get("Dij")[0, 0], info["res1"], info["success1"]

    scan = eqx.filter_jit(eqx.filter_vmap(d11, in_axes=(0, None, None, None)))

    fam = desc.io.load(args.eq)
    eq = fam[args.eq_index] if hasattr(fam, "__len__") else fam
    normalization = {"n0": args.n0, "T0": args.T0}
    print(f"{args.nc} on {args.eq}[{args.eq_index}], n0 {args.n0:g}, T0 {args.T0:g}")

    shape = (len(rhos), len(resolutions), nnu)
    D = np.full(shape, np.nan)
    res = np.full(shape, np.nan)
    ok = np.zeros(shape, bool)
    wall = np.full(shape[:2], np.nan)
    nustar_per_nuhat = np.full(len(rhos), np.nan)
    nuhat = np.full((len(rhos), nnu), np.nan)
    band = np.full((len(rhos), 3), np.nan)  # the heat band's 90%, 50%, 10% nu*
    state = np.full((len(rhos), 4), np.nan)  # n, Te, Ti, E_rho

    for b, rho in enumerate(rhos):
        n, Te, Ti, Erho = manta_local_state(args.nc, eq, rho, normalization)
        state[b] = n, Te, Ti, Erho
        # gradients play no part in the grid or the monoenergetic coefficients
        electrons = LocalMaxwellian(
            Electron, temperature=Te, density=n, dTdrho=0.0, dndrho=0.0
        )
        ions = LocalMaxwellian(Ion, temperature=Ti, density=n, dTdrho=0.0, dndrho=0.0)
        # as dke_sol.py orders them for the solve the adaptive grid serves
        plasma = [ions, electrons]
        own, other = (
            (electrons, ions) if args.species == "electron" else (ions, electrons)
        )

        # R0 / iota from the reference resolution, so every resolution at this
        # rho solves at the same nuhat
        ref_field = Field.from_desc(eq, rho, *resolutions[-1][1:3])
        nustar_per_nuhat[b] = float(ref_field.R_major / jnp.abs(ref_field.iota))
        nuhat[b] = nustars / nustar_per_nuhat[b]
        nu_dev = jax.device_put(jnp.asarray(nuhat[b]), sharding)
        band[b] = [float(_nustar(own, ref_field, x, other)) for x in X_HEAT[::-1]]
        print(
            f"rho={rho}: n = {n:.3e} m^-3, T_e = {Te:.1f} eV, T_i = {Ti:.1f} eV, "
            f"E_rho = {Erho:.3e} V; {args.species} heat-flux nu* "
            f"{band[b, 0]:.3g}..{band[b, 2]:.3g} (median {band[b, 1]:.3g})",
            flush=True,
        )
        for c, (na, nt, nz, g) in enumerate(resolutions):
            field = Field.from_desc(eq, rho, nt, nz)
            erhohat = _Estar(own, field, Erho, 1.0)
            if g == "a":
                pitchgrid = DKEGaussianPitchAngleGrid(
                    na, field, plasma, jnp.asarray(Erho), floor=args.floor
                )
            else:
                pitchgrid = UniformPitchAngleGrid(na)
            t = time.perf_counter()
            out = scan(nu_dev, field, pitchgrid, erhohat)
            D[b, c], res[b, c], ok[b, c] = (np.asarray(o) for o in out)
            wall[b, c] = time.perf_counter() - t
            bad = (~ok[b, c]).sum()
            print(
                f"rho={rho} {tags[c]}: {wall[b, c]:.1f}s, "
                f"max residual {np.nanmax(res[b, c]):.1e}"
                + (f", {bad} of {nnu} NOT CONVERGED" if bad else ""),
                flush=True,
            )

    # the worst disagreement with the reference, over the scan and over the
    # heat band alone
    ratio = D / D[:, -1:, :]
    print("\nmax |D11 / D11_ref - 1|: over the scan; over the heat band")
    for b, rho in enumerate(rhos):
        in_band = (nustars >= band[b, 0]) & (nustars <= band[b, 2])
        for c in range(len(resolutions) - 1):
            err = np.abs(ratio[b, c] - 1)
            k = int(np.nanargmax(err))
            err_band = np.nanmax(err[in_band]) if in_band.any() else np.nan
            print(
                f"  rho={rho:<4} {tags[c]:>22s}: {err[k]:.2e} at nu* "
                f"{nustars[k]:.1e}; {err_band:.2e}"
            )

    if args.out:
        np.savez(
            args.out,
            nc=args.nc,
            eq_file=args.eq,
            eq_index=args.eq_index,
            species=args.species,
            rho=np.array(rhos),
            resolutions=np.array(tags),
            nustar=nustars,
            nuhat=nuhat,
            D11=D,
            residual=res,
            converged=ok,
            wall=wall,
            nustar_per_nuhat=nustar_per_nuhat,
            heat_band=band,
            state=state,
        )
        print(f"wrote {args.out}")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"font.family": "serif", "font.size": 10})
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        fig, axs = plt.subplots(
            2,
            len(rhos),
            figsize=(3.6 * len(rhos), 6.0),
            sharex=True,
            squeeze=False,
            layout="constrained",
            gridspec_kw={"height_ratios": [2, 1]},
        )
        for b, rho in enumerate(rhos):
            top, bot = axs[0, b], axs[1, b]
            for a in (top, bot):
                a.axvspan(band[b, 0], band[b, 2], color="0.85", lw=0, zorder=0)
                a.axvline(band[b, 1], color="0.5", ls="--", lw=0.8, zorder=0)
            for c, tag in enumerate(tags):
                col = "k" if c == len(tags) - 1 else colors[c % len(colors)]
                ls = "-" if resolutions[c][3] == "a" else ":"
                top.loglog(nustars, D[b, c], color=col, ls=ls, label=tag)
                bad = ~ok[b, c]
                top.loglog(nustars[bad], D[b, c][bad], "x", color=col, ms=7)
                if c < len(tags) - 1:
                    bot.semilogx(nustars, ratio[b, c], color=col, ls=ls)
            bot.axhline(1.0, color="k", lw=0.5)
            top.set_title(rf"$\rho={rho}$")
            top.set_box_aspect(1)
            bot.set_xlabel(r"$\nu^* = \nu R_0 / (\iota v)$")
        axs[0, 0].set_ylabel(r"$\hat{D}_{11}$")
        axs[1, 0].set_ylabel(r"$\hat{D}_{11} / \hat{D}_{11}^\mathrm{ref}$")
        axs[0, -1].legend(fontsize=7, title=r"$n_a, n_\theta, n_\zeta$")
        fig.suptitle(f"{args.nc} on {args.eq} [{args.eq_index}]", fontsize=10)
        fig.savefig(args.plot, dpi=300)
        print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()

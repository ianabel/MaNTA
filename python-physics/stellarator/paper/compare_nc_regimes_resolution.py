"""compare_nc_regimes.py's collisionality scan on one equilibrium, repeated at
several yancc resolutions.

For each rho and resolution (na, ntheta, nzeta) this solves the monoenergetic
DKE over a range of collisionality and plots D11. Its physics inputs match
compare_nc_regimes.py: a uniform pitch grid, Er from the same 15 keV electron
species and E_rho = --er volts, and the same multigrid options. The top row
shows D11 against nu*, one panel per rho and one colour per resolution. The
bottom row shows D11 divided by the last (reference) resolution's D11. A
resolution that has not converged in na or the surface grid shows up as a
ratio moving away from 1, usually at low nu, where the boundary layers narrow.

The scan is in the usual monoenergetic nu* = nu R0 / (iota v). solve_mdke
takes nuhat = nu / v [1/m], so each surface's nu* range is converted with that
surface's R0 / iota (from the reference resolution's field), and every rho
covers the same nu*. (compare_nc_regimes.py passes nuhat directly but labels
the axis nu*.) An x marks a solve that did not converge.

    python compare_nc_regimes_resolution.py
    python compare_nc_regimes_resolution.py --resolutions 45,17,17:45,23,33:171,43,71 \\
        --rho 0.1,0.5,0.8 --out figs/nc_mdke_resolution.npz \\
        --plot figs/nc_mdke_resolution.pdf
"""

# The equilibrium to scan: a DESC file, and which equilibrium of the family
# (-1 the final one, 0 the initial one). Ignored for a file holding one.
EQ_FILE = "eq6_all_equilibria.h5"
EQ_INDEX = -1

import argparse
import time

import numpy as np


def parse_resolutions(text):
    out = []
    for part in text.split(":"):
        na, nt, nz = (int(v) for v in part.split(","))
        if nt % 2 == 0 or nz % 2 == 0:
            raise SystemExit(f"ntheta and nzeta must be odd, got {part}")
        out.append((na, nt, nz))
    return out


def load_eq(path, index):
    import desc.io

    eq = desc.io.load(path)
    return eq[index] if hasattr(eq, "__len__") else eq


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--rho", default="0.1,0.5,0.8")
    p.add_argument(
        "--resolutions",
        default="45,17,17:45,23,33:91,33,53:171,43,71",
        help="na,ntheta,nzeta[:...]; the last is the reference "
        "(171,43,71 is compare_nc_regimes.py's)",
    )
    p.add_argument("--nu-min", type=float, default=1e-4, help="nu* = nu R0/(iota v)")
    p.add_argument("--nu-max", type=float, default=10.0)
    p.add_argument("--nnu", type=int, default=20)
    p.add_argument("--er", type=float, default=-1e3, help="E_rho [V]")
    p.add_argument("--rtol", type=float, default=1e-5)
    p.add_argument("--grids", type=int, default=3, help="multigrid max_grids")
    p.add_argument("--out", help=".npz to write the results to")
    p.add_argument("--plot", default="figs/nc_mdke_resolution.pdf")
    args = p.parse_args()

    import jax

    jax.config.update("jax_enable_x64", True)
    import equinox as eqx
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec
    from yancc import Field, UniformPitchAngleGrid, solve_mdke
    from yancc.species import Electron, LocalMaxwellian, _Estar

    rhos = [float(r) for r in args.rho.split(",")]
    resolutions = parse_resolutions(args.resolutions)
    tags = [f"{na},{nt},{nz}" for na, nt, nz in resolutions]

    # the nu axis is sharded over devices, as in compare_nc_regimes.py; the
    # count has to divide evenly
    ndev = jax.device_count()
    nnu = -(-args.nnu // ndev) * ndev
    nustars = np.logspace(np.log10(args.nu_min), np.log10(args.nu_max), nnu)
    mesh = jax.make_mesh((ndev,), ("axis",), axis_types=(jax.sharding.AxisType.Auto,))
    sharding = NamedSharding(mesh, PartitionSpec("axis"))

    species = LocalMaxwellian(
        Electron, temperature=15.0e3, density=1.0e20, dTdrho=-2.0e3, dndrho=-0.4e20
    )
    mg = {"smooth_solver": "dense", "max_grids": args.grids}

    def d11(nu, field, na, erhohat):
        sol, info = solve_mdke(
            field,
            UniformPitchAngleGrid(na),
            erhohat,
            nu,
            verbose=0,
            rtol=args.rtol,
            multigrid_options=mg,
        )
        return sol.get("Dij")[0, 0], info["res1"], info["success1"]

    scan = eqx.filter_jit(eqx.filter_vmap(d11, in_axes=(0, None, None, None)))

    shape = (len(rhos), len(resolutions), nnu)
    D = np.full(shape, np.nan)
    res = np.full(shape, np.nan)
    ok = np.zeros(shape, bool)
    wall = np.full(shape[:2], np.nan)
    nustar_per_nuhat = np.full(len(rhos), np.nan)
    nuhat = np.full((len(rhos), nnu), np.nan)

    eq = load_eq(EQ_FILE, EQ_INDEX)
    print(f"{EQ_FILE}[{EQ_INDEX}]")
    for b, rho in enumerate(rhos):
        # R0 / iota from the reference resolution, so every resolution at this
        # rho solves at the same nuhat
        na, nt, nz = resolutions[-1]
        ref_field = Field.from_desc(eq, rho, nt, nz)
        nustar_per_nuhat[b] = float(ref_field.R_major / jnp.abs(ref_field.iota))
        nuhat[b] = nustars / nustar_per_nuhat[b]
        nu_dev = jax.device_put(jnp.asarray(nuhat[b]), sharding)
        print(f"rho={rho}: nu* = {nustar_per_nuhat[b]:.3g} nuhat", flush=True)
        for c, (na, nt, nz) in enumerate(resolutions):
            field = Field.from_desc(eq, rho, nt, nz)
            erhohat = _Estar(species, field, args.er, 1.0)
            t = time.perf_counter()
            out = scan(nu_dev, field, na, erhohat)
            D[b, c], res[b, c], ok[b, c] = (np.asarray(o) for o in out)
            wall[b, c] = time.perf_counter() - t
            bad = (~ok[b, c]).sum()
            print(
                f"rho={rho} res={tags[c]}: {wall[b, c]:.1f}s, "
                f"max residual {np.nanmax(res[b, c]):.1e}"
                + (f", {bad} of {nnu} NOT CONVERGED" if bad else ""),
                flush=True,
            )

    # the worst disagreement with the reference, per rho and resolution
    ratio = D / D[:, -1:, :]
    print("\nmax |D11 / D11_ref - 1| over the scan (and the nu* where it is)")
    for b, rho in enumerate(rhos):
        for c in range(len(resolutions) - 1):
            err = np.abs(ratio[b, c] - 1)
            k = int(np.nanargmax(err))
            print(
                f"  rho={rho:<4} {tags[c]:>12s}: {err[k]:.2e} at nu* {nustars[k]:.1e}"
            )

    if args.out:
        np.savez(
            args.out,
            eq_file=EQ_FILE,
            eq_index=EQ_INDEX,
            rho=np.array(rhos),
            resolutions=np.array(tags),
            nustar=nustars,
            nuhat=nuhat,
            D11=D,
            residual=res,
            converged=ok,
            wall=wall,
            nustar_per_nuhat=nustar_per_nuhat,
            er=args.er,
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
            for c, tag in enumerate(tags):
                col = "k" if c == len(tags) - 1 else colors[c % len(colors)]
                top.loglog(nustars, D[b, c], color=col, label=tag)
                bad = ~ok[b, c]
                top.loglog(nustars[bad], D[b, c][bad], "x", color=col, ms=7)
                if c < len(tags) - 1:
                    bot.semilogx(nustars, ratio[b, c], color=col)
            bot.axhline(1.0, color="k", lw=0.5)
            top.set_title(rf"$\rho={rho}$")
            top.set_box_aspect(1)
            bot.set_xlabel(r"$\nu^* = \nu R_0 / (\iota v)$")
        axs[0, 0].set_ylabel(r"$\hat{D}_{11}$")
        axs[1, 0].set_ylabel(r"$\hat{D}_{11} / \hat{D}_{11}^\mathrm{ref}$")
        axs[0, -1].legend(fontsize=7, title=r"$n_a, n_\theta, n_\zeta$")
        fig.suptitle(f"{EQ_FILE} [{EQ_INDEX}]", fontsize=10)
        fig.savefig(args.plot, dpi=300)
        print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()

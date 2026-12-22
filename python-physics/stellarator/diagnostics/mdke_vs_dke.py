"""The ion heat flux from the monoenergetic equation against the full
drift-kinetic one: what useMDKE gives up, by collisionality.

Constant-density physics, as useMDKE is for: ions only, Er = 0. Both fluxes
come from the functions MaNTA evaluates (dke_sol.yancc_moments and
dke_sol.mdke_moments), at a fixed temperature and fixed gradient scale lengths,
with the density set to give each nu* asked for -- so along a row only the
collisionality moves. nu* is yancc's, nu_D R0 / (v iota) at x = v/v_th = 1; the
heat flux is carried around x ~ 2, where it is some 10-20x lower.

--pas adds the check that mdke_moments is the full model less two terms, in
yancc's own units and signs. It rebuilds the drift-kinetic distribution from the
monoenergetic solutions and puts it through yancc's DKE operator with energy
scattering and the field-particle terms switched off, and through yancc's own
heat-flux moment: the residual is the solver tolerance and the heat flux is
mdke_moments'. No extra solve. Uniform pitch grids only, as every speed has to
share one.

Real drift-kinetic solves, but one surface at a time and forward only. Only
yancc, DESC and jax are used, not MaNTA.

    python mdke_vs_dke.py precise_QH --rho 0.5 --nustar 3e-3,1e-3,3e-4
    python mdke_vs_dke.py ../paper/eq_aux_itg_all_equilibria.h5 \\
        --resolutions 55g,7,33,33:83g,7,33,53

Resolutions are na,nx,ntheta,nzeta; "g" after na is the adaptive pitch grid
(pitch_grids.py). The equilibrium is rescaled to --a and --B, as the drivers
rescale an example; a family file loads its last, file.h5:0 its first.
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("eq", help="DESC .h5 (equilibrium or family), or an example name")
    p.add_argument("--rho", default="0.5")
    p.add_argument("--nustar", default="1e-2,3e-3,1e-3,3e-4")
    p.add_argument("--T", type=float, default=1e4, help="[eV], fixed")
    p.add_argument("--dlnt", type=float, default=-2.0, help="dlnT/drho")
    p.add_argument("--dlnn", type=float, default=-0.2, help="dlnn/drho")
    p.add_argument("--resolutions", default="55g,7,33,33")
    p.add_argument("--a", type=float, default=1.7, help="minor radius [m]")
    p.add_argument("--B", type=float, default=5.86, help="<B> [T]")
    p.add_argument("--pas", action="store_true", help="the consistency check")
    p.add_argument("--models", default="DKE,MDKE", help="DKE, MDKE or both")
    p.add_argument("--out", help=".npz to write the results to")
    args = p.parse_args()

    import jax

    jax.config.update("jax_enable_x64", True)
    import desc.compat
    import equinox as eqx
    import jax.numpy as jnp
    import numpy as np
    from yancc import Field
    from yancc._misc import dke_rhs
    from yancc._trajectories import DKE
    from yancc.solution import DKESolution
    from yancc.solve import DEFAULT_P1A, DEFAULT_P2A
    from yancc.species import LocalMaxwellian, Species, _nustar
    from yancc.velocity_grids import MaxwellSpeedGrid, UniformPitchAngleGrid
    from yancc_collisionality_scan import (
        adaptive_flags,
        load_equilibrium,
        parse_resolutions,
    )

    from dke_sol import mdke_moments, yancc_moments
    from pitch_grids import AdaptivePitchGrid

    eq = desc.compat.rescale(
        load_equilibrium(args.eq), L=("a", args.a), B=("<B>", args.B),
        scale_pressure=False, copy=True,
    )
    D_T = Species(2.5, 1)  # ion_species.DeuteriumTritium, as in the model

    def ions_at(n):
        return LocalMaxwellian(
            D_T, temperature=jnp.asarray(args.T), density=jnp.asarray(n),
            dTdrho=args.T * args.dlnt, dndrho=n * args.dlnn,
        )

    def density_for(nustar, field):
        # nu* is n times a Coulomb logarithm, so this settles at once
        n = 1e20
        for _ in range(20):
            n *= nustar / float(_nustar(ions_at(n), field, 1.0))
        return n

    @eqx.filter_jit
    def pas_check(ions, field, pitch, speed):
        """(residual, heat flux / mdke_moments'), see --pas."""
        shape = (1, speed.nx, pitch.nalpha, field.ntheta, field.nzeta)
        Er = jnp.array(0.0)
        _, heat, _, _, g = mdke_moments(
            [ions], Er, field, pitch, speed, False, jnp.zeros(shape)
        )
        m, q, x = ions.species.mass, ions.species.charge, speed.x
        v = x * ions.v_thermal
        A2 = args.dlnt
        A1 = args.dlnn - 1.5 * A2
        F = ions(v)
        f1 = (m * v / q * F * (A1 + x**2 * A2))[None, :, None, None, None] * g
        # speed, pitch, theta, zeta, pitch scattering, energy scattering, field
        # particle, identity
        weights = jnp.array([1.0, 1, 1, 1, 1, 0, 0, 0])
        A = DKE(
            field, pitch, speed, [ions], Er, p1=DEFAULT_P1A, p2=DEFAULT_P2A,
            operator_weights=weights,
        )
        rhs = dke_rhs(field, pitch, speed, [ions], Er)
        residual = jnp.linalg.norm(A.mv(f1.ravel()) - rhs) / jnp.linalg.norm(rhs)
        sol = DKESolution(
            0.0 * F[None, :, None, None, None], f1, rhs, field, pitch, speed,
            [ions], Er, 0.0 * Er, [],
        )
        return residual, sol.get("<heat_flux>")[0] / heat[0]

    models = {"DKE": yancc_moments, "MDKE": mdke_moments}
    models = {name: models[name] for name in args.models.split(",")}
    solvers = {
        name: eqx.filter_jit(
            lambda ions, field, pitch, speed, fn=fn: fn(
                [ions], jnp.array(0.0), field, pitch, speed, False
            )[1][0]
        )
        for name, fn in models.items()
    }

    rows = []
    adaptive = adaptive_flags(args.resolutions)
    if args.pas and any(adaptive):
        sys.exit("--pas needs uniform pitch grids (no g)")
    for (na, nx, nt, nz), g in zip(parse_resolutions(args.resolutions), adaptive):
        speed = MaxwellSpeedGrid(nx)
        pitch = AdaptivePitchGrid(na) if g else UniformPitchAngleGrid(na)
        print(f"\n{args.eq}: na={na}{'g' if g else ''} nx={nx} {nt}x{nz}")
        print(
            f"{'rho':>5} {'nu*':>8} {'n [m^-3]':>9}"
            + "".join(f" {'Q ' + m:>16} {'s':>6}" for m in models)
            + f" {'MDKE/DKE':>9}",
            flush=True,
        )
        for rho in map(float, args.rho.split(",")):
            field = Field.from_desc(eq, rho, nt, nz)
            for nustar in map(float, args.nustar.split(",")):
                n = density_for(nustar, field)
                Q = {}
                print(f"{rho:5.2f} {nustar:8.1e} {n:9.2e}", end="", flush=True)
                for name, solve in solvers.items():
                    t = time.perf_counter()
                    Q[name] = float(solve(ions_at(n), field, pitch, speed))
                    seconds = time.perf_counter() - t
                    print(f" {Q[name]:16.5e} {seconds:6.1f}", end="", flush=True)
                if {"MDKE", "DKE"} <= Q.keys():
                    print(f" {Q['MDKE'] / Q['DKE']:9.4f}", end="")
                if args.pas:
                    res, ratio = pas_check(ions_at(n), field, pitch, speed)
                    print(f"   pas: residual {res:.1e}, Q - 1 {ratio - 1:+.1e}", end="")
                print(flush=True)
                rows.append((na, nx, nt, nz, rho, nustar, n, *Q.values()))
    if args.out:
        np.savez(
            args.out, rows=np.array(rows),
            columns=np.array(["na", "nx", "nt", "nz", "rho", "nustar", "n", *models]),
        )
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

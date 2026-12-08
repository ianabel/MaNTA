"""Does a lower yancc resolution point the aux-power optimisation the right way?

At the start of a desc-optimize.py run -- the configuration's starting
equilibrium and its initial MaNTA solve (the target ramp from the initial
profile) -- this builds the objective desc-optimize.py optimises for
aux_power, under the same proximal projection and constraints that
`eq.optimize(..., x_scale="ess")` builds, and takes its scaled residual f and
Jacobian J at two yancc resolutions. It then compares the first step the
optimizer would take with each:

* the gradient g = J^T f in the optimizer's scaled variables (x_scale * g,
  what the trust region sees) -- the cosine between the two, and whether the
  low-resolution descent direction is a descent direction for the
  high-resolution objective at all (g_hi . g_lo > 0); for the MaNTA term
  alone, and for the whole objective;
* the Gauss-Newton step, -pinv(J_s) f;
* the parameters that dominate the MaNTA term's gradient, with their signs.

A resolution is na,nx,ntheta,nzeta. The low resolution runs the initial
solve (the target ramp); the high resolution restarts from the low one's
converged state with the initial (pseudo-transient) solver, as
desc-optimize.py --resolve does, and converges at its own resolution. So what
is compared is what each optimisation would see at its start, without paying
for the ramp twice. The low run's restart file
(stellarator_opt<out>_<low>_acc.restart.nc) must survive for the high run.

    python diagnostics/gradient_direction_check.py \\
        --low 45,7,17,17 --high 121,7,33,53

Results go to <out>_<na>_<nx>_<nt>_<nz>.npz (one per resolution, reused if
present unless --recompute), the MaNTA output beside them, and <out>.json.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402

import base_config  # noqa: E402

CONFIG = "eq_aux_low_col:0"
TOP = 10


def parse_res(text):
    na, nx, nt, nz = (int(v) for v in text.split(","))
    return na, nx, nt, nz


def jacobian_at(res, cfg, name, start=None):
    """(f, J, x_scale, G, ...) of the projected, scaled problem at `res`, from
    the configuration's initial condition, with MaNTA's files named `name`.
    start: a converged restart file to solve from instead of ramping."""
    from stellarator_multichannel import StellaratorTransport
    import jax
    import jax.numpy as jnp
    import desc
    import yancc
    from desc.objectives import (
        FixBoundaryR,
        FixBoundaryZ,
        FixCurrent,
        FixPressure,
        FixPsi,
        ForceBalance,
        ObjectiveFromUser,
        ObjectiveFunction,
        RotationalTransform,
        Volume,
    )
    from desc.optimize.optimizer import (
        _parse_x_scale,
        _project_x_scale,
        get_combined_constraint_objectives,
    )
    from desc.profiles import SplineProfile

    import aux_setup
    from config import field_norm_from_eq
    from itg_wrapper import (
        itg_at,
        itg_field_lines,
        itg_rho_at_nodes,
        make_itg_builder,
        with_itg,
    )
    from objective import ObjectiveFromUserWithParams, make_objective
    from yancc_wrapper import yancc_data

    na, nx, nt, nz = res
    cfg = {
        **cfg,
        "eq_name": name,
        "yancc": {**cfg["yancc"], "na": na, "nx": nx, "ntheta": nt, "nzeta": nz},
    }
    spec = base_config.objective_spec(cfg)
    rho_upper = cfg["grid"]["rho_upper"]
    nodes, points = aux_setup.grid(cfg)
    rho = jnp.array(points)
    st_config = aux_setup.stellarator_config(cfg)
    yancc_ntheta, yancc_nzeta, yancc_res = aux_setup.yancc_settings(cfg)

    # the starting equilibrium, as a fresh desc-optimize.py run builds it
    pressure_rho = jnp.concatenate([jnp.zeros(1), rho, jnp.ones(1)])
    pressure = SplineProfile(jnp.zeros_like(pressure_rho), pressure_rho)
    eqs, _ = aux_setup.starting_equilibrium(cfg, pressure, from_family=False)
    eq = aux_setup.optimiser_start(eqs[0], cfg, points)
    V0 = eqs[0].compute("V")["V"]
    normalization = {"n0": cfg["n0_norm"], **field_norm_from_eq(eqs[0])}

    def normalized(c):
        return {**c, "Normalization": normalization, "Objective": spec["manta"]}

    itg_builder = make_itg_builder(
        st_config,
        eq,
        rho_upper,
        rho=itg_rho_at_nodes(points),
        alpha=itg_field_lines(cfg["itg_field_lines"]),
        gate_width=cfg["itg_gate_width"],
    )

    # the initial condition, writing <name>_acc.restart.nc: the target ramp,
    # or one solve from `start` at this resolution
    yancc_wrapper = yancc_data.from_eq(
        rho, eq=eq, nt=yancc_ntheta, nz=yancc_nzeta, **yancc_res
    )

    def make_transport(c):
        return StellaratorTransport(
            normalized(c),
            yancc_wrapper=yancc_wrapper,
            itg=itg_at(itg_builder, eq.params_dict),
        )

    if start is None:
        st = aux_setup.ramp_solve(cfg, st_config, nodes, make_transport)
    else:
        print(f"restarting from {start}", flush=True)
        solver, _ = aux_setup.initial_solver_config(cfg, nodes)
        st = make_transport(
            {
                "Stellarator": st_config,
                "Solver": {**solver, "restart": True, "RestartFile": start},
            }
        )
        if not bool(st.run()):
            raise RuntimeError(f"MaNTA from {start} did not converge at {res}")
    G0 = float(np.ravel(st.G()[0])[0])
    print(f"initial aux power at {res}: G = {G0:.6e}", flush=True)

    config = normalized(
        {
            "Stellarator": st_config,
            "Solver": aux_setup.objective_solver_config(cfg, nodes),
        }
    )
    manta_objective = make_objective(
        config,
        yancc_res=yancc_res,
        normalization=normalization,
        failure_value=cfg["objective"]["failure_factor"] * G0,
    )
    G_seen = []

    def objective_from_user_fun(grid, data, params=None):
        # desc-optimize.py's, with the data keys written out (DESC reads them
        # from this function's source)
        yancc_dat = {
            "B_sup_t": data["B^theta"],
            "B_sup_z": data["B^zeta"],
            "B_sub_t": data["B_theta"],
            "B_sub_z": data["B_zeta"],
            "Bmag": data["|B|"],
            "dBdt": data["|B|_t"],
            "dBdz": data["|B|_z"],
            "sqrtg": data["sqrt(g)"],
        }
        yancc_dat = {k: grid.meshgrid_reshape(v, "rtz") for k, v in yancc_dat.items()}
        yancc_dat["Psi"] = grid.compress(
            data["Psi"] / grid.nodes[:, 0] ** 2, surface_label="rho"
        )
        yancc_dat["a_minor"] = jnp.full(grid.num_rho, data["a"])
        yancc_dat["R_major"] = jnp.full(grid.num_rho, data["R0"])
        yancc_dat["iota"] = grid.compress(data["iota"], surface_label="rho")
        yancc_dat["rho"] = grid.compress(grid.nodes[:, 0], surface_label="rho")
        V = grid.compress(data["V(r)"])
        Vp = grid.compress(data["V_r(r)"]) / V[-1]
        Vpp = grid.compress(data["V_rr(r)"]) / V[-1]
        fields = jax.vmap(lambda d: yancc.field.Field(**d, NFP=grid.NFP))(yancc_dat)
        g = manta_objective(with_itg((fields, Vp, Vpp), itg_builder, params), grid)[0]
        jax.debug.callback(lambda v: G_seen.append(float(np.ravel(v)[0])), g)
        # aux_power is minimised: the residual is G itself
        return jnp.ravel(g)

    grid = desc.grid.LinearGrid(
        rho=rho, theta=yancc_ntheta, zeta=yancc_nzeta, NFP=eq.NFP
    )
    ocfg = cfg["objective"]
    chunk = ocfg["jac_chunk_size"]
    iota_bounds = ocfg["iota_bounds"]
    terms = [
        ObjectiveFromUser(
            fun=lambda grid, data: grid.compress(data["mirror ratio"]),
            thing=eq,
            grid=grid,
            bounds=tuple(ocfg["mirror_ratio_bounds"]),
            weight=ocfg["mirror_ratio_weight"],
            name="mirror ratio",
            jac_chunk_size=chunk,
        ),
        Volume(eq=eq, target=V0, weight=ocfg["volume_weight"], jac_chunk_size=chunk),
    ]
    if iota_bounds is not None:
        terms.append(
            RotationalTransform(
                eq=eq,
                bounds=(
                    -np.inf if iota_bounds[0] is None else iota_bounds[0],
                    np.inf if iota_bounds[1] is None else iota_bounds[1],
                ),
                weight=ocfg["iota_weight"],
                grid=grid,
                jac_chunk_size=chunk,
            )
        )
    # last, as in the driver: the MaNTA term's rows are the trailing ones
    terms.append(
        ObjectiveFromUserWithParams(
            objective_from_user_fun,
            eq,
            target=0.0,
            weight=ocfg["weight"] / G0,
            grid=grid,
            deriv_mode="rev",
            name="MaNTA aux power",
        )
    )
    objective = ObjectiveFunction(terms, deriv_mode="blocked")
    objective.build(use_jit=False)

    k = cfg["desc"]["free_modes"]
    R_modes = np.vstack(
        (
            [0, 0, 0],
            eq.surface.R_basis.modes[
                np.max(np.abs(eq.surface.R_basis.modes), 1) > k, :
            ],
        )
    )
    Z_modes = eq.surface.Z_basis.modes[
        np.max(np.abs(eq.surface.Z_basis.modes), 1) > k, :
    ]
    constraints = [
        ForceBalance(eq=eq),
        FixCurrent(eq=eq),
        FixBoundaryR(eq=eq, modes=R_modes),
        FixBoundaryZ(eq=eq, modes=Z_modes),
        FixPsi(eq=eq),
        FixPressure(eq=eq),
    ]
    # what Optimizer.optimize builds for a proximal optimizer
    optimizer = cfg["desc"]["optimizer"]
    options = {}
    x_scale = _parse_x_scale("ess", [eq], options)
    proj, _ = get_combined_constraint_objectives(
        eq,
        constraints,
        objective,
        [eq],
        optimizer,
        optimizer.removeprefix("proximal-"),
        1,
        options,
    )
    x0 = proj.x(eq)
    x_scale = _project_x_scale(jnp.concatenate(x_scale), proj)
    f = np.asarray(proj.compute_scaled_error(x0, proj.constants))
    J = np.asarray(proj.jac_scaled_error(x0, proj.constants))
    return dict(
        f=f,
        J=J,
        x_scale=np.asarray(x_scale),
        G0=np.array(G0),
        G=np.array(G_seen[-1:]),
        manta_rows=np.array(terms[-1].dim_f),
        x0=np.asarray(x0),
    )


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else float("nan")


def compare(lo, hi):
    out = {}
    Js_lo, Js_hi = lo["J"] * lo["x_scale"], hi["J"] * hi["x_scale"]
    n = int(lo["manta_rows"])
    for part, rows in (("manta_term", slice(-n, None)), ("full", slice(None))):
        g_lo = Js_lo[rows].T @ lo["f"][rows]
        g_hi = Js_hi[rows].T @ hi["f"][rows]
        out[f"gradient_{part}"] = {
            "cosine": cosine(g_lo, g_hi),
            "low_is_descent_for_high": bool(g_lo @ g_hi > 0),
            "norm_ratio_low_over_high": float(
                np.linalg.norm(g_lo) / np.linalg.norm(g_hi)
            ),
        }
        if part == "manta_term":
            order = np.argsort(-np.abs(g_hi))[:TOP]
            out["top_parameters"] = [
                {"index": int(i), "high": float(g_hi[i]), "low": float(g_lo[i])}
                for i in order
            ]
            w = np.abs(g_hi)
            out["sign_agreement_weighted_by_high"] = float(
                w[np.sign(g_hi) == np.sign(g_lo)].sum() / w.sum()
            )
    dx_lo = -np.linalg.pinv(Js_lo) @ lo["f"]
    dx_hi = -np.linalg.pinv(Js_hi) @ hi["f"]
    gh = Js_hi.T @ hi["f"]
    out["gauss_newton_step"] = {
        "cosine": cosine(dx_lo, dx_hi),
        "high_objective_change_along_low_step": float(gh @ dx_lo),
        "high_objective_change_along_high_step": float(gh @ dx_hi),
    }
    out["G0"] = {"low": float(lo["G0"]), "high": float(hi["G0"])}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--low",
        type=parse_res,
        default=(45, 7, 17, 17),
        help="na,nx,ntheta,nzeta (default 45,7,17,17)",
    )
    p.add_argument(
        "--high",
        type=parse_res,
        default=(81, 7, 33, 53),
        help="na,nx,ntheta,nzeta (default 121,7,33,53)",
    )
    p.add_argument("--out", default="graddir")
    p.add_argument("--recompute", action="store_true")
    args = p.parse_args()

    base_config.use_configs(base_config.DEFAULT_CONFIGS)
    cfg = base_config.get_config(CONFIG)
    if cfg["objective"]["function"] != "aux_power":
        sys.exit(f"{CONFIG} optimises {cfg['objective']['function']}, not aux_power")
    # sets TEST_STELLARATOR if the config asks; before stellarator_multichannel
    base_config.apply_test_flux(cfg)
    # next, before anything imports desc or yancc (aux_setup does): on several
    # nodes it calls jax.distributed.initialize(), which must come before any
    # JAX backend starts
    import stellarator_multichannel  # noqa: F401

    import aux_setup

    results = {}
    low_name = f"{args.out}_{'_'.join(map(str, args.low))}"
    for label, res in (("low", args.low), ("high", args.high)):
        name = f"{args.out}_{'_'.join(map(str, res))}"
        path = name + ".npz"
        if os.path.isfile(path) and not args.recompute:
            print(f"{label} {res}: reusing {path}", flush=True)
            results[label] = dict(np.load(path))
            continue
        start = None
        if label == "high":
            # the low run's converged state, not another ramp
            start = os.path.abspath(
                aux_setup.outputs({**cfg, "eq_name": low_name})["acc_restart"]
            )
            if not os.path.isfile(start):
                sys.exit(
                    f"no {start} to restart the high resolution from: rerun "
                    "the low resolution with --recompute"
                )
        print(f"{label} {res}: solve and gradient", flush=True)
        results[label] = jacobian_at(res, cfg, name, start=start)
        np.savez(path, **results[label])

    lo, hi = results["low"], results["high"]
    if not (
        np.allclose(lo["x0"], hi["x0"]) and np.allclose(lo["x_scale"], hi["x_scale"])
    ):
        sys.exit("x0 or x_scale differs between the resolutions: not the same point")

    cmp = compare(lo, hi)
    print(f"\n{CONFIG}, aux power, {lo['J'].shape[1]} free parameters")
    print(f"  initial G: low {cmp['G0']['low']:.6e}  high {cmp['G0']['high']:.6e}")
    for part in ("manta_term", "full"):
        g = cmp[f"gradient_{part}"]
        print(
            f"  gradient ({part:10s}): cos = {g['cosine']:+.4f}  "
            f"low's descent is descent for high: {g['low_is_descent_for_high']}  "
            f"|g_lo|/|g_hi| = {g['norm_ratio_low_over_high']:.3f}"
        )
    gn = cmp["gauss_newton_step"]
    print(
        f"  Gauss-Newton step:       cos = {gn['cosine']:+.4f}  d(0.5|f_hi|^2) along "
        f"low's step {gn['high_objective_change_along_low_step']:+.3e}, along "
        f"high's {gn['high_objective_change_along_high_step']:+.3e}"
    )
    print(
        f"  sign agreement, weighted by |g_hi|: {cmp['sign_agreement_weighted_by_high']:.1%}"
    )
    print("  largest high-resolution MaNTA-gradient components:")
    for t in cmp["top_parameters"]:
        flag = "" if np.sign(t["high"]) == np.sign(t["low"]) else "   <-- sign differs"
        print(
            f"    [{t['index']:4d}]  high {t['high']:+.3e}  low {t['low']:+.3e}{flag}"
        )

    with open(args.out + ".json", "w") as fh:
        json.dump(
            {"config": CONFIG, "low": list(args.low), "high": list(args.high), **cmp},
            fh,
            indent=1,
        )
    print(f"\nwrote {args.out}.json")


if __name__ == "__main__":
    main()

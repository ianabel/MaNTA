"""What desc-optimize.py and desc-fixed-point.py both build from a
resolved configuration (base_config.get_config): the output names, MaNTA's
grid and solver settings, the physics dict, yancc's resolution, the starting
equilibrium and the target-ramped first MaNTA solve. base_config.py says what
each key means."""

import os

import numpy as np
import desc
from desc.equilibrium import Equilibrium, EquilibriaFamily
from desc.geometry import FourierRZToroidalSurface

from base_config import objective_spec


def outputs(cfg):
    """The run's files, all named after eq_name."""
    eq_name = cfg["eq_name"]
    fname = "stellarator_opt" + eq_name
    return {
        "eq_name": eq_name,
        "fname": fname,
        # the accepted MaNTA state every objective evaluation restarts from
        "acc_restart": fname + "_acc.restart.nc",
        # the MaNTA term's residual per iteration; for aux_power the name
        # the runs before objective.function wrote
        "history_file": f"{eq_name}_{cfg['objective']['function']}_history.npy",
        "family_file": eq_name + "_all_equilibria.h5",
    }


def grid(cfg):
    """MaNTA's cell boundaries and its physics nodes."""
    g = cfg["grid"]
    rho_upper = g["rho_upper"]
    if g["nodes"] is not None:
        nodes = np.asarray(g["nodes"], dtype=float)
    else:
        nodes = np.concatenate(
            ([0.0], np.linspace(0.05, 0.99 * rho_upper, g["npoints"] - 1), [rho_upper])
        )
    # here, not at the top: the analysis scripts that read run_files may run
    # where the MaNTA module is not built
    import manta as MaNTA

    points = MaNTA.getNodes(nodes, g["degree"])
    return nodes, points


def stellarator_config(cfg):
    """The StellaratorConfig dict: the stellarator section with the operating
    point filled in. The initial profile, whose content the scalars hold
    fixed, comes from the targets and the fractions in initial_profile; with
    the density fixed, its profile is the config's own n0 and EdgeDensity."""
    T_t = cfg["target_temperature"]
    ip = cfg["initial_profile"]
    st = cfg["stellarator"]
    if cfg["evolve_density"]:
        n_t = cfg["target_density"]
        density = {
            "n0": ip["density"] * n_t,
            "EdgeDensity": ip["edge_density"] * n_t,
            "nTarget": n_t,
        }
    else:
        density = {
            "n0": st["n0"],
            "EdgeDensity": st["EdgeDensity"],
            "nTarget": st["n0"],
        }
    return {
        **st,
        **density,
        "T0": ip["temperature"] * T_t,
        "EdgeTemperature": ip["edge_temperature"] * T_t,
        "TTarget": T_t,
        "evolveDensity": cfg["evolve_density"],
        "SourceScalars": objective_spec(cfg)["source_scalars"],
        "HeatingChannel": cfg["heating_channel"],
        "useITGProxy": cfg["use_itg"],
        "MDKECoarseN": cfg["yancc"]["coarse_N"],
    }


def _grid_settings(cfg, nodes):
    g = cfg["grid"]
    return {
        "PolynomialDegree": g["degree"],
        "GridPoints": nodes,
        "GridSize": len(nodes) - 1,
        "tau": g["tau"],
        "LowerBoundary": 0.0,
        "UpperBoundary": g["rho_upper"],
        "RelativeTolerance": g["rtol"],
    }


def initial_solver_config(cfg, nodes):
    """MaNTA's solver for a solve from the initial profile (the target ramp),
    and the SteadyStateSolver of the ramp's later rungs (None: the same)."""
    manta_initial = dict(cfg["manta_initial"])
    ramp_solver = manta_initial.pop("rampSteadyStateSolver", None)
    solver = {
        **manta_initial,
        "OutputFilename": outputs(cfg)["fname"] + "_acc",
        **_grid_settings(cfg, nodes),
        "AbsoluteTolerance": cfg["grid"]["atol"],
        "restart": False,
    }
    return solver, ramp_solver


def objective_solver_config(cfg, nodes):
    """MaNTA's solver inside the objective, restarting from the accepted
    state."""
    out = outputs(cfg)
    return {
        **cfg["manta"],
        "OutputFilename": out["fname"],
        # every primal restarts from the last accepted state (make_objective)
        "RestartFile": out["acc_restart"],
        **_grid_settings(cfg, nodes),
        "NewtonJacobianReuse": 4,
        "AbsoluteTolerance": [cfg["grid"]["atol"]],
        "restart": True,
    }


def yancc_settings(cfg):
    """(ntheta, nzeta, the rest of yancc's resolution as keywords)."""
    y = dict(cfg["yancc"])
    # a solver setting, not a grid: the StellaratorConfig carries it
    y.pop("coarse_N", None)
    return y.pop("ntheta"), y.pop("nzeta"), y


def rotating_ellipse(aspect_ratio, elongation, axis_excursion, NFP):
    """An ellipse making half a turn per field period on a helical axis, at
    unit major radius; axis_excursion > 0 winds the axis with the ellipse.

    from_shape_parameters cannot make it: it refuses twist = 1/2, and with
    twist = 1 its poloidal angle turns with the ellipse, which adds a multiple
    of NFP to iota."""
    p = np.sqrt(elongation) / aspect_ratio  # semi-axes; sqrt(p q) = 1 / A
    q = 1 / (np.sqrt(elongation) * aspect_ratio)
    c, d = (p + q) / 2, (p - q) / 2
    return FourierRZToroidalSurface(
        R_lmn=[1, c, d, d, axis_excursion],
        Z_lmn=[-c, d, -d, -axis_excursion],
        modes_R=[[0, 0], [1, 0], [1, 1], [-1, -1], [0, 1]],
        modes_Z=[[-1, 0], [-1, 1], [1, -1], [0, -1]],
        NFP=NFP,
    )


SURFACE_MODELS = {
    "rotating_ellipse": rotating_ellipse,
    "fourier": FourierRZToroidalSurface,
    "qp": FourierRZToroidalSurface.from_qp_model,
}


def default_equilibrium(cfg, pressure):
    """The equilibrium on cfg["surface"], rescaled and solved."""
    s = cfg["surface"]
    surf = SURFACE_MODELS[s["model"]](**s[s["model"]])
    eq = Equilibrium(M=s["M"], N=s["N"], Psi=s["Psi"], surface=surf, pressure=pressure)
    eq = desc.compat.rescale(
        eq,
        L=("a", s["a"]),
        B=("<B>", s["B"]),
        scale_pressure=False,
        copy=True,
        verbose=1,
    )
    return eq.solve(x_scale="ess")[0]


def starting_equilibrium(cfg, pressure, from_family):
    """(family, equilibrium to start from): the last of eq_name's family when
    from_family (an append), else eq_in's equilibrium eq_in_index (its last
    by default), else the default surface's."""
    if from_family:
        eqs = desc.io.load(outputs(cfg)["family_file"])
        return eqs, eqs[-1].copy()
    if cfg["eq_in"] is not None:
        if cfg["eq_in"] in desc.examples.listall():
            print(f'Starting from example equilibrium "{cfg["eq_in"]}"')
            s = cfg["surface"]
            loaded = desc.examples.get(cfg["eq_in"])
            loaded = desc.compat.rescale(
                loaded,
                L=("a", s["a"]),
                B=("<B>", s["B"]),
                scale_pressure=False,
                copy=True,
                verbose=1,
            )
            change_desc_resolution(loaded, cfg)
            loaded = loaded.solve(x_scale="ess")[0]

        else:
            loaded = desc.io.load(cfg["eq_in"])

        if hasattr(loaded, "__len__"):
            # a family, or a file of several (random_equilibria.h5)
            loaded = loaded[cfg["eq_in_index"]]
        eqs = EquilibriaFamily(loaded.copy())
        return eqs, eqs[-1].copy()
    eq = default_equilibrium(cfg, pressure)
    # a copy to work on, as above: eq.optimize works in place, and the
    # family's first must stay the start (the normalization is read from it)
    return EquilibriaFamily(eq), eq.copy()


def change_desc_resolution(eq, cfg):
    """L = M = N = desc.resolution, grids twice that; nothing when None."""
    r = cfg["desc"]["resolution"]
    if r is not None:
        eq.change_resolution(L=r, M=r, N=r, L_grid=2 * r, M_grid=2 * r, N_grid=2 * r)


def optimiser_start(eq0, cfg, points):
    """The equilibrium a fresh desc-optimize.py run starts its MaNTA solves
    from, rebuilt from the family's first member: the zero pressure on the
    physics nodes, desc.resolution, the free current under bootstrap
    consistency, the tight solve when either applies, and the volume stage. The saved
    family's first member is the equilibrium before all of that (loosely
    solved, at the surface's own resolution), so analysing it directly gives
    a geometry the optimiser never saw. Mirrors desc-optimize.py's
    non-append branch."""
    import jax.numpy as jnp
    from desc.profiles import SplineProfile

    eq = eq0.copy()
    rho = jnp.concatenate([jnp.zeros(1), jnp.asarray(points), jnp.ones(1)])
    eq.pressure = SplineProfile(jnp.zeros_like(rho), rho)
    change_desc_resolution(eq, cfg)
    bootstrap = cfg["bootstrap_consistency"]["enabled"]
    if bootstrap:
        from consistency import free_current

        eq.current = free_current(eq)
    if cfg["desc"]["resolution"] is not None or bootstrap:
        solve_tight(eq, cfg)
    # nothing to do unless desc.resolution truncated eq0's boundary
    return volume_stage(eq, eq0.compute("V")["V"], cfg)[0]


def solve_tight(eq, cfg):
    """An equilibrium solve to desc.tight_solve, with room for 500 steps."""
    eq.solve(
        objective="force",
        optimizer="lsq-exact",
        verbose=1,
        **{**cfg["desc"]["tight_solve"], "maxiter": 500},
    )


def fixed_boundary_modes(eq, free_modes):
    """(R modes, Z modes) of the boundary held fixed: the major radius, and
    every mode with max(|m|, |n|) above free_modes."""
    R, Z = eq.surface.R_basis.modes, eq.surface.Z_basis.modes
    return (
        np.vstack(([0, 0, 0], R[np.max(np.abs(R), 1) > free_modes, :])),
        Z[np.max(np.abs(Z), 1) > free_modes, :],
    )


def volume_stage(eq, V0, cfg):
    """(equilibrium, moved): eq with its volume brought to within
    desc.volume_stage.tol of V0 by an optimisation of the volume alone, in the
    optimisation's own free boundary modes and at eq's profiles and flux. The
    volume is one number, so the least-squares step is the smallest change of
    the (scaled) boundary that does it. eq itself, and False, when the stage is
    off or the volume is there already."""
    from desc.objectives import (
        FixBoundaryR,
        FixBoundaryZ,
        FixCurrent,
        FixPressure,
        FixPsi,
        ForceBalance,
        ObjectiveFunction,
        Volume,
    )

    vs, d = cfg["desc"]["volume_stage"], cfg["desc"]
    if not vs["enabled"]:
        return eq, False

    def error(e):
        return float(e.compute("V")["V"]) / float(V0) - 1

    before = error(eq)
    if abs(before) <= vs["tol"]:
        print(f"volume stage: V / V0 - 1 = {before:.2e}, nothing to do")
        return eq, False
    R_modes, Z_modes = fixed_boundary_modes(eq, d["free_modes"])
    new, _ = eq.optimize(
        objective=ObjectiveFunction(Volume(eq=eq, target=V0)),
        constraints=[
            ForceBalance(eq=eq),
            FixCurrent(eq=eq),
            FixPressure(eq=eq),
            FixPsi(eq=eq),
            FixBoundaryR(eq=eq, modes=R_modes),
            FixBoundaryZ(eq=eq, modes=Z_modes),
        ],
        optimizer="proximal-lsq-exact",
        x_scale="ess",
        maxiter=vs["max_it"],
        # the volume is all there is to converge, and it is checked below
        ftol=0,
        xtol=0,
        gtol=1e-8,
        options={"solve_options": d["tight_solve"]},
        verbose=1,
        copy=True,
    )
    after = error(new)
    print(f"volume stage: V / V0 - 1 = {before:.2e} -> {after:.2e}")
    if not abs(after) <= vs["tol"]:
        raise RuntimeError(
            f"volume stage: V / V0 - 1 = {after:.2e} is not within "
            f"{vs['tol']:g} after {vs['max_it']} iterations"
        )
    return new, True


def effective_ripple(eq, rho):
    """eps_eff on the surfaces `rho` (> 0), for a plot. The bounce integrals'
    settings are desc-optimize.py's EffectiveRipple objective's; on the
    eq_aux_itg_test optimum they are within 2% of twice the resolution."""
    from desc.grid import LinearGrid
    from desc.integrals import Bounce2D

    rho = np.asarray(rho, dtype=float)
    grid = LinearGrid(rho=rho, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=False)
    data = eq.compute(
        "effective ripple",
        grid,
        angle=Bounce2D.angle(eq, X=16, Y=32, rho=rho),
        field_period_transits=20,
        num_well=60,
        num_quad=32,
        num_pitch=31,
        surf_batch_size=1,
    )
    return np.asarray(grid.compress(data["effective ripple"]))


def ramp_solve(cfg, st_config, nodes, make_transport, start=None):
    """The first MaNTA solve, from the initial profile, writing the accepted
    restart. Returns the transport object of the last rung.

    The source heights are algebraic scalars the pseudo-transient damping
    never reaches: every step must reach the targets in full, so from an
    initial profile far below them the heights jump by about (content gap) /
    dt and the solve stalls (under the test flux: n0 = T0 = 3 against 30 and
    15 failed from a first step of 1e-3, 0.1, 10 and Newton alike). Ramp the
    targets instead, geometrically from the initial profile's own n0, T0 --
    where the constraints hold at the start -- to nTarget, TTarget, each rung
    restarting from the last. The last rung writes the _acc restart.

    start: {"nTarget", "TTarget", "restart"} to ramp instead from a solved
    state (a later stage's new targets, from the accepted restart): the
    ramp begins at those targets and every rung restarts.

    make_transport(config) -> StellaratorTransport, given the {"Stellarator",
    "Solver"} dict, so the caller adds the normalisation and the geometry."""
    # without source scalars there are no targets to ramp: one solve
    steps = cfg["target_ramp_steps"] if has_source_scalars(st_config) else 1
    fname = outputs(cfg)["fname"]
    solver0, ramp_solver = initial_solver_config(cfg, nodes)
    c = st_config
    n_from, T_from = (
        (c["n0"], c["T0"]) if start is None else (start["nTarget"], start["TTarget"])
    )
    previous_restart = None
    if start is not None:
        # the last rung rewrites the _acc restart: start from a copy of it
        import shutil

        previous_restart = fname + "_ramp0.restart.nc"
        shutil.copy(start["restart"], previous_restart)
    st = None
    for k in range(1, steps + 1):
        f = k / steps
        rung = {
            **c,
            "nTarget": n_from * (c["nTarget"] / n_from) ** f,
            "TTarget": T_from * (c["TTarget"] / T_from) ** f,
        }
        out = fname + ("_acc" if k == steps else f"_ramp{k}")
        solver = {**solver0, "OutputFilename": out}
        if previous_restart is not None:
            # each rung restarts from the last; rampSteadyStateSolver, if
            # set, is how the later rungs reach their steady state
            solver.update(restart=True, RestartFile=previous_restart)
            if ramp_solver is not None:
                solver["SteadyStateSolver"] = ramp_solver
        print(
            f"target ramp {k}/{steps}: "
            f"nTarget = {rung['nTarget']:.4g}, TTarget = {rung['TTarget']:.4g}"
        )
        st = make_transport({"Stellarator": rung, "Solver": solver})
        if not bool(st.run()):
            raise RuntimeError(
                f"the MaNTA solve did not converge on target ramp rung {k}/{steps}"
            )
        previous_restart = out + ".restart.nc"
    return st


def stage_targets_changed(prev_cfg, cfg):
    """(previous nTarget, TTarget) when stage cfg changes the source scalars'
    targets from prev_cfg's, else None. Raises on a change the accepted
    restart cannot carry."""
    for key in ("n0_norm", "evolve_density"):
        if prev_cfg.get(key) != cfg.get(key):
            raise ValueError(
                f"stage changes {key} ({prev_cfg.get(key)!r} -> {cfg.get(key)!r}): "
                "the accepted restart cannot carry that; start a new run"
            )
    a, b = stellarator_config(prev_cfg), stellarator_config(cfg)
    if not has_source_scalars(b):
        return None
    if not has_source_scalars(a):
        raise ValueError("stage switches source scalars on; start a new run")
    if np.isclose(a["nTarget"], b["nTarget"]) and np.isclose(
        a["TTarget"], b["TTarget"]
    ):
        return None
    return a["nTarget"], a["TTarget"]


def has_source_scalars(st_config):
    return bool(st_config["SourceScalars"])


def accepted_state_exists(cfg):
    return os.path.exists(outputs(cfg)["acc_restart"])


def run_files(cfg, run_dir="."):
    """What a finished run left in run_dir (where it ran), for the analysis
    scripts: the equilibrium family, whose last member is where the
    optimisation ended; MaNTA's output at the last accepted point, which is
    that equilibrium's; and, with the density fixed, its profile -- the
    stellarator config keys StellaratorState.initial_profile reads, which
    MaNTA's output does not carry. None for an evolving density, which the
    output does carry."""
    out = outputs(cfg)
    density = None
    if not cfg["evolve_density"]:
        st = stellarator_config(cfg)
        density = {k: st[k] for k in ("EdgeDensity", "n0", "alpha")}
    return {
        "equilibrium": os.path.join(run_dir, out["family_file"]),
        "manta": os.path.join(run_dir, out["fname"] + "_acc.nc"),
        "density": density,
    }

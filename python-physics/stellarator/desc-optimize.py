"""Optimise a stellarator boundary for a MaNTA objective with DESC.

The objective is the configuration's objective.function, one of
objective_configs.py's: by default aux_power, the auxiliary heating needed to
hold a target plasma; or the stored energy, fusion power or triple product at
fixed sources, or the ITG heat flux. Beside it, DESC keeps the mirror ratio
in bounds and the volume at the start's, and optionally makes its pressure
and current consistent with MaNTA's (pressure_consistency,
bootstrap_consistency). An append first brings the volume, which drifts over a
run, back to the start's (desc.volume_stage).

aux_power fixes the plasma and minimises the sources: MaNTA runs with
SourceScalars, so the heating height -- and, with evolveDensity, the particle
source height -- are unknowns of the steady solve, pinned by holding the
heated channel's energy content (and the particle content) at that of a
profile whose axis values are target_temperature and target_density. That is
maximising tau_E = W / P_aux at a fixed W: an optimisation at a chosen,
reactor-like operating point rather than wherever the sources happen to put
the plasma. The others fix the sources (the stellarator section's) and let
the plasma go where they put it.

What to know before running it:

* with source scalars the constraints pin the *content* of the target
  profile, not its axis values (V'(0) = 0, so those cannot be constrained);
  the converged profiles take whatever shape transport gives them;
* source scalars allow a steady solve only: they refuse time marching,
  adaptiveGrid, Superconvergent, and SteadyStateTest = "Residual" under
  PseudoTransient (the NewtonStep default is what converges);
* DESC minimises a residual r -- G, or 1 / G for an objective maximised --
  scaled by its value at the start, r0. A failed MaNTA solve has to read as a
  large r: failure_factor * r0, whichever the sense.

Checked under TEST_STELLARATOR for aux_power: the steady solve converges with
the scalars in as many steps as without, and the gradient -- through the
bordered adjoint, the ITG columns and the proximal projection -- agrees with
central differences (diagnostics/fd_check_objective.py and fd_check_itg.py,
--source-scalars).

The runs are named entries of a configs file -- paper/configs.py unless
--configs names another -- over the defaults in base_config.py:

    python desc-optimize.py eq_aux_high_col
    python desc-optimize.py eq_aux_high_col --append
    python desc-optimize.py eq_aux_high_col --test-flux
    python desc-optimize.py --list
    python desc-optimize.py eq_aux_high_col --show
    python desc-optimize.py <staged name> 1   # stage 1 of a list
    python desc-optimize.py <name> --configs other/configs.py

Outputs go to the working directory. The resolved configuration is written to
<eq_name>_config.json (a stage's to <eq_name>_stage<k>_config.json) beside
the run's other outputs.
"""

import json
import os
import sys

import base_config

# --- which configuration ---------------------------------------------------
args, cfg, run_label = base_config.cli(
    "Optimise a stellarator boundary for a MaNTA objective with DESC.",
    append_flag=True,
)
spec = base_config.objective_spec(cfg)
maximise = spec["sense"] == "max"
label = spec["label"]

from stellarator_multichannel import StellaratorTransport
from objective import (
    make_objective,
    ObjectiveFromUserWithParams,
    ObjectiveHistory,
    PrimalCache,
    extend_history,
    plot_history,
)
from itg_wrapper import (
    itg_at,
    itg_field_lines,
    itg_rho_at_nodes,
    make_itg_builder,
    with_itg,
)
from config import field_norm_from_eq
from consistency import (
    JdotB_at,
    current_from_JdotB,
    fit_even_pressure,
    free_current,
)
import aux_setup
from yancc_wrapper import yancc_data
import matplotlib.pyplot as plt

# appended, so that nothing in paper/ shadows a module here
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper"))
import paper_style
from desc.profiles import PowerSeriesProfile, SplineProfile
from desc.plotting import plot_boozer_surface, plot_boundaries, plot_qs_error, plot_1d
from desc.plotting import plot_comparison
from desc.objectives import (
    FixBoundaryR,
    FixBoundaryZ,
    FixCurrent,
    FixPressure,
    FixPsi,
    ForceBalance,
    LinearObjectiveFromUser,
    ObjectiveFunction,
    ObjectiveFromUser,
    EffectiveRipple,
    RotationalTransform,
    Volume,
)
import desc
from desc.grid import Grid, LinearGrid
from desc.geometry import FourierRZToroidalSurface
from desc.equilibrium import Equilibrium, EquilibriaFamily
import yancc
import jax.numpy as jnp
import numpy as np
import jax
import manta as MaNTA

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

# --- the configuration, unpacked -------------------------------------------
out_names = aux_setup.outputs(cfg)
eq_name = out_names["eq_name"]
fname = out_names["fname"]
acc_restart = out_names["acc_restart"]
history_file = out_names["history_file"]
# the targets the accepted state was solved at
targets_file = fname + "_acc_targets.json"
ramped = False
append = cfg["append"]

pc = cfg["pressure_consistency"]
pressure_consistency = pc["enabled"]
pressure_weight = pc["weight"]
pressure_error_metric = pc["error_metric"]
beta_error_tol = pc["beta_error_tol"]

bc = cfg["bootstrap_consistency"]
bootstrap_consistency = bc["enabled"]
bootstrap_weight = bc["weight"]
consistency = pressure_consistency or bootstrap_consistency
# MaNTA's nodes outside bootstrap_consistency.rho_min: the only ones the
# current is fitted to and compared at

desc_cfg = cfg["desc"]
free_modes = desc_cfg["free_modes"]
optimizer = desc_cfg["optimizer"]
max_it = desc_cfg["max_it"]

# the MaNTA solve before optimising: always on a fresh start, and on an
# append when there is no accepted state to restart from yet
initial_run = not append or not aux_setup.accepted_state_exists(cfg)

rho_upper = cfg["grid"]["rho_upper"]
nodes, points = aux_setup.grid(cfg)
points_np = np.asarray(points)
# MaNTA's nodes outside bootstrap_consistency.rho_min: the only ones the
# current is fitted to and compared at
# and, with exclude_edge_cell, inside MaNTA's last cell
jb_rho_max = nodes[-2] if bc["exclude_edge_cell"] else np.inf
jb_keep = (points_np >= bc["rho_min"]) & (points_np <= jb_rho_max)

jb_keep = points_np >= bc["rho_min"]
consistency = pressure_consistency or bootstrap_consistency
st_config = aux_setup.stellarator_config(cfg)
initial_solver_config, _ = aux_setup.initial_solver_config(cfg, nodes)

yancc_ntheta, yancc_nzeta, yancc_res = aux_setup.yancc_settings(cfg)
yancc_rho = jnp.array(points)

pressure_rho = jnp.concatenate([jnp.zeros(1), yancc_rho, jnp.ones(1)])
desc_pressure = SplineProfile(jnp.zeros_like(pressure_rho), pressure_rho)

# --- the starting equilibrium --------------------------------------------
eqs, eq = aux_setup.starting_equilibrium(cfg, desc_pressure, from_family=append)

# appending onto a consistency run continues its profiles: replacing them
# would throw away what the run reached
continue_pressure = (
    append and pressure_consistency and isinstance(eq.pressure, PowerSeriesProfile)
)
continue_current = (
    append
    and bootstrap_consistency
    and isinstance(eq.current, PowerSeriesProfile)
    and bool(np.any(np.asarray(eq.c_l) != 0))
)
if not continue_pressure:
    eq.pressure = desc_pressure
aux_setup.change_desc_resolution(eq, cfg)
if bootstrap_consistency and not continue_current:
    eq.current = free_current(eq)
if desc_cfg["resolution"] is not None or bootstrap_consistency:
    aux_setup.solve_tight(eq, cfg)
V0 = eqs[0].compute("V")["V"]
# before eq_init, so every solve below is on the volume the run is held to. On
# an append the accepted MaNTA state is left as it was, converged on the volume
# before: the objective restarts from it, or --resolve brings it over
eq, _ = aux_setup.volume_stage(eq, V0, cfg)
eq_init = eq.copy()

yancc_wrapper = yancc_data.from_eq(
    yancc_rho, eq=eq_init, nt=yancc_ntheta, nz=yancc_nzeta, **yancc_res
)

# fixed from here on: every run below, and the objective, use these numbers
normalization = {"n0": cfg["n0_norm"], **field_norm_from_eq(eqs[0])}
print(f"Normalization from the first equilibrium: {normalization}")


def normalized(config):
    return {**config, "Normalization": normalization, "Objective": spec["manta"]}


# the field lines the ITG flux averages over
itg_alpha = itg_field_lines(cfg["itg_field_lines"])
itg_builder = make_itg_builder(
    st_config,
    eq_init,
    rho_upper,
    rho=itg_rho_at_nodes(points),
    alpha=itg_alpha,
    gate_width=cfg["itg_gate_width"],
)

# what this run was, beside its outputs
if jax.process_index() == 0:
    stage_tag = "" if args.index is None else f"_stage{args.index}"
    with open(eq_name + stage_tag + "_config.json", "w") as f:
        json.dump({"name": run_label, **cfg}, f, indent=2)

# --- the initial MaNTA solve, and the objective's scale -------------------
if initial_run:
    st = aux_setup.ramp_solve(
        cfg,
        st_config,
        nodes,
        lambda c: StellaratorTransport(
            normalized(c),
            yancc_wrapper=yancc_wrapper,
            itg=itg_at(itg_builder, eq_init.params_dict),
        ),
    )
    G0 = float(np.ravel(st.G()[0])[0])
    r0 = 1.0 / G0 if maximise else G0
    # _acc.nc is rewritten at every accepted point; keep the initial solve's
    # (its source heights, for paper/sources_table.py). Not on an append whose
    # accepted state is missing: that solve is on an optimised equilibrium, and
    # the history still starts at the first run's
    if jax.process_index() == 0 and not (append and os.path.exists(history_file)):
        import shutil

        shutil.copy(out_names["fname"] + "_acc.nc", out_names["fname"] + "_initial.nc")
elif os.path.exists(history_file):
    # the history holds the residual, so r0 continues from its last value
    r0 = float(np.load(history_file)[-1])
    G0 = 1.0 / r0 if maximise else r0
    # a later stage with new targets: ramp to them from the accepted state,
    # whose targets are the sidecar's (written after every ramp) or, for a
    # run older than it, the previous stage's
    if os.path.exists(targets_file):
        with open(targets_file) as f:
            t = json.load(f)
        old = None
        if not (
            np.isclose(t["nTarget"], st_config["nTarget"])
            and np.isclose(t["TTarget"], st_config["TTarget"])
        ):
            old = (t["nTarget"], t["TTarget"])
    elif args.index:
        prev_cfg = base_config.get_config(args.name, args.index - 1)
        prev_cfg["test_flux"] = cfg["test_flux"]
        old = aux_setup.stage_targets_changed(prev_cfg, cfg)
    else:
        old = None
    if cfg["stage_from_initial_profile"]:
        # the stage's targets from the initial profile, as a fresh run's
        # first solve, replacing the accepted state the objective restarts from
        print(
            "stage_from_initial_profile: solving MaNTA from the initial "
            f"profile at nTarget = {st_config['nTarget']:.4g}, "
            f"TTarget = {st_config['TTarget']:.4g}"
        )
        aux_setup.ramp_solve(
            cfg,
            st_config,
            nodes,
            lambda c: StellaratorTransport(
                normalized(c),
                yancc_wrapper=yancc_wrapper,
                itg=itg_at(itg_builder, eq_init.params_dict),
            ),
        )
        ramped = True
    elif old is not None and aux_setup.has_source_scalars(st_config):
        print(
            f"new targets: ramping from nTarget = {old[0]:.4g}, "
            f"TTarget = {old[1]:.4g} at the accepted state"
        )
        aux_setup.ramp_solve(
            cfg,
            st_config,
            nodes,
            lambda c: StellaratorTransport(
                normalized(c),
                yancc_wrapper=yancc_wrapper,
                itg=itg_at(itg_builder, eq_init.params_dict),
            ),
            start={"nTarget": old[0], "TTarget": old[1], "restart": acc_restart},
        )
        ramped = True
else:
    raise ValueError(
        f"append without an initial run needs {history_file} for the scale"
    )
if (
    (initial_run or ramped)
    and aux_setup.has_source_scalars(st_config)
    and jax.process_index() == 0
):
    with open(targets_file, "w") as f:
        json.dump({k: st_config[k] for k in ("nTarget", "TTarget")}, f)
print(f"{label} at the start: G = {G0:.6e}")

# --resolve: the accepted state converged under the last run's settings; a
# stage that changes them (a finer yancc grid, say) restarts the objective's
# Newton solve on fluxes that moved under it, which can fail at DESC's first
# point. Re-solve it here with the initial pseudo-transient solver, on the
# starting equilibrium and this run's settings, replacing the _acc restart.
# r0 stays the history's, so the run's scale carries on.
resolved = False
if getattr(args, "resolve", False):
    if initial_run:
        print("--resolve: nothing to do, this run solves from the initial profile")
    else:
        print(f"--resolve: re-solving MaNTA from {acc_restart} at this run's settings")
        st = StellaratorTransport(
            normalized(
                {
                    "Stellarator": st_config,
                    "Solver": {
                        **initial_solver_config,
                        "restart": True,
                        "RestartFile": acc_restart,
                    },
                }
            ),
            yancc_wrapper=yancc_wrapper,
            itg=itg_at(itg_builder, eq_init.params_dict),
        )
        if not bool(st.run()):
            raise RuntimeError(f"--resolve: MaNTA from {acc_restart} did not converge")
        resolved = True
        print(f"{label} re-solved: G = {float(np.ravel(st.G()[0])[0]):.6e}")


def residual_of(g):
    """What DESC minimises (it squares it): G, or 1 / G to maximise G. A
    positive G either way, so the minimiser is the same."""
    return 1.0 / g if maximise else g


# the scale: the MaNTA term is about objective.weight at the start, so that
# sets its share against the geometry terms directly
objective_weight = cfg["objective"]["weight"] / r0
# a failed solve must read as far worse than any converged point: a residual
# of failure_factor * r0, so G is that, or its inverse to maximise
_r_fail = cfg["objective"]["failure_factor"] * r0
failure_value = 1.0 / _r_fail if maximise else _r_fail

if (
    consistency
    and not initial_run
    and not (
        (continue_pressure or not pressure_consistency)
        and (continue_current or not bootstrap_consistency)
    )
):
    # Switching consistency on part-way -- appending onto a run (a stage)
    # without it -- starts DESC's profiles from MaNTA's at the accepted
    # state, which this process has not solved: solve it again, from that
    # state's own restart, so it starts converged. The output is its own,
    # so the accepted restart the objective starts from is left alone.
    print("consistency starts here: re-solving MaNTA from the accepted state")
    st = StellaratorTransport(
        normalized(
            {
                "Stellarator": st_config,
                "Solver": {
                    **initial_solver_config,
                    "OutputFilename": fname + "_consistency_start",
                    "restart": True,
                    "RestartFile": acc_restart,
                },
            }
        ),
        yancc_wrapper=yancc_wrapper,
        itg=itg_at(itg_builder, eq_init.params_dict),
    )
    if not bool(st.run()):
        raise RuntimeError(
            f"the MaNTA solve from {acc_restart} that starts the consistency "
            "profiles did not converge"
        )

if pressure_consistency:
    RHO_EDGE = np.linspace(points_np[-1], 1.0, 6)[1:-1]
    GRID_EDGE = Grid(np.stack([RHO_EDGE, 0 * RHO_EDGE, 0 * RHO_EDGE], 1), jitable=True)
    if continue_pressure:
        desc_pressure = eq.pressure
        p_ref = float(
            np.max(
                np.asarray(
                    desc_pressure(
                        Grid(np.stack([points_np, 0 * points_np, 0 * points_np], 1))
                    )
                )
            )
        )
    else:
        pm0 = np.asarray(st.getPressure())
        p_ref = float(pm0.max())
        desc_pressure, _ = fit_even_pressure(points_np, pm0)
        eq.pressure = desc_pressure
        aux_setup.solve_tight(eq, cfg)
    if pressure_error_metric == "relative":
        pressure_error_scale = p_ref
    else:
        p_mag = normalization["B0"] ** 2 / (2 * 4e-7 * np.pi)
        pressure_error_scale = beta_error_tol * p_mag


# after the pressure, which the current's perpendicular term reads
if continue_current:
    j_ref = float(np.abs(JdotB_at(eq, points_np)[jb_keep]).max())
    print("current: continuing the loaded equilibrium's current profile")
elif bootstrap_consistency:
    jb0 = np.asarray(st.getBootstrapCurrent())
    j_ref = float(np.abs(jb0[jb_keep]).max())
    for _k in range(bc["initial_steps"]):
        eq.c_l = current_from_JdotB(eq, jb0, points_np, bc["rho_min"], jb_rho_max)
        aux_setup.solve_tight(eq, cfg)
        _jd = JdotB_at(eq, points_np)
        _e = _jd[jb_keep] - jb0[jb_keep]
        print(
            f"current step {_k}: L2 <J.B> error "
            f"{np.linalg.norm(_e) / np.linalg.norm(jb0[jb_keep]):.3e} "
            f"(rho in [{bc['rho_min']}, {jb_rho_max:.3g}])"
        )
    print("   rho      MaNTA <J.B>    DESC <J.B>")
    for _r, _m, _d, _k in zip(points_np, jb0, _jd, jb_keep):
        print(f"  {_r:.3f}  {_m:12.4e}  {_d:12.4e}{'' if _k else '  (left out)'}")

if (pressure_consistency and not continue_pressure) or (
    bootstrap_consistency and not continue_current
):
    # the ITG proxy holds the profile layout of the equilibrium it was built
    # on, and the profiles have just changed
    itg_builder = make_itg_builder(
        st_config,
        eq,
        rho_upper,
        rho=itg_rho_at_nodes(points),
        alpha=itg_alpha,
        gate_width=cfg["itg_gate_width"],
    )
    # The accepted state converged on the equilibrium before its profiles
    # were set, and the optimisation starts from the one after: restarted on
    # the new geometry, the objective's Newton solve (no rejected steps) can
    # fail at DESC's very first point. Bring the accepted state onto it with
    # the initial, pseudo-transient solver, replacing the _acc restart.
    print("profiles set from MaNTA: re-solving MaNTA on the new equilibrium")
    st = StellaratorTransport(
        normalized(
            {
                "Stellarator": st_config,
                "Solver": {
                    **initial_solver_config,
                    "restart": True,
                    "RestartFile": acc_restart,
                },
            }
        ),
        yancc_wrapper=yancc_data.from_eq(
            yancc_rho, eq=eq, nt=yancc_ntheta, nz=yancc_nzeta, **yancc_res
        ),
        itg=itg_at(itg_builder, eq.params_dict),
    )
    if not bool(st.run()):
        raise RuntimeError(
            "MaNTA did not converge on the equilibrium with its profiles set"
        )
    if initial_run:
        # the scale from the point the optimisation actually starts at
        G0 = float(np.ravel(st.G()[0])[0])
        r0 = 1.0 / G0 if maximise else G0
        objective_weight = cfg["objective"]["weight"] / r0
        _r_fail = cfg["objective"]["failure_factor"] * r0
        failure_value = 1.0 / _r_fail if maximise else _r_fail
        print(f"{label} on the new equilibrium: G = {G0:.6e}")

# --- the objective --------------------------------------------------------
solver_config = aux_setup.objective_solver_config(cfg, nodes)
config = normalized(
    {
        "Stellarator": st_config,
        "Solver": solver_config,
        "PressureObjectives": pressure_consistency,
        "BootstrapObjectives": bootstrap_consistency,
    }
)
manta_objective = make_objective(
    config,
    yancc_res=yancc_res,
    normalization=normalization,
    failure_value=failure_value,
)


def objective_from_user_fun(grid, data, params=None, desc_jb=None):
    # (grid, data) first: ObjectiveFromUser calls fun(grid, data). The data
    # keys stay written out: DESC reads them from this function's source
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
    yancc_dat = {
        key: grid.meshgrid_reshape(val, "rtz") for key, val in yancc_dat.items()
    }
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
    desc_p = grid.compress(data["p"], surface_label="rho")

    out = manta_objective(with_itg((fields, Vp, Vpp), itg_builder, params), grid)
    g, manta_pressure = out[0], out[1]
    print("------------ OBJECTIVE VALUE ------------")
    print(g)
    print("-------------------------------------------")

    # first, so ObjectiveHistory's first column is the residual
    residuals = [jnp.ravel(residual_of(g))]
    errors = {}
    # the consistency rows are times r0: the term's weight is
    # objective.weight / r0, so each row weighs objective.weight times its
    # own weight, whatever the objective
    if pressure_consistency:
        p_edge_target = manta_pressure[-1] * (1.0 - RHO_EDGE) / (1.0 - points_np[-1])
        p_edge = desc_pressure(GRID_EDGE, params["p_l"])
        dp = jnp.concatenate([manta_pressure - desc_p, p_edge_target - p_edge])
        residuals.append(r0 * pressure_weight * dp / pressure_error_scale)
        errors["pressure"] = (manta_pressure, desc_p)
    if bootstrap_consistency:
        manta_jb = out[2]
        # rows outside [rho_min, jb_rho_max] kept, at zero, so the row
        # count is fixed
        residuals.append(
            r0 * bootstrap_weight * jnp.where(jb_keep, manta_jb - desc_jb, 0.0) / j_ref
        )
        errors["<J.B>"] = (manta_jb, desc_jb)
    if errors and not any(
        isinstance(v, jax.core.Tracer) for pair in errors.values() for v in pair
    ):
        print(
            "consistency: "
            + "  ".join(
                f"L2 {k} error "
                f"{np.linalg.norm(np.asarray(d) - np.asarray(m)) / np.linalg.norm(np.asarray(m)):.3e}"
                for k, (m, d) in errors.items()
            )
        )
    return jnp.concatenate(residuals)


def objective_from_user_fun_bootstrap(grid, data, params=None):
    # objective_from_user_fun with DESC's <J.B> beside it. DESC takes the data
    # keys a user function needs from its source, so they are all named here --
    # objective_from_user_fun's, and <J*B> -- and <J*B> is computed only when
    # this is the function in use.
    dat = (
        data["B^theta"],
        data["B^zeta"],
        data["B_theta"],
        data["B_zeta"],
        data["|B|"],
        data["|B|_t"],
        data["|B|_z"],
        data["sqrt(g)"],
        data["Psi"],
        data["a"],
        data["R0"],
        data["iota"],
        data["V(r)"],
        data["V_r(r)"],
        data["V_rr(r)"],
        data["p"],
    )
    desc_jb = grid.compress(data["<J*B>"], surface_label="rho")
    return objective_from_user_fun(grid, data, params, desc_jb=desc_jb)


# the surface resolution yancc solves on, which has to be the standalone run's
yancc_desc_grid = desc.grid.LinearGrid(
    rho=yancc_rho, theta=yancc_ntheta, zeta=yancc_nzeta, NFP=eq.NFP
)


def pressure_constraint_fun(params):
    # p(1) = 0; dp/dr = 0 at the axis is built into the even power series
    p_l = params["p_l"]
    return jnp.atleast_1d(
        desc_pressure(
            Grid(jnp.zeros((1, 3)).at[0, 0].set(1.0), jitable=True), p_l
        ).squeeze()
    )


def fun_mirror_ratio(grid, data):
    return grid.compress(data["mirror ratio"])


# forward-mode chunking for the geometry terms; see objective.jac_chunk_size
geometry_chunk = cfg["objective"]["jac_chunk_size"]

# the mirror ratio, unless the configuration drops it (None)
mirror_objectives = (
    []
    if cfg["objective"]["mirror_ratio_bounds"] is None
    else [
        ObjectiveFromUser(
            fun=fun_mirror_ratio,
            thing=eq,
            grid=yancc_desc_grid,
            bounds=tuple(cfg["objective"]["mirror_ratio_bounds"]),
            weight=cfg["objective"]["mirror_ratio_weight"],
            name="my mirror ratio",
            jac_chunk_size=geometry_chunk,
        )
    ]
)

# |B| / B0 <= bmax_ratio at every point of the LCFS: a bound per point, so
# only the points over it are penalised and the term stays smooth, where
# max |B| would not be as the maximum moves between points
bmax_objectives = []
if cfg["objective"]["bmax_enabled"]:
    lcfs_grid = LinearGrid(rho=np.array([1.0]), M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
    B_norm = normalization["B0"]

    def fun_bmax(grid, data):
        return data["|B|"] / B_norm

    bmax_objectives = [
        ObjectiveFromUser(
            fun=fun_bmax,
            thing=eq,
            grid=lcfs_grid,
            bounds=(-np.inf, cfg["objective"]["bmax_ratio"]),
            weight=cfg["objective"]["bmax_weight"] / np.sqrt(lcfs_grid.num_nodes),
            name="Bmax / B0 on the LCFS",
            jac_chunk_size=geometry_chunk,
        )
    ]

eqfam = EquilibriaFamily(eq)
manta_rows = (
    1
    + (len(points_np) + len(RHO_EDGE) if pressure_consistency else 0)
    + (len(points_np) if bootstrap_consistency else 0)
)
# iota held inside bounds on yancc's surfaces, when the configuration asks
iota_bounds = cfg["objective"]["iota_bounds"]
iota_objectives = (
    []
    if iota_bounds is None
    else [
        RotationalTransform(
            eq=eq,
            bounds=(
                -np.inf if iota_bounds[0] is None else iota_bounds[0],
                np.inf if iota_bounds[1] is None else iota_bounds[1],
            ),
            weight=cfg["objective"]["iota_weight"],
            grid=yancc_desc_grid,
            jac_chunk_size=geometry_chunk,
        )
    ]
)
# eps_eff held inside bounds on a few surfaces, when the configuration asks;
# the bounce-integral settings are the ones checked against W7-X (~6e-3)
ripple_bounds = cfg["objective"]["ripple_bounds"]
ripple_objectives = (
    []
    if ripple_bounds is None
    else [
        EffectiveRipple(
            eq=eq,
            bounds=(
                -np.inf if ripple_bounds[0] is None else ripple_bounds[0],
                np.inf if ripple_bounds[1] is None else ripple_bounds[1],
            ),
            weight=cfg["objective"]["ripple_weight"],
            normalize=False,
            grid=LinearGrid(
                rho=np.asarray(cfg["objective"]["ripple_rho"], dtype=float),
                M=eq.M_grid,
                N=eq.N_grid,
                NFP=eq.NFP,
                sym=False,
            ),
            X=16,
            Y=32,
            num_pitch=31,
            num_well=60,
            nufft_eps=cfg["objective"]["ripple_nufft_eps"],
        )
    ]
)
objectives = [
    *mirror_objectives,
    *bmax_objectives,
    Volume(
        eq=eq,
        target=V0,
        weight=cfg["objective"]["volume_weight"],
        jac_chunk_size=geometry_chunk,
    ),
    *iota_objectives,
    *ripple_objectives,
    ObjectiveFromUserWithParams(
        (
            objective_from_user_fun_bootstrap
            if bootstrap_consistency
            else objective_from_user_fun
        ),
        eqfam[-1],
        target=0.0,
        weight=objective_weight,
        grid=yancc_desc_grid,
        deriv_mode="rev",
        # objective.manta_chunk_fraction of the rows in one chunk (all, by
        # default); see paper/desc-optimize-itg-flux.py
        **(
            dict(
                jac_chunk_size=max(
                    1,
                    int(np.ceil(cfg["objective"]["manta_chunk_fraction"] * manta_rows)),
                )
            )
            if consistency
            else {}
        ),
    ),
]
objective = ObjectiveFunction(objectives, deriv_mode="blocked")
objective.build(use_jit=False)
objective_history = ObjectiveHistory(objectives[-1])
# fmintr's grad evaluates the objective again at the point it has just
# accepted; return that value instead of running MaNTA a second time
manta_primal_cache = PrimalCache(objectives[-1])

R_modes, Z_modes = aux_setup.fixed_boundary_modes(eq, free_modes)

constraints = [
    ForceBalance(eq=eq),
    # zero current, or with bootstrap_consistency only c_0 = c_1 = 0
    FixCurrent(eq=eq, indices=[0, 1]) if bootstrap_consistency else FixCurrent(eq=eq),
    FixBoundaryR(eq=eqfam[-1], modes=R_modes),
    FixBoundaryZ(eq=eqfam[-1], modes=Z_modes),
    FixPsi(eq=eq),
    (
        LinearObjectiveFromUser(pressure_constraint_fun, eq, target=jnp.zeros(1))
        if pressure_consistency
        else FixPressure(eq=eq)
    ),
]

initial_trust_radius = {"initial_trust_radius": desc_cfg["initial_trust_radius"]} if desc_cfg["initial_trust_radius"] is not None else {}
eq, info_out = eq.optimize(
    objective=objective,
    constraints=constraints,
    optimizer=optimizer,
    x_scale="ess",
    maxiter=max_it,
    ftol=desc_cfg["ftol"],
    xtol=desc_cfg["xtol"],
    gtol=desc_cfg["gtol"],
    options={
        "min_trust_radius": 1e-6,
        "solve_options": desc_cfg["tight_solve"],
        **initial_trust_radius,
    },
    verbose=3,
    copy=True,
)

objective_history.attach(info_out, key="objective_history")
_h = np.asarray(info_out["objective_history"])
r_run = _h[:, 0] if _h.ndim > 1 else _h

eqfam.append(eq.copy())
eqs.append(eq.copy())

if jax.process_index() == 0:
    print(f"{'1 / ' if maximise else ''}{label} per iteration:", r_run)
    r_all, r_runs = extend_history(history_file, r_run, append)
    eqs.save(eq_name + "_all_equilibria.h5")

    os.makedirs("figs", exist_ok=True)
    paper_style.use()
    final_style = paper_style.final(cfg)
    fig, ax = plot_comparison(eqs=[eqs[0], eq], labels=["Initial", "optimized"])
    fig.savefig("figs/" + eq_name + "final_comparison.png")
    fig, ax = plot_boundaries(
        eqs=[eqs[0], eq],
        labels=["Initial", "optimized"],
        **paper_style.boundaries(final_style["color"]),
    )
    paper_style.final_on_top(ax, final_style["color"])
    fig.savefig("figs/" + eq_name + "final_comparison_boundary.png")
    fig, ax = plot_boozer_surface(eqfam[-1], fieldlines=8)
    fig.savefig("figs/" + eq_name + "final_boozer_surface.png")
    fig, ax = plot_qs_error(eqfam[-1])
    fig.savefig("figs/" + eq_name + "final_qs_error.png")
    lw = paper_style.LINE_WIDTH
    fig, ax = plot_1d(eq_init, "iota", label="Initial", lw=lw, **paper_style.INITIAL)
    plot_1d(eq, "iota", ax=ax, label="Optimized", lw=lw, **final_style)
    ax.set_ylabel(r"$\iota(\rho)$")  # DESC's has iota's empty units, "()"
    fig.savefig("figs/" + eq_name + "iota.pdf", dpi=500)

    fig, ax = plot_history(r_all, r_runs, f"{'1 / ' if maximise else ''}{label} $G$")
    fig.savefig("figs/" + eq_name + f"{spec['function']}_history.png", dpi=200)

    # last: the only plot that costs anything, and the rest are saved by now
    rho_ripple = np.linspace(0.05, 1.0, 20)
    fig, ax = plt.subplots()

    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        for _eq, name, style in (
            (eq_init, "Initial", paper_style.INITIAL),
            (eq, "Optimized", final_style),
        ):
            eps = aux_setup.effective_ripple(_eq, rho_ripple)
            ax.semilogy(rho_ripple, eps, label=name, **style)
    paper_style.ripple_axes(ax)
    ax.legend()
    fig.tight_layout()
    fig.savefig("figs/" + eq_name + "ripple.pdf", dpi=500)
    plt.show()

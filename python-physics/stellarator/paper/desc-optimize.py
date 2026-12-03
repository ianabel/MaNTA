"""Minimise the auxiliary heating power needed to hold a target plasma.

The stored-energy driver (desc-optimize-stored-energy.py) fixes the sources and
maximises what the plasma confines. This one fixes the plasma and minimises the
sources: MaNTA runs with SourceScalars, so the heating height -- and, with
evolveDensity, the particle source height -- are unknowns of the steady solve,
pinned by holding the ion energy content (and the particle content) at that of
the initial profile, whose axis values are the configuration's
target_temperature and target_density. The objective is the heating power that takes, so this is
maximising tau_E = W / P_aux at a fixed W: an optimisation at a chosen,
reactor-like operating point rather than wherever the sources happen to put
the plasma -- the low-collisionality regime the stored-energy runs could not
reach.

What to know before running it:

* the constraints pin the *content* of the initial profile, not the axis
  values themselves (V'(0) = 0, so those cannot be constrained); the converged
  profiles take whatever shape transport gives them;
* a steady solve only: SourceScalars refuses time marching, adaptiveGrid,
  Superconvergent, and SteadyStateTest = "Residual" under PseudoTransient (the
  NewtonStep default is what converges);
* the objective is minimised, so a failed MaNTA solve has to come back *large*
  (failure_value below), not as the stored-energy drivers' 1e-10.

Checked under TEST_STELLARATOR: the steady solve converges with the scalars in
as many steps as without, and the gradient -- through the bordered adjoint,
the ITG columns and the proximal projection -- agrees with central differences
(diagnostics/fd_check_objective.py and fd_check_itg.py, --source-scalars).

The runs are named entries of configs.py, over the defaults in
base_config.py; the name goes on the command line:

    python desc-optimize-aux-power.py eq_aux_high_col
    python desc-optimize-aux-power.py eq_aux_high_col --append
    python desc-optimize-aux-power.py eq_aux_high_col --test-flux
    python desc-optimize-aux-power.py --list
    python desc-optimize-aux-power.py eq_aux_high_col --show
    python desc-optimize-aux-power.py <staged name> 1   # stage 1 of a list

The resolved configuration is written to <eq_name>_config.json (a stage's to
<eq_name>_stage<k>_config.json) beside the run's other outputs.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, ".."))
import base_config

# --- which configuration ---------------------------------------------------
args, cfg, run_label = base_config.cli(
    "Minimise the auxiliary heating at a fixed operating point.", append_flag=True
)

from stellarator_multichannel import StellaratorTransport
from objective import (
    make_objective,
    ObjectiveFromUserWithParams,
    ObjectiveHistory,
    PrimalCache,
    extend_history,
    plot_history,
)
from itg_wrapper import make_itg_builder, itg_at, with_itg, itg_rho_at_nodes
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
eq_init = eq.copy()
V0 = eqs[0].compute("V")["V"]

yancc_wrapper = yancc_data.from_eq(
    yancc_rho, eq=eq_init, nt=yancc_ntheta, nz=yancc_nzeta, **yancc_res
)

# fixed from here on: every run below, and the objective, use these numbers
normalization = {"n0": cfg["n0_norm"], **field_norm_from_eq(eq_init)}
print(f"Normalization from the initial equilibrium: {normalization}")


def normalized(config):
    return {**config, "Normalization": normalization, "Objective": "HeatingPower"}


itg_builder = make_itg_builder(
    st_config, eq_init, rho_upper, rho=itg_rho_at_nodes(points)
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
    P0 = float(np.ravel(st.G()[0])[0])
elif os.path.exists(history_file):
    P0 = float(np.load(history_file)[-1])
else:
    raise ValueError(
        f"append without an initial run needs {history_file} for the scale"
    )
print(f"auxiliary heating at the start: G = {P0:.6e}")

# the scale: the objective is about 1 at the start, so the weight below sets
# its share against the geometry terms directly
power_weight = cfg["objective"]["power_weight"] / P0
# a failed solve must read as far worse than any converged point
failure_value = cfg["objective"]["failure_factor"] * P0

if consistency and not initial_run and not (
    (continue_pressure or not pressure_consistency)
    and (continue_current or not bootstrap_consistency)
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
    j_ref = float(np.abs(JdotB_at(eq, points_np)).max())
    print("current: continuing the loaded equilibrium's current profile")
elif bootstrap_consistency:
    jb0 = np.asarray(st.getBootstrapCurrent())
    j_ref = float(np.abs(jb0).max())
    for _k in range(bc["initial_steps"]):
        eq.c_l = current_from_JdotB(eq, jb0, points_np)
        aux_setup.solve_tight(eq, cfg)
        _jd = JdotB_at(eq, points_np)
        print(
            f"current step {_k}: L2 <J.B> error "
            f"{np.linalg.norm(_jd - jb0) / np.linalg.norm(jb0):.3e}"
        )

if (pressure_consistency and not continue_pressure) or (
    bootstrap_consistency and not continue_current
):
    # the ITG proxy holds the profile layout of the equilibrium it was built
    # on, and the profiles have just changed
    itg_builder = make_itg_builder(
        st_config, eq, rho_upper, rho=itg_rho_at_nodes(points)
    )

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

    # minimised as it stands (DESC squares it; g > 0, so the minimiser is the
    # same); first, so ObjectiveHistory's first column is g
    residuals = [jnp.ravel(g)]
    errors = {}
    # the consistency rows are times P0: the term's weight is power_weight =
    # objective.power_weight / P0, so each row weighs objective.power_weight
    # times its own weight, as the stored-energy driver's do
    if pressure_consistency:
        p_edge_target = manta_pressure[-1] * (1.0 - RHO_EDGE) / (1.0 - points_np[-1])
        p_edge = desc_pressure(GRID_EDGE, params["p_l"])
        dp = jnp.concatenate([manta_pressure - desc_p, p_edge_target - p_edge])
        residuals.append(P0 * pressure_weight * dp / pressure_error_scale)
        errors["pressure"] = (manta_pressure, desc_p)
    if bootstrap_consistency:
        manta_jb = out[2]
        residuals.append(P0 * bootstrap_weight * (manta_jb - desc_jb) / j_ref)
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


obj_mirror_ratio = ObjectiveFromUser(
    fun=fun_mirror_ratio,
    thing=eq,
    grid=yancc_desc_grid,
    bounds=tuple(cfg["objective"]["mirror_ratio_bounds"]),
    weight=cfg["objective"]["mirror_ratio_weight"],
    name="my mirror ratio",
)

eqfam = EquilibriaFamily(eq)
manta_rows = (
    1
    + (len(points_np) + len(RHO_EDGE) if pressure_consistency else 0)
    + (len(points_np) if bootstrap_consistency else 0)
)
objectives = [
    obj_mirror_ratio,
    Volume(eq=eq, target=V0, weight=cfg["objective"]["volume_weight"]),
    ObjectiveFromUserWithParams(
        (
            objective_from_user_fun_bootstrap
            if bootstrap_consistency
            else objective_from_user_fun
        ),
        eqfam[-1],
        target=0.0,
        weight=power_weight,
        grid=yancc_desc_grid,
        deriv_mode="rev",
        # every row in one chunk; see desc-optimize-itg-flux.py
        **(dict(jac_chunk_size=manta_rows) if consistency else {}),
    ),
]
objective = ObjectiveFunction(objectives, deriv_mode="blocked")
objective.build(use_jit=False)
power_history = ObjectiveHistory(objectives[-1])
# fmintr's grad evaluates the objective again at the point it has just
# accepted; return that value instead of running MaNTA a second time
manta_primal_cache = PrimalCache(objectives[-1])

R_modes = np.vstack(
    (
        [0, 0, 0],
        eq.surface.R_basis.modes[
            np.max(np.abs(eq.surface.R_basis.modes), 1) > free_modes, :
        ],
    )
)
Z_modes = eq.surface.Z_basis.modes[
    np.max(np.abs(eq.surface.Z_basis.modes), 1) > free_modes, :
]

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
eq, info_out = eq.optimize(
    objective=objective,
    constraints=constraints,
    optimizer=optimizer,
    x_scale="ess",
    maxiter=max_it,
    ftol=desc_cfg["ftol"],
    xtol=desc_cfg["xtol"],
    gtol=desc_cfg["gtol"],
    options={"solve_options": desc_cfg["tight_solve"]},
    verbose=3,
    copy=True,
)

power_history.attach(info_out, key="aux_power_history")
_h = np.asarray(info_out["aux_power_history"])
P_run = _h[:, 0] if _h.ndim > 1 else _h

eqfam.append(eq.copy())
eqs.append(eq.copy())

if jax.process_index() == 0:
    print("auxiliary heating per iteration:", P_run)
    P_all, P_runs = extend_history(history_file, P_run, append)
    eqs.save(eq_name + "_all_equilibria.h5")

    os.makedirs("figs", exist_ok=True)
    fig, ax = plot_comparison(eqs=[eqs[0], eq], labels=["Initial", "optimized"])
    fig.savefig("figs/" + eq_name + "final_comparison.png")
    fig, ax = plot_boundaries(eqs=[eqs[0], eq], labels=["Initial", "optimized"])
    fig.savefig("figs/" + eq_name + "final_comparison_boundary.png")
    fig, ax = plot_boozer_surface(eqfam[-1], fieldlines=8)
    fig.savefig("figs/" + eq_name + "final_boozer_surface.png")
    fig, ax = plot_qs_error(eqfam[-1])
    fig.savefig("figs/" + eq_name + "final_qs_error.png")
    fig, ax = plot_1d(eq_init, "iota", color="r", label="initial")
    plot_1d(eq, "iota", ax=ax, color="b", label="final")
    fig.savefig("figs/" + eq_name + "iota.pdf", dpi=500)

    fig, ax = plot_history(P_all, P_runs, "auxiliary heating $G$")
    fig.savefig("figs/" + eq_name + "aux_power_history.png", dpi=200)
    plt.show()

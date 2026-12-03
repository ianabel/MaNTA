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

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, ".."))
import base_config
import configs

# --- which configuration ---------------------------------------------------
# Parsed before the heavy imports, so --list and --show answer at once.
parser = argparse.ArgumentParser(
    description="Minimise the auxiliary heating at a fixed operating point; "
    "the run is described by a named entry of configs.py."
)
parser.add_argument("name", nargs="?", help="a key of configs.CONFIGS")
parser.add_argument(
    "index",
    nargs="?",
    type=int,
    help="the stage to run, for a configuration that is a list of stages",
)
parser.add_argument("--list", action="store_true", help="list the configurations")
parser.add_argument(
    "--show", action="store_true", help="print the resolved configuration and exit"
)
parser.add_argument(
    "--append",
    action="store_true",
    help="continue from the last equilibrium of this configuration's family",
)
parser.add_argument(
    "--test-flux",
    action="store_true",
    help="run with the analytic test flux (TEST_STELLARATOR=true), not yancc",
)
args = parser.parse_args()

if args.list:
    for key in sorted(configs.CONFIGS):
        entry = configs.CONFIGS[key]
        n = base_config.stage_count(entry)
        first = entry[0] if n is not None else entry
        stages = f"[{n} stages]" if n is not None else ""
        print(f"{key:30s} {stages:12s} {first.get('description', '')}")
    sys.exit(0)
if args.name is None:
    parser.error("name a configuration (--list shows them)")
if args.index is None:
    # "name:k" as well as "name k"
    args.name, args.index = base_config.split_name(args.name)
cfg = base_config.get_config(args.name, args.index)
run_label = args.name if args.index is None else f"{args.name}:{args.index}"
if args.append:
    cfg["append"] = True
if args.show:
    print(json.dumps(cfg, indent=2))
    sys.exit(0)
print(f"configuration {run_label}")
if args.test_flux:
    cfg["test_flux"] = True
if cfg["test_flux"]:
    os.environ["TEST_STELLARATOR"] = "true"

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
eq_name = cfg["eq_name"]
fname = "stellarator_opt" + eq_name
append = cfg["append"]
eq_in = cfg["eq_in"]

evolve_density = cfg["evolve_density"]
heating_channel = cfg["heating_channel"]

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
desc_resolution = desc_cfg["resolution"]
tight_solve = desc_cfg["tight_solve"]
free_modes = desc_cfg["free_modes"]
optimizer = desc_cfg["optimizer"]
max_it = desc_cfg["max_it"]

# the MaNTA solve before optimising: always on a fresh start, and on an
# append when there is no accepted state to restart from yet
acc_restart = fname + "_acc.restart.nc"
initial_run = not append or not os.path.exists(acc_restart)

grid_cfg = cfg["grid"]
rho_upper = grid_cfg["rho_upper"]
rtol = grid_cfg["rtol"]
atol = grid_cfg["atol"]
npoints = grid_cfg["npoints"]
degree = grid_cfg["degree"]
tau = grid_cfg["tau"]
nodes = np.concatenate(
    ([0.0], np.linspace(0.05, 0.99 * rho_upper, npoints - 1), [rho_upper])
)


def make_config():
    # the initial profile, whose content the scalars hold fixed, from the
    # targets and the fractions in initial_profile; with the density fixed,
    # its profile is the config's own n0 and EdgeDensity, held as it is
    T_t = cfg["target_temperature"]
    ip = cfg["initial_profile"]
    st = cfg["stellarator"]
    if evolve_density:
        n_t = cfg["target_density"]
        density = {
            "n0": ip["density"] * n_t,
            "EdgeDensity": ip["edge_density"] * n_t,
            "nTarget": n_t,
        }
    else:
        density = {"n0": st["n0"], "EdgeDensity": st["EdgeDensity"], "nTarget": st["n0"]}
    return {
        **st,
        **density,
        "T0": ip["temperature"] * T_t,
        "EdgeTemperature": ip["edge_temperature"] * T_t,
        "TTarget": T_t,
        "evolveDensity": evolve_density,
        "SourceScalars": True,
        "HeatingChannel": heating_channel,
        "useITGProxy": cfg["use_itg"],
    }


st_config = make_config()
manta_initial = dict(cfg["manta_initial"])
ramp_steady_state_solver = manta_initial.pop("rampSteadyStateSolver", None)
initial_solver_config = {
    **manta_initial,
    "OutputFilename": fname + "_acc",
    "PolynomialDegree": degree,
    "GridPoints": nodes,
    "GridSize": len(nodes) - 1,
    "tau": tau,
    "LowerBoundary": 0.0,
    "UpperBoundary": rho_upper,
    "RelativeTolerance": rtol,
    "AbsoluteTolerance": atol,
    "restart": False,
}
points = MaNTA.getNodes(nodes, degree)
points_np = np.asarray(points)

yancc_cfg = dict(cfg["yancc"])
yancc_rho = jnp.array(points)
yancc_ntheta = yancc_cfg.pop("ntheta")
yancc_nzeta = yancc_cfg.pop("nzeta")
yancc_res = yancc_cfg

pressure_rho = jnp.concatenate([jnp.zeros(1), yancc_rho, jnp.ones(1)])
desc_pressure = SplineProfile(jnp.zeros_like(pressure_rho), pressure_rho)

# --- the starting equilibrium --------------------------------------------
if append:
    eqs = desc.io.load(eq_name + "_all_equilibria.h5")
    eq = eqs[-1].copy()
elif eq_in is not None:
    eqs = EquilibriaFamily(desc.io.load(eq_in)[-1].copy())
    eq = eqs[-1].copy()
else:
    s = cfg["surface"]
    surf = FourierRZToroidalSurface(
        R_lmn=s["R_lmn"],
        Z_lmn=s["Z_lmn"],
        modes_R=s["modes_R"],
        modes_Z=s["modes_Z"],
        NFP=s["NFP"],
    )
    eq = Equilibrium(
        M=s["M"], N=s["N"], Psi=s["Psi"], surface=surf, pressure=desc_pressure
    )
    eq = desc.compat.rescale(
        eq,
        L=("a", s["a"]),
        B=("<B>", s["B"]),
        scale_pressure=False,
        copy=True,
        verbose=1,
    )
    eq = eq.solve(x_scale="ess")[0]
    eqs = EquilibriaFamily(eq)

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
if desc_resolution is not None:
    eq.change_resolution(
        L=desc_resolution,
        M=desc_resolution,
        N=desc_resolution,
        L_grid=2 * desc_resolution,
        M_grid=2 * desc_resolution,
        N_grid=2 * desc_resolution,
    )
if bootstrap_consistency and not continue_current:
    # a current DESC can move: the full power series to rho^L, zero to start
    eq.current = PowerSeriesProfile(np.zeros(eq.L + 1), sym=False)
if desc_resolution is not None or bootstrap_consistency:
    eq.solve(
        objective="force",
        optimizer="lsq-exact",
        verbose=1,
        **{**tight_solve, "maxiter": 500},
    )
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
# The source heights are algebraic scalars the pseudo-transient damping never
# reaches: every step must reach the targets in full, so from an initial
# profile far below them the heights jump by about (content gap) / dt and the
# solve stalls (under the test flux: n0 = T0 = 3 against 30 and 15 failed from
# a first step of 1e-3, 0.1, 10 and Newton alike). Ramp the targets instead,
# geometrically from the initial profile's own n0, T0 -- where the constraints
# hold at the start -- to nTarget, TTarget, each rung restarting from the last.
# The last rung writes the _acc restart the objective starts from.
target_ramp_steps = cfg["target_ramp_steps"]


def ramp_rung(k):
    f = k / target_ramp_steps
    c = st_config
    return {
        **c,
        "nTarget": c["n0"] * (c["nTarget"] / c["n0"]) ** f,
        "TTarget": c["T0"] * (c["TTarget"] / c["T0"]) ** f,
    }


history_file = eq_name + "_aux_power_history.npy"
if initial_run:
    previous_restart = None
    for k in range(1, target_ramp_steps + 1):
        rung = ramp_rung(k)
        out = fname + ("_acc" if k == target_ramp_steps else f"_ramp{k}")
        solver = {
            **initial_solver_config,
            "OutputFilename": out,
        }
        if previous_restart is not None:
            # each rung restarts from the last; rampSteadyStateSolver, if
            # set, is how the later rungs reach their steady state
            solver.update(restart=True, RestartFile=previous_restart)
            if ramp_steady_state_solver is not None:
                solver["SteadyStateSolver"] = ramp_steady_state_solver
        print(
            f"target ramp {k}/{target_ramp_steps}: "
            f"nTarget = {rung['nTarget']:.4g}, TTarget = {rung['TTarget']:.4g}"
        )
        config = normalized({"Stellarator": rung, "Solver": solver})
        st = StellaratorTransport(
            config,
            yancc_wrapper=yancc_wrapper,
            itg=itg_at(itg_builder, eq_init.params_dict),
        )
        if not bool(st.run()):
            raise RuntimeError(
                f"the initial MaNTA solve did not converge on target ramp rung "
                f"{k}/{target_ramp_steps}"
            )
        previous_restart = out + ".restart.nc"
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
    raise ValueError(
        "the consistency options start DESC's profiles from MaNTA's, which needs "
        f"the initial MaNTA solve: delete {acc_restart}, or append onto a "
        "consistency run"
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
        P_MODES = np.arange(0, 17, 2)
        _A = np.stack([points_np**m for m in P_MODES], 1)
        _B = _A[:, 1:] - _A[:, :1]  # c_0 = -sum c_k: p(1) = 0
        _c = np.linalg.lstsq(_B, pm0, rcond=None)[0]
        desc_pressure = PowerSeriesProfile(
            np.concatenate([[-_c.sum()], _c]), modes=P_MODES
        )
        eq.pressure = desc_pressure
        eq.solve(
            objective="force",
            optimizer="lsq-exact",
            verbose=1,
            **{**tight_solve, "maxiter": 500},
        )
    if pressure_error_metric == "relative":
        pressure_error_scale = p_ref
    else:
        p_mag = normalization["B0"] ** 2 / (2 * 4e-7 * np.pi)
        pressure_error_scale = beta_error_tol * p_mag


def current_from_JdotB(e, jb, rho):
    """Current profile coefficients [c_0, ..., c_L] (DESC's 2 pi / mu_0 I, A)
    whose parallel current is <J.B> = jb at rho: Landreman & Catto (2012) eq.
    C3, as DESC's "current Redl" uses it with the Redl <J.B>, fitted with
    c_0 = c_1 = 0. Its perpendicular term reads the current itself, so it is
    iterated with equilibrium solves. As in desc-optimize-stored-energy.py."""
    g = LinearGrid(rho=rho, M=e.M_grid, N=e.N_grid, NFP=e.NFP, sym=e.sym)
    d = e.compute(["psi_r", "p_r", "current", "<|B|^2>"], grid=g)
    c = lambda k: np.asarray(g.compress(d[k]))
    mu_0 = 4e-7 * np.pi
    current_r = -mu_0 * c("current") / c("<|B|^2>") * c("p_r") + 2 * np.pi * c(
        "psi_r"
    ) * jb / c("<|B|^2>")
    XX = np.vander(rho, e.L + 1)[:, :-1]
    c_r = np.pad(np.linalg.lstsq(XX, current_r, rcond=None)[0], (0, 1))
    current = np.polyval(np.polyint(c_r), rho)
    XX = np.fliplr(np.vander(rho, e.L + 1)[:, :-2])  # rho^2 .. rho^L
    return np.pad(np.linalg.lstsq(XX, current, rcond=None)[0], (2, 0))


def JdotB_at(e, rho):
    """DESC's <J.B> at rho: a surface average, so on a grid with angles."""
    g = LinearGrid(rho=rho, M=e.M_grid, N=e.N_grid, NFP=e.NFP, sym=e.sym)
    return np.asarray(g.compress(e.compute("<J*B>", grid=g)["<J*B>"]))


# after the pressure, which the current's perpendicular term reads
if continue_current:
    j_ref = float(np.abs(JdotB_at(eq, points_np)).max())
    print("current: continuing the loaded equilibrium's current profile")
elif bootstrap_consistency:
    jb0 = np.asarray(st.getBootstrapCurrent())
    j_ref = float(np.abs(jb0).max())
    for _k in range(bc["initial_steps"]):
        eq.c_l = current_from_JdotB(eq, jb0, points_np)
        eq.solve(
            objective="force",
            optimizer="lsq-exact",
            verbose=1,
            **{**tight_solve, "maxiter": 500},
        )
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
solver_config = {
    **cfg["manta"],
    "OutputFilename": fname,
    "PolynomialDegree": degree,
    # every primal restarts from the last accepted state (make_objective)
    "RestartFile": acc_restart,
    "GridPoints": nodes,
    "GridSize": len(nodes) - 1,
    "tau": tau,
    "LowerBoundary": 0.0,
    "UpperBoundary": rho_upper,
    "RelativeTolerance": rtol,
    "AbsoluteTolerance": [atol],
    "restart": True,
}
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
    print("------------ AUXILIARY HEATING ------------")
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
    options={"solve_options": tight_solve},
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

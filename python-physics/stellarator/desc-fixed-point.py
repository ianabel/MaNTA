"""Make a DESC equilibrium self-consistent with MaNTA by fixed-point iteration,
the boundary held fixed.

    python desc-fixed-point.py <name> [stage] [--test-flux] [--show]
    python desc-fixed-point.py --list

Each iteration solves MaNTA on the current equilibrium (restarting from the
last iteration's state), sets DESC's pressure and current from MaNTA's
pressure and bootstrap <J.B>, and re-solves the equilibrium; it stops when
MaNTA's profiles change by less than fixed_point.tol from one iteration to
the next. Nothing is optimised: this answers how far an equilibrium is from
consistency -- run on one desc-optimize.py reached without it, the
cost of ignoring it -- and gives a consistent start for an optimisation.

The configuration is the same named entry desc-optimize.py runs
(a configs file, paper/configs.py by default, over base_config.py); this reads its grid, MaNTA, yancc, DESC
resolution and "fixed_point" settings. It starts from:

* the last equilibrium of <eq_name>_all_equilibria.h5 when there is one --
  where the optimiser's run of this name ended -- else eq_in's last, else the
  default surface; and
* MaNTA's accepted state, <fname>_acc.restart.nc, when there is one, else a
  fresh target-ramped solve, which writes it.

The profiles DESC is given are those desc-optimize.py's
consistency options use (consistency.py): an even power series in rho with
p(1) = 0, pulled to a straight fall to zero beyond MaNTA's last node, and a
free current with c_0 = c_1 = 0 from Landreman & Catto steps. Without
evolve_density the pressure is the ion pressure alone, and there is no
bootstrap current.

Writes, beside the optimiser's outputs and never over them:
<eq_name>_fixed_point_equilibria.h5 (the start, then every iterate),
<eq_name>_fixed_point_history.npz, <fname>_fp<k>.* (MaNTA's run at iteration
k), the resolved configuration, and figs/<eq_name>_fixed_point.png. To
optimise from the result, give that file as the configuration's eq_in.
"""

import json
import os

import base_config

args, cfg, run_label = base_config.cli(
    "Fixed-point self-consistency between MaNTA and DESC at a fixed boundary."
)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from desc.equilibrium import EquilibriaFamily
from desc.grid import Grid
from desc.profiles import PowerSeriesProfile, SplineProfile

import aux_setup
from base_config import objective_spec
from config import field_norm_from_eq
from consistency import (
    JdotB_at,
    current_from_JdotB,
    fit_even_pressure,
    free_current,
    linear_edge,
)
from itg_wrapper import itg_at, itg_field_lines, itg_rho_at_nodes, make_itg_builder
from stellarator_multichannel import StellaratorTransport
from yancc_wrapper import yancc_data

out_names = aux_setup.outputs(cfg)
eq_name, fname = out_names["eq_name"], out_names["fname"]
stage_tag = "" if args.index is None else f"_stage{args.index}"
fp_file = eq_name + "_fixed_point_equilibria.h5"
fp_history = eq_name + stage_tag + "_fixed_point_history.npz"

spec = objective_spec(cfg)
fp = cfg["fixed_point"]
do_pressure = fp["pressure"]
do_bootstrap = cfg["evolve_density"] if fp["bootstrap"] is None else fp["bootstrap"]
if not (do_pressure or do_bootstrap):
    raise ValueError("fixed_point: neither the pressure nor the bootstrap current")
relax = fp["relaxation"]
if not 0.0 < relax <= 1.0:
    raise ValueError(f"fixed_point.relaxation {relax} is not in (0, 1]")

rho_upper = cfg["grid"]["rho_upper"]
nodes, points = aux_setup.grid(cfg)
# the <J.B> fit and mismatch use only [rho_min, the last cell's inner edge]
bc_rho_min = cfg["bootstrap_consistency"]["rho_min"]
bc_rho_max = nodes[-2] if cfg["bootstrap_consistency"]["exclude_edge_cell"] else np.inf
points_np = np.asarray(points)
st_config = aux_setup.stellarator_config(cfg)
initial_solver_config, _ = aux_setup.initial_solver_config(cfg, nodes)
yancc_ntheta, yancc_nzeta, yancc_res = aux_setup.yancc_settings(cfg)
yancc_rho = jnp.array(points)
NODE_GRID = Grid(np.stack([points_np, 0 * points_np, 0 * points_np], 1))

# --- the starting equilibrium ---------------------------------------------
# A run without consistency held DESC's pressure at zero, so a fresh start
# gets the same: a zero spline on MaNTA's nodes, which the first iteration
# replaces. A loaded equilibrium keeps its own profiles.
pressure_rho = jnp.concatenate([jnp.zeros(1), yancc_rho, jnp.ones(1)])
zero_pressure = SplineProfile(jnp.zeros_like(pressure_rho), pressure_rho)
from_family = os.path.exists(out_names["family_file"])
eqs, eq = aux_setup.starting_equilibrium(cfg, zero_pressure, from_family)
print(
    "starting from "
    + (
        f"the last equilibrium of {out_names['family_file']}"
        if from_family
        else (cfg["eq_in"] or "the default surface")
    )
)
aux_setup.change_desc_resolution(eq, cfg)
if do_bootstrap and not (
    # a consistency run's current, which the iteration continues
    isinstance(eq.current, PowerSeriesProfile)
    and bool(np.any(np.asarray(eq.c_l) != 0))
):
    # a current the iteration can set: the full power series, zero to start
    eq.current = free_current(eq)
aux_setup.solve_tight(eq, cfg)
eq_start = eq.copy()

# fixed throughout, and the optimiser's: from the family's first equilibrium
normalization = {"n0": cfg["n0_norm"], **field_norm_from_eq(eqs[0])}
print(f"Normalization from the first equilibrium: {normalization}")


def normalized(config):
    return {**config, "Normalization": normalization, "Objective": spec["manta"]}


def transport_on(e, config):
    """MaNTA on equilibrium e: yancc's geometry and the ITG proxy from it."""
    yw = yancc_data.from_eq(
        yancc_rho, eq=e, nt=yancc_ntheta, nz=yancc_nzeta, **yancc_res
    )
    builder = make_itg_builder(
        st_config,
        e,
        rho_upper,
        rho=itg_rho_at_nodes(points),
        alpha=itg_field_lines(cfg["itg_field_lines"]),
        gate_width=cfg["itg_gate_width"],
    )
    return StellaratorTransport(
        normalized(config), yancc_wrapper=yw, itg=itg_at(builder, e.params_dict)
    )


def desc_pressure_at_nodes(e):
    return np.asarray(e.pressure(NODE_GRID)).ravel()


def rel_change(new, old):
    """|new - old| over the larger of |new| and |old|; zero when both are
    (the test flux carries no bootstrap current, and 0/0 would read as never
    converged)."""
    scale = max(np.linalg.norm(new), np.linalg.norm(old))
    return 0.0 if scale == 0 else float(np.linalg.norm(new - old) / scale)


if jax.process_index() == 0:
    with open(eq_name + stage_tag + "_fixed_point_config.json", "w") as f:
        json.dump({"name": run_label, **cfg}, f, indent=2)

# --- MaNTA's starting state -------------------------------------------------
if aux_setup.accepted_state_exists(cfg):
    restart = out_names["acc_restart"]
    print(f"MaNTA restarts from {restart}")
else:
    print("no accepted MaNTA state: a fresh target-ramped solve")
    aux_setup.ramp_solve(cfg, st_config, nodes, lambda c: transport_on(eq_start, c))
    restart = out_names["acc_restart"]

# --- the iteration --------------------------------------------------------
family = [eq_start.copy()]
history = {"G": [], "dp": [], "djb": [], "p_mismatch": [], "jb_mismatch": []}
p_prev = jb_prev = None
converged = False
for k in range(1, fp["max_iter"] + 1):
    print(f"\n=========== fixed point iteration {k}/{fp['max_iter']} ===========")
    out = f"{fname}_fp{k}"
    st = transport_on(
        eq,
        {
            "Stellarator": st_config,
            "Solver": {
                **initial_solver_config,
                "OutputFilename": out,
                "restart": True,
                "RestartFile": restart,
            },
        },
    )
    if not bool(st.run()):
        raise RuntimeError(f"MaNTA did not converge at fixed point iteration {k}")
    restart = out + ".restart.nc"

    G = float(np.ravel(st.G()[0])[0])
    p = np.asarray(st.getPressure()).ravel() if do_pressure else None
    jb = np.asarray(st.getBootstrapCurrent()).ravel() if do_bootstrap else None
    dp = rel_change(p, p_prev) if do_pressure and p_prev is not None else np.nan
    djb = rel_change(jb, jb_prev) if do_bootstrap and jb_prev is not None else np.nan
    history["G"].append(G)
    history["dp"].append(dp)
    history["djb"].append(djb)
    print(
        f"{spec['label']} G = {G:.6e}; MaNTA's change since the last iteration: "
        f"pressure {dp:.3e}, <J.B> {djb:.3e}"
    )
    # MaNTA has barely moved since the equilibrium was last set from it: the
    # equilibrium is the one this state came from, so the pair is consistent
    if k > 1 and all(
        c < fp["tol"]
        for c, on in ((dp, do_pressure), (djb, do_bootstrap))
        if on
    ):
        converged = True
        history["p_mismatch"].append(np.nan)
        history["jb_mismatch"].append(np.nan)
        print(f"converged: every change below {fp['tol']:g}")
        break
    p_prev, jb_prev = p, jb

    # DESC's new profiles, relaxed towards MaNTA's
    if do_pressure:
        p_target = relax * p + (1 - relax) * desc_pressure_at_nodes(eq)
        rho_edge, p_edge = linear_edge(points_np[-1], p_target[-1])
        eq.pressure, misfit = fit_even_pressure(points_np, p_target, rho_edge, p_edge)
        print(f"pressure fit to rho^16: rms {misfit:.2e} of peak")
    if do_bootstrap:
        jb_target = relax * jb + (1 - relax) * JdotB_at(eq, points_np)
        for _ in range(fp["current_steps"]):
            eq.c_l = current_from_JdotB(
                eq, jb_target, points_np, bc_rho_min, bc_rho_max
            )
            aux_setup.solve_tight(eq, cfg)
    else:
        aux_setup.solve_tight(eq, cfg)

    p_mis = (
        rel_change(p_target, desc_pressure_at_nodes(eq)) if do_pressure else np.nan
    )
    jb_keep = (points_np >= bc_rho_min) & (points_np <= bc_rho_max)
    jb_mis = (
        rel_change(jb_target[jb_keep], JdotB_at(eq, points_np)[jb_keep])
        if do_bootstrap
        else np.nan
    )
    history["p_mismatch"].append(p_mis)
    history["jb_mismatch"].append(jb_mis)
    print(f"DESC against its targets: pressure {p_mis:.3e}, <J.B> {jb_mis:.3e}")

    family.append(eq.copy())
    if jax.process_index() == 0:
        # every iterate as it comes, so a crash keeps what was reached;
        # unpacked, since a single list is read as input dicts
        EquilibriaFamily(*family).save(fp_file)
        np.savez(fp_history, converged=converged, **history)

if not converged:
    print(f"\nnot converged in {fp['max_iter']} iterations")

if jax.process_index() == 0:
    np.savez(fp_history, converged=converged, **history)
    os.makedirs("figs", exist_ok=True)
    fig, (ax_c, ax_g) = plt.subplots(1, 2, figsize=(10, 4))
    it = np.arange(1, len(history["G"]) + 1)
    for key, label in (("dp", "pressure"), ("djb", r"$\langle J\cdot B\rangle$")):
        v = np.asarray(history[key])
        if np.any(np.isfinite(v)):
            ax_c.semilogy(it, v, "o-", label=f"MaNTA's {label} change")
    ax_c.axhline(fp["tol"], color="k", ls=":", label="tol")
    ax_c.set_xlabel("iteration")
    ax_c.legend()
    ax_g.plot(it, history["G"], "o-")
    ax_g.set_xlabel("iteration")
    ax_g.set_ylabel(f"{spec['label']} $G$")
    fig.tight_layout()
    fig.savefig("figs/" + eq_name + stage_tag + "_fixed_point.png", dpi=200)
    print(f"equilibria in {fp_file}, history in {fp_history}")

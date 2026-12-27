"""How close the transported ion temperature gradient sits to the NN ITG
threshold, on the first and last equilibrium of a desc-optimize.py run.

    python compare_itg_gb.py <name> [stage] [--configs FILE] [--run-dir DIR]

The run is a configuration of the configs file (paper/configs.py by
default), as desc-optimize.py runs it: its physics, normalisation (n0_norm,
and a and B0 from the family's first equilibrium), MaNTA grid and solver,
yancc's resolution and the ITG field lines. Its family,
<eq_name>_all_equilibria.h5, is read from --run-dir (default here).

For each equilibrium, the MaNTA state the optimisation itself saved: for
the first, stellarator_opt<eq_name>_initial.nc (the optimiser's first solve);
for the last, the last slice of stellarator_opt<eq_name>_acc.nc (the last
accepted point), both from --run-dir. A run made before desc-optimize.py kept
_initial.nc, and --recompute, solve instead: a fresh MaNTA transport solve
with the run's own configuration (target-ramped, as the optimiser's first
solve). Then at each radius

  a/L_T       = -dTi/drho / Ti            the transported gradient
  a/L_T,crit  where the network's raw Q reaches Q_floor -- below it the
              floor="subtract" flux w softplus((Q - Q_floor)/w) is ~0
  Q/Q_gB      the normalised flux at the transported gradient

"Near marginal" is a/L_T just above a/L_T,crit.

CAVEAT: a/L_T,crit is the *first* a/L_T in the scan where the floored flux
reaches w ln 2. On the doubled-NBI run's final equilibrium the network's Q was
already above that at a/L_T = 0 inside rho ~ 0.9, yet only 0.01-0.04 at the
transported gradient: Q(a/L_T) is not monotonic at small gradients there, and
the first-crossing threshold reads as 0. Plot Q against a/L_T at a few radii
before trusting the critical-gradient column.

A fresh solve's output (stellarator_optmarginal_<eq_name>_<Initial|Optimized>*)
goes to the working directory, never over the run's own; the figure to
figs/<eq_name>_compare_itg_gb.pdf. The test flux follows the configuration's
test_flux.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import base_config

p = argparse.ArgumentParser(
    description=__doc__.split("\n\n")[0],
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
p.add_argument("name", help="a desc-optimize.py configuration, NAME or NAME:STAGE")
p.add_argument("index", nargs="?", type=int, help="the stage of a staged entry")
p.add_argument("--configs", help="the configs file (default paper/configs.py)")
p.add_argument("--run-dir", default=".", help="where the run's outputs are")
p.add_argument(
    "--recompute",
    action="store_true",
    help="solve MaNTA afresh on both equilibria instead of reading the run's "
    "saved states",
)
args = p.parse_args()

if args.configs:
    base_config.use_configs(args.configs)
name, index = (
    base_config.split_name(args.name) if args.index is None else (args.name, args.index)
)
cfg = base_config.get_config(name, index)
if not cfg["use_itg"]:
    sys.exit(f"{args.name} runs without the ITG term (use_itg)")
base_config.apply_test_flux(cfg)

import numpy as np
import jax
import jax.numpy as jnp
import desc.io
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import paper_style
from netCDF4 import Dataset

import aux_setup
from config import field_norm_from_eq
from config import StellaratorConfig, StellaratorParams, normalization_args
from itg_wrapper import (
    A_OVER_LT_RANGE,
    itg_at,
    itg_field_lines,
    itg_rho_at_nodes,
    make_itg_builder,
)
from manta.jax import State
from stellarator_multichannel import StellaratorTransport
from stellarator_state import StellaratorState
from yancc_wrapper import yancc_data

out = aux_setup.outputs(cfg)
eq_name = out["eq_name"]
family = os.path.join(args.run_dir, out["family_file"])
if not os.path.exists(family):
    sys.exit(f"{args.name}: no {family} (see --run-dir)")
fam = desc.io.load(family)
eq_init = fam[0]
eq_final = fam[-1]
print(f"{args.name}: {family}")

st_config = aux_setup.stellarator_config(cfg)
rho_upper = cfg["grid"]["rho_upper"]
nodes, points = aux_setup.grid(cfg)
yancc_rho = jnp.array(points)
yancc_ntheta, yancc_nzeta, yancc_res = aux_setup.yancc_settings(cfg)
# the optimiser's normalisation, from the family's first equilibrium
normalization = {"n0": cfg["n0_norm"], **field_norm_from_eq(eq_init)}
# the state the optimiser's first solve saw, not the family's raw first
# member (loosely solved, at the surface's own resolution: a noisy geometry)
eq_init = aux_setup.optimiser_start(eq_init, cfg, points)
objective = base_config.objective_spec(cfg)["manta"]
itg_alpha = itg_field_lines(cfg["itg_field_lines"])


def normalized(config):
    return {**config, "Normalization": normalization, "Objective": objective}


# MaNTA's own physics nodes, where its solution is defined and where the
# ITG table has its knots (itg_rho_at_nodes): between knots the interpolant's
# slope rule switches branch and the flux is not the one the solve saw
rho = yancc_rho
aLT_scan = jnp.linspace(*A_OVER_LT_RANGE, 291)


# what StellaratorState needs of the physics; a solve's own params are these
params = StellaratorParams(
    StellaratorConfig(rhoUpper=rho_upper, **st_config),
    **normalization_args(normalization),
)
# the states the optimisation saved: its first solve, and its last accepted
saved = {
    "Initial": os.path.join(args.run_dir, out["fname"] + "_initial.nc"),
    "Optimized": os.path.join(args.run_dir, out["fname"] + "_acc.nc"),
}


def solve(eq, name):
    yw = yancc_data.from_eq(
        yancc_rho, eq=eq, nt=yancc_ntheta, nz=yancc_nzeta, **yancc_res
    )
    itg_builder = make_itg_builder(
        st_config, eq, rho_upper, rho=itg_rho_at_nodes(points),
        alpha=itg_alpha,
        gate_width=cfg["itg_gate_width"],
    )
    itg = itg_at(itg_builder, eq.params_dict)
    nc_file = saved[name]
    if os.path.exists(nc_file) and not args.recompute:
        print(f"{name}: the run's saved state, {nc_file}", flush=True)
    else:
        if not args.recompute:
            print(f"{name}: no {nc_file}; solving", flush=True)
        # the run's first solve, target-ramp and all, under names of its own
        # so the run's _acc state is never touched
        run_cfg = {**cfg, "eq_name": f"marginal_{eq_name}_{name}"}
        aux_setup.ramp_solve(
            run_cfg,
            st_config,
            nodes,
            lambda c: StellaratorTransport(normalized(c), yancc_wrapper=yw, itg=itg),
        )
        print(f"{name}: solve converged", flush=True)
        nc_file = aux_setup.outputs(run_cfg)["fname"] + "_acc.nc"

    r = np.asarray(rho)
    with Dataset(nc_file) as data:
        x = np.asarray(data.variables["x"][:])

        def at(group, var):
            return np.interp(r, x, np.asarray(data.groups[group].variables[var][-1, :]))

        # the variables in MaNTA's order: [n, Ti, Te] with the density
        # evolving, else the ion energy alone
        groups = (
            ["Density", "IonEnergy", "ElectronEnergy"]
            if cfg["evolve_density"]
            else ["IonEnergy"]
        )
        u = np.stack([at(g, "u") for g in groups], 1)
        q = np.stack([at(g, "q") for g in groups], 1)
        if not cfg["evolve_density"]:
            aux = np.zeros((len(r), 0))
        elif "Er" in data.groups:
            aux = at("Er", "u")[:, None]
        else:
            aux = np.interp(r, x, np.asarray(data.variables["Er"][-1, :]))[:, None]

    _, vp, vpp = yw.get_fields_at_rho(rho)
    z = jnp.zeros(u.shape)
    state = State(jnp.asarray(u), jnp.asarray(q), z, z, jnp.asarray(aux), [])
    s = StellaratorState.from_state_vmap(state, rho, vp, vpp, params)
    aLT = -s.dTidrho / s.Ti
    aLn = -s.dndrho / s.n

    Q = jax.vmap(itg.normalized_heat_flux)(rho, aLT, aLn)
    # threshold: the floored flux equals w ln 2 exactly where Q_nn = Q_floor
    q_thr = float(itg.floor_width) * np.log(2.0)
    Qscan = jax.vmap(
        lambda r, ln: jax.vmap(lambda lt: itg.normalized_heat_flux(r, lt, ln))(aLT_scan)
    )(rho, aLn)
    Qscan = np.asarray(Qscan)
    crit = np.full(len(rho), np.nan)
    for i in range(len(rho)):
        above = np.nonzero(Qscan[i] >= q_thr)[0]
        if len(above) and above[0] > 0:
            j = above[0]
            a0, a1 = float(aLT_scan[j - 1]), float(aLT_scan[j])
            q0, q1 = Qscan[i, j - 1], Qscan[i, j]
            crit[i] = a0 + (q_thr - q0) * (a1 - a0) / (q1 - q0)
        elif len(above):
            crit[i] = float(aLT_scan[0])
    return dict(Ti=np.asarray(s.Ti), aLT=np.asarray(aLT), crit=crit, Q=np.asarray(Q))


res = {"Initial": solve(eq_init, "Initial"), "Optimized": solve(eq_final, "Optimized")}

for name, r in res.items():
    print(f"\n=== {name} ===")
    print("  rho    Ti     a/L_T  a/L_T,crit  ratio   Q/Q_gB")
    for i in range(0, len(rho), 3):
        ratio = r["aLT"][i] / r["crit"][i] if np.isfinite(r["crit"][i]) else np.nan
        print(
            f"  {float(rho[i]):.3f}  {r['Ti'][i]:.3f}  {r['aLT'][i]:6.2f}  "
            f"{r['crit'][i]:9.2f}  {ratio:6.2f}  {r['Q'][i]:8.3f}"
        )

paper_style.use()
fig, axs = plt.subplots(1, 2, figsize=(5, 2.5))
for (name, r), style in zip(
    res.items(), [paper_style.INITIAL, paper_style.final(cfg)]
):
    axs[0].plot(rho, r["Ti"], label=name, **style)
    axs[1].semilogy(rho, r["Q"], label=name, **style)
axs[0].set_ylabel(r"$T_i (keV)$")
axs[1].set_ylabel(r"$Q_i / Q_{GB}$")
for a in axs:
    a.set_xlabel(r"$\rho$")
    a.legend(fontsize=7)
fig.tight_layout()
os.makedirs("figs", exist_ok=True)
fig.savefig(f"figs/{eq_name}_compare_itg_gb.pdf", dpi=500)
print(f"wrote figs/{eq_name}_compare_itg_gb.pdf")

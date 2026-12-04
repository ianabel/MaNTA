"""Sweep one boundary mode and compare the adjoint gradient of a MaNTA
objective with a finite difference of the objective along the sweep.

    python sweep_boundary_mode.py <name> [stage] [--configs FILE]
        [--eq W7-X | --eq FILE[:INDEX]] [--objective aux_power]
        [--mode R:1:1 --mode Z:0:1 ...] [--frac 0.1] [--npts 10]

The physics, normalisation, MaNTA grid and solver, yancc resolution, ITG term
and objective are the configuration's, as desc-optimize.py builds them (a
configs file, paper/configs.py by default), so any objective.function works
-- aux_power, stored_energy, ... -- and --objective overrides it. The
equilibrium is the configuration's starting one (eq_in, or the default
surface), or --eq: a desc.examples name or a DESC file, a family's member
INDEX (default its last). Its pressure is replaced by the zero profile the
optimiser starts from, as desc-optimize.py does.

Each --mode is R or Z, then M and N, of the boundary (Rb_lmn / Zb_lmn). For
each, the mode is swept over +/- frac of its value (or +/- frac when it is
zero) in npts points. At every point the equilibrium is re-solved under
ForceBalance (DESC's ProximalProjection, as in the optimisation), MaNTA is
solved from the accepted state, and both the value -- compute_scaled -- and
the adjoint directional derivative along the mode -- jvp_scaled -- are taken.
The finite difference is np.gradient of the values over the sweep. The
primal solves run to --step-tol (default 1e-3) rather than the optimiser's
0.33, since a sweep may change G by only ~1e-4 relative.

Checked under the test flux on the default surface, R(1,1) +/- 0.1, three
points: stored_energy's adjoint agrees with the finite difference to 2.7%,
aux_power's to 8% (it was ~7x off until dScalarG_dp differentiated the
target profile rather than the initial one).

What is plotted is the residual DESC minimises, before the optimiser's
scale: G for an objective minimised, 1 / G for one maximised.

Outputs, in the working directory, under sweep_<eq_name> (MaNTA's files are
stellarator_optsweep_<eq_name>*, never the run's own):

    figs/sweep_<eq_name>_<tag>_<R|Z><M>_<N>.pdf   value and gradient
    sweep_<eq_name>_<tag>_<R|Z><M>_<N>.npz        the numbers

where tag is the --eq name (or "start") and the objective. Expensive: two
MaNTA solves (primal and adjoint) and an equilibrium solve per point. Run
it where the optimisation runs.
"""

import argparse
import os
import sys

import base_config

p = argparse.ArgumentParser(
    description=__doc__.split("\n\n")[0],
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
p.add_argument("name", help="a desc-optimize.py configuration, NAME or NAME:STAGE")
p.add_argument("index", nargs="?", type=int, help="the stage of a staged entry")
p.add_argument("--configs", help="the configs file (default paper/configs.py)")
p.add_argument(
    "--eq",
    help="a desc.examples name, or a DESC file[:index] (default: the "
    "configuration's starting equilibrium)",
)
p.add_argument(
    "--objective",
    help="override objective.function (aux_power, stored_energy, fusion_power, "
    "triple_product, itg_flux)",
)
p.add_argument(
    "--mode",
    action="append",
    help="R:M:N or Z:M:N, repeatable (default R:1:1)",
)
p.add_argument("--frac", type=float, default=0.1, help="sweep +/- this fraction")
p.add_argument("--npts", type=int, default=10, help="points in each sweep")
p.add_argument(
    "--step-tol",
    type=float,
    default=1e-3,
    help="MaNTA's SteadyStateStepTolerance for the sweep's solves (default 1e-3; "
    "the optimiser's 0.33 leaves G noisier than a sweep's changes in it)",
)
args = p.parse_args()

if args.configs:
    base_config.use_configs(args.configs)
name, index = (
    base_config.split_name(args.name) if args.index is None else (args.name, args.index)
)
cfg = base_config.get_config(name, index)
if args.objective:
    if args.objective not in base_config.OBJECTIVES:
        sys.exit(f"--objective {args.objective}: one of {sorted(base_config.OBJECTIVES)}")
    cfg["objective"]["function"] = args.objective
base_config.apply_test_flux(cfg)
cfg["manta"]["SteadyStateStepTolerance"] = args.step_tol

modes = []
for m in args.mode or ["R:1:1"]:
    try:
        which, M, N = m.split(":")
        assert which in ("R", "Z")
        modes.append((which, int(M), int(N)))
    except (ValueError, AssertionError):
        sys.exit(f"--mode {m!r}: R:M:N or Z:M:N")

spec = base_config.objective_spec(cfg)
maximise = spec["sense"] == "max"

import desc
import desc.io
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yancc
from desc.equilibrium import EquilibriaFamily
from desc.objectives import (
    ForceBalance,
    ObjectiveFromUser,
    ObjectiveFunction,
)
from desc.optimize._constraint_wrappers import ProximalProjection
from desc.profiles import SplineProfile

import aux_setup
from config import field_norm_from_eq
from itg_wrapper import itg_at, itg_field_lines, itg_rho_at_nodes, make_itg_builder, with_itg
from objective import ObjectiveFromUserWithParams, make_objective
from stellarator_multichannel import StellaratorTransport
from yancc_wrapper import yancc_data

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

# the sweep's own names, so the run's files are never touched
cfg = {**cfg, "eq_name": f"sweep_{cfg['eq_name']}"}
eq_name = cfg["eq_name"]

rho_upper = cfg["grid"]["rho_upper"]
nodes, points = aux_setup.grid(cfg)
st_config = aux_setup.stellarator_config(cfg)
yancc_ntheta, yancc_nzeta, yancc_res = aux_setup.yancc_settings(cfg)
yancc_rho = jnp.array(points)

# --- the equilibrium -------------------------------------------------------
pressure_rho = jnp.concatenate([jnp.zeros(1), yancc_rho, jnp.ones(1)])
desc_pressure = SplineProfile(jnp.zeros_like(pressure_rho), pressure_rho)
if args.eq is None:
    _, eq = aux_setup.starting_equilibrium(cfg, desc_pressure, from_family=False)
    eq_tag = "start"
else:
    path, _, idx = args.eq.partition(":")
    if os.path.exists(path):
        loaded = desc.io.load(path)
        if hasattr(loaded, "__len__"):
            loaded = loaded[int(idx) if idx else -1]
        eq_tag = os.path.splitext(os.path.basename(path))[0] + (f"{idx}" if idx else "")
    else:
        loaded = desc.examples.get(path)
        eq_tag = path
    eq = loaded.copy()
eq.pressure = desc_pressure
aux_setup.change_desc_resolution(eq, cfg)
aux_setup.solve_tight(eq, cfg)
tag = f"{eq_tag}_{cfg['objective']['function']}"

normalization = {"n0": cfg["n0_norm"], **field_norm_from_eq(eq)}


def normalized(config):
    return {**config, "Normalization": normalization, "Objective": spec["manta"]}


yancc_wrapper = yancc_data.from_eq(
    yancc_rho, eq=eq, nt=yancc_ntheta, nz=yancc_nzeta, **yancc_res
)
itg_builder = make_itg_builder(
    st_config,
    eq,
    rho_upper,
    rho=itg_rho_at_nodes(points),
    alpha=itg_field_lines(cfg["itg_field_lines"]),
    gate_width=cfg["itg_gate_width"],
)

# --- the accepted state the sweep's solves restart from -------------------
st = aux_setup.ramp_solve(
    cfg,
    st_config,
    nodes,
    lambda c: StellaratorTransport(
        normalized(c),
        yancc_wrapper=yancc_wrapper,
        itg=itg_at(itg_builder, eq.params_dict),
    ),
)
G0 = float(np.ravel(st.G()[0])[0])
r0 = 1.0 / G0 if maximise else G0
print(f"{spec['label']} at the start: G = {G0:.6e}")

manta_objective = make_objective(
    normalized(
        {
            "Stellarator": st_config,
            "Solver": aux_setup.objective_solver_config(cfg, nodes),
            "PressureObjectives": False,
            "BootstrapObjectives": False,
        }
    ),
    yancc_res=yancc_res,
    normalization=normalization,
    failure_value=(1.0 / (1e3 * r0)) if maximise else 1e3 * r0,
)


def objective_from_user_fun(grid, data, params=None):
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

    g = manta_objective(with_itg((fields, Vp, Vpp), itg_builder, params), grid)[0]
    return jnp.ravel(1.0 / g if maximise else g)


yancc_desc_grid = desc.grid.LinearGrid(
    rho=yancc_rho, theta=yancc_ntheta, zeta=yancc_nzeta, NFP=eq.NFP
)
objective = ObjectiveFunction(
    [
        (ObjectiveFromUserWithParams if itg_builder is not None else ObjectiveFromUser)(
            objective_from_user_fun,
            eq,
            target=0.0,
            weight=1.0,
            grid=yancc_desc_grid,
            deriv_mode="rev",
        )
    ]
)
objective.build(use_jit=False)
obj = ProximalProjection(objective, ObjectiveFunction([ForceBalance(eq=eq)]), eq)
obj.build()
x0 = obj.x(eq)

os.makedirs("figs", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 12})

for which, M, N in modes:
    key = f"{which}b_lmn"
    basis = eq.surface.R_basis if which == "R" else eq.surface.Z_basis
    idx = basis.get_idx(L=0, M=M, N=N, error=False)
    if idx is False or np.size(idx) == 0:
        print(f"{which}({M},{N}): not a mode of this boundary; skipped")
        continue
    idx = int(np.atleast_1d(idx)[0])
    v0 = float(getattr(eq, key)[idx])
    # the mode's place in ProximalProjection's state: after every argument
    # ahead of it (c_l included -- see scan_eq_ambipolar.py)
    j = sum(eq.dimensions[a] for a in obj._args[: obj._args.index(key)]) + idx
    assert np.isclose(float(x0[j]), v0), (j, float(x0[j]), v0)

    half = args.frac * abs(v0) if v0 != 0 else args.frac
    sweep = np.linspace(v0 - half, v0 + half, args.npts)
    tangent = jnp.zeros(obj.dim_x).at[j].set(1.0)
    values, grads = [], []
    for i, v in enumerate(sweep):
        print(f"--- {which}({M},{N}) point {i + 1}/{len(sweep)}: {v:.6e}", flush=True)
        x = x0.at[j].set(v)
        values.append(float(np.ravel(obj.compute_scaled(x))[0]))
        grads.append(float(np.ravel(obj.jvp_scaled(tangent, x))[0]))
    values, grads = np.array(values), np.array(grads)
    fd = np.gradient(values, sweep)

    stem = f"sweep_{eq_name[len('sweep_'):]}_{tag}_{which}{M}_{N}"
    np.savez(
        stem + ".npz", sweep=sweep, value=values, adjoint=grads, fd=fd, v0=v0,
        G0=G0, sense=spec["sense"], objective=cfg["objective"]["function"],
    )
    lab = rf"${which}^b_{{{M},{N}}}$"
    fig, ax = plt.subplots(1, 2)
    ax[0].plot(sweep, values, "o-", color="r")
    ax[0].set_ylabel(r"$1/G$" if maximise else r"$G$")
    ax[1].plot(sweep, fd, "ro", label="FD")
    ax[1].plot(sweep, grads, "bx", label="Adjoints")
    ax[1].set_ylabel(r"$d(1/G)/d$" + lab if maximise else r"$dG/d$" + lab)
    ax[1].legend()
    for a in ax:
        a.set_xlabel(lab)
        a.axvline(v0, color="k", linestyle="--")
        a.set_box_aspect(1)
    fig.tight_layout()
    fig.set_figwidth(5.0)
    fig.set_figheight(3.0)
    fig.savefig(f"figs/{stem}.pdf", dpi=500)
    plt.close(fig)
    # interior points only: np.gradient is one-sided at the ends
    inner = slice(1, -1)
    rel = np.abs(grads[inner] - fd[inner]) / np.maximum(np.abs(fd[inner]), 1e-300)
    print(
        f"{which}({M},{N}): adjoint vs FD, median relative difference "
        f"{np.median(rel):.2e} (max {rel.max():.2e}); figs/{stem}.pdf",
        flush=True,
    )

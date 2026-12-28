"""Sweep one boundary mode and compare the adjoint gradient of a MaNTA
objective with a finite difference of the objective along the sweep.

    python sweep_boundary_mode.py <name> [stage] [--configs FILE]
        [--eq W7-X | --eq FILE[:INDEX]] [--objective aux_power]
        [--mode R:1:1 --mode Z:0:1 ...] [--frac 0.1] [--npts 10] [--fd-step H]

The physics, normalisation, MaNTA grid and solver, yancc resolution, ITG term
and objective are the configuration's, as desc-optimize.py builds them (a
configs file, paper/configs.py by default), so any objective.function works
-- aux_power, stored_energy, ... -- and --objective overrides it. The
equilibrium is the configuration's starting one (eq_in, or the default
surface), or --eq: a desc.examples name or a DESC file, a family's member
INDEX (default its last). Its pressure is replaced by the zero profile the
optimiser starts from, as desc-optimize.py does.

Each --mode is R or Z, then M and N, of the boundary (Rb_lmn / Zb_lmn). For
each, the mode is swept over +/- frac of its value (or +/- frac metres when it
is zero, as all but R(0,0), R(1,0) and R(0,1) are on the default surface) in npts
points, outwards from the start on each side. At every point the equilibrium is re-solved under
ForceBalance (DESC's ProximalProjection, as in the optimisation), MaNTA is
solved from the accepted state, and both the value -- compute_scaled -- and
the adjoint directional derivative along the mode -- jvp_scaled -- are taken.
The finite difference is np.gradient of the values over the sweep, whose own
error is the sweep's spacing squared, or with --fd-step H a central difference
at every point, H times the mode's value either side (two more equilibrium and
MaNTA solves a point). A point whose MaNTA solve fails is left out. The
primal solves run to --step-tol, by default 1e-3 rather than the optimiser's
0.33, since a sweep may change G by only ~1e-4 relative; with the ITG flux, whose
solves do not reach that, to the optimiser's, so take a wider --fd-step there.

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

paper/scan.py runs these sweeps with and without the ITG flux and density
evolution, through the functions below. Nothing heavy is imported at the top:
the test flux is chosen from the environment when stellarator_multichannel is.
"""

import argparse
import os
import shutil
import sys
from types import SimpleNamespace

import numpy as np

import base_config


def parse_mode(text):
    """("R" or "Z", M, N) of "R:M:N"."""
    try:
        which, M, N = text.split(":")
        assert which in ("R", "Z")
        return which, int(M), int(N)
    except (ValueError, AssertionError):
        sys.exit(f"--mode {text!r}: R:M:N or Z:M:N")


def load_equilibrium(cfg, spec=None):
    """(equilibrium, a tag for file names): the configuration's starting one, or
    `spec`'s -- a desc.examples name or FILE[:INDEX] -- at zero pressure and
    desc.resolution, solved."""
    import stellarator_multichannel  # noqa: F401  before anything on a device
    import desc
    import desc.io
    import jax.numpy as jnp
    from desc.profiles import SplineProfile

    import aux_setup

    _, points = aux_setup.grid(cfg)
    rho = jnp.concatenate([jnp.zeros(1), jnp.array(points), jnp.ones(1)])
    pressure = SplineProfile(jnp.zeros_like(rho), rho)
    if spec is None:
        _, eq = aux_setup.starting_equilibrium(cfg, pressure, from_family=False)
        tag = "start"
    else:
        path, _, idx = spec.partition(":")
        if os.path.exists(path):
            loaded = desc.io.load(path)
            if hasattr(loaded, "__len__"):
                loaded = loaded[int(idx) if idx else -1]
            tag = os.path.splitext(os.path.basename(path))[0] + (f"{idx}" if idx else "")
        else:
            loaded = desc.examples.get(path)
            tag = path
        eq = loaded.copy()
    eq.pressure = pressure
    aux_setup.change_desc_resolution(eq, cfg)
    aux_setup.solve_tight(eq, cfg)
    return eq, tag


def build(cfg, eq):
    """The configuration's objective on eq under ForceBalance, MaNTA solved and
    its accepted state written, under names from cfg["eq_name"]."""
    import stellarator_multichannel  # noqa: F401  before anything on a device
    import desc
    import jax
    import jax.numpy as jnp
    import yancc
    from desc.objectives import ForceBalance, ObjectiveFromUser, ObjectiveFunction
    from desc.optimize._constraint_wrappers import ProximalProjection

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
    from stellarator_multichannel import StellaratorTransport
    from yancc_wrapper import yancc_data

    spec = base_config.objective_spec(cfg)
    maximise = spec["sense"] == "max"
    nodes, points = aux_setup.grid(cfg)
    st_config = aux_setup.stellarator_config(cfg)
    yancc_ntheta, yancc_nzeta, yancc_res = aux_setup.yancc_settings(cfg)
    yancc_rho = jnp.array(points)
    normalization = {"n0": cfg["n0_norm"], **field_norm_from_eq(eq)}

    def normalized(config):
        return {**config, "Normalization": normalization, "Objective": spec["manta"]}

    yancc_wrapper = yancc_data.from_eq(
        yancc_rho, eq=eq, nt=yancc_ntheta, nz=yancc_nzeta, **yancc_res
    )
    itg_builder = make_itg_builder(
        st_config,
        eq,
        cfg["grid"]["rho_upper"],
        rho=itg_rho_at_nodes(points),
        alpha=itg_field_lines(cfg["itg_field_lines"]),
        gate_width=cfg["itg_gate_width"],
    )

    # the accepted state the sweep's solves restart from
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
    failed = 1e3 * r0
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
        failure_value=1.0 / failed if maximise else failed,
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
            (
                ObjectiveFromUserWithParams
                if itg_builder is not None
                else ObjectiveFromUser
            )(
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
    # every solve restarts from the accepted state, which each gradient moves to
    # its own point: a copy of the start's, for sweep_mode to go back to
    accepted = aux_setup.outputs(cfg)["acc_restart"]
    start = accepted.replace("_acc.", "_start.")
    shutil.copy(accepted, start)
    return SimpleNamespace(
        eq=eq,
        obj=obj,
        x0=obj.x(eq),
        spec=spec,
        G0=G0,
        failed=failed,
        accepted=accepted,
        start=start,
    )


def sweep_mode(problem, which, M, N, frac=0.1, npts=10, fd_step=None):
    """The residual, its adjoint derivative and its finite difference along one
    boundary mode: {"sweep", "value", "adjoint", "fd", "v0", ...}, NaN where a
    MaNTA solve failed. None if the boundary does not have the mode."""
    import jax.numpy as jnp

    eq, obj, x0 = problem.eq, problem.obj, problem.x0
    key = f"{which}b_lmn"
    basis = eq.surface.R_basis if which == "R" else eq.surface.Z_basis
    idx = basis.get_idx(L=0, M=M, N=N, error=False)
    if idx is False or np.size(idx) == 0:
        print(f"{which}({M},{N}): not a mode of this boundary; skipped")
        return None
    idx = int(np.atleast_1d(idx)[0])
    v0 = float(getattr(eq, key)[idx])
    # the mode's place in ProximalProjection's state: after every argument
    # ahead of it (c_l included -- see scan_eq_ambipolar.py)
    j = sum(eq.dimensions[a] for a in obj._args[: obj._args.index(key)]) + idx
    assert np.isclose(float(x0[j]), v0), (j, float(x0[j]), v0)

    scale = abs(v0) if v0 != 0 else 1.0
    sweep = np.linspace(v0 - frac * scale, v0 + frac * scale, npts)
    tangent = jnp.zeros(obj.dim_x).at[j].set(1.0)

    def value(v):
        g = float(np.ravel(obj.compute_scaled(x0.at[j].set(v)))[0])
        # compute_scaled of one row is the residual, so a failed solve's is this:
        # compared for equality, since past ignition G and it are negative
        if np.isfinite(g) and not np.isclose(g, problem.failed, rtol=1e-3, atol=0.0):
            return g
        print(f"{which}({M},{N}) = {v:.6e}: MaNTA did not converge; left out")
        return np.nan

    values, grads, fd = (np.full(npts, np.nan) for _ in range(3))
    # outwards from the starting value on each side, so that every solve restarts
    # from a neighbour's state: with the ITG flux a jump to the far end can fail
    below = [i for i in reversed(range(npts)) if sweep[i] <= v0]
    above = [i for i in range(npts) if sweep[i] > v0]
    for k, i in enumerate(below + above):
        if k in (0, len(below)):
            shutil.copy(problem.start, problem.accepted)
        v = sweep[i]
        print(f"--- {which}({M},{N}) point {k + 1}/{npts}: {v:.6e}", flush=True)
        values[i] = value(v)
        # the gradient restarts from the state the value's solve just wrote, so
        # it goes before the finite difference's and not after a failure
        if np.isfinite(values[i]):
            grads[i] = float(np.ravel(obj.jvp_scaled(tangent, x0.at[j].set(v)))[0])
        if fd_step is not None:
            h = fd_step * scale
            fd[i] = (value(v + h) - value(v - h)) / (2 * h)
    if fd_step is None:
        fd = np.gradient(values, sweep, edge_order=2 if npts > 2 else 1)
    return {
        "sweep": sweep,
        "value": values,
        "adjoint": grads,
        "fd": fd,
        "v0": v0,
        "G0": problem.G0,
        "sense": problem.spec["sense"],
        "objective": problem.spec["function"],
        "fd_step": np.nan if fd_step is None else fd_step,
    }


def agreement(r):
    """(median, max) relative difference of the adjoint from the finite
    difference; without fd_step over the interior points, np.gradient being
    one-sided, and less accurate, at the ends."""
    points = slice(1, -1) if np.isnan(r["fd_step"]) else slice(None)
    a, f = r["adjoint"][points], r["fd"][points]
    ok = np.isfinite(a) & np.isfinite(f)
    if not ok.any():
        return np.nan, np.nan
    rel = np.abs(a[ok] - f[ok]) / np.maximum(np.abs(f[ok]), 1e-300)
    return float(np.median(rel)), float(rel.max())


def plot(r, which, M, N, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # appended, so that nothing in paper/ shadows a module here
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper"))
    import paper_style

    paper_style.use()
    G = "1/G" if r["sense"] == "max" else "G"
    lab = rf"{which}^b_{{{M},{N}}}"
    fig, ax = plt.subplots(1, 2, figsize=(5.0, 2.7), layout="constrained")
    ax[0].plot(r["sweep"], r["value"], "o-", ms=4, color=paper_style.RED)
    ax[0].set_ylabel(f"${G}$")
    gradients(ax[1], r)
    ax[1].set_ylabel(rf"$\partial ({G})/\partial {lab}$" if "/" in G else rf"$\partial {G}/\partial {lab}$")
    ax[1].legend(fontsize=8)
    for a in ax:
        sweep_axis(a, r, lab)
    fig.savefig(path, dpi=500)
    plt.close(fig)


def gradients(ax, r):
    """The finite difference and the adjoint, in the paper's colours."""
    import paper_style

    ax.plot(
        r["sweep"], r["fd"], "o", ms=5, mfc="none", color=paper_style.RED,
        label="Finite difference",
    )
    ax.plot(r["sweep"], r["adjoint"], "x", ms=5, color=paper_style.BLUE, label="Adjoint")


def sweep_axis(ax, r, lab):
    from matplotlib.ticker import MaxNLocator

    ax.set_xlabel(f"${lab}$ (m)")
    ax.axvline(float(r["v0"]), color="0.4", ls=":", lw=1.0, zorder=0)
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.set_box_aspect(1)


def add_sweep_arguments(p):
    """The options paper/scan.py shares."""
    p.add_argument("name", help="a desc-optimize.py configuration, NAME or NAME:STAGE")
    p.add_argument("index", nargs="?", type=int, help="the stage of a staged entry")
    p.add_argument("--configs", help="the configs file (default paper/configs.py)")
    p.add_argument(
        "--eq",
        help="a desc.examples name, or a DESC file[:index] (default: the "
        "configuration's starting equilibrium)",
    )
    p.add_argument(
        "--mode",
        action="append",
        help="R:M:N or Z:M:N, repeatable (default R:1:1)",
    )
    p.add_argument("--frac", type=float, default=0.1, help="sweep +/- this fraction")
    p.add_argument("--npts", type=int, default=10, help="points in each sweep")
    p.add_argument(
        "--fd-step",
        type=float,
        help="a central difference at every point, this fraction of the mode's "
        "value either side (default: np.gradient over the sweep)",
    )
    p.add_argument(
        "--step-tol",
        type=float,
        help="MaNTA's SteadyStateStepTolerance for the sweep's solves (default 1e-3, "
        "since the optimiser's 0.33 can leave G noisier than a sweep's changes in it; "
        "with the ITG flux the configuration's own, which is what its solves reach)",
    )


def configuration(args):
    """The configuration add_sweep_arguments' options name; set_step_tolerance
    once its ITG flux is settled."""
    if args.configs:
        base_config.use_configs(args.configs)
    name, index = (
        base_config.split_name(args.name)
        if args.index is None
        else (args.name, args.index)
    )
    return base_config.get_config(name, index)


def set_step_tolerance(cfg, step_tol):
    """--step-tol, or its default. The ITG network's flux has kinks, at which the
    Newton correction stops shrinking (at ~0.15 on eq_aux_itg_test's grid) and the
    solve cycles: held to 1e-3 it failed even at the state it started from."""
    if step_tol is None and not cfg["use_itg"]:
        step_tol = 1e-3
    if step_tol is not None:
        cfg["manta"]["SteadyStateStepTolerance"] = step_tol


def main():
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_sweep_arguments(p)
    p.add_argument(
        "--objective",
        help="override objective.function (aux_power, stored_energy, fusion_power, "
        "triple_product, itg_flux)",
    )
    args = p.parse_args()

    cfg = configuration(args)
    if args.objective:
        if args.objective not in base_config.OBJECTIVES:
            sys.exit(
                f"--objective {args.objective}: one of {sorted(base_config.OBJECTIVES)}"
            )
        cfg["objective"]["function"] = args.objective
    set_step_tolerance(cfg, args.step_tol)
    base_config.apply_test_flux(cfg)
    modes = [parse_mode(m) for m in args.mode or ["R:1:1"]]
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    name = cfg["eq_name"]
    # the sweep's own names, so the run's files are never touched
    cfg = {**cfg, "eq_name": f"sweep_{name}"}
    eq, eq_tag = load_equilibrium(cfg, args.eq)
    problem = build(cfg, eq)
    os.makedirs("figs", exist_ok=True)
    for which, M, N in modes:
        r = sweep_mode(problem, which, M, N, args.frac, args.npts, args.fd_step)
        if r is None:
            continue
        stem = f"sweep_{name}_{eq_tag}_{cfg['objective']['function']}_{which}{M}_{N}"
        np.savez(stem + ".npz", **r)
        plot(r, which, M, N, f"figs/{stem}.pdf")
        median, worst = agreement(r)
        print(
            f"{which}({M},{N}): adjoint vs FD, median relative difference "
            f"{median:.2e} (max {worst:.2e}); figs/{stem}.pdf",
            flush=True,
        )


if __name__ == "__main__":
    main()

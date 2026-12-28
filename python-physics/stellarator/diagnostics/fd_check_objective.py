"""Finite-difference check of the derivative rules in `objective.py`.

`make_objective`'s custom VJP (mode "rev", what desc-optimize.py uses and the
default here) and custom JVP (`--mode fwd`) contract MaNTA's spatial adjoint
gradient `G_p` with the tangent DESC hands them, after ravelling each node's tangent and prepending
`1 + 2 nzeta + 2 ntheta` zeros. Whether that dot product is the directional
derivative depends on three layouts agreeing element for element:

* the tangent, as DESC's trace actually produces it (which `Field` leaves come
  through as symbolic zeros, i.e. `None`, and are dropped by `ravel_pytree`);
* `G_p`'s explicit columns, `StellaratorAdjointProblem.dgFndp` (the field's
  float leaves, V' and V'' appended);
* `G_p`'s implicit columns, `StellaratorAdjointProblem.ComputePhysicsDerivatives`
  (the `jacrev` over `(field, vp, vpp)`, ravelled as it stands).

A mismatch is a gradient that is wrong but plausible, so this checks it two
ways:

1. `--layout-only` (cheap, no MaNTA solve): traces the real tangent structure
   through a probe with the same `filter_custom_jvp` signature and prints the
   three layouts side by side.
2. The default: for each DESC data quantity, the derivative of the objective
   along a smooth perturbation of that quantity against a central difference.
   With `--pressure` and `--bootstrap` the node pressures and bootstrap
   currents that the consistency terms differentiate are checked as well, each
   as one sum over the nodes with unequal weights, so rows in the wrong order
   show.

The perturbations are applied to DESC's *data* (|B|, B^theta, V_r(r), ...),
and the Fields are rebuilt from it with `yancc_data.from_data`, the same
construction as `objective_from_user_fun` in `desc-optimize.py`. So
the tangent has the structure the optimizer gives it, without differentiating
through DESC itself.

The drift-kinetic solve is replaced by one of dke_sol.py's mocks. `--flux
physical` (the default) reads <|B|>, so |B| and sqrt(g) as well as V' and V'',
and has a bootstrap current, which reads a; `--flux linear`, the one
`desc-optimize.py --test-flux` runs, reads V' and V'' alone. Every other
quantity should give zero. That is what makes it an alignment test: a shifted
tangent puts one quantity's sensitivity on another's row, or the dot product
fails on a shape mismatch. What neither mock reaches is yancc's own derivative:
the adaptive pitch grid, useMDKE, reuseF1. The ITG columns are
fd_check_itg.py's.

Run only with TEST_STELLARATOR=true; --M 4 --N 4 makes it quicker. The
objective the paper's runs optimise, with both consistency terms:

    TEST_STELLARATOR=true PYTHONPATH=$PWD/build/python \\
        python python-physics/stellarator/diagnostics/fd_check_objective.py \\
        --evolve-density --source-scalars --objective HeatingPower \\
        --pressure --bootstrap
"""

import os
import sys

# the stellarator modules (objective, itg_wrapper, config, ...) are one level up
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#
# if os.environ.get("TEST_STELLARATOR") != "true":
#     sys.exit(
#         "fd_check_objective.py: refusing to run without TEST_STELLARATOR=true "
#         "(the real drift-kinetic solve is too expensive for this check)"
#     )
#
import argparse
import tempfile
import time

DATA_NAMES = [
    "B^theta",
    "B^zeta",
    "B_theta",
    "B_zeta",
    "|B|",
    "|B|_t",
    "|B|_z",
    "sqrt(g)",
    "Psi",
    "a",
    "R0",
    "iota",
    "V(r)",
    "V_r(r)",
    "V_rr(r)",
]

# the quantities that vary on a flux surface; the rest are functions of rho or
# numbers
SURFACE_NAMES = DATA_NAMES[:8]

# G when the steady solve fails, and the same as the FFI returns it: a manta
# built without MANTA_FFI_FP64 hands back float32
FAILED = 1e-10


def solve_failed(G):
    return bool(np.isclose(G, FAILED, rtol=1e-6, atol=0.0))




def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--eq", default="precise_QA", help="DESC example name or .h5 path")
    p.add_argument("--cells", type=int, default=4)
    p.add_argument("--degree", type=int, default=2)
    p.add_argument("--M", type=int, default=None, help="DESC grid M (default eq.M_grid)")
    p.add_argument("--N", type=int, default=None, help="DESC grid N (default eq.N_grid)")
    p.add_argument("--keys", default=",".join(DATA_NAMES), help="data quantities to perturb")
    p.add_argument(
        "--eps",
        type=float,
        default=None,
        help="relative perturbation size. Default 1e-4, or 1e-3 where manta's FFI "
        "is float32: G is then good to 6e-8, which 1e-4 makes 6e-4 of a derivative",
    )
    p.add_argument("--tol", type=float, default=1e-3, help="relative agreement required")
    p.add_argument("--ss-tol", type=float, default=1e-10, help="primal SteadyStateTolerance")
    p.add_argument("--evolve-density", action="store_true")
    p.add_argument(
        "--source-scalars",
        action="store_true",
        help="SourceScalars: the particle and heating heights as global scalars "
        "pinned to the content of the target profile",
    )
    p.add_argument(
        "--target-density", type=float, default=0.5,
        help="nTarget, with --source-scalars and --evolve-density. Not the "
        "initial profile's 0.5: equal, a constraint gradient taken at the wrong "
        "one of the two would pass",
    )
    p.add_argument(
        "--target-temperature", type=float, default=3.0,
        help="TTarget, with --source-scalars; likewise not the initial 1.0",
    )
    p.add_argument(
        "--pressure", action="store_true",
        help="PressureObjectives: check the node pressures' derivatives too",
    )
    p.add_argument(
        "--bootstrap", action="store_true",
        help="BootstrapObjectives: check the node bootstrap currents' too "
        "(needs --evolve-density and --flux physical)",
    )
    p.add_argument(
        "--flux", choices=["physical", "linear"], default="physical",
        help="the mock standing in for yancc",
    )
    p.add_argument("--heating-channel", choices=["Ion", "Electron"], default="Ion")
    p.add_argument(
        "--objective",
        default="StoredEnergy",
        help="the case's Objective: StoredEnergy, HeatingPower, ...",
    )
    p.add_argument(
        "--ss-test",
        default=None,
        help="SteadyStateTest: Residual (KINSOL) or NewtonStep. Default Residual, "
        "or NewtonStep with --source-scalars, which refuses the other",
    )
    p.add_argument("--layout-only", action="store_true")
    p.add_argument(
        "--mode",
        choices=["fwd", "rev"],
        default="rev",
        help="make_objective's mode: rev (what the optimiser uses) contracts one "
        "jax.vjp of its custom VJP with each perturbation, fwd checks jax.jvp of "
        "its custom JVP",
    )
    args = p.parse_args()
    if args.bootstrap and not (args.evolve_density and args.flux == "physical"):
        p.error(
            "--bootstrap needs --evolve-density and --flux physical: there is no "
            "bootstrap current otherwise"
        )
    return args


# The flux is chosen when stellarator_multichannel is imported, so the arguments
# are read first. Not when fd_check_itg.py imports this file: the flux is its
# own affair.
ARGS = parse_args() if __name__ == "__main__" else None
if ARGS is not None:
    os.environ["STELLARATOR_TEST_FLUX"] = ARGS.flux

# before anything else that might touch a device (jax_setup.py)
import stellarator_multichannel  # noqa: F401
import numpy as np
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import equinox as eqx
from jax.flatten_util import ravel_pytree

import desc
import desc.examples
import desc.io
from desc.grid import LinearGrid
from desc.backend import tree_unstack

import manta as MaNTA
from manta.jax.ffi_runner import cpu_fp_dtype
from yancc_wrapper import yancc_data
from objective import make_objective

def load_eq(name):
    if name.endswith(".h5"):
        eq = desc.io.load(name)
        return eq[-1] if hasattr(eq, "__len__") else eq
    return desc.examples.get(name)


def make_config(args):
    """The case's config; fd_check_itg.py calls this with arguments of its own,
    which need not have the ones read with getattr."""
    nodes = np.linspace(0.0, 1.0, args.cells + 1)
    ss_test = args.ss_test or ("NewtonStep" if args.source_scalars else "Residual")
    st_config = {
        "ParticleSourceCenter": 0.0,
        "ParticleSourceHeight": 0.02,
        "ParticleSourceWidth": 0.4,
        "NBICenter": 0.0,
        "NBIPower": 0.5,
        "NBIWidth": 0.1,
        "ECHCenter": 0.0,
        "ECHPower": 0.5,
        "ECHWidth": 0.1,
        "EdgeTemperature": 0.5,
        "EdgeDensity": 0.1,
        "n0": 0.5,
        "T0": 1.0,
        "FusionFactor": 0.01,
        "evolveDensity": args.evolve_density,
        "SourceScalars": args.source_scalars,
        "HeatingChannel": args.heating_channel,
        "useBatching": True,
        "adaptiveGrid": False,
    }
    if args.source_scalars:
        # the heights are initial guesses now: above what the targets need, with
        # their steps capped, as the drivers start. From the small ones above,
        # Newton on the physical mock heads for a hollow profile and stalls
        heated, other = "NBI", "ECH"
        if args.heating_channel == "Electron":
            heated, other = other, heated
        st_config.update(
            {
                "ParticleSourceHeight": 0.2,
                heated + "Power": 5.0,
                heated + "Width": 0.25,
                other + "Power": 0.0,
                "ScalarsMaxNewtonStep": 0.5,
            }
        )
        st_config["TTarget"] = getattr(args, "target_temperature", 1.3)
        # with the density fixed, its profile is not the scalars' to move
        if args.evolve_density:
            st_config["nTarget"] = getattr(args, "target_density", 0.6)
    solver_config = {
        "OutputFilename": "fd_check",
        "PolynomialDegree": args.degree,
        "GridPoints": nodes,
        "GridSize": args.cells,
        "tau": 0.5,
        "LowerBoundary": 0.0,
        "UpperBoundary": 1.0,
        "RelativeTolerance": 1e-8,
        "AbsoluteTolerance": [1e-12],
        "delta_t": 1.0,
        "initialTimestep": 1e-2,
        "MinStepSize": 1e-12,
        "SteadyStateSolver": "PseudoTransient",
        "SteadyStateTest": ss_test,
        "SteadyStateTolerance": args.ss_tol,
        "MaxRejectedSteps": 10,
        "restart": False,
        "zeroFlux": True,
        "solveAdjoint": False,
    }
    return (
        {
            "Stellarator": st_config,
            "Solver": solver_config,
            "Objective": args.objective,
            "PressureObjectives": getattr(args, "pressure", False),
            "BootstrapObjectives": getattr(args, "bootstrap", False),
        },
        nodes,
    )


YANCC_RES = {"nx": 7, "na": 45}  # unused by the test flux; kept small


def build_tree(data, grid):
    w = yancc_data.from_data(data, grid, **YANCC_RES)
    return (w.fields, w.Vp, w.Vpp)


def perturbation(data, key, grid):
    """A smooth relative perturbation of one quantity, zeros elsewhere: a
    function of rho, and on the surface too for what varies there, so that a
    tangent with its angles out of order shows.

    `name<r` restricts the perturbation to rho < r, which leaves the Dirichlet
    edge value (V'(x_R), through `InitialValue`) untouched.
    """
    key, _, cut = key.partition("<")
    rho_nodes, theta, zeta = jnp.asarray(grid.nodes).T
    mask = (rho_nodes < float(cut)) if cut else jnp.ones_like(rho_nodes)
    tangent = {k: jnp.zeros_like(v) for k, v in data.items()}
    v = data[key]
    if v.shape == rho_nodes.shape:
        shape = 1.0 + 0.5 * rho_nodes
        if key in SURFACE_NAMES:
            shape += 0.3 * jnp.cos(theta) + 0.2 * jnp.sin(grid.NFP * zeta + theta)
        tangent[key] = v * shape * mask
    else:
        tangent[key] = v * jnp.ones_like(v)
    return tangent


# ---------------------------------------------------------------------------
# layout report
# ---------------------------------------------------------------------------


def _leaves_with_names(tree):
    """(name, size) for every array leaf, in ravel_pytree order."""
    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    return [(jax.tree_util.keystr(path), int(np.size(leaf))) for path, leaf in flat]


def _labels(entries):
    out = []
    for name, size in entries:
        out.extend([name] * size)
    return out


def layout_report(data, grid):
    fields, _, _ = build_tree(data, grid)
    field0 = tree_unstack(fields)[-1]

    # StellaratorAdjointProblem.__init__: np_cell = len(flat) - 2 + 1 + 1
    flat_len = ravel_pytree(eqx.filter(field0, eqx.is_array))[0].size
    np_cell = flat_len - 2 + 1 + 1

    inexact = _leaves_with_names(eqx.filter(field0, eqx.is_inexact_array))
    # dgFndp: grad over the field, two zero columns appended
    explicit = list(inexact) + [("Vp", 1), ("Vpp", 1)]
    # ComputePhysicsDerivatives: jacrev over (field, vp, vpp), ravelled as is
    implicit = list(inexact) + [("Vp", 1), ("Vpp", 1)]

    # the tangent as the real trace produces it
    seen = {}

    @eqx.filter_custom_jvp
    def probe(tree_in, grid):
        return jnp.zeros(())

    @probe.def_jvp
    def probe_jvp(primals, tangents):
        v, _ = tangents
        f_t, vp_t, vpp_t = v
        node0 = jax.tree_util.tree_map(lambda x: x[0], f_t)
        seen["field"] = _leaves_with_names(node0)
        seen["vp"] = vp_t is not None
        seen["vpp"] = vpp_t is not None
        seen["ntheta"] = primals[0][0].ntheta
        seen["nzeta"] = primals[0][0].nzeta
        return jnp.zeros(()), jnp.zeros(())

    tangent = {k: jnp.ones_like(v) for k, v in data.items()}
    jax.jvp(lambda d: probe(build_tree(d, grid), grid), (data,), (tangent,))

    pad = 1 + 2 * seen["nzeta"] + 2 * seen["ntheta"]
    tangent_layout = [("<pad>", pad)] + seen["field"]
    tangent_layout += [("Vp", 1)] if seen["vp"] else []
    tangent_layout += [("Vpp", 1)] if seen["vpp"] else []

    all_names = [n for n, _ in _leaves_with_names(eqx.filter(field0, eqx.is_array))]
    present = {n for n, _ in seen["field"]}
    absent = [n for n in all_names if n not in present]

    print("\n=== layout report (one node) ===")
    print(f"ntheta = {seen['ntheta']}, nzeta = {seen['nzeta']}, pad = {pad}")
    print(f"np_cell (adjoint np)             = {np_cell}")
    print(f"rows from dgFndp (explicit)      = {sum(s for _, s in explicit)}")
    print(f"rows from ComputePhysicsDerivs   = {sum(s for _, s in implicit)}")
    print(f"tangent length after pad (JVP)   = {sum(s for _, s in tangent_layout)}")
    print(f"field leaves with None tangent   = {absent}")

    ok = True
    t_lab = _labels(tangent_layout)
    for label, layout in (("explicit", explicit), ("implicit", implicit)):
        g_lab = _labels(layout)
        if len(g_lab) != len(t_lab):
            print(f"  {label}: LENGTH MISMATCH, G_p {len(g_lab)} vs tangent {len(t_lab)}")
            ok = False
        bad = {}
        for i, (g, t) in enumerate(zip(g_lab, t_lab)):
            if t == "<pad>":
                if g in present:  # a leaf with a real tangent is being zeroed
                    bad.setdefault(g, "multiplied by pad")
            elif g != t:
                bad.setdefault(g, f"meets tangent of {t} at element {i}")
        if bad:
            ok = False
            print(f"  {label}: misaligned columns:")
            for g, why in bad.items():
                print(f"    {g:24s} {why}")
        else:
            print(f"  {label}: aligned with the tangent over the common length")
    print("layout:", "OK" if ok else "MISMATCH")
    return ok


# ---------------------------------------------------------------------------
# finite-difference check
# ---------------------------------------------------------------------------


def expected_nonzero(args):
    """{output: the quantities it must depend on}, so that a derivative lost on
    both sides does not pass as zero. Everything else differences to zero."""
    volume = {"V(r)", "V_r(r)"}
    plasma = {"V_r(r)", "V_rr(r)"}
    if args.flux == "physical":
        plasma |= {"|B|", "sqrt(g)"}
    # two objectives the plasma does not enter: the energy content, when the
    # scalars hold it, and the heating, when they do not
    fixed = {"StoredEnergy": True, "HeatingPower": False}.get(args.objective)
    G = volume if fixed == args.source_scalars else plasma
    # V(r) is only the total volume V' is normalised by: it scales G, and leaves
    # the profiles alone
    return {"G": G | volume, "p": plasma, "jb": plasma | {"a"}}


def fd_check(args, data, grid, config):
    objective = make_objective(
        config, yancc_res=YANCC_RES, failure_value=FAILED, mode=args.mode
    )

    names = ["G"] + ["p"] * args.pressure + ["jb"] * args.bootstrap
    # unequal weights, all of one sign so nothing cancels
    weights = np.random.default_rng(0).uniform(0.5, 1.5, (2, grid.num_rho))

    def f(d):
        """G, then the weighted sums of the node pressures and currents."""
        out = objective(build_tree(d, grid), grid)
        values = [jnp.ravel(out[0])[0]]
        if args.pressure:
            values.append(jnp.dot(weights[0], out[1]))
        if args.bootstrap:
            values.append(jnp.dot(weights[1], out[2]))
        # float64 whatever the FFI's width, so the cotangents are one dtype
        return jnp.stack([v.astype(jnp.float64) for v in values])

    keys = [k.strip() for k in args.keys.split(",") if k.strip()]

    t0 = time.time()
    # the derivative rules restart from this run's restart file, so the base
    # primal has to be the last solve before them
    f0 = np.asarray(f(data))
    print(f"\nbase {dict(zip(names, f0.tolist()))}  ({time.time() - t0:.1f} s)")
    if solve_failed(f0[0]):
        sys.exit("base solve did not converge")

    ad = {}
    t0 = time.time()
    if args.mode == "rev":
        # one gradient run, then every directional derivative is a dot product
        _, pullback = jax.vjp(f, data)
        grads = [pullback(row)[0] for row in jnp.eye(len(names))]
        for k in keys:
            dk = perturbation(data, k, grid)
            ad[k] = np.array(
                [float(sum(jnp.vdot(g[q], dk[q]) for q in data)) for g in grads]
            )
        print(f"  vjp ({time.time() - t0:.1f} s)", flush=True)
    else:
        for k in keys:
            ad[k] = np.asarray(jax.jvp(f, (data,), (perturbation(data, k, grid),))[1])
        print(f"  {len(keys)} jvps ({time.time() - t0:.1f} s)", flush=True)

    double = cpu_fp_dtype == jnp.float64
    eps = args.eps or (1e-4 if double else 1e-3)
    print(f"  central differences at eps = {eps:g}, FFI float{64 if double else 32}")
    must_move = expected_nonzero(args)
    rows = []
    for k in keys:
        dk = perturbation(data, k, grid)
        plus = jax.tree_util.tree_map(lambda x, d: x + eps * d, data, dk)
        minus = jax.tree_util.tree_map(lambda x, d: x - eps * d, data, dk)
        fp, fm = np.asarray(f(plus)), np.asarray(f(minus))
        if solve_failed(fp[0]) or solve_failed(fm[0]):
            rows += [(k, n, a, np.nan, np.nan, "SOLVE FAILED") for n, a in zip(names, ad[k])]
            continue
        for n, a, fd, base in zip(names, ad[k], (fp - fm) / (2 * eps), f0):
            # what the difference cannot resolve: the FFI's rounding of the two
            # values, or for a float64 one the solves' own tolerance
            noise = abs(base) * max(1e-8, float(jnp.finfo(cpu_fp_dtype).eps) / eps)
            scale = max(abs(fd), abs(a))
            rel = abs(a - fd) / scale if scale else 0.0
            if scale < noise:
                verdict = "ok (both ~0)"
                if k.partition("<")[0] in must_move[n]:
                    verdict = "FAIL (expected nonzero)"
            elif rel < args.tol:
                verdict = "ok"
            elif abs(a - fd) < noise:
                verdict = "ok (to the difference's round-off)"
            else:
                verdict = "FAIL"
            rows.append((k, n, a, fd, rel, verdict))

    print(
        f"\n{'quantity':10s} {'of':>3s} {args.mode + ' AD':>14s} "
        f"{'central FD':>14s} {'rel err':>10s}  verdict"
    )
    for k, n, a, fd, rel, verdict in rows:
        print(f"{k:10s} {n:>3s} {a: 14.6e} {fd: 14.6e} {rel: 10.2e}  {verdict}")
    failed = [r for r in rows if not r[-1].startswith("ok")]
    print("\nFD check:", "OK" if not failed else f"{len(failed)} FAILED")
    return not failed


def main():
    args = ARGS
    config, nodes = make_config(args)
    eq = load_eq(args.eq)

    points = jnp.asarray(MaNTA.getNodes(nodes, args.degree))
    grid = LinearGrid(
        rho=np.asarray(points),
        M=args.M if args.M is not None else eq.M_grid,
        N=args.N if args.N is not None else eq.N_grid,
        NFP=eq.NFP,
    )
    computed = eq.compute(DATA_NAMES, grid=grid)
    data = {k: jnp.asarray(computed[k]) for k in DATA_NAMES}

    # the JVP dots G_p (over MaNTA's nodes) with a tangent over the DESC grid's
    # rho, so the two must be the same points
    rho_desc = np.asarray(grid.compress(grid.nodes[:, 0], surface_label="rho"))
    assert np.allclose(rho_desc, np.asarray(points)), "DESC rho != MaNTA nodes"

    layout_ok = layout_report(data, grid)
    if args.layout_only:
        sys.exit(0 if layout_ok else 1)

    workdir = tempfile.mkdtemp(prefix="manta-fd-check-")
    print(f"\nrun output in {workdir}")
    os.chdir(workdir)
    fd_ok = fd_check(args, data, grid, config)
    sys.exit(0 if (layout_ok and fd_ok) else 1)


if __name__ == "__main__":
    main()

"""Parameter scans of the mirror plasma: 1-D lines or 2-D contours of any
scalar you can compute from a run's final state.

    python scan.py run NAME --param NeutralDensity 2e12:2e13:5:log \\
                            --param MirrorRatio 4,6,8,12 --tfinal 40 --jobs 4
    python scan.py plot NAME --quantity Q mymodule:myfunction

``run`` integrates each point to ``--tfinal`` in its own process, in
``scans/NAME/points/NNN/``, so a point that fails -- IDA giving up, a crash, a
timeout -- costs only itself, and keeps each point's ``mirror.nc``. A point
fails if it does not reach ``--tfinal``.

``plot`` evaluates quantities on every point that reached it and NaN on the
rest, which the plots leave as gaps and mark with a cross. A quantity is a
function ``f(final, params) -> float`` of the final state and the point's
params (scan_quantities.py says what ``final`` holds), named as
``module:function``, or bare for one in scan_quantities. A new quantity
needs no re-run. ``plot`` also writes ``values.csv``. ``run`` plots
scan_quantities.DEFAULT when it is done.

A parameter is any ``MirrorPlasmaConfig`` keyword, given values as
``start:stop:num`` (``:log`` for geometric spacing) or as a comma list. Two
more forms:

    ADFinalCoeffs[1]   one channel of a per-channel keyword
    RadialScale        Rmin, Rmax and the particle source's centre and width
                       multiplied together: the plasma made wider about R = 0

``--set '{"key": value, ...}'`` fixes other keywords for the whole scan.
"""

import argparse
import concurrent.futures as cf
import dataclasses
import importlib
import itertools
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RADIAL_KEYS = ("Rmin", "Rmax", "ParticleSourceCenter", "ParticleSourceWidth")
CHANNELS = ("Density", "AngularMomentum", "IonEnergy", "ElectronEnergy")
SCALARS = ("VoltageError", "VoltageErrorIntegral", "RadialCurrent")


# ------------------------------------------------------------ the grid --


def parse_values(spec):
    """'a:b:n' or 'a:b:n:log' or 'v1,v2,...' -> values."""
    if ":" in spec:
        parts = spec.split(":")
        if len(parts) not in (3, 4) or (len(parts) == 4 and parts[3] != "log"):
            raise ValueError(f"{spec!r}: expected start:stop:num or start:stop:num:log")
        a, b, n = float(parts[0]), float(parts[1]), int(parts[2])
        return list(np.geomspace(a, b, n) if len(parts) == 4 else np.linspace(a, b, n))
    return [float(v) for v in spec.split(",")]


def apply(args, name, value):
    """Set one scanned parameter in a dict of config keywords."""
    if name == "RadialScale":
        for k in RADIAL_KEYS:
            args[k] = args[k] * value
        return
    m = re.fullmatch(r"(\w+)\[(\d+)\]", name)
    if m:
        key, i = m.group(1), int(m.group(2))
        v = np.array(np.broadcast_to(np.asarray(args[key], dtype=float), (4,)))
        v[i] = value
        args[key] = v.tolist()
        return
    args[name] = value


def point_args(spec):
    from mirror_plasma import configs

    args = {**getattr(configs, spec["base"] + "_ARGS"), **spec["fixed"]}
    for name, value in zip(spec["names"], spec["values"]):
        apply(args, name, value)
    return args


# ---------------------------------------------------- one point (child) --


def grid_nodes(cells, grid="cheb"):
    """Cell boundaries on [0, 1]. "cheb": Chebyshev-spaced, cells shrinking
    toward both walls as 1/cells^2. "tanh:BETA": 0.5 (1 + tanh(BETA (2s - 1)) /
    tanh(BETA)) for s uniform, clustering harder at both walls the larger BETA
    is -- for the thin inner-wall layer, where Chebyshev spacing is too coarse."""
    s = np.linspace(0.0, 1.0, cells + 1)
    if grid == "cheb":
        nodes = 0.5 * (1 - np.cos(np.pi * s))
    elif grid.startswith("tanh:"):
        beta = float(grid.split(":", 1)[1])
        nodes = 0.5 * (1 + np.tanh(beta * (2 * s - 1)) / np.tanh(beta))
    else:
        raise ValueError(f"grid {grid!r}: expected cheb or tanh:BETA")
    nodes[0], nodes[-1] = 0.0, 1.0
    return nodes


def solver_config(cells, degree, grid="cheb"):
    nodes = grid_nodes(cells, grid)
    return {
        "restart": False,
        "OutputFilename": "mirror",
        "GridPoints": nodes,
        "PolynomialDegree": degree,
        "GridSize": cells,
        "tau": 100.0,
        "LowerBoundary": 0.0,
        "SteadyStateSolver": "TimeMarch",
        "UpperBoundary": 1.0,
        "RelativeTolerance": 1e-3,
        "AbsoluteTolerance": [1e-6],
        "MinStepSize": 1e-12,
        "delta_t": 0.1,
        "Superconvergent": True,
    }


def run_point(spec):
    """In the child: integrate one point in the cwd and write result.json --
    a file, not stdout, where the solver's own block-buffered output would
    split the line."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from netCDF4 import Dataset

    from mirror_plasma import MirrorPlasma
    from mirror_plasma.config import MirrorPlasmaConfig

    MP = MirrorPlasma(
        MirrorPlasmaConfig(**point_args(spec)),
        solver_config=solver_config(
            spec["cells"], spec["degree"], spec.get("grid", "cheb")
        ),
    )
    error = None
    try:
        MP.run(spec["tfinal"])
    except Exception as e:  # IDA giving up arrives as an exception
        error = str(e).splitlines()[0] if str(e) else type(e).__name__
    try:
        with Dataset("mirror.nc") as d:
            t_end = float(d["t"][-1])
    except Exception as e:
        t_end, error = float("nan"), error or f"no output: {e}"
    if spec["tfinal"] is None:  # a steady solve: no target time to compare
        reached = error is None and np.isfinite(t_end)
    else:
        reached = t_end >= spec["tfinal"] * (1 - 1e-6)
    status = "ok" if reached else "failed"
    Path("result.json").write_text(
        json.dumps({"status": status, "error": error, "t_end": t_end})
    )


# ----------------------------------------------------------- the scan --


def launch(spec, workdir, timeout, memory_max):
    """Run one point in a child process."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "point.json").write_text(json.dumps(spec, indent=1))
    result = workdir / "result.json"
    result.unlink(missing_ok=True)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "_point",
        str(workdir / "point.json"),
    ]
    if memory_max:
        cmd = [
            "systemd-run",
            "--user",
            "--scope",
            "--quiet",
            "-p",
            f"MemoryMax={memory_max}",
        ] + cmd
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(HERE), os.environ.get("PYTHONPATH", "")]),
    }
    t0 = time.time()
    try:
        with open(workdir / "log.txt", "w") as log:
            p = subprocess.run(
                cmd,
                cwd=workdir,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
        if result.exists():
            res = json.loads(result.read_text())
        else:
            res = {
                "status": "crashed",
                "error": f"exit code {p.returncode}, no result; see log.txt",
                "t_end": float("nan"),
            }
    except subprocess.TimeoutExpired:
        res = {"status": "timeout", "error": f"over {timeout} s", "t_end": float("nan")}
    res["seconds"] = time.time() - t0
    result.write_text(json.dumps(res))
    return res


def cmd_run(a):
    names = [p[0] for p in a.param]
    axes = [parse_values(p[1]) for p in a.param]
    if not 1 <= len(names) <= 2:
        sys.exit("give one --param for a line scan or two for a contour")
    fixed = json.loads(a.set) if a.set else {}
    root = Path(a.out_dir) / a.name
    if (root / "scan.json").exists() and not a.force:
        sys.exit(f"{root} already holds a scan; --force to overwrite it")
    grid_nodes(a.cells, a.grid)  # a bad grid fails here, not in every child
    base = {
        "base": a.config,
        "fixed": fixed,
        "names": names,
        "tfinal": a.tfinal,
        "cells": a.cells,
        "degree": a.degree,
        "grid": a.grid,
    }
    from mirror_plasma.config import MirrorPlasmaConfig

    try:  # a bad keyword fails here, not in every child
        MirrorPlasmaConfig(**point_args({**base, "values": [ax[0] for ax in axes]}))
    except TypeError as e:
        sys.exit(f"bad parameter: {e}")
    points = list(itertools.product(*axes))
    root.mkdir(parents=True, exist_ok=True)
    (root / "scan.json").write_text(json.dumps({**base, "axes": axes}, indent=1))
    print(f"{len(points)} points, {a.jobs} at a time, to t = {a.tfinal}, into {root}/")

    def one(k):
        return k, launch(
            {**base, "values": list(points[k])},
            root / "points" / f"{k:03d}",
            a.timeout,
            a.memory_max,
        )

    with cf.ThreadPoolExecutor(a.jobs) as pool:
        futures = [pool.submit(one, k) for k in range(len(points))]
        for done, fut in enumerate(cf.as_completed(futures), 1):
            k, r = fut.result()
            where = ", ".join(f"{nm}={v:.4g}" for nm, v in zip(names, points[k]))
            tail = (
                "ok"
                if r["status"] == "ok"
                else f"{r['status']} at t={r['t_end']:.3g}: {r.get('error')}"
            )
            print(
                f"[{done:3d}/{len(points)}] {where:40s} {tail}  ({r['seconds']:.0f} s)",
                flush=True,
            )
    plot(root, a.quantity)


# ------------------------------------------------- final states, values --


@dataclasses.dataclass
class FinalState:
    """What a quantity is handed; scan_quantities.py describes it."""

    plasma: object
    x: np.ndarray
    t: float
    times: np.ndarray
    history: dict


def load_final(workdir, params):
    """The final state of a finished point, as a MirrorPlasmaState over x."""
    import jax
    import jax.numpy as jnp
    from netCDF4 import Dataset

    from manta.jax import State
    from mirror_plasma.plasma_state import MirrorPlasmaState

    with Dataset(workdir / "mirror.nc") as d:
        times = np.asarray(d["t"][:])
        x = np.asarray(d["x"][:])
        u, q, sig = (
            np.stack([np.asarray(d[c][k][-1]) for c in CHANNELS], 1)
            for k in ("u", "q", "sigma")
        )
        aux = np.asarray(d["AmbipolarPhi"][-1])[:, None]
        history = {v: np.asarray(d[v][:]) for v in SCALARS if v in d.variables}
    scalars = jnp.array([history[v][-1] for v in SCALARS if v in history])

    def at(uj, qj, sj, aj, xj):
        return MirrorPlasmaState.from_state(State(uj, qj, sj, aj, scalars), xj, params)

    plasma = jax.vmap(at)(*map(jnp.asarray, (u, q, sig, aux, x)))
    plasma = jax.tree_util.tree_map(np.asarray, plasma)
    return FinalState(
        plasma=plasma, x=x, t=float(times[-1]), times=times, history=history
    )


def resolve(name):
    """'module:function', or a bare name in scan_quantities."""
    mod, _, fn = name.rpartition(":")
    sys.path.insert(0, os.getcwd())
    try:
        return getattr(importlib.import_module(mod or "scan_quantities"), fn)
    finally:
        sys.path.pop(0)


def evaluate(root, functions):
    """Each function on each point: NaN where the point failed, or where the
    function raised (reported once per function)."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from mirror_plasma.config import MirrorPlasmaConfig
    from mirror_plasma.plasma_state import MirrorPlasmaParams

    scan = json.loads((root / "scan.json").read_text())
    points = list(itertools.product(*scan["axes"]))
    values = np.full((len(functions), len(points)), np.nan)
    status = []
    complained = set()
    for k, p in enumerate(points):
        workdir = root / "points" / f"{k:03d}"
        res = (
            json.loads((workdir / "result.json").read_text())
            if (workdir / "result.json").exists()
            else {"status": "missing"}
        )
        status.append(res["status"])
        if res["status"] != "ok":
            continue
        params = MirrorPlasmaParams.make(
            MirrorPlasmaConfig(**point_args({**scan, "values": list(p)}))
        )
        final = load_final(workdir, params)
        for i, f in enumerate(functions):
            try:
                values[i, k] = float(f(final, params))
            except Exception as e:
                if i not in complained:
                    complained.add(i)
                    print(f"{f.__name__} raised at point {k:03d} ({e!r}); NaN there")
    shape = tuple(len(ax) for ax in scan["axes"])
    return (
        scan,
        points,
        values.reshape((len(functions),) + shape),
        np.array(status).reshape(shape),
    )


# -------------------------------------------------------------- plots --

BLUE = "#257de0"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def label(name):
    return {"RadialScale": "radial scale (× the config's)"}.get(name, name)


def title(name, f):
    doc = (f.__doc__ or "").strip().splitlines()
    # the docstring's first clause: "Total fusion power, MW: ..." -> "Total fusion power, MW"
    return f"{name}: {doc[0].split(': ')[0].rstrip('.')}" if doc else name


def plot(root, quantities):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    import scan_quantities

    root = Path(root)
    quantities = quantities or scan_quantities.DEFAULT
    functions = [resolve(q) for q in quantities]
    scan, points, values, status = evaluate(root, functions)
    names, axes = scan["names"], [np.asarray(ax) for ax in scan["axes"]]
    failed = status != "ok"

    with open(root / "values.csv", "w") as f:
        f.write(",".join(names + ["status"] + quantities) + "\n")
        flat = values.reshape(len(quantities), -1)
        for k, (p, st) in enumerate(zip(points, status.ravel())):
            f.write(
                ",".join(
                    [f"{v:.6g}" for v in p]
                    + [str(st)]
                    + [f"{flat[i, k]:.6g}" for i in range(len(quantities))]
                )
                + "\n"
            )

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    ncol = min(3, len(quantities))
    nrow = -(-len(quantities) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.0 * nrow), squeeze=False)
    # geometric spacing, as start:stop:num:log gives, is drawn on a log axis
    log = [
        bool(
            np.all(ax > 0)
            and len(ax) > 2
            and np.allclose(np.diff(np.log(ax)), np.log(ax[1] / ax[0]))
        )
        for ax in axes
    ]
    cmap = LinearSegmentedColormap.from_list("seq", ["#eaf2fd", BLUE, "#0b3a73"])
    for ax_, q, f, z in zip(axs.flat, quantities, functions, values):
        ax_.set_title(
            title(q.rpartition(":")[2], f), loc="left", fontsize=10, color=INK
        )
        isQ = q.rpartition(":")[2] == "Q"
        if len(names) == 1:
            x = axes[0]
            ax_.plot(x, z, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5)
            if failed.any():
                lo = np.nanmin(z) if np.isfinite(z).any() else 0.0
                ax_.plot(
                    x[failed],
                    np.full(failed.sum(), lo),
                    "x",
                    color="#c0392b",
                    ms=8,
                    mew=1.5,
                    label="failed",
                )
                ax_.legend(frameon=False, fontsize=8)
            if isQ:
                ax_.axhline(1.0, color=MUTED, lw=1, ls=":")
            ax_.set_xlabel(label(names[0]))
            ax_.grid(color=GRID, lw=0.6)
            if log[0]:
                ax_.set_xscale("log")
        else:
            X, Y = np.meshgrid(axes[0], axes[1], indexing="ij")
            zm = np.ma.masked_invalid(z)
            if np.isfinite(z).sum() >= 3 and np.nanmax(z) > np.nanmin(z):
                cs = ax_.contourf(X, Y, zm, levels=12, cmap=cmap)
                fig.colorbar(cs, ax=ax_, shrink=0.9)
                if isQ and np.nanmin(z) < 1.0 < np.nanmax(z):
                    c1 = ax_.contour(X, Y, zm, levels=[1.0], colors=INK, linewidths=1.5)
                    ax_.clabel(c1, fmt="Q = 1", fontsize=8)
            ax_.plot(X[~failed], Y[~failed], ".", color=INK, ms=3, clip_on=False)
            if failed.any():
                ax_.plot(
                    X[failed],
                    Y[failed],
                    "x",
                    color="#c0392b",
                    ms=7,
                    mew=1.5,
                    label="failed",
                    clip_on=False,
                )
                ax_.legend(frameon=False, fontsize=8, loc="best")
            ax_.set_xlabel(label(names[0]))
            ax_.set_ylabel(label(names[1]))
            if log[0]:
                ax_.set_xscale("log")
            if log[1]:
                ax_.set_yscale("log")
    for ax_ in list(axs.flat)[len(quantities) :]:
        ax_.set_visible(False)
    fixed = scan["fixed"]
    sub = f"{scan['base']} config" + (f", with {fixed}" if fixed else "")
    sub += (
        f";  {int((~failed).sum())}/{failed.size} points {'reached steady state' if scan['tfinal'] is None else f"reached t = {scan['tfinal']:g}"}"
    )
    fig.suptitle(f"{root.name}: {sub}", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    tag = "_".join(q.replace(":", ".") for q in quantities)
    out = root / (
        "scan.png" if quantities == scan_quantities.DEFAULT else f"scan_{tag}.png"
    )
    fig.savefig(out, dpi=90)
    print(f"wrote {out} and {root / 'values.csv'}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a scan, then plot the default quantities")
    r.add_argument("name")
    r.add_argument(
        "--param",
        nargs=2,
        action="append",
        required=True,
        metavar=("NAME", "VALUES"),
        help="a parameter and its values; once for a line scan, twice for a contour",
    )
    r.add_argument(
        "--config",
        default="Fusion",
        help="the configs.py config to start from (default Fusion)",
    )
    r.add_argument("--set", help="JSON of keywords fixed for the whole scan")
    r.add_argument("--tfinal", type=float, default=None)
    r.add_argument(
        "--cells", type=int, default=25, help="Chebyshev-spaced cells (default 25)"
    )
    r.add_argument(
        "--degree", type=int, default=5, help="polynomial degree (default 5)"
    )
    r.add_argument(
        "--grid",
        default="cheb",
        help="cell spacing: cheb (default) or tanh:BETA, clustering at both walls",
    )
    r.add_argument("--jobs", type=int, default=4, help="points run at once (default 4)")
    r.add_argument(
        "--timeout",
        type=float,
        default=3600.0,
        help="seconds before a point counts as failed",
    )
    r.add_argument("--memory-max", help="cap each point with systemd-run, e.g. 3G")
    r.add_argument("--out-dir", default=str(HERE / "scans"))
    r.add_argument(
        "--force", action="store_true", help="overwrite an existing scan of this name"
    )
    r.add_argument(
        "--quantity",
        nargs="+",
        help="quantities to plot after the run (default scan_quantities.DEFAULT)",
    )
    p = sub.add_parser(
        "plot", help="evaluate quantities on a finished scan and plot them"
    )
    p.add_argument("name")
    p.add_argument(
        "--quantity",
        nargs="+",
        help="module:function or a name in scan_quantities (default its DEFAULT)",
    )
    p.add_argument("--out-dir", default=str(HERE / "scans"))
    pt = sub.add_parser("_point")  # internal: one point, in a child process
    pt.add_argument("spec")
    a = ap.parse_args()
    if a.cmd == "_point":
        run_point(json.loads(Path(a.spec).read_text()))
    elif a.cmd == "run":
        cmd_run(a)
    else:
        plot(Path(a.out_dir) / a.name, a.quantity)


if __name__ == "__main__":
    main()

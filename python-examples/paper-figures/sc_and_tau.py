"""What the superconvergent option and the local stabilization cost, for the paper.

1. tab:sc-cost. The superconvergent option at matched cost: Superconvergent on at
   degree k against off at k + 1, which call the flux model at the same k + 2
   points per cell. Park on 4 and 6 cells, the thermodiffusive pinch on 4 and 8,
   both smooth; Newton's method stopped at a correction threshold of 1e-6 so the
   error is the discretisation's. Error is the relative L1 error of the
   postprocessed u* (worst channel for the pinch). Then Shestakov (10 cells) and
   the wall layer (5 cells, PseudoTransient), whose solutions the mesh does not
   resolve, at equal degree. Newton iterations are printed alongside: the option
   changes them by at most two except on Shestakov at k = 5.

2. tab:tau. Constant tau against tauScaling = "Diffusive" under each tauUpdate,
   on the five benchmarks at the resolutions of tab:steady (the pinch on 8 cells
   at k = 3, the wall layer as in tab:walllayer), by PseudoTransient and by
   Newton. Cost is flux plus derivative evaluations, relative to constant tau.
   Under Newton, ContinuationStep refreshes tau once, at the initial guess,
   because the direct solve is a single step; the wall layer shows the different
   discrete solution that gives.

Run against a build's package directory:

    PYTHONPATH=$BUILD_DIR/python python3 sc_and_tau.py
"""
import pathlib
import sys
import time

import numpy as np
from netCDF4 import Dataset

EX = pathlib.Path(__file__).resolve().parent.parent
for d in ("paper-figures", "park-convergence", "jardin-critical-gradient",
          "thermodiffusive-pinch", "shestakov-nonlinear"):
    sys.path.insert(0, str(EX / d))

import manta  # noqa: E402
import jardin_critical_gradient as JD  # noqa: E402
import park_convergence as PK  # noqa: E402
import shestakov_nonlinear as SH  # noqa: E402
import thermodiffusive_pinch as TP  # noqa: E402
from adaptivity import WallLayer, XE, captured, sigma_exact, u_exact  # noqa: E402

S01 = np.linspace(0.0, 1.0, 201)
WALL_N = 2.5

# name -> (maker, nvars, upper end, extra config, sample, exact (nvars x len),
#          exact wall flux or None, error norm)
PROBLEMS = {
    "Park": (PK.ParkConvergence, 1, 1.0, {"delta_t": 1e4}, S01,
             PK.ExactSolution(S01)[None, :], None, "L1"),
    "Jardin": (JD.JardinCriticalGradient, 1, 1.0, {"delta_t": 1e4}, S01,
               JD.ExactSolution(S01)[None, :], None, "L1"),
    "Pinch": (TP.ThermodiffusivePinch, 2, 1.0, {"delta_t": 1e4}, S01,
              TP.ExactSolution(S01), None, "L1"),
    "Shestakov": (lambda: SH.ShestakovNonlinear(n_b=0.05), 1, SH.LX, {"delta_t": 1e3}, S01,
                  SH.ExactSolution(S01, 0.05)[None, :], SH.S0 * SH.SOURCE_WIDTH, "L1"),
    "Wall layer": (lambda: WallLayer(WALL_N), 1, 1.0,
                   {"delta_t": 1.0, "initialTimestep": 1e-3, "MinStepSize": 1e-12,
                    "Absolute_tolerance": [1e-6], "SteadyStateTolerance": 1e-9},
                   XE, u_exact(XE, WALL_N)[None, :], float(sigma_exact(1.0)), "max"),
}


def run(name, ncells, k, opts):
    mk, nv, ub, extra, sample, exact, wall_flux, norm = PROBLEMS[name]
    case = mk()
    runner = manta.Runner(case)
    cfg = {"OutputFilename": "sc_and_tau", "PolynomialDegree": k, "GridSize": ncells,
           "LowerBoundary": 0.0, "UpperBoundary": ub, "Relative_tolerance": 1e-6,
           "Absolute_tolerance": 1e-3, "SteadyStateTolerance": 1e-11,
           "WriteOutput": wall_flux is not None}
    cfg.update(extra)
    cfg.update(opts)
    runner.configure(cfg)
    case.nFlux = case.nDeriv = 0
    t0 = time.perf_counter()
    _, error, _ = captured(runner.run_ss)
    wall = time.perf_counter() - t0
    if error:
        return dict(fail=error)
    stats = runner.steadyStats()

    def err(get):
        worst = 0.0
        for v in range(nv):
            u = np.asarray(get(v, list(sample))).reshape(-1)
            if norm == "max":
                e = np.max(np.abs(u - exact[v])) / np.max(exact[v])
            else:
                e = np.sum(np.abs(u - exact[v])) / np.sum(np.abs(exact[v]))
            worst = max(worst, e)
        return worst

    out = dict(evals=case.nFlux + case.nDeriv, iters=stats["newton_iterations"], wall=wall,
               err=err(runner.getSolution), err_star=err(runner.getPostprocessedSolution))
    if wall_flux is not None:
        with Dataset("sc_and_tau.nc") as nc:
            group = next(g for g in nc.groups.values() if "sigma" in g.variables)
            sigma = np.array(group.variables["sigma"][-1, :])
        out["flux_err"] = abs(abs(sigma[-1]) - wall_flux) / wall_flux
    return out


def superconvergent():
    newton = {"SteadyStateSolver": "Newton", "SteadyStateStepTolerance": 1e-6}
    print("tab:sc-cost: on at k against off at k + 1, error of u*")
    print(f"  {'problem':<10} {'cells':>5} {'k':>2} {'evals on':>8} {'evals off':>9} "
          f"{'on, k':>10} {'off, k+1':>10} {'iters on/off':>13}")
    for name, grids in (("Park", (4, 6)), ("Pinch", (4, 8))):
        for ncells in grids:
            for k in (2, 3, 4):
                on = run(name, ncells, k, dict(newton, Superconvergent=True))
                off = run(name, ncells, k + 1, dict(newton, Superconvergent=False))
                print(f"  {name:<10} {ncells:5d} {k:2d} {on['evals']:8d} {off['evals']:9d} "
                      f"{on['err_star']:10.2e} {off['err_star']:10.2e} "
                      f"{on['iters']:6d}/{off['iters']:<6d}")
    print()
    print("Equal degree, on and off, on the problems the mesh does not resolve")
    print(f"  {'problem':<10} {'cells':>5} {'k':>2} {'err off':>10} {'err on':>10} "
          f"{'iters off/on':>13}")
    for name, ncells in (("Shestakov", 10), ("Wall layer", 5)):
        solver = {"SteadyStateSolver": "PseudoTransient"} if name == "Wall layer" else newton
        for k in (2, 3, 4, 5):
            off = run(name, ncells, k, dict(solver, Superconvergent=False))
            on = run(name, ncells, k, dict(solver, Superconvergent=True))
            print(f"  {name:<10} {ncells:5d} {k:2d} {off['err']:10.2e} {on['err']:10.2e} "
                  f"{off['iters']:6d}/{on['iters']:<6d}")
    print()


TAU_MODES = (
    ("constant", {}),
    ("per step", {"tauScaling": "Diffusive", "tauUpdate": "ContinuationStep"}),
    ("per build", {"tauScaling": "Diffusive", "tauUpdate": "JacobianBuild"}),
    ("per residual", {"tauScaling": "Diffusive", "tauUpdate": "Residual"}),
    ("per step, face", {"tauScaling": "Diffusive", "tauUpdate": "ContinuationStep",
                        "TauKappa": "Face"}),
)
TAU_SETUP = {"Park": (4, 3, {}), "Jardin": (10, 3, {}), "Pinch": (8, 3, {}),
             "Shestakov": (10, 3, {}), "Wall layer": (5, 4, {"Superconvergent": True})}


def stabilization():
    for solver in ("PseudoTransient", "Newton"):
        print(f"tab:tau ({solver}): cost relative to constant tau; wall time the best of 3")
        print(f"  {'problem':<10} {'tau':<15} {'evals':>6} {'cost':>5} {'iters':>5} "
              f"{'time':>6} {'error u':>9} {'wall flux':>9}")
        for name, (ncells, k, extra) in TAU_SETUP.items():
            base = None
            for label, opts in TAU_MODES:
                cfg = dict(opts, SteadyStateSolver=solver, **extra)
                runs = [run(name, ncells, k, cfg) for _ in range(3)]
                r = runs[0]
                if "fail" in r:
                    print(f"  {name:<10} {label:<15} FAILED {r['fail']}")
                    continue
                base = base or r["evals"]
                flux = f"{r['flux_err']:9.2e}" if "flux_err" in r else f"{'':9}"
                print(f"  {name:<10} {label:<15} {r['evals']:6d} {r['evals'] / base:5.2f} "
                      f"{r['iters']:5d} {min(x['wall'] for x in runs):6.3f} "
                      f"{r['err']:9.2e} {flux}")
        print()


if __name__ == "__main__":
    superconvergent()
    stabilization()

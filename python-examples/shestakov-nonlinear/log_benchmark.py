"""Shestakov's problem evolved in w = log n, against the density form.

    python log_benchmark.py region      # smallest wall density reached, n and w
    python log_benchmark.py rate        # Newton's contraction near convergence
    python log_benchmark.py adapt       # the adaptive mesh's verdict, n and w
    python log_benchmark.py transient   # time marching to the steady state
    python log_benchmark.py conservation  # the interpolated content in a closed box

Each solve runs in a subprocess of its own with a time limit, four at a time,
because a run that fails may fail by hanging rather than by raising, and a
failure must not take the table with it.

The two forms share everything but the variable. Both start from the same
physically scaled density (`WallMatchedDensity`, whose log is the `w` start),
both use the same tolerances, and both impose the same axis row unless a
column says otherwise: `Neumann` is `n_x = 0` in one and `w_x = 0` in the other,
which is the same condition because `w_x = n_x / n`. The error is the relative
L1 error of the density, `n_h` or `exp(w_h)`, against the closed form on 201
points.
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = [(10, 1), (10, 2), (10, 3), (20, 2), (20, 3)]
WALL = [1e-1, 5e-2, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]
TIME_LIMIT = 600


# ------------------------------------------------------------------ worker --

def _captured(fn):
    """Run fn() with the solver's stdout captured; return (result, error, log)."""
    import ctypes
    import tempfile
    libc = ctypes.CDLL(None)
    libc.fflush(None)
    fd, path = tempfile.mkstemp()
    saved = os.dup(1)
    os.dup2(fd, 1)
    try:
        result, error = fn(), None
    except Exception as e:  # noqa: BLE001
        result, error = None, str(e)[:200]
    finally:
        libc.fflush(None)
        os.dup2(saved, 1)
        os.close(fd)
    with open(path) as f:
        log = f.read()
    os.remove(path)
    return result, error, log


def worker(job):
    import re
    import manta
    from shestakov_nonlinear import (ShestakovNonlinear, ShestakovLog,
                                     ExactSolution, WallMatchedDensity, LX)

    class Density(ShestakovNonlinear):
        def __init__(self, n_b, lower):
            manta.TransportSystem.__init__(self, variables=[manta.Field(
                "n", "density", "", lower=lower, upper=manta.Dirichlet)])
            self.n_b = n_b
            self.reset_counts()

        def InitialValue(self, index, x):
            return float(WallMatchedDensity(x, self.n_b)[0])

        def InitialDerivative(self, index, x):
            return float(WallMatchedDensity(x, self.n_b)[1])

    lower = manta.Neumann if job.get("lower", "neumann") == "neumann" else manta.Mixed(d=1.0)
    n_b = job["n_b"]
    if job["form"] == "n":
        case = Density(n_b, lower)
    else:
        case = ShestakovLog(n_b=n_b, lower=lower, transient=job.get("transient", False),
                            max_newton_step=job.get("mns"))

    sample = np.linspace(0.0, LX, 201)
    cfg = {
        "OutputFilename": "log_benchmark",
        "PolynomialDegree": job["k"],
        "GridSize": job["cells"],
        "LowerBoundary": 0.0,
        "UpperBoundary": LX,
        "Relative_tolerance": 1.0e-6,
        "Absolute_tolerance": job.get("atol", 1.0e-3),
        "SteadyStateTolerance": 1.0e-2,
        "SteadyStateTest": "NewtonStep",
        "SteadyStateStepTolerance": job.get("step_tol", 0.33),
        "SteadyStateSolver": job["mode"],
        "SuppressAlgebraicError": job.get("suppress", False),
        "delta_t": 1.0e3,
        "t_final": 1.0e3,
        "WriteOutput": False,
        "WriteDatFile": False,
    }
    if job["mode"] != "TimeMarch":
        cfg["NewtonJacobianReuse"] = job.get("reuse", 1)
    cfg.update(job.get("extra", {}))
    runner = manta.Runner(case)
    runner.configure(cfg)
    case.reset_counts()
    _, error, log = _captured(runner.run_ss)
    out = dict(job)
    if error:
        out.update(ok=False, message=error)
        return out
    u = np.asarray(runner.getSolution(0, list(sample))).reshape(-1)
    n = u if job["form"] == "n" else np.exp(u)
    exact = ExactSolution(sample, n_b)
    faces = np.asarray(runner.getCellBoundaries())
    ks = re.findall(r"converged at k = (\d+)|stopped at the ceiling k = (\d+)", log)
    k_final = int(next(a or b for a, b in ks[-1:])) if ks else job["k"]
    points = (len(faces) - 1) * (k_final + 1)
    m = re.search(r"roughness vs interior: lower ([\d.]+|inf)x, upper ([\d.]+|inf)x.*-> grade (\w+)", log)
    out.update(ok=bool(np.all(np.isfinite(n))),
               error=float(np.sum(np.abs(n - exact)) / np.sum(np.abs(exact))),
               min_n=float(np.min(n)),
               visits=(case.nFlux + case.nDeriv) / points,
               nflux=case.nFlux, nderiv=case.nDeriv, points=points,
               faces=faces.tolist(), k_final=k_final,
               verdict=(m.group(3), m.group(1), m.group(2)) if m else None,
               n=n.tolist())
    return out


# ------------------------------------------------------------------ driver --

def run_jobs(jobs):
    def one(job):
        try:
            p = subprocess.run([sys.executable, __file__, "worker", json.dumps(job)],
                               capture_output=True, text=True, timeout=TIME_LIMIT,
                               cwd=os.environ.get("MANTA_SCRATCH", os.getcwd()),
                               env=dict(os.environ, PYTHONPATH=os.pathsep.join(
                                   [HERE, os.environ.get("PYTHONPATH", "")])))
        except subprocess.TimeoutExpired:
            return dict(job, ok=False, message=f"timeout {TIME_LIMIT}s")
        for line in reversed(p.stdout.splitlines()):
            if line.startswith("RESULT "):
                return json.loads(line[7:])
        return dict(job, ok=False, message=f"crashed: {p.returncode} {p.stderr[-200:]}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(one, jobs))


def cell(r):
    if not r["ok"]:
        return "     fail"
    return f"{r['error']:9.2e}"


def region():
    """The smallest wall density each form reaches, by steady solver.

    `step 1` is the w form with `max_newton_step = 1`: no Newton correction
    may change `w` by more than 1 at a node, i.e. `n` by more than a factor e.
    The density form needs no such limit.
    """
    variants = [
        ("n", "neumann", "Newton", None), ("w", "neumann", "Newton", None),
        ("w", "neumann", "Newton", 1.0),
        ("n", "neumann", "PseudoTransient", None), ("w", "neumann", "PseudoTransient", None),
        ("w", "neumann", "PseudoTransient", 1.0),
        ("n", "mixed", "Newton", None), ("w", "mixed", "Newton", 1.0),
        ("n", "mixed", "PseudoTransient", None), ("w", "mixed", "PseudoTransient", 1.0),
    ]
    walls = {"n": WALL + [0.0], "w": WALL}
    jobs = [dict(form=f, lower=lo, mode=m, mns=s, n_b=nb, cells=c, k=k)
            for f, lo, m, s in variants for nb in walls[f] for c, k in CONFIGS]
    res = run_jobs(jobs)
    header = " ".join(f"{c}c/k{k}".rjust(9) for c, k in CONFIGS)
    print("Relative L1 error of the density at the steady state; 'fail' = no answer.")
    print("rtol 1e-6, atol 1e-3; NewtonStep test at 0.33, Jacobian reuse 1; uniform mesh;")
    print("both forms start from WallMatchedDensity. '-' marks a negative density on the")
    print("201 sample points. Visits per point for 10 cells, k = 3.")
    for f, lo, m, s in variants:
        step = f", step {s:g}" if s else ""
        print(f"\n  {f} form, axis {lo}, {m}{step}")
        print(f"   {'n_b':>7} {header}  visits(10c/k3)")
        for nb in walls[f]:
            row = [r for r in res if (r["form"], r["lower"], r["mode"], r["mns"], r["n_b"]) == (f, lo, m, s, nb)]
            v = [r for r in row if (r["cells"], r["k"]) == (10, 3)][0]
            vis = f"{v['visits']:.0f}" if v["ok"] else "-"
            cells = [cell(r) + ("-" if r["ok"] and r["min_n"] < 0 else " ") for r in row]
            print(f"   {nb:7.0e} " + "".join(cells) + f"  {vis}")
        msgs = {r["message"].split(" with dt")[0] for r in res
                if not r["ok"] and (r["form"], r["lower"], r["mode"], r["mns"]) == (f, lo, m, s)}
        for msg in sorted(msgs)[:3]:
            print(f"     failure: {msg}")


def rate():
    """Newton's iterations and their distance to the converged discrete solution.

    The NewtonStep test at a falling threshold stops Newton one iteration later
    each time; the flux sweeps say how many iterations were taken (1 + n), and
    the distance to a run at 1e-10 says how far the iterate was.
    """
    tols = [1.0, 0.33, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    cases = [("n", 0.05), ("w", 0.05), ("w", 1e-6)]
    jobs = []
    for f, nb in cases:
        for t in tols + [1e-10]:
            jobs.append(dict(form=f, lower="neumann", mode="Newton", n_b=nb, cells=10, k=3,
                             step_tol=t, mns=1.0 if f == "w" else None))
    res = run_jobs(jobs)
    for f, nb in cases:
        rows = [r for r in res if (r["form"], r["n_b"]) == (f, nb)]
        ref = [r for r in rows if r["step_tol"] == 1e-10][0]
        if not ref["ok"]:
            print(f"{f} n_b={nb}: reference failed: {ref.get('message')}")
            continue
        nref = np.array(ref["n"])
        print(f"\n  {f} form, n_b = {nb:g}, 10 cells, k = 3, Newton, reuse 1")
        print(f"   {'step tol':>9} {'iters':>5} {'|n - n_conv|_1/|n_conv|_1':>26} {'ratio':>7}")
        seen = {}
        for r in rows:
            if not r["ok"] or r["step_tol"] == 1e-10:
                continue
            it = r["nflux"] // r["points"] - 1
            d = np.sum(np.abs(np.array(r["n"]) - nref)) / np.sum(np.abs(nref))
            seen.setdefault(it, (r["step_tol"], d))
        prev = None
        for it in sorted(seen):
            t, d = seen[it]
            ratio = f"{(d / prev) ** (1.0 / (it - pit)):7.3f}" if prev and d > 0 else ""
            print(f"   {t:9.0e} {it:5d} {d:26.3e} {ratio}")
            prev, pit = d, it


def adapt():
    """The adaptive sequence's verdict on each end, and its mesh and error."""
    jobs = []
    for f in ("n", "w"):
        for nb in (5e-2, 1e-2, 1e-3, 1e-6, 1e-10):
            for setup, extra in (("fixed", {"Superconvergent": True}),
                                 ("graded", {"Superconvergent": True, "MeshAdaptation": True,
                                             "MaxPolynomialDegree": 3})):
                jobs.append(dict(form=f, lower="neumann", mode="PseudoTransient", n_b=nb,
                                 cells=10, k=3, setup=setup, extra=extra,
                                 mns=1.0 if f == "w" else None))
    res = run_jobs(jobs)
    print("PseudoTransient, Superconvergent, 10 cells, k = 3; MeshAdaptation as in")
    print("python-examples/paper-figures/adaptivity.py. Roughness: each end cell's")
    print("decay-rate ratio to the interior median, graded above 2.")
    print(f"  {'form':>4} {'n_b':>7} {'setup':<7} {'lower/upper rough':>18} {'grade':>6} "
          f"{'cells':>5} {'wall cell':>9} {'axis cell':>9} {'error':>9} {'visits':>6}")
    for r in res:
        if not r["ok"]:
            print(f"  {r['form']:>4} {r['n_b']:7.0e} {r['setup']:<7} FAILED {r['message'][:80]}")
            continue
        fc = r["faces"]
        v = r["verdict"]
        rough = f"{v[1]}/{v[2]}" if v else "-"
        print(f"  {r['form']:>4} {r['n_b']:7.0e} {r['setup']:<7} {rough:>18} {v[0] if v else '-':>6} "
              f"{len(fc) - 1:5d} {fc[-1] - fc[-2]:9.2e} {fc[1] - fc[0]:9.2e} {r['error']:9.2e} "
              f"{r['visits']:6.0f}")


def transient():
    """Time marching to the steady state, without SuppressAlgebraicError."""
    variants = [("n", False), ("n", True), ("w", False), ("w", True)]
    walls = {"n": WALL + [0.0], "w": WALL}
    jobs = [dict(form=f, lower="neumann", mode="TimeMarch", n_b=nb, cells=c, k=k,
                 suppress=s, transient=True)
            for f, s in variants for nb in walls[f] for c, k in CONFIGS]
    res = run_jobs(jobs)
    header = " ".join(f"{c}c/k{k}".rjust(9) for c, k in CONFIGS)
    print("TimeMarch to t = 1e3, the w form through the du/dt source with aFn = 1.")
    for f, s in variants:
        print(f"\n  {f} form, SuppressAlgebraicError {s}")
        print(f"   {'n_b':>7} {header}  visits(10c/k3)")
        for nb in walls[f]:
            row = [r for r in res if (r["form"], r["suppress"], r["n_b"]) == (f, s, nb)]
            v = [r for r in row if (r["cells"], r["k"]) == (10, 3)][0]
            vis = f"{v['visits']:.0f}" if v["ok"] else "-"
            print(f"   {nb:7.0e} " + " ".join(cell(r) for r in row) + f"  {vis}")
        msgs = {r["message"] for r in res if not r["ok"] and (r["form"], r["suppress"]) == (f, s)}
        for msg in sorted(msgs)[:4]:
            print(f"     failure: {msg}")


# ------------------------------------------------------------ conservation --

def conservation_worker(job):
    """One closed-box transient; the content at every output time.

    `d_t (V' e^w) - d_x[ V' kappa e^w w_x ] = 0` with zero flux at both ends,
    which in `n = e^w` is linear diffusion; with `V' = 1` and
    `n0 = 1 + cos(pi x)/2` its solution is `1 + exp(-pi^2 kappa t) cos(pi x)/2`.
    The time term is the du/dt source of step 0b,
    `S = (a(x) - V' e^w) d_t w` beside the solver's `a(x) d_t w`.
    """
    import manta
    from netCDF4 import Dataset

    slab = job["vprime"] == "1"
    kappa = 1.0

    # Not a polynomial, so that no interpolatory rule integrates aFn d_t w_h
    # exactly: with V' = 1 + x and k = 2, a 3-point symmetric rule is exact for
    # the cubic and the aFn = V' row would pass for the wrong reason.
    def vp(x):
        return 1.0 if slab else 1.0 + 0.5 * np.sin(np.pi * x)

    class ClosedBox(manta.TransportSystem):
        regrid = manta.Regrid.InPlace

        def __init__(self):
            super().__init__(variables=[manta.Field(
                "w", "log density", "", lower=manta.Mixed(d=1.0), upper=manta.Mixed(d=1.0),
                source_reads_time_derivatives=True)])

        def a(self, x):
            return vp(x) if job["afn"] == "vprime" else 1.0

        def aFn(self, index, x):
            return self.a(x)

        def LowerBoundary(self, index, t):
            return 0.0

        def UpperBoundary(self, index, t):
            return 0.0

        def SigmaFn(self, index, s, x, t):
            return vp(x) * kappa * np.exp(s.u[0]) * s.q[0]

        def dSigmaFn_dq(self, index, s, x, t):
            return np.array([vp(x) * kappa * np.exp(s.u[0])])

        def dSigmaFn_du(self, index, s, x, t):
            return np.array([vp(x) * kappa * np.exp(s.u[0]) * s.q[0]])

        def Sources(self, index, s, x, t):
            return (self.a(x) - vp(x) * np.exp(s.u[0])) * s.udot[0]

        def dSources_du(self, index, s, x, t):
            return np.array([-vp(x) * np.exp(s.u[0]) * s.udot[0]])

        def dSources_dudot(self, index, s, x, t):
            return np.array([self.a(x) - vp(x) * np.exp(s.u[0])])

        def InitialValue(self, index, x):
            return float(np.log(1.0 + 0.5 * np.cos(np.pi * x)))

        def InitialDerivative(self, index, x):
            return float(-0.5 * np.pi * np.sin(np.pi * x) / (1.0 + 0.5 * np.cos(np.pi * x)))

    ncells, k, tol = job["cells"], job["k"], job["tol"]
    name = f"closedbox_{job['vprime']}_{job['afn']}_{ncells}_{k}_{tol:g}"
    case = ClosedBox()
    runner = manta.Runner(case)
    runner.configure({
        "OutputFilename": name, "PolynomialDegree": k, "GridSize": ncells,
        "LowerBoundary": 0.0, "UpperBoundary": 1.0,
        "RelativeTolerance": tol, "AbsoluteTolerance": tol,
        "delta_t": 0.01, "t_final": 0.1, "OutputPoints": 30 * ncells + 1,
        "MinStepSize": 1e-14,
        "WriteOutput": True, "WriteDatFile": False,
    })
    _, error, _ = _captured(runner.run)
    if error:
        return dict(job, ok=False, message=error)

    faces = np.asarray(runner.getCellBoundaries())
    nodes = np.asarray(manta.getPhysicsNodes(list(faces), k)).ravel()
    weights = np.asarray(manta.getPhysicsWeights(list(faces), k)).ravel()
    gl, glw = np.polynomial.legendre.leggauss(40)
    with Dataset(name + ".nc") as nc:
        t = np.array(nc.variables["t"][:])
        x = np.array(nc.variables["x"][:])
        w = np.array(nc.groups["w"].variables["u"][:])
    os.remove(name + ".nc")
    if os.path.exists(name + ".restart.nc"):
        os.remove(name + ".restart.nc")
    vpn = np.array([vp(xi) for xi in nodes])
    interp, exact_int, err = [], [], []
    for row in w:
        # u_h is a degree-k polynomial on each cell: recover it from the
        # output points strictly inside the cell, then read it at the nodes and
        # at a 40-point Gauss rule.
        wn = np.empty_like(nodes)
        integral = 0.0
        for c in range(len(faces) - 1):
            a, b = faces[c], faces[c + 1]
            inside = (x > a + 1e-12) & (x < b - 1e-12)
            xi = 2 * (x[inside] - a) / (b - a) - 1
            coef = np.polynomial.legendre.legfit(xi, row[inside], k)
            sel = slice(c * (k + 1), (c + 1) * (k + 1))
            wn[sel] = np.polynomial.legendre.legval(2 * (nodes[sel] - a) / (b - a) - 1, coef)
            xq = a + (gl + 1) * (b - a) / 2
            integral += np.sum(glw * (b - a) / 2 * np.array([vp(v) for v in xq])
                               * np.exp(np.polynomial.legendre.legval(gl, coef)))
        interp.append(float(np.sum(weights * vpn * np.exp(wn))))
        exact_int.append(float(integral))
    if slab:
        xs = np.linspace(0, 1, 201)
        ws = np.asarray(runner.getSolution(0, list(xs))).ravel()
        ne = 1.0 + 0.5 * np.exp(-np.pi ** 2 * kappa * t[-1]) * np.cos(np.pi * xs)
        err = float(np.max(np.abs(np.exp(ws) - ne)))
    else:
        err = None
    return dict(job, ok=True, t=t.tolist(), interp=interp, exact=exact_int, error=err)


def conservation():
    """The content of a closed box along a transient, by tolerance."""
    variants = [("1", "one"), ("1+sin", "one"), ("1+sin", "vprime")]
    tols = [1e-4, 1e-6, 1e-8, 1e-10]
    jobs = [dict(kind="conservation", vprime=v, afn=a, cells=c, k=k, tol=t)
            for v, a in variants for c, k in ((10, 2), (20, 2), (10, 3), (20, 3)) for t in tols]
    res = run_jobs(jobs)
    print("Closed box, d_t(V' e^w) - d_x[V' e^w w_x] = 0, zero flux at both ends,")
    print("n0 = 1 + cos(pi x)/2, t in [0, 0.1], rtol = atol = tol. The time term is the")
    print("du/dt source S = (aFn - V' e^w) d_t w. Columns: the largest relative change")
    print("over the output times of the interpolated content sum_K (I_h[V' e^w], 1)_K,")
    print("and of the integral of V' exp(w_h); max |exp(w_h) - n_exact| at t = 0.1 for")
    print("the slab.")
    print("V' = 1 + sin(pi x)/2 in the 1+sin rows.")
    print(f"  {'V':>6} {'aFn':>6} {'cells':>5} {'k':>2} {'tol':>6} {'interpolated':>13} "
          f"{'integral':>10} {'n error':>9}")
    for r in res:
        if not r["ok"]:
            print(f"  {r['vprime']:>6} {r['afn']:>6} {r['cells']:5d} {r['k']:2d} {r['tol']:6.0e} FAILED {r['message'][:60]}")
            continue
        ci, ce = np.array(r["interp"]), np.array(r["exact"])
        di = np.max(np.abs(ci - ci[0])) / ci[0]
        de = np.max(np.abs(ce - ce[0])) / ce[0]
        e = f"{r['error']:9.2e}" if r["error"] is not None else "        -"
        print(f"  {r['vprime']:>6} {r['afn']:>6} {r['cells']:5d} {r['k']:2d} {r['tol']:6.0e} "
              f"{di:13.2e} {de:10.2e} {e}")


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        sys.path.insert(0, HERE)
        job = json.loads(sys.argv[2])
        fn = conservation_worker if job.get("kind") == "conservation" else worker
        print("RESULT " + json.dumps(fn(job)))
    else:
        for name in sys.argv[1:]:
            globals()[name]()

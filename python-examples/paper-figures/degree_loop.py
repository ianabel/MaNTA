"""The degree loop on AdjointPoster, for the paper's Appendix C.2.

The case is

    -d/dx[ kappa0 u^(-3/2) u' ] = S0 exp(-(x - xc)^2 / W),   sigma(0) = 0,   u(1) = ub,

with kappa0 = 6, S0 = 50, xc = 0.3, W = 0.02, ub = 0.3, started from u = ub. Since
the flux is -2 kappa0 d/dx(u^(-1/2)), its steady state is closed form (exact()).

For each stabilization in TAUS this runs the degree loop from k = 2 on six cells
(DegreeTolerance 1e-9, base 10, increment cap 3), reads the estimate E at every
level from the log, and re-solves at each visited degree on its own to measure
the relative L2 error of u_h against the closed form. It prints tab:degree-loop
(the tau = 1 rows) and tab:degree-tau, and draws paper/figures/degree-loop.pdf.

AdjointPoster is a compiled case, so this drives the MaNTA executable:

    MANTA=$BUILD_DIR/MaNTA python3 degree_loop.py
"""
import os
import pathlib
import re
import subprocess
import sys
import tempfile

import numpy as np
from netCDF4 import Dataset
from scipy.integrate import quad
from scipy.special import erf

MANTA = os.environ.get("MANTA", "MaNTA")
DEST = (pathlib.Path(__file__).resolve().parents[3]
        / "paper" / "figures" / "degree-loop.pdf")

KAPPA0, S0, XC, W, UB = 6.0, 50.0, 0.3, 0.02, 0.3
TOL = 1.0e-9

# (label, tau, tauScaling)
TAUS = [("0.1", 0.1, "Constant"),
        ("1", 1.0, "Constant"),
        ("20", 20.0, "Constant"),
        ("local, tau0 = 1", 1.0, "Diffusive")]


def flux_integral(x):
    """Phi(x), the integral of the source from 0 to x."""
    return S0 * np.sqrt(np.pi * W) / 2 * (erf((x - XC) / np.sqrt(W))
                                          + erf(XC / np.sqrt(W)))


def exact(x):
    i = quad(flux_integral, x, 1.0, epsabs=1e-15, epsrel=1e-14, limit=200)[0]
    return (UB ** -0.5 - i / (2 * KAPPA0)) ** -2


def config(name, k, tau, scaling, adapt):
    return f"""[configuration]
TransportSystem = "AdjointPoster"
GridSize = 6
LowerBoundary = 0.0
UpperBoundary = 1.0
t_final = 1.0
delta_t = 0.05
OutputFilename = "{name}"
OutputPoints = 2001
SteadyStateSolver = "Newton"
SteadyStateTolerance = 1.0e-10
RelativeTolerance = 1.0e-13
AbsoluteTolerance = 1.0e-13
PolynomialDegree = {k}
tau = {tau}
tauScaling = "{scaling}"
""" + (f"""DegreeAdaptation = true
DegreeTolerance = {TOL}
MaxPolynomialDegree = 12
MaxDegreeIncrement = 3
""" if adapt else "Superconvergent = true\n")


def run(workdir, name, text):
    conf = workdir / f"{name}.conf"
    conf.write_text(text)
    out = subprocess.run([MANTA, str(conf)], cwd=workdir, capture_output=True,
                         text=True, check=True)
    with Dataset(workdir / f"{name}.nc") as d:
        x = np.array(d["x"][:])
        u = np.array(d["u"]["u"][-1])
    return out.stdout, x, u


def rel_l2(e, ref, x):
    return np.sqrt(np.trapezoid(e ** 2, x) / np.trapezoid(ref ** 2, x))


def main():
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp)
        uexact = None
        for label, tau, scaling in TAUS:
            log, x, u = run(work, "loop", config("loop", 2, tau, scaling, True))
            levels = [(int(k), float(e)) for k, e in
                      re.findall(r"k = (\d+): relative L2 error (\S+)", log)]
            if uexact is None:
                uexact = np.array([exact(xx) for xx in x])
            errors = []
            for k, _ in levels:
                _, xk, uk = run(work, "fixed", config("fixed", k, tau, scaling, False))
                errors.append(rel_l2(uk - uexact, uexact, xk))
            results[label] = dict(levels=levels, errors=errors, x=x, u=u)

    print("tab:degree-loop (tau = 1)")
    print(f"{'k':>3} {'E':>10} {'error':>10}")
    r = results["1"]
    for (k, e), err in zip(r["levels"], r["errors"]):
        print(f"{k:3d} {e:10.2e} {err:10.2e}")

    print("\ntab:degree-tau")
    print(f"{'tau':<16} {'degrees':<18} {'err/E k=2':>10} {'last':>6} {'final':>10}")
    for label, r in results.items():
        ks = ", ".join(str(k) for k, _ in r["levels"])
        first = r["errors"][0] / r["levels"][0][1]
        last = r["errors"][-1] / r["levels"][-1][1]
        print(f"{label:<16} {ks:<18} {first:10.3g} {last:6.3g} {r['errors'][-1]:10.2e}")

    plot(results["1"], uexact)


def plot(r, uexact):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
        "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#9c9c9c",
        "xtick.color": "#555555", "ytick.color": "#555555"})
    blue, orange, grid = "#257de0", "#f47230", "#d9d9d9"
    ink, faint = "#333333", "#555555"

    k = np.array([k for k, _ in r["levels"]])
    estimate = np.array([e for _, e in r["levels"]])
    error = np.array(r["errors"])
    x, u = r["x"], r["u"]
    faces = np.linspace(0.0, 1.0, 7)

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.6),
                               gridspec_kw={"wspace": 0.32})
    for f in faces:
        a.axvline(f, color=grid, lw=0.8, zorder=0)
    a.plot(x, np.full_like(x, UB), color=orange, lw=2, ls="--")
    a.plot(x, u, color=blue, lw=2)
    a.text(0.04, 0.315, "initial condition", color=ink, fontsize=8)
    a.text(0.47, 0.64, f"steady state, $k = {k[-1]}$", color=ink, fontsize=8)
    a.set_xlabel("$x$")
    a.set_ylabel("$u$")
    a.set_xlim(0, 1)
    a.set_ylim(0.25, 0.9)
    a.set_title("(a)", loc="left", fontsize=9)

    b.semilogy(k, error, color=orange, lw=2, marker="s", ms=6, mec="white", mew=1)
    b.semilogy(k, estimate, color=blue, lw=2, marker="o", ms=6, mec="white", mew=1)
    b.axhline(TOL, color="#9c9c9c", lw=0.8, ls=":")
    b.text(2.1, 1.6 * TOL, "tolerance $\\varepsilon$", color=faint, fontsize=8)
    b.text(6.0, 3e-3, "error against\nclosed form", color=ink, fontsize=8)
    b.text(2.4, 3e-6, "estimate $E$", color=ink, fontsize=8)
    b.set_xticks(k)
    b.set_xlabel("degree $k$")
    b.set_ylabel("relative $L^2$ error")
    b.yaxis.grid(True, color=grid, lw=0.5)
    b.set_axisbelow(True)
    b.set_title("(b)", loc="left", fontsize=9)

    fig.savefig(DEST, bbox_inches="tight")
    print(f"\nwrote {DEST}")


if __name__ == "__main__":
    sys.exit(main())

"""Shestakov's problem solved directly at u_b = 0, for the paper's sec:shestakov.

From the wall-matched start u_b + c^3 (L - x)^3 (1 + 3x) / 4 (diagnostics.py),
the steady state at u_b = 0 by Newton's method and by PseudoTransient, at the five
resolutions of tab:shestakov, over absolute tolerances 1e-3, 1e-7 and 1e-9:
the relative L1 error against the closed form and the minimum of u, or "fail".

    PYTHONPATH=$BUILD_DIR/python python3 shestakov_wall_zero.py
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent
                       / "shestakov-nonlinear"))

import diagnostics as d  # noqa: E402
import manta  # noqa: E402
from shestakov_nonlinear import ExactSolution, LX  # noqa: E402

CONFIGS = [(10, 1), (10, 2), (10, 3), (20, 2), (20, 3)]


def solve(ncells, k, mode, atol):
    runner = manta.Runner(d.Variant(0.0, d.ic_wall_matched(0.0)))
    runner.configure({
        "OutputFilename": "wall_zero", "WriteOutput": False, "WriteDatFile": False,
        "PolynomialDegree": k, "GridSize": ncells,
        "LowerBoundary": 0.0, "UpperBoundary": LX,
        "RelativeTolerance": 1e-6, "AbsoluteTolerance": atol,
        "delta_t": 1e3, "t_final": 1e3, "SteadyStateTolerance": 1e-11,
        "SteadyStateSolver": mode})
    runner.run_ss()
    x = np.linspace(0.0, LX, 2001)
    u = np.asarray(runner.getSolution(0, list(x))).reshape(-1)
    exact = ExactSolution(x, 0.0)
    return np.sum(np.abs(u - exact)) / np.sum(np.abs(exact)), u.min()


def main():
    print("cells/k:", "  ".join(f"{n}/{k}" for n, k in CONFIGS))
    for atol in (1e-3, 1e-7, 1e-9):
        for mode in ("Newton", "PseudoTransient"):
            row = []
            for n, k in CONFIGS:
                try:
                    err, umin = solve(n, k, mode, atol)
                    row.append(f"{err:.2e} (min {umin:.1e})")
                except Exception:
                    row.append("fail")
            print(f"atol {atol:g} {mode}: " + "; ".join(row), flush=True)


if __name__ == "__main__":
    main()

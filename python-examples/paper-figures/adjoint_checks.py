"""The adjoint numbers of the paper's Section 6 and sec:adjoint-results.

1. Gradient accuracy. On test_adjoint.py's problem,

       -d/dx( kappa du/dx ) = S  on (0, 1),  u(0) = u(1) = 0,  J = int u^2/2 dx,

   at kappa = 1.5, S = 2, k = 4 (exact), the gradient d J / d(kappa, S) by the
   adjoint and by central differences (h = 1e-4 p) of re-solves, each against the
   closed form, with the forward problem solved by PseudoTransient, Newton and
   TimeMarch.

2. tab:corrected. On AdjointTestProblem (test_cpp_cases.py's configuration), the
   raw and corrected objective and the bound J_err after solves stopped by each
   test, against a reference solved to a correction threshold of 1e-8, with the
   physics sweeps (residuals plus Jacobians) each took.

Run against a build's package directory:

    PYTHONPATH=$BUILD_DIR/python python3 adjoint_checks.py
"""
import pathlib
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "python" / "Tests"))

import manta  # noqa: E402
import test_adjoint as T  # noqa: E402
from test_cpp_cases import ADJOINT_TEST_PROBLEM  # noqa: E402


def gradient_accuracy(tmp):
    p0 = np.array([T.KAPPA0, T.SOURCE0])
    exact = T.exact_dG(*p0)
    print("gradient, relative error per parameter (kappa, S)")
    for mode in ("PseudoTransient", "Newton", "TimeMarch"):
        _, adjoint = T._solve_steady(p0, tmp / f"base-{mode}", mode)
        fd = T._fd_gradient(tmp, mode)
        rel = lambda a, b: np.abs(a - b) / np.abs(b)
        print(f"  {mode:16s} adjoint {rel(adjoint, exact)}  central differences "
              f"{rel(fd, exact)}")


def corrected_objective():
    def run(mode="PseudoTransient", **kw):
        r = manta.Runner("AdjointTestProblem")
        r.configure(dict(ADJOINT_TEST_PROBLEM, OutputFilename="corrected",
                         WriteOutput=False, SteadyStateSolver=mode, **kw))
        r.run_ss()
        s, e = r.steadyStats(), r.objectiveEstimate()
        first = lambda key: float(np.asarray(e[key])[0])
        return s, first("value"), first("corrected"), first("uncertainty")

    _, ref, _, _ = run(SteadyStateTest="NewtonStep", SteadyStateStepTolerance=1e-8)
    print("\ntab:corrected (reference %.15g)" % ref)
    tests = [("NewtonStep", "SteadyStateStepTolerance", t) for t in (3.3, 0.33, 1e-4)]
    tests += [("Residual", "SteadyStateTolerance", t) for t in (1e-1, 1e-2, 1e-3, 1e-4)]
    for mode in ("PseudoTransient", "Newton"):
        for test, key, threshold in tests:
            s, raw, corrected, bound = run(mode, SteadyStateTest=test, **{key: threshold})
            err = abs(raw - ref)
            print(f"  {mode:16s} {test:10s} {threshold:<7g} sweeps "
                  f"{s['residual_evaluations'] + s['jacobian_builds']:3d}  raw "
                  f"{err / abs(ref):.1e}  corrected {abs(corrected - ref) / abs(ref):.1e}"
                  f"  bound/error {bound / err if err else float('nan'):.3g}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        gradient_accuracy(pathlib.Path(tmp))
    corrected_objective()

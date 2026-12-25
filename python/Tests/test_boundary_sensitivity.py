"""Adjoint sensitivities to Dirichlet boundary data, at both ends.

`addLowerBoundarySensitivity` / `addUpperBoundarySensitivity` append one
parameter per (variable, end), and `accumulateAdjointGradients` gives it the
derivative of the residual with respect to the datum g_D. That datum enters the
residual twice, through `updateBoundaryConditions`'s RF_cellwise:

    q rows:  -< g_D, v n >         (n = -1 below, +1 above)
    u rows:  -< tau g_D, w >

and both terms have to be in F_p. Nothing covered this before: the upper end was
missing the tau term and the lower end had the q term's sign flipped as well,
and both converged runs reported a plausible G alongside the wrong dG/dg_D.

The physics is the JAX linear-diffusion example (python/Tests/JAXLinearDiffusion
and python-examples/jax-linear-diffusion) with its boundary values made
parameters. On [-1, 1] the steady state of -kappa u'' = S with u(-1) = g_L,
u(1) = g_R is the quadratic

    u = -S x^2 / (2 kappa) + (g_R - g_L) x / 2 + (g_L + g_R) / 2 + S / (2 kappa)

so at PolynomialDegree = 4 the solution and G = int 0.5 u^2 dx are both exact,
and the closed form is a reference rather than an approximation. The two data
are deliberately unequal: with g_L = g_R the problem is symmetric and
dG/dg_L = dG/dg_R, which would hide a sign error at one end.
"""

import numpy as np
import pytest

import manta as MaNTA

jax = pytest.importorskip("jax")

from JAXLinearDiffusion import JAXLinearDiffusion  # noqa: E402
from manta.jax import JAXAdjointProblem  # noqa: E402


@pytest.fixture(autouse=True, scope="module")
def _float64():
    """The tolerances below are far under float32 round-off, and JAX computes in
    float32 unless told otherwise. In float32 ||F|| bottoms out near 1.2e-7, the
    Newton correction against Absolute_tolerance = 1e-10 never gets under the
    NewtonStep test's 0.33, and the steady solve halves its way to the
    continuation-step limit (a transient run fails in IDA's corrector instead).
    Scoped to this module and restored, since it is process-wide."""
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


KAPPA = 2.0
SOURCE = 10.0  # JAXLinearDiffusion.source
G_LOWER, G_UPPER = 0.3, -0.2
TAU = 0.5


class DirichletData(JAXLinearDiffusion):
    """The example, with its two Dirichlet values as parameters."""

    def __init__(self, g_lower, g_upper):
        super().__init__({"Centre": 0.0, "kappa": KAPPA}, None)
        self.g_lower, self.g_upper = g_lower, g_upper

    def LowerBoundary(self, index, t):
        return self.g_lower

    def UpperBoundary(self, index, t):
        return self.g_upper

    def InitialValue(self, index, x):
        # the line between the two data rather than the example's narrow
        # Gaussian, which is ~0 at x = +-1 and so jumps to the data at both
        # ends -- IDA_ERR_FAIL on the first step at this resolution
        return self.g_lower * (1 - x) / 2 + self.g_upper * (1 + x) / 2

    def createAdjointProblem(self):
        adjoint = JAXAdjointProblem(self, self.g)
        adjoint.addLowerBoundarySensitivity(0)  # boundary column 0
        adjoint.addUpperBoundarySensitivity(0)  # boundary column 1
        return adjoint


def _gauss(f):
    x, w = np.polynomial.legendre.leggauss(8)  # exact to degree 15 on [-1, 1]
    return float(np.sum(w * f(x)))


def exact(g_lower, g_upper):
    """G and (dG/dg_L, dG/dg_R) for the steady state."""

    def u(x):
        return (
            -SOURCE * x**2 / (2 * KAPPA)
            + (g_upper - g_lower) * x / 2
            + (g_lower + g_upper) / 2
            + SOURCE / (2 * KAPPA)
        )

    G = _gauss(lambda x: 0.5 * u(x) ** 2)
    dG = np.array(
        [
            _gauss(lambda x: u(x) * (1 - x) / 2),  # du/dg_L = (1 - x) / 2
            _gauss(lambda x: u(x) * (1 + x) / 2),  # du/dg_R = (1 + x) / 2
        ]
    )
    return G, dG


def solve(g_lower, g_upper, tmp_path):
    runner = MaNTA.Runner(DirichletData(g_lower, g_upper))
    runner.configure(
        {
            "PolynomialDegree": 4,
            "GridSize": 6,
            "LowerBoundary": -1.0,
            "UpperBoundary": 1.0,
            "tau": TAU,
            "delta_t": 0.5,
            "Relative_tolerance": 1e-8,
            "Absolute_tolerance": [1e-10],
            "MinStepSize": 1e-12,
            # linear, so the undamped Newton solve converges in two iterations
            "SteadyStateSolver": "Newton",
            "SteadyStateTolerance": 1e-11,
            "solveAdjoint": True,
            "OutputFilename": str(tmp_path / "boundary_sensitivity"),
            "WriteOutput": False,
        }
    )
    runner.run_ss()
    G, gradients = runner.getAdjointGradients()
    return float(np.asarray(G)[0]), np.asarray(gradients["G_p_boundary"]).reshape(-1)


def test_the_objective_matches_the_closed_form(tmp_path):
    G, _ = solve(G_LOWER, G_UPPER, tmp_path)
    assert G == pytest.approx(exact(G_LOWER, G_UPPER)[0], rel=1e-8)


def test_boundary_sensitivities_match_the_closed_form(tmp_path):
    _, dG = solve(G_LOWER, G_UPPER, tmp_path)
    reference = exact(G_LOWER, G_UPPER)[1]
    assert dG.shape == (2,), dG.shape
    np.testing.assert_allclose(
        dG, reference, rtol=1e-8, err_msg="columns are (lower, upper)"
    )


def test_boundary_sensitivities_match_finite_differences(tmp_path):
    """Independent of the closed form: G is quadratic in the data, so a central
    difference is exact up to round-off and the solver tolerance."""
    _, dG = solve(G_LOWER, G_UPPER, tmp_path)
    h = 1e-4
    fd = np.array(
        [
            solve(G_LOWER + h, G_UPPER, tmp_path)[0] - solve(G_LOWER - h, G_UPPER, tmp_path)[0],
            solve(G_LOWER, G_UPPER + h, tmp_path)[0] - solve(G_LOWER, G_UPPER - h, tmp_path)[0],
        ]
    ) / (2 * h)
    np.testing.assert_allclose(dG, fd, rtol=1e-6, err_msg="columns are (lower, upper)")


# --------------------------------------------------------------------------
# Part B: a Mixed end's datum is a parameter too.
#
# F_p is 3*nVars*(k+1) + nAux*(k+1) tall -- no lambda rows -- so a datum that
# reaches the residual through L_global in the trace row has nowhere to land,
# and accumulateAdjointGradients refuses rather than return the Dirichlet-shaped
# term, which would be a plausible wrong gradient beside a correct G. Giving F_p
# its lambda rows lifts that refusal; Mixed's c is a parameter in the same row.
#
# Finite differences rather than a closed form: the Robin steady state is
# derivable, but the point here is the gradient, and a derivation I get wrong
# fails identically to the bug.
# --------------------------------------------------------------------------

MIXED_A, MIXED_D = 2.0, 1.0


class MixedData(JAXLinearDiffusion):
    """Lower end Mixed with its datum a parameter; upper end Dirichlet."""

    def __init__(self, c_lower, g_upper):
        super().__init__({"Centre": 0.0, "kappa": KAPPA}, None,
                         lower=MaNTA.Mixed(a=MIXED_A, d=MIXED_D))
        self.c_lower, self.g_upper = c_lower, g_upper

    def LowerBoundary(self, index, t):
        return self.c_lower

    def UpperBoundary(self, index, t):
        return self.g_upper

    def InitialValue(self, index, x):
        return self.g_upper

    def createAdjointProblem(self):
        adjoint = JAXAdjointProblem(self, self.g)
        adjoint.addLowerBoundarySensitivity(0)
        return adjoint


def solve_mixed(c_lower, g_upper, tmp_path):
    runner = MaNTA.Runner(MixedData(c_lower, g_upper))
    runner.configure(
        {
            "PolynomialDegree": 4,
            "GridSize": 6,
            "LowerBoundary": -1.0,
            "UpperBoundary": 1.0,
            "tau": TAU,
            "delta_t": 0.5,
            "Relative_tolerance": 1e-8,
            "Absolute_tolerance": [1e-10],
            "MinStepSize": 1e-12,
            "SteadyStateSolver": "Newton",
            "SteadyStateTolerance": 1e-11,
            "solveAdjoint": True,
            "OutputFilename": str(tmp_path / "mixed_sensitivity"),
            "WriteOutput": False,
        }
    )
    runner.run_ss()
    G, gradients = runner.getAdjointGradients()
    return float(np.asarray(G)[0]), np.asarray(gradients["G_p_boundary"]).reshape(-1)


def test_a_mixed_end_datum_has_a_gradient(tmp_path):
    """The refusal is lifted and the gradient is right.

    Replaces test_mixed_boundary.py's
    test_a_boundary_sensitivity_on_a_mixed_end_is_refused, which pins the
    behaviour this removes.
    """
    c, g_upper, h = 0.4, -0.2, 1e-5
    _, grad = solve_mixed(c, g_upper, tmp_path)
    G_plus, _ = solve_mixed(c + h, g_upper, tmp_path)
    G_minus, _ = solve_mixed(c - h, g_upper, tmp_path)
    fd = (G_plus - G_minus) / (2 * h)
    assert grad.shape == (1,)
    assert abs(grad[0] - fd) <= 1e-6 * max(abs(fd), 1.0)


# --------------------------------------------------------------------------
# ...and a general end's datum, through the row itself rather than L_global.
# A linear row's parameter is its c_r, so the solver supplies d(row)/dc_r = -1
# and the kind supplies the rest: a trace row is assigned, a flux row is added
# scaled by the normal. Finite differences again.
# --------------------------------------------------------------------------


class TraceRowData(JAXLinearDiffusion):
    """Lower end a linear TraceRow, 1.0 * lambda_0 = c; upper end Dirichlet."""

    def __init__(self, c_lower, g_upper):
        super().__init__({"Centre": 0.0, "kappa": KAPPA}, None,
                         lower=MaNTA.TraceRow([1.0]))
        self.c_lower, self.g_upper = c_lower, g_upper

    def LowerBoundary(self, index, t):
        return self.c_lower

    def UpperBoundary(self, index, t):
        return self.g_upper

    def InitialValue(self, index, x):
        return self.c_lower * (1 - x) / 2 + self.g_upper * (1 + x) / 2

    def createAdjointProblem(self):
        adjoint = JAXAdjointProblem(self, self.g)
        adjoint.addLowerBoundarySensitivity(0)
        return adjoint


def solve_trace_row(c_lower, g_upper, tmp_path):
    runner = MaNTA.Runner(TraceRowData(c_lower, g_upper))
    runner.configure(
        {
            "PolynomialDegree": 4,
            "GridSize": 6,
            "LowerBoundary": -1.0,
            "UpperBoundary": 1.0,
            "tau": TAU,
            "delta_t": 0.5,
            "Relative_tolerance": 1e-8,
            "Absolute_tolerance": [1e-10],
            "MinStepSize": 1e-12,
            "SteadyStateSolver": "Newton",
            "SteadyStateTolerance": 1e-11,
            "solveAdjoint": True,
            "OutputFilename": str(tmp_path / "trace_row_sensitivity"),
            "WriteOutput": False,
        }
    )
    runner.run_ss()
    G, gradients = runner.getAdjointGradients()
    return float(np.asarray(G)[0]), np.asarray(gradients["G_p_boundary"]).reshape(-1)


def test_a_trace_rows_datum_has_a_gradient(tmp_path):
    """A general end's datum is differentiable, and against the right sign.

    A TraceRow with a = [1] is Dirichlet imposed strongly, so dG/dc here should
    match the Dirichlet dG/dg_L of the closed form above to the discretisation.
    That makes this a sign check as well as a finite-difference check: the trace
    row's -1 and the Dirichlet path's F_p terms must agree.
    """
    c, g_upper, h = 0.3, -0.2, 1e-5
    _, grad = solve_trace_row(c, g_upper, tmp_path)
    G_plus, _ = solve_trace_row(c + h, g_upper, tmp_path)
    G_minus, _ = solve_trace_row(c - h, g_upper, tmp_path)
    fd = (G_plus - G_minus) / (2 * h)
    assert grad.shape == (1,)
    assert abs(grad[0] - fd) <= 1e-6 * max(abs(fd), 1.0)

    # and it agrees with the Dirichlet answer, which is the same condition
    _, dG_exact = exact(c, g_upper)
    assert abs(grad[0] - dG_exact[0]) <= 1e-6 * abs(dG_exact[0])


class FluxRowData(JAXLinearDiffusion):
    """Lower end a linear FluxRow, 1.0 * q_0 = c -- the same condition Mixed(b=1)
    imposes, but reaching the residual through the row rather than L_global, and
    scaled by the normal. The two must give the same gradient."""

    def __init__(self, c_lower, g_upper):
        super().__init__({"Centre": 0.0, "kappa": KAPPA}, None,
                         lower=MaNTA.FluxRow(b=[1.0]))
        self.c_lower, self.g_upper = c_lower, g_upper

    def LowerBoundary(self, index, t):
        return self.c_lower

    def UpperBoundary(self, index, t):
        return self.g_upper

    def InitialValue(self, index, x):
        return self.g_upper

    def createAdjointProblem(self):
        adjoint = JAXAdjointProblem(self, self.g)
        adjoint.addLowerBoundarySensitivity(0)
        return adjoint


class MixedBRowData(FluxRowData):
    """The same condition as Mixed(b=1), for the comparison."""

    def __init__(self, c_lower, g_upper):
        JAXLinearDiffusion.__init__(self, {"Centre": 0.0, "kappa": KAPPA}, None,
                                    lower=MaNTA.Mixed(b=1.0))
        self.c_lower, self.g_upper = c_lower, g_upper


def _solve(system, tmp_path, tag):
    runner = MaNTA.Runner(system)
    runner.configure(
        {
            "PolynomialDegree": 4, "GridSize": 6,
            "LowerBoundary": -1.0, "UpperBoundary": 1.0, "tau": TAU,
            "delta_t": 0.5, "Relative_tolerance": 1e-8,
            "Absolute_tolerance": [1e-10], "MinStepSize": 1e-12,
            "SteadyStateSolver": "Newton", "SteadyStateTolerance": 1e-11,
            "solveAdjoint": True,
            "OutputFilename": str(tmp_path / tag), "WriteOutput": False,
        }
    )
    runner.run_ss()
    G, gradients = runner.getAdjointGradients()
    return float(np.asarray(G)[0]), np.asarray(gradients["G_p_boundary"]).reshape(-1)


def test_a_flux_rows_datum_has_a_gradient(tmp_path):
    """The normal scaling is the risk here: a flux row contributes -n where a
    Mixed datum contributes +1 below, and the two routes must agree because
    FluxRow(b=[1]) and Mixed(b=1) are the same condition."""
    c, g_upper, h = 0.25, -0.2, 1e-5
    G_flux, grad = _solve(FluxRowData(c, g_upper), tmp_path, "flux_row")
    G_plus, _ = _solve(FluxRowData(c + h, g_upper), tmp_path, "flux_row_p")
    G_minus, _ = _solve(FluxRowData(c - h, g_upper), tmp_path, "flux_row_m")
    fd = (G_plus - G_minus) / (2 * h)
    assert abs(grad[0] - fd) <= 1e-6 * max(abs(fd), 1.0)

    G_mixed, grad_mixed = _solve(MixedBRowData(c, g_upper), tmp_path, "mixed_b")
    assert abs(G_flux - G_mixed) <= 1e-9 * max(abs(G_mixed), 1.0)
    assert abs(grad[0] - grad_mixed[0]) <= 1e-7 * max(abs(grad_mixed[0]), 1.0)


# --------------------------------------------------------------------------
# A hook row's parameter derivative, through dBoundaryRows_dp. A linear row's
# datum is its own parameter and SystemSolver supplies -1; a hook row computes
# the whole row, so only the case knows how a parameter enters it.
# --------------------------------------------------------------------------


class HookRowData(JAXLinearDiffusion):
    """A nonlinear trace row, lambda_0^2 - c = 0, so the end sits at sqrt(c).

    Nonlinear on purpose: a linear hook row would pass even if the derivative
    were being taken at the wrong state.
    """

    def __init__(self, c_lower, g_upper):
        super().__init__({"Centre": 0.0, "kappa": KAPPA}, None,
                         lower=MaNTA.TraceRow())
        self.c_lower, self.g_upper = c_lower, g_upper

    def BoundaryRows(self, side, face, t):
        return np.array([face.u[0] * face.u[0] - self.c_lower])

    def dBoundaryRows(self, side, face, t):
        return {"lambda": np.array([[2.0 * face.u[0]]])}

    def dBoundaryRows_dt(self, side, face, t):
        return np.zeros(1)

    def UpperBoundary(self, index, t):
        return self.g_upper

    def InitialValue(self, index, x):
        return np.sqrt(self.c_lower) * (1 - x) / 2 + self.g_upper * (1 + x) / 2

    def createAdjointProblem(self):
        parent = self

        class _Adjoint(JAXAdjointProblem):
            def dBoundaryRows_dp(self, side, face, t):
                # nVars x np, not nVars x 1: the block covers every parameter,
                # and only the boundary one appears in this row. The boundary
                # sensitivities are appended last, so it is the final column.
                out = np.zeros((1, self.np))
                out[0, self.np - 1] = -1.0  # row 0 is lambda_0^2 - c
                return out

        adjoint = _Adjoint(self, self.g)
        adjoint.addLowerBoundarySensitivity(0)
        return adjoint


def test_a_hook_rows_parameter_derivative_is_used(tmp_path):
    """The gradient comes from dBoundaryRows_dp, and matches finite differences."""
    c, g_upper, h = 1.44, -0.2, 1e-5
    _, grad = _solve(HookRowData(c, g_upper), tmp_path, "hook_row")
    G_plus, _ = _solve(HookRowData(c + h, g_upper), tmp_path, "hook_row_p")
    G_minus, _ = _solve(HookRowData(c - h, g_upper), tmp_path, "hook_row_m")
    fd = (G_plus - G_minus) / (2 * h)
    assert grad.shape == (1,)
    assert abs(grad[0] - fd) <= 1e-5 * max(abs(fd), 1.0)

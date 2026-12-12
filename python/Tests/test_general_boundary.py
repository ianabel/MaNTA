"""General boundary rows (TraceRow and FluxRow), from Python.

The assembly is covered in C++ (Tests/UnitTests/GeneralBoundaryTests.cpp). What
is Python-specific, and what this file covers:

  * linear rows declared through `manta.TraceRow(a)` and `manta.FluxRow(a, b, d)`
    reach the closed form they imply, across two variables;
  * a nonlinear row from a Python `BoundaryRows`, with its derivatives returned
    as a dict of blocks, reaches its closed form;
  * the kinds, predicates and repr a case can read back;
  * a hook row with no hook is refused, naming the hook.
"""

import numpy as np
import pytest

import manta


def settings(tmp_path, stem, degree=3, cells=6):
    return {
        "PolynomialDegree": degree,
        "GridSize": cells,
        "LowerBoundary": 0.0,
        "UpperBoundary": 1.0,
        "delta_t": 10.0,
        "Relative_tolerance": 1e-8,
        "Absolute_tolerance": [1e-9],
        "MinStepSize": 1e-12,
        "SuppressAlgebraicError": True,
        "OutputFilename": str(tmp_path / stem),
        "WriteOutput": False,
    }


XS = [0.0, 0.25, 0.5, 0.75, 1.0]


class CoupledDiffusion(manta.TransportSystem):
    """sigma_hat_i = kappa_i q_i with kappa = (1, 2), no source: linear profiles."""

    def __init__(self, lower, upper, c_lower, c_upper):
        type(self).variables = [
            manta.Field("u0", "", "", lower=lower[0], upper=upper[0]),
            manta.Field("u1", "", "", lower=lower[1], upper=upper[1]),
        ]
        super().__init__()
        self.c_lower = c_lower
        self.c_upper = c_upper

    kappa = (1.0, 2.0)

    def SigmaFn(self, i, s, x, t):
        return self.kappa[i] * s.q[i]

    def Sources(self, i, s, x, t):
        return 0.0

    def dSigmaFn_dq(self, i, s, x, t):
        out = np.zeros(2)
        out[i] = self.kappa[i]
        return out

    def InitialValue(self, i, x):
        return 1.0 + 0.5 * i + np.sin(np.pi * x)

    def InitialDerivative(self, i, x):
        return np.pi * np.cos(np.pi * x)

    def LowerBoundary(self, i, t):
        return self.c_lower[i]

    def UpperBoundary(self, i, t):
        return self.c_upper[i]


def relaxed(system, tmp_path, stem, **kw):
    runner = manta.Runner(system)
    runner.configure(settings(tmp_path, stem, **kw))
    runner.run(10.0)
    n = len(type(system).variables)
    return [np.asarray(runner.getSolution(v, XS)).reshape(-1) for v in range(n)]


def test_linear_coupled_rows_reach_their_closed_form(tmp_path):
    """lambda_0 + 2 lambda_1 = 3 and q_1 = 0.5 below; u = (1, 2) above.

    So u_1 = 1.5 + 0.5 x, u_0(0) = 3 - 2(1.5) = 0, and u_0 = x.
    """
    system = CoupledDiffusion(
        (manta.TraceRow([1.0, 2.0]), manta.FluxRow(b=[0.0, 1.0])),
        (manta.Dirichlet, manta.Dirichlet),
        (3.0, 0.5), (1.0, 2.0))
    u0, u1 = relaxed(system, tmp_path, "general_linear")
    xs = np.array(XS)
    assert np.allclose(u0, xs, atol=1e-8), u0
    assert np.allclose(u1, 1.5 + 0.5 * xs, atol=1e-8), u1


class PressureRow(CoupledDiffusion):
    """lambda_0 lambda_1 = 2 as a hook trace row, beside the linear q_1 = 0.5."""

    def __init__(self):
        super().__init__((manta.TraceRow(), manta.FluxRow(b=[0.0, 1.0])),
                         (manta.Dirichlet, manta.Dirichlet),
                         (0.0, 0.5), (1.0, 2.0))

    def BoundaryRows(self, side, face, t):
        assert side == manta.BoundarySide.Lower
        return np.array([face.u[0] * face.u[1] - 2.0, 0.0])

    def dBoundaryRows(self, side, face, t):
        lam = np.zeros((2, 2))
        lam[0, 0] = face.u[1]
        lam[0, 1] = face.u[0]
        return {"lambda": lam}

    def dBoundaryRows_dt(self, side, face, t):
        return np.zeros(2)


def test_a_python_hook_row_reaches_its_closed_form(tmp_path):
    """u_1 = 1.5 + 0.5 x, u_0(0) = 2 / 1.5, so u_0 = 4/3 - x/3."""
    u0, u1 = relaxed(PressureRow(), tmp_path, "general_pressure")
    xs = np.array(XS)
    assert np.allclose(u0, 4.0 / 3.0 - xs / 3.0, atol=1e-8), u0
    assert np.allclose(u1, 1.5 + 0.5 * xs, atol=1e-8), u1


def test_the_kinds_read_back():
    system = PressureRow()
    assert system.isLowerBoundaryGeneral(0) and system.isLowerBoundaryGeneral(1)
    assert not system.isUpperBoundaryGeneral(0)
    assert system.lowerBoundaryKind(0) == manta.BoundaryKind.TraceRow
    assert system.lowerBoundaryKind(1) == manta.BoundaryKind.FluxRow
    flux = system.lowerBoundaryCondition(1)
    assert list(flux.rowB) == [0.0, 1.0] and list(flux.rowA) == [0.0, 0.0]
    assert "from BoundaryRows" in repr(system.lowerBoundaryCondition(0))
    assert "FluxRow" in repr(flux)


def test_a_malformed_row_is_refused():
    with pytest.raises(Exception, match="one per variable"):
        CoupledDiffusion((manta.TraceRow([1.0]), manta.Dirichlet),
                         (manta.Dirichlet, manta.Dirichlet), (0, 0), (0, 0))


def test_a_hook_row_with_no_hook_says_so(tmp_path):
    system = CoupledDiffusion((manta.TraceRow(), manta.FluxRow(b=[0.0, 1.0])),
                              (manta.Dirichlet, manta.Dirichlet), (0, 0.5), (1, 2))
    runner = manta.Runner(system)
    runner.configure(settings(tmp_path, "general_no_hook"))
    with pytest.raises(Exception, match="BoundaryRows"):
        runner.run(10.0)

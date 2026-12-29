"""The flux balance from a Runner.configure dict: SteadyStateTest = "FluxBalance"
and MeasureFluxBalance.

The measure against a true error, the stopping rule, slicing and the cost are
Tests/UnitTests/FluxBalanceTests.cpp. What is only reachable here is the dict
surface and what steadyStats() hands a driver.

The case is a stiff critical-gradient diffusion, -d_x(x (0.2 + 20 f(q)) q) = S(x)
on [0, 1], with no flux at x = 0.
"""

import numpy as np
import pytest

import manta as MaNTA

NCELLS = 10


class Stiff(MaNTA.TransportSystem):
    variables = [MaNTA.Field("T", "", "", lower=MaNTA.Mixed(d=1.0), upper=MaNTA.Dirichlet)]

    @staticmethod
    def soft(q):
        z = (-q - 1.0) / 0.1
        return 0.1 * np.logaddexp(0.0, z), 1.0 / (1.0 + np.exp(-z))

    def SigmaFn(self, i, state, x, t):
        q = state.q[0]
        return x * (0.2 + 20.0 * self.soft(q)[0]) * q

    def dSigmaFn_dq(self, i, state, x, t):
        q = state.q[0]
        f, d = self.soft(q)
        return np.array([x * (0.2 + 20.0 * f - 20.0 * d * q)])

    def Sources(self, i, state, x, t):
        return 4.0 * x * np.exp(-((x / 0.35) ** 2))

    def LowerBoundary(self, i, t):
        return 0.0

    def UpperBoundary(self, i, t):
        return 0.2

    def InitialValue(self, i, x):
        return 0.2 + 1.2 * (1.0 - x * x)

    def InitialDerivative(self, i, x):
        return -2.4 * x


class WithScalar(Stiff):
    scalars = [MaNTA.Scalar("mu", "", "")]


def config(tmp_path, **overrides):
    cfg = {
        "PolynomialDegree": 3,
        "GridSize": NCELLS,
        "LowerBoundary": 0.0,
        "UpperBoundary": 1.0,
        "delta_t": 1.0,
        "RelativeTolerance": 1e-6,
        "AbsoluteTolerance": 1e-6,
        "SteadyStateSolve": True,
        "OutputFilename": str(tmp_path / "flux_balance"),
        "WriteOutput": False,
    }
    cfg.update(overrides)
    return cfg


def solve(tmp_path, **overrides):
    runner = MaNTA.Runner(Stiff())
    runner.configure(config(tmp_path, **overrides))
    runner.run_ss()
    return runner.steadyStats()


def test_the_arrays_a_driver_reads(tmp_path):
    stats = solve(tmp_path, MeasureFluxBalance=True)
    needed, model, ratio = stats["flux_needed"], stats["flux_model"], stats["flux_balance_ratio"]
    faces = stats["flux_faces"]
    assert needed.shape == model.shape == ratio.shape == (1, 2 * NCELLS)
    np.testing.assert_allclose(faces[::2], np.arange(NCELLS) / NCELLS, atol=1e-14)
    np.testing.assert_allclose(faces[1::2], (1 + np.arange(NCELLS)) / NCELLS, atol=1e-14)
    # The needed flux is minus the source inside the face, in sigma_hat's sign.
    exact = -2.0 * 0.35**2 * (1.0 - np.exp(-((faces / 0.35) ** 2)))
    np.testing.assert_allclose(needed[0], exact, atol=1e-4)
    peak = np.abs(needed).max()
    np.testing.assert_allclose(
        ratio, (needed - model) / np.maximum(np.abs(needed), 0.1 * peak), rtol=1e-12
    )
    assert stats["flux_balance"] == np.abs(ratio).max()


def test_nothing_is_measured_unless_asked(tmp_path):
    stats = solve(tmp_path)
    assert np.isnan(stats["flux_balance"])
    assert stats["flux_needed"].size == stats["flux_faces"].size == 0


def test_the_test_stops_the_solve(tmp_path):
    full = solve(tmp_path)
    stats = solve(tmp_path, SteadyStateTest="FluxBalance", FluxBalanceTolerance=0.05)
    assert stats["outcome"] == MaNTA.SteadyOutcome.Converged
    assert stats["flux_balance"] <= 0.05
    assert stats["jacobian_builds"] < full["jacobian_builds"]


def test_a_mesh_that_cannot_meet_the_target_says_so(tmp_path):
    runner = MaNTA.Runner(Stiff())
    runner.configure(config(tmp_path, SteadyStateTest="FluxBalance", FluxBalanceTolerance=1e-6))
    with MaNTA.SteadySolve(runner, estimate=False) as slices:
        outcomes = [outcome for outcome, _ in slices]
    assert outcomes[-1] == MaNTA.SteadyOutcome.MeshLimited


@pytest.mark.parametrize(
    "overrides, needle",
    [
        ({"SteadyStateTest": "FluxBalance"}, "FluxBalanceTolerance"),
        ({"SteadyStateTest": "FluxBalance", "FluxBalanceTolerance": [0.1, 0.1]}, "one each"),
        ({"SteadyStateTest": "FluxBalance", "FluxBalanceTolerance": -0.1}, "positive"),
        ({"MeasureFluxBalance": True, "FluxBalanceFloor": 0.0}, "FluxBalanceFloor"),
        ({"FluxBalanceTolerance": 0.1}, "only the FluxBalance test"),
    ],
)
def test_misconfiguration_is_refused(tmp_path, overrides, needle):
    with pytest.raises((ValueError, RuntimeError), match=needle):
        MaNTA.Runner(Stiff()).configure(config(tmp_path, **overrides))


def test_global_scalars_are_refused(tmp_path):
    with pytest.raises((ValueError, RuntimeError), match="global scalars"):
        MaNTA.Runner(WithScalar()).configure(
            config(tmp_path, SteadyStateTest="FluxBalance", FluxBalanceTolerance=0.1)
        )

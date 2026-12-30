"""An initial state formed from the geometry, from Python.

The C++ half shipped in two pieces: the three-stage initial condition (step 5a
of GEOMETRY-IO-PLAN, PR #148) and the model's own restart data (5b, PR #150).
Neither bound anything, so a Python case could not declare the flag and a
Python model could neither solve an initial equilibrium nor read its own
restart file.

The chicken-and-egg this exists for: the geometry is a function of the
transport state, and a mirror's initial condition is naturally a *physical*
profile -- ``n(x)``, not the content ``V'(x) n(x)`` that MaNTA evolves -- so
neither can be formed first. The way out is that the profile depends on
neither: the case gives ``n``, the model solves its equilibrium from it, and
the case forms ``u0 = V' n`` on the result.

So the oracle is that identity and not a plumbing check. With the flag, the
initial ``N`` divided by the initial ``V'`` is the profile the case gave, to
the interpolation error of the basis; without it, the same case's pointwise
guess uses the wall's ``pi a^2`` in place of ``V'`` and lands up to 8% away --
which is far outside that error, so the two runs are told apart by the
geometry and by nothing else.
"""

import contextlib
import math
import os

import numpy as np
import pytest
from netCDF4 import Dataset

import manta as MaNTA

from test_cpp_cases import remove_output
from test_field_coupling import BASE
from theta_pinch_case import PythonThetaPinch
from theta_pinch_balance import PythonPressureBalance


EDGE, CENTRE = 0.1, 1.0

# The initial state is interpolated at the basis nodes and written by
# evaluating the DG polynomial on the output grid, so N / V' at an output point
# is the interpolant of V' n divided by V', not n. Measured worst gap on this
# grid (k = 3, 6 cells): 9.8e-07. The control -- the same case without the flag,
# which uses the wall's pi a^2 in place of V' -- measures 3.9e-02, four orders
# of magnitude away, so the threshold can sit anywhere between with room on
# both sides.
INTERPOLATION_GAP = 1e-5


def profile(x):
    return EDGE + (CENTRE - EDGE) * (1.0 - x * x)


class ThetaPinchFromGeometry(PythonThetaPinch):
    """N = V' n at t0, with n the case's own profile and V' the model's.

    The pointwise ``InitialValue`` it inherits is the same profile times the
    wall's ``pi a^2`` -- the best a case can do without the geometry, and the
    control this is measured against. It is still supplied, because it seeds
    pass 0 of the Picard loop and because the contract says every case gives an
    initial guess before it has a geometry.
    """

    initialStateReadsGeometry = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.profile_calls = []
        self.state_calls = []
        self.plans = []

    def prepareEvaluation(self, plan):
        self.plans.append(plan)

    def InitialProfilesAt(self, points, t0):
        self.profile_calls.append((len(points), t0))
        n = profile(np.asarray(points))
        return {"n": n, "p": self.T * n}

    def InitialState(self, at, points, t0):
        g = np.asarray(at["Geometry"])
        self.state_calls.append((g.shape, np.max(np.abs(at["Variable"])), t0))
        n = profile(np.asarray(points))
        return {"Variable": (g[:, 0] * n)[:, None], "Aux": (self.T * n)[:, None]}


class BalanceFromProfiles(PythonPressureBalance):
    """The port, with an initial equilibrium solved from the case's pressure."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.initial_calls = []
        self.restart_calls = []

    def InitialEquilibrium(self, profiles, points, weights, t0):
        self.initial_calls.append((sorted(profiles), len(points), len(weights), t0))
        if "p" not in profiles:
            return None
        p = np.asarray(profiles["p"])[:, None]
        return self.Solve({"Aux": p}, points, weights, t0, None)


class PlainDiffusion(MaNTA.TransportSystem):
    """The flag with no model attached: the geometry rows are empty and the
    case has one initial-condition path rather than two that must agree."""

    variables = [MaNTA.Field("u", "a diffused quantity", "",
                             lower=MaNTA.Dirichlet, upper=MaNTA.Dirichlet)]
    initialStateReadsGeometry = True

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.geometry_shapes = []

    def SigmaFn(self, i, s, x, t):
        return s.q[0]

    def Sources(self, i, s, x, t):
        return 0.0

    def dSigmaFn_du(self, i, s, x, t):
        return np.zeros(1)

    def dSigmaFn_dq(self, i, s, x, t):
        return np.ones(1)

    def dSources_du(self, i, s, x, t):
        return np.zeros(1)

    def dSources_dq(self, i, s, x, t):
        return np.zeros(1)

    def dSources_dsigma(self, i, s, x, t):
        return np.zeros(1)

    def LowerBoundary(self, i, t):
        return 0.0

    def UpperBoundary(self, i, t):
        return 0.0

    def InitialValue(self, i, x):
        return math.sin(math.pi * x)

    def InitialDerivative(self, i, x):
        return math.pi * math.cos(math.pi * x)

    def InitialState(self, at, points, t0):
        self.geometry_shapes.append(np.asarray(at["Geometry"]).shape)
        return {"Variable": np.sin(math.pi * np.asarray(points))[:, None]}


def model_for(cls=BalanceFromProfiles, **kwargs):
    return cls(np.linspace(0.0, 1.0, BASE["GridSize"] + 1), **kwargs)


def run(stem, case, model=None, coupling="consistent", **overrides):
    # One output interval unless the caller says otherwise: every oracle here
    # but the restart pair reads the *first* written slice, and the march after
    # it is cost with nothing asserted on it.
    overrides.setdefault("t_final", 0.1)
    remove_output(stem)
    runner = MaNTA.Runner(case)
    if model is not None:
        runner.set_equilibrium_model(model)
    runner.configure(dict(BASE, FieldCoupling=coupling, OutputFilename=stem,
                          **overrides))
    runner.run()
    return runner


@contextlib.contextmanager
def in_work_dir(path):
    """Run a block in the suite's scratch directory.

    conftest's ``_run_in_work_dir`` is autouse but *function*-scoped, and a
    module-scoped fixture is set up before it: a run started from one writes
    its output into whatever directory pytest was launched in, and the test
    that then looks for the file in the work directory does not find it. The
    module fixtures below each wrap their own body, teardown included --
    teardown resumes after the autouse fixture has already changed back.
    """
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


# The same solver settings as BASE, without the theta pinch's own table: a
# plain case would be handed a table naming a case it is not.
PLAIN = {k: v for k, v in BASE.items() if k != "ThetaPinchDiffusion"}


def run_plain(stem, case, **overrides):
    overrides.setdefault("t_final", 0.1)
    remove_output(stem)
    runner = MaNTA.Runner(case)
    runner.configure(dict(PLAIN, OutputFilename=stem, **overrides))
    runner.run()
    return runner


def slice0(stem):
    """(x, N, V') at the first written slice."""
    with Dataset(stem + ".nc") as nc:
        x = np.array(nc.variables["x"][:])
        N = np.array(nc.groups["N"].variables["u"][0, :])
        Vp = np.array(nc.groups["ThetaPinch"].variables["Vprime"][0, :])
    return x, N, Vp


@pytest.fixture(scope="module")
def cold(_work_dir):
    """One run of the flagged case, shared by everything asserted about a cold
    t0 = 0: the file it wrote, the calls it made, and the plan it was handed.

    Module-scoped because each of these is a full solve through Python hooks,
    and running six of them to read six different records of the same run is
    most of what this file would cost.
    """
    with in_work_dir(_work_dir):
        case, model = ThetaPinchFromGeometry(), model_for()
        run("py_init_geom", case, model)
        data = slice0("py_init_geom")
    yield case, model, data
    with in_work_dir(_work_dir):
        remove_output("py_init_geom")


@pytest.fixture(scope="module")
def control(_work_dir):
    """The same case without the flag: the pointwise guess, pi a^2 n."""
    with in_work_dir(_work_dir):
        run("py_init_plain", PythonThetaPinch(), model_for())
        data = slice0("py_init_plain")
    yield data
    with in_work_dir(_work_dir):
        remove_output("py_init_plain")


def test_the_initial_state_is_formed_on_the_initial_equilibrium(cold, control):
    """N / V' at t0 is the case's own profile, and the geometry-free guess is
    measurably somewhere else."""
    _, _, (x, N, Vp) = cold
    xc, Nc, Vpc = control

    gap = np.max(np.abs(N / Vp - profile(x)))
    assert gap < INTERPOLATION_GAP, f"N / V' is {gap:.3e} from the profile"

    # The control is the same case without the flag: pi a^2 n in place of V' n.
    assert np.allclose(xc, x)
    control_gap = np.max(np.abs(Nc / Vpc - profile(xc)))
    assert control_gap > 1000 * INTERPOLATION_GAP, (
        f"the geometry-free guess is only {control_gap:.3e} away, so this test "
        f"cannot tell the two apart"
    )


def test_the_profiles_reach_the_model_by_name_at_the_basis_nodes(cold):
    case, model, _ = cold
    nodes = BASE["GridSize"] * (BASE["PolynomialDegree"] + 1)
    assert case.profile_calls == [(nodes, 0.0)]
    assert model.initial_calls == [(["n", "p"], nodes, nodes, 0.0)]


def test_the_state_hook_is_handed_the_geometry_and_an_empty_state(cold):
    case, _, _ = cold
    assert case.state_calls, "InitialState was never called"
    nodes = BASE["GridSize"] * (BASE["PolynomialDegree"] + 1)
    for shape, biggest_u, t0 in case.state_calls:
        assert shape == (nodes, 4), "the four slots at every basis node"
        assert biggest_u == 0.0, "`at` carries the geometry and nothing else"
        assert t0 == 0.0


def test_the_flag_without_a_model_hands_over_empty_geometry_rows():
    case = PlainDiffusion()
    try:
        run_plain("py_init_nomodel", case)
    finally:
        remove_output("py_init_nomodel")

    assert case.geometry_shapes, "InitialState was never called"
    for shape in case.geometry_shapes:
        assert shape[1] == 0, f"geometry rows should be empty, got {shape}"


def test_t0_reaches_every_initial_hook():
    """A run from t0 = 0.25 that formed its state at t = 0 is the RF_cellwise
    defect in another place."""
    case, model = ThetaPinchFromGeometry(), model_for()
    try:
        run("py_init_t0", case, model, t_initial=0.25, t_final=0.35)
    finally:
        remove_output("py_init_t0")

    assert [t for _, t in case.profile_calls] == [0.25]
    assert [t for *_, t in model.initial_calls] == [0.25]
    assert {t for *_, t in case.state_calls} == {0.25}


@pytest.fixture(scope="module")
def written(_work_dir):
    """One short run that leaves both restart files, shared by the three tests
    that resume from them. The model carries state of its own, so the file it
    writes is the one ReadRestart is given."""
    with in_work_dir(_work_dir):
        first = ThetaPinchFromGeometry()
        model = BalanceCarriesItself(np.linspace(0.0, 1.0, BASE["GridSize"] + 1))
        run("py_init_half", first, model)
        assert os.path.exists(MODEL_RESTART), "the first run wrote no model restart"
    yield
    with in_work_dir(_work_dir):
        remove_output("py_init_half")
        if os.path.exists(MODEL_RESTART):
            os.remove(MODEL_RESTART)


def resume(stem, case, model):
    run(stem, case, model, restart=True,
        RestartFile="py_init_half.restart.nc", t_initial=0.1, t_final=0.2)


def test_a_restart_makes_none_of_these_calls(written):
    """The file holds the state."""
    rest, rest_model = ThetaPinchFromGeometry(), model_for()
    try:
        resume("py_init_rest", rest, rest_model)
        assert rest.profile_calls == []
        assert rest.state_calls == []
        assert rest_model.initial_calls == []
    finally:
        remove_output("py_init_rest")


def test_the_spec_carries_the_flag_and_the_class_attribute_sets_it():
    spec = MaNTA.SystemSpec(variables=[MaNTA.Field("n")],
                            initialStateReadsGeometry=True)
    assert spec.initialStateReadsGeometry is True
    assert MaNTA.SystemSpec(variables=[MaNTA.Field("n")]).initialStateReadsGeometry is False
    assert ThetaPinchFromGeometry().initialStateReadsGeometry is True
    assert PythonThetaPinch().initialStateReadsGeometry is False


def test_the_initial_state_site_is_nameable_from_python():
    assert hasattr(MaNTA.EvaluationKind, "InitialState")
    assert hasattr(MaNTA.EvaluationEntry, "InitialState")


def test_the_initial_state_site_is_announced_and_the_projection_is_not(cold):
    """A case that forms its state at the basis nodes must not be promised the
    Gauss points it no longer visits."""
    case, _, _ = cold
    assert case.plans, "prepareEvaluation was never called"
    plan = case.plans[-1]
    assert plan.has(MaNTA.EvaluationKind.InitialState)
    assert not plan.has(MaNTA.EvaluationKind.InitialProjection)
    assert MaNTA.EvaluationEntry.InitialState in {s.entry for s in plan.sites}


# ------------------------------------------- the model's own restart data --


class BalanceCarriesItself(BalanceFromProfiles):
    """A model with state of its own across a restart, as MEQ's mesh is.

    The balance constant C is the state: it is the answer of a Newton solve,
    and handing the restarted run the one the first run ended on is the warm
    start that makes the first solve cheap and -- for a model whose solve has
    more than one root -- the same one.
    """

    writes_restart = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.warms = []

    def Solve(self, states, points, weights, t, warm):
        self.warms.append(warm is not None)
        return super().Solve(states, points, weights, t, warm)

    def WriteRestart(self, equilibrium, path):
        with open(path, "w") as f:
            f.write(repr(float(equilibrium.C)))

    def ReadRestart(self, path, states, points, weights, t0):
        g = np.asarray(states["Aux"])
        self.restart_calls.append((path, g.shape, len(points), len(weights), t0))
        with open(path) as f:
            carried = float(f.read())
        equilibrium = self.Solve(states, points, weights, t0, None)
        equilibrium.C = carried
        return equilibrium


class BalanceRefusesToRead(BalanceCarriesItself):
    def ReadRestart(self, path, states, points, weights, t0):
        self.restart_calls.append(path)
        raise RuntimeError("the model's restart file is from another universe")


MODEL_RESTART = "py_init_half.restart.thetapinch.nc"


def test_a_python_model_reads_its_own_restart_and_warms_the_first_solve(written):
    model = BalanceCarriesItself(np.linspace(0.0, 1.0, BASE["GridSize"] + 1))
    try:
        resume("py_init_rest2", ThetaPinchFromGeometry(), model)
    finally:
        remove_output("py_init_rest2")

    assert len(model.restart_calls) == 1, model.restart_calls
    path, aux_shape, npoints, nweights, t0 = model.restart_calls[0]
    assert path == MODEL_RESTART
    nodes = BASE["GridSize"] * (BASE["PolynomialDegree"] + 1)
    assert aux_shape == (nodes, 1), "the restored state at this run's basis nodes"
    assert npoints == nodes and nweights == nodes
    assert t0 == 0.1, "the hook is handed the time the run resumes at"

    # ReadRestart's own Solve is cold by construction; every solve after it has
    # the equilibrium it returned, or a later one, as its warm start.
    assert model.warms[0] is False
    assert all(model.warms[1:]), "the restored equilibrium did not warm anything"
    assert model.initial_calls == [], "a restart forms no initial state"


def test_a_model_that_cannot_read_its_restart_starts_cold(written):
    """Not fatal: the run reports it and goes on. A model whose file is from
    an older version of itself should cost a cold solve, not the run."""
    model = BalanceRefusesToRead(np.linspace(0.0, 1.0, BASE["GridSize"] + 1))
    try:
        resume("py_init_rest3", ThetaPinchFromGeometry(), model)
    finally:
        remove_output("py_init_rest3")

    assert model.restart_calls == [MODEL_RESTART]
    assert model.warms and model.warms[0] is False


def test_the_model_hooks_are_discoverable():
    """``dir()`` finds them, and the base answers None rather than refusing --
    a model with no initial equilibrium and no restart of its own is the
    ordinary case."""
    assert "InitialEquilibrium" in dir(MaNTA.EquilibriumModel)
    assert "ReadRestart" in dir(MaNTA.EquilibriumModel)
    model = PythonPressureBalance(np.linspace(0.0, 1.0, BASE["GridSize"] + 1))
    assert model.InitialEquilibrium({}, [0.0, 1.0], [0.5, 0.5], 0.0) is None
    assert model.ReadRestart("/nonexistent", {}, [0.0, 1.0], [0.5, 0.5], 0.0) is None

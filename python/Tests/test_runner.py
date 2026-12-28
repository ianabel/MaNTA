"""Tests for MaNTA.Runner (PyRunner.cpp) and the PyTransportSystem trampoline.

PyRunner is the API the optimisation drivers use -- configure(dict) / run() /
getSolution() -- and it had no test coverage at all. It is also the only route
that supports repeated configure/run cycles in one process.

The transport system here is deliberately plain Python (no JAX): it overrides
only the scalar virtuals, which exercises PyTransportSystem's fallback path
where the vectorised methods are absent and the C++ base loops over the scalar
ones.
"""

import math
import os

import numpy as np
import pytest

import manta as MaNTA


class LinearDiffusion(MaNTA.TransportSystem):
    """d_t u = d_x( kappa d_x u ) + S, with Dirichlet ends.

    sigma = kappa * q, so the derivatives are constant and easy to state
    exactly -- which is the point: any error is in the plumbing, not here.

    InPlace, honestly: nothing here depends on the grid or on where the case
    is evaluated, so one instance may be reconfigured and adapted freely.
    """

    regrid = MaNTA.Regrid.InPlace

    def __init__(self, kappa=1.0, source=1.0, spec=None):
        # spec is an argument so the two-variable subclass below can widen it.
        # That used to be `self.nVars = 2` after construction.
        MaNTA.TransportSystem.__init__(self, spec or MaNTA.numbered_spec(1))
        self.kappa = kappa
        self.source = source

    # --- required scalar interface -------------------------------------
    def SigmaFn(self, i, state, x, t):
        return self.kappa * state.q[i]

    def Sources(self, i, state, x, t):
        return self.source

    def dSigmaFn_du(self, i, state, x, t):
        return np.zeros(self.nVars)

    def dSigmaFn_dq(self, i, state, x, t):
        return np.full(self.nVars, self.kappa)

    def dSources_du(self, i, state, x, t):
        return np.zeros(self.nVars)

    def dSources_dq(self, i, state, x, t):
        return np.zeros(self.nVars)

    def dSources_dsigma(self, i, state, x, t):
        return np.zeros(self.nVars)

    # --- boundaries and initial data -----------------------------------
    def LowerBoundary(self, i, t):
        return 0.0

    def UpperBoundary(self, i, t):
        return 0.0

    def InitialValue(self, i, x):
        return 0.0

    def InitialDerivative(self, i, x):
        return 0.0


def base_config(tmp_path, **overrides):
    cfg = {
        "PolynomialDegree": 2,
        "GridSize": 8,
        "LowerBoundary": 0.0,
        "UpperBoundary": 1.0,
        "delta_t": 0.05,
        "OutputFilename": str(tmp_path / "runner_test"),
        "WriteOutput": False,
    }
    cfg.update(overrides)
    return cfg


# ------------------------------------------------------------ validation --


def test_missing_required_parameters_are_all_reported(tmp_path):
    runner = MaNTA.Runner(LinearDiffusion())

    # PolynomialDegree, GridSize, delta_t and OutputFilename are required.
    with pytest.raises(RuntimeError) as excinfo:
        runner.configure({})

    message = str(excinfo.value)
    for key in ("PolynomialDegree", "GridSize", "delta_t", "OutputFilename"):
        assert key in message, f"{key} missing from error: {message}"


def test_one_missing_required_parameter_is_named(tmp_path):
    runner = MaNTA.Runner(LinearDiffusion())
    cfg = base_config(tmp_path)
    del cfg["GridSize"]

    with pytest.raises(RuntimeError) as excinfo:
        runner.configure(cfg)
    assert "GridSize" in str(excinfo.value)


def test_boundaries_are_required_without_grid_points(tmp_path):
    """LowerBoundary/UpperBoundary are needed unless GridPoints is given.

    They are absent from the `params` table, so the up-front required-parameter
    check cannot see them. Omitting them used to surface as "Failed to retrieve
    default value for key: LowerBoundary; possible type mismatch" -- an error
    naming a cause that had nothing to do with the problem.
    """
    runner = MaNTA.Runner(LinearDiffusion())
    cfg = base_config(tmp_path)
    del cfg["LowerBoundary"]
    del cfg["UpperBoundary"]

    with pytest.raises(RuntimeError) as excinfo:
        runner.configure(cfg)
    message = str(excinfo.value)
    assert "LowerBoundary" in message
    assert "type mismatch" not in message


def test_wrong_parameter_type_is_rejected(tmp_path):
    runner = MaNTA.Runner(LinearDiffusion())
    cfg = base_config(tmp_path, GridSize="not an integer")

    with pytest.raises(RuntimeError) as excinfo:
        runner.configure(cfg)
    assert "GridSize" in str(excinfo.value)


@pytest.mark.parametrize(
    "key, value",
    (
        ("SteadyStateSolver", "Foo"),
        ("BoundStepFraction", 0.0),
        ("AbsoluteTolerance", [1e-3, 1e-3, 1e-3]),
        ("GridPoints", [0.0, 0.5, 0.25, 1.0]),
    ),
)
def test_a_bad_value_raises_what_a_bad_key_does(tmp_path, key, value):
    """Found while loading, building the mesh or setting up the solver, it is one
    kind of error to a driver."""
    runner = MaNTA.Runner(LinearDiffusion())
    with pytest.raises(RuntimeError):
        runner.configure(base_config(tmp_path, **{key: value}))


def test_configure_accepts_the_minimal_required_set(tmp_path):
    runner = MaNTA.Runner(LinearDiffusion())
    runner.configure(base_config(tmp_path))


@pytest.mark.parametrize(
    "key,value",
    [
        ("tau", 2.0),
        ("tZero", 0.0),
        ("Relative_tolerance", 1e-4),
        ("Absolute_tolerance", [1e-4]),
        ("MinStepSize", 1e-8),
        ("OutputPoints", 51),
        ("solveAdjoint", False),
        ("SteadyStateTolerance", 1e-2),
        ("WriteOutput", False),
        ("zeroFlux", False),
        ("initialTimestep", 0.0),
        ("GradedGridBoundary", False),
        ("GradingRatio", 0.4),
        ("GradingCells", 2),
        ("GradingEnd", "Lower"),
        ("LowerBoundaryFraction", 0.25),
        ("UpperBoundaryFraction", 0.25),
        ("restart", False),
    ],
)
def test_every_optional_parameter_is_accepted(tmp_path, key, value):
    """Walk the declarative parameter table in PyRunner.cpp.

    Each optional key must be settable without disturbing the others; a typo in
    the table (wrong variant type) shows up here as a cast failure.
    """
    runner = MaNTA.Runner(LinearDiffusion())
    runner.configure(base_config(tmp_path, **{key: value}))


def test_a_graded_grid_runs_through_the_dict_surface(tmp_path):
    """Both ends graded, which is what High_Grid_Boundary now means."""
    runner = MaNTA.Runner(LinearDiffusion())
    runner.configure(
        base_config(
            tmp_path,
            GridSize=9,
            GradedGridBoundary=True,
            LowerBoundaryFraction=0.2,
            UpperBoundaryFraction=0.2,
        )
    )
    runner.run(0.05)


def test_the_retired_cosine_spelling_still_configures(tmp_path):
    """High_Grid_Boundary is a deprecated alias of GradedGridBoundary.

    The alias is why the rename touched no driver in the tree, and it has to work
    on the dict surface as well as the TOML one -- they share the schema, but only
    a test says so.
    """
    runner = MaNTA.Runner(LinearDiffusion())
    runner.configure(base_config(tmp_path, GridSize=9, High_Grid_Boundary=True))
    runner.run(0.05)


def test_a_grid_key_given_under_both_spellings_is_refused(tmp_path):
    runner = MaNTA.Runner(LinearDiffusion())
    with pytest.raises(RuntimeError, match="more than one spelling"):
        runner.configure(base_config(tmp_path, GridSize=9, Grid_size=9))


def test_explicit_grid_points_are_honoured(tmp_path):
    points = [0.0, 0.1, 0.3, 0.6, 1.0]
    runner = MaNTA.Runner(LinearDiffusion())
    cfg = base_config(tmp_path, GridSize=len(points) - 1, GridPoints=points)
    del cfg["LowerBoundary"]
    del cfg["UpperBoundary"]
    runner.configure(cfg)
    runner.run(0.05)

    # getSolution on the default grid should return one value per nodal point.
    u = runner.getSolution(0, None)
    assert len(u) > 0


def _jax_array(points):
    jnp = pytest.importorskip("jax.numpy")
    return jnp.asarray(points)


@pytest.mark.parametrize(
    "as_arraylike",
    [
        tuple,
        np.asarray,
        lambda p: np.asarray(p, dtype=np.float32),
        lambda p: np.asarray(p)[:, None][:, 0],  # a strided view
        _jax_array,
    ],
    ids=["tuple", "numpy", "numpy-float32", "numpy-view", "jax"],
)
def test_grid_points_may_be_any_arraylike(tmp_path, as_arraylike):
    """GridPoints as a driver builds it -- usually a numpy array, not a list.

    Every non-table entry of the dict goes through PyToml's tomlFromPy on its
    way to the [configuration] table a geometry source reads, and that used to
    handle a numpy *scalar* only: a numpy array reached item() and raised
    "can only convert an array of size 1 to a Python scalar", a ValueError
    naming no key, on every configure() of every driver that passes its nodes
    as an array. The run is compared with the list one bit for bit, so a value
    altered on the way through would fail as well as one refused. The points
    are exact in float32, so the float32 and JAX (float32 by default) cases
    hold the same numbers as the list.
    """

    points = [0.0, 0.125, 0.375, 0.625, 1.0]

    def solve(grid_points):
        runner = MaNTA.Runner(LinearDiffusion())
        cfg = base_config(
            tmp_path,
            GridSize=len(points) - 1,
            GridPoints=grid_points,
            AbsoluteTolerance=np.asarray([1e-6]),
        )
        del cfg["LowerBoundary"]
        del cfg["UpperBoundary"]
        runner.configure(cfg)
        runner.run(0.05)
        return np.asarray(runner.getSolution(0, None))

    reference = solve(points)
    assert np.array_equal(solve(as_arraylike(points)), reference)


# ------------------------------------------------------------------ runs --


def test_run_advances_and_getSolution_returns_the_profile(tmp_path):
    runner = MaNTA.Runner(LinearDiffusion(kappa=1.0, source=1.0))
    runner.configure(base_config(tmp_path))
    runner.run(0.2)

    xs = [0.0, 0.25, 0.5, 0.75, 1.0]
    u = np.asarray(runner.getSolution(0, xs))
    assert u.shape == (len(xs),)
    assert np.all(np.isfinite(u))

    # Dirichlet zero at both ends. HDG imposes Dirichlet data weakly, on the
    # trace variable lambda -- the DG field u only approaches it at the
    # discretisation rate, so this is a discretisation-level check, not an
    # exact one.
    assert abs(u[0]) < 1e-3
    assert abs(u[-1]) < 1e-3

    # A positive source with zero Dirichlet ends drives u positive inside.
    assert u[2] > 0.0


def test_solution_converges_towards_the_steady_state(tmp_path):
    """-kappa u'' = S with u(0) = u(1) = 0 has u = S x (1-x) / (2 kappa)."""
    kappa, source = 1.0, 1.0
    runner = MaNTA.Runner(LinearDiffusion(kappa=kappa, source=source))
    runner.configure(base_config(tmp_path, PolynomialDegree=3, GridSize=16))
    runner.run(3.0)  # long enough to be near steady state

    xs = [0.125 * i for i in range(1, 8)]
    u = np.asarray(runner.getSolution(0, xs))
    exact = np.array([source * x * (1.0 - x) / (2.0 * kappa) for x in xs])

    assert np.allclose(u, exact, atol=1e-3), f"got {u}, want {exact}"


def test_get_derivative_returns_q_against_the_closed_form(tmp_path):
    """u = S x(1-x)/(2 kappa), so q = du/dx = S(1-2x)/(2 kappa).

    kappa = 2 deliberately, and that is the whole point of the test. With
    kappa = 1 the three candidates a mis-wired binding could return are hard to
    tell apart; here q = (1-2x)/4 while sigma_hat = kappa q = (1-2x)/2 and the
    *stored* sigma is -sigma_hat, so reading the wrong field is off by a factor
    of two, a sign, or both. That is not a hypothetical confusion -- resuming a
    Neumann boundary from sigma rather than q is a defect this suite already
    carries a test for.
    """
    kappa, source = 2.0, 1.0
    runner = MaNTA.Runner(LinearDiffusion(kappa=kappa, source=source))
    runner.configure(base_config(tmp_path, PolynomialDegree=3, GridSize=16))
    runner.run(3.0)

    xs = [0.125 * i for i in range(1, 8)]
    q = np.asarray(runner.getDerivative(0, xs))
    exact = np.array([source * (1.0 - 2.0 * x) / (2.0 * kappa) for x in xs])

    assert np.allclose(q, exact, atol=1e-3), f"got {q}, want {exact}"
    # Antisymmetric about the midpoint, and zero at the peak of u.
    assert q[0] > 0 and q[-1] < 0, f"gradient has the wrong sign: {q}"
    assert abs(q[3]) < 1e-3, f"q(0.5) should vanish, got {q[3]}"


def test_get_derivative_samples_the_nodes_like_get_solution(tmp_path):
    """With no explicit points both read the same abscissae, so they must agree
    in length -- a driver zips them together."""
    runner = MaNTA.Runner(LinearDiffusion())
    runner.configure(base_config(tmp_path, PolynomialDegree=3, GridSize=8))
    runner.run(0.1)

    u = np.asarray(runner.getSolution(0, None))
    q = np.asarray(runner.getDerivative(0, None))
    assert q.shape == u.shape, f"{q.shape} against {u.shape}"
    assert np.all(np.isfinite(q))


def test_get_derivative_rejects_points_outside_the_grid(tmp_path):
    runner = MaNTA.Runner(LinearDiffusion())
    runner.configure(base_config(tmp_path, PolynomialDegree=2, GridSize=4))
    runner.run(0.05)

    with pytest.raises(IndexError):
        runner.getDerivative(0, [1.5])


def test_run_ss_reaches_the_same_steady_state(tmp_path):
    kappa, source = 1.0, 1.0
    runner = MaNTA.Runner(LinearDiffusion(kappa=kappa, source=source))
    runner.configure(
        base_config(tmp_path, PolynomialDegree=3, GridSize=16, SteadyStateTolerance=1e-4)
    )
    runner.run_ss()

    xs = [0.25, 0.5, 0.75]
    u = np.asarray(runner.getSolution(0, xs))
    exact = np.array([source * x * (1.0 - x) / (2.0 * kappa) for x in xs])

    # run_ss stops on a weighted dlambda/dt criterion, not on an accuracy
    # target, so it exits while still a few percent from the exact steady
    # state. Assert the shape is right and it is close, not that it converged
    # to the same tolerance as the long integration above.
    assert np.allclose(u, exact, rtol=0.05), f"got {u}, want {exact}"
    assert u[1] > u[0] and u[1] > u[2], "profile should peak in the middle"


def test_reconfigure_and_rerun_in_one_process(tmp_path):
    """The optimisation drivers reuse a Runner across configurations.

    This is the path that the un-invalidated Integrator caches used to corrupt
    (see PyIntegratorTests.cpp) -- a second solve on a different grid must give
    the same physics, not the first grid's quadrature.
    """
    kappa, source = 1.0, 1.0
    exact = lambda x: source * x * (1.0 - x) / (2.0 * kappa)
    xs = [0.25, 0.5, 0.75]

    runner = MaNTA.Runner(LinearDiffusion(kappa=kappa, source=source))

    for grid_size, degree in [(8, 2), (17, 3), (11, 4)]:
        runner.configure(
            base_config(tmp_path, GridSize=grid_size, PolynomialDegree=degree)
        )
        runner.run(3.0)
        u = np.asarray(runner.getSolution(0, xs))
        want = np.array([exact(x) for x in xs])
        assert np.allclose(u, want, atol=2e-3), (
            f"grid={grid_size} k={degree}: got {u}, want {want}"
        )


def test_configure_requires_a_transport_system():
    # Constructing with None must not segfault; configure has an explicit guard.
    with pytest.raises((TypeError, RuntimeError)):
        MaNTA.Runner(None).configure({})


def test_get_adjoint_gradients_without_an_adjoint_problem_raises(tmp_path):
    runner = MaNTA.Runner(LinearDiffusion())
    runner.configure(base_config(tmp_path))
    runner.run(0.05)

    with pytest.raises(RuntimeError):
        runner.getAdjointGradients()


# ------------------------------------------------------------- getSolution --


def test_get_solution_without_points_uses_the_output_grid(tmp_path):
    """The no-argument overload samples at the solver's own quadrature nodes.

    A separate branch of PyRunner::getSolution, and the one an optimisation
    driver uses when it wants the full state rather than named probes.
    """
    runner = MaNTA.Runner(LinearDiffusion())
    runner.configure(base_config(tmp_path))
    runner.run(0.5)

    everywhere = np.asarray(runner.getSolution(0, None))

    # GridSize cells at PolynomialDegree k give nCells * (k + 1) nodes.
    assert everywhere.shape == (8 * (2 + 1),)
    assert np.all(np.isfinite(everywhere))

    # Sampling the same nodes explicitly must give the same numbers. The nodes
    # are Chebyshev-Gauss, so read them from MaNTA rather than assuming.
    nodes = list(np.asarray(MaNTA.getNodes(0.0, 1.0, 8, 2)))
    at_nodes = np.asarray(runner.getSolution(0, nodes))
    assert np.allclose(everywhere, at_nodes)


@pytest.mark.parametrize("point", [-0.001, 1.001, 5.0])
def test_get_solution_rejects_points_outside_the_domain(tmp_path, point):
    """Off-grid evaluation would silently extrapolate the local polynomial."""
    runner = MaNTA.Runner(LinearDiffusion())
    runner.configure(base_config(tmp_path))
    runner.run(0.1)

    with pytest.raises(IndexError):
        runner.getSolution(0, [point])


def test_get_solution_accepts_the_exact_boundaries(tmp_path):
    """The bounds check is inclusive, so the endpoints themselves are valid."""
    runner = MaNTA.Runner(LinearDiffusion())
    runner.configure(base_config(tmp_path))
    runner.run(0.1)

    ends = np.asarray(runner.getSolution(0, [0.0, 1.0]))
    assert np.all(np.isfinite(ends))
    # HDG imposes Dirichlet data weakly on the trace, so u only meets it to
    # discretisation order -- hence a loose bound rather than an exact zero.
    assert np.all(np.abs(ends) < 1e-3), ends


# ------------------------------------------------------------ run / run_ss --


def test_run_before_configure_is_refused():
    runner = MaNTA.Runner(LinearDiffusion())
    with pytest.raises(RuntimeError, match="must be configured"):
        runner.run(1.0)


def test_run_ss_before_configure_is_refused():
    runner = MaNTA.Runner(LinearDiffusion())
    with pytest.raises(RuntimeError, match="must be configured"):
        runner.run_ss()


def test_run_after_run_ss_clears_the_steady_state_termination(tmp_path):
    """run_ss latches TerminateOnSteadyState; a later run() must undo it.

    Otherwise the second call would stop early on the steady-state criterion
    instead of integrating to the requested time -- silently returning a
    different answer than asked for. PyRunner::run warns and resets.
    """
    runner = MaNTA.Runner(LinearDiffusion())
    runner.configure(base_config(tmp_path, SteadyStateTolerance=1e-2))

    runner.run_ss()
    u_ss = np.asarray(runner.getSolution(0, [0.5]))

    # Now a plain run on the same Runner: it must complete rather than
    # terminating immediately on the still-satisfied steady-state criterion.
    runner.run(1.0)
    u_after = np.asarray(runner.getSolution(0, [0.5]))

    assert np.all(np.isfinite(u_after))
    # Already at steady state, so the value should barely move -- the point is
    # that the call returned a solution at all.
    assert u_after[0] == pytest.approx(u_ss[0], rel=5e-2)


# ------------------------------------------------------------- restarting --


def test_output_filename_keeps_only_the_basename(tmp_path):
    """Pins current behaviour: the directory part of OutputFilename is dropped.

    PyRunner passes OutputFilename to `setInputFile`, and Solver.cpp does
    `baseName = inputFilePath.filename()` -- so `/some/where/run1` writes `run1.nc`
    and `run1.restart.nc` into the *current* directory, not into
    `/some/where/`. That is reasonable for the standalone binary, where the
    argument is a config file and the output is meant to land beside you, but
    surprising for a parameter named OutputFilename: two drivers running in
    different directories with the same basename will overwrite each other.

    Recorded rather than changed, because the standalone solver's output naming
    depends on it.
    """
    name = "outputpath_probe"
    runner = MaNTA.Runner(LinearDiffusion())
    runner.configure(
        base_config(tmp_path, OutputFilename=str(tmp_path / name), WriteOutput=True)
    )
    runner.run(0.05)

    assert not (tmp_path / f"{name}.nc").exists(), (
        "output appeared in the requested directory -- if this was fixed "
        "deliberately, update this test and the restart tests below"
    )
    assert os.path.exists(f"{name}.nc"), "output did not appear in the cwd either"

    for suffix in (".nc", ".dat", ".restart.nc"):
        _unlink(name + suffix)


def test_only_the_value_fields_carry_the_variables_units(tmp_path, monkeypatch):
    """`units` is the declared one on u and u_star, and absent on q and sigma.

    A case declares units for u alone. q is u per unit x and sigma a flux, so
    neither shares them, and x carries no units for anything to be derived
    from. Both files are checked: the restart file is written by a separate
    function with its own copy of these lines.
    """
    from netCDF4 import Dataset

    monkeypatch.chdir(tmp_path)
    spec = MaNTA.SystemSpec(variables=[MaNTA.Field("n", "density", "m^-3")])
    runner = MaNTA.Runner(LinearDiffusion(spec=spec))
    runner.configure(base_config(tmp_path, OutputFilename="units_probe", WriteOutput=True))
    runner.run(0.05)

    for path in ("units_probe.nc", "units_probe.restart.nc"):
        with Dataset(path) as nc:
            fields = nc.groups["n"].variables
            assert fields["u"].getncattr("units") == "m^-3", path
            assert fields["u_star"].getncattr("units") == "m^-3", path
            for derived in ("q", "sigma"):
                assert "units" not in fields[derived].ncattrs(), (path, derived)


def test_a_run_can_be_restarted_from_its_own_output():
    """Run to t1, restart, continue to t2; compare against a single run to t2.

    This is the contract StoreGridInfo / setRestartValues exist to support, and
    it is the only test of the restart branch of PyRunner::configure. It also
    depends on Grid::operator== surviving the netCDF round trip -- the defect
    that made a clustered grid compare unequal to itself was found this way.

    Output paths are cwd-relative (see the test above), so the files are named
    uniquely and cleaned up rather than placed under tmp_path.

    At tight tolerances, as TestSolutions.py runs its round trips: a restart
    re-initialises the integrator, so the two routes take different step
    sequences, and at the default tolerances they legitimately differ by about
    the tolerance itself -- which makes the comparison a test of IDA's step
    choices rather than of the restart.
    """
    ref_name, split_name = "restart_reference", "restart_split"
    tight = {"Relative_tolerance": 1e-6, "Absolute_tolerance": [1e-8], "MinStepSize": 1e-12}
    try:
        reference_runner = MaNTA.Runner(LinearDiffusion())
        reference_runner.configure(
            _cwd_config(OutputFilename=ref_name, WriteOutput=True, **tight)
        )
        reference_runner.run(0.4)
        reference = np.asarray(reference_runner.getSolution(0, XS_RESTART))

        first = MaNTA.Runner(LinearDiffusion())
        first.configure(_cwd_config(OutputFilename=split_name, WriteOutput=True, **tight))
        first.run(0.2)

        second = MaNTA.Runner(LinearDiffusion())
        second.configure(
            _cwd_config(
                OutputFilename=split_name,
                WriteOutput=True,
                restart=True,
                RestartFile=split_name + ".restart.nc",
                t_initial=0.2,
                **tight,
            )
        )
        second.run(0.4)
        restarted = np.asarray(second.getSolution(0, XS_RESTART))

        assert np.allclose(restarted, reference, rtol=1e-5, atol=1e-8), (
            f"continuous={reference}\nrestarted={restarted}"
        )
    finally:
        _cleanup(ref_name, split_name)


def test_reconfiguring_without_restart_clears_the_restart_state():
    """A restart must not stick to the runner's next configuration.

    Every other restart test above builds a *fresh* Runner for the resumed run,
    which is why this survived: `restarting` is a sticky bool on the
    TransportSystem (TransportSystem.hpp) that nothing ever cleared, so a second
    configure() on the same runner went on taking the restart branch of
    setInitialConditions and resumed from the previous file instead of from
    InitialValue.

    It is also a use-after-free. setRestartValues built restart_Y as a DGSoln
    over the `Grid const&` it was handed, DGSolnImpl stores that as a reference
    (DGSoln.hpp), and PyRunner passes *its own* unique_ptr's referent -- which
    configure() nulls at the top of the very next call. So the stale branch
    dereferences a freed Grid in DGSolnImpl::copy's `grid != other.grid`.

    Driven through the observable consequence rather than the dangling read,
    because the freed Grid usually still compares equal to the new one and the
    corruption is silent: run to 0.2 from a restart at 0.2 and you get back the
    restart state, where a fresh configuration integrates from zero.
    """
    seed = "reuse_probe"
    try:
        first = MaNTA.Runner(LinearDiffusion())
        first.configure(_cwd_config(OutputFilename=seed, WriteOutput=True))
        first.run(0.2)

        reused = MaNTA.Runner(LinearDiffusion())
        reused.configure(
            _cwd_config(
                OutputFilename=seed,
                restart=True,
                RestartFile=seed + ".restart.nc",
                t_initial=0.2,
            )
        )
        reused.run(0.4)

        # The same runner, reconfigured as an ordinary run. This must behave
        # exactly as a runner that had never seen a restart file.
        reused.configure(_cwd_config(OutputFilename=seed))
        reused.run(0.2)
        after_reuse = np.asarray(reused.getSolution(0, XS_RESTART))

        fresh = MaNTA.Runner(LinearDiffusion())
        fresh.configure(_cwd_config(OutputFilename=seed))
        fresh.run(0.2)
        expected = np.asarray(fresh.getSolution(0, XS_RESTART))

        assert np.allclose(after_reuse, expected, rtol=1e-8, atol=1e-10), (
            "reconfiguring without restart still resumed from the restart file\n"
            f"fresh runner = {expected}\nreused runner = {after_reuse}"
        )
    finally:
        _cleanup(seed)


class NeumannFlux(MaNTA.TransportSystem):
    """sigma_hat = 2q with a *nonzero* Neumann value on the lower boundary.

    The factor of two is the whole point: it separates q from sigma_hat, which
    coincide in every other case in this suite, and the stored sigma is -sigma_hat
    again, so the three candidate quantities at the boundary are V, 2V and -2V.
    """

    variables = [MaNTA.Field("u", "u", "", lower=MaNTA.Neumann,
                             upper=MaNTA.Dirichlet)]
    GRADIENT = 0.3

    def __init__(self):
        super().__init__()

    def UpperBoundary(self, i, t):
        return 0.0

    def SigmaFn(self, i, state, x, t):
        return 2.0 * state.q[i]

    def Sources(self, i, state, x, t):
        return 0.0

    def dSigmaFn_dq(self, i, state, x, t):
        return np.array([2.0])

    def InitialValue(self, i, x):
        return 0.5 * self.GRADIENT * (x - 1.0)

    def InitialDerivative(self, i, x):
        return 0.5 * self.GRADIENT


class NeumannFluxStated(NeumannFlux):
    """Supplies the boundary value itself, so it never reads uL/uR."""

    def LowerBoundary(self, i, t):
        return self.GRADIENT


def _gradient_at_origin(runner):
    h = 1.0e-6
    u = np.asarray(runner.getSolution(0, [0.0, h])).reshape(-1)
    return float((u[1] - u[0]) / h)


def test_a_restart_carries_a_neumann_boundary_as_q_not_sigma():
    """setRestartValues must seed a Neumann boundary from q, not from sigma.

    A Neumann boundary value is applied to q (SystemSolver.cpp's L_global
    assembly), but setRestartValues used to read it back from restart_Y->sigma.
    The stored sigma is -sigma_hat, so a resumed run got -kappa*q where it wanted
    q -- a sign flip even at kappa = 1, and a factor of -2 here.

    Three things have to line up for it to be visible, which is why it survived:
    a Neumann boundary, a *nonzero* value on it, and a case that does not
    override LowerBoundary. An overriding case never reads uL at all, and every
    other case in the tree uses zero, where every candidate quantity agrees.
    """
    stated, resumed = "restart_neumann_stated", "restart_neumann_resumed"
    try:
        first = MaNTA.Runner(NeumannFluxStated())
        first.configure(_cwd_config(OutputFilename=stated, WriteOutput=True,
                                    t_final=0.4))
        first.run(0.4)
        before = np.asarray(first.getSolution(0, XS_RESTART))
        # 1e-2 is loose next to the finite difference below, and still far
        # tighter than it needs to be: the candidates are 0.3, 0.6 and -0.6.
        assert _gradient_at_origin(first) == pytest.approx(
            NeumannFlux.GRADIENT, abs=1e-2
        ), "the stated run should hold q at the boundary value"

        # No LowerBoundary override, so the value comes from the restart file.
        second = MaNTA.Runner(NeumannFlux())
        second.configure(_cwd_config(
            OutputFilename=resumed, WriteOutput=True, restart=True,
            RestartFile=stated + ".restart.nc", t_initial=0.4, t_final=0.5,
        ))
        second.run(0.5)

        q = _gradient_at_origin(second)
        assert q == pytest.approx(NeumannFlux.GRADIENT, abs=1e-2), (
            f"resumed q(0) = {q}; wanted {NeumannFlux.GRADIENT}. "
            f"{-2 * NeumannFlux.GRADIENT} means it came from the stored sigma, "
            f"{2 * NeumannFlux.GRADIENT} from sigma_hat."
        )

        # And the solution must continue rather than turn round: with the wrong
        # sign it crossed zero within one output interval.
        after = np.asarray(second.getSolution(0, XS_RESTART))
        assert np.all(after < 0.0), f"resumed solution changed sign: {after}"
        assert np.allclose(after, before, rtol=0.1, atol=0.05), (
            f"before={before}\nafter={after}"
        )
    finally:
        _cleanup(stated, resumed)


def test_a_restart_with_the_wrong_variable_count_is_rejected():
    """The DOF check in configure guards against restarting the wrong physics.

    Without it the restart data would be reinterpreted under a different
    layout: no error, just a nonsense initial state.
    """

    class TwoVariable(LinearDiffusion):
        def __init__(self):
            super().__init__(spec=MaNTA.numbered_spec(2))

    name = "restart_dofmismatch"
    try:
        first = MaNTA.Runner(LinearDiffusion())
        first.configure(_cwd_config(OutputFilename=name, WriteOutput=True))
        first.run(0.1)

        second = MaNTA.Runner(TwoVariable())
        with pytest.raises(RuntimeError, match="inconsistent with physics case"):
            second.configure(
                _cwd_config(
                    OutputFilename=name,
                    restart=True,
                    RestartFile=name + ".restart.nc",
                )
            )
    finally:
        _cleanup(name)


def test_a_missing_restart_file_is_reported_with_its_path(tmp_path):
    runner = MaNTA.Runner(LinearDiffusion())
    with pytest.raises(RuntimeError, match="Failed to open restart netCDF file"):
        runner.configure(
            base_config(
                tmp_path,
                restart=True,
                RestartFile=str(tmp_path / "absent.restart.nc"),
            )
        )


XS_RESTART = [0.125 * i for i in range(1, 8)]


def _cwd_config(**overrides):
    """base_config, but with output names left relative to the cwd."""
    cfg = {
        "PolynomialDegree": 2,
        "GridSize": 8,
        "LowerBoundary": 0.0,
        "UpperBoundary": 1.0,
        "delta_t": 0.05,
        "WriteOutput": False,
    }
    cfg.update(overrides)
    return cfg


def _unlink(path):
    try:
        os.remove(path)
    except OSError:
        pass


def _cleanup(*names):
    for name in names:
        for suffix in (".nc", ".dat", ".restart.nc", ".dydt.dat", ".res.dat"):
            _unlink(name + suffix)


# --------------------------------------------------------- output gating --


def test_write_output_false_leaves_no_netcdf_behind(tmp_path, monkeypatch):
    """WriteOutput: False must actually suppress the output files.

    It was read into an unused local in PyRunner and not read at all by the
    TOML reader, while nine call sites in this suite passed False and went on
    writing the files they believed they had turned off.

    cwd matters: output lands in the current directory under the *base name* of
    OutputFilename, not beside any path in it.
    """
    monkeypatch.chdir(tmp_path)

    runner = MaNTA.Runner(LinearDiffusion())
    runner.configure(base_config(tmp_path, OutputFilename="suppressed",
                                 WriteOutput=False))
    runner.run(0.1)

    assert not (tmp_path / "suppressed.nc").exists()
    assert not (tmp_path / "suppressed.restart.nc").exists()


def test_write_output_true_still_writes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    runner = MaNTA.Runner(LinearDiffusion())
    runner.configure(base_config(tmp_path, OutputFilename="written",
                                 WriteOutput=True))
    runner.run(0.1)

    assert (tmp_path / "written.nc").exists()
    assert (tmp_path / "written.restart.nc").exists()

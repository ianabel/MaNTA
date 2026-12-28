"""The whole-vector JAX interface: `physics`, `scalars`, the jitted initial
hooks, the single batch shape, compiling ahead and the compilation cache.

A case written channel by channel (`sigma`, `source`, `aux`) and the same case
written as one vector (`physics`) must give every hook the solver calls to
round-off: the values, the physics derivatives, the time-derivative block and
the scalar coupling the source rows carry in their `Scalars` block -- all of
which the vector form answers from one Jacobian. The full solves and adjoint
gradients are test_jax_scalars.py's, through the same forms.
"""

import logging

import numpy as np
import pytest

pytest.importorskip("equinox")

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import manta  # noqa: E402
from manta.jax import State, VectorizedTransportSystem  # noqa: E402
from manta.jax import enable_compilation_cache  # noqa: E402
from manta.jax.compiling import in_one_shape  # noqa: E402
from manta.jax.hooks import InputCache, input_key  # noqa: E402


@pytest.fixture(autouse=True)
def float64():
    with jax.enable_x64(True):
        yield


SPEC = manta.SystemSpec(
    variables=[
        manta.Field("n", "first", ""),
        manta.Field("T", "second", "", source_reads_time_derivatives=True),
    ],
    scalars=[manta.Scalar("mu", "a global scalar", "", False)],
    aux=[manta.Aux("phi", "an aux constraint", "")],
)


class Channels(VectorizedTransportSystem):
    """Two coupled channels, one scalar, one aux, a source reading du/dt:
    everything the batched derivatives carry."""

    def __init__(self):
        super().__init__(SPEC)
        self.params = jnp.array([0.3, 1.7])

    def _flux(self, index, s, x, params):
        return (1.0 + s.Variable[0] ** 2) * s.Derivative[index] + params[0] * s.Variable[1 - index] * x

    def _source(self, index, s, x, params):
        common = jnp.sin(s.Variable[0] * s.Variable[1]) + s.Aux[0] * s.Scalars[0] ** 2
        own = jnp.where(index == 1, params[1] * s.VariableDot[1] * s.Variable[0], s.Flux[1] * x)
        return common + own

    def _aux(self, s, x, params):
        return s.Aux[0] - s.Variable[0] * s.Variable[1] - params[1] * s.Scalars[0]

    def sigma(self, index, state, x, t, params):
        return self._flux(index, state, x, params)

    def source(self, index, state, x, t, params):
        return self._source(index, state, x, params)

    def aux(self, index, state, x, t, params):
        return self._aux(state, x, params)

    def scalar(self, index, states, states_dot, integrator, t, params):
        return states.Scalars[0] - integrator(states.Variable[:, 0])

    def InitialValue(self, index, x):
        return jnp.sin(jnp.pi * x)

    def InitialAuxValue(self, index, x):
        return 0.0 * x

    def LowerBoundary(self, index, t):
        return 0.0

    def UpperBoundary(self, index, t):
        return 0.0


class Vector(Channels):
    """The same physics as one vector; sigma, source and aux derived from it."""

    sigma = VectorizedTransportSystem.sigma
    source = VectorizedTransportSystem.source
    aux = VectorizedTransportSystem.aux

    def physics(self, state, x, t, params):
        return jnp.stack(
            [self._flux(i, state, x, params) for i in range(2)]
            + [self._source(i, state, x, params) for i in range(2)]
            + [self._aux(state, x, params)]
        )


def states(n=5, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "Variable": rng.uniform(0.2, 1.0, (n, 2)),
        "Derivative": rng.uniform(-1.0, 1.0, (n, 2)),
        "Flux": rng.uniform(-1.0, 1.0, (n, 2)),
        "Aux": rng.uniform(-1.0, 1.0, (n, 1)),
        "Scalars": np.array([0.4]),
        "VariableDot": rng.uniform(-1.0, 1.0, (n, 2)),
    }


X = [0.1, 0.3, 0.5, 0.7, 0.9]


def test_the_vector_form_gives_every_hook_the_channel_form_does():
    a, b = Channels(), Vector()
    assert not a._vector and b._vector
    s = states()
    for got, want in zip(b.ComputePhysics(s, X, 0.2), a.ComputePhysics(s, X, 0.2)):
        for g, w in zip(got, want):
            np.testing.assert_allclose(np.asarray(g), np.asarray(w), rtol=1e-14, atol=0)
    for got, want in zip(b.ComputePhysicsDerivatives(s, X, 0.2), a.ComputePhysicsDerivatives(s, X, 0.2)):
        for g, w in zip(got, want):
            for key in ("Variable", "Derivative", "Flux", "Aux", "Scalars", "VariableDot"):
                np.testing.assert_allclose(np.asarray(g[key]), np.asarray(w[key]), rtol=1e-13, atol=1e-15)
    for g, w in zip(b.ComputeSourceTimeDerivatives(s, X, 0.2), a.ComputeSourceTimeDerivatives(s, X, 0.2)):
        np.testing.assert_allclose(g["Variable"], w["Variable"], rtol=1e-13, atol=1e-15)


def test_the_source_rows_carry_the_scalar_coupling_at_every_point():
    """The solver takes dS_i/dmu from the "Scalars" block of the source dicts
    ComputePhysicsDerivatives returns -- (nPoints, nScalars), read at
    Matrices.cpp's dSources_dScalars_Mat -- rather than through a hook of its
    own. Both forms must fill it, and with the same values the pointwise
    dSources_dScalars gives at each node, or the solver's Jacobian and the
    case's own derivative disagree."""
    s = states()
    for case in (Channels(), Vector()):
        sources = case.ComputePhysicsDerivatives(s, X, 0.2)[1]
        assert len(sources) == 2
        for i, row in enumerate(sources):
            block = np.asarray(row["Scalars"])
            assert block.shape == (5, 1), "a 1-D Scalars block reads as 'not supplied'"
            for j, x in enumerate(X):
                point = {k: (v if k == "Scalars" else v[j]) for k, v in s.items()}
                np.testing.assert_allclose(
                    block[j], np.asarray(case.dSources_dScalars(i, point, x, 0.2)), rtol=1e-13, atol=1e-15
                )


def test_the_jacobian_is_evaluated_once_for_both_hooks_on_one_state():
    case = Vector()
    calls = []
    original = case._jacobian_v
    case._jacobian_v = lambda *a: calls.append(1) or original(*a)
    s = states()
    case.ComputePhysicsDerivatives(s, X, 0.2)
    case.ComputeSourceTimeDerivatives(s, X, 0.2)
    assert len(calls) == 1
    s2 = states(seed=1)
    case.ComputeSourceTimeDerivatives(s2, X, 0.2)
    assert len(calls) == 2
    # and the parameters are part of the key
    case.params = case.params * 2.0
    case.ComputeSourceTimeDerivatives(s2, X, 0.2)
    assert len(calls) == 3


def test_the_input_cache_tells_equal_inputs_from_different_ones():
    a = {"x": jnp.arange(3.0), "t": 0.5}
    assert input_key(a) == input_key({"x": jnp.arange(3.0), "t": 0.5})
    assert input_key(a) != input_key({"x": jnp.arange(3.0).at[2].add(1e-12), "t": 0.5})
    assert input_key(a) != input_key({"x": jnp.arange(3.0), "t": 0.6})
    cache, n = InputCache(), []
    f = lambda v: n.append(1) or v * 2  # noqa: E731
    cache.get(f, jnp.ones(2))
    cache.get(f, jnp.ones(2))
    cache.get(f, jnp.zeros(2))
    assert len(n) == 2


def test_the_initial_hooks_compile_once_for_every_point():
    """The solver calls InitialAuxValue at every point, outside any trace. A
    loop whose body is a closure would compile on every eager call; jitted with
    the index static, the hook is traced once per index."""
    traces = []

    class Loops(Channels):
        def InitialAuxValue(self, index, x):
            traces.append(index)

            def body(i, c):  # a closure: a new function object on every call
                return c + x / 4.0

            return jax.lax.fori_loop(0, 4, body, 0.0 * x)

    case = Loops()
    values = [float(case.InitialAuxValue(0, x)) for x in np.linspace(0.0, 1.0, 50)]
    assert values[-1] == pytest.approx(1.0)
    assert len(traces) == 1


def test_a_case_can_keep_its_initial_hooks_eager():
    traces = []

    class Eager(Channels):
        jit_initial_hooks = False

        def InitialAuxValue(self, index, x):
            traces.append(index)
            return float(x) if x < 0.5 else 0.0  # Python control flow on x

    case = Eager()
    assert [case.InitialAuxValue(0, x) for x in (0.25, 0.75)] == [0.25, 0.0]
    assert len(traces) == 2


def test_the_initial_derivative_still_differentiates_the_jitted_value():
    case = Channels()
    assert float(case.InitialDerivative(0, 0.25)) == pytest.approx(np.pi * np.cos(np.pi * 0.25), rel=1e-12)


def test_the_compilation_cache_is_switched_on_by_a_call(tmp_path):
    before = jax.config.jax_compilation_cache_dir
    try:
        path = enable_compilation_cache(tmp_path / "cache", min_compile_time_secs=0.5)
        assert path.is_dir()
        assert jax.config.jax_compilation_cache_dir == str(tmp_path / "cache")
        assert jax.config.jax_persistent_cache_min_compile_time_secs == 0.5
    finally:
        jax.config.update("jax_compilation_cache_dir", before)


# ------------------------------------------- one shape, compiled ahead --


class WellPosed:
    """What a whole run needs of the physics above: an initial scalar, and a
    du/dt coefficient that adds to the mass term instead of cancelling it. The
    source reads du/dt without asking whether it is there, as a pointwise case
    may."""

    def __init__(self):
        super().__init__()
        self.params = jnp.array([0.3, -0.5])

    def InitialScalarValue(self, s):
        return 0.6


class Runs(WellPosed, Vector):
    pass


class RunsByChannel(WellPosed, Channels):
    pass


def run_config(tmp_path, **overrides):
    return {
        "PolynomialDegree": 3,
        "GridSize": 5,
        "LowerBoundary": 0.0,
        "UpperBoundary": 1.0,
        "delta_t": 0.01,
        "RelativeTolerance": 1e-6,
        "AbsoluteTolerance": [1e-8],
        "OutputFilename": str(tmp_path / "one_shape"),
        "WriteOutput": False,
    } | overrides


FACES = {"tau": 1.0, "tauScaling": "Diffusive", "TauKappa": "Face"}


@pytest.fixture
def compiled():
    """The names of the programs JAX compiles, in order."""
    names = []

    class Names(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            if message.startswith("Finished XLA compilation of "):
                names.append(message.split(" of ")[1].split(" in ")[0])

    logger, handler = logging.getLogger("jax"), Names()
    before = jax.config.jax_log_compiles, logger.propagate
    logger.addHandler(handler)
    logger.propagate = False
    jax.config.update("jax_log_compiles", True)
    try:
        yield names
    finally:
        jax.config.update("jax_log_compiles", before[0])
        logger.propagate = before[1]
        logger.removeHandler(handler)


@pytest.mark.parametrize("ahead", (True, False), ids=("ahead", "on-demand"))
@pytest.mark.parametrize(
    "case, programs",
    (
        (Runs, {"jit(_physics_program)": 1, "jit(_jacobian_program)": 1, "jit(_scalar_gradients)": 1}),
        # the flux, source and aux of each kind of evaluation
        (
            RunsByChannel,
            {"jit(_channel_program)": 3, "jit(_channel_gradient_program)": 3, "jit(_scalar_gradients)": 1},
        ),
    ),
    ids=("vector", "channels"),
)
def test_a_run_compiles_each_program_once(tmp_path, compiled, case, programs, ahead):
    """The initial condition, which has no du/dt, and every residual and
    Jacobian after it are one shape. Compiled ahead the count is the same: what
    is compiled ahead is what the run calls."""
    system = case()
    system.compile_ahead = ahead
    runner = manta.Runner(system)
    runner.configure(run_config(tmp_path))
    runner.run(0.02)
    assert {name: compiled.count(name) for name in programs} == programs


def test_programs_compiled_ahead_come_before_the_first_evaluation(tmp_path, compiled):
    at_first_values = []

    class First(Runs):
        def _physics_v(self, *args):
            if not at_first_values:
                at_first_values.extend(compiled)
            return super()._physics_v(*args)

    runner = manta.Runner(First())
    runner.configure(run_config(tmp_path))
    runner.run(0.01)
    assert {"jit(_physics_program)", "jit(_jacobian_program)", "jit(_scalar_gradients)"} <= set(at_first_values)


def test_a_face_batch_visited_every_residual_keeps_its_shape(tmp_path):
    case = Runs()
    runner = manta.Runner(case)
    runner.configure(run_config(tmp_path, **FACES))
    runner.run(0.01)
    assert case._batch_shape(10) == 10  # two faces a cell, on every residual
    assert case._batch_shape(20) == 20
    assert case._batch_shape(7) == 7  # a batch the plan does not list


def test_a_face_batch_visited_once_a_build_takes_the_nodes_shape(tmp_path, compiled):
    """And the steady state is the one the two shapes give."""
    answers, x = {}, np.linspace(0.05, 0.95, 7)
    for one in (True, False):
        compiled.clear()
        case = Runs()
        case.one_batch_shape = one
        runner = manta.Runner(case)
        runner.configure(run_config(tmp_path, **FACES, tauUpdate="JacobianBuild", SteadyStateSolver="PseudoTransient"))
        runner.run_ss()
        assert case._batch_shape(10) == (20 if one else 10)
        assert compiled.count("jit(_jacobian_program)") == (1 if one else 2)
        answers[one] = np.array([runner.getSolution(i, x) for i in range(2)])
    np.testing.assert_allclose(answers[True], answers[False], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("n", (1, 3, 5, 8, 10, 13))
def test_in_one_shape_gives_the_batch_it_was_asked_for(n):
    """Smaller than a call, a whole number of calls, and neither."""
    case, s, x = Vector(), states(n, seed=3), np.linspace(0.1, 0.9, n)
    y = eqx.partition(State.from_manta(s), lambda a: a.size > 0)[0]
    sizes = []

    def program(chunk, positions, t):
        sizes.append(len(positions))
        return case._jacobian_v(chunk, positions, t)

    got = in_one_shape(program, 5, y, x, 0.2)
    want = case._jacobian_v(y, x, 0.2)
    assert set(sizes) == {5} and len(sizes) == -(-n // 5)
    for g, w in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(want), strict=True):
        assert g.shape == w.shape
        np.testing.assert_allclose(g, w, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("case", (Channels, Vector))
def test_new_parameters_reach_the_compiled_programs(case):
    """`self` is static in every program, so parameters read off it would be
    those of the first trace."""
    changed, fresh, s = case(), case(), states()
    changed.ComputePhysics(s, X, 0.2)
    changed.ComputePhysicsDerivatives(s, X, 0.2)
    changed.params = fresh.params = changed.params * 2.0
    for got, want in zip(changed.ComputePhysics(s, X, 0.2), fresh.ComputePhysics(s, X, 0.2)):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    for got, want in zip(changed.ComputePhysicsDerivatives(s, X, 0.2), fresh.ComputePhysicsDerivatives(s, X, 0.2)):
        for g, w in zip(got, want):
            np.testing.assert_array_equal(g["Variable"], w["Variable"])

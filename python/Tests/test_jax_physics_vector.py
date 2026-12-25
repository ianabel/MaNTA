"""The whole-vector JAX interface: `physics`, `scalars`, the jitted initial
hooks and the compilation cache.

A case written channel by channel (`sigma`, `source`, `aux`) and the same case
written as one vector (`physics`) must give every hook the solver calls to
round-off: the values, the physics derivatives, the time-derivative block and
the scalar coupling the source rows carry in their `Scalars` block -- all of
which the vector form answers from one Jacobian. The full solves and adjoint
gradients are test_jax_scalars.py's, through the same forms.
"""

import numpy as np
import pytest

pytest.importorskip("equinox")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import manta  # noqa: E402
from manta.jax import VectorizedTransportSystem  # noqa: E402
from manta.jax import enable_compilation_cache  # noqa: E402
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

"""An initial state formed from the geometry, written as pure functions.

The hand-written half is two hooks that return dicts over the basis nodes. On
manta.jax a case writes ``initial_profiles(x, t0, params)`` and
``initial_state(x, geometry, t0, params)``, both pointwise and vmapped for it,
both returning the same keys the hooks do -- the contract one rank down.

What is checked here is that the derived hooks form the state the hand-written
numpy case forms, and that the vmap hands ``initial_state`` one point at a
time: the caster transposes (nGeometry, nPoints) to (nPoints, nGeometry) on
the way across, so a case that vmapped the wrong axis would see a point of
nPoints slots. The shape is the honest witness, not the value -- V' at the
first node is a plausible number for the wrong axis too.

``InitialScalarValueFromState`` has no pure form and the case writes it by
hand; it is here because the scalars fixture lives here, and because H is the
only unknown whose initial value survives IDACalcIC untouched.
"""

import numpy as np
import pytest

pytest.importorskip("equinox")

import jax  # noqa: E402

from netCDF4 import Dataset  # noqa: E402

from test_cpp_cases import remove_output  # noqa: E402
from test_field_coupling import BASE  # noqa: E402
from test_initial_state import (  # noqa: E402
    INTERPOLATION_GAP,
    ThetaPinchFromGeometry,
    in_work_dir,
    model_for,
    profile,
    run,
    slice0,
)
from theta_pinch_case import jax_theta_pinch  # noqa: E402

NODES = BASE["GridSize"] * (BASE["PolynomialDegree"] + 1)


@pytest.fixture(autouse=True)
def float64():
    with jax.enable_x64(True):
        yield


def test_the_two_hooks_are_derived_from_the_pure_functions():
    case = jax_theta_pinch(declare_initial_state=True)
    # On the class, not merely present: the bound C++ base carries both names
    # as discoverability stubs, so hasattr is True whatever happens.
    for name in ("InitialProfilesAt", "InitialState"):
        assert name in type(case).__dict__, f"manta.jax did not derive {name}"
    assert case.initialStateReadsGeometry is True


def test_a_case_without_the_pure_functions_gets_no_hooks():
    """Every JAX case written so far has neither: it must acquire no hook."""
    case = jax_theta_pinch()
    assert "InitialProfilesAt" not in type(case).__dict__
    assert "InitialState" not in type(case).__dict__
    assert case.initialStateReadsGeometry is False


@pytest.fixture(scope="module")
def jax_run(_work_dir):
    """One run of the derived case, shared by the shape check and the
    comparison: a JAX solve pays a compile before it pays a step, and running
    the same case twice to read two different records of it is most of what
    this file would cost.

    ``jax.enable_x64`` and the work directory are both entered here, for the
    same reason: the fixtures that normally supply them are autouse but
    function-scoped, and pytest sets this one up first. Without x64 the run is
    in float32 and IDACalcIC gives up with retval -4 -- which names neither
    JAX nor the precision.
    """
    with jax.enable_x64(True), in_work_dir(_work_dir):
        case = jax_theta_pinch(declare_initial_state=True)
        run("jax_init_file", case, model_for())
        data = slice0("jax_init_file")
    yield case, data
    with in_work_dir(_work_dir):
        remove_output("jax_init_file")


def test_the_vmapped_hooks_are_handed_one_point_at_a_time(jax_run):
    case, _ = jax_run
    assert case.state_shapes, "initial_state was never traced"
    # A scalar position and that point's four geometry slots -- not nPoints of
    # either, which is what the untransposed batch would give.
    assert set(case.state_shapes) == {((), (4,))}
    assert set(case.profile_shapes) == {()}


def test_the_derived_hooks_form_the_numpy_cases_state(jax_run):
    """The same initial condition, derived by JAX and written out by hand."""
    _, (xa, Na, Va) = jax_run
    try:
        run("np_init_file", ThetaPinchFromGeometry(), model_for())
        xb, Nb, Vb = slice0("np_init_file")
    finally:
        remove_output("np_init_file")

    # Both are V' n at t0, so both land on the profile and on each other.
    assert np.max(np.abs(Na / Va - profile(xa))) < INTERPOLATION_GAP
    np.testing.assert_allclose(Na, Nb, rtol=1e-9, atol=1e-12)


def test_a_scalar_reads_the_state_it_starts_from():
    """H is differential, so IDACalcIC leaves its initial value alone: what the
    hook returns is what the file holds, and the geometry-free guess is 0."""
    case = jax_theta_pinch(scalars=True, declare_initial_state=True)
    try:
        run("jax_init_scalar", case, model_for())
        with Dataset("jax_init_scalar.nc") as nc:
            H = float(np.array(nc.variables["H"][0]))
    finally:
        remove_output("jax_init_scalar")

    assert case.scalar_from_state, "InitialScalarValueFromState never fired"
    seen = {s for s, *_ in case.scalar_from_state}
    assert seen == {0, 1}, f"asked for scalars {sorted(seen)}"
    for s, shape, npoints, nweights, t0, whole in case.scalar_from_state:
        assert shape == (NODES, 4), "the geometry at every basis node"
        assert npoints == NODES and nweights == NODES
        assert t0 == 0.0
        assert whole > 0.0, "Int n B dx should not be zero"

    whole = case.scalar_from_state[0][-1]
    assert H == pytest.approx(0.25 * whole, rel=1e-12, abs=0.0)
    assert abs(H) > 1e-6, "the geometry-free guess is 0, so this must not be"

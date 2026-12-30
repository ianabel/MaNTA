"""Declared outputs written as pure functions on manta.jax.

The hand-written half is two hooks that return dicts: one over the output
grid, one over the basis nodes with the run's own quadrature. On manta.jax a
case writes ``output(index, state, x, t, params)`` -- pointwise, vmapped for
it -- and ``output_total(index, states, integrator, t, params)``, which is
``scalar``'s shape for ``scalar``'s reason.

What is checked here is that the derived hooks write the file the hand-written
numpy case writes, and that the vmap hands ``output`` one point at a time:
the caster transposes (nVars, nPoints) to (nPoints, nVars) on the way across,
so a case that vmapped the wrong axis would see a state of nPoints variables
and fail in a way the shape, not the value, is the honest witness to.
"""

import numpy as np
import pytest

pytest.importorskip("equinox")

import jax  # noqa: E402

import manta as MaNTA  # noqa: E402

from test_cpp_cases import remove_output  # noqa: E402
from test_outputs import OUT_POINTS, ThetaPinchWithOutputs, outputs_of, run  # noqa: E402
from theta_pinch_case import jax_theta_pinch  # noqa: E402


@pytest.fixture(autouse=True)
def float64():
    with jax.enable_x64(True):
        yield


def test_the_two_hooks_are_derived_from_the_pure_functions():
    case = jax_theta_pinch(declare_outputs=True)
    # On the class, not merely present: the bound C++ base carries both names
    # as discoverability stubs, so hasattr is True whatever happens.
    for name in ("ComputeOutputs", "ComputeOutputTotals"):
        assert name in type(case).__dict__, f"manta.jax did not derive {name}"
    assert [o.name for o in case.declaredOutputs] == ["n", "area"]
    assert case.numOutputProfiles == 1 and case.numOutputTotals == 1


def test_a_case_without_the_pure_functions_declares_no_outputs():
    """Every JAX case written so far has neither: it must acquire no hook."""
    case = jax_theta_pinch()
    assert "ComputeOutputs" not in type(case).__dict__
    assert "ComputeOutputTotals" not in type(case).__dict__
    assert list(case.declaredOutputs) == []


def test_the_vmapped_output_is_handed_one_point_at_a_time():
    case = jax_theta_pinch(declare_outputs=True)
    try:
        run("jax_outputs_shape", case)
    finally:
        remove_output("jax_outputs_shape")

    assert case.output_shapes, "output was never traced"
    # One variable and four geometry slots, at one point -- not nPoints of
    # either, which is what the untransposed batch would give.
    assert set(case.output_shapes) == {((1,), (4,))}
    # A total is not vmapped: it is handed the whole nodal state, (nNodes,
    # nGeometry), which for this run is 6 cells of k+1 = 4 nodes.
    assert set(case.total_shapes) == {(6 * 4, 4)}


def test_the_derived_hooks_write_the_numpy_cases_file():
    """The same two outputs, derived by JAX and written out by hand."""
    try:
        run("jax_outputs_file", jax_theta_pinch(declare_outputs=True))
        a = outputs_of("jax_outputs_file")
        run("np_outputs_file", ThetaPinchWithOutputs())
        b = outputs_of("np_outputs_file")
    finally:
        remove_output("jax_outputs_file")
        remove_output("np_outputs_file")

    assert a["n"].shape == (b["n"].shape[0], OUT_POINTS)
    # The two cases are the same physics written twice -- the JAX one's
    # derivatives come from autodiff, the numpy one's by hand -- so the states
    # agree to the integrator's own tolerance rather than to round-off.
    np.testing.assert_allclose(a["n"], b["n"], rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(a["area"], b["area"], rtol=1e-6, atol=1e-9)
    # And the total is the quantity it claims to be.
    np.testing.assert_allclose(a["area"], np.pi, rtol=1e-3, atol=0)

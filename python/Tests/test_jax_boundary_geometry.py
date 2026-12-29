"""A geometry-reading boundary datum written as one pure function on manta.jax.

The hand-written half is three hooks: the datum, its time derivative at fixed
geometry, and its derivative in the geometry slots -- the last being the
boundary's factor of the coupled Jacobian, which nothing else in a case
produces and which is easy to get wrong by hand. On manta.jax a case writes
``boundary_value(index, side, t, geometry, params)`` and the other two are
``jax.grad`` of it, in ``t`` and in ``geometry``.

What is checked here is that the derived hooks are the gradients they claim to
be, and that a solve through them lands on the same answer as the numpy case
that writes all three out by hand.
"""

import numpy as np
import pytest

pytest.importorskip("equinox")

import jax  # noqa: E402

import manta as MaNTA  # noqa: E402

from test_boundary_geometry import EDGE, WALL_GAP, WallReadsGeometry, run, wall  # noqa: E402
from test_cpp_cases import remove_output  # noqa: E402
from theta_pinch_case import jax_theta_pinch  # noqa: E402


@pytest.fixture(autouse=True)
def float64():
    with jax.enable_x64(True):
        yield


def test_the_three_hooks_are_derived_from_one_pure_function():
    case = jax_theta_pinch(boundary_geometry=True)
    # On the class, not merely present: `hasattr` is True whatever happens,
    # because the bound C++ base carries all three.
    for name in ("BoundaryValue", "dBoundaryValue_dt", "dBoundaryValue_dGeometry"):
        assert name in type(case).__dict__, f"manta.jax did not derive {name}"

    g = np.array([3.0, 0.5, 1.0, 2.0])
    upper = MaNTA.BoundarySide.Upper

    assert case.BoundaryValue(0, upper, 0.0, g) == pytest.approx(g[0] * case.edge)
    assert case.dBoundaryValue_dt(0, upper, 0.0, g) == pytest.approx(0.0)
    np.testing.assert_allclose(
        case.dBoundaryValue_dGeometry(0, upper, 0.0, g),
        [case.edge, 0.0, 0.0, 0.0],
        atol=1e-12,
    )


def test_a_case_without_the_pure_function_keeps_its_boundary_pair():
    """Every JAX case written so far has LowerBoundary/UpperBoundary and no
    boundary_value: it must not acquire a BoundaryValue that raises."""
    case = jax_theta_pinch()
    assert "BoundaryValue" not in type(case).__dict__
    assert case.UpperBoundary(0, 0.0) == pytest.approx(case.wallA * case.edge)


def test_the_derived_hooks_carry_a_solve_to_the_numpy_answer():
    """The same wall condition, derived by JAX and written out by hand."""
    try:
        run("jax_bv_wall", jax_theta_pinch(boundary_geometry=True))
        a, Vp_a = wall("jax_bv_wall")
        run("np_bv_wall", WallReadsGeometry())
        b, Vp_b = wall("np_bv_wall")
    finally:
        remove_output("jax_bv_wall")
        remove_output("np_bv_wall")

    assert a == pytest.approx(Vp_a * EDGE, abs=WALL_GAP)
    assert a == pytest.approx(b, abs=WALL_GAP), (
        f"the JAX case landed at {a:.12g} and the numpy one at {b:.12g}"
    )

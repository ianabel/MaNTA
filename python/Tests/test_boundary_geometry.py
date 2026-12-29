"""A boundary datum that reads the geometry, from Python.

The C++ half shipped in two pieces: a Dirichlet datum handed the geometry at
its own face (step 6 of GEOMETRY-IO-PLAN, PR #147), and then the same for every
other kind of end through the trace rows (BOUNDARY-CONDITIONS step 6, PR #153).
Neither bound anything to Python, so a Python case could declare neither the
flag nor the hooks. This is that half.

What a mirror wants it for is one line of physics: the wall holds a *density*,
and the variable the solver evolves is ``N = V' n``, so the wall value is
``V'(1) n_edge`` -- the equilibrium's own metric at the wall, which moves as the
equilibrium does. Written without geometry it is a constant, and the constant is
wrong the moment the field moves.

So the oracle here is that physics and not a plumbing check: the converged
``N`` at the wall is ``V'`` at the wall times the edge density, both read back
out of the output file, and a run of the same case with the geometry-free datum
lands somewhere else.
"""

import math

import numpy as np
import pytest
from netCDF4 import Dataset

import manta as MaNTA

from test_cpp_cases import remove_output
from test_field_coupling import BASE, FIELD_MODEL, NATIVE, tier
from theta_pinch_case import PythonThetaPinch
from theta_pinch_balance import PythonPressureBalance


EDGE = 0.1

# `u` at the wall is the DG solution's value there, which agrees with the trace
# datum to the discretisation's own accuracy and not to round-off: measured
# 2.9e-6 on this grid. The two data are 0.013 apart (V'(1) = 3.01, not pi), so
# anything between those separates them -- this is a hundredfold either way.
WALL_GAP = 1e-4


class WallReadsGeometry(PythonThetaPinch):
    """N at the wall is V'(1) times the edge density, not a constant.

    The lower end is Neumann with datum 0 -- PythonThetaPinch declares it so --
    which is the kind PR #153 added, and it reads the geometry here too, in the
    sense that it is handed it and ignores it.
    """

    boundaryReadsGeometry = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.value_calls = []
        self.dgeom_calls = []
        self.dt_calls = []
        self.readonly_refused = None

    def BoundaryValue(self, i, side, t, g):
        self.value_calls.append((i, side, t, len(g)))
        if self.readonly_refused is None and len(g):
            try:
                g["Vprime"] = 1.0
                self.readonly_refused = False
            except Exception:
                self.readonly_refused = True
        if side == MaNTA.BoundarySide.Upper:
            return g["Vprime"] * self.edge
        return 0.0

    def dBoundaryValue_dGeometry(self, i, side, t, g):
        self.dgeom_calls.append((i, side, len(g)))
        out = np.zeros(len(g))
        if side == MaNTA.BoundarySide.Upper:
            out[0] = self.edge
        return out

    def dBoundaryValue_dt(self, i, side, t, g):
        self.dt_calls.append((i, side, t, len(g)))
        return 0.0


class WallIgnoresGeometry(PythonThetaPinch):
    """The same case with the hook but without the flag: the view is empty."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sizes = set()

    def BoundaryValue(self, i, side, t, g):
        self.sizes.add(len(g))
        if side == MaNTA.BoundarySide.Upper:
            return self.wallA * self.edge
        return 0.0


def run(stem, case, source=FIELD_MODEL, coupling="coupled", model=None, **overrides):
    remove_output(stem)
    runner = MaNTA.Runner(case)
    if model is not None:
        runner.set_equilibrium_model(model)
    runner.configure(dict(tier(source, coupling), OutputFilename=stem, **overrides))
    runner.run()
    return runner


def wall(stem):
    """(N, V') at the upper end of the last slice written."""
    with Dataset(stem + ".nc") as nc:
        N = np.array(nc.groups["N"].variables["u"][:])
        Vp = np.array(nc.groups["ThetaPinch"].variables["Vprime"][:])
    return float(N[-1, -1]), float(Vp[-1, -1])


def test_a_python_datum_is_handed_the_geometry_at_its_own_face():
    """Both ends, every variable, with the model's four slots in it."""
    case = WallReadsGeometry()
    try:
        run("py_bv_handed", case)
    finally:
        remove_output("py_bv_handed")

    assert case.value_calls, "BoundaryValue was never called"
    sides = {c[1] for c in case.value_calls}
    assert sides == {MaNTA.BoundarySide.Lower, MaNTA.BoundarySide.Upper}
    assert {c[3] for c in case.value_calls} == {4}, "the geometry view was not four slots"
    assert case.readonly_refused is True, "the geometry view let the case write to it"


def test_the_wall_value_is_the_geometry_times_the_edge_density():
    """The oracle: N(1) == V'(1) * n_edge, both read back out of the file."""
    try:
        run("py_bv_wall", WallReadsGeometry())
        N, Vp = wall("py_bv_wall")
    finally:
        remove_output("py_bv_wall")

    assert abs(N - Vp * EDGE) < WALL_GAP, (
        f"N at the wall is {N:.12g}, not V'(1) n_edge = {Vp * EDGE:.12g}"
    )


def test_a_geometry_free_datum_lands_somewhere_else():
    """The negative control: the constant wall value is not that answer."""
    try:
        run("py_bv_const", WallIgnoresGeometry())
        N, Vp = wall("py_bv_const")
    finally:
        remove_output("py_bv_const")

    assert abs(N - math.pi * EDGE) < WALL_GAP, "the constant datum did not hold"
    assert abs(N - Vp * EDGE) > 100 * WALL_GAP, (
        "V' at the wall is too close to pi here for this case to tell the two data apart"
    )


def test_a_case_that_does_not_declare_the_flag_is_handed_nothing():
    """The gate: without boundaryReadsGeometry the view is empty, not absent."""
    case = WallIgnoresGeometry()
    try:
        run("py_bv_gated", case)
    finally:
        remove_output("py_bv_gated")

    assert case.sizes == {0}, f"geometry reached an undeclared case: {case.sizes}"


@pytest.mark.parametrize(
    "source,coupling,asked",
    [
        pytest.param(FIELD_MODEL, "coupled", True, id="tier2"),
        pytest.param(FIELD_MODEL, "reduced", True, id="tier1"),
        pytest.param(NATIVE, "consistent", False, id="tier0"),
    ],
)
def test_the_geometry_derivative_is_asked_for_exactly_where_it_builds_a_block(
    source, coupling, asked
):
    """Tiers 2 and 1 have a coupling block to fill; tier 0 is a black box."""
    case = WallReadsGeometry()
    stem = f"py_bv_d_{coupling}"
    try:
        run(stem, case, source=source, coupling=coupling)
    finally:
        remove_output(stem)

    if asked:
        assert case.dgeom_calls, "no coupling block asked for the derivative"
        assert {c[2] for c in case.dgeom_calls} == {4}
    else:
        assert not case.dgeom_calls, (
            "tier 0 has no coupling block, so it has nothing to do with the derivative"
        )


def test_the_time_derivative_is_handed_the_geometry_too():
    case = WallReadsGeometry()
    try:
        run("py_bv_dt", case)
    finally:
        remove_output("py_bv_dt")

    assert case.dt_calls, "dBoundaryValue_dt was never called"
    assert {c[3] for c in case.dt_calls} == {4}


def test_the_boundary_faces_are_announced_to_a_python_model():
    """The plan a Python equilibrium model is handed names the two ends."""
    seen = {}

    class Records(PythonPressureBalance):
        def prepareGeometry(self, plan):
            seen["uses"] = [s.use for s in plan.sitesOf(MaNTA.GeometryCadence.EverySolve)]

    try:
        run(
            "py_bv_plan",
            WallReadsGeometry(),
            source={},
            coupling="reduced",
            model=Records(np.linspace(0.0, 1.0, BASE["GridSize"] + 1)),
        )
    finally:
        remove_output("py_bv_plan")

    assert any("boundary data" in u for u in seen.get("uses", [])), (
        f"the boundary faces were not announced: {seen.get('uses')}"
    )


def test_once_per_run_is_a_cadence_python_can_name():
    """P5 added it in C++ and nothing bound it, so no model could ask."""
    assert hasattr(MaNTA.GeometryCadence, "OncePerRun")


def test_the_spec_carries_the_flag():
    spec = MaNTA.SystemSpec(
        variables=[MaNTA.Field("N")], readsGeometry=True, boundaryReadsGeometry=True
    )
    assert spec.boundaryReadsGeometry is True
    spec.boundaryReadsGeometry = False
    assert spec.boundaryReadsGeometry is False


def test_the_flag_without_reads_geometry_is_refused():
    """SystemSpec::validate's rule, reaching Python."""
    spec = MaNTA.SystemSpec(variables=[MaNTA.Field("N")], boundaryReadsGeometry=True)
    with pytest.raises(Exception, match="boundaryReadsGeometry"):
        spec.validate()

"""Declared case outputs, from Python.

The C++ half shipped in two pieces: profiles on the output grid (step 4a of
GEOMETRY-IO-PLAN, PR #144) and totals on the basis nodes with the run's own
quadrature weights (step 4b', PR #152). Neither bound anything to Python, so a
Python case could declare no outputs and write neither hook. This is that half.

What a case wants it for: the solver evolves ``N = V' n`` and a reader wants
``n``. That is not a variable, it is a function of the state *and of the
geometry at the same point*, which is exactly what the output hook is handed
and what no post-processing script has -- the geometry at the output grid
belongs to the equilibrium of the state being written, not to any state the
file carries twice.

So the oracles here are the file's own arithmetic rather than a plumbing
check. ``n`` written by the hook must equal ``u`` divided by ``Vprime``, both
read back out of the same slice of the same file; the slot the hook says it
saw must equal the ``Vprime`` the solver wrote beside it, to the last bit; and
the quadrature weights a total integrates with must sum to the domain's
length.
"""

import numpy as np
import pytest
from netCDF4 import Dataset

import manta as MaNTA

from test_cpp_cases import remove_output
from test_field_coupling import FIELD_MODEL, NATIVE, tier
from theta_pinch_case import PythonThetaPinch
from theta_pinch_balance import PythonPressureBalance


OUT_POINTS = 21


class ThetaPinchWithOutputs(PythonThetaPinch):
    """Two profiles and two totals, three of them reading the geometry.

    ``Vp_seen`` is the discriminating one: it is the slot the hook was handed,
    and the solver writes the same number into the field's own group from the
    same call. A hook handed no geometry, or the geometry of some other state,
    shows up there and nowhere else.
    """

    outputs = [
        MaNTA.Output("n", "density, N / V'", "n0"),
        MaNTA.Output("Vp_seen", "the geometry slot the output hook was handed", "1"),
        MaNTA.Output("span", "the quadrature weights' own sum", "",
                     kind=MaNTA.OutputKind.Total),
        MaNTA.Output("area", "Int V' dx, which the wall fixes at pi a^2", "",
                     kind=MaNTA.OutputKind.Total),
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.profile_calls = []
        self.total_calls = []

    def ComputeOutputs(self, states, points, t):
        geometry = np.asarray(states["Geometry"])
        u = np.asarray(states["Variable"])[:, 0]
        self.profile_calls.append((len(points), t, geometry.shape))
        Vp = geometry[:, 0]
        return {"n": u / Vp, "Vp_seen": Vp}

    def ComputeOutputTotals(self, states, points, weights, phi_boundary, t):
        geometry = np.asarray(states["Geometry"])
        w = np.asarray(weights)
        self.total_calls.append((len(points), t, geometry.shape, np.shape(phi_boundary)))
        return {"span": float(w.sum()), "area": float(np.dot(w, geometry[:, 0]))}


class ThetaPinchMisnamesAnOutput(ThetaPinchWithOutputs):
    def ComputeOutputs(self, states, points, t):
        out = super().ComputeOutputs(states, points, t)
        out["density"] = out.pop("n")
        return out


class ThetaPinchForgetsATotal(ThetaPinchWithOutputs):
    def ComputeOutputTotals(self, states, points, weights, phi_boundary, t):
        out = super().ComputeOutputTotals(states, points, weights, phi_boundary, t)
        del out["area"]
        return out


class ThetaPinchDeclaresButDoesNotCompute(PythonThetaPinch):
    outputs = [MaNTA.Output("n", "density", "n0")]


def run(stem, case, source=FIELD_MODEL, coupling="coupled", model=None, **overrides):
    remove_output(stem)
    runner = MaNTA.Runner(case)
    if model is not None:
        runner.set_equilibrium_model(model)
    runner.configure(dict(tier(source, coupling), OutputFilename=stem,
                          OutputPoints=OUT_POINTS, **overrides))
    runner.run()
    return runner


def outputs_of(stem, group="Outputs"):
    """Every variable of the output group, plus the two the oracle needs."""
    with Dataset(stem + ".nc") as nc:
        g = nc.groups[group]
        out = {name: np.array(v[:]) for name, v in g.variables.items()}
        out["u"] = np.array(nc.groups["N"].variables["u"][:])
        out["Vprime"] = np.array(nc.groups["ThetaPinch"].variables["Vprime"][:])
    return out


def test_a_python_case_writes_its_declared_profiles():
    """n = u / V', both read back out of the same slice of the same file."""
    case = ThetaPinchWithOutputs()
    try:
        run("py_outputs_profiles", case)
        f = outputs_of("py_outputs_profiles")
    finally:
        remove_output("py_outputs_profiles")

    assert f["n"].shape == f["u"].shape
    # Not vacuous: V' is about 3 here, so n and u are a factor of three apart
    # and neither is zero. A hook handed no geometry could not tell them apart.
    assert np.min(np.abs(f["n"])) > 0.0
    assert not np.allclose(f["n"], f["u"], rtol=0.5)
    assert np.allclose(f["n"], f["u"] / f["Vprime"], rtol=0, atol=1e-12)
    # The discriminating one: the hook's geometry is the solver's own, bit for
    # bit, and not some other state's.
    assert np.array_equal(f["Vp_seen"], f["Vprime"])


def test_a_python_case_writes_its_declared_totals():
    """The weights span the domain, and Int V' dx is the wall's pi a^2."""
    case = ThetaPinchWithOutputs()
    try:
        run("py_outputs_totals", case)
        f = outputs_of("py_outputs_totals")
    finally:
        remove_output("py_outputs_totals")

    assert np.allclose(f["span"], 1.0, rtol=0, atol=1e-12)
    # The model fixes Int_0^1 V' dx = pi a^2 with a 16-point Gauss rule per
    # cell on the exact V'; the run's own weights integrate its degree-k
    # interpolant, so the two differ by that interpolation error and not by
    # round-off.
    assert np.allclose(f["area"], np.pi, rtol=1e-3, atol=0)


def test_the_output_hooks_are_handed_the_geometry_they_were_promised():
    case = ThetaPinchWithOutputs()
    try:
        run("py_outputs_geom", case)
    finally:
        remove_output("py_outputs_geom")

    assert case.profile_calls, "ComputeOutputs was never called"
    assert case.total_calls, "ComputeOutputTotals was never called"
    # A profile is on the output grid; a total is on the k+1 basis nodes.
    for nPoints, _, shape in case.profile_calls:
        assert nPoints == OUT_POINTS
        assert shape == (OUT_POINTS, 4), "the four slots at every output point"
    for nPoints, _, shape, phi in case.total_calls:
        assert shape == (nPoints, 4)
        assert phi == (4, 2), "phiBoundary is (k+1, 2)"


def test_an_output_the_case_did_not_declare_is_refused_by_name():
    case = ThetaPinchMisnamesAnOutput()
    with pytest.raises(Exception, match="density"):
        run("py_outputs_misnamed", case)
    remove_output("py_outputs_misnamed")


def test_a_declared_output_the_case_did_not_return_is_refused_by_name():
    case = ThetaPinchForgetsATotal()
    with pytest.raises(Exception, match="area"):
        run("py_outputs_missing", case)
    remove_output("py_outputs_missing")


def test_a_case_that_declares_outputs_and_writes_no_hook_is_refused():
    """Not a column of zeros: the whole point is that nothing says so."""
    case = ThetaPinchDeclaresButDoesNotCompute()
    with pytest.raises(Exception, match="ComputeOutputs"):
        run("py_outputs_nohook", case)
    remove_output("py_outputs_nohook")


def test_a_case_declaring_no_outputs_has_no_group_and_is_never_called():
    case = PythonThetaPinch()
    try:
        run("py_outputs_none", case)
        with Dataset("py_outputs_none.nc") as nc:
            assert "Outputs" not in nc.groups
    finally:
        remove_output("py_outputs_none")


def test_the_output_group_is_renamable():
    class Renamed(ThetaPinchWithOutputs):
        outputGroup = "Derived"

    case = Renamed()
    try:
        run("py_outputs_renamed", case)
        f = outputs_of("py_outputs_renamed", group="Derived")
        assert np.array_equal(f["Vp_seen"], f["Vprime"])
        with Dataset("py_outputs_renamed.nc") as nc:
            assert "Outputs" not in nc.groups
    finally:
        remove_output("py_outputs_renamed")


def test_an_output_declaration_round_trips_through_the_spec():
    o = MaNTA.Output("N_D", "deuteron inventory", "", kind=MaNTA.OutputKind.Total)
    assert (o.name, o.description, o.units) == ("N_D", "deuteron inventory", "")
    assert o.kind == MaNTA.OutputKind.Total
    # The default, so every declaration written before totals existed is a
    # profile.
    assert MaNTA.Output("n").kind == MaNTA.OutputKind.Profile

    spec = MaNTA.SystemSpec(variables=[MaNTA.Field("n")],
                            outputs=[o], outputGroup="Derived")
    assert [s.name for s in spec.outputs] == ["N_D"]
    assert spec.outputGroup == "Derived"


def test_the_output_sites_of_the_plan_are_nameable_from_python():
    """P8a found GeometryCadence.OncePerRun added in C++ and left unbound, so
    the value could not be asked for at all. These are the same shape of gap:
    the two output kinds, their two entries and the cadence they run at."""
    assert hasattr(MaNTA.EvaluationKind, "Output")
    assert hasattr(MaNTA.EvaluationKind, "OutputTotals")
    assert hasattr(MaNTA.EvaluationEntry, "ComputeOutputs")
    assert hasattr(MaNTA.EvaluationEntry, "ComputeOutputTotals")
    assert hasattr(MaNTA.EvaluationCadence, "PerOutput")


def test_a_python_case_announces_its_output_sites_in_the_plan():
    """Both kinds announced, at the points each hook is then handed."""
    seen = []

    class Watches(ThetaPinchWithOutputs):
        def prepareEvaluation(self, plan):
            seen.append(plan)

    case = Watches()
    try:
        run("py_outputs_plan", case)
    finally:
        remove_output("py_outputs_plan")

    assert seen, "prepareEvaluation was never called"
    plan = seen[-1]
    assert plan.has(MaNTA.EvaluationKind.Output)
    assert plan.has(MaNTA.EvaluationKind.OutputTotals)
    entries = {s.entry for s in plan.sites}
    assert MaNTA.EvaluationEntry.ComputeOutputs in entries
    assert MaNTA.EvaluationEntry.ComputeOutputTotals in entries
    assert len(plan.points(MaNTA.EvaluationKind.Output)) == OUT_POINTS
    # And the hook was handed exactly those points, which is what the
    # announcement is for.
    assert case.profile_calls[0][0] == OUT_POINTS
    assert case.total_calls[0][0] == len(plan.points(MaNTA.EvaluationKind.OutputTotals))

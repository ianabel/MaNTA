"""The geometry plan from Python: ``manta.EquilibriumModel.prepareGeometry``.

MaNTA announces every point it will ask a geometry source for geometry at,
before it asks at any of them. The point of it is a model like MEQ's, which
solves on a mesh of its own and serves lines extracted from the answer: it has
to set those lines up in advance, and the only alternative to being told is
inferring the points from the first call that arrives.

So what these pin is the contract, not the plumbing: the plan reaches a Python
model before its first ``Solve``; the two cadences are separable, so a model
can freeze the per-Solve points without paying for the output grid on every
residual; and the points the plan announces are the points the solver then asks
at, exactly -- compared with ``==`` and not a tolerance, because the solver
builds both with the same code.
"""

import numpy as np
import pytest

import manta as MaNTA

from test_cpp_cases import remove_output
from test_field_coupling import BASE
from theta_pinch_balance import PythonPressureBalance


class Records(PythonPressureBalance):
    """Keeps every plan it is handed, and the order against its own Solves."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.plans = []
        self.log = []

    def prepareGeometry(self, plan):
        self.plans.append(plan)
        self.log.append("prepare")

    def Solve(self, states, points, weights, t, warm):
        self.log.append("solve")
        return super().Solve(states, points, weights, t, warm)


class FreezesEverySolveOnly(PythonPressureBalance):
    """MEQ's shape: serves the points it froze, and refuses the rest.

    A model is entitled to do this -- MaNTA undertakes never to ask outside the
    plan -- and this is the model that proves the undertaking is worth
    something, since an unannounced point raises here rather than returning
    something plausible.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.frozen = None
        self.refused = []

    def prepareGeometry(self, plan):
        self.frozen = np.asarray(plan.pointsAt(MaNTA.GeometryCadence.EverySolve))

    def Geometry(self, e, points):
        points = np.asarray(points)
        if self.frozen is None:
            raise RuntimeError("asked for geometry before being handed a plan")
        outside = points[~np.isin(points, self.frozen)]
        if outside.size:
            self.refused.append(outside)
            raise ValueError(f"this model serves only the points it froze; {outside[:3]} are not among them")
        return super().Geometry(e, points)


class ServesBothCadences(PythonPressureBalance):
    """What a model does once it honours the plan: freeze both sets, serve both.

    Refuses anything outside, as MEQ does, and serves the output grid through
    OutputGeometry -- one call a written state, at points no residual visits.
    This is the run that cannot be written today.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.every_solve = None
        self.at_output = None
        self.refused = []
        self.output_calls = 0

    def prepareGeometry(self, plan):
        self.every_solve = np.asarray(plan.pointsAt(MaNTA.GeometryCadence.EverySolve))
        self.at_output = np.asarray(plan.pointsAt(MaNTA.GeometryCadence.AtOutput))

    def _check(self, points, frozen, where):
        outside = np.asarray(points)[~np.isin(np.asarray(points), frozen)]
        if outside.size:
            self.refused.append((where, outside))
            raise ValueError(f"{where}: {outside[:3]} were not announced")

    def Geometry(self, e, points):
        # Either cadence: a case's own diagnostics read geometry at the output
        # points through the pointwise provider, so Geometry is asked there too.
        both = np.concatenate([self.every_solve, self.at_output])
        self._check(points, both, "Geometry")
        return super().Geometry(e, points)

    def OutputGeometry(self, e, points, slots):
        self.output_calls += 1
        self._check(points, self.at_output, "OutputGeometry")
        return np.asarray(super().Geometry(e, points))[list(slots), :]


def config(stem, **overrides):
    return dict(BASE, OutputFilename=stem, **overrides)


def run(stem, model, **overrides):
    remove_output(stem)
    runner = MaNTA.Runner("ThetaPinchDiffusion")
    runner.set_equilibrium_model(model)
    runner.configure(config(stem, **overrides))
    runner.run()
    return runner


def boundaries():
    return np.linspace(0.0, 1.0, BASE["GridSize"] + 1)


def test_a_python_model_receives_the_plan():
    """Before the first Solve, once, with both cadences in it."""
    model = Records(boundaries())
    run("geometry_plan_python", model)

    assert model.log, "the model was never called at all"
    assert model.log[0] == "prepare", f"the plan arrived after {model.log[0]}"
    assert len(model.plans) == 1, "told more than once for one configuration"

    plan = model.plans[0]
    every = np.asarray(plan.pointsAt(MaNTA.GeometryCadence.EverySolve))
    at_output = np.asarray(plan.pointsAt(MaNTA.GeometryCadence.AtOutput))

    assert every.size > 0
    assert at_output.size > 0
    # Two sets, not one: the output grid is uniform and the solve points are the
    # discretisation's, so a model that treated them alike would extract the
    # output grid on every residual.
    assert every.size != at_output.size
    assert plan.nGeom == len(PythonPressureBalance.geometry)
    assert plan.covers(float(every[0]), MaNTA.GeometryCadence.EverySolve)
    assert not plan.covers(-1.0, MaNTA.GeometryCadence.EverySolve)


def test_the_cadences_are_separable_in_python():
    """A model may freeze EverySolve alone -- and is then diagnosable, not wrong.

    With the output's geometry off, nothing outside the per-Solve points is ever
    asked for and the run completes. With it on, the output grid is asked for,
    the model refuses, and the refusal names the points. That is MEQ's position
    today, and the reason the AtOutput half of the plan exists.
    """
    quiet = FreezesEverySolveOnly(boundaries())
    run("geometry_cadence_off", quiet, WriteOutput=False)
    assert quiet.frozen is not None and quiet.frozen.size > 0
    assert quiet.refused == [], "a point outside the plan was asked for"

    strict = FreezesEverySolveOnly(boundaries())
    with pytest.raises(Exception):
        run("geometry_cadence_on", strict, WriteOutput=True)
    assert strict.refused, "the output grid was served from the per-Solve points"


def test_write_geometry_off_does_not_stop_the_case_asking_at_the_output_points():
    """The finding, pinned: the gate on the output points is WriteOutput.

    WriteGeometry governs the *model's* slots in the field group. It does not
    govern a case reading geometry in its own diagnostics, which
    AutodiffTransportSystem does one output point at a time through the
    geometry provider. So a run with WriteGeometry off still asks at the output
    grid, and the plan announces those points under WriteOutput rather than
    under WriteGeometry -- a model that honours the plan would otherwise refuse
    a point MaNTA had promised never to ask at.
    """
    strict = FreezesEverySolveOnly(boundaries())
    with pytest.raises(Exception):
        run("geometry_slots_off", strict, WriteGeometry=False, WriteOutput=True)
    assert strict.refused, "nothing asked at the output points with the slots off"


def test_a_model_can_serve_the_output_grid_itself():
    """The payoff: a run that honours the plan on both sides writes a file.

    A model that serves only what it froze cannot write output today -- the
    output grid is points it never solved at, and nothing told it they were
    coming. Told, and given a hook that is asked once a written state rather
    than once per slot per point, it serves them and the run completes.
    """
    model = ServesBothCadences(boundaries())
    run("geometry_output_served", model, WriteOutput=True)

    assert model.refused == [], f"asked outside the plan: {model.refused}"
    assert model.output_calls > 0, "OutputGeometry was never reached"
    assert model.at_output is not None and model.at_output.size > 0


def test_a_model_without_prepare_geometry_is_left_alone():
    """The base does nothing, and binding the stub did not break the fall-through.

    #119's trap, in its own words: py::get_override returns nothing when the
    attribute resolves to a cpp_function, so a model defining no
    prepareGeometry must still reach the C++ default rather than the bound
    no-op. Driven through a real run, not argued.
    """
    plain = PythonPressureBalance(boundaries())
    run("geometry_plan_default", plain)
    assert plain.solves > 0

    assert hasattr(MaNTA.EquilibriumModel, "prepareGeometry")
    assert "prepareGeometry" in dir(MaNTA.EquilibriumModel)

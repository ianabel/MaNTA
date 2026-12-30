"""A Python equilibrium model's own output group.

The C++ half shipped in P4: ``ModelOutput``, the three hooks on both model
types, ``FieldModelEquilibrium``'s forwarding and ``writesOutput`` on both
specs (Tests/UnitTests/ModelOutputTests.cpp). Nothing was bound, so a Python
model had no way to write anything of its own beside the geometry slots MaNTA
writes for it. This is that half.

What it is for (GEOMETRY-IO-PLAN.md D3): a model's own state is not the
geometry. MEQ's psi(R, Z), a flux-surface table, a convergence history -- none
of them is a slot, none of them is on the run's x grid, and a model handed the
file itself could write outside its own group. So it is handed a writer that
cannot leave it.

The round trip here is the C++ fixture's, deliberately: a (t, R, Z) array and a
time series written to satisfy ``psi_RZ(t, i, j) = psi_axis(t) + i + 10 j``, so
the readback needs nothing from the physics, and a mesh that is 3 by 2 rather
than square, so R and Z the wrong way round is a shape error rather than a
silent transpose.
"""

import numpy as np
import pytest
from netCDF4 import Dataset

import manta as MaNTA

from test_cpp_cases import remove_output
from test_field_coupling import BASE
from theta_pinch_balance import PythonPressureBalance


# Neither length is the output grid's, and they differ from each other.
R_COORD = [0.0, 0.5, 1.5]
Z_COORD = [-1.0, 2.0]


def cell_value(scale, i, j):
    return scale + i + 10.0 * j


class BalanceWritesOutput(PythonPressureBalance):
    """The port, writing a field of its own into its own group.

    ``collision`` makes one write take a name that is already the group's, each
    refused for its own reason; ``stash`` keeps the writer past the call it was
    handed to.
    """

    writes_output = True

    def __init__(self, *args, collision=None, stash=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.collision = collision
        self.stash = stash
        self.kept = None
        self.initialised, self.written, self.finalised = [], [], 0

    def initialiseOutput(self, out, e, t):
        self.initialised.append(t)
        if self.stash:
            self.kept = out
        assert out.group_name == self.name

        if self.collision == "attribute":
            out.add_attribute("label", "the model's own idea of x")
        out.add_attribute("fixture", "a model's own attribute")

        if self.collision == "dimension":
            out.add_dimension("x", R_COORD)
        out.add_dimension("R", R_COORD)
        out.add_dimension("Z", Z_COORD)

        if self.collision == "slot":
            out.add_variable("Vprime", ["t"], "a name the group already holds", "")
        out.add_variable("psi_RZ", ["t", "R", "Z"],
                         "the model's own two-dimensional field", "Wb")
        out.add_variable("psi_flat", ["t", "R", "Z"], "the same, written flat", "Wb")
        out.add_variable("psi_axis", ["t"], "the model's own time series", "Wb")
        out.add_variable("slices", [], "how many slices the model wrote", "")

        self.writeOutput(out, e, t, 0)

    def writeOutput(self, out, e, t, t_index):
        self.written.append(t)
        scale = e.C
        m = np.array([[cell_value(scale, i, j) for j in range(len(Z_COORD))]
                      for i in range(len(R_COORD))])
        out.put("psi_RZ", m, t_index)
        # The same values through the other writer, so put_tensor is checked
        # against put rather than against a second copy of the oracle.
        out.put_tensor("psi_flat", list(m.reshape(-1)),
                       [len(R_COORD), len(Z_COORD)], t_index)
        out.put("psi_axis", [[scale]], t_index)

    def finaliseOutput(self, out):
        self.finalised += 1
        # Known only at the end, which is what finaliseOutput is for.
        out.put("slices", [[float(len(self.written))]])


class BalanceWritesNothing(PythonPressureBalance):
    """The control: the hooks exist and the flag does not, so none is called."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0

    def initialiseOutput(self, out, e, t):
        self.calls += 1

    def writeOutput(self, out, e, t, t_index):
        self.calls += 1

    def finaliseOutput(self, out):
        self.calls += 1


def run(stem, model, **overrides):
    remove_output(stem)
    runner = MaNTA.Runner("ThetaPinchDiffusion")
    runner.set_equilibrium_model(model)
    runner.configure(dict(BASE, FieldCoupling="consistent",
                          OutputFilename=stem, **overrides))
    runner.run()
    return runner


def model_for(cls=BalanceWritesOutput, **kwargs):
    return cls(np.linspace(0.0, 1.0, BASE["GridSize"] + 1), **kwargs)


def test_a_python_model_writes_its_own_group_and_it_reads_back():
    model = model_for()
    try:
        run("py_model_output", model)
        with Dataset("py_model_output.nc") as nc:
            g = nc.groups["ThetaPinch"]
            psi = np.array(g.variables["psi_RZ"][:])
            flat = np.array(g.variables["psi_flat"][:])
            axis = np.array(g.variables["psi_axis"][:])
            slices = float(np.array(g.variables["slices"][:]))
            fixture = g.getncattr("fixture")
            # The model's own axes are written as variables of the same name,
            # the convention every netCDF reader understands.
            R = np.array(g.variables["R"][:])
            Z = np.array(g.variables["Z"][:])
    finally:
        remove_output("py_model_output")

    assert fixture == "a model's own attribute"
    assert np.array_equal(R, R_COORD) and np.array_equal(Z, Z_COORD)
    assert psi.shape == (len(axis), len(R_COORD), len(Z_COORD))
    assert np.array_equal(psi, flat)

    worst = 0.0
    for n in range(psi.shape[0]):
        for i in range(len(R_COORD)):
            for j in range(len(Z_COORD)):
                worst = max(worst, abs(psi[n, i, j] - cell_value(axis[n], i, j)))
    assert worst == 0.0, f"worst cell miss {worst:.3e}"

    assert model.finalised == 1
    assert slices == len(model.written)
    assert len(model.written) == psi.shape[0]
    assert len(model.initialised) == 1


@pytest.mark.parametrize(
    "collision,match",
    [
        pytest.param("slot", "Vprime", id="a-geometry-slot"),
        pytest.param("dimension", "x", id="the-runs-own-dimension"),
        pytest.param("attribute", "label", id="the-groups-own-attribute"),
    ],
)
def test_a_name_the_group_already_holds_is_refused(collision, match):
    model = model_for(collision=collision)
    with pytest.raises(Exception, match=match):
        run("py_model_collide", model)
    remove_output("py_model_collide")


def test_a_writer_kept_past_its_call_is_refused():
    model = model_for(stash=True)
    try:
        run("py_model_stash", model)
        assert model.kept is not None
        with pytest.raises(Exception, match="ThetaPinch"):
            model.kept.put("psi_axis", [[1.0]], 0)
    finally:
        remove_output("py_model_stash")


def test_a_model_that_declares_no_output_is_asked_for_nothing():
    """`writes_output` is declared as data because finding out would cost an
    equilibrium solve on a run with WriteGeometry off."""
    model = model_for(BalanceWritesNothing)
    try:
        run("py_model_silent", model, WriteGeometry=False)
        with Dataset("py_model_silent.nc") as nc:
            assert "psi_RZ" not in nc.groups["ThetaPinch"].variables
    finally:
        remove_output("py_model_silent")
    assert model.calls == 0


def test_the_models_own_output_is_not_in_the_restart_file():
    model = model_for()
    try:
        run("py_model_restart", model)
        with Dataset("py_model_restart.restart.nc") as nc:
            assert "psi_RZ" not in nc.groups["ThetaPinch"].variables
    finally:
        remove_output("py_model_restart")


def test_a_class_attribute_contradicting_an_explicit_spec_is_refused():
    """As for writes_restart: the symptom is otherwise a hook never called."""

    class Contradicts(PythonPressureBalance):
        writes_output = True

        def __init__(self, cell_boundaries):
            spec = MaNTA.EquilibriumSpec(
                geometry=list(PythonPressureBalance.geometry),
                label=PythonPressureBalance.label,
                name=PythonPressureBalance.name,
            )
            MaNTA.EquilibriumModel.__init__(self, spec)

    with pytest.raises(TypeError, match="writes_output"):
        Contradicts(np.linspace(0.0, 1.0, 7))


def test_the_spec_carries_writes_output():
    model = model_for()
    assert model.spec.writesOutput is True
    assert model_for(BalanceWritesNothing).spec.writesOutput is False

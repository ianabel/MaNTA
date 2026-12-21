"""MEQ's AS-4 from Python: a ``manta.EquilibriumModel`` that adapts its mesh.

The C++ contract is "null means unchanged", which a Python model cannot
express -- it has no ``unique_ptr`` to return null in place of. So a Python
model keeps MEQ's own contract instead, and returns **the object it was
handed** when nothing moved; the trampoline maps that identity to null. These
pin that mapping, and that a model which defines no ``Adapt`` at all is left
alone.

``AdaptEquilibrium`` is what asks: a model whose own configuration is not
adaptive is entitled to raise, so the solver never calls ``Adapt`` unbidden.
"""

import os

import numpy as np
import pytest

import manta as MaNTA

from test_cpp_cases import remove_output
from test_field_coupling import BASE
from theta_pinch_balance import PythonPressureBalance


class Keeps(PythonPressureBalance):
    """MEQ's contract for "the mesh did not move": return what you were given."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.adapts = 0

    def Adapt(self, equilibrium, states, points, weights, t):
        self.adapts += 1
        return equilibrium


class Raises(PythonPressureBalance):
    """What meq.manta does when its session has no [adaptivity] table."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.adapts = 0

    def Adapt(self, equilibrium, states, points, weights, t):
        self.adapts += 1
        raise ValueError("the session adapts only under its own [adaptivity]")


def config(stem, adapt):
    return dict(
        BASE,
        FieldCoupling="consistent",
        AdaptEquilibrium=adapt,
        OutputFilename=stem,
    )


def run(stem, model, adapt):
    remove_output(stem)
    runner = MaNTA.Runner("ThetaPinchDiffusion")
    runner.set_equilibrium_model(model)
    runner.configure(config(stem, adapt))
    runner.run()
    return runner


def boundaries():
    return np.linspace(0.0, 1.0, BASE["GridSize"] + 1)


def test_a_python_model_without_adapt_keeps_its_mesh():
    """The default reaches a Python model too: no Adapt, nothing asked of it.

    The run completes under AdaptEquilibrium, which is the whole claim -- a
    model that never heard of AS-4 is not broken by a solver that has.
    """
    model = PythonPressureBalance(boundaries())
    run("adapt_default", model, True)
    assert model.solves > 0


def test_adapt_returning_the_same_object_is_unchanged():
    """Identity is how a Python model says "unchanged".

    Returning the argument must cost exactly what returning nothing costs: no
    extra Solve, and the same answer. Compared against the same run with
    AdaptEquilibrium off, which never calls Adapt at all.
    """
    keeping = Keeps(boundaries())
    run("adapt_identity", keeping, True)

    quiet = PythonPressureBalance(boundaries())
    run("adapt_off", quiet, False)

    assert keeping.adapts > 0, "AdaptEquilibrium did not reach the model"
    assert keeping.solves == quiet.solves


def test_adapt_is_not_called_without_the_key():
    """A model that raises is never asked, because the solver was not told to."""
    model = Raises(boundaries())
    run("adapt_unbidden", model, False)
    assert model.adapts == 0


def test_a_raising_adapt_reaches_the_caller():
    """And when it is told to, the model's own message is what comes out."""
    model = Raises(boundaries())
    with pytest.raises(Exception, match=r"\[adaptivity\]"):
        run("adapt_raises", model, True)


# ---------------------------------------------- the model's own restart file --


class Writes(PythonPressureBalance):
    """A model with state of its own to carry across a restart, as MEQ has.

    ``writes_restart`` is what makes the solver ask: a default WriteRestart
    that writes nothing looks from outside exactly like one that does, and
    getting the equilibrium at the restart state costs a solve.
    """

    writes_restart = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.restarts = []

    def WriteRestart(self, equilibrium, path):
        self.restarts.append(path)
        with open(path, "w") as f:
            f.write("mesh\n")


def test_a_python_model_writes_its_own_restart():
    """The hook MEQ's AS-4 item 4 needs, from the language MEQ writes in.

    Without ``writes_restart`` reaching the C++ spec this never fires, and a
    restart resumes MEQ from its opening mesh with no sign that anything was
    missed.
    """
    model = Writes(boundaries())
    stem = "adapt_py_restart"
    remove_output(stem)
    try:
        run(stem, model, True)
        assert model.restarts == [stem + ".restart.thetapinch.nc"], model.restarts
        assert os.path.exists(stem + ".restart.thetapinch.nc")
    finally:
        for f in (stem + ".restart.thetapinch.nc",):
            if os.path.exists(f):
                os.remove(f)
        remove_output(stem)


def test_a_python_model_without_writes_restart_is_not_asked():
    """The guard: a model with nothing to carry pays no equilibrium solve."""
    model = PythonPressureBalance(boundaries())
    assert model.spec.writesRestart is False
    stem = "adapt_py_no_restart"
    remove_output(stem)
    run(stem, model, True)
    assert not os.path.exists(stem + ".restart.thetapinch.nc")
    remove_output(stem)


# ------------------------------------------------------- discoverability --


def test_the_optional_hooks_are_discoverable():
    """``dir()`` finds Adapt and WriteRestart, as it finds resetForRun.

    Reported by MEQ: nothing on the class said these hooks existed, so a
    Python author had only the docstring to go by and an adapter could not
    ask. They are bound as no-op stubs matching the C++ defaults -- Adapt
    returns None (nothing moved), WriteRestart writes nothing.

    Note for a caller writing such a probe: these are on the *base* class,
    so ``"Adapt" in vars(manta.EquilibriumModel)`` is still False, exactly
    as it is for ``Solve``. ``dir()`` walks the MRO; ``vars()`` does not.
    """
    assert "Adapt" in dir(MaNTA.EquilibriumModel)
    assert "WriteRestart" in dir(MaNTA.EquilibriumModel)
    # ...and the same is true of the hooks that were always there, which is
    # why a vars() probe is the wrong shape for this API.
    assert "resetForRun" in dir(MaNTA.EquilibriumModel)


def test_the_base_hooks_are_no_ops():
    """Calling them on the base says 'nothing moved' and writes nothing."""
    model = PythonPressureBalance(boundaries())
    assert model.Adapt(None, None, None, None, 0.0) is None
    model.WriteRestart(None, "/nonexistent/path/that/is/never/opened.nc")


def test_binding_the_stubs_did_not_break_the_fall_through():
    """The stub must not be mistaken for an override.

    ``py::get_override`` returns nothing when the attribute resolves to a
    cpp_function, so a model that defines no Adapt still reaches the C++
    default rather than the stub. If that ever broke, the solver would call
    a Python no-op at every safe point instead of falling through.
    """
    model = Keeps(boundaries())
    stem = "adapt_fallthrough"
    remove_output(stem)
    run(stem, model, True)
    assert model.adapts > 0          # Keeps defines Adapt: still overridden
    remove_output(stem)

    plain = PythonPressureBalance(boundaries())
    stem = "adapt_fallthrough_plain"
    remove_output(stem)
    run(stem, plain, True)           # defines none: must not raise
    remove_output(stem)


def test_a_spec_that_drops_a_class_level_writes_restart_is_refused():
    """Reported by MEQ, and a defect in what MaNTA shipped.

    ``cls.writes_restart`` was read only when ``spec`` is None, so a model
    that set the attribute *and* passed its own spec -- which is what
    meq.manta.model() does -- dropped it in silence, and the only symptom
    was WriteRestart never being called. The documentation told authors to
    set the attribute, which made it worse.

    An explicit spec stays authoritative, as it is for geometry, label,
    name and response. What is refused is the contradiction: the class
    saying it writes a restart and the spec it passes saying it does not.
    """
    spec = MaNTA.EquilibriumSpec(
        geometry=list(PythonPressureBalance.geometry),
        label=PythonPressureBalance.label,
        name=PythonPressureBalance.name,
    )
    assert spec.writesRestart is False

    class Contradicts(PythonPressureBalance):
        writes_restart = True

        def __init__(self):
            MaNTA.EquilibriumModel.__init__(self, spec)

    with pytest.raises(TypeError, match="writes_restart"):
        Contradicts()


def test_a_spec_that_agrees_is_accepted():
    """MEQ's own fix: the attribute kept and writesRestart=True in the spec."""
    spec = MaNTA.EquilibriumSpec(
        geometry=list(PythonPressureBalance.geometry),
        label=PythonPressureBalance.label,
        name=PythonPressureBalance.name,
        writesRestart=True,
    )

    class Agrees(PythonPressureBalance):
        writes_restart = True

        def __init__(self):
            MaNTA.EquilibriumModel.__init__(self, spec)

    assert Agrees().spec.writesRestart is True

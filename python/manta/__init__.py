"""MaNTA -- Maryland Nonlinear Transport Analyzer.

A physics case is a subclass of :class:`manta.TransportSystem` that declares
what it is as data and implements the flux and the source:

    import manta

    class Diffusion(manta.TransportSystem):
        variables = [manta.Field("n", "density", "m^-3",
                                 lower=manta.Neumann, upper=manta.Dirichlet)]

        def __init__(self, config, grid):
            super().__init__()
            self.kappa = config["kappa"]

        def SigmaFn(self, i, state, x, t):
            return self.kappa * state.q[0]

        def Sources(self, i, state, x, t):
            return 0.0

    manta.registerPhysicsCase("Diffusion", Diffusion)

The case and the driver can live in your own repository; nothing needs to be
inside the MaNTA source tree.

A physics case written in C++ is driven the same way, named rather than
constructed -- :func:`physics_cases` lists what this build carries, and the
case's own configuration table goes in the same dict as the solver's keys:

    runner = manta.Runner("LinearDiffusion")
    runner.configure({
        "Polynomial_degree": 3, "Grid_size": 20,
        "Lower_boundary": 0.0, "Upper_boundary": 1.0,
        "delta_t": 0.05, "OutputFilename": "run",
        "DiffusionProblem": {"Kappa": 2.0},          # the case's own table
    })
    runner.run(1.0)

Use :func:`load_physics_plugin` first for a C++ case built out of tree.
"""

from . import _manta as _core

# Everything the compiled core exposes. Named explicitly rather than by a
# star-import so that `manta.<tab>` is a real list and a typo is an error here
# rather than an AttributeError at run time.
from ._manta import (  # noqa: F401
    AdjointProblem,
    Aux,
    Bound,
    BoundaryCondition,
    BoundaryKind,
    BoundarySide,
    Dirichlet,
    EvaluationCadence,
    EvaluationEntry,
    EvaluationKind,
    EvaluationPlan,
    EvaluationSite,
    GeometryCadence,
    GeometryPlan,
    GeometrySite,
    EquilibriumResponse,
    EquilibriumSpec,
    Field,
    FluxRow,
    GeometryDerivatives,
    GeometrySlot,
    Grid,
    Mixed,
    Neumann,
    Output,
    OutputGroup,
    OutputKind,
    Regrid,
    Runner,
    Scalar,
    SteadyOutcome,
    SystemSpec,
    TomlValue,
    TraceRow,
    getNodes,
    getPhysicsNodes,
    getPhysicsWeights,
    load_physics_plugin,
    numbered_spec,
    physics_cases,
    registerEquilibriumModel,
    registerPhysicsCase,
    run,
)

__all__ = [
    "AdjointProblem",
    "Aux",
    "Bound",
    "BoundaryCondition",
    "BoundaryKind",
    "BoundarySide",
    "Dirichlet",
    "EvaluationCadence",
    "EvaluationEntry",
    "EvaluationKind",
    "EvaluationPlan",
    "EvaluationSite",
    "GeometryCadence",
    "GeometryPlan",
    "GeometrySite",
    "EquilibriumModel",
    "EquilibriumResponse",
    "EquilibriumSpec",
    "Field",
    "FluxRow",
    "GeometryDerivatives",
    "GeometrySlot",
    "Grid",
    "Mixed",
    "Neumann",
    "Output",
    "OutputGroup",
    "OutputKind",
    "Regrid",
    "Runner",
    "Scalar",
    "SteadyOutcome",
    "SteadySolve",
    "SystemSpec",
    "TomlValue",
    "TraceRow",
    "TransportSystem",
    "getNodes",
    "getPhysicsNodes",
    "getPhysicsWeights",
    "load_physics_plugin",
    "numbered_spec",
    "physics_cases",
    "registerEquilibriumModel",
    "registerPhysicsCase",
    "run",
]


class SteadySolve:
    """A steady solve driven in slices, so a driver can look between them.

    Each slice runs at most ``MaxContinuationSteps`` continuation steps and then
    hands back. Resuming carries the state *and* the pseudo-time step the last
    slice reached, so slicing costs no extra continuation steps -- a solve that
    takes sixteen uninterrupted takes sixteen in slices of three.

    Iterating yields ``(outcome, stats)`` per slice and stops of its own accord
    once a slice returns anything but :attr:`SteadyOutcome.OutOfSteps` or
    :attr:`SteadyOutcome.Refined`::

        with manta.SteadySolve(runner) as solve:
            for outcome, stats in solve:
                if stats["residual_norm"] < 1e-6:
                    solve.stop()

    Leaving the block writes the output, the restart file and the adjoint solve,
    then tears the solve down. Leaving it by an exception -- or by calling
    :meth:`abandon` -- tears it down and writes nothing. Either way the SUNDIALS
    objects are freed, which is the reason to use the context manager rather
    than the Runner methods directly: nothing else frees them.

    Parameters
    ----------
    runner:
        A configured :class:`Runner`. Under ``DegreeAdaptation`` each level is
        solved in slices, and the slice that converges a level and raises the
        degree returns :attr:`SteadyOutcome.Refined`, the next slice starting
        the new level from that answer; ``stats["degree"]`` says which level a
        slice was on. The run makes the levels and reaches the answer
        :meth:`Runner.run_ss` does. ``MeshAdaptation`` and the ladders are
        refused.
    estimate:
        Whether each slice estimates the objective on its way out. That costs a
        residual, a Jacobian build and a solve *per slice* and needs
        ``solveAdjoint``, so a driver reading the estimate only at the end
        should pass ``False`` and let :meth:`finish` produce the one that counts.
    """

    def __init__(self, runner, estimate=True):
        self._runner = runner
        self._estimate = estimate
        self._started = False
        self._closed = False
        self._stop = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self._close(write=exc_type is None)
        return False

    def __iter__(self):
        while not self._stop:
            if self._started:
                outcome = self._runner.continue_steady(self._estimate)
            else:
                outcome = self._runner.start_steady(self._estimate)
                self._started = True
            yield outcome, self._runner.steadyStats()
            if outcome not in (SteadyOutcome.OutOfSteps, SteadyOutcome.Refined):
                return

    def stop(self):
        """Stop after the current slice, and still write the result."""
        self._stop = True

    def abandon(self):
        """Stop after the current slice and write nothing."""
        self._stop = True
        self._close(write=False)

    def _close(self, write):
        if self._closed or not self._started:
            self._closed = True
            return
        self._closed = True
        if write:
            self._runner.finish_steady()
        else:
            self._runner.abandon_steady()


class TransportSystem(_core.TransportSystem):
    """Base class for a physics case.

    The compiled core requires a :class:`SystemSpec` at construction -- the
    counts and boundary kinds have to be known before the object exists, which
    is what stops a case being half-described. This layer lets that spec be
    written as class attributes, which is where a reader looks for it:

        class MyCase(manta.TransportSystem):
            variables = [manta.Field("n", lower=manta.Neumann)]
            aux = [manta.Aux("phi")]

            def __init__(self, config, grid):
                super().__init__()

    ``super().__init__()`` with no arguments reads those attributes. Passing a
    spec explicitly still works, for a case whose shape depends on its
    configuration and so cannot be written down at class scope:

        super().__init__(manta.numbered_spec(nVars, nAux=1))
        super().__init__(variables=[...], scalars=[...], aux=[...])

    ``prepareEvaluation(plan)``, optional, is told where the solver will
    evaluate the case -- an :class:`EvaluationPlan` of every point set, batch
    size and cadence -- before the first physics call of any run whose plan is
    new to this instance. A *changed* plan, from a new mesh or degree, reaches a
    case only if it declares ``regrid = manta.Regrid.InPlace``, saying it
    rebuilds in ``prepareEvaluation`` whatever depended on the old plan (or that
    nothing did). Without it the case is evaluated by its first plan only, and
    reusing it elsewhere -- adapting the mesh or degree, or reconfiguring a
    Runner onto another grid -- is refused. ``regrid`` is honoured on both paths
    above; an explicit spec need not repeat it.

    A case that reads a field's geometry through ``state.geom`` declares
    ``readsGeometry = True``, and says where the coupled Jacobian gets its
    derivatives in the geometry with ``geometryDerivatives``:
    ``GeometryDerivatives.Analytic`` (its ``dSigmaFn_dGeometry`` and friends),
    ``Differenced`` (the solver differences the values) or ``None_``, the
    default, which runs a field as a black box. Both are honoured like
    ``regrid``.

    A case whose *boundary data* read the geometry declares
    ``boundaryReadsGeometry = True`` as well, and writes ``BoundaryValue(index,
    side, t, geometry)`` in place of the ``LowerBoundary``/``UpperBoundary``
    pair -- one hook with a side, because arity cannot tell the two apart from
    Python. ``geometry`` is a read-only view of the slots at that face, indexed
    by name or by position, and it is **empty** unless the flag is set and a
    model is attached, so an override checks ``len(geometry)`` before it
    indexes. ``dBoundaryValue_dt`` is the datum's time derivative at fixed
    geometry, and ``dBoundaryValue_dGeometry`` returns one entry per slot --
    the boundary's factor of the coupled Jacobian, needed for the same reason
    ``dSigmaFn_dGeometry`` is. The flag requires ``readsGeometry``, which
    ``SystemSpec.validate`` checks.

    A case may ask the solver to write quantities derived from the state, in a
    group of their own, by declaring them as data::

        outputs = [manta.Output("n", "density", "m^-3"),
                   manta.Output("N", "inventory", "",
                                kind=manta.OutputKind.Total)]

        def ComputeOutputs(self, states, points, t):
            return {"n": states["Variable"][:, 0] / states["Geometry"][:, 0]}

        def ComputeOutputTotals(self, states, points, weights, phi_boundary, t):
            return {"N": float(weights @ states["Variable"][:, 0])}

    A ``Profile`` is a value at each output point, written on ``(t, x)``; a
    ``Total`` is one number a written slice, a time series on ``(t)`` alone.
    Each hook is called once a written slice and returns a dict keyed by output
    name -- exactly the names declared with that kind, so a missing or misspelt
    one is an error naming it rather than a column of zeros. A profile's
    ``states`` is the state at the output points with its geometry rows filled;
    a total's is the nodal state with the run's own quadrature ``weights``,
    which is ``ScalarG``'s shape and ``ScalarG``'s reason -- an integral taken
    with a private rule is not a smooth function of the coefficients.
    ``outputGroup`` renames the group, which defaults to ``"Outputs"``. A case
    declaring none pays nothing: no plan site, no states built at the output
    points, no group in the file.

    A case whose initial condition is a *physical profile* on a geometry it
    does not have yet -- a mirror's ``n``, where MaNTA evolves the content
    ``V' n`` -- declares ``initialStateReadsGeometry = True`` and forms it in
    stages instead of pointwise::

        def InitialProfilesAt(self, points, t0):
            n = self.density(np.asarray(points))      # depends on no geometry
            return {"n": n, "p": self.T * n}

        def InitialState(self, at, points, t0):
            Vprime = np.asarray(at["Geometry"])[:, 0]
            n = self.density(np.asarray(points))
            return {"Variable": (Vprime * n)[:, None]}

    The source solves its initial equilibrium from the profiles in between, so
    neither has to exist before the other. ``at`` carries the geometry at
    ``points`` and nothing else -- its other rows are zero, because none of
    them exists yet -- and the geometry rows are **empty** with no model
    attached, which is deliberate: a case has one initial-condition path
    whatever it is coupled to. ``"Variable"`` is required and ``"Aux"`` is
    required when the case has auxiliary variables, because the alternative is
    a zero initial condition that solves and is wrong; ``"Derivative"`` is
    optional, and leaving it out is how a case asks for ``q0`` from the
    derivative of the interpolated ``u0``. Unlike ``boundaryReadsGeometry``
    this flag does **not** require ``readsGeometry``, and every case still owes
    ``InitialValue`` and ``InitialDerivative`` -- the guess it must give before
    it has a geometry at all.
    """

    # Overridden by subclasses. Empty rather than absent so that a case which
    # declares only variables does not have to spell out the other two.
    variables = ()
    scalars = ()
    aux = ()
    regrid = Regrid.Fixed
    readsGeometry = False
    geometryDerivatives = GeometryDerivatives.None_
    boundaryReadsGeometry = False
    initialStateReadsGeometry = False
    outputs = ()
    outputGroup = "Outputs"

    def __init__(self, spec=None, *, variables=None, scalars=None, aux=None):
        cls = type(self)
        if spec is not None:
            if variables is not None or scalars is not None or aux is not None:
                raise TypeError(
                    "give TransportSystem.__init__ either a spec or the "
                    "variables/scalars/aux lists, not both"
                )
            # A copy rather than an edit, so the caller's spec is left as given.
            # What the class declares fills in only what the spec left at its
            # default.
            regrid = spec.regrid if spec.regrid != Regrid.Fixed else cls.regrid
            reads = spec.readsGeometry or cls.readsGeometry
            boundary_reads = spec.boundaryReadsGeometry or cls.boundaryReadsGeometry
            initial_reads = (
                spec.initialStateReadsGeometry or cls.initialStateReadsGeometry
            )
            outputs_ = list(spec.outputs) or list(cls.outputs)
            group = spec.outputGroup if spec.outputGroup != "Outputs" else cls.outputGroup
            derivs = (
                spec.geometryDerivatives
                if spec.geometryDerivatives != GeometryDerivatives.None_
                else cls.geometryDerivatives
            )
            if (
                regrid != spec.regrid
                or reads != spec.readsGeometry
                or boundary_reads != spec.boundaryReadsGeometry
                or initial_reads != spec.initialStateReadsGeometry
                or derivs != spec.geometryDerivatives
                or len(outputs_) != len(spec.outputs)
                or group != spec.outputGroup
            ):
                spec = SystemSpec(
                    variables=list(spec.variables),
                    scalars=list(spec.scalars),
                    aux=list(spec.aux),
                    regrid=regrid,
                    readsGeometry=reads,
                    geometryDerivatives=derivs,
                    boundaryReadsGeometry=boundary_reads,
                    initialStateReadsGeometry=initial_reads,
                    outputs=outputs_,
                    outputGroup=group,
                )
            super().__init__(spec)
            return

        spec = SystemSpec(
            variables=list(self.variables if variables is None else variables),
            scalars=list(self.scalars if scalars is None else scalars),
            aux=list(self.aux if aux is None else aux),
            regrid=cls.regrid,
            readsGeometry=cls.readsGeometry,
            geometryDerivatives=cls.geometryDerivatives,
            boundaryReadsGeometry=cls.boundaryReadsGeometry,
            initialStateReadsGeometry=cls.initialStateReadsGeometry,
            outputs=list(cls.outputs),
            outputGroup=cls.outputGroup,
        )

        if not spec.variables:
            raise TypeError(
                f"{cls.__name__} declares no variables. Either set a class-level "
                f"`variables = [manta.Field(...)]`, or pass a spec to "
                f"super().__init__() if the shape depends on the configuration."
            )

        super().__init__(spec)


class EquilibriumModel(_core.EquilibriumModel):
    """Base class for a magnetic equilibrium written in Python.

    A black box from the transport's pressure to the geometry -- tier 0 of the
    field coupling (``FieldCoupling = "consistent"``), and tier 1
    (``"reduced"``) with its response, differenced by default. Declare the
    geometry slots as data and implement two methods::

        class Balance(manta.EquilibriumModel):
            geometry = [manta.GeometrySlot("Vprime"), manta.GeometrySlot("B")]
            label = "x"           # the coordinate the slots are a function of
            name = "Balance"      # the netCDF group they are written into

            def Solve(self, states, points, weights, t, warm):
                ...               # any object: the solver only hands it back
            def Geometry(self, equilibrium, points):
                ...               # (len(geometry), len(points)) array

        runner.set_equilibrium_model(Balance())

    ``states`` is the transport state at the basis nodes ``points``, as the
    dict a vectorised case is handed -- ``states["Aux"]`` is ``(nPoints,
    nAux)`` -- and ``weights`` integrates a nodal function over the domain.
    ``warm`` is this model's last answer in the run, or None. Raise if the
    solve fails: the integrator cuts its step, as for a physics hook.

    Optional: ``applyResponse(equilibrium, states, dp, inputPoints, weights,
    t, geometryPoints)`` returning ``dg`` and ``applyResponseTranspose(...,
    dg, ...)`` returning a dict of ``dp`` rows, with ``response =
    manta.EquilibriumResponse.Model``; ``responseStep()``, the relative step of
    the differenced response; ``setTolerances(relative, absolute)``;
    ``resetForRun()``. ``docs/field_coupling.rst`` has the contract.

    A model with a mesh of its own may also define ``Adapt(equilibrium,
    states, points, weights, t)``, returning the equilibrium on its new
    mesh or ``equilibrium`` itself when nothing moved, and
    ``WriteRestart(equilibrium, path)``, which writes the model's own
    state beside MaNTA's restart file. ``Adapt`` is offered only under
    ``AdaptEquilibrium``, and only at a safe point; raise from it if this
    model's own configuration is not adaptive. ``WriteRestart`` is called
    only when the spec says ``writesRestart`` -- handing the model the
    equilibrium at the restart state costs a solve, which a model with
    nothing to carry must not pay. Setting ``writes_restart = True`` on the
    class is enough when you let this class build the spec; a model that
    passes its own must put ``writesRestart=True`` in it, and a class
    attribute contradicting an explicit spec is refused rather than
    dropped.

    A model with state of its own worth looking at -- psi(R, Z) at each slice,
    a flux-surface table, a convergence history -- writes it into its own
    netCDF group, beside the geometry slots MaNTA writes there, by declaring
    ``writes_output = True`` and implementing::

        def initialiseOutput(self, out, equilibrium, t):
            out.add_dimension("R", self.R)          # and its coordinate values
            out.add_variable("psi", ["t", "R"], "poloidal flux", "Wb")
            self.writeOutput(out, equilibrium, t, 0)

        def writeOutput(self, out, equilibrium, t, t_index):
            out.put("psi", self.psi_of(equilibrium), t_index)

        def finaliseOutput(self, out):
            ...                                     # what is known only at the end

    ``out`` is a :class:`OutputGroup`: a writer over that one group, which it
    cannot leave, and which is valid **only inside the call** -- a model that
    keeps it and writes later is refused, naming the group. ``"t"`` and ``"x"``
    as dimensions are the run's own; any other name must have come from
    ``add_dimension``. A name the group already holds -- a geometry slot, a
    field DOF, the group's own ``label`` attribute -- is refused naming both
    sides. ``writes_output`` is declared as data for ``writes_restart``'s
    reason, and a class attribute contradicting an explicit spec is refused
    the same way.

    Two more are optional, and both answer ``None`` -- the base's answer -- to
    say the model has nothing to give::

        def InitialEquilibrium(self, profiles, points, weights, t0):
            ...     # the equilibrium a run starts from, from the case's
                    # physical profiles rather than a state that does not exist

        def ReadRestart(self, path, states, points, weights, t0):
            ...     # what WriteRestart put down, as an equilibrium posed on
                    # the restored state

    ``profiles`` is a dict keyed by the case's own names, empty when the case
    declares none. A null ``InitialEquilibrium`` leaves the case's
    ``InitialState`` with empty geometry rows; a null ``ReadRestart`` leaves
    the first solve cold. Raising from ``ReadRestart`` is **not fatal**: the
    run reports it and starts cold, so a file written by an older version of a
    model costs a solve rather than the run.
    """

    geometry = ()
    label = ""
    name = "Field"
    response = EquilibriumResponse.Differenced
    writes_restart = False
    writes_output = False

    def __init__(self, spec=None):
        if spec is None:
            cls = type(self)
            if not cls.geometry:
                raise TypeError(
                    f"{cls.__name__} declares no geometry slots. Set a class-level "
                    f"`geometry = [manta.GeometrySlot(...)]`, or pass an "
                    f"EquilibriumSpec to super().__init__()."
                )
            spec = EquilibriumSpec(
                geometry=list(cls.geometry),
                label=cls.label,
                name=cls.name,
                response=cls.response,
                writesRestart=cls.writes_restart,
                writesOutput=cls.writes_output,
            )
        elif type(self).writes_output and not spec.writesOutput:
            # The same contradiction as writes_restart below, and silent in the
            # same way: the model's three output hooks are simply never called,
            # and its group holds the geometry slots alone -- which is what a
            # model with nothing of its own to write looks like.
            raise TypeError(
                f"{type(self).__name__} sets writes_output = True, but the "
                f"EquilibriumSpec it passes to super().__init__() has "
                f"writesOutput = False, and the spec is what MaNTA reads. "
                f"initialiseOutput, writeOutput and finaliseOutput would never "
                f"be called. Pass writesOutput=True in the spec, or drop the "
                f"class attribute."
            )
        elif type(self).writes_restart and not spec.writesRestart:
            # Reported by MEQ. An explicit spec is authoritative, as it is for
            # geometry, label, name and response -- but those are visible when
            # dropped (a wrong file name, a missing slot), and this one is not:
            # its only symptom is WriteRestart never being called, on a model
            # that plainly meant it to be. Refuse the contradiction rather than
            # guess which half was meant.
            raise TypeError(
                f"{type(self).__name__} sets writes_restart = True, but the "
                f"EquilibriumSpec it passes to super().__init__() has "
                f"writesRestart = False, and the spec is what MaNTA reads. "
                f"WriteRestart would never be called. Pass "
                f"writesRestart=True in the spec, or drop the class attribute."
            )
        super().__init__(spec)

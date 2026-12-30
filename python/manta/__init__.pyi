"""Type stubs for the `manta` package.

The compiled core's stub, `_manta.pyi`, is generated from the extension by
the `stubs-update` target and must not be edited. This file is the hand-written half: it
covers the Python layer in __init__.py, which stubgen cannot see.

What it buys, beyond editor completion on an otherwise opaque extension: a
subclass that gets a hook's signature wrong is a type error rather than a
RuntimeError on the first Jacobian evaluation, and `State` shows up as
something other than an array -- which matters, because it is a view of solver
memory that dies when the hook returns.

Run it over your own physics case with mypy.ini's settings; `check_untyped_defs`
is the one that matters, because a physics case is ordinary unannotated Python
and mypy skips unannotated defs without it.

One wart: a wrong hook signature is reported twice, once against
`manta.TransportSystem` (this file, and the one to read) and once against
`manta._manta.TransportSystem` (the C++ binding, whose signature carries
out-parameters you never write). The second is noise; the first says what to fix.
"""

from collections.abc import Sequence
from typing import Any

from ._manta import (
    AdjointProblem as AdjointProblem,
    Aux as Aux,
    Bound as Bound,
    BoundaryCondition as BoundaryCondition,
    BoundaryKind as BoundaryKind,
    BoundarySide as BoundarySide,
    EvaluationCadence as EvaluationCadence,
    EvaluationEntry as EvaluationEntry,
    EvaluationKind as EvaluationKind,
    EvaluationPlan as EvaluationPlan,
    EvaluationSite as EvaluationSite,
    EquilibriumResponse as EquilibriumResponse,
    EquilibriumSpec as EquilibriumSpec,
    Field as Field,
    FluxRow as FluxRow,
    GeometryDerivatives as GeometryDerivatives,
    GeometrySlot as GeometrySlot,
    Grid as Grid,
    Mixed as Mixed,
    Output as Output,
    OutputGroup as OutputGroup,
    OutputKind as OutputKind,
    Regrid as Regrid,
    Runner as Runner,
    Scalar as Scalar,
    SteadyOutcome as SteadyOutcome,
    State as State,
    StateField as StateField,
    SystemSpec as SystemSpec,
    TomlValue as TomlValue,
    TraceRow as TraceRow,
    getNodes as getNodes,
    getPhysicsNodes as getPhysicsNodes,
    getPhysicsWeights as getPhysicsWeights,
    load_physics_plugin as load_physics_plugin,
    numbered_spec as numbered_spec,
    physics_cases as physics_cases,
    registerEquilibriumModel as registerEquilibriumModel,
    registerPhysicsCase as registerPhysicsCase,
    run as run,
)
from ._manta import EquilibriumModel as _EquilibriumModel
from ._manta import TransportSystem as _TransportSystem

Dirichlet: BoundaryKind
Neumann: BoundaryKind

__all__: list[str]


class SteadySolve:
    """A steady solve driven in slices; see manta.SteadySolve."""

    def __init__(self, runner: Runner, estimate: bool = ...) -> None: ...
    def __enter__(self) -> SteadySolve: ...
    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool: ...
    def __iter__(self) -> Any: ...
    def stop(self) -> None: ...
    def abandon(self) -> None: ...

class TransportSystem(_TransportSystem):
    """Base class for a physics case.

    A subclass declares what it is with the three class attributes and
    implements the hooks it needs. SigmaFn, Sources, InitialValue and
    InitialDerivative are required; an absent derivative hook means that block is identically zero.
    """

    variables: Sequence[Field]
    scalars: Sequence[Scalar]
    aux: Sequence[Aux]
    regrid: Regrid
    readsGeometry: bool
    geometryDerivatives: GeometryDerivatives
    boundaryReadsGeometry: bool
    initialStateReadsGeometry: bool
    outputs: Sequence[Output]
    outputGroup: str

    def __init__(
        self,
        spec: SystemSpec | None = ...,
        *,
        variables: Sequence[Field] | None = ...,
        scalars: Sequence[Scalar] | None = ...,
        aux: Sequence[Aux] | None = ...,
    ) -> None: ...

    # The hooks a subclass overrides, declared so that a wrong signature in a
    # physics case is caught statically rather than on the first residual
    # evaluation.
    #
    # `state` is a view of solver memory, valid only for the duration of the
    # call -- copy anything you need to keep (np.array(s.u, copy=True)).
    #
    # Every one carries `type: ignore[override]`, and that is not a workaround:
    # what a case implements is genuinely not what the bound base method's
    # signature says, in two ways.
    #
    #   * The derivative hooks take a C++ out-parameter. `dSigmaFn_du` is
    #     `(Index, VectorRef, const State &, Position, Time)` in C++, and the
    #     binding shows that; a Python case writes `(i, state, x, t)` and
    #     *returns* the vector, which the trampoline copies into the out
    #     parameter.
    #
    #   * pybind11 widens numerics, so the base takes
    #     `SupportsInt | SupportsIndex` where a case writes `int`. Narrowing a
    #     parameter in an override is a Liskov violation, and mypy is right to
    #     say so -- but `int` is what an author should read here.
    #
    # These declarations are what a *user's* subclass is checked against, which
    # is the point. warn_unused_ignores is on, so if the asymmetry ever goes
    # away mypy will say the ignore is no longer needed.
    def SigmaFn(self, i: int, state: State, x: float, t: float) -> float: ...  # type: ignore[override]
    def Sources(self, i: int, state: State, x: float, t: float) -> float: ...  # type: ignore[override]
    def dSigmaFn_du(self, i: int, state: State, x: float, t: float) -> Any: ...  # type: ignore[override]
    def dSigmaFn_dq(self, i: int, state: State, x: float, t: float) -> Any: ...  # type: ignore[override]
    def dSources_du(self, i: int, state: State, x: float, t: float) -> Any: ...  # type: ignore[override]
    def dSources_dq(self, i: int, state: State, x: float, t: float) -> Any: ...  # type: ignore[override]
    def dSources_dsigma(self, i: int, state: State, x: float, t: float) -> Any: ...  # type: ignore[override]

    # d(Sources)/d(state.udot), asked for only of a variable whose Field sets
    # source_reads_time_derivatives. Optional in the same sense as the five
    # above -- an absent hook is a zero block -- but with a sharper consequence:
    # a source that reads udot and does not report this is a wrong Jacobian, not
    # an absent coupling, and the solver says so at startup rather than leaving
    # it to the iteration counts.
    def dSources_dudot(self, i: int, state: State, x: float, t: float) -> Any: ...  # type: ignore[override]

    # Derivatives with respect to a field model's geometry slots (state.geom).
    # Optional, like the five above: an absent hook is an identically zero
    # coupling block, which is the correct answer for a case that does not
    # read geometry at all.
    def dSigmaFn_dGeometry(self, i: int, state: State, x: float, t: float) -> Any: ...  # type: ignore[override]
    def dSources_dGeometry(self, i: int, state: State, x: float, t: float) -> Any: ...  # type: ignore[override]

    # The batched forms: one hook over every point at once, standing in for the
    # pointwise ones it covers (docs/python.rst has the table). `states` is the
    # GlobalState dict of (nPoints, n) arrays and `x` the points. The value hooks
    # return one value per point, the derivative hooks a GlobalState dict where
    # the bound base takes an out-parameter -- hence the ignores, for the reasons
    # above.
    def SigmaFn_v(self, i: int, states: Any, x: Any, t: float) -> Any: ...  # type: ignore[override]
    def Sources_v(self, i: int, states: Any, x: Any, t: float) -> Any: ...  # type: ignore[override]
    def AuxG_v(self, i: int, states: Any, x: Any, t: float) -> Any: ...  # type: ignore[override]
    def dSigma(self, i: int, states: Any, x: Any, t: float) -> Any: ...  # type: ignore[override]
    def dSources(self, i: int, states: Any, x: Any, t: float) -> Any: ...  # type: ignore[override]
    def AuxGPrime_v(self, i: int, states: Any, x: Any, t: float) -> Any: ...  # type: ignore[override]
    def aFn(self, i: int, x: float) -> float: ...  # type: ignore[override]
    def LowerBoundary(self, i: int, t: float) -> float: ...  # type: ignore[override]
    def UpperBoundary(self, i: int, t: float) -> float: ...  # type: ignore[override]
    def dLowerBoundary_dt(self, i: int, t: float) -> float: ...  # type: ignore[override]
    def dUpperBoundary_dt(self, i: int, t: float) -> float: ...  # type: ignore[override]
    # The same datum handed the geometry at its own face, for a case that
    # declares boundaryReadsGeometry. One hook with a side rather than a
    # Lower/Upper pair; `geometry` is a read-only StateField of the slots
    # there, and is empty for a case that did not declare the flag.
    # dBoundaryValue_dGeometry returns one entry per slot where the bound base
    # takes an out-parameter -- hence the ignore, as above.
    def BoundaryValue(  # type: ignore[override]
        self, i: int, side: BoundarySide, t: float, geometry: StateField
    ) -> float: ...
    def dBoundaryValue_dt(  # type: ignore[override]
        self, i: int, side: BoundarySide, t: float, geometry: StateField
    ) -> float: ...
    def dBoundaryValue_dGeometry(  # type: ignore[override]
        self, i: int, side: BoundarySide, t: float, geometry: StateField
    ) -> Any: ...
    # A general end's hook rows: the rows as one array of nVars, and their
    # derivatives as a dict of "lambda", "q", "sigma" and "aux" blocks.
    def BoundaryRows(self, side: BoundarySide, face: State, t: float) -> Any: ...  # type: ignore[override]
    def dBoundaryRows(self, side: BoundarySide, face: State, t: float) -> Any: ...  # type: ignore[override]
    def dBoundaryRows_dt(self, side: BoundarySide, face: State, t: float) -> Any: ...  # type: ignore[override]
    def InitialValue(self, i: int, x: float) -> float: ...  # type: ignore[override]
    def InitialDerivative(self, i: int, x: float) -> float: ...  # type: ignore[override]

    # Auxiliary variables. AuxGPrime fills its out-parameter rather than
    # returning: `out` is a view that arrives zeroed.
    def InitialAuxValue(self, i: int, x: float) -> float: ...  # type: ignore[override]
    def AuxG(self, i: int, state: State, x: float, t: float) -> float: ...  # type: ignore[override]
    def AuxGPrime(self, i: int, out: State, state: State, x: float, t: float) -> None: ...  # type: ignore[override]
    def dSources_dPhi(self, i: int, state: State, x: float, t: float) -> Any: ...  # type: ignore[override]
    def dSigma_dPhi(self, i: int, state: State, x: float, t: float) -> Any: ...  # type: ignore[override]
    def dAuxG_dGeometry(self, i: int, state: State, x: float, t: float) -> Any: ...  # type: ignore[override]
    # Explicit time dependence: d/dt with every other argument held fixed. Zero
    # when absent.
    def dSigmaFn_dt(self, i: int, state: State, x: float, t: float) -> float: ...  # type: ignore[override]
    def dSources_dt(self, i: int, state: State, x: float, t: float) -> float: ...  # type: ignore[override]
    def dAuxG_dt(self, i: int, state: State, x: float, t: float) -> float: ...  # type: ignore[override]

    # Global scalars. These take the solution sampled on the element nodes, as
    # dicts of (nPoints, nVars) arrays, plus the quadrature data.
    def InitialScalarValue(self, s: int) -> float: ...  # type: ignore[override]
    def InitialScalarDerivative(self, s: int, states: Any, states_dot: Any, weights: Any) -> float: ...
    def ScalarG(self, s: int, states: Any, states_dot: Any, abscissae: Any, weights: Any, phi_boundary: Any, t: float) -> float: ...  # type: ignore[override]
    def ScalarGPrime(self, states: Any, states_dot: Any, abscissae: Any, weights: Any, phi_boundary: Any, t: float) -> tuple[list[Any], list[Any]]: ...
    def dSources_dScalars(self, s: int, state: State, x: float, t: float) -> Any: ...  # type: ignore[override]

    # The declared outputs, for a case whose `outputs` is not empty. Both
    # return a dict keyed by output name -- exactly the declared names of that
    # kind -- where the bound base fills a matrix or a vector; hence the
    # ignores, as above. `states` is the GlobalState dict with its "Geometry"
    # rows filled.
    def ComputeOutputs(self, states: Any, points: Any, t: float) -> dict[str, Any]: ...  # type: ignore[override]
    def ComputeOutputTotals(  # type: ignore[override]
        self, states: Any, points: Any, weights: Any, phi_boundary: Any, t: float
    ) -> dict[str, float]: ...

    # The three-stage initial condition, for a case that declares
    # initialStateReadsGeometry. Both return a dict where the bound base fills
    # an out-parameter; hence the ignores. `at` is the GlobalState dict whose
    # "Geometry" rows are filled and whose others are zero.
    def InitialProfilesAt(self, points: Any, t0: float) -> dict[str, Any]: ...  # type: ignore[override]
    def InitialState(self, at: Any, points: Any, t0: float) -> dict[str, Any]: ...  # type: ignore[override]
    def InitialScalarValueFromState(  # type: ignore[override]
        self, s: int, at: Any, points: Any, weights: Any, t0: float
    ) -> float: ...

    # Where the solver will evaluate the case, before the first physics call of
    # a run whose plan is new to this instance. Optional. It matches the bound
    # base exactly, so it carries no ignore.
    def prepareEvaluation(self, plan: EvaluationPlan) -> None: ...


class EquilibriumModel(_EquilibriumModel):
    """Base class for a magnetic equilibrium written in Python: tiers 0 and 1.

    Declares its geometry slots, label, output group and response as class
    attributes; Solve and Geometry are required, the rest optional.
    `states` is the GlobalState dict of (nPoints, nVars) arrays.
    """

    geometry: Sequence[GeometrySlot]
    label: str
    name: str
    response: EquilibriumResponse
    writes_restart: bool
    writes_output: bool

    def __init__(self, spec: EquilibriumSpec | None = ...) -> None: ...
    def Solve(self, states: Any, points: Any, weights: Any, t: float, warm: Any) -> Any: ...
    def Geometry(self, equilibrium: Any, points: Any) -> Any: ...
    # The model's own output group, for a model whose spec says writesOutput.
    # `out` is valid only inside the call.
    def initialiseOutput(self, out: OutputGroup, equilibrium: Any, t: float) -> None: ...  # type: ignore[override]
    def writeOutput(self, out: OutputGroup, equilibrium: Any, t: float, t_index: int) -> None: ...  # type: ignore[override]
    def finaliseOutput(self, out: OutputGroup) -> None: ...
    # The equilibrium a run starts from, and the one a restart resumes with.
    # Both return None to say the model has nothing to give.
    def InitialEquilibrium(self, profiles: dict[str, Any], points: Any, weights: Any, t0: float) -> Any: ...  # type: ignore[override]
    def ReadRestart(self, path: str, states: Any, points: Any, weights: Any, t0: float) -> Any: ...  # type: ignore[override]
    def applyResponse(self, equilibrium: Any, states: Any, dp: Any, inputPoints: Any, weights: Any, t: float, geometryPoints: Any) -> Any: ...
    def applyResponseTranspose(self, equilibrium: Any, states: Any, dg: Any, inputPoints: Any, weights: Any, t: float, geometryPoints: Any) -> Any: ...

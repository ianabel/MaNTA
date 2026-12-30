"""
Compiled core of the MaNTA Python package; import `manta` instead.
"""
from __future__ import annotations
import collections.abc
import enum
import numpy
import numpy.typing
import typing
__all__: list[str] = ['AdjointProblem', 'Aux', 'Bound', 'BoundaryCondition', 'BoundaryKind', 'BoundarySide', 'Dirichlet', 'EquilibriumModel', 'EquilibriumResponse', 'EquilibriumSpec', 'EvaluationCadence', 'EvaluationEntry', 'EvaluationKind', 'EvaluationPlan', 'EvaluationSite', 'Field', 'FluxRow', 'GeometryCadence', 'GeometryDerivatives', 'GeometryPlan', 'GeometrySite', 'GeometrySlot', 'Grid', 'Mixed', 'Neumann', 'Output', 'OutputGroup', 'OutputKind', 'Regrid', 'Runner', 'Scalar', 'State', 'StateField', 'SteadyOutcome', 'SystemSpec', 'TomlValue', 'TraceRow', 'TransportSystem', 'getNodes', 'getPhysicsNodes', 'getPhysicsWeights', 'load_physics_plugin', 'numbered_spec', 'physics_cases', 'registerEquilibriumModel', 'registerPhysicsCase', 'run']
class AdjointProblem:
    spatialParameters: bool
    def __init__(self) -> None:
        ...
    def computeLowerBoundarySensitivity(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.SupportsInt | typing.SupportsIndex) -> bool:
        ...
    def computeUpperBoundarySensitivity(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.SupportsInt | typing.SupportsIndex) -> bool:
        ...
    def dAux_dp(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.SupportsInt | typing.SupportsIndex, arg2: typing.SupportsFloat | typing.SupportsIndex, arg3: State, arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dBoundaryRows_dp(self, arg0: BoundarySide, arg1: State, arg2: typing.SupportsFloat | typing.SupportsIndex) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        """
        d(row)/dp for a general end's hook rows: nVars x np. A linear row needs no override; its parameter is the datum.
        """
    def dScalarG_dp(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: dict[typing.Sequence[float]], arg2: dict[typing.Sequence[float]], arg3: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], arg4: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"], arg5: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, n]"], arg6: typing.SupportsFloat | typing.SupportsIndex) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        ...
    def dg(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: dict[typing.Sequence[float]], arg2: dict[typing.Sequence[float]], arg3: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    def dgFn_dphi(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], arg2: State, arg3: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dgFndp(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: dict[typing.Sequence[float]], arg2: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        ...
    def gFn(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: dict[typing.Sequence[float]], arg2: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def getName(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> str:
        ...
    @property
    def ng(self) -> int:
        ...
    @ng.setter
    def ng(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def np(self) -> int:
        ...
    @np.setter
    def np(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def np_boundary(self) -> int:
        ...
    @np_boundary.setter
    def np_boundary(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class Aux:
    description: str
    name: str
    units: str
    def __init__(self, name: str, description: str = '', units: str = '', max_newton_step: typing.SupportsFloat | typing.SupportsIndex | None = None) -> None:
        ...
    @property
    def max_newton_step(self) -> float | None:
        """
        The largest change one Newton correction may make to the value at any node, in its own units; a larger component is clipped to it. None, the default, limits nothing.
        """
    @max_newton_step.setter
    def max_newton_step(self, arg0: typing.SupportsFloat | typing.SupportsIndex | None) -> None:
        ...
class Bound:
    """
    Members:
    
      Uncontrolled
    
      Positive
    
      NonNegative
    """
    NonNegative: typing.ClassVar[Bound]  # value = <Bound.NonNegative: 2>
    Positive: typing.ClassVar[Bound]  # value = <Bound.Positive: 1>
    Uncontrolled: typing.ClassVar[Bound]  # value = <Bound.Uncontrolled: 0>
    __members__: typing.ClassVar[dict[str, Bound]]  # value = {'Uncontrolled': <Bound.Uncontrolled: 0>, 'Positive': <Bound.Positive: 1>, 'NonNegative': <Bound.NonNegative: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class BoundaryCondition:
    __hash__: typing.ClassVar[None] = None
    def __eq__(self, arg0: BoundaryKind) -> bool:
        ...
    def __init__(self, kind: BoundaryKind) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def a(self) -> float:
        ...
    @property
    def b(self) -> float:
        ...
    @property
    def d(self) -> float:
        ...
    @property
    def kind(self) -> BoundaryKind:
        ...
    @property
    def rowA(self) -> list[float]:
        ...
    @property
    def rowB(self) -> list[float]:
        ...
    @property
    def rowD(self) -> list[float]:
        ...
class BoundaryKind:
    """
    Members:
    
      Dirichlet
    
      Neumann
    
      Mixed
    
      TraceRow
    
      FluxRow
    """
    Dirichlet: typing.ClassVar[BoundaryKind]  # value = <BoundaryKind.Dirichlet: 0>
    FluxRow: typing.ClassVar[BoundaryKind]  # value = <BoundaryKind.FluxRow: 4>
    Mixed: typing.ClassVar[BoundaryKind]  # value = <BoundaryKind.Mixed: 2>
    Neumann: typing.ClassVar[BoundaryKind]  # value = <BoundaryKind.Neumann: 1>
    TraceRow: typing.ClassVar[BoundaryKind]  # value = <BoundaryKind.TraceRow: 3>
    __members__: typing.ClassVar[dict[str, BoundaryKind]]  # value = {'Dirichlet': <BoundaryKind.Dirichlet: 0>, 'Neumann': <BoundaryKind.Neumann: 1>, 'Mixed': <BoundaryKind.Mixed: 2>, 'TraceRow': <BoundaryKind.TraceRow: 3>, 'FluxRow': <BoundaryKind.FluxRow: 4>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class BoundarySide:
    """
    Members:
    
      Lower
    
      Upper
    """
    Lower: typing.ClassVar[BoundarySide]  # value = <BoundarySide.Lower: 0>
    Upper: typing.ClassVar[BoundarySide]  # value = <BoundarySide.Upper: 1>
    __members__: typing.ClassVar[dict[str, BoundarySide]]  # value = {'Lower': <BoundarySide.Lower: 0>, 'Upper': <BoundarySide.Upper: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class EquilibriumModel:
    def Adapt(self, equilibrium: typing.Any, states: typing.Any, points: typing.Any, weights: typing.Any, t: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Offered a safe point to move the model's own mesh at, under AdaptEquilibrium. Return the equilibrium on the new mesh, or the one you were handed (or None) to say nothing moved. Raise if this model's own configuration is not adaptive. The base says nothing moved.
        """
    def InitialEquilibrium(self, profiles: typing.Any, points: typing.Any, weights: typing.Any, t0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        The equilibrium at the start of a run, solved from the case's physical profiles rather than from a transport state that does not exist yet. `profiles` is {name: one value per point} at the basis nodes, empty when the case declares none. Return None -- the base's answer -- to say this model has no initial equilibrium, and the case's InitialState then sees empty geometry rows. A non-null return becomes the warm start of the run's first Solve and never satisfies a cache lookup: it is not the equilibrium of the state that is then formed. It must be a function of its arguments and not of the model's history, or a reused solver stops matching a fresh one bit for bit.
        """
    def OutputGeometry(self, equilibrium: typing.Any, points: typing.Any, slots: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        """
        The geometry the output file is written from: rows `slots`, in that order, at each of `points`, as a (len(slots), len(points)) array. Asked once a written state, at the plan's AtOutput points, which no residual visits -- so a model that keeps a snapshot can serve them without solving again. The base calls Geometry and selects the rows.
        """
    def ReadRestart(self, path: str, states: typing.Any, points: typing.Any, weights: typing.Any, t0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        The model's own state, read back from where WriteRestart put it, as an equilibrium posed on the restored transport state `states` at this run's basis nodes `points`. Return None -- the base's answer -- and the first Solve is cold. Raising is not fatal: the run reports it and starts cold.
        """
    def WriteRestart(self, equilibrium: typing.Any, path: str) -> None:
        """
        Write the model's own state beside MaNTA's restart file, at the given path. Called only when the spec sets writesRestart, since handing the model the equilibrium at the restart state can cost a solve. The base writes nothing.
        """
    def __init__(self, spec: EquilibriumSpec) -> None:
        ...
    def finaliseOutput(self, out: typing.Any) -> None:
        """
        Run once, after the last slice and before the file is closed, for anything known only at the end. The base writes nothing.
        """
    def initialiseOutput(self, out: typing.Any, equilibrium: typing.Any, t: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Declare the dimensions and variables of whatever the model wants in its own group beside the geometry slots -- psi(R, Z) at each slice, a flux-surface table, a convergence history -- and write the t0 slice. `out` is valid only inside the call. The base writes nothing.
        """
    def prepareGeometry(self, plan: GeometryPlan) -> None:
        """
        Told every point this run will ask for geometry at, before it asks at any of them: plan.pointsAt(manta.GeometryCadence.EverySolve) for the points wanted on every Solve, and AtOutput for the output grid. Set up whatever you serve them from here; MaNTA never asks anywhere else, so you may refuse any point the plan does not cover. The base does nothing.
        """
    def resetForRun(self) -> None:
        ...
    def responseStep(self) -> float:
        ...
    def setTolerances(self, relative: typing.SupportsFloat | typing.SupportsIndex, absolute: typing.SupportsFloat | typing.SupportsIndex) -> bool:
        ...
    def writeOutput(self, out: typing.Any, equilibrium: typing.Any, t: typing.SupportsFloat | typing.SupportsIndex, t_index: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Write slice `t_index` of what initialiseOutput declared. The base writes nothing.
        """
    @property
    def nGeometry(self) -> int:
        ...
    @property
    def spec(self) -> EquilibriumSpec:
        ...
class EquilibriumResponse(enum.Enum):
    """
    Where an equilibrium model's response dg = G'(p) dp comes from: Differenced, a forward difference of Solve (the default); Model, the model's own applyResponse and applyResponseTranspose.
    """
    Differenced: typing.ClassVar[EquilibriumResponse]  # value = <EquilibriumResponse.Differenced: 0>
    Model: typing.ClassVar[EquilibriumResponse]  # value = <EquilibriumResponse.Model: 1>
class EquilibriumSpec:
    def __init__(self, geometry: collections.abc.Sequence[GeometrySlot], label: str, name: str = 'Field', response: EquilibriumResponse = ..., writesRestart: bool = False, writesOutput: bool = False) -> None:
        ...
    @property
    def geometry(self) -> list[GeometrySlot]:
        ...
    @property
    def label(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def response(self) -> EquilibriumResponse:
        ...
    @property
    def writesOutput(self) -> bool:
        ...
    @property
    def writesRestart(self) -> bool:
        ...
class EvaluationCadence:
    """
    Members:
    
      PerResidual
    
      PerJacobianBuild
    
      PerContinuationStep
    
      PerAdjointSolve
    
      OncePerRun
    
      OncePerSolver
    
      PerObjectiveEstimate
    
      PerSteadySolve
    
      PerOutput
    """
    OncePerRun: typing.ClassVar[EvaluationCadence]  # value = <EvaluationCadence.OncePerRun: 4>
    OncePerSolver: typing.ClassVar[EvaluationCadence]  # value = <EvaluationCadence.OncePerSolver: 5>
    PerAdjointSolve: typing.ClassVar[EvaluationCadence]  # value = <EvaluationCadence.PerAdjointSolve: 3>
    PerContinuationStep: typing.ClassVar[EvaluationCadence]  # value = <EvaluationCadence.PerContinuationStep: 2>
    PerJacobianBuild: typing.ClassVar[EvaluationCadence]  # value = <EvaluationCadence.PerJacobianBuild: 1>
    PerObjectiveEstimate: typing.ClassVar[EvaluationCadence]  # value = <EvaluationCadence.PerObjectiveEstimate: 6>
    PerOutput: typing.ClassVar[EvaluationCadence]  # value = <EvaluationCadence.PerOutput: 8>
    PerResidual: typing.ClassVar[EvaluationCadence]  # value = <EvaluationCadence.PerResidual: 0>
    PerSteadySolve: typing.ClassVar[EvaluationCadence]  # value = <EvaluationCadence.PerSteadySolve: 7>
    __members__: typing.ClassVar[dict[str, EvaluationCadence]]  # value = {'PerResidual': <EvaluationCadence.PerResidual: 0>, 'PerJacobianBuild': <EvaluationCadence.PerJacobianBuild: 1>, 'PerContinuationStep': <EvaluationCadence.PerContinuationStep: 2>, 'PerAdjointSolve': <EvaluationCadence.PerAdjointSolve: 3>, 'OncePerRun': <EvaluationCadence.OncePerRun: 4>, 'OncePerSolver': <EvaluationCadence.OncePerSolver: 5>, 'PerObjectiveEstimate': <EvaluationCadence.PerObjectiveEstimate: 6>, 'PerSteadySolve': <EvaluationCadence.PerSteadySolve: 7>, 'PerOutput': <EvaluationCadence.PerOutput: 8>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class EvaluationEntry:
    """
    Members:
    
      ComputePhysics
    
      ComputePhysicsDerivatives
    
      ComputeSourceTimeDerivatives
    
      ScalarG
    
      ScalarGPrime
    
      InitialScalarDerivative
    
      Pointwise
    
      BoundaryRows
    
      ComputeOutputs
    
      ComputeOutputTotals
    
      InitialState
    """
    BoundaryRows: typing.ClassVar[EvaluationEntry]  # value = <EvaluationEntry.BoundaryRows: 7>
    ComputeOutputTotals: typing.ClassVar[EvaluationEntry]  # value = <EvaluationEntry.ComputeOutputTotals: 9>
    ComputeOutputs: typing.ClassVar[EvaluationEntry]  # value = <EvaluationEntry.ComputeOutputs: 8>
    ComputePhysics: typing.ClassVar[EvaluationEntry]  # value = <EvaluationEntry.ComputePhysics: 0>
    ComputePhysicsDerivatives: typing.ClassVar[EvaluationEntry]  # value = <EvaluationEntry.ComputePhysicsDerivatives: 1>
    ComputeSourceTimeDerivatives: typing.ClassVar[EvaluationEntry]  # value = <EvaluationEntry.ComputeSourceTimeDerivatives: 2>
    InitialScalarDerivative: typing.ClassVar[EvaluationEntry]  # value = <EvaluationEntry.InitialScalarDerivative: 5>
    InitialState: typing.ClassVar[EvaluationEntry]  # value = <EvaluationEntry.InitialState: 10>
    Pointwise: typing.ClassVar[EvaluationEntry]  # value = <EvaluationEntry.Pointwise: 6>
    ScalarG: typing.ClassVar[EvaluationEntry]  # value = <EvaluationEntry.ScalarG: 3>
    ScalarGPrime: typing.ClassVar[EvaluationEntry]  # value = <EvaluationEntry.ScalarGPrime: 4>
    __members__: typing.ClassVar[dict[str, EvaluationEntry]]  # value = {'ComputePhysics': <EvaluationEntry.ComputePhysics: 0>, 'ComputePhysicsDerivatives': <EvaluationEntry.ComputePhysicsDerivatives: 1>, 'ComputeSourceTimeDerivatives': <EvaluationEntry.ComputeSourceTimeDerivatives: 2>, 'ScalarG': <EvaluationEntry.ScalarG: 3>, 'ScalarGPrime': <EvaluationEntry.ScalarGPrime: 4>, 'InitialScalarDerivative': <EvaluationEntry.InitialScalarDerivative: 5>, 'Pointwise': <EvaluationEntry.Pointwise: 6>, 'BoundaryRows': <EvaluationEntry.BoundaryRows: 7>, 'ComputeOutputs': <EvaluationEntry.ComputeOutputs: 8>, 'ComputeOutputTotals': <EvaluationEntry.ComputeOutputTotals: 9>, 'InitialState': <EvaluationEntry.InitialState: 10>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class EvaluationKind:
    """
    Members:
    
      Residual
    
      Jacobian
    
      InitialCondition
    
      TauFaces
    
      TauNodes
    
      ScalarConstraint
    
      ScalarJacobian
    
      ScalarCoupling
    
      FieldCoupling
    
      Adjoint
    
      InitialProjection
    
      MassMatrix
    
      DiscretisationEstimate
    
      BoundaryRows
    
      FluxBalance
    
      Output
    
      OutputTotals
    
      InitialState
    """
    Adjoint: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.Adjoint: 9>
    BoundaryRows: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.BoundaryRows: 13>
    DiscretisationEstimate: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.DiscretisationEstimate: 12>
    FieldCoupling: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.FieldCoupling: 8>
    FluxBalance: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.FluxBalance: 14>
    InitialCondition: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.InitialCondition: 2>
    InitialProjection: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.InitialProjection: 10>
    InitialState: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.InitialState: 17>
    Jacobian: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.Jacobian: 1>
    MassMatrix: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.MassMatrix: 11>
    Output: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.Output: 15>
    OutputTotals: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.OutputTotals: 16>
    Residual: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.Residual: 0>
    ScalarConstraint: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.ScalarConstraint: 5>
    ScalarCoupling: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.ScalarCoupling: 7>
    ScalarJacobian: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.ScalarJacobian: 6>
    TauFaces: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.TauFaces: 3>
    TauNodes: typing.ClassVar[EvaluationKind]  # value = <EvaluationKind.TauNodes: 4>
    __members__: typing.ClassVar[dict[str, EvaluationKind]]  # value = {'Residual': <EvaluationKind.Residual: 0>, 'Jacobian': <EvaluationKind.Jacobian: 1>, 'InitialCondition': <EvaluationKind.InitialCondition: 2>, 'TauFaces': <EvaluationKind.TauFaces: 3>, 'TauNodes': <EvaluationKind.TauNodes: 4>, 'ScalarConstraint': <EvaluationKind.ScalarConstraint: 5>, 'ScalarJacobian': <EvaluationKind.ScalarJacobian: 6>, 'ScalarCoupling': <EvaluationKind.ScalarCoupling: 7>, 'FieldCoupling': <EvaluationKind.FieldCoupling: 8>, 'Adjoint': <EvaluationKind.Adjoint: 9>, 'InitialProjection': <EvaluationKind.InitialProjection: 10>, 'MassMatrix': <EvaluationKind.MassMatrix: 11>, 'DiscretisationEstimate': <EvaluationKind.DiscretisationEstimate: 12>, 'BoundaryRows': <EvaluationKind.BoundaryRows: 13>, 'FluxBalance': <EvaluationKind.FluxBalance: 14>, 'Output': <EvaluationKind.Output: 15>, 'OutputTotals': <EvaluationKind.OutputTotals: 16>, 'InitialState': <EvaluationKind.InitialState: 17>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class EvaluationPlan:
    def announces(self, entry: EvaluationEntry, points: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> bool:
        """
        Whether a call through `entry` at `points` is one this plan announced. A case may assert it in its own hooks: an unannounced call is a solver bug.
        """
    def batchSizes(self, entry: EvaluationEntry) -> list[int]:
        ...
    def has(self, kind: EvaluationKind) -> bool:
        ...
    def points(self, kind: EvaluationKind) -> numpy.typing.NDArray[numpy.float64]:
        ...
    def sitesOf(self, kind: EvaluationKind) -> list[EvaluationSite]:
        ...
    @property
    def grid(self) -> Grid:
        ...
    @property
    def k(self) -> int:
        ...
    @property
    def sites(self) -> list[EvaluationSite]:
        ...
    @property
    def steady(self) -> bool:
        ...
    @property
    def superconvergent(self) -> bool:
        ...
class EvaluationSite:
    def __repr__(self) -> str:
        ...
    def batchSize(self) -> int:
        ...
    def isBatched(self) -> bool:
        ...
    @property
    def cadence(self) -> EvaluationCadence:
        ...
    @property
    def calls(self) -> int:
        ...
    @property
    def entry(self) -> EvaluationEntry:
        ...
    @property
    def kind(self) -> EvaluationKind:
        ...
    @property
    def points(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def pointsPerCell(self) -> int:
        ...
class Field:
    description: str
    lower: BoundaryCondition
    name: str
    units: str
    upper: BoundaryCondition
    def __init__(self, name: str, description: str = '', units: str = '', lower: BoundaryCondition = ..., upper: BoundaryCondition = ..., source_reads_time_derivatives: bool = False, bound: Bound = ..., bound_epsilon: typing.SupportsFloat | typing.SupportsIndex | None = None, max_newton_step: typing.SupportsFloat | typing.SupportsIndex | None = None) -> None:
        ...
    @property
    def bound(self) -> Bound:
        """
        Positive keeps u > bound_epsilon; NonNegative keeps u >= -bound_epsilon and hands the physics max(u, 0). Uncontrolled, the default, never looks.
        """
    @bound.setter
    def bound(self, arg0: Bound) -> None:
        ...
    @property
    def bound_epsilon(self) -> float | None:
        """
        The bound's margin. None takes the default: 0 for Positive, the variable's absolute tolerance for NonNegative.
        """
    @bound_epsilon.setter
    def bound_epsilon(self, arg0: typing.SupportsFloat | typing.SupportsIndex | None) -> None:
        ...
    @property
    def max_newton_step(self) -> float | None:
        """
        The largest change one Newton correction may make to the value at any node, in its own units; a larger component is clipped to it. None, the default, limits nothing.
        """
    @max_newton_step.setter
    def max_newton_step(self, arg0: typing.SupportsFloat | typing.SupportsIndex | None) -> None:
        ...
    @property
    def source_reads_time_derivatives(self) -> bool:
        """
        Set when this variable's Sources reads state.udot. It is what makes udot be filled and dSources_dudot be asked for.
        """
    @source_reads_time_derivatives.setter
    def source_reads_time_derivatives(self, arg0: bool) -> None:
        ...
class GeometryCadence:
    """
    Members:
    
      EverySolve
    
      AtOutput
    
      OncePerRun
    """
    AtOutput: typing.ClassVar[GeometryCadence]  # value = <GeometryCadence.AtOutput: 1>
    EverySolve: typing.ClassVar[GeometryCadence]  # value = <GeometryCadence.EverySolve: 0>
    OncePerRun: typing.ClassVar[GeometryCadence]  # value = <GeometryCadence.OncePerRun: 2>
    __members__: typing.ClassVar[dict[str, GeometryCadence]]  # value = {'EverySolve': <GeometryCadence.EverySolve: 0>, 'AtOutput': <GeometryCadence.AtOutput: 1>, 'OncePerRun': <GeometryCadence.OncePerRun: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class GeometryDerivatives:
    """
    Members:
    
      None_
    
      Analytic
    
      Differenced
    """
    Analytic: typing.ClassVar[GeometryDerivatives]  # value = <GeometryDerivatives.Analytic: 1>
    Differenced: typing.ClassVar[GeometryDerivatives]  # value = <GeometryDerivatives.Differenced: 2>
    None_: typing.ClassVar[GeometryDerivatives]  # value = <GeometryDerivatives.None_: 0>
    __members__: typing.ClassVar[dict[str, GeometryDerivatives]]  # value = {'None_': <GeometryDerivatives.None_: 0>, 'Analytic': <GeometryDerivatives.Analytic: 1>, 'Differenced': <GeometryDerivatives.Differenced: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class GeometryPlan:
    def asksForGeometry(self) -> bool:
        ...
    def covers(self, x: typing.SupportsFloat | typing.SupportsIndex, cadence: GeometryCadence) -> bool:
        """
        Whether this point was announced at this cadence. MaNTA undertakes never to ask for geometry anywhere else, so a model may refuse any point for which this is False.
        """
    def pointsAt(self, cadence: GeometryCadence) -> numpy.typing.NDArray[numpy.float64]:
        """
        Every point of that cadence, each once and ascending: what a model freezes. EverySolve is asked on every Solve; AtOutput only when a slice or a restart file is written.
        """
    def sitesOf(self, cadence: GeometryCadence) -> list[GeometrySite]:
        ...
    @property
    def grid(self) -> Grid:
        ...
    @property
    def k(self) -> int:
        ...
    @property
    def nGeom(self) -> int:
        ...
    @property
    def sites(self) -> list[GeometrySite]:
        ...
    @property
    def superconvergent(self) -> bool:
        ...
class GeometrySite:
    def __repr__(self) -> str:
        ...
    @property
    def cadence(self) -> GeometryCadence:
        ...
    @property
    def points(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def use(self) -> str:
        ...
class GeometrySlot:
    """
    One geometry slot an equilibrium model supplies: the only channel from the field into the transport physics, read there as State.geom.
    """
    description: str
    name: str
    units: str
    def __init__(self, name: str, description: str = '', units: str = '', output: bool = True) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def output(self) -> bool:
        """
        Whether this slot belongs in the output file, unless the GeometryOutputSlots key says otherwise. A slot left out is not written and not asked for.
        """
    @output.setter
    def output(self, arg0: bool) -> None:
        ...
class Grid:
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, arg0: typing.SupportsFloat | typing.SupportsIndex, arg1: typing.SupportsFloat | typing.SupportsIndex, arg2: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @typing.overload
    def __init__(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    def cellBoundaries(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    def getNCells(self) -> int:
        ...
    def lowerBoundary(self) -> float:
        ...
    def upperBoundary(self) -> float:
        ...
class Output:
    description: str
    name: str
    units: str
    def __init__(self, name: str, description: str = '', units: str = '', kind: OutputKind = ...) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def kind(self) -> OutputKind:
        """
        Profile, the default, so a declaration written before totals existed still means what it did.
        """
    @kind.setter
    def kind(self, arg0: OutputKind) -> None:
        ...
class OutputGroup:
    def add_attribute(self, name: str, value: str) -> None:
        ...
    def add_dimension(self, name: str, coordinate: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        """
        A dimension of the model's own, with its coordinate values, written as a variable of the same name -- the convention AddArray uses and the one every netCDF reader understands as an axis.
        """
    def add_variable(self, name: str, dims: collections.abc.Sequence[str], description: str = '', units: str = '') -> None:
        """
        A variable on `dims`, in that order. "t" and "x" are the run's own -- a time series is ["t"] and a profile on the output grid ["t", "x"] -- and any other name must have come from add_dimension. netCDF grows only the unlimited dimension and only in first position, so "t" is refused anywhere but first.
        """
    def put(self, name: str, values: typing.Any, t_index: typing.SupportsInt | typing.SupportsIndex | None = None) -> None:
        """
        Values for one slice of a time-dependent variable, or the whole of a time-independent one. Up to two non-time dimensions; put_tensor has the rest. `t_index` is required exactly when the variable has "t".
        """
    def put_tensor(self, name: str, values: typing.Any, shape: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], t_index: typing.SupportsInt | typing.SupportsIndex | None = None) -> None:
        """
        The same for a variable of any rank: `values` row-major in `shape`, which must be the variable's non-time dimensions.
        """
    @property
    def group_name(self) -> str:
        """
        The group this writes into, and cannot leave.
        """
class OutputKind(enum.Enum):
    """
    Whether a declared output is a profile on the output grid (ComputeOutputs) or one number a slice (ComputeOutputTotals).
    """
    Profile: typing.ClassVar[OutputKind]  # value = <OutputKind.Profile: 0>
    Total: typing.ClassVar[OutputKind]  # value = <OutputKind.Total: 1>
class Regrid:
    """
    Members:
    
      Fixed
    
      InPlace
    """
    Fixed: typing.ClassVar[Regrid]  # value = <Regrid.Fixed: 0>
    InPlace: typing.ClassVar[Regrid]  # value = <Regrid.InPlace: 1>
    __members__: typing.ClassVar[dict[str, Regrid]]  # value = {'Fixed': <Regrid.Fixed: 0>, 'InPlace': <Regrid.InPlace: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Runner:
    def G(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    @typing.overload
    def __init__(self, arg0: TransportSystem) -> None:
        ...
    @typing.overload
    def __init__(self, physics_case: str) -> None:
        ...
    def abandon_steady(self) -> None:
        ...
    def adjoint_state(self, g: typing.SupportsInt | typing.SupportsIndex) -> dict:
        """
        The adjoint state z of objective g, as nodal arrays per variable, the traces and the field DOFs. Needs solve_adjoint() at this state.
        """
    def configure(self, arg0: dict) -> None:
        ...
    def continue_steady(self, estimate: bool = True) -> SteadyOutcome:
        ...
    def finish_steady(self) -> None:
        ...
    def getAdjointGradients(self) -> tuple:
        ...
    def getCellBoundaries(self) -> list[float]:
        ...
    def getDerivative(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] | None) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def getPostprocessedSolution(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] | None) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def getSolution(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] | None) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def get_address(self) -> int:
        ...
    def objectiveEstimate(self) -> dict:
        ...
    def objective_gradient(self, g: typing.SupportsInt | typing.SupportsIndex) -> dict:
        """
        dG/dy for objective g at the current state, in adjoint_state()'s layout: the right-hand side of the adjoint solve.
        """
    def objective_sensitivity(self, g: typing.SupportsInt | typing.SupportsIndex) -> dict:
        """
        dG/dGamma for objective g: how G moves with the flux and the sources the case returns, per physics node and variable. Needs solve_adjoint() at this state.
        """
    @typing.overload
    def run(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @typing.overload
    def run(self) -> None:
        ...
    def run_ss(self) -> None:
        ...
    def set_equilibrium_model(self, model: EquilibriumModel) -> None:
        """
        Take the run's geometry from this EquilibriumModel object at the next configure(), in place of one the dict names. None clears it.
        """
    def solve_adjoint(self, g: typing.SupportsInt | typing.SupportsIndex | None = None) -> None:
        """
        Solve the adjoint J^T z = dG/dy at the current state for objective g, or for every objective when g is None, from the last Jacobian build and without calling the physics. Read the answer with adjoint_state() and objective_sensitivity().
        """
    def start_steady(self, estimate: bool = True) -> SteadyOutcome:
        ...
    def steadyStats(self) -> dict:
        ...
    @property
    def equilibrium_model(self) -> EquilibriumModel:
        ...
    @property
    def physics_case(self) -> str:
        """
        The registered C++ case name this Runner was built from, or "" when it was handed a transport system object.
        """
class Scalar:
    description: str
    differential: bool
    name: str
    units: str
    def __init__(self, name: str, description: str = '', units: str = '', differential: bool = False, max_newton_step: typing.SupportsFloat | typing.SupportsIndex | None = None) -> None:
        ...
    @property
    def max_newton_step(self) -> float | None:
        """
        The largest change one Newton correction may make to the scalar, in its own units; a larger one is clipped to it. None, the default, limits nothing.
        """
    @max_newton_step.setter
    def max_newton_step(self, arg0: typing.SupportsFloat | typing.SupportsIndex | None) -> None:
        ...
class State:
    """
    A view of the solution at one point. Valid only inside the hook it was passed to.
    """
    def __repr__(self) -> str:
        ...
    @property
    def geom(self) -> StateField:
        """
        the field model's geometry (derived, not an unknown)
        """
    @property
    def phi(self) -> StateField:
        """
        the auxiliary variables
        """
    @property
    def q(self) -> StateField:
        """
        d(variable)/dx
        """
    @property
    def scalars(self) -> StateField:
        """
        the global scalars
        """
    @property
    def sigma(self) -> StateField:
        """
        the stored flux, sigma = -sigma_hat
        """
    @property
    def sigmaHat(self) -> StateField:
        """
        the physical flux, the quantity SigmaFn returns (read-only)
        """
    @property
    def u(self) -> StateField:
        """
        the variables
        """
    @property
    def udot(self) -> StateField:
        """
        d(variable)/dt; meaningful in Sources only
        """
class StateField:
    """
    One field of a State: indexable by position or by declared name.
    """
    def __array__(self, dtype: typing.Any = None, copy: typing.Any = None) -> numpy.ndarray:
        ...
    def __getitem__(self, arg0: typing.Any) -> float:
        ...
    def __len__(self) -> int:
        ...
    def __repr__(self) -> str:
        ...
    def __setitem__(self, arg0: typing.Any, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class SteadyOutcome(enum.IntEnum):
    """
    Why a steady solve, or one slice of one, stopped.
    
    NotRun: no steady solve has been taken on this solver.
    Converged: the run's SteadyStateTest was met.
    OutOfSteps: a budget was spent, MaxContinuationSteps or MaxRejectedSteps. Not a failure: the state reached is the last accepted one, and continue_steady() resumes from it and the pseudo-time step.
    SolverFailed: the solve failed in a way pseudo-transient damping cannot answer.
    Stalled: SteadyStateTest = Objective only. The Newton correction reached round-off with an objective's estimated error still above its tolerance; the state is as converged as the solve can make it.
    Refined: a sliced solve under DegreeAdaptation converged a level and raised the degree. Not a failure, and not the end: continue_steady() solves the next level, starting from this one's answer.
    MeshLimited: SteadyStateTest = FluxBalance only. The solve is done and the flux balance is still above its target, which this mesh and degree cannot meet.
    
    An IntEnum, so a traced outcome compares with the members under jit: jnp.equal(outcome, SteadyOutcome.Converged).
    """
    Converged: typing.ClassVar[SteadyOutcome]  # value = <SteadyOutcome.Converged: 1>
    MeshLimited: typing.ClassVar[SteadyOutcome]  # value = <SteadyOutcome.MeshLimited: 6>
    NotRun: typing.ClassVar[SteadyOutcome]  # value = <SteadyOutcome.NotRun: 0>
    OutOfSteps: typing.ClassVar[SteadyOutcome]  # value = <SteadyOutcome.OutOfSteps: 2>
    Refined: typing.ClassVar[SteadyOutcome]  # value = <SteadyOutcome.Refined: 5>
    SolverFailed: typing.ClassVar[SteadyOutcome]  # value = <SteadyOutcome.SolverFailed: 3>
    Stalled: typing.ClassVar[SteadyOutcome]  # value = <SteadyOutcome.Stalled: 4>
    @classmethod
    def __new__(cls, value):
        ...
    def __format__(self, format_spec):
        """
        Convert to a string according to format_spec.
        """
class SystemSpec:
    geometryDerivatives: GeometryDerivatives
    def __init__(self, variables: collections.abc.Sequence[Field], scalars: collections.abc.Sequence[Scalar] = [], aux: collections.abc.Sequence[Aux] = [], regrid: Regrid = ..., readsGeometry: bool = False, geometryDerivatives: GeometryDerivatives = ..., boundaryReadsGeometry: bool = False, initialStateReadsGeometry: bool = False, outputs: collections.abc.Sequence[Output] = [], outputGroup: str = 'Outputs') -> None:
        ...
    def validate(self) -> None:
        ...
    @property
    def aux(self) -> list[Aux]:
        ...
    @aux.setter
    def aux(self, arg0: collections.abc.Sequence[Aux]) -> None:
        ...
    @property
    def boundaryReadsGeometry(self) -> bool:
        """
        Whether any boundary datum reads the geometry at its own face -- a wall value that is a density times V', say. Gates the whole mechanism: without it BoundaryValue is handed an empty view, no geometry is evaluated at the ends and no coupling block is built. readsGeometry must be set too, which validate() checks.
        """
    @boundaryReadsGeometry.setter
    def boundaryReadsGeometry(self, arg0: bool) -> None:
        ...
    @property
    def initialStateReadsGeometry(self) -> bool:
        """
        Whether the case forms its whole initial state from the geometry at the basis nodes, through InitialProfilesAt and InitialState, instead of the pointwise InitialValue / InitialDerivative / InitialAuxValue at the Gauss points. Unlike boundaryReadsGeometry it does *not* require readsGeometry: with no geometry source attached InitialState is still called, with empty geometry rows, so a case has one initial-condition path whatever it is coupled to. The pointwise hooks are still supplied -- they are the guess every case must give before it has a geometry, and they seed pass 0 of the Picard loop.
        """
    @initialStateReadsGeometry.setter
    def initialStateReadsGeometry(self, arg0: bool) -> None:
        ...
    @property
    def outputGroup(self) -> str:
        """
        The netCDF group the declared outputs go in. A group at the file's root, so it shares a namespace with the variables' and the field's groups; renamable because "Outputs" is a plausible name for a case's own variable.
        """
    @outputGroup.setter
    def outputGroup(self, arg0: str) -> None:
        ...
    @property
    def outputs(self) -> list[Output]:
        """
        Derived quantities the case asks the solver to write, in declaration order. Empty in a case that declares none, and then nothing about the run changes: no plan site, no states built at the output points, no group in the file.
        """
    @outputs.setter
    def outputs(self, arg0: collections.abc.Sequence[Output]) -> None:
        ...
    @property
    def readsGeometry(self) -> bool:
        """
        Whether the flux, sources or aux rows read State.geom -- the only channel from a field into the physics. A field model is refused for a case without it.
        """
    @readsGeometry.setter
    def readsGeometry(self, arg0: bool) -> None:
        ...
    @property
    def regrid(self) -> Regrid:
        """
        InPlace when the case follows a changed evaluation plan -- a new mesh or degree -- through prepareEvaluation. Fixed, the default, lets it be evaluated by its first plan only.
        """
    @regrid.setter
    def regrid(self, arg0: Regrid) -> None:
        ...
    @property
    def scalars(self) -> list[Scalar]:
        ...
    @scalars.setter
    def scalars(self, arg0: collections.abc.Sequence[Scalar]) -> None:
        ...
    @property
    def variables(self) -> list[Field]:
        ...
    @variables.setter
    def variables(self, arg0: collections.abc.Sequence[Field]) -> None:
        ...
class TomlValue:
    def __getitem__(self, arg0: str) -> typing.Any:
        ...
    def __init__(self) -> None:
        ...
class TransportSystem:
    def AuxG(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: State, arg2: typing.SupportsFloat | typing.SupportsIndex, arg3: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def AuxGPrime(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: State, arg2: State, arg3: typing.SupportsFloat | typing.SupportsIndex, arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def AuxGPrime_v(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: dict[typing.Sequence[float]], arg2: dict[typing.Sequence[float]], arg3: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def AuxG_v(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: dict[typing.Sequence[float]], arg2: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], arg3: typing.SupportsFloat | typing.SupportsIndex) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def BoundaryRows(self, arg0: BoundarySide, arg1: State, arg2: typing.SupportsFloat | typing.SupportsIndex) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def BoundaryValue(self, index: typing.SupportsInt | typing.SupportsIndex, side: BoundarySide, t: typing.SupportsFloat | typing.SupportsIndex, geometry: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"] = ...) -> float:
        """
        Variable `index`'s datum at that end, given the geometry there. The default forwards to LowerBoundary/UpperBoundary, so a case that knows nothing about geometry needs neither this nor the flag.
        """
    def ComputeOutputTotals(self, states: typing.Any, points: typing.Any, weights: typing.Any, phi_boundary: typing.Any, t: typing.SupportsFloat | typing.SupportsIndex) -> dict:
        """
        The declared Total outputs, as {name: float} -- exactly the names the spec declares with kind Total. `states` is the nodal state on the k+1 basis nodes with its geometry, and `weights` the run's own quadrature over them, so an integral over the domain is `weights @ states["Variable"][:, i]`. `phi_boundary` is (k+1, 2), the first and last cells' basis functions at the two ends. One call a written slice. The base computes nothing.
        """
    def ComputeOutputs(self, states: typing.Any, points: typing.Any, t: typing.SupportsFloat | typing.SupportsIndex) -> dict:
        """
        The declared Profile outputs at the output points, as {name: array of len(points)} -- exactly the names the spec declares with kind Profile. `states` is the batched state there with its geometry rows filled: the state the physics would see at that point. One call a written slice. The base computes nothing.
        """
    def ComputePhysics(self, arg0: dict[typing.Sequence[float]], arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], arg2: typing.SupportsFloat | typing.SupportsIndex) -> typing.Annotated[list[list[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]]], "FixedSize(3)"]:
        ...
    def InitialAuxValue(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def InitialDerivative(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def InitialProfilesAt(self, points: typing.Any, t0: typing.SupportsFloat | typing.SupportsIndex) -> dict:
        """
        The case's physical profiles at the basis nodes, by name, as {name: one value per point}. They must depend on no geometry -- that is what breaks the chicken-and-egg at t0 -- and they are what the geometry source solves its initial equilibrium from. The base supplies none, which leaves a model solving from its own configuration.
        """
    def InitialScalarValue(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> float:
        ...
    def InitialScalarValueFromState(self, s: typing.SupportsInt | typing.SupportsIndex, at: typing.Any, points: typing.Any, weights: typing.Any, t0: typing.SupportsFloat | typing.SupportsIndex) -> float:
        """
        A global scalar's initial value, read off the nodal state with the initial geometry -- a controller whose initial value is an integral of the state reads V' too. Not an overload of InitialScalarValue: overriding one of two virtual overloads hides the other, which this build makes a hard error. The base forwards to InitialScalarValue.
        """
    def InitialState(self, at: typing.Any, points: typing.Any, t0: typing.SupportsFloat | typing.SupportsIndex) -> dict:
        """
        The transport state at the basis nodes, formed from the geometry there: {"Variable": (nPoints, nVars)[, "Aux": (nPoints, nAux)][, "Derivative": (nPoints, nVars)]}. `at` carries the geometry at `points` and nothing else -- its other rows are zero, because none of them exists yet -- and the geometry rows are empty when no source is attached. Leave "Derivative" out and MaNTA takes q0 from the derivative of the interpolated u0, which is the right default for a case whose u0 is a product of the geometry.
        """
    def InitialValue(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def LowerBoundary(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def ScalarG(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: dict[typing.Sequence[float]], arg2: dict[typing.Sequence[float]], arg3: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], arg4: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"], arg5: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, n]"], arg6: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def SigmaFn(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: State, arg2: typing.SupportsFloat | typing.SupportsIndex, arg3: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def SigmaFn_v(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: dict[typing.Sequence[float]], arg2: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], arg3: typing.SupportsFloat | typing.SupportsIndex) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def Sources(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: State, arg2: typing.SupportsFloat | typing.SupportsIndex, arg3: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def Sources_v(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: dict[typing.Sequence[float]], arg2: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], arg3: typing.SupportsFloat | typing.SupportsIndex) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def UpperBoundary(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    @typing.overload
    def __init__(self, spec: SystemSpec) -> None:
        ...
    @typing.overload
    def __init__(self, variables: collections.abc.Sequence[Field], scalars: collections.abc.Sequence[Scalar] = [], aux: collections.abc.Sequence[Aux] = []) -> None:
        ...
    def aFn(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def createAdjointProblem(self) -> AdjointProblem:
        ...
    def dAuxG_dGeometry(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], arg2: State, arg3: typing.SupportsFloat | typing.SupportsIndex, arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dAuxG_dt(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: State, arg2: typing.SupportsFloat | typing.SupportsIndex, arg3: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def dBoundaryRows(self, arg0: BoundarySide, arg1: State, arg2: typing.SupportsFloat | typing.SupportsIndex) -> dict:
        ...
    def dBoundaryRows_dt(self, arg0: BoundarySide, arg1: State, arg2: typing.SupportsFloat | typing.SupportsIndex) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def dBoundaryValue_dGeometry(self, index: typing.SupportsInt | typing.SupportsIndex, side: BoundarySide, t: typing.SupportsFloat | typing.SupportsIndex, geometry: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"] = ...) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        d(datum)/d(geometry slot) at that face, one entry per slot. Identically zero by default, which is right for a datum that does not read the geometry.
        """
    def dBoundaryValue_dt(self, index: typing.SupportsInt | typing.SupportsIndex, side: BoundarySide, t: typing.SupportsFloat | typing.SupportsIndex, geometry: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"] = ...) -> float:
        """
        d(datum)/dt at *fixed geometry*. Zero by default.
        """
    def dLowerBoundary_dt(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def dSigma(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: dict[typing.Sequence[float]], arg2: dict[typing.Sequence[float]], arg3: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dSigmaFn_dGeometry(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], arg2: State, arg3: typing.SupportsFloat | typing.SupportsIndex, arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dSigmaFn_dq(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], arg2: State, arg3: typing.SupportsFloat | typing.SupportsIndex, arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dSigmaFn_dt(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: State, arg2: typing.SupportsFloat | typing.SupportsIndex, arg3: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def dSigmaFn_du(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], arg2: State, arg3: typing.SupportsFloat | typing.SupportsIndex, arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dSigma_dPhi(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], arg2: State, arg3: typing.SupportsFloat | typing.SupportsIndex, arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dSources(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: dict[typing.Sequence[float]], arg2: dict[typing.Sequence[float]], arg3: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dSources_dGeometry(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], arg2: State, arg3: typing.SupportsFloat | typing.SupportsIndex, arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dSources_dPhi(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], arg2: State, arg3: typing.SupportsFloat | typing.SupportsIndex, arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dSources_dScalars(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], arg2: State, arg3: typing.SupportsFloat | typing.SupportsIndex, arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dSources_dq(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], arg2: State, arg3: typing.SupportsFloat | typing.SupportsIndex, arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dSources_dsigma(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], arg2: State, arg3: typing.SupportsFloat | typing.SupportsIndex, arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dSources_dt(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: State, arg2: typing.SupportsFloat | typing.SupportsIndex, arg3: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def dSources_du(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], arg2: State, arg3: typing.SupportsFloat | typing.SupportsIndex, arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dSources_dudot(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]", "flags.writeable"], arg2: State, arg3: typing.SupportsFloat | typing.SupportsIndex, arg4: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def dUpperBoundary_dt(self, arg0: typing.SupportsInt | typing.SupportsIndex, arg1: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def isLowerBoundaryDirichlet(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> bool:
        ...
    def isLowerBoundaryGeneral(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> bool:
        ...
    def isLowerBoundaryMixed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> bool:
        ...
    def isScalarDifferential(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> bool:
        ...
    def isUpperBoundaryDirichlet(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> bool:
        ...
    def isUpperBoundaryGeneral(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> bool:
        ...
    def isUpperBoundaryMixed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> bool:
        ...
    def lowerBoundaryCondition(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> BoundaryCondition:
        ...
    def lowerBoundaryKind(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> BoundaryKind:
        ...
    def prepareEvaluation(self, plan: EvaluationPlan) -> None:
        ...
    def regridPolicy(self) -> Regrid:
        ...
    def upperBoundaryCondition(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> BoundaryCondition:
        ...
    def upperBoundaryKind(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> BoundaryKind:
        ...
    @property
    def declaredOutputs(self) -> list[Output]:
        """
        The spec's declared outputs, in declaration order -- what MaNTA reads. A case declares them as the class attribute `outputs`, or in the spec it passes up; this is the list that ended up in the spec.
        """
    @property
    def evaluationPlan(self) -> manta._manta.EvaluationPlan | None:
        ...
    @property
    def nAux(self) -> int:
        ...
    @property
    def nScalars(self) -> int:
        ...
    @property
    def nVars(self) -> int:
        ...
    @property
    def numOutputProfiles(self) -> int:
        """
        How many declared outputs have kind Profile. Each hook's result is indexed within its own kind, so a spec that interleaves the two still reads its first profile first.
        """
    @property
    def numOutputTotals(self) -> int:
        ...
    @property
    def outputGroupName(self) -> str:
        ...
    @property
    def spec(self) -> SystemSpec:
        ...
def FluxRow(a: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] | None = None, b: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] | None = None, d: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] | None = None) -> BoundaryCondition:
    """
    A flux row of a general end: n Phi + tau (u - lambda) = 0, with Phi = sum_j (a[j] lambda_j + b[j] q_j + d[j] sigma_j) - c, c from LowerBoundary/UpperBoundary and sigma the stored flux; an omitted coefficient vector is zeros. With all three omitted, Phi is what the case's BoundaryRows returns.
    """
def Mixed(a: typing.SupportsFloat | typing.SupportsIndex = 0.0, b: typing.SupportsFloat | typing.SupportsIndex = 0.0, d: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> BoundaryCondition:
    """
    A mixed/Robin boundary condition a u + b q + d sigma = c, where c is what LowerBoundary/UpperBoundary returns. sigma is the stored flux, which is -sigma_hat. At least one of b and d must be nonzero.
    """
def TraceRow(a: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] | None = None) -> BoundaryCondition:
    """
    A trace row of a general end, imposed strongly: sum_j a[j] lambda_j = c, with c from LowerBoundary/UpperBoundary, or with a omitted, the row Psi(lambda, t) = 0 that the case's BoundaryRows returns.
    """
def _test_dSigmaFn_dGeometry(sys: TransportSystem, i: typing.SupportsInt | typing.SupportsIndex, geom: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"], x: typing.SupportsFloat | typing.SupportsIndex, t: typing.SupportsFloat | typing.SupportsIndex) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
    """
    Test support only: builds a State carrying the given geometry and calls the pointwise dSigmaFn_dGeometry dispatcher directly.
    """
@typing.overload
def getNodes(arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], arg1: typing.SupportsInt | typing.SupportsIndex) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
    """
    Get the points of a grid
    """
@typing.overload
def getNodes(arg0: typing.SupportsFloat | typing.SupportsIndex, arg1: typing.SupportsFloat | typing.SupportsIndex, arg2: typing.SupportsInt | typing.SupportsIndex, arg3: typing.SupportsInt | typing.SupportsIndex) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
    """
    Get the points of a grid
    """
@typing.overload
def getPhysicsNodes(cellBoundaries: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], k: typing.SupportsInt | typing.SupportsIndex, superconvergent: bool = False) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
    """
    The points the physics is evaluated at, and a spatial adjoint parameter defined: the k+1 basis nodes per cell, or the k+2 star nodes with the superconvergent scheme
    """
@typing.overload
def getPhysicsNodes(x_l: typing.SupportsFloat | typing.SupportsIndex, x_u: typing.SupportsFloat | typing.SupportsIndex, nCells: typing.SupportsInt | typing.SupportsIndex, k: typing.SupportsInt | typing.SupportsIndex, superconvergent: bool = False) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
    """
    The points the physics is evaluated at, and a spatial adjoint parameter defined: the k+1 basis nodes per cell, or the k+2 star nodes with the superconvergent scheme
    """
@typing.overload
def getPhysicsWeights(cellBoundaries: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], k: typing.SupportsInt | typing.SupportsIndex, superconvergent: bool = False) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
    """
    One quadrature weight per point getPhysicsNodes returns: weights . g is the objective MaNTA reports for g sampled there
    """
@typing.overload
def getPhysicsWeights(x_l: typing.SupportsFloat | typing.SupportsIndex, x_u: typing.SupportsFloat | typing.SupportsIndex, nCells: typing.SupportsInt | typing.SupportsIndex, k: typing.SupportsInt | typing.SupportsIndex, superconvergent: bool = False) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
    """
    One quadrature weight per point getPhysicsNodes returns: weights . g is the objective MaNTA reports for g sampled there
    """
def load_physics_plugin(path: str) -> None:
    """
    Load a physics case built outside the MaNTA tree, so that manta.Runner(name) can reach it. The dict equivalent of a config file's PhysicsPlugins key. Compile the plugin with the flags `pkg-config --cflags manta` reports, and do not link it against -lmanta; see the out-of-tree section of the docs.
    """
def numbered_spec(nVars: typing.SupportsInt | typing.SupportsIndex, nScalars: typing.SupportsInt | typing.SupportsIndex = 0, nAux: typing.SupportsInt | typing.SupportsIndex = 0, lower: BoundaryCondition = ..., upper: BoundaryCondition = ..., differential: bool = False) -> SystemSpec:
    """
    A SystemSpec using the historical placeholder names (Var0, Scalar0, AuxVariable0).
    """
def physics_cases() -> list[str]:
    """
    Every physics case name manta.Runner(name) will accept, ascending. Includes the C++ cases compiled into this extension, anything a loaded plugin registered, and anything registerPhysicsCase was called with.
    """
def registerEquilibriumModel(name: str, factory: collections.abc.Callable[[TomlValue, Grid], EquilibriumModel]) -> None:
    """
    Register an equilibrium model under the name a config file's EquilibriumModel key, or a Runner.configure dict's, can ask for. factory(config, grid) builds it.
    """
def registerPhysicsCase(name: str, factory: collections.abc.Callable[[TomlValue, Grid], TransportSystem]) -> None:
    """
    Register a physics case under the name a config file can ask for.
    """
def run(arg0: str) -> int:
    """
    Runs the MaNTA suite using given configuration file
    """
Dirichlet: BoundaryKind  # value = <BoundaryKind.Dirichlet: 0>
Neumann: BoundaryKind  # value = <BoundaryKind.Neumann: 1>

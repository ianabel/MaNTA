#ifndef EVALUATIONPLAN_HPP
#define EVALUATIONPLAN_HPP

#include "Types.hpp"
#include "gridStructures.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

/*
    Where, through which entry point and how often the solver will evaluate a
    physics case, stated before it evaluates it.

    A *plan* rather than a layout, because the points are only half of it. A JAX
    case wants the batch shapes it will be handed so it can compile for them; a
    case that precomputes x-dependent profiles wants the abscissae; and both want
    to know which of those happen once and which happen on every residual. The
    solver decides all three at once, from its grid, its degree, the
    Superconvergent flag and the tau scaling, so they travel together.

    It is a statement of what *can* happen, not a schedule. Each site has a
    cadence -- per residual, per Jacobian build, per continuation step, once per
    run -- and a count of calls per occasion where that count is fixed by the
    discretisation. How many residuals or Jacobian builds a run takes is decided
    by Newton and IDA as it goes, and nothing here pretends to know it.

    **A plan is a function of the discretisation and the configuration alone**,
    never of the run: not of a restart, and not of whether this is a solver's
    first run. A site that only some runs reach -- the mass matrix's aFn, built
    on a solver's first run; the initial-condition sweeps a copied restart skips
    -- is listed always, with its count as an upper bound. That is what lets
    `==` mean "this case is evaluated at the same points in the same way", which
    is the test for whether a case must be told anything at all.

    Whether the run is a steady solve is part of the plan, and a Runner settles
    it only when run_ss() or start_steady() arms termination, unless
    SteadyStateTolerance is configured. So the same configuration can give a
    steady plan and a time-marching one, which differ in counts and in the sites
    only a march reaches, never in their points. Whether a case whose
    RegridPolicy is Fixed may be evaluated by a new plan is therefore
    evaluatesAtTheSamePointsAs, not `==`.

    SystemSolver::evaluationPlan() builds one, and initialize() hands it to the
    case through TransportSystem::deliverEvaluationPlan before the first physics
    call of the run. See docs/physics_interface.rst, "Evaluation plans".
 */

/// What an evaluation is for. Each names the solver code that makes it.
enum class EvaluationKind
{
    Residual,          // residual(): fluxes, sources and aux constraints at the physics nodes
    Jacobian,          // evaluatePhysicsDerivatives(): their derivatives, at the same nodes
    InitialCondition,  // setInitialConditions(): sigma from u and q, and the sources the
                       // initial du/dt is solved from, on the k+1 basis nodes
    TauFaces,          // faceStates(): kappa for the Diffusive tau, on both faces of every cell
    TauNodes,          // nodalKappaOverH(): kappa for the Diffusive tau, at the physics nodes
    ScalarConstraint,  // ScalarG, and InitialScalarDerivative, on the k+1 basis nodes
    ScalarJacobian,    // ScalarGPrime, on the k+1 basis nodes
    ScalarCoupling,    // dSources_dScalars, pointwise at the physics nodes
    FieldCoupling,     // with a field model coupled, d(physics)/d(geometry) at the physics
                       // nodes: dSigmaFn_dGeometry, dSources_dGeometry and dAuxG_dGeometry
                       // pointwise, or, for a case declaring them Differenced, nGeometry + 1
                       // batched ComputePhysics calls
    Adjoint,           // adjointDerivativesAt(): derivatives at the physics nodes
    InitialProjection, // InitialValue, InitialDerivative and InitialAuxValue, pointwise at
                       // each cell's Gauss points, L2-projected onto the basis
    MassMatrix,        // aFn, pointwise at each cell's Gauss points
    DiscretisationEstimate, // estimateDiscretisationError(): fluxes, sources and their
                            // derivatives at the enriched nodes, the k + increment + 1
                            // nodes of the degree-(k + increment) basis
    BoundaryRows,      // addBoundaryRows() and applyBoundaryRowJacobian(): the rows of a
                       // general end that the case supplies, and their derivatives, at
                       // that end's face
    FluxBalance,       // fluxBalanceAt(): the case's flux on both faces of every cell, and at
                       // an end whose condition fixes the gradient
    Output,            // ComputeOutputs(): the case's declared profile outputs, at the
                       // output grid's points with their geometry, once per written slice
    OutputTotals,      // ComputeOutputTotals(): the case's declared totals, on the k+1
                       // basis nodes with their geometry, once per written slice
    InitialState,      // InitialProfilesAt(), InitialState() and the geometry overload of
                       // InitialScalarValue(), on the k+1 basis nodes at t0, for a case
                       // that declares initialStateReadsGeometry
};

/// Which TransportSystem entry point receives the points.
enum class EvaluationEntry
{
    ComputePhysics,               // batched; `points` is the abscissae vector exactly
    ComputePhysicsDerivatives,    // batched; likewise
    ComputeSourceTimeDerivatives, // batched; only when a variable reads du/dt
    ScalarG,                      // batched, one call per scalar
    ScalarGPrime,                 // batched, one call for every scalar
    InitialScalarDerivative,      // once per differential scalar; a Python case is
                                  // handed the solution on these points
    Pointwise,                    // a pointwise hook, called at each point of `points`
    BoundaryRows,                 // BoundaryRows, dBoundaryRows or dBoundaryRows_dt: one
                                  // call per end, at each point of `points`, which are
                                  // boundary faces; not batched
    ComputeOutputs,               // batched; `points` is the output grid exactly
    ComputeOutputTotals,          // batched; `points` is the basis nodes exactly
    InitialState,                 // batched; InitialProfilesAt and InitialState together,
                                  // `points` the basis nodes exactly
};

/// When the evaluation happens. A cadence, not a count.
enum class EvaluationCadence
{
    PerResidual,         // every residual evaluation: IDA's, KINSOL's, every norm taken
    PerJacobianBuild,    // every Jacobian build, including IDACalcIC's
    PerContinuationStep, // every pseudo-transient continuation step of a steady solve
    PerAdjointSolve,     // the adjoint solve at the end of a run, when the last
                         // Jacobian build was not at the final state
    OncePerRun,          // at most `calls` times a run, mostly inside initialize(): a
                         // restart or a steady solve skips some of them
    OncePerSolver,       // the first initialize() of a SystemSolver, at most
    PerObjectiveEstimate, // every objective estimate: the end of each steady solve, or
                          // of each slice of one
    PerSteadySolve,       // the end of each steady solve, or of each slice of one
    PerOutput,            // every written slice: t0, each output time, a steady solve's
                          // slice, and a failure path that writes before it gives up.
                          // Not a recurring cadence -- it is not bounded by
                          // MaxPhysicsBatch, and does not enter residualOccupancy
};

/// One kind of evaluation, through one entry point, at one cadence.
struct EvaluationSite
{
    EvaluationKind kind;
    EvaluationEntry entry;
    EvaluationCadence cadence;

    // Calls per occasion. For a batched entry, how many batched calls are made
    // with these points each time the cadence comes round -- one ScalarG per
    // scalar per residual, say, or 1 + 3 nVars + nAux face calls per Jacobian
    // build under tauUpdate = "Residual", which differences tau. For a pointwise
    // entry, how many times each point is visited per variable index: the L2
    // projection evaluates InitialValue k+1 times at each Gauss point, once per
    // basis function it is tested against.
    Index calls = 1;

    // Points per cell. `points` is cell-major, so cell i owns
    // points[i * pointsPerCell, (i + 1) * pointsPerCell).
    Index pointsPerCell = 0;

    // The abscissae, in the order a batched entry receives them. For a pointwise
    // entry, the positions the hook is called at, in cell order.
    std::vector<Position> points;

    // The batch shape a batched entry is handed: the GlobalState's point count.
    Index batchSize() const { return static_cast<Index>(points.size()); }

    bool isBatched() const { return entry != EvaluationEntry::Pointwise && entry != EvaluationEntry::BoundaryRows; }

    bool operator==(EvaluationSite const &) const = default;
};

struct EvaluationPlan
{
    // The discretisation the plan is for. `grid` is a copy, so the plan outlives
    // the solver that built it.
    Grid grid;
    Index k = 0;
    bool superconvergent = false;
    bool steady = false; // a steady solve: PseudoTransient or Newton, not a time march

    std::vector<EvaluationSite> sites;

    /// Plain equality, field by field: the same evaluations at the same points.
    /// Nothing in a plan depends on the run, so two runs that evaluate a case the
    /// same way compare equal and one that does not compares unequal.
    bool operator==(EvaluationPlan const &) const = default;

    /// Does this plan evaluate a case at the same points as `other`: the same
    /// grid, degree and Superconvergent flag, and the same point sets, however
    /// often and through whichever entries each is visited? This, and not
    /// `==`, is what a case whose RegridPolicy is Fixed has to keep, since what
    /// it derives from where it is evaluated -- a batch shape it compiled for, a
    /// profile it tabulated -- depends on the points alone. A steady solve and
    /// a time march on one mesh are such a pair: the steady solve skips the
    /// initial du/dt solve, so it lists the initial-condition sweep once rather
    /// than twice, and drops the sites only that solve reaches, but every point
    /// it visits the march visits too.
    bool evaluatesAtTheSamePointsAs(EvaluationPlan const &other) const
    {
        return grid == other.grid && k == other.k && superconvergent == other.superconvergent &&
               pointSets() == other.pointSets();
    }

    /// Every distinct point set the plan lists, each once, in lexicographic
    /// order: what evaluatesAtTheSamePointsAs compares.
    ///
    /// **The Output site is left out**, and is the only site that is. Its
    /// points are the output grid, which is not where anything is solved: a
    /// case whose RegridPolicy is Fixed is refused a new mesh or a new degree,
    /// but not a reconfigure that asks for a different number of output points.
    /// Nothing a residual compiled for depends on them. The site is still
    /// listed, still announced, and still counts for `==`, so a case *is* told
    /// that its output points changed -- it is just not refused for it.
    std::vector<std::vector<Position>> pointSets() const
    {
        std::vector<std::vector<Position>> sets;
        sets.reserve(sites.size());
        for (auto const &s : sites)
            if (s.kind != EvaluationKind::Output && s.kind != EvaluationKind::OutputTotals)
                sets.push_back(s.points);
        std::sort(sets.begin(), sets.end());
        sets.erase(std::unique(sets.begin(), sets.end()), sets.end());
        return sets;
    }

    /// Does any evaluation of this kind happen in this run?
    bool has(EvaluationKind kind) const
    {
        return std::any_of(sites.begin(), sites.end(),
                           [kind](EvaluationSite const &s) { return s.kind == kind; });
    }

    /// Every site of one kind, in the order the plan lists them.
    std::vector<EvaluationSite> sitesOf(EvaluationKind kind) const
    {
        std::vector<EvaluationSite> out;
        for (auto const &s : sites)
            if (s.kind == kind)
                out.push_back(s);
        return out;
    }

    /// The points every evaluation of a kind is made at. All the sites of one
    /// kind share them, which is what makes a kind the unit to precompute for.
    std::vector<Position> const &points(EvaluationKind kind) const
    {
        for (auto const &s : sites)
            if (s.kind == kind)
                return s.points;
        throw std::out_of_range("This run makes no evaluation of that kind; ask has() first.");
    }

    /// Was this call announced? The plan is meant to be complete -- a case may
    /// compile per batch shape, or tabulate a profile on the announced points,
    /// and a call anywhere else is a solver bug rather than a fallback to
    /// tolerate -- so this is what a case asserts in its own ComputePhysics if
    /// it wants to be told. For a batched entry, `points` must equal some site's
    /// point set exactly, in order and bit for bit, which it does because the
    /// solver builds both with the same code. For Pointwise, every point must
    /// appear in some pointwise site.
    bool announces(EvaluationEntry entry, std::vector<Position> const &points) const
    {
        if (entry != EvaluationEntry::Pointwise)
            return std::any_of(sites.begin(), sites.end(), [&](EvaluationSite const &s)
                               { return s.entry == entry && s.points == points; });

        return std::all_of(points.begin(), points.end(), [&](Position x)
                           {
                               return std::any_of(sites.begin(), sites.end(), [&](EvaluationSite const &s)
                                                  {
                                                      return s.entry == entry &&
                                                             std::find(s.points.begin(), s.points.end(), x) != s.points.end();
                                                  });
                           });
    }

    /// The largest batch a recurring site hands the case -- per residual, per
    /// Jacobian build or per continuation step, the cadences a run repeats.
    /// MaxPhysicsBatch bounds this. 0 for a plan with no recurring batched site.
    Index largestRecurringBatch() const
    {
        Index most = 0;
        for (auto const &s : sites)
            if (s.isBatched() && (s.cadence == EvaluationCadence::PerResidual ||
                                  s.cadence == EvaluationCadence::PerJacobianBuild ||
                                  s.cadence == EvaluationCadence::PerContinuationStep))
                most = std::max(most, s.batchSize());
        return most;
    }

    /// The distinct batch sizes an entry is called with, ascending. For a case
    /// compiled per shape, this is the list of shapes to compile for.
    std::vector<Index> batchSizes(EvaluationEntry entry) const
    {
        std::vector<Index> out;
        for (auto const &s : sites)
            if (s.entry == entry && s.isBatched())
                out.push_back(s.batchSize());
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }
};

inline char const *toString(EvaluationKind kind)
{
    switch (kind)
    {
    case EvaluationKind::Residual: return "Residual";
    case EvaluationKind::Jacobian: return "Jacobian";
    case EvaluationKind::InitialCondition: return "InitialCondition";
    case EvaluationKind::TauFaces: return "TauFaces";
    case EvaluationKind::TauNodes: return "TauNodes";
    case EvaluationKind::ScalarConstraint: return "ScalarConstraint";
    case EvaluationKind::ScalarJacobian: return "ScalarJacobian";
    case EvaluationKind::ScalarCoupling: return "ScalarCoupling";
    case EvaluationKind::FieldCoupling: return "FieldCoupling";
    case EvaluationKind::Adjoint: return "Adjoint";
    case EvaluationKind::InitialProjection: return "InitialProjection";
    case EvaluationKind::MassMatrix: return "MassMatrix";
    case EvaluationKind::DiscretisationEstimate: return "DiscretisationEstimate";
    case EvaluationKind::BoundaryRows: return "BoundaryRows";
    case EvaluationKind::FluxBalance: return "FluxBalance";
    case EvaluationKind::Output: return "Output";
    case EvaluationKind::OutputTotals: return "OutputTotals";
    case EvaluationKind::InitialState: return "InitialState";
    }
    return "?";
}

#endif // EVALUATIONPLAN_HPP

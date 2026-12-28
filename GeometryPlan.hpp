#ifndef GEOMETRYPLAN_HPP
#define GEOMETRYPLAN_HPP

#include "Types.hpp"
#include "gridStructures.hpp"

#include <algorithm>
#include <string>
#include <vector>

/*
    Where a geometry source will be asked for geometry, and how often, stated
    before it is asked.

    EvaluationPlan is the same promise made to the *case*; this one is made to
    the other party, the FieldModel or EquilibriumModel that supplies the metric.
    A source has the same reasons to want it. A model that solves on a mesh of
    its own and extracts lines from the answer -- which is what an equilibrium
    code does -- must set those lines up before it is asked, and inferring them
    from the first call it happens to receive is guesswork: it is how a model
    comes to re-derive the solver's star-node arithmetic and have to match it bit
    for bit.

    **A plan is a function of the discretisation and the configuration alone**,
    never of the run: not of a restart, not of whether this is a solver's first
    run, and not of whether the run is a steady solve or a time march. The two
    differ in which sites they reach and how often, never in where geometry is
    wanted, so -- unlike EvaluationPlan -- there is no `steady` here and the two
    compare equal. That is what lets `==` mean "this model is asked for geometry
    in the same way", which is the test for whether it must be told anything.

    It is a statement of what *can* happen, not a schedule: how many residuals a
    run takes is decided by Newton and IDA as it goes, and nothing here pretends
    to know it.

    The plan is meant to be complete and tight, in both directions.

    * Complete: **MaNTA never asks for geometry at a point it did not announce**,
      so a model may refuse any other point, and
      `every_geometry_call_is_announced` fails the solver if it does.
    * Tight: a set listed and never used is a set the model froze and pays to
      maintain. So a point set appears only under the configuration that
      actually asks for it -- the basis nodes only under Superconvergent, where
      they are distinct from the physics nodes; the faces only under a tau
      scaling that evaluates them; the output grid only with WriteOutput on.

    SystemSolver::geometryPlan() builds one, and initialize() hands it to the
    source through prepareGeometry before the first Solve of the run.
 */

/// When a geometry source is asked, which is what decides what it is worth
/// setting up in advance.
enum class GeometryCadence
{
    /// Points the equilibrium is needed at on every Solve: the physics nodes,
    /// the basis nodes under Superconvergent, the cell faces under a tau that
    /// evaluates them, and a tier-1 model's coupling points. A model serves
    /// these from the answer it has just produced.
    EverySolve,

    /// The output grid: asked only when a slice or a restart file is written,
    /// and only with WriteOutput on -- whatever WriteGeometry says, since a
    /// case's own diagnostics read geometry there. Separated from EverySolve precisely so a
    /// model does not pay for them on every residual -- 301 extractions a Solve
    /// is what announcing them without a cadence would cost.
    AtOutput,

    /// The basis nodes at t0, for a case that forms its initial state from the
    /// geometry (SystemSpec::initialStateReadsGeometry): the initial
    /// equilibrium, and the geometry every Picard pass reads off it.
    ///
    /// Its own cadence because the cost is paid once and then never again, and
    /// a model told these were EverySolve points would set up extraction it
    /// uses for one call. They are a subset of the EverySolve points under the
    /// superconvergent scheme and *are* them without it, so a model that
    /// serves EverySolve serves these; the cadence is what says it need not
    /// keep them.
    ///
    /// **An upper bound, not a schedule.** How many Picard passes a run takes
    /// is a function of the run -- it stops on convergence -- and a plan may
    /// not be. So a run that converges in one pass announces points it asks
    /// for once, which is the direction that is safe: the promise is that
    /// MaNTA never asks outside the plan, not that it asks everywhere in it.
    OncePerRun,
};

/// One point set, at one cadence, with the solver code that asks for it.
struct GeometrySite
{
    GeometryCadence cadence = GeometryCadence::EverySolve;

    /// What asks, in prose: for a model's own diagnostics, and for the message
    /// a refusal of an unannounced point should carry.
    std::string use;

    /// The points, in the order the asking call passes them.
    std::vector<Position> points;

    bool operator==(GeometrySite const &) const = default;
};

struct GeometryPlan
{
    /// The discretisation the plan is for. `grid` is a copy, so the plan
    /// outlives the solver that built it.
    Grid grid;
    Index k = 0;
    bool superconvergent = false;

    /// How many slots the source supplies, which is the row count of every
    /// Geometry call it will receive.
    Index nGeom = 0;

    std::vector<GeometrySite> sites;

    /// Plain equality, field by field. Nothing in a plan depends on the run, so
    /// two runs that ask a model the same way compare equal.
    bool operator==(GeometryPlan const &) const = default;

    /// Every point of one cadence, each once, in ascending order: what a model
    /// freezes. Sites of one cadence overlap -- the basis nodes are a subset of
    /// the star nodes' cells, the faces of a cell meet its neighbour's -- and a
    /// model wants the union, not the sites.
    std::vector<Position> pointsAt(GeometryCadence cadence) const
    {
        std::vector<Position> out;
        for (GeometrySite const &s : sites)
            if (s.cadence == cadence)
                out.insert(out.end(), s.points.begin(), s.points.end());
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    /// Was this point announced at this cadence? Exact comparison, not a
    /// tolerance: the solver builds the points it announces and the points it
    /// asks at with the same code, so they agree bit for bit or one of them is
    /// wrong.
    bool covers(Position x, GeometryCadence cadence) const
    {
        return std::any_of(sites.begin(), sites.end(), [&](GeometrySite const &s)
                           {
                               return s.cadence == cadence &&
                                      std::find(s.points.begin(), s.points.end(), x) != s.points.end();
                           });
    }

    /// The sites of one cadence, in the order the plan lists them.
    std::vector<GeometrySite> sitesOf(GeometryCadence cadence) const
    {
        std::vector<GeometrySite> out;
        for (GeometrySite const &s : sites)
            if (s.cadence == cadence)
                out.push_back(s);
        return out;
    }

    /// Does this run ask for geometry at all? False with no source attached, in
    /// which case the plan is empty and is never delivered.
    bool asksForGeometry() const { return !sites.empty(); }
};

inline char const *toString(GeometryCadence cadence)
{
    switch (cadence)
    {
    case GeometryCadence::EverySolve: return "EverySolve";
    case GeometryCadence::AtOutput: return "AtOutput";
    case GeometryCadence::OncePerRun: return "OncePerRun";
    }
    return "?";
}

#endif // GEOMETRYPLAN_HPP

// The geometry plan (GeometryPlan.hpp): every point a geometry source will be
// asked for geometry at, stated before it is asked.
//
// The counterpart of EvaluationPlan for the other party. A case is handed its
// evaluation plan; a field or equilibrium model is handed this one, and MEQ
// freezes the lines it serves from it. So the plan is only worth having if it is
// both complete and tight: a point the solver asks for and did not announce is
// refused by a model that honours it, and a point announced and never used is a
// line the model froze and pays for on every Solve.
//
// This file owns the plan itself -- that it is a function of the configuration
// and nothing else, and that it lists what each tier is actually asked at.
// GeometryPlanTests' every_geometry_call_is_announced owns the other half.

#include <boost/test/unit_test.hpp>

#include <Eigen/Core>
#include <Eigen/Dense>

#include "CapturedOutput.hpp"
#include "MMSHarness.hpp"
#include "ManufacturedFields.hpp"
#include "../../EquilibriumModel.hpp"
#include "../../FieldModelEquilibrium.hpp"
#include "../../GeometryPlan.hpp"
#include "../../SystemSolver.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

using namespace mms;

namespace
{

/// The smallest equilibrium model that satisfies ManufacturedGeometricDiffusion:
/// psi = Int u dx by the weights it is handed, g = 1 + psi c(x). Tier 0 -- it
/// overrides no response, so the solver differences one.
class PlanEquilibrium : public EquilibriumModel
{
public:
    PlanEquilibrium()
        : EquilibriumModel({.geometry = {{"g", "metric factor multiplying the diffusivity", "1"}},
                            .label = "x",
                            .name = "Plan"})
    {
    }

    struct Answer : public Equilibrium
    {
        double psi = 0.0;
    };

    std::unique_ptr<Equilibrium> Solve(GlobalState const &states, std::vector<Position> const &,
                                       Vector const &weights, Time, Equilibrium const *) override
    {
        log.push_back("solve");
        auto a = std::make_unique<Answer>();
        for (Index j = 0; j < weights.size(); ++j)
            a->psi += weights(j) * states[j].u(0);
        return a;
    }

    void prepareGeometry(std::shared_ptr<const GeometryPlan> plan) override
    {
        log.push_back("prepare");
        plans.push_back(*plan);
    }

    void Geometry(MatrixRef g, Equilibrium const &e, std::vector<Position> const &points) override
    {
        asked.push_back(points);
        auto const &a = dynamic_cast<Answer const &>(e);
        for (size_t j = 0; j < points.size(); ++j)
            g(0, static_cast<Eigen::Index>(j)) = 1.0 + a.psi * manufacturedC(points[j]);
    }

    // What ManufacturedGeometricDiffusion needs of a model to build its source.
    Vector fieldExact(Time t) const { return Vector::Constant(1, manufacturedPsiExact(t)); }
    Value geometryExact(Position x, Time t) const { return 1.0 + manufacturedPsiExact(t) * manufacturedC(x); }
    Value dGeometryExact_dx(Position x, Time t) const
    {
        return -manufacturedPsiExact(t) * M_PI * std::sin(M_PI * x);
    }

    /// "prepare" and "solve", in the order they happened.
    std::vector<std::string> log;
    std::vector<GeometryPlan> plans;
    /// Every Geometry call's points, in order.
    std::vector<std::vector<Position>> asked;
};

/// A model that serves the output itself, as MEQ does from its snapshot:
/// overrides OutputGeometry and counts the calls, leaving the work to the base
/// default so the values written are the same ones.
class OutputtingEquilibrium : public PlanEquilibrium
{
public:
    void OutputGeometry(MatrixRef out, Equilibrium const &e, std::vector<Position> const &points,
                        std::vector<Index> const &slots) override
    {
        ++outputCalls;
        outputPoints.push_back(points);
        EquilibriumModel::OutputGeometry(out, e, points, slots);
    }

    int outputCalls = 0;
    std::vector<std::vector<Position>> outputPoints;
};

/// Tier 2: the manufactured field model, recording where it is asked. Its
/// Geometry is pointwise, so each call is one point.
class RecordingField : public ManufacturedField
{
public:
    void Geometry(VectorRef out, Vector const &psi, Position x, Time t) override
    {
        asked.push_back({x});
        ManufacturedField::Geometry(out, psi, x, t);
    }

    void prepareGeometry(std::shared_ptr<const GeometryPlan> plan) override { plans.push_back(*plan); }

    std::vector<std::vector<Position>> asked;
    std::vector<GeometryPlan> plans;
};

/// The same, counting the batched output hook as well, for the tier-0 wrapper.
class ForwardingField : public RecordingField
{
public:
    void OutputGeometry(MatrixRef out, Vector const &psi, std::vector<Position> const &points,
                        std::vector<Index> const &slots, Time t) override
    {
        ++outputCalls;
        RecordingField::OutputGeometry(out, psi, points, slots, t);
    }

    int outputCalls = 0;
};

/// Both directions, which is the whole value of a plan.
///
/// Complete: every point the solver asked at was announced, at one cadence or
/// the other -- a model that honours the plan refuses anything else, so an
/// unannounced ask is a run that fails rather than a run that is slightly
/// slower. Tight: every point announced for every Solve was in fact asked for,
/// because a set a model freezes and is never asked for is a cost it carries on
/// every Solve for nothing.
///
/// The AtOutput half is deliberately not required to be used: a run can end
/// without writing a slice, and the output points are a promise about what may
/// be asked rather than what will be.
void checkEveryAskIsAnnounced(GeometryPlan const &plan,
                              std::vector<std::vector<Position>> const &asked,
                              std::string const &label)
{
    BOOST_TEST_REQUIRE(!asked.empty(), label << ": nothing asked for geometry at all");

    for (std::vector<Position> const &call : asked)
        for (Position x : call)
            BOOST_TEST((plan.covers(x, GeometryCadence::EverySolve) ||
                        plan.covers(x, GeometryCadence::AtOutput)),
                       label << ": geometry was asked for at x = " << x
                             << ", which the plan does not announce");

    for (Position x : plan.pointsAt(GeometryCadence::EverySolve))
    {
        const bool seen = std::any_of(asked.begin(), asked.end(), [&](std::vector<Position> const &c)
                                      { return std::find(c.begin(), c.end(), x) != c.end(); });
        BOOST_TEST(seen, label << ": x = " << x
                               << " was announced for every Solve and never asked for");
    }
}

constexpr Index nCells = 4, k = 2, nOutputPoints = 11;

/// A tier-0 run: the manufactured coupled problem over PlanEquilibrium.
struct EquilibriumRun
{
    std::unique_ptr<Grid> grid;
    std::shared_ptr<PlanEquilibrium> model;
    std::unique_ptr<ManufacturedGeometricDiffusion<PlanEquilibrium>> problem;
    std::unique_ptr<SystemSolver> sys;
};

struct Options
{
    bool superconvergent = false;
    bool steady = false;
    bool writeGeometry = true;
    // On by default: the AtOutput half of a plan only exists for a run that
    // writes, and these runs write into the build tree as every other test that
    // exercises the output path does.
    bool writeOutput = true;
    bool faceTau = false;
    // Tier 1: the equilibrium coupled through its response, which adds the
    // coupling points to the plan.
    bool reduced = false;
    // Only a PHYSICS_DEBUG build acts on it, and then printOnNodes evaluates
    // geometry at the basis nodes.
    bool writeDebugDatFiles = false;
};

EquilibriumRun makeEquilibriumRun(Options o = {})
{
    EquilibriumRun r;
    r.grid = std::make_unique<Grid>(0.0, 1.0, nCells);
    r.model = std::make_shared<PlanEquilibrium>();
    r.problem = std::make_unique<ManufacturedGeometricDiffusion<PlanEquilibrium>>(*r.model);
    r.sys = std::make_unique<SystemSolver>(*r.grid, k, r.problem.get());
    SystemSolver &sys = *r.sys;
    sys.setTau(1.0);
    sys.setEquilibriumModel(r.model, o.reduced ? SystemSolver::EquilibriumCoupling::Reduced
                                               : SystemSolver::EquilibriumCoupling::Consistent);
    sys.resetCoeffs();
    sys.setInputFile("geometry_plan");
    sys.setOutputCadence(0.5);
    sys.setNOutput(nOutputPoints);
    sys.setInitialTime(0.0);
    sys.setMinStepSize(1e-14);
    sys.setTolerances({1e-10}, 1e-8);
    sys.setWriteOutput(o.writeOutput);
    sys.setWriteDatFile(false);
    sys.setWriteDebugDatFiles(o.writeDebugDatFiles);
    sys.setSuperconvergent(o.superconvergent);
    sys.setWriteGeometry(o.writeGeometry);
    if (o.faceTau)
        sys.setTauScaling(SystemSolver::TauScaling::Diffusive, 1e-3, SystemSolver::TauUpdate::Residual,
                          SystemSolver::TauKappa::Face);
    if (o.steady)
    {
        sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
        sys.setSteadyStateTolerance(1e-9);
    }
    return r;
}

/// The uniform output grid both the slice file and the restart file build
/// (NetCDFIO::initialiseNetCDF and WriteRestartFile build it from nOut the same
/// way), so the plan has to agree with it point for point.
std::vector<Position> expectedOutputGrid(Grid const &grid, size_t nOut)
{
    std::vector<Position> points(nOut);
    for (size_t i = 0; i < nOut; ++i)
        points[i] = grid.lowerBoundary() +
                    static_cast<double>(i) * (grid.upperBoundary() - grid.lowerBoundary()) /
                        static_cast<double>(nOut - 1);
    return points;
}

/// The k+1 basis nodes of every cell, in cell order: DGSoln::getPoints without a
/// solution to ask.
std::vector<Position> basisNodesOf(Grid const &grid, Index degree)
{
    const NodalBasis basis = NodalBasis::getBasis(degree);
    Vector const &nodes = basis.getNodes();
    std::vector<Position> points;
    for (Grid::Index i = 0; i < grid.getNCells(); ++i)
        for (Index j = 0; j < degree + 1; ++j)
            points.push_back(grid[i].fromRef(nodes(j)));
    return points;
}

bool containsAll(std::vector<Position> const &haystack, std::vector<Position> const &needles)
{
    return std::all_of(needles.begin(), needles.end(), [&](Position x)
                       { return std::find(haystack.begin(), haystack.end(), x) != haystack.end(); });
}

} // namespace

BOOST_AUTO_TEST_SUITE(geometry_plan_tests)

// A plan says what the configuration implies and nothing about the run. Four
// plans that must be equal: a fresh solver's, the same solver's after a run, a
// second solver configured the same way, and a steady solve's against a time
// march's. The last is the one with teeth -- EvaluationPlan carries `steady` and
// compares it, because a march evaluates sites a steady solve does not; geometry
// is asked at the same *points* either way, so this plan does not carry it, and
// a model is not told anything when a caller switches between them.
BOOST_AUTO_TEST_CASE(a_geometry_plan_does_not_depend_on_the_run)
{
    EquilibriumRun first = makeEquilibriumRun();
    const GeometryPlan before = first.sys->geometryPlan();

    {
        CapturedOutput quiet;
        first.sys->runSolver(0.1);
    }
    BOOST_TEST((first.sys->geometryPlan() == before));

    EquilibriumRun second = makeEquilibriumRun();
    BOOST_TEST((second.sys->geometryPlan() == before));

    EquilibriumRun steady = makeEquilibriumRun({.steady = true});
    BOOST_TEST((steady.sys->geometryPlan() == before));
}

// What the solver actually asks for, by configuration. Taken from the code that
// asks: physicsNodesAt evaluates geometry at the physics nodes on every residual;
// geometryInputAt evaluates it at the basis nodes as well, but only under
// Superconvergent -- without it the physics nodes *are* the basis nodes and the
// geometry is reused rather than asked for again; and faceStatesAt asks at both
// faces of every cell, but only when the tau scaling evaluates faces.
//
// The negative halves are the point. A plan that listed the basis nodes always,
// or the faces always, would have a model freeze lines it is never asked for.
BOOST_AUTO_TEST_CASE(the_plan_lists_the_points_each_tier_is_asked_at)
{
    const Grid grid(0.0, 1.0, nCells);
    const std::vector<Position> basisNodes = basisNodesOf(grid, k);
    const std::vector<Position> starNodes = Postprocessor::starPointsOn(grid, k);

    {
        EquilibriumRun plain = makeEquilibriumRun();
        const std::vector<Position> every = plain.sys->geometryPlan().pointsAt(GeometryCadence::EverySolve);
        BOOST_TEST(containsAll(every, basisNodes));
        // No face tau, so no face is asked for beyond the ones the basis nodes
        // already cover: the interior faces are not basis nodes at k = 2.
        BOOST_TEST(!plain.sys->geometryPlan().covers(grid[1].x_l, GeometryCadence::EverySolve));
    }

    {
        EquilibriumRun sc = makeEquilibriumRun({.superconvergent = true});
        const std::vector<Position> every = sc.sys->geometryPlan().pointsAt(GeometryCadence::EverySolve);
        BOOST_TEST(containsAll(every, starNodes));
        // And *not* the basis nodes, which is the half that is easy to get
        // wrong and which every_geometry_call_is_announced caught: the only
        // thing that evaluates geometry there is scalarStatesAt, which is
        // reached from ScalarGPrime and the two scalar-constraint sites and so
        // never on a case with no global scalars. Announced here, a model would
        // freeze k+1 lines a cell and never be asked for one of them.
        //
        // The positive half -- scalars *and* Superconvergent, where the basis
        // nodes are announced and asked for -- is in ScalarGeometryTests.cpp,
        // which has the case with both.
        BOOST_TEST(!containsAll(every, basisNodes));
    }

    {
        EquilibriumRun faces = makeEquilibriumRun({.faceTau = true});
        GeometryPlan const plan = faces.sys->geometryPlan();
        for (Index i = 0; i < nCells; ++i)
        {
            BOOST_TEST(plan.covers(grid[i].x_l, GeometryCadence::EverySolve));
            BOOST_TEST(plan.covers(grid[i].x_u, GeometryCadence::EverySolve));
        }
    }
}

// The slice file and the restart file build their own output grids, from the
// same nOut and the same formula. They are the same points, so the plan lists
// one set: a model that froze two would extract everything twice.
BOOST_AUTO_TEST_CASE(the_output_grid_is_listed_once_for_both_files)
{
    EquilibriumRun r = makeEquilibriumRun();
    const std::vector<Position> atOutput = r.sys->geometryPlan().pointsAt(GeometryCadence::AtOutput);
    const std::vector<Position> expected = expectedOutputGrid(*r.grid, nOutputPoints);

    BOOST_TEST(containsAll(atOutput, expected));

    // One site, not two. pointsAt takes the union and would hide a second copy;
    // what matters to a model is how many sets it is asked to stand ready for.
    BOOST_TEST(r.sys->geometryPlan().sitesOf(GeometryCadence::AtOutput).size() == 1u);
    BOOST_TEST(r.sys->geometryPlan().sitesOf(GeometryCadence::AtOutput)[0].points == expected);
}

// A run that writes nothing asks for nothing at the output points, so a model
// freezes nothing for them.
//
// The gate is WriteOutput and not WriteGeometry, which is the opposite of what
// this test first asserted. WriteGeometry off does stop the model's own slots
// being asked for (write_geometry_off_asks_nothing_for_output,
// EquilibriumTests.cpp) -- but it does not stop a *case* reading geometry at
// the output points: AutodiffTransportSystem writes its AuxG by calling
// fillGeometry at each one in turn, through the geometry provider. A Python
// model that refuses what it was not promised found that, by refusing x = 0 on
// a WriteGeometry = false run.
BOOST_AUTO_TEST_CASE(write_output_off_leaves_the_output_points_out)
{
    EquilibriumRun off = makeEquilibriumRun({.writeOutput = false});
    BOOST_TEST(off.sys->geometryPlan().pointsAt(GeometryCadence::AtOutput).empty());

    // ...and the EverySolve half is untouched by it.
    EquilibriumRun on = makeEquilibriumRun();
    BOOST_TEST((off.sys->geometryPlan().pointsAt(GeometryCadence::EverySolve) ==
                on.sys->geometryPlan().pointsAt(GeometryCadence::EverySolve)));

    // And the finding itself, pinned: WriteGeometry alone does not take them
    // out, because the case can still ask there.
    EquilibriumRun slotsOff = makeEquilibriumRun({.writeGeometry = false});
    BOOST_TEST(!slotsOff.sys->geometryPlan().pointsAt(GeometryCadence::AtOutput).empty());
}


// ------------------------------------------------------ delivery to the model --

// The point of announcing: before, not after. A model that freezes its lines
// from the plan has to be handed it before the first call it is expected to
// serve, which is the first Solve of the run.
BOOST_AUTO_TEST_CASE(the_plan_reaches_the_model_before_its_first_solve)
{
    EquilibriumRun r = makeEquilibriumRun();
    {
        CapturedOutput quiet;
        r.sys->runSolver(0.1);
    }

    BOOST_TEST_REQUIRE(!r.model->log.empty());
    BOOST_TEST(r.model->log.front() == "prepare");
    BOOST_TEST_REQUIRE(r.model->plans.size() == 1u);
    BOOST_TEST((r.model->plans[0] == r.sys->geometryPlan()));
}

// Offered on every run, delivered only when it differs -- deliverEvaluationPlan's
// bargain, for the same reason: a model that rebuilds its session on being told
// should not rebuild it for an identical plan.
BOOST_AUTO_TEST_CASE(a_model_is_told_once_per_change)
{
    EquilibriumRun r = makeEquilibriumRun();
    {
        CapturedOutput quiet;
        r.sys->runSolver(0.1);
        r.sys->runSolver(0.1);
    }
    BOOST_TEST(r.model->plans.size() == 1u);

    // A solver at another degree is another plan: different nodes, so the model
    // is told. A second case instance, because the *case*'s RegridPolicy is
    // Fixed and it may not be evaluated on two discretisations -- which is the
    // evaluation plan's rule and nothing to do with this one. One model, two
    // cases, two solvers.
    EquilibriumRun other = makeEquilibriumRun();
    auto finerProblem = std::make_unique<ManufacturedGeometricDiffusion<PlanEquilibrium>>(*other.model);
    SystemSolver finer(*other.grid, k + 1, finerProblem.get());
    finer.setTau(1.0);
    finer.setEquilibriumModel(other.model);
    finer.resetCoeffs();
    finer.setInputFile("geometry_plan_finer");
    finer.setOutputCadence(0.5);
    finer.setNOutput(nOutputPoints);
    finer.setInitialTime(0.0);
    finer.setMinStepSize(1e-14);
    finer.setTolerances({1e-10}, 1e-8);
    finer.setWriteOutput(false);
    finer.setWriteDatFile(false);
    {
        CapturedOutput quiet;
        other.sys->runSolver(0.1);
        finer.runSolver(0.1);
    }
    BOOST_TEST(other.model->plans.size() == 2u);
}

// The RF_cellwise rule: delivery reads no state and the hook writes none of the
// solver's, so a reused solver is still bit for bit a fresh one.
BOOST_AUTO_TEST_CASE(delivery_leaves_a_reused_solver_bit_for_bit)
{
    EquilibriumRun fresh = makeEquilibriumRun();
    EquilibriumRun reused = makeEquilibriumRun();
    {
        CapturedOutput quiet;
        fresh.sys->runSolver(0.2);
        reused.sys->runSolver(0.2);
        reused.sys->runSolver(0.2);
    }
    for (double x : {0.1, 0.3, 0.5, 0.7, 0.9})
        BOOST_TEST(fresh.sys->getSolution().u(0)(x) == reused.sys->getSolution().u(0)(x),
                   boost::test_tools::tolerance(0.0));
}


// --------------------------------------------- the plan against what happens --

// The test the plan exists for. EvaluationPlanTests' method, for the other
// party: record every point the solver asks a geometry source at, over the
// configurations that move the point sets, and require both directions.
//
// A geometry call the solver makes and geometryPlanFor does not list fails the
// first half; a set listed and dropped from the solver fails the second.
BOOST_AUTO_TEST_CASE(every_geometry_call_is_announced)
{
    for (bool superconvergent : {false, true})
        for (bool faceTau : {false, true})
            for (bool writeOutput : {false, true})
                for (bool steady : {false, true})
                {
                    // WriteDebugDatFiles is on throughout: in a PHYSICS_DEBUG
                    // build it adds printOnNodes' basis-node evaluation, which
                    // nothing else in the matrix reaches, and in an ordinary
                    // build it changes nothing.
                    const std::string label =
                        std::string("tier 0") + (superconvergent ? " sc" : "") +
                        (faceTau ? " faceTau" : "") + (writeOutput ? " output" : "") +
                        (steady ? " steady" : " march");

                    EquilibriumRun r = makeEquilibriumRun({.superconvergent = superconvergent,
                                                           .steady = steady,
                                                           .writeOutput = writeOutput,
                                                           .faceTau = faceTau,
                                                           .writeDebugDatFiles = true});
                    const GeometryPlan plan = r.sys->geometryPlan();
                    {
                        CapturedOutput quiet;
                        r.sys->runSolver(0.1);
                    }
                    checkEveryAskIsAnnounced(plan, r.model->asked, label);
                }
}

// Tier 1 adds the coupling points, which no other configuration reaches: the
// response is differenced, so the model is asked at the input points as well as
// the geometry points, and the plan has to say so.
BOOST_AUTO_TEST_CASE(a_reduced_equilibrium_is_asked_only_where_the_plan_says)
{
    for (bool superconvergent : {false, true})
    {
        EquilibriumRun r = makeEquilibriumRun({.superconvergent = superconvergent, .reduced = true});
        const GeometryPlan plan = r.sys->geometryPlan();
        {
            CapturedOutput quiet;
            r.sys->runSolver(0.1);
        }
        checkEveryAskIsAnnounced(plan, r.model->asked, superconvergent ? "tier 1 sc" : "tier 1");
    }
}

// The same, at tier 2, where geometry is a function of psi and the solver asks
// point by point.
BOOST_AUTO_TEST_CASE(a_field_model_is_asked_only_where_the_plan_says)
{
    for (bool superconvergent : {false, true})
    {
        Grid grid(0.0, 1.0, nCells);
        auto model = std::make_shared<RecordingField>();
        ManufacturedGeometricDiffusion<RecordingField> problem(*model);
        SystemSolver sys(grid, k, &problem);
        sys.setTau(1.0);
        sys.setSuperconvergent(superconvergent);
        sys.setFieldModel(model);
        sys.resetCoeffs();
        sys.setInputFile("geometry_plan_field");
        sys.setOutputCadence(0.5);
        sys.setNOutput(nOutputPoints);
        sys.setInitialTime(0.0);
        sys.setMinStepSize(1e-14);
        sys.setTolerances({1e-10}, 1e-8);
        sys.setWriteOutput(true);
        sys.setWriteDatFile(false);

        const GeometryPlan plan = sys.geometryPlan();
        {
            CapturedOutput quiet;
            sys.runSolver(0.1);
        }
        BOOST_TEST_REQUIRE(model->plans.size() == 1u);
        checkEveryAskIsAnnounced(plan, model->asked,
                                 superconvergent ? "tier 2 sc" : "tier 2");

        // And the output cache's key covers psi. A field model's geometry is a
        // function of psi alone, which lives past lambda and the scalars: a key
        // built from the cell blocks -- the right key for an equilibrium, and
        // the tempting one to copy -- would exclude the whole of what the
        // answer depends on, and two writes at one time would silently share
        // the first one's geometry.
        const std::vector<Position> pts{0.25, 0.75};
        const Matrix before = sys.geometryForOutput(sys.yJac, 0.1, pts);
        sys.yJac.Field(0) += 1.0;
        const Matrix after = sys.geometryForOutput(sys.yJac, 0.1, pts);
        BOOST_TEST((before - after).cwiseAbs().maxCoeff() > 0.0,
                   "the output geometry did not change when psi did");
    }
}


// A tier-2 model wrapped as a tier-0 equilibrium is still the run's geometry
// source, and the hooks FieldModelEquilibrium does not override are the hooks
// its FieldModel never hears about. Both matter: without prepareGeometry the
// plan never reaches the model it was computed for, so a model that freezes
// what it serves freezes nothing and may refuse the first point it is asked
// at; without OutputGeometry the wrapper's inherited default asks Geometry for
// every slot at every output point, which is the cost the batched hook exists
// to remove, and the model's own override is silently bypassed.
BOOST_AUTO_TEST_CASE(a_wrapped_field_model_hears_the_plan_and_the_output_hook)
{
    Grid grid(0.0, 1.0, nCells);
    auto field = std::make_shared<ForwardingField>();
    ManufacturedGeometricDiffusion<ForwardingField> problem(*field);
    SystemSolver sys(grid, k, &problem);
    sys.setTau(1.0);
    sys.setEquilibriumModel(std::make_shared<FieldModelEquilibrium>(field),
                            SystemSolver::EquilibriumCoupling::Consistent);
    sys.resetCoeffs();
    sys.setInputFile("geometry_plan_wrapped");
    sys.setOutputCadence(0.5);
    sys.setNOutput(nOutputPoints);
    sys.setInitialTime(0.0);
    sys.setMinStepSize(1e-14);
    sys.setTolerances({1e-10}, 1e-8);
    sys.setWriteOutput(true);
    sys.setWriteDatFile(false);

    const GeometryPlan plan = sys.geometryPlan();
    {
        CapturedOutput quiet;
        sys.runSolver(0.1);
    }

    BOOST_TEST(field->plans.size() == 1u,
               "the wrapped field model was never handed the geometry plan");
    BOOST_TEST(field->outputCalls > 0,
               "the output path never reached the wrapped model's OutputGeometry");
    checkEveryAskIsAnnounced(plan, field->asked, "tier 0 wrapping a field model");
}


// --------------------------------------------------------- the output hook --

// One call per write, at every output point together, through a hook distinct
// from Geometry -- because a model that can serve points the residual never
// visits (MEQ, from its session's snapshot) must be able to say so, and a
// model that cannot must be able to keep today's behaviour.
BOOST_AUTO_TEST_CASE(output_asks_output_geometry_once_a_slice)
{
    auto model = std::make_shared<OutputtingEquilibrium>();
    Grid grid(0.0, 1.0, nCells);
    ManufacturedGeometricDiffusion<OutputtingEquilibrium> problem(*model);
    SystemSolver sys(grid, k, &problem);
    sys.setTau(1.0);
    sys.setEquilibriumModel(model);
    sys.resetCoeffs();
    sys.setInputFile("geometry_output_once");
    sys.setOutputCadence(0.05);
    sys.setNOutput(nOutputPoints);
    sys.setInitialTime(0.0);
    sys.setMinStepSize(1e-14);
    sys.setTolerances({1e-10}, 1e-8);
    sys.setWriteOutput(true);
    sys.setWriteDatFile(false);

    const std::vector<Position> expected = expectedOutputGrid(grid, nOutputPoints);
    {
        CapturedOutput quiet;
        sys.runSolver(0.1);
    }

    BOOST_TEST_REQUIRE(model->outputCalls > 0);
    for (std::vector<Position> const &call : model->outputPoints)
        BOOST_TEST(call == expected, "an output call did not get the whole grid at once");
}

// The default is what the output path does now, so a model that overrides
// nothing is written exactly as it was. This is the half the cmp check against
// main rests on.
BOOST_AUTO_TEST_CASE(a_model_without_output_geometry_is_written_as_before)
{
    EquilibriumRun r = makeEquilibriumRun();
    {
        CapturedOutput quiet;
        r.sys->runSolver(0.1);
    }

    // The default's answer at the output points, against Geometry's own, at the
    // state the run ended on.
    const std::vector<Position> points = expectedOutputGrid(*r.grid, nOutputPoints);
    const Matrix throughGeometry = r.sys->geometryAt(r.sys->getSolution(), points, 0.1);
    const Matrix throughOutput = r.sys->geometryForOutput(r.sys->getSolution(), 0.1, points);
    BOOST_TEST_REQUIRE(throughOutput.rows() == throughGeometry.rows());
    BOOST_TEST_REQUIRE(throughOutput.cols() == throughGeometry.cols());
    for (Eigen::Index i = 0; i < throughGeometry.rows(); ++i)
        for (Eigen::Index j = 0; j < throughGeometry.cols(); ++j)
            BOOST_TEST(throughOutput(i, j) == throughGeometry(i, j), boost::test_tools::tolerance(0.0));
}

// The restart file is written at the state and time of the last slice, on the
// same grid. Two writes, one call: a model that pays to extract 301 lines
// should pay once.
BOOST_AUTO_TEST_CASE(the_restart_file_and_the_slice_share_one_call)
{
    auto model = std::make_shared<OutputtingEquilibrium>();
    Grid grid(0.0, 1.0, nCells);
    ManufacturedGeometricDiffusion<OutputtingEquilibrium> problem(*model);
    SystemSolver sys(grid, k, &problem);
    sys.setTau(1.0);
    sys.setEquilibriumModel(model);
    sys.resetCoeffs();
    sys.setInputFile("geometry_output_restart");
    sys.setOutputCadence(0.1);
    sys.setNOutput(nOutputPoints);
    sys.setInitialTime(0.0);
    sys.setMinStepSize(1e-14);
    sys.setTolerances({1e-10}, 1e-8);
    sys.setWriteOutput(true);
    sys.setWriteDatFile(false);

    {
        CapturedOutput quiet;
        sys.runSolver(0.2);
    }

    // t0 and two output times, and a restart at the last of them: four writes,
    // three states.
    BOOST_TEST(model->outputCalls == 3);
}

BOOST_AUTO_TEST_SUITE_END()

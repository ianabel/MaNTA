// A case that forms its initial state from the geometry (GEOMETRY-IO-PLAN.md D5).
//
// The chicken-and-egg this exists for: the geometry is a function of the
// transport state, and a mirror's initial condition is naturally a *physical*
// profile -- n_i(x), not the content V'(x) n_i(x) that MaNTA evolves -- so
// neither the state nor the geometry can be formed first. The way out is that
// the profile depends on neither: the case gives n(x), the model solves its
// equilibrium from that, and the case forms u0 = V' n on the result.
//
// What is pinned here, and what each check would miss without the others:
//
//  * That u0 is the closed form *at the basis nodes*, to round-off. The basis
//    is nodal, so this path interpolates where the pointwise path L2-projects,
//    and the two give different coefficients for any u0 outside P_k. A test
//    that only checked u0 at a few interior points would pass with either, and
//    the point of the opt-in is that they differ.
//  * That the state is formed on the *initial equilibrium*, not on a geometry
//    solved from a state that does not exist yet. The fixture's geometry is a
//    function of the equilibrium's scale, and the initial equilibrium's scale
//    comes from the profile while every later one comes from the content, so
//    the two are different numbers rather than coincidentally equal.
//  * That the initial equilibrium becomes the first Solve's warm start, and
//    that it never satisfies a cache lookup -- it is not the equilibrium of
//    the state that was formed, so serving it as one would be a wrong geometry
//    reported as a cached hit.
//  * That t0 reaches every hook. A run from t0 = 0.25 that silently formed its
//    initial state at t = 0 is the RF_cellwise defect in another place.
//  * That a restart makes none of these calls: the file holds the state.
//  * That a reused solver matches a fresh one bit for bit, which is what says
//    the initial equilibrium is a function of its arguments and not of the
//    model's history.
//  * The plan: the basis nodes announced at OncePerRun, the InitialState site
//    listed, and the Gauss-point projection site *gone* -- a case that compiles
//    for what it is announced must not be announced points nothing visits.
//  * The Picard loop: that it converges, that it is off by default, that a
//    steady solve takes none, and that a non-contracting loop stops and warns.
#include <boost/test/unit_test.hpp>

#include <Eigen/Core>
#include <Eigen/Dense>

#include "CapturedOutput.hpp"
#include "ManufacturedFields.hpp"
#include "../../EquilibriumModel.hpp"
#include "../../SystemSolver.hpp"
#include "../../Types.hpp"

#include <nvector/nvector_serial.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace
{

using std::numbers::pi;

// ------------------------------------------------------------ the physics --

/// The case's physical profile: what it knows before it has any geometry.
double profileN(Position x) { return 1.0 + 0.3 * std::sin(pi * x); }

/// The fixture's metric factor, given an equilibrium's scale. Linear in x so
/// that g is not in P_0 and the interpolation is not trivially the projection.
///
/// `gain` is what makes the Picard map a contraction or not: the map is
/// s -> mean(n) + gain * s * mean(x n), so gain * mean(x n) is its multiplier.
/// At 0.2 that is about 0.15 and the loop converges in a few passes; at 2.0 it
/// is about 1.5 and each pass moves the state further than the last.
double metric(double scale, Position x, double gain = 0.2) { return 1.0 + gain * scale * x; }

/// The equilibrium: one number, which the geometry is a function of.
struct FixtureEquilibrium : public Equilibrium
{
    double scale = 0.0;
};

double scaleOf(Equilibrium const &e) { return dynamic_cast<FixtureEquilibrium const &>(e).scale; }

/*
    The model.

    Its two solves are deliberately different functions:

      * InitialEquilibrium's scale is the mean of the case's profile, which
        exists before any transport state does.
      * Solve's is the mean of the *content*, u = g n, which is larger.

    So "formed on the initial equilibrium" and "formed on a solve of the state"
    are different numbers, and a test cannot pass by accident.
*/
class ProfileEquilibrium : public EquilibriumModel
{
public:
    explicit ProfileEquilibrium(double gain = 0.2) : EquilibriumModel(buildSpec()), gain(gain) {}

    double gain;

    static EquilibriumSpec buildSpec()
    {
        EquilibriumSpec s;
        s.geometry = {{"Vp", "the fixture metric factor", "1"}};
        s.label = "x";
        s.name = "ProfileFixture";
        return s;
    }

    /// What InitialEquilibrium was handed, recorded for the t0 and restart
    /// checks.
    struct InitialCall
    {
        std::vector<std::string> names;
        Index points = 0;
        double weightSum = 0.0;
        Time t = -1.0;
    };
    std::vector<InitialCall> initialCalls;

    /// Whether the first Solve of the run was handed a warm start, and what it
    /// held. -1 means "no warm start"; the cache seeds this and nothing else
    /// can, because no Solve has returned yet.
    std::vector<double> warmSeen;

    std::unique_ptr<Equilibrium> InitialEquilibrium(InitialProfiles const &profiles,
                                                    std::vector<Position> const &points,
                                                    Vector const &weights, Time t) override
    {
        initialCalls.push_back({profiles.names, static_cast<Index>(points.size()), weights.sum(), t});
        auto e = std::make_unique<FixtureEquilibrium>();
        e->scale = profiles.empty() ? 0.0 : profiles["n"].mean();
        return e;
    }

    std::unique_ptr<Equilibrium> Solve(GlobalState const &states, std::vector<Position> const &,
                                       Vector const &, Time, Equilibrium const *warm) override
    {
        warmSeen.push_back(warm ? scaleOf(*warm) : -1.0);
        auto e = std::make_unique<FixtureEquilibrium>();
        e->scale = states.Variable().row(0).mean();
        return e;
    }

    void Geometry(MatrixRef out, Equilibrium const &e, std::vector<Position> const &points) override
    {
        const double scale = scaleOf(e);
        for (size_t j = 0; j < points.size(); ++j)
            out(0, static_cast<Eigen::Index>(j)) = metric(scale, points[j], gain);
    }

    void forget()
    {
        initialCalls.clear();
        warmSeen.clear();
    }
};

/*
    The case: one variable, the content u = Vp * n.

    Pure diffusion with a Dirichlet end at each wall, so the run is well posed;
    what is under test is the initial condition, not the march.
*/
class ContentDiffusion : public TransportSystem
{
public:
    explicit ContentDiffusion(bool formsFromGeometry = true)
        : TransportSystem({.variables = {{"u", "the content", "", BoundaryKind::Dirichlet,
                                          BoundaryKind::Dirichlet}},
                           .readsGeometry = true,
                           .geometryDerivatives = GeometryDerivatives::Differenced,
                           .initialStateReadsGeometry = formsFromGeometry})
    {
    }

    /// What InitialProfilesAt and InitialState were handed.
    mutable std::vector<Time> profileTimes;
    mutable std::vector<Time> stateTimes;
    mutable std::vector<Index> stateGeometryRows;
    mutable std::vector<double> stateFirstSlot;
    void forget() const
    {
        profileTimes.clear();
        stateTimes.clear();
        stateGeometryRows.clear();
        stateFirstSlot.clear();
    }

    InitialProfiles InitialProfilesAt(std::vector<Position> const &points, Time t) const override
    {
        profileTimes.push_back(t);
        InitialProfiles p;
        p.names = {"n"};
        p.values.resize(1, static_cast<Eigen::Index>(points.size()));
        for (size_t j = 0; j < points.size(); ++j)
            p.values(0, static_cast<Eigen::Index>(j)) = profileN(points[j]);
        return p;
    }

    void InitialState(GlobalState &out, GlobalState const &at, std::vector<Position> const &points,
                      Time t) const override
    {
        stateTimes.push_back(t);
        stateGeometryRows.push_back(static_cast<Index>(at.GeometryMatrix().rows()));
        stateFirstSlot.push_back(at.GeometryMatrix().rows() > 0 ? at.GeometryMatrix()(0, 0) : -1.0);
        for (size_t j = 0; j < points.size(); ++j)
        {
            const Eigen::Index c = static_cast<Eigen::Index>(j);
            // With no geometry the case still has an initial guess: the bare
            // profile. That is the contract -- one initial-condition path
            // whatever the case is coupled to.
            const double g = at.GeometryMatrix().rows() > 0 ? at.GeometryMatrix()(0, c) : 1.0;
            out.Variable()(0, c) = g * profileN(points[j]);
        }
    }

    Value SigmaFn(Index, const State &s, Position, Time) override { return s.q(0); }
    Value Sources(Index, const State &, Position, Time) override { return 0.0; }
    void dSigmaFn_du(Index, VectorRef out, const State &, Position, Time) override { out.setZero(); }
    void dSigmaFn_dq(Index, VectorRef out, const State &, Position, Time) override
    {
        out.setZero();
        out(0) = 1.0;
    }
    void dSources_du(Index, VectorRef out, const State &, Position, Time) override { out.setZero(); }
    void dSources_dq(Index, VectorRef out, const State &, Position, Time) override { out.setZero(); }
    void dSources_dsigma(Index, VectorRef out, const State &, Position, Time) override
    {
        out.setZero();
    }

    // The pointwise guess, which this case still owes whatever else it
    // declares, and which the non-geometry control uses.
    Value InitialValue(Index, Position x) const override { return profileN(x); }
    Value InitialDerivative(Index, Position x) const override { return 0.3 * pi * std::cos(pi * x); }

    Value LowerBoundary(Index, Time) const override { return profileN(0.0); }
    Value UpperBoundary(Index, Time) const override { return profileN(1.0); }
};

/// A field model whose psi0 is formed from the case's profile: the tier-2 half
/// of stage 2, where psi has its own initial value and the geometry follows
/// from it without any transport state at all.
class ProfileField : public ManufacturedField
{
public:
    std::vector<double> psi0Seen;
    std::vector<Time> profileTimes;

    void InitialFieldFromProfiles(VectorRef out, InitialProfiles const &profiles,
                                  std::vector<Position> const &, Vector const &, Time t) override
    {
        profileTimes.push_back(t);
        out(0) = profiles.empty() ? 0.0 : 0.5 * profiles["n"].mean();
        psi0Seen.push_back(out(0));
    }
};

// ------------------------------------------------------------- the harness --

/// Declaration order is load bearing: the N_Vectors are freed before
/// ~SystemSolver frees their SUNContext.
struct Harness
{
    Harness() = default;
    Harness(Harness const &) = delete;
    Harness &operator=(Harness const &) = delete;
    ~Harness()
    {
        for (N_Vector v : {Y, dYdt})
            if (v)
                N_VDestroy(v);
    }

    std::unique_ptr<ContentDiffusion> problem;
    std::shared_ptr<ProfileEquilibrium> model;
    std::shared_ptr<ProfileField> field;
    std::unique_ptr<Grid> grid;
    std::unique_ptr<SystemSolver> sys;
    N_Vector Y = nullptr, dYdt = nullptr;
};

constexpr Index N_CELLS = 4;
constexpr Index K = 3;

/// The basis nodes, cell-major: what the solver announces and asks at.
std::vector<Position> nodesOf(Grid const &grid, Index k)
{
    const NodalBasis basis = NodalBasis::getBasis(k);
    Vector const &nodes = basis.getNodes();
    std::vector<Position> out;
    for (Index i = 0; i < static_cast<Index>(grid.getNCells()); ++i)
        for (Index j = 0; j < k + 1; ++j)
            out.push_back(grid[i].fromRef(nodes(j)));
    return out;
}

enum class Attach
{
    Equilibrium,
    Field,
    Nothing,
};

std::unique_ptr<Harness> build(Attach attach, Time t0 = 0.0, bool formsFromGeometry = true,
                               Index passes = 0, double gain = 0.2)
{
    auto h = std::make_unique<Harness>();
    h->problem = std::make_unique<ContentDiffusion>(formsFromGeometry);
    h->grid = std::make_unique<Grid>(0.0, 1.0, N_CELLS);
    h->sys = std::make_unique<SystemSolver>(*h->grid, K, h->problem.get());
    h->sys->setTau(0.75);
    h->sys->setInitialTime(t0);
    h->sys->setInitialGeometryIterations(passes);
    if (attach == Attach::Equilibrium)
    {
        h->model = std::make_shared<ProfileEquilibrium>(gain);
        h->sys->setEquilibriumModel(h->model, SystemSolver::EquilibriumCoupling::Consistent);
    }
    else if (attach == Attach::Field)
    {
        h->field = std::make_shared<ProfileField>();
        h->sys->setFieldModel(h->field);
    }
    return h;
}

/// Form the initial condition, as initialize() does.
void formInitialState(Harness &h)
{
    h.sys->resetCoeffs();
    h.sys->initialiseMatrices();
    const size_t dof = h.sys->getSolution().getDoF();
    h.Y = N_VNew_Serial(static_cast<sunindextype>(dof), h.sys->ctx);
    h.dYdt = N_VClone(h.Y);
    N_VConst(0.0, h.Y);
    N_VConst(0.0, h.dYdt);
    h.sys->setInitialConditions(h.Y, h.dYdt);
}

/// u's nodal coefficients, cell-major: on a nodal basis these *are* the values
/// at the basis nodes.
std::vector<double> contentsOf(Harness const &h)
{
    DGSoln y(h.sys->nVars, *h.grid, K, N_VGetArrayPointer(h.Y), h.sys->nScalars, h.sys->nAux,
             h.sys->getFieldDOF());
    std::vector<double> out;
    for (Index cell = 0; cell < N_CELLS; ++cell)
        for (Index j = 0; j < K + 1; ++j)
            out.push_back(y.u(0).getCoeff(cell).second(j));
    return out;
}

} // namespace

BOOST_AUTO_TEST_SUITE(initial_geometry_tests)

// The closed form, at the nodes, to round-off.
//
// scale0 is the mean of the profile at the basis nodes, which is what the
// model's InitialEquilibrium forms, and u0 = metric(scale0, x) * n(x). Every
// later equilibrium is solved from the *content* and has a larger scale, so a
// state formed on one of those misses this by ~20%, not by round-off.
BOOST_AUTO_TEST_CASE(the_initial_state_is_formed_on_the_initial_equilibrium)
{
    auto h = build(Attach::Equilibrium);
    formInitialState(*h);

    const std::vector<Position> points = nodesOf(*h->grid, K);
    double sum = 0.0;
    for (Position x : points)
        sum += profileN(x);
    const double scale0 = sum / static_cast<double>(points.size());

    const std::vector<double> got = contentsOf(*h);
    BOOST_REQUIRE_EQUAL(got.size(), points.size());

    double worst = 0.0;
    for (size_t j = 0; j < points.size(); ++j)
    {
        const double want = metric(scale0, points[j]) * profileN(points[j]);
        worst = std::max(worst, std::abs(got[j] - want));
    }
    BOOST_TEST_MESSAGE("worst nodal miss = " << worst << " (scale0 = " << scale0 << ")");
    BOOST_CHECK_SMALL(worst, 1e-14);

    // The hook saw one geometry row, and it was the initial equilibrium's --
    // not an empty one, which is what a case with no source would see.
    BOOST_REQUIRE_EQUAL(h->problem->stateGeometryRows.size(), 1u);
    BOOST_CHECK_EQUAL(h->problem->stateGeometryRows[0], 1);
    BOOST_CHECK_CLOSE(h->problem->stateFirstSlot[0], metric(scale0, points[0]), 1e-10);

    // The profiles reached the model by name, at every basis node, with
    // weights that integrate over the unit domain.
    BOOST_REQUIRE_EQUAL(h->model->initialCalls.size(), 1u);
    auto const &call = h->model->initialCalls[0];
    BOOST_REQUIRE_EQUAL(call.names.size(), 1u);
    BOOST_CHECK_EQUAL(call.names[0], "n");
    BOOST_CHECK_EQUAL(call.points, static_cast<Index>(points.size()));
    BOOST_CHECK_CLOSE(call.weightSum, 1.0, 1e-10);
}

// The initial equilibrium is the first Solve's warm start, and it is never
// served as a cache hit.
BOOST_AUTO_TEST_CASE(the_first_solve_is_warm_started_from_the_initial_equilibrium)
{
    auto h = build(Attach::Equilibrium);
    formInitialState(*h);

    const std::vector<Position> points = nodesOf(*h->grid, K);
    double sum = 0.0;
    for (Position x : points)
        sum += profileN(x);
    const double scale0 = sum / static_cast<double>(points.size());

    // A Solve did happen -- the measurement at the end of the initial state
    // takes one -- and it was handed the initial equilibrium.
    BOOST_REQUIRE_GE(h->model->warmSeen.size(), 1u);
    BOOST_CHECK_CLOSE(h->model->warmSeen[0], scale0, 1e-10);

    // And the seeded equilibrium never satisfied a lookup: had it, the solve
    // count would still be zero.
    BOOST_CHECK_GE(h->sys->getEquilibriumSolves() + h->sys->getOutputEquilibriumSolves(), 1);
}

// t0 reaches every hook on the path.
BOOST_AUTO_TEST_CASE(the_initial_state_reaches_t0_not_zero)
{
    auto h = build(Attach::Equilibrium, 0.25);
    formInitialState(*h);

    BOOST_REQUIRE_EQUAL(h->problem->profileTimes.size(), 1u);
    BOOST_CHECK_EQUAL(h->problem->profileTimes[0], 0.25);
    BOOST_REQUIRE_EQUAL(h->problem->stateTimes.size(), 1u);
    BOOST_CHECK_EQUAL(h->problem->stateTimes[0], 0.25);
    BOOST_REQUIRE_EQUAL(h->model->initialCalls.size(), 1u);
    BOOST_CHECK_EQUAL(h->model->initialCalls[0].t, 0.25);
}

// A restart holds the state, so none of these hooks is called.
BOOST_AUTO_TEST_CASE(a_restart_makes_no_initial_profile_or_equilibrium_call)
{
    // The state to restart from: a cold run's.
    auto cold = build(Attach::Equilibrium);
    formInitialState(*cold);
    const size_t dof = cold->sys->getSolution().getDoF();
    std::vector<double> yData(N_VGetArrayPointer(cold->Y), N_VGetArrayPointer(cold->Y) + dof);
    std::vector<double> dyData(dof, 0.0);

    auto h = build(Attach::Equilibrium);
    h->problem->setRestartValues(yData, dyData, *h->grid, K, 0);
    BOOST_REQUIRE(h->problem->isRestarting());
    formInitialState(*h);

    BOOST_CHECK_EQUAL(h->problem->profileTimes.size(), 0u);
    BOOST_CHECK_EQUAL(h->problem->stateTimes.size(), 0u);
    BOOST_CHECK_EQUAL(h->model->initialCalls.size(), 0u);

    // And the state is the file's, to round-off.
    const std::vector<double> want = contentsOf(*cold);
    const std::vector<double> got = contentsOf(*h);
    BOOST_REQUIRE_EQUAL(got.size(), want.size());
    double worst = 0.0;
    for (size_t j = 0; j < got.size(); ++j)
        worst = std::max(worst, std::abs(got[j] - want[j]));
    BOOST_CHECK_SMALL(worst, 1e-12);
}

// A reused solver forms the same initial state as a fresh one, bit for bit:
// what says the initial equilibrium is a function of its arguments and not of
// the model's history.
BOOST_AUTO_TEST_CASE(a_reused_solver_with_an_initial_equilibrium_matches_a_fresh_one_bit_for_bit)
{
    auto fresh = build(Attach::Equilibrium);
    formInitialState(*fresh);
    const std::vector<double> once = contentsOf(*fresh);

    // The same solver again: resetCoeffs, initialiseMatrices and
    // setInitialConditions, with the model's own state carried over.
    auto again = build(Attach::Equilibrium);
    formInitialState(*again);
    N_VConst(0.0, again->Y);
    N_VConst(0.0, again->dYdt);
    again->problem->forget();
    again->sys->setInitialConditions(again->Y, again->dYdt);
    const std::vector<double> twice = contentsOf(*again);

    BOOST_REQUIRE_EQUAL(once.size(), twice.size());
    for (size_t j = 0; j < once.size(); ++j)
        BOOST_CHECK_EQUAL(once[j], twice[j]);
}

// Tier 2: psi0 comes from the profiles, and the state is formed on its
// geometry. No equilibrium model is attached at all.
BOOST_AUTO_TEST_CASE(a_field_model_forms_psi0_from_the_profiles)
{
    auto h = build(Attach::Field);
    formInitialState(*h);

    const std::vector<Position> points = nodesOf(*h->grid, K);
    double sum = 0.0;
    for (Position x : points)
        sum += profileN(x);
    const double psi0 = 0.5 * sum / static_cast<double>(points.size());

    BOOST_REQUIRE_EQUAL(h->field->psi0Seen.size(), 1u);
    BOOST_CHECK_CLOSE(h->field->psi0Seen[0], psi0, 1e-10);
    BOOST_CHECK_EQUAL(h->field->profileTimes[0], 0.0);

    // psi0 reached the solution vector before the geometry was read: the state
    // is formed on ManufacturedField's g(x; psi0) = 1 + psi0 cos(pi x).
    DGSoln y(h->sys->nVars, *h->grid, K, N_VGetArrayPointer(h->Y), h->sys->nScalars, h->sys->nAux,
             h->sys->getFieldDOF());
    BOOST_CHECK_CLOSE(y.Field(0), psi0, 1e-10);

    const std::vector<double> got = contentsOf(*h);
    double worst = 0.0;
    for (size_t j = 0; j < points.size(); ++j)
    {
        const double want = (1.0 + psi0 * std::cos(pi * points[j])) * profileN(points[j]);
        worst = std::max(worst, std::abs(got[j] - want));
    }
    BOOST_TEST_MESSAGE("tier 2: worst nodal miss = " << worst);
    BOOST_CHECK_SMALL(worst, 1e-14);
}

// A case with no source still has one initial-condition path: the hook is
// called with empty geometry rows and gives the bare profile.
BOOST_AUTO_TEST_CASE(a_case_with_no_geometry_source_still_forms_its_state_from_the_hook)
{
    auto h = build(Attach::Nothing);
    formInitialState(*h);

    BOOST_REQUIRE_EQUAL(h->problem->stateGeometryRows.size(), 1u);
    BOOST_CHECK_EQUAL(h->problem->stateGeometryRows[0], 0);

    const std::vector<Position> points = nodesOf(*h->grid, K);
    const std::vector<double> got = contentsOf(*h);
    double worst = 0.0;
    for (size_t j = 0; j < points.size(); ++j)
        worst = std::max(worst, std::abs(got[j] - profileN(points[j])));
    BOOST_CHECK_SMALL(worst, 1e-14);
}

// The plan: the basis nodes at OncePerRun, the InitialState site listed, and
// the Gauss-point projection site gone.
BOOST_AUTO_TEST_CASE(the_initial_state_is_listed_in_the_plan)
{
    auto h = build(Attach::Equilibrium);
    const std::vector<Position> points = nodesOf(*h->grid, K);

    const GeometryPlan gplan = h->sys->geometryPlan();
    const std::vector<Position> once = gplan.pointsAt(GeometryCadence::OncePerRun);
    BOOST_REQUIRE_EQUAL(once.size(), points.size());
    std::vector<Position> sorted = points;
    std::sort(sorted.begin(), sorted.end());
    for (size_t j = 0; j < once.size(); ++j)
        BOOST_CHECK_EQUAL(once[j], sorted[j]);

    const EvaluationPlan eplan = h->sys->evaluationPlan();
    BOOST_CHECK(eplan.has(EvaluationKind::InitialState));
    BOOST_CHECK(!eplan.has(EvaluationKind::InitialProjection));

    auto const sites = eplan.sitesOf(EvaluationKind::InitialState);
    BOOST_REQUIRE_EQUAL(sites.size(), 1u);
    BOOST_CHECK_EQUAL(sites[0].pointsPerCell, K + 1);
    BOOST_CHECK_EQUAL(sites[0].points.size(), points.size());
    BOOST_CHECK_EQUAL(sites[0].calls, 1); // no passes asked for

    // A case that does not declare the flag has the plan it always had.
    auto plain = build(Attach::Equilibrium, 0.0, false);
    const EvaluationPlan pplan = plain->sys->evaluationPlan();
    BOOST_CHECK(!pplan.has(EvaluationKind::InitialState));
    BOOST_CHECK(pplan.has(EvaluationKind::InitialProjection));
    BOOST_CHECK(plain->sys->geometryPlan().pointsAt(GeometryCadence::OncePerRun).empty());
}

// The passes are an upper bound in the plan, and the loop stops on
// convergence rather than running them all out.
BOOST_AUTO_TEST_CASE(the_picard_passes_are_an_upper_bound_and_the_loop_stops_early)
{
    auto h = build(Attach::Equilibrium, 0.0, true, 12);

    auto const sites = h->sys->evaluationPlan().sitesOf(EvaluationKind::InitialState);
    BOOST_REQUIRE_EQUAL(sites.size(), 1u);
    BOOST_CHECK_EQUAL(sites[0].calls, 13); // 1 + 12, the bound

    std::string log;
    {
        CapturedOutput capture;
        formInitialState(*h);
        log = capture.text();
    }

    // It converged before the bound: the fixture's map is a contraction, so
    // the loop stops on its own rather than running the plan's bound out.
    BOOST_TEST_MESSAGE("passes taken = " << h->sys->getInitialGeometryPasses());
    BOOST_CHECK_GT(h->sys->getInitialGeometryPasses(), 0);
    BOOST_CHECK_LT(h->sys->getInitialGeometryPasses(), 12);
    BOOST_CHECK(log.find("not contracting") == std::string::npos);

    // One InitialState call per pass, plus pass 0.
    BOOST_CHECK_EQUAL(h->problem->stateTimes.size(),
                      static_cast<size_t>(1 + h->sys->getInitialGeometryPasses()));

    // The state it stopped at is consistent: the geometry of the equilibrium
    // solved from it agrees with the geometry it was formed on, to the loop's
    // tolerance. The last pass's geometry *is* the previous solve's, so this
    // compares the fixed point against itself -- which is the claim.
    const std::vector<Position> points = nodesOf(*h->grid, K);
    const std::vector<double> got = contentsOf(*h);
    double mean = 0.0;
    for (double v : got)
        mean += v;
    mean /= static_cast<double>(got.size());
    double worst = 0.0;
    for (size_t j = 0; j < points.size(); ++j)
        worst = std::max(worst, std::abs(got[j] - metric(mean, points[j]) * profileN(points[j])));
    BOOST_TEST_MESSAGE("fixed-point residual = " << worst);
    BOOST_CHECK_SMALL(worst, 1e-3);
}

// A loop that is not contracting stops and says so, rather than spending every
// pass it was allowed on the most expensive operation in the run.
BOOST_AUTO_TEST_CASE(a_picard_loop_that_is_not_contracting_stops_and_warns)
{
    auto h = build(Attach::Equilibrium, 0.0, true, 12, 2.0);

    std::string log;
    {
        CapturedOutput capture;
        formInitialState(*h);
        log = capture.text();
    }

    BOOST_TEST_MESSAGE("passes taken = " << h->sys->getInitialGeometryPasses());
    BOOST_TEST_MESSAGE(log);
    BOOST_CHECK(log.find("not contracting") != std::string::npos);
    BOOST_CHECK_GT(h->sys->getInitialGeometryPasses(), 0);
    BOOST_CHECK_LT(h->sys->getInitialGeometryPasses(), 12);
}

// A steady solve takes no passes whatever the run asks for: it converges to
// the consistent state regardless, so an inconsistent start costs Newton steps
// and never correctness.
BOOST_AUTO_TEST_CASE(a_steady_solve_takes_no_initial_geometry_passes)
{
    auto h = build(Attach::Equilibrium, 0.0, true, 5);
    h->sys->setSteadyStateTolerance(1e-6);
    h->sys->setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);

    // The plan says so too: the bound is 1 call, pass 0 and no more.
    auto const sites = h->sys->evaluationPlan().sitesOf(EvaluationKind::InitialState);
    BOOST_REQUIRE_EQUAL(sites.size(), 1u);
    BOOST_CHECK_EQUAL(sites[0].calls, 1);

    CapturedOutput capture;
    formInitialState(*h);
    capture.restore();

    BOOST_CHECK_EQUAL(h->sys->getInitialGeometryPasses(), 0);
    BOOST_CHECK_EQUAL(h->problem->stateTimes.size(), 1u);
}

// Off by default: a case that declares the flag and asks for no passes forms
// its state once.
BOOST_AUTO_TEST_CASE(no_passes_are_taken_unless_the_run_asks_for_them)
{
    auto h = build(Attach::Equilibrium);
    formInitialState(*h);
    BOOST_CHECK_EQUAL(h->sys->getInitialGeometryPasses(), 0);
    BOOST_CHECK_EQUAL(h->problem->stateTimes.size(), 1u);
}

BOOST_AUTO_TEST_SUITE_END()

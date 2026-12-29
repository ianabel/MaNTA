// The flux balance: the flux the source needs at each face against the flux the
// case gives there (FluxBalance.cpp), as a measure of a steady solve's error and
// as SteadyStateTest = "FluxBalance".
//
// The case is a stiff one-dimensional transport model in the shape of a
// tokamak's: sigma_hat = x (0.2 + C f(q)) q, with f a smooth critical gradient,
// heated near the axis. Its fluxes come from the source alone when the source is
// fixed, so the true flux is known without a reference; with a source that
// depends on u it is taken from a finer solve.

#include <boost/test/unit_test.hpp>

#include "CapturedOutput.hpp"
#include "EquilibriumModel.hpp"
#include "SystemSolver.hpp"
#include "TransportSystem.hpp"
#include "Types.hpp"

#include <cmath>
#include <filesystem>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace
{

struct CaseOptions
{
    double stiffness = 20.0;
    double feedback = 0.0;    // the source is S(x) (1 + feedback u^2)
    bool zeroFluxAxis = true; // Mixed in d alone; otherwise plain Neumann
    bool dirichletAxis = false;
    double uDependence = 0.0; // the flux is multiplied by 1 + this * u
    bool deadChannel = false; // a second variable with no source and a flat profile
    bool aux = false;         // the source's u^2 carried by an auxiliary variable
    bool geometry = false;    // the flux and the source carry a metric factor
    bool slowAux = false;     // the same constraint cubed, which Newton solves slowly
    bool pinnedChannel = false; // the dead channel held at both ends, from a start that is not flat
    bool nonNegative = false;
    bool mirrored = false; // a slab held at x = 0, its flux of 0.05 given at x = 1
    bool geometricDatum = false; // that flux times the metric there; needs `geometry`
    double exchange = 0.0;    // a second channel heated only by exchange with the first
};

SystemSpec specFor(CaseOptions const &o)
{
    SystemSpec s;
    const BoundaryCondition axis = o.dirichletAxis  ? BoundaryCondition(BoundaryKind::Dirichlet)
                                   : o.zeroFluxAxis ? BoundaryCondition::mixed(0.0, 0.0, 1.0)
                                                    : BoundaryCondition(BoundaryKind::Neumann);
    s.variables = {{"T", "", "", axis, BoundaryKind::Dirichlet}};
    if (o.deadChannel || o.exchange > 0.0)
        s.variables.push_back({"n", "", "",
                               o.pinnedChannel ? BoundaryCondition(BoundaryKind::Dirichlet) : axis,
                               BoundaryKind::Dirichlet});
    if (o.nonNegative)
        s.variables[0].bound = VariableBound::NonNegative;
    if (o.mirrored)
    {
        s.variables[0].lower = BoundaryKind::Dirichlet;
        s.variables[0].upper = BoundaryCondition::mixed(0.0, 0.0, 1.0);
    }
    if (o.aux)
        s.aux = {{"w", "", ""}};
    if (o.geometry)
        s.readsGeometry = true;
    if (o.geometricDatum)
        s.boundaryReadsGeometry = true;
    return s;
}

class StiffCase : public TransportSystem
{
public:
    explicit StiffCase(CaseOptions const &opt) : TransportSystem(specFor(opt)), o(opt) {}

    Value LowerBoundary(Index i, Time) const override
    {
        return o.dirichletAxis ? 1.5 : o.mirrored ? 0.2 : (i == 1 && o.pinnedChannel) ? 0.2 : 0.0;
    }
    // d multiplies the stored sigma, minus the flux.
    Value UpperBoundary(Index, Time) const override { return o.mirrored ? -0.05 : 0.2; }

    Value BoundaryValue(Index i, BoundarySide side, Time t, GeometryView g) const override
    {
        const Value c = side == BoundarySide::Lower ? LowerBoundary(i, t) : UpperBoundary(i, t);
        return o.geometricDatum && side == BoundarySide::Upper ? c * g(0) : c;
    }
    void dBoundaryValue_dGeometry(Index i, BoundarySide side, VectorRef out, Time t, GeometryView) const override
    {
        if (o.geometricDatum && side == BoundarySide::Upper)
            out(0) = UpperBoundary(i, t);
    }

    // A Dirichlet lower end is not an axis: a slab, whose flux does not vanish.
    double metric(const State &s) const { return o.geometry ? s.geom()(0) : 1.0; }
    double area(double x) const { return o.dirichletAxis || o.mirrored ? 1.0 : x; }
    static double softplus(double q, double *d = nullptr)
    {
        const double z = (-q - 1.0) / 0.1;
        if (d)
            *d = 1.0 / (1.0 + std::exp(-z));
        return 0.1 * (z > 0 ? z + std::log1p(std::exp(-z)) : std::log1p(std::exp(z)));
    }
    double heat(double x) const { return 4.0 * x * std::exp(-(x / 0.35) * (x / 0.35)); }

    Value SigmaFn(Index i, const State &s, Position x, Time) override
    {
        ++fluxCalls;
        leastU = std::min(leastU, s.u(0));
        if (x == 0.0 && ++axisCalls == throwAtAxisCall)
            throw std::runtime_error("no flux on the axis");
        return flux(i, metric(s), s.u(i), s.q(i), x);
    }
    double flux(Index i, double g, double u, double q, double x) const
    {
        const double c = (i == 1 && o.deadChannel) ? 0.0 : o.stiffness;
        if (i == 1 && o.pinnedChannel)
            return 0.2 * q;
        if (nanOnAxis && x == 0.0)
            return std::nan("");
        return g * area(x) * (0.2 + c * softplus(q)) * q * (1.0 + o.uDependence * u);
    }
    Value Sources(Index i, const State &s, Position x, Time) override
    {
        ++sourceCalls;
        const double ex = o.exchange > 0.0 ? o.exchange * area(x) * (s.u(0) - s.u(1)) : 0.0;
        if (i == 1)
            return ex;
        const double u2 = o.aux ? s.phi(0) : s.u(0) * s.u(0);
        return metric(s) * heat(x) * (1.0 + o.feedback * u2) - ex;
    }
    void dSigmaFn_dq(Index i, VectorRef v, const State &s, Position x, Time) override
    {
        double d;
        const double q = s.q(i), f = softplus(q, &d);
        const double c = (i == 1 && o.deadChannel) ? 0.0 : o.stiffness;
        v.setZero();
        if (i == 1 && o.pinnedChannel)
        {
            v[1] = 0.2;
            return;
        }
        v[i] = metric(s) * area(x) * (0.2 + c * f - c * d * q) * (1.0 + o.uDependence * s.u(i));
    }
    void dSigmaFn_du(Index i, VectorRef v, const State &s, Position x, Time) override
    {
        const double q = s.q(i);
        v.setZero();
        v[i] = area(x) * (0.2 + o.stiffness * softplus(q)) * q * o.uDependence;
    }
    void dSources_du(Index i, VectorRef v, const State &s, Position x, Time) override
    {
        v.setZero();
        if (i == 0 && !o.aux)
            v[0] = heat(x) * o.feedback * 2.0 * s.u(0);
        if (o.exchange > 0.0)
        {
            v[0] += (i == 1 ? 1.0 : -1.0) * o.exchange * area(x);
            v[1] += (i == 1 ? -1.0 : 1.0) * o.exchange * area(x);
        }
    }
    void dSources_dq(Index, VectorRef v, const State &, Position, Time) override { v.setZero(); }
    void dSources_dsigma(Index, VectorRef v, const State &, Position, Time) override { v.setZero(); }
    void dSigma_dPhi(Index, VectorRef v, const State &, Position, Time) override { v.setZero(); }
    void dSources_dPhi(Index i, VectorRef v, const State &, Position x, Time) override
    {
        v.setZero();
        if (i == 0)
            v[0] = heat(x) * o.feedback;
    }
    Value InitialAuxValue(Index, Position) const override { return auxStart; }
    Value AuxG(Index, const State &s, Position, Time) override
    {
        const double u2 = s.u(0) * s.u(0), w = s.phi(0);
        return o.slowAux ? w * w * w - u2 * u2 * u2 : w - u2;
    }
    void AuxGPrime(Index, State &out, const State &s, Position, Time) override
    {
        out.zero();
        const double u = s.u(0), w = s.phi(0);
        out.phi(0) = o.slowAux ? 3.0 * w * w : 1.0;
        out.u(0) = o.slowAux ? -6.0 * std::pow(u, 5) : -2.0 * u;
    }

    Value InitialValue(Index i, Position x) const override
    {
        if (i == 1 && o.deadChannel)
            return 0.2 + (o.pinnedChannel ? 0.1 * x * (1.0 - x) : 0.0);
        if (o.dirichletAxis)
            return 1.5 - 1.3 * x;
        return 0.2 + 1.2 * (1.0 - x * x);
    }
    Value InitialDerivative(Index i, Position x) const override
    {
        if (i == 1 && o.deadChannel)
            return o.pinnedChannel ? 0.1 * (1.0 - 2.0 * x) : 0.0;
        return o.dirichletAxis ? -1.3 : -2.4 * x;
    }

    CaseOptions o;
    double auxStart = 1.0;
    double leastU = 1.0;
    bool nanOnAxis = false;
    long fluxCalls = 0, sourceCalls = 0;
    long axisCalls = 0, throwAtAxisCall = -1; // x = 0 is a face and no physics node
};

// g = 1 + x^2 int u: a metric that moves with the solution, served only at the
// points the run announced.
struct MetricEquilibrium : public Equilibrium
{
    double mean = 0.0;
};
class MetricModel : public EquilibriumModel
{
public:
    MetricModel() : EquilibriumModel(buildSpec()) {}
    static EquilibriumSpec buildSpec()
    {
        EquilibriumSpec s;
        s.geometry = {{"g", "a metric factor", "1"}};
        s.label = "x";
        s.name = "Metric";
        return s;
    }
    std::unique_ptr<Equilibrium> Solve(GlobalState const &states, std::vector<Position> const &,
                                       Vector const &weights, Time, Equilibrium const *) override
    {
        auto e = std::make_unique<MetricEquilibrium>();
        e->mean = states.Variable().row(0).dot(weights);
        lastMean = e->mean;
        return e;
    }
    void Geometry(MatrixRef out, Equilibrium const &e, std::vector<Position> const &points) override
    {
        const double mean = static_cast<MetricEquilibrium const &>(e).mean;
        for (size_t j = 0; j < points.size(); ++j)
        {
            asked.insert(points[j]);
            out(0, static_cast<Eigen::Index>(j)) = 1.0 + points[j] * points[j] * mean;
        }
    }
    std::set<double> asked;
    double lastMean = 0.0;
};

struct Options
{
    CaseOptions problem;
    Index k = 3, nCells = 10;
    SystemSolver::SteadyTest test = SystemSolver::SteadyTest::NewtonStep;
    SystemSolver::SteadyMode mode = SystemSolver::SteadyMode::PseudoTransient;
    std::vector<double> target;
    bool measure = true;
    bool superconvergent = false;
    unsigned maxSteps = 200;
    double tau = 1.0;
};

struct Run
{
    Grid grid;
    StiffCase problem;
    std::shared_ptr<MetricModel> model;
    std::unique_ptr<SystemSolver> sys;

    explicit Run(Options const &o) : grid(0.0, 1.0, o.nCells), problem(o.problem)
    {
        sys = std::make_unique<SystemSolver>(grid, o.k, &problem);
        sys->setTau(o.tau);
        sys->resetCoeffs();
        sys->setInputFile("flux_balance");
        sys->setOutputCadence(1.0);
        sys->setNOutput(11);
        sys->setInitialTime(0.0);
        sys->setMinStepSize(1e-12);
        sys->setTolerances({1e-6}, 1e-6);
        sys->setWriteOutput(false);
        sys->setSteadyMode(o.mode);
        sys->setPseudoTransientInitialStep(1.0);
        sys->setSteadyStateTolerance(1e-10);
        sys->setSteadyTest(o.test);
        sys->setSuperconvergent(o.superconvergent);
        sys->setMeasureFluxBalance(o.measure);
        if (!o.target.empty())
            sys->setFluxBalanceTolerance(o.target);
        sys->setMaxContinuationSteps(o.maxSteps);
        if (o.problem.geometry)
        {
            model = std::make_shared<MetricModel>();
            sys->setEquilibriumModel(model, SystemSolver::EquilibriumCoupling::Consistent);
        }
    }
    ~Run()
    {
        CapturedOutput quiet;
        sys->destroySundials();
        for (const char *ext : {".nc", ".restart.nc", ".dat"})
            std::filesystem::remove(std::string("flux_balance") + ext);
    }
    void solve()
    {
        CapturedOutput quiet;
        sys->initialize();
        sys->solveSteadyState();
        sys->captureState();
    }
    SystemSolver::FluxBalance balance() const { return sys->lastSteadyStats().fluxBalance; }
    std::vector<double> state() const
    {
        const double *p = N_VGetArrayPointer(sys->Y);
        return {p, p + N_VGetLength(sys->Y)};
    }
};

// The model flux of a finer solve, which is exact to well below any error here.
struct Reference
{
    Run run;
    static Options finer(Options o)
    {
        o.k = 6;
        o.nCells = 40;
        o.superconvergent = false;
        o.test = SystemSolver::SteadyTest::NewtonStep;
        return o;
    }
    explicit Reference(Options const &o) : run(finer(o)) { run.solve(); }
    // sigma_hat from the solution it stores, and nothing from its balance.
    double flux(Index v, double x) { return -run.sys->yJac.sigma(v)(x); }
};

// Largest estimated and true relative error, over the faces, on one floor. The
// truth is worked out here from the two solutions and the case's flux function, so
// a sign or an anchor wrong in the balance shows as a disagreement.
std::pair<double, double> estimateAndTruth(Options const &o)
{
    Reference ref(o);
    Run run(o);
    run.solve();
    BOOST_REQUIRE((run.sys->lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged));
    const auto b = run.balance();
    BOOST_REQUIRE(b.valid);
    double truth = 0.0;
    for (Index v = 0; v < b.model.rows(); ++v)
    {
        double peak = 0.0;
        for (Index i = 0; i <= o.nCells; ++i)
            peak = std::max(peak, std::abs(ref.flux(v, double(i) / o.nCells)));
        for (Index i = 0; i < o.nCells; ++i)
            for (int side : {0, 1})
            {
                const double x = side == 0 ? run.grid[i].x_l : run.grid[i].x_u;
                const double g = run.model ? 1.0 + x * x * run.model->lastMean : 1.0;
                const double model = run.problem.flux(v, g, run.sys->yJac.lambda(v)(i + side),
                                                      run.sys->yJac.q(v)(x, run.grid[i]), x);
                const double exact = ref.flux(v, x);
                truth = std::max(truth, std::abs(exact - model) / std::max(std::abs(exact), 0.1 * peak));
            }
    }
    return {b.value, truth};
}

} // namespace

BOOST_AUTO_TEST_SUITE(flux_balance_tests)

BOOST_AUTO_TEST_CASE(the_estimate_is_the_error_in_the_flux)
{
    for (bool zeroFluxAxis : {true, false})
        for (double feedback : {0.0, 0.5})
            for (Index k : {2, 3})
                for (Index nCells : {10, 20})
                {
                    const auto [est, truth] = estimateAndTruth(
                        {.problem = {.feedback = feedback, .zeroFluxAxis = zeroFluxAxis},
                         .k = k,
                         .nCells = nCells});
                    BOOST_TEST_MESSAGE("RATIO axis " << zeroFluxAxis << " feedback " << feedback << " ratio "
                                                      << est / truth);
                    BOOST_TEST_CONTEXT("zero-flux axis " << zeroFluxAxis << ", feedback " << feedback
                                                         << ", k " << k << ", cells " << nCells
                                                         << ": estimate " << est << ", true " << truth)
                    {
                        BOOST_TEST(truth > 1e-5); // not vacuous
                        BOOST_TEST(est > 0.9 * truth);
                        BOOST_TEST(est < 1.1 * truth);
                    }
                }
}

// The cases the design asks to be measured before the test may stop them.
BOOST_AUTO_TEST_CASE(the_estimate_holds_beyond_the_simplest_case)
{
    struct Case
    {
        const char *name;
        CaseOptions problem;
        bool superconvergent = false;
    };
    for (Case const &c : {Case{"two coupled channels", {.exchange = 1.0}},
                          Case{"a flux depending on u", {.uDependence = 0.5}},
                          Case{"a Dirichlet lower end", {.dirichletAxis = true}},
                          Case{"superconvergent", {}, true},
                          Case{"an auxiliary variable", {.feedback = 0.5, .aux = true}},
                          Case{"geometry from an equilibrium", {.feedback = 0.5, .geometry = true}}})
        for (Index k : {2, 3})
            for (Index nCells : {10, 20})
            {
                const auto [est, truth] = estimateAndTruth(
                    {.problem = c.problem, .k = k, .nCells = nCells, .superconvergent = c.superconvergent});
                BOOST_TEST_MESSAGE("RATIO " << c.name << " k " << k << " cells " << nCells << ": estimate "
                                            << est << " true " << truth << " ratio " << est / truth);
                BOOST_TEST_CONTEXT(c.name << ", k " << k << ", cells " << nCells)
                {
                    BOOST_TEST(est > 0.8 * truth);
                    BOOST_TEST(est < 1.25 * truth);
                }
            }
}

BOOST_AUTO_TEST_CASE(an_unsourced_channel_passes)
{
    Run run({.problem = {.deadChannel = true}});
    run.solve();
    const auto b = run.balance();
    BOOST_REQUIRE(b.valid);
    BOOST_TEST(b.ratio.row(1).cwiseAbs().maxCoeff() == 0.0);
    BOOST_TEST(b.variable == 0);
    BOOST_TEST(std::isfinite(b.value));
}

// With no end that gives the flux, a channel with none needs round-off of it.
BOOST_AUTO_TEST_CASE(an_unsourced_channel_with_no_anchor_passes)
{
    Run run({.problem = {.deadChannel = true, .pinnedChannel = true},
             .test = SystemSolver::SteadyTest::FluxBalance,
             .target = {0.05}});
    run.solve();
    BOOST_TEST((run.sys->lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged));
    BOOST_TEST(run.balance().ratio.row(1).cwiseAbs().maxCoeff() < 0.05);
}

BOOST_AUTO_TEST_CASE(a_flux_that_is_nan_at_a_face_is_never_a_number)
{
    Options o{};
    Run measured(o);
    measured.problem.nanOnAxis = true;
    measured.solve();
    BOOST_TEST((measured.sys->lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged));
    BOOST_TEST(std::isnan(measured.balance().value));

    o.test = SystemSolver::SteadyTest::FluxBalance;
    o.target = {0.05};
    Run tested(o);
    tested.problem.nanOnAxis = true;
    CapturedOutput quiet;
    tested.sys->initialize();
    BOOST_CHECK_THROW(tested.sys->solveSteadyState(), std::runtime_error);
    BOOST_TEST((tested.sys->lastSteadyOutcome() == SystemSolver::SteadyOutcome::SolverFailed));
}

// A trace is not held to a bound, and the case is never handed what it broke.
BOOST_AUTO_TEST_CASE(a_nonnegative_variable_is_clamped_at_the_faces)
{
    Run run({.problem = {.nonNegative = true}});
    run.solve();
    N_VScale(1.0, run.sys->Y, run.sys->nlsU);
    DGSoln moved(1, run.grid, 3, N_VGetArrayPointer(run.sys->nlsU), 0, 0, 0);
    moved.lambda(0)(4) = -1e-3;
    run.problem.leastU = 1.0;
    run.sys->fluxBalanceAt(run.sys->nlsU, 0.0);
    BOOST_TEST(run.problem.leastU == 0.0);
}

BOOST_AUTO_TEST_CASE(the_upper_end_anchors_and_every_test_measures)
{
    Options o{.problem = {.mirrored = true}};
    Run newton(o);
    newton.solve();
    o.test = SystemSolver::SteadyTest::Residual;
    Run kinsol(o);
    kinsol.solve();
    for (Run *run : {&newton, &kinsol})
    {
        const auto b = run->balance();
        BOOST_REQUIRE(b.valid);
        // Flux 0.05 is given at x = 1, and the source lies below it.
        BOOST_TEST(b.needed(0, b.needed.cols() - 1) == 0.05, boost::test_tools::tolerance(1e-10));
        const double inside = 2.0 * 0.35 * 0.35 * (1.0 - std::exp(-1.0 / (0.35 * 0.35)));
        BOOST_TEST(b.needed(0, 0) == 0.05 + inside, boost::test_tools::tolerance(1e-4));
        BOOST_TEST(b.model(0, 0) == b.needed(0, 0), boost::test_tools::tolerance(0.05));
    }
}

// An anchoring datum may read the geometry, which the solver keeps for the state
// it last filled the boundary data at. The balance must not take another's.
BOOST_AUTO_TEST_CASE(an_anchor_that_reads_the_geometry_reads_it_at_its_own_state)
{
    Run run({.problem = {.geometry = true, .mirrored = true, .geometricDatum = true}});
    run.solve();
    BOOST_REQUIRE((run.sys->lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged));
    const auto b = run.balance();
    BOOST_REQUIRE(b.valid);
    const double given = b.needed(0, b.needed.cols() - 1);
    BOOST_TEST(b.model(0, b.model.cols() - 1) == given, boost::test_tools::tolerance(0.05));

    N_VScale(3.0, run.sys->Y, run.sys->nlsU);
    const DGSoln other(1, run.grid, 3, N_VGetArrayPointer(run.sys->nlsU), 0, 0, 0);
    run.sys->fluxBalanceAt(run.sys->Y, 0.0); // whose sources are kept, so the next evaluates no residual
    const double own = 0.05 * (1.0 + run.model->lastMean);
    run.sys->updateBoundaryConditions(other, 0.0);
    const auto again = run.sys->fluxBalanceAt(run.sys->Y, 0.0);
    BOOST_TEST(again.needed(0, again.needed.cols() - 1) == own, boost::test_tools::tolerance(1e-12));
    BOOST_TEST(given == own, boost::test_tools::tolerance(1e-6));
}

BOOST_AUTO_TEST_CASE(the_measure_costs_one_face_sweep)
{
    for (bool zeroFluxAxis : {true, false})
    {
        Options o{.problem = {.zeroFluxAxis = zeroFluxAxis}};
        Run with(o);
        with.solve();
        o.measure = false;
        Run without(o);
        without.solve();
        BOOST_TEST(!without.balance().valid);
        const long faces = 2 * o.nCells + (zeroFluxAxis ? 0 : 1);
        BOOST_TEST(with.problem.fluxCalls - without.problem.fluxCalls == faces);
        BOOST_TEST(with.problem.sourceCalls - without.problem.sourceCalls == faces);
        BOOST_TEST(with.sys->lastSteadyStats().residualEvals == without.sys->lastSteadyStats().residualEvals);
        BOOST_TEST(with.state() == without.state());

        const EvaluationPlan plan = with.sys->evaluationPlan();
        const auto sites = plan.sitesOf(EvaluationKind::FluxBalance);
        BOOST_REQUIRE(sites.size() == (zeroFluxAxis ? 1u : 2u));
        BOOST_TEST(sites[0].points.size() == size_t(2 * o.nCells));
        BOOST_TEST((sites[0].cadence == EvaluationCadence::PerSteadySolve));
        BOOST_TEST(!without.sys->evaluationPlan().has(EvaluationKind::FluxBalance));
    }
}

BOOST_AUTO_TEST_CASE(the_face_geometry_is_announced)
{
    Run run({.problem = {.zeroFluxAxis = false, .geometry = true},
             .test = SystemSolver::SteadyTest::FluxBalance,
             .target = {0.1}});
    run.solve();
    BOOST_TEST((run.sys->lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged));
    std::set<double> announced;
    for (auto const &site : run.sys->geometryPlanFor(run.grid, 3).sites)
        announced.insert(site.points.begin(), site.points.end());
    for (double x : run.model->asked)
        BOOST_TEST(announced.count(x) == 1u, "x = " << x << " was not announced");
    BOOST_TEST(run.model->asked.count(run.grid[3].x_l) == 1u); // the faces were asked for
}

BOOST_AUTO_TEST_CASE(the_solve_stops_at_the_second_passing_state)
{
    Options o{.measure = false};
    Run full(o);
    full.solve();

    o.test = SystemSolver::SteadyTest::FluxBalance;
    o.target = {0.05};
    Run run(o);
    run.solve();
    BOOST_TEST((run.sys->lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged));
    const auto stats = run.sys->lastSteadyStats();
    BOOST_TEST(stats.fluxBalance.valid);
    BOOST_TEST(stats.fluxBalance.test <= 1.0);
    BOOST_TEST(stats.fluxBalance.value <= 0.05);
    // Cheaper than converging, and no residual spent on the way out: the state
    // returned is one the solve had evaluated.
    BOOST_TEST(stats.jacBuilds < full.sys->lastSteadyStats().jacBuilds);
    BOOST_TEST(stats.residualEvals == stats.jacBuilds + 1);
    // The number reported is the returned state's.
    BOOST_TEST(run.sys->fluxBalanceAt(run.sys->Y, 0.0).value == stats.fluxBalance.value);

    // One state earlier did not pass twice: the solve one step shorter runs out.
    o.maxSteps = stats.steps - 1;
    Run shorter(o);
    CapturedOutput quiet;
    shorter.sys->initialize();
    BOOST_CHECK_THROW(shorter.sys->solveSteadyState(), std::runtime_error);
}

BOOST_AUTO_TEST_CASE(a_target_below_the_mesh_ends_mesh_limited)
{
    for (auto mode : {SystemSolver::SteadyMode::PseudoTransient, SystemSolver::SteadyMode::Newton})
    {
        Options o{.problem = {.stiffness = 1.0},
                  .test = SystemSolver::SteadyTest::FluxBalance,
                  .mode = mode,
                  .target = {1e-4}};
        Run run(o);
        run.solve();
        BOOST_TEST((run.sys->lastSteadyOutcome() == SystemSolver::SteadyOutcome::MeshLimited));

        o.test = SystemSolver::SteadyTest::NewtonStep;
        Run full(o);
        full.solve();
        // What it stopped on is the converged balance, not one on its way there.
        BOOST_TEST(run.balance().test > 1.0);
        BOOST_TEST(std::abs(run.balance().value - full.balance().value) < 0.1 * full.balance().value);
        BOOST_TEST(run.sys->lastSteadyStats().jacBuilds <= full.sys->lastSteadyStats().jacBuilds);
    }
}

BOOST_AUTO_TEST_CASE(a_sliced_solve_matches_an_unsliced_one)
{
    Options o{.test = SystemSolver::SteadyTest::FluxBalance, .target = {0.05}};
    Run whole(o);
    whole.solve();
    o.maxSteps = 1;
    Run sliced(o);
    {
        CapturedOutput quiet;
        sliced.sys->initialize();
        bool resume = false;
        for (int i = 0; i < 100; ++i)
        {
            try
            {
                sliced.sys->solveSteadyState(resume);
            }
            catch (std::runtime_error const &)
            {
            }
            resume = true;
            if (sliced.sys->lastSteadyOutcome() != SystemSolver::SteadyOutcome::OutOfSteps)
                break;
        }
    }
    BOOST_TEST((sliced.sys->lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged));
    BOOST_TEST(sliced.state() == whole.state());
}

BOOST_AUTO_TEST_CASE(a_second_solve_on_one_solver_matches_the_first)
{
    Run run({.test = SystemSolver::SteadyTest::FluxBalance, .target = {0.05}});
    run.solve();
    const auto first = run.state();
    const int steps = run.sys->lastSteadyStats().steps;
    {
        CapturedOutput quiet;
        run.sys->destroySundials();
    }
    run.solve();
    BOOST_TEST(run.state() == first);
    BOOST_TEST(run.sys->lastSteadyStats().steps == steps);
}

// The rule itself, fed states and corrections by hand. Each state is the converged
// one moved by a hair, so its balance is the mesh's throughout.
BOOST_AUTO_TEST_CASE(the_verdict)
{
    using Verdict = SystemSolver::FluxVerdict;
    Options o{};
    Run run(o);
    run.solve();
    SystemSolver &sys = *run.sys;
    const double value = run.balance().value;
    int n = 0;
    auto judge = [&](double correction, bool atStart = false, bool modified = false, bool fresh = true)
    {
        n += fresh;
        N_VScale(1.0 + 1e-13 * n, sys.Y, sys.nlsU);
        sys.nlsLastNorm = correction;
        sys.nlsStepModified = modified;
        sys.nlsSingleIteration = false;
        return sys.judgeFluxBalance(atStart);
    };
    auto start = [&](double target)
    {
        sys.setFluxBalanceTolerance({target});
        sys.resetFluxBalance();
    };

    // Two passing states running, and one state met twice is one.
    start(2.0 * value);
    BOOST_TEST((judge(1.0) == Verdict::Continue));
    BOOST_TEST((judge(1.0, false, false, false) == Verdict::Continue));
    BOOST_TEST((judge(1.0) == Verdict::Pass));
    // Not counted across an undone step.
    start(2.0 * value);
    BOOST_TEST((judge(1.0) == Verdict::Continue));
    sys.clearFluxHistory();
    BOOST_TEST((judge(1.0) == Verdict::Continue));
    BOOST_TEST((judge(1.0) == Verdict::Pass));

    // Above the target and level, with the corrections contracting.
    auto verdictOf = [&](std::vector<double> const &corrections, bool modified = false)
    {
        start(0.5 * value);
        Verdict v = judge(1.0, true);
        for (double c : corrections)
            if (v == Verdict::Continue)
                v = judge(c, false, modified);
        return v;
    };
    BOOST_TEST((verdictOf({1.0, 0.4, 0.1}) == Verdict::MeshLimited));
    BOOST_TEST((verdictOf({1.0, 0.4}) == Verdict::Continue));
    BOOST_TEST((verdictOf({1.0, 0.8, 0.6, 0.5, 0.4}) == Verdict::Continue)); // too slowly
    BOOST_TEST((verdictOf({1.0, 0.4, 0.1, 0.01}, true) == Verdict::Continue)); // shortened

    // A new run starts with none of it.
    {
        CapturedOutput quiet;
        sys.destroySundials();
        sys.initialize();
    }
    BOOST_TEST(sys.fbPrevScaled.size() == 0);
    BOOST_TEST(sys.fbState.empty());
    BOOST_TEST(sys.fluxSourceState.empty());
    BOOST_TEST(!sys.fbNow.valid);
}

BOOST_AUTO_TEST_CASE(auxiliary_variables_must_settle)
{
    // Nothing but phi reads phi, so the balance passes while phi, whose cubic
    // constraint Newton closes by a third at a time, is still far from u^2.
    Run run({.problem = {.stiffness = 1.0, .aux = true, .slowAux = true},
             .test = SystemSolver::SteadyTest::FluxBalance,
             .target = {0.05}});
    run.problem.auxStart = 1e3;
    run.solve();
    BOOST_TEST((run.sys->lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged));
    double off = 0.0, largest = 0.0;
    for (double x : {0.1, 0.35, 0.62, 0.9})
    {
        const double u = run.sys->yJac.u(0)(x), w = run.sys->yJac.Aux(0)(x);
        off = std::max(off, std::abs(w - u * u));
        largest = std::max(largest, u * u);
    }
    BOOST_TEST(off < 0.1 * largest);
}

// The case throws on the faces of the last state measured.
BOOST_AUTO_TEST_CASE(a_throw_at_the_final_state_is_reported)
{
    // As a diagnostic it costs the measure and not the solve.
    Options o{};
    Run measured(o);
    measured.problem.throwAtAxisCall = 1;
    measured.solve();
    BOOST_TEST((measured.sys->lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged));
    BOOST_TEST(!measured.balance().valid);

    // Under the test nothing can be claimed: the solve fails, and says so.
    o = {.problem = {.stiffness = 0.0},
         .test = SystemSolver::SteadyTest::FluxBalance,
         .mode = SystemSolver::SteadyMode::Newton,
         .target = {1e-13}};
    Run whole(o);
    whole.solve();
    BOOST_TEST((whole.sys->lastSteadyOutcome() == SystemSolver::SteadyOutcome::MeshLimited));
    Run failing(o);
    failing.problem.throwAtAxisCall = whole.problem.axisCalls;
    CapturedOutput quiet;
    failing.sys->initialize();
    BOOST_CHECK_EXCEPTION(failing.sys->solveSteadyState(), std::runtime_error,
                          [](std::runtime_error const &e)
                          { return std::string(e.what()).find("cell faces") != std::string::npos; });
    BOOST_TEST((failing.sys->lastSteadyOutcome() == SystemSolver::SteadyOutcome::SolverFailed));
}

BOOST_AUTO_TEST_CASE(the_refusals)
{
    auto refused = [](Options const &o)
    {
        Run run(o);
        CapturedOutput quiet;
        run.sys->initialize();
        BOOST_CHECK_THROW(run.sys->solveSteadyState(), std::invalid_argument);
    };
    refused({.test = SystemSolver::SteadyTest::FluxBalance});
    refused({.test = SystemSolver::SteadyTest::FluxBalance, .target = {0.1, 0.1}});
    Run run({});
    BOOST_CHECK_THROW(run.sys->setFluxBalanceTolerance({0.0}), std::logic_error);
    BOOST_CHECK_THROW(run.sys->setFluxBalanceFloor(0.0), std::logic_error);
}

BOOST_AUTO_TEST_SUITE_END()

// Declared case outputs: profiles the case asks for and MaNTA writes.
//
// GEOMETRY-IO-PLAN.md D4 and step 4a. The case declares what it wants written
// (SystemSpec::outputs) and returns the values (TransportSystem::ComputeOutputs);
// the solver owns the file, the points, and the state the hook is handed. The
// alternative -- handing the case a netCDF handle -- is what keeps the existing
// diagnostics hooks out of Python's reach, and is rejected there.
//
// What is pinned here, and what each check would miss without the others:
//
//  * The closed form. A manufactured diffusion with a known u(x) on a fixture
//    geometry g(x) = 1 + x^2, whose declared output is n = u/g: the written
//    profile matches n(x) to the discretisation error, and that error falls
//    with h at the expected rate. Checked on a time march's slices and on a
//    steady solve's.
//  * That the hook is handed the *geometry* there, not an empty vector: a
//    second output returns the slot it was given, which must be 1 + x^2 at
//    every output point. Without this, a case reading geometry in an output
//    would see zeros and nothing would say so.
//  * A restarted run writes the outputs of its file's state, not of a cold
//    initial condition: the t0 slice of the restarted run matches the last
//    slice of the run that wrote the file.
//  * The evaluation plan: the Output site is announced, with the output grid
//    exactly, and the hook is never called at a point the plan does not list.
//  * That changing only the number of output points is not a regrid. A Fixed
//    case is refused a new mesh; it is not refused more output points, because
//    nothing it compiled for depends on them.
//  * The negative control throughout: a case declaring no outputs has no
//    group, no plan site, and no calls.
//
// And, for the totals (step 4b'):
//
//  * Their closed forms, exactly where an exact answer exists. The metric
//    integral is a degree-2 polynomial a degree-2 rule integrates exactly, so
//    it pins both the geometry at the basis nodes and the quadrature; the
//    weights' own sum is the domain length, which pins them as a rule over the
//    domain rather than a vector of something else; and the mass integral has
//    only the discretisation error, whose rate with h is checked.
//  * That the state a total is handed is ScalarG's -- u on the basis nodes --
//    and not the output state. Under the superconvergent scheme u* differs
//    from u, and the weights are the basis's: a total taken on u* would be a
//    quadrature of nothing in particular.
//  * That phiBoundary reaches the hook, which is what makes a total of a
//    boundary value expressible at all.
//  * The AtOutput geometry site and the OutputTotals evaluation site, and that
//    a case declaring no totals gets neither.
//  * That a total is written for a run with no output grid at all, where a
//    profile cannot be.
#include <boost/test/unit_test.hpp>

#include <Eigen/Core>
#include <Eigen/Dense>

#include "CapturedOutput.hpp"
#include "../../EquilibriumModel.hpp"
#include "../../SystemSolver.hpp"
#include "../../Types.hpp"

#include <netcdf>

#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace
{

using std::numbers::pi;

// ---------------------------------------------------- the fixture geometry --
//
// A tier-0 model whose geometry is a function of x alone: g(x) = 1 + x^2, the
// fixture D4 names. Fixed on purpose. The question here is whether the output
// hook is handed the geometry at the output points at all, and a geometry that
// also moved with the state would make a wrong answer and a stale one look the
// same.

class FixtureEquilibrium : public Equilibrium
{
};

class FixtureGeometry : public EquilibriumModel
{
public:
    FixtureGeometry() : EquilibriumModel(buildSpec()) {}

    static EquilibriumSpec buildSpec()
    {
        EquilibriumSpec s;
        s.geometry = {{"g", "the fixture metric factor", "1"}};
        s.label = "x";
        s.name = "Fixture";
        return s;
    }

    static double g(Position x) { return 1.0 + x * x; }

    std::unique_ptr<Equilibrium> Solve(GlobalState const &, std::vector<Position> const &,
                                       Vector const &, Time, Equilibrium const *) override
    {
        return std::make_unique<FixtureEquilibrium>();
    }

    void Geometry(MatrixRef out, Equilibrium const &, std::vector<Position> const &points) override
    {
        for (size_t j = 0; j < points.size(); ++j)
            out(0, static_cast<Eigen::Index>(j)) = g(points[j]);
    }
};

// ------------------------------------------------------------- the case ----
//
//     sigma_hat = q,  S = pi^2 sin(pi x),  u(0) = u(1) = 0
//
// The PDE MaNTA integrates is a d_t u - d_x[sigma_hat] = S (see the sign
// convention in docs/formulation.rst), so the steady solution is -u'' = S,
// which is u = sin(pi x) exactly. Not in P_k at any degree, so there is a
// discretisation error to measure a rate on -- which is the point: an output
// is a function of the discrete state, and its error is that state's.
//
// It declares two outputs: n = u/g, the derived quantity, and g itself, which
// is the discriminating one. An output hook handed no geometry would return a
// NaN for the first and a sentinel for the second.
class ManufacturedOutputDiffusion : public TransportSystem
{
public:
    /// `startAway` scales the initial condition off the steady state, so a
    /// march actually moves. The closed-form checks want the opposite -- an
    /// initial condition that *is* the steady state, so every slice has the
    /// same closed form -- and the restart check wants this, so that the state
    /// in the file is distinguishable from the one a cold run would start at.
    explicit ManufacturedOutputDiffusion(bool declareOutputs = true, bool startAway = false,
                                        bool declareTotals = false)
        : TransportSystem(buildSpec(declareOutputs, declareTotals)), away(startAway ? 0.4 : 1.0)
    {
    }

    static SystemSpec buildSpec(bool declareOutputs, bool declareTotals)
    {
        SystemSpec s{.variables = {{"u", "the diffused quantity", "", BoundaryKind::Dirichlet,
                                    BoundaryKind::Dirichlet}},
                     .readsGeometry = true};
        if (declareOutputs)
            s.outputs = {{"n", "u divided by the metric factor", ""},
                         {"g_seen", "the geometry slot the output hook was handed", "1"},
                         {"flux", "State::sigmaHat, the flux SigmaFn returns", ""},
                         {"stored", "State::sigma, its negation", ""}};
        // Declared after the profiles on purpose, and interleaved with one:
        // each hook's `out` is indexed within its own kind, so a spec that
        // mixes them is the case that would catch an implementation indexing
        // by position in the whole list.
        if (declareTotals)
        {
            s.outputs.push_back({"mass", "the integral of u over the domain", "",
                                 OutputKind::Total});
            s.outputs.push_back({"area", "the integral of the metric factor", "",
                                 OutputKind::Total});
            s.outputs.push_back({"n_again", "a profile declared after a total", ""});
            s.outputs.push_back({"span", "the quadrature weights' own sum", "",
                                 OutputKind::Total});
            s.outputs.push_back({"flux_right", "sigma_hat at the upper end, through phiBoundary",
                                 "", OutputKind::Total});
        }
        return s;
    }

    /// The closed forms of the totals, on [0, 1] with g = 1 + x^2.
    static constexpr double MASS_EXACT = 2.0 / pi;       // Int sin(pi x) dx
    static constexpr double AREA_EXACT = 4.0 / 3.0;      // Int 1 + x^2 dx
    static constexpr double SPAN_EXACT = 1.0;            // the domain's length
    static constexpr double FLUX_RIGHT_EXACT = -pi;      // sigma_hat(1) = pi cos(pi)

    /// The closed form, and the output derived from it.
    static double uExact(Position x) { return std::sin(pi * x); }
    static double nExact(Position x) { return uExact(x) / FixtureGeometry::g(x); }

    /// What a hook handed no geometry returns, so an empty vector is a value
    /// the test can name rather than a NaN it has to guess at.
    static constexpr double NO_GEOMETRY = -12345.0;

    Value SigmaFn(Index, const State &s, Position, Time) override { return s.q(0); }
    Value Sources(Index, const State &, Position x, Time) override
    {
        return pi * pi * std::sin(pi * x);
    }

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

    Value LowerBoundary(Index, Time) const override { return 0.0; }
    Value UpperBoundary(Index, Time) const override { return 0.0; }

    // The exact steady state, so a march starts there and stays: every slice
    // then has the same closed form, and a rate measured on the last one is
    // the discretisation's rather than the transient's.
    Value InitialValue(Index, Position x) const override { return away * uExact(x); }
    Value InitialDerivative(Index, Position x) const override { return away * pi * std::cos(pi * x); }

    /// Every call the solver made, for the plan check.
    struct Call
    {
        std::vector<Position> points;
        Time t;
    };
    mutable std::vector<Call> calls;

    /// What ComputeOutputTotals was handed, for the plan check and for the
    /// check that the state is the nodal one.
    struct TotalCall
    {
        std::vector<Position> points;
        Time t;
        Vector u;
        Vector weights;
        bool haveGeometry;
    };
    mutable std::vector<TotalCall> totalCalls;

    void forget() const
    {
        calls.clear();
        totalCalls.clear();
    }

    void ComputeOutputs(MatrixRef out, GlobalState const &states, std::vector<Position> const &points,
                        Time t) const override
    {
        calls.push_back({points, t});
        for (Eigen::Index j = 0; j < static_cast<Eigen::Index>(points.size()); ++j)
        {
            const State s = states[j];
            const bool haveGeometry = s.geom().size() > 0;
            const double g = haveGeometry ? s.geom()(0) : NO_GEOMETRY;
            out(0, j) = haveGeometry ? s.u(0) / g : NO_GEOMETRY;
            out(1, j) = g;
            out(2, j) = s.sigmaHat(0);
            out(3, j) = s.sigma(0);
        }
    }

    void ComputeOutputTotals(VectorRef out, GlobalState const &states,
                             std::vector<Position> const &points, Values const &weights,
                             Matrix const &phiBoundary, Time t) const override
    {
        const Vector u = states.Variable().row(0).transpose();
        const bool haveGeometry = states.GeometryMatrix().rows() > 0;
        totalCalls.push_back({points, t, u, Vector(weights), haveGeometry});

        out(0) = weights.dot(u);
        out(1) = haveGeometry ? weights.dot(Vector(states.GeometryMatrix().row(0).transpose()))
                              : NO_GEOMETRY;
        out(2) = weights.sum();
        // The stored flux negated, contracted with the last cell's basis
        // functions at the upper end: sigma_hat there, which the nodal values
        // cannot be read off directly -- the nodes are strictly interior.
        out(3) = -ScalarHooks::boundaryValue(states.Flux().row(0), phiBoundary,
                                             ScalarHooks::Upper);
    }

private:
    double away;
};

// ------------------------------------------------------------- the harness --

constexpr double T_FINAL = 0.05;

void configure(SystemSolver &sys, std::string const &stem, int nOut)
{
    sys.setTau(1.0);
    sys.resetCoeffs();
    sys.setInputFile(stem);
    sys.setOutputCadence(T_FINAL);
    sys.setNOutput(nOut);
    sys.setInitialTime(0.0);
    sys.setMinStepSize(1e-12);
    sys.setTolerances({1e-10}, 1e-10);
}

void removeOutput(std::string const &stem)
{
    for (const char *ext : {".nc", ".restart.nc", ".dat"})
        std::filesystem::remove(stem + ext);
}

/// One written profile, read back out of the file.
struct Slice
{
    std::vector<double> x, values;
};

Slice readOutput(std::string const &file, std::string const &group, std::string const &name,
                 size_t tIndex)
{
    netCDF::NcFile out(file, netCDF::NcFile::FileMode::read);
    const size_t nX = out.getDim("x").getSize();
    Slice s;
    s.x.resize(nX);
    s.values.resize(nX);
    out.getVar("x").getVar(s.x.data());
    out.getGroup(group).getVar(name).getVar({tIndex, 0}, {1, nX}, s.values.data());
    return s;
}

/// One declared total, read back out of the file as the time series it is.
std::vector<double> readTotal(std::string const &file, std::string const &group,
                              std::string const &name)
{
    netCDF::NcFile out(file, netCDF::NcFile::FileMode::read);
    netCDF::NcVar var = out.getGroup(group).getVar(name);
    BOOST_REQUIRE_MESSAGE(!var.isNull(), "no total called " + name + " in group " + group);
    std::vector<double> values(out.getDim("t").getSize());
    var.getVar(values.data());
    return values;
}

/// The names of a written variable's dimensions, in order.
std::vector<std::string> dimsOf(std::string const &file, std::string const &group,
                                std::string const &name)
{
    netCDF::NcFile out(file, netCDF::NcFile::FileMode::read);
    std::vector<std::string> names;
    for (auto const &d : out.getGroup(group).getVar(name).getDims())
        names.push_back(d.getName());
    return names;
}

size_t sliceCount(std::string const &file)
{
    netCDF::NcFile out(file, netCDF::NcFile::FileMode::read);
    return out.getDim("t").getSize();
}

/// Run a march to T_FINAL and leave the files behind for the caller to read.
void march(ManufacturedOutputDiffusion &problem, Grid const &grid, Index k,
           std::string const &stem, int nOut, std::shared_ptr<FixtureGeometry> const &geometry)
{
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem, nOut);
    if (geometry)
        sys.setEquilibriumModel(geometry, SystemSolver::EquilibriumCoupling::Consistent);
    CapturedOutput quiet;
    sys.runSolver(T_FINAL);
}

/// The worst relative miss of a written profile against the closed form.
double worstMiss(Slice const &s, double (*exact)(Position))
{
    double worst = 0.0;
    for (size_t i = 0; i < s.x.size(); ++i)
    {
        const double want = exact(s.x[i]);
        worst = std::max(worst, std::abs(s.values[i] - want));
    }
    return worst;
}

} // namespace

BOOST_AUTO_TEST_SUITE(declared_outputs_tests)

// The closed form, on a march's last slice, and the rate with h.
//
// Deliberately both: a profile that matched at one resolution and did not
// converge would be a coincidence, and a rate measured without a closed form
// would only say the thing converges to something.
BOOST_AUTO_TEST_CASE(declared_outputs_match_their_closed_form)
{
    constexpr Index k = 2;
    std::vector<double> misses;

    for (Index nCells : {4, 8, 16})
    {
        const std::string stem = "declared_outputs_closed_form";
        ManufacturedOutputDiffusion problem;
        Grid grid(0.0, 1.0, nCells);
        march(problem, grid, k, stem, 21, std::make_shared<FixtureGeometry>());

        const size_t last = sliceCount(stem + ".nc") - 1;
        const Slice n = readOutput(stem + ".nc", "Outputs", "n", last);
        const Slice g = readOutput(stem + ".nc", "Outputs", "g_seen", last);

        // The geometry first: without it the profile check below is comparing
        // a NaN against a closed form and would fail for the wrong reason.
        BOOST_TEST(worstMiss(g, FixtureGeometry::g) < 1e-12,
                   "the output hook was not handed the geometry at the output points");

        const double miss = worstMiss(n, ManufacturedOutputDiffusion::nExact);
        BOOST_TEST_MESSAGE("nCells " << nCells << ": worst |n - n_exact| = " << miss);
        misses.push_back(miss);

        removeOutput(stem);
    }

    // k = 2, so the expected rate is k + 1 = 3; 2.5 leaves room for the
    // pre-asymptotic first halving without admitting a rate of 2.
    for (size_t i = 1; i < misses.size(); ++i)
    {
        const double rate = std::log2(misses[i - 1] / misses[i]);
        BOOST_TEST_MESSAGE("rate over halving " << i << ": " << rate);
        BOOST_TEST(rate > 2.5);
    }
}

// The same, on a steady solve's slice, which is written at physical t0 and by
// a different path through Solver.cpp.
// sigma_hat = q = pi cos(pi x) here, so its sign is the closed form's. The hook
// was once handed the physical flux as State::sigma, which made sigmaHat the
// physical flux negated.
BOOST_AUTO_TEST_CASE(an_output_reads_the_flux_with_the_sign_every_hook_does)
{
    const std::string stem = "declared_outputs_flux";
    ManufacturedOutputDiffusion problem;
    Grid grid(0.0, 1.0, 8);
    march(problem, grid, 2, stem, 21, std::make_shared<FixtureGeometry>());

    const size_t last = sliceCount(stem + ".nc") - 1;
    const Slice flux = readOutput(stem + ".nc", "Outputs", "flux", last);
    const Slice stored = readOutput(stem + ".nc", "Outputs", "stored", last);
    for (size_t i = 0; i < flux.x.size(); ++i)
    {
        BOOST_TEST(std::abs(flux.values[i] - pi * std::cos(pi * flux.x[i])) < 0.05);
        BOOST_TEST(stored.values[i] == -flux.values[i]);
    }

    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(a_steady_solve_writes_its_declared_outputs)
{
    const std::string stem = "declared_outputs_steady";
    ManufacturedOutputDiffusion problem;
    Grid grid(0.0, 1.0, 8);
    SystemSolver sys(grid, 2, &problem);
    configure(sys, stem, 21);
    sys.setEquilibriumModel(std::make_shared<FixtureGeometry>(),
                            SystemSolver::EquilibriumCoupling::Consistent);
    sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    sys.setSteadyStateTolerance(1e-10);
    {
        CapturedOutput quiet;
        sys.runSolver(T_FINAL);
    }

    const size_t last = sliceCount(stem + ".nc") - 1;
    BOOST_REQUIRE(last > 0);
    const Slice n = readOutput(stem + ".nc", "Outputs", "n", last);
    const Slice g = readOutput(stem + ".nc", "Outputs", "g_seen", last);
    BOOST_TEST(worstMiss(g, FixtureGeometry::g) < 1e-12);
    const double miss = worstMiss(n, ManufacturedOutputDiffusion::nExact);
    BOOST_TEST_MESSAGE("steady slice: worst |n - n_exact| = " << miss);
    // The discretisation error at this resolution and no more: the march above
    // reports 1.14e-3 at nCells = 8, k = 2, and the steady solve converges to
    // the same discrete problem. The bound is set from that measurement rather
    // than guessed, and it is tight enough that an output computed off the
    // initial condition -- which here *is* the exact solution, so it would
    // also look plausible -- is excluded by the slice index rather than by
    // this number.
    BOOST_TEST(miss < 2e-3);

    removeOutput(stem);
}

// A case that declares no outputs has no group at all, and its hook is never
// called. The control for every check above: without it they would pass on a
// solver that wrote outputs for everybody.
BOOST_AUTO_TEST_CASE(a_case_that_declares_no_outputs_has_no_group)
{
    const std::string stem = "declared_outputs_none";
    ManufacturedOutputDiffusion problem(/*declareOutputs=*/false);
    Grid grid(0.0, 1.0, 4);
    march(problem, grid, 2, stem, 21, std::make_shared<FixtureGeometry>());

    BOOST_TEST(problem.calls.empty(), "ComputeOutputs was called on a case declaring no outputs");
    {
        netCDF::NcFile out(stem + ".nc", netCDF::NcFile::FileMode::read);
        BOOST_TEST(out.getGroup("Outputs").isNull(),
                   "an Outputs group was written for a case that declared none");
    }
    removeOutput(stem);
}

// The outputs are functions of the state, so a restarted run's first slice is
// computed from the file's state -- not from a cold initial condition, and not
// copied out of the file, which does not carry them.
BOOST_AUTO_TEST_CASE(a_restarted_run_writes_the_outputs_of_its_file_state)
{
    const std::string first = "declared_outputs_restart_src";
    const std::string second = "declared_outputs_restart_dst";
    Grid grid(0.0, 1.0, 8);

    // startAway: the run has to *move*, or the state in the restart file is the
    // state a cold run would start from and the check below passes on a solver
    // that ignored the file entirely.
    ManufacturedOutputDiffusion problem(/*declareOutputs=*/true, /*startAway=*/true);
    march(problem, grid, 2, first, 21, std::make_shared<FixtureGeometry>());
    const size_t last = sliceCount(first + ".nc") - 1;
    BOOST_REQUIRE(last > 0);
    const Slice want = readOutput(first + ".nc", "Outputs", "n", last);
    const Slice cold = readOutput(first + ".nc", "Outputs", "n", 0);

    // The two really are different profiles, so "matches the file's state" is
    // a different claim from "matches a cold start".
    double moved = 0.0;
    for (size_t i = 0; i < want.values.size(); ++i)
        moved = std::max(moved, std::abs(want.values[i] - cold.values[i]));
    BOOST_REQUIRE_MESSAGE(moved > 1e-2, "the source run did not move, so this check is vacuous");

    // The restart file carries the state but not the outputs; the restarted
    // run recomputes them.
    std::vector<double> Y, dYdt;
    Index order = 0;
    {
        netCDF::NcFile restart(first + ".restart.nc", netCDF::NcFile::FileMode::read);
        BOOST_TEST(restart.getGroup("Outputs").isNull(),
                   "the restart file carries the outputs, which D4 says it must not");
        restart.getGroup("Grid").getVar("PolyOrder").getVar(&order);
        netCDF::NcGroup r = restart.getGroup("RestartData");
        Y.resize(r.getDim("nDOF").getSize());
        dYdt.resize(Y.size());
        r.getVar("Y").getVar(Y.data());
        r.getVar("dYdt").getVar(dYdt.data());
    }

    // Through the file and setRestartValues, which is the production path
    // (MaNTA.cpp does exactly this): the case is handed the state, and the run
    // that follows computes its own t0 outputs from it.
    ManufacturedOutputDiffusion restarted(/*declareOutputs=*/true, /*startAway=*/true);
    restarted.setRestartValues(Y, dYdt, grid, order);
    {
        SystemSolver sys(grid, 2, &restarted);
        configure(sys, second, 21);
        sys.setEquilibriumModel(std::make_shared<FixtureGeometry>(),
                                SystemSolver::EquilibriumCoupling::Consistent);
        CapturedOutput quiet;
        sys.runSolver(T_FINAL);
    }

    const Slice got = readOutput(second + ".nc", "Outputs", "n", 0);
    BOOST_REQUIRE_EQUAL(got.values.size(), want.values.size());
    double worst = 0.0;
    for (size_t i = 0; i < got.values.size(); ++i)
        worst = std::max(worst, std::abs(got.values[i] - want.values[i]));
    BOOST_TEST_MESSAGE("restart: worst |n_restarted(t0) - n_source(tEnd)| = " << worst
                                                                               << ", against "
                                                                               << moved
                                                                               << " for a cold start");
    BOOST_TEST(worst < 1e-8);

    removeOutput(first);
    removeOutput(second);
}

// Every call announced, and never at a point the plan does not list -- the
// rule EvaluationPlanTests.cpp holds for every other site.
BOOST_AUTO_TEST_CASE(every_output_call_is_announced)
{
    const std::string stem = "declared_outputs_plan";
    ManufacturedOutputDiffusion problem;
    Grid grid(0.0, 1.0, 4);
    SystemSolver sys(grid, 2, &problem);
    configure(sys, stem, 17);
    sys.setEquilibriumModel(std::make_shared<FixtureGeometry>(),
                            SystemSolver::EquilibriumCoupling::Consistent);

    const EvaluationPlan plan = sys.evaluationPlan();
    BOOST_REQUIRE(plan.has(EvaluationKind::Output));
    const std::vector<EvaluationSite> sites = plan.sitesOf(EvaluationKind::Output);
    BOOST_REQUIRE_EQUAL(sites.size(), 1u);
    BOOST_TEST((sites[0].entry == EvaluationEntry::ComputeOutputs));
    BOOST_TEST((sites[0].cadence == EvaluationCadence::PerOutput));
    BOOST_TEST(sites[0].batchSize() == 17);

    {
        CapturedOutput quiet;
        sys.runSolver(T_FINAL);
    }

    BOOST_TEST(problem.calls.size() >= 2u, "fewer calls than there are written slices");
    for (auto const &c : problem.calls)
        BOOST_TEST(c.points == sites[0].points, boost::test_tools::per_element());

    removeOutput(stem);
}

// The announced points are the file's points, bit for bit. Three callers build
// them -- the two plans and SetOutputGrid -- and a case may tabulate on what it
// was announced, so "the same formula" is not enough; they have to be one set.
BOOST_AUTO_TEST_CASE(the_announced_output_points_are_the_file_s_points)
{
    const std::string stem = "declared_outputs_points";
    ManufacturedOutputDiffusion problem;
    Grid grid(0.0, 1.0, 5);
    SystemSolver sys(grid, 2, &problem);
    configure(sys, stem, 23);
    sys.setEquilibriumModel(std::make_shared<FixtureGeometry>(),
                            SystemSolver::EquilibriumCoupling::Consistent);
    const std::vector<Position> announced = sys.evaluationPlan().points(EvaluationKind::Output);

    {
        CapturedOutput quiet;
        sys.runSolver(T_FINAL);
    }

    const Slice s = readOutput(stem + ".nc", "Outputs", "n", 0);
    BOOST_REQUIRE_EQUAL(s.x.size(), announced.size());
    for (size_t i = 0; i < s.x.size(); ++i)
        BOOST_TEST(s.x[i] == announced[i], boost::test_tools::tolerance(0.0));

    removeOutput(stem);
}

// Output points are not a regrid. A Fixed case is refused a new mesh or a new
// degree, because what it compiled for depends on where it is *solved*; the
// output grid is not that, and D4 says so explicitly.
BOOST_AUTO_TEST_CASE(changing_only_output_points_is_not_a_regrid)
{
    ManufacturedOutputDiffusion problem;
    BOOST_REQUIRE((problem.spec().regrid == RegridPolicy::Fixed));
    Grid grid(0.0, 1.0, 4);

    SystemSolver few(grid, 2, &problem);
    configure(few, "declared_outputs_regrid", 11);
    few.setEquilibriumModel(std::make_shared<FixtureGeometry>(),
                            SystemSolver::EquilibriumCoupling::Consistent);

    SystemSolver many(grid, 2, &problem);
    configure(many, "declared_outputs_regrid", 101);
    many.setEquilibriumModel(std::make_shared<FixtureGeometry>(),
                             SystemSolver::EquilibriumCoupling::Consistent);

    const EvaluationPlan a = few.evaluationPlan();
    const EvaluationPlan b = many.evaluationPlan();

    // Not the same plan -- the case *is* told its output points moved...
    BOOST_TEST(!(a == b), "the two plans are equal, so the case is never told its outputs moved");
    // ...but the same points, so a Fixed case is not refused for it.
    BOOST_TEST(a.evaluatesAtTheSamePointsAs(b),
               "more output points reads as a regrid, which would refuse a Fixed case");

    // Discriminating: a real regrid still is one.
    Grid finer(0.0, 1.0, 8);
    SystemSolver refined(finer, 2, &problem);
    configure(refined, "declared_outputs_regrid", 11);
    refined.setEquilibriumModel(std::make_shared<FixtureGeometry>(),
                                SystemSolver::EquilibriumCoupling::Consistent);
    BOOST_TEST(!a.evaluatesAtTheSamePointsAs(refined.evaluationPlan()),
               "a new mesh no longer reads as a regrid");
}

// ------------------------------------------------------------- the totals --
//
// A total is one number a written slice, taken on the k+1 basis nodes with the
// run's own quadrature weights. Three of the four declared here have an exact
// closed form, which is the point: an integral that is only approximately
// right cannot tell a correct rule from a plausible one.
BOOST_AUTO_TEST_CASE(declared_totals_match_their_closed_form)
{
    constexpr Index k = 2;
    std::vector<double> misses;

    for (Index nCells : {4, 8, 16})
    {
        const std::string stem = "declared_totals_closed_form";
        ManufacturedOutputDiffusion problem(true, false, /*declareTotals=*/true);
        Grid grid(0.0, 1.0, nCells);
        march(problem, grid, k, stem, 21, std::make_shared<FixtureGeometry>());

        const size_t last = sliceCount(stem + ".nc") - 1;
        const std::vector<double> mass = readTotal(stem + ".nc", "Outputs", "mass");
        const std::vector<double> area = readTotal(stem + ".nc", "Outputs", "area");
        const std::vector<double> span = readTotal(stem + ".nc", "Outputs", "span");

        // The weights are a quadrature rule over this domain, not a vector of
        // something else: their sum is its length.
        BOOST_TEST(std::abs(span[last] - ManufacturedOutputDiffusion::SPAN_EXACT) < 1e-12,
                   "the weights do not sum to the domain's length");

        // Exact, and the discriminating one: g = 1 + x^2 is degree 2 and k is
        // 2, so the nodal interpolant is g itself and the rule integrates it
        // exactly. A hook handed no geometry returns a sentinel; one handed a
        // geometry at the wrong points gets a different number.
        BOOST_TEST(std::abs(area[last] - ManufacturedOutputDiffusion::AREA_EXACT) < 1e-12,
                   "the metric integral is not exact, so the geometry at the basis nodes "
                   "or the quadrature is wrong");

        const double miss = std::abs(mass[last] - ManufacturedOutputDiffusion::MASS_EXACT);
        BOOST_TEST_MESSAGE("nCells " << nCells << ": |mass - 2/pi| = " << miss);
        misses.push_back(miss);

        // A time series on (t) alone, beside profiles on (t, x) in the same
        // group.
        const std::vector<std::string> d = dimsOf(stem + ".nc", "Outputs", "mass");
        BOOST_REQUIRE_EQUAL(d.size(), 1u);
        BOOST_TEST(d[0] == "t");

        removeOutput(stem);
    }

    for (size_t i = 1; i < misses.size(); ++i)
    {
        const double rate = std::log2(misses[i - 1] / misses[i]);
        BOOST_TEST_MESSAGE("mass rate over halving " << i << ": " << rate);
        BOOST_TEST(rate > 2.5);
    }
}

// phiBoundary reaches the hook. Without it a total of a boundary value cannot
// be written at all: MaNTA's nodes are Chebyshev points of the first kind and
// are strictly interior, so sigma_hat(1) is not any nodal value.
BOOST_AUTO_TEST_CASE(a_total_reads_the_boundary_through_phi_boundary)
{
    const std::string stem = "declared_totals_boundary";
    ManufacturedOutputDiffusion problem(true, false, true);
    Grid grid(0.0, 1.0, 16);
    march(problem, grid, 3, stem, 21, std::make_shared<FixtureGeometry>());

    const size_t last = sliceCount(stem + ".nc") - 1;
    const std::vector<double> flux = readTotal(stem + ".nc", "Outputs", "flux_right");
    const double want = ManufacturedOutputDiffusion::FLUX_RIGHT_EXACT;
    BOOST_TEST_MESSAGE("flux_right = " << flux[last] << ", exact " << want);
    BOOST_TEST(std::abs(flux[last] - want) < 1e-3);

    removeOutput(stem);
}

// The state a total is handed is ScalarG's -- the nodal u -- and not the
// output state. Under the superconvergent scheme u* differs from u, and the
// weights handed alongside are the basis's: a total taken on u* would be a
// quadrature of nothing in particular, and would differ from the same integral
// written as a scalar constraint.
BOOST_AUTO_TEST_CASE(a_total_is_handed_the_nodal_state_not_the_output_state)
{
    const std::string stem = "declared_totals_nodal";
    ManufacturedOutputDiffusion problem(true, true, true);
    Grid grid(0.0, 1.0, 8);
    SystemSolver sys(grid, 2, &problem);
    configure(sys, stem, 21);
    sys.setSuperconvergent(true);
    sys.setEquilibriumModel(std::make_shared<FixtureGeometry>(),
                            SystemSolver::EquilibriumCoupling::Consistent);
    {
        CapturedOutput quiet;
        sys.runSolver(T_FINAL);
    }

    BOOST_REQUIRE(!problem.totalCalls.empty());
    auto const &call = problem.totalCalls.back();
    BOOST_REQUIRE_EQUAL(call.u.size(), static_cast<Index>(call.points.size()));

    // What the hook was handed is the solution's own nodal value at each point.
    double worst = 0.0;
    for (size_t j = 0; j < call.points.size(); ++j)
        worst = std::max(worst, std::abs(call.u(static_cast<Index>(j)) -
                                         sys.yJac.u(0)(call.points[j])));
    BOOST_TEST_MESSAGE("worst |u_handed - u| = " << worst);
    BOOST_TEST(worst < 1e-13, "the total was handed something other than the nodal u");

    // And the check discriminates: u* is a different function at these points,
    // by far more than the tolerance above.
    BOOST_REQUIRE(sys.postprocessor != nullptr);
    sys.postprocessor->computeUStar(sys.yJac);
    double apart = 0.0;
    for (auto x : call.points)
        apart = std::max(apart, std::abs(sys.yJac.u(0)(x) - sys.postprocessor->uStar(0)(x)));
    BOOST_TEST_MESSAGE("worst |u - u_star| = " << apart);
    BOOST_REQUIRE_MESSAGE(apart > 1e-8, "u and u* agree here, so this check is vacuous");

    removeOutput(stem);
}

// The OutputTotals site: announced, on the basis nodes, and never called
// anywhere else. The geometry plan carries the same points at AtOutput, which
// is the widening a total needs -- without it a model that refuses what it was
// not promised refuses the first write.
BOOST_AUTO_TEST_CASE(every_total_call_is_announced_to_the_case_and_to_the_model)
{
    const std::string stem = "declared_totals_plan";
    constexpr Index nCells = 4, k = 2;
    ManufacturedOutputDiffusion problem(true, false, true);
    Grid grid(0.0, 1.0, nCells);
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem, 17);
    sys.setEquilibriumModel(std::make_shared<FixtureGeometry>(),
                            SystemSolver::EquilibriumCoupling::Consistent);

    const EvaluationPlan plan = sys.evaluationPlan();
    BOOST_REQUIRE(plan.has(EvaluationKind::OutputTotals));
    const std::vector<EvaluationSite> sites = plan.sitesOf(EvaluationKind::OutputTotals);
    BOOST_REQUIRE_EQUAL(sites.size(), 1u);
    BOOST_TEST((sites[0].entry == EvaluationEntry::ComputeOutputTotals));
    BOOST_TEST((sites[0].cadence == EvaluationCadence::PerOutput));
    BOOST_TEST(sites[0].batchSize() == nCells * (k + 1));

    // The model is promised the same points, at the cadence of a write.
    const GeometryPlan geometry = sys.geometryPlan();
    bool announced = false;
    for (auto const &g : geometry.sites)
        if (g.cadence == GeometryCadence::AtOutput && g.points == sites[0].points)
            announced = true;
    BOOST_TEST(announced, "the basis nodes are not announced to the model at output");

    {
        CapturedOutput quiet;
        sys.runSolver(T_FINAL);
    }

    BOOST_TEST(problem.totalCalls.size() >= 2u, "fewer calls than there are written slices");
    for (auto const &c : problem.totalCalls)
        BOOST_TEST(c.points == sites[0].points, boost::test_tools::per_element());

    removeOutput(stem);
}

// The control. A case declaring profiles and no totals has neither site, makes
// no call, and writes no time series -- so every check above is about the
// totals and not about outputs in general.
BOOST_AUTO_TEST_CASE(a_case_with_no_totals_has_no_totals_site)
{
    const std::string stem = "declared_totals_none";
    ManufacturedOutputDiffusion problem;  // profiles only
    Grid grid(0.0, 1.0, 4);
    SystemSolver sys(grid, 2, &problem);
    configure(sys, stem, 17);
    sys.setEquilibriumModel(std::make_shared<FixtureGeometry>(),
                            SystemSolver::EquilibriumCoupling::Consistent);

    const EvaluationPlan plan = sys.evaluationPlan();
    BOOST_TEST(!plan.has(EvaluationKind::OutputTotals));

    const std::vector<Position> basisNodes = SystemSolver::basisNodesOf(grid, 2);
    for (auto const &g : sys.geometryPlan().sites)
        BOOST_TEST(!(g.cadence == GeometryCadence::AtOutput && g.points == basisNodes),
                   "the basis nodes are announced at output for a case with no totals");

    {
        CapturedOutput quiet;
        sys.runSolver(T_FINAL);
    }

    BOOST_TEST(problem.totalCalls.empty(), "ComputeOutputTotals was called on a case with none");
    {
        netCDF::NcFile out(stem + ".nc", netCDF::NcFile::FileMode::read);
        BOOST_TEST(out.getGroup("Outputs").getVar("mass").isNull());
    }
    removeOutput(stem);
}

// A steady solve writes its totals, by the other path through Solver.cpp and
// at physical t0.
BOOST_AUTO_TEST_CASE(a_steady_solve_writes_its_totals)
{
    const std::string stem = "declared_totals_steady";
    ManufacturedOutputDiffusion problem(true, false, true);
    Grid grid(0.0, 1.0, 8);
    SystemSolver sys(grid, 2, &problem);
    configure(sys, stem, 21);
    sys.setEquilibriumModel(std::make_shared<FixtureGeometry>(),
                            SystemSolver::EquilibriumCoupling::Consistent);
    sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    sys.setSteadyStateTolerance(1e-10);
    {
        CapturedOutput quiet;
        sys.runSolver(T_FINAL);
    }

    const size_t last = sliceCount(stem + ".nc") - 1;
    BOOST_REQUIRE(last > 0);
    const std::vector<double> area = readTotal(stem + ".nc", "Outputs", "area");
    const std::vector<double> mass = readTotal(stem + ".nc", "Outputs", "mass");
    BOOST_TEST(std::abs(area[last] - ManufacturedOutputDiffusion::AREA_EXACT) < 1e-12);
    BOOST_TEST(std::abs(mass[last] - ManufacturedOutputDiffusion::MASS_EXACT) < 2e-3);

    removeOutput(stem);
}

// A total is a function of the state, like a profile, so a restarted run's
// first slice is computed from the file's state.
BOOST_AUTO_TEST_CASE(a_restarted_run_writes_the_totals_of_its_file_state)
{
    const std::string first = "declared_totals_restart_src";
    const std::string second = "declared_totals_restart_dst";
    Grid grid(0.0, 1.0, 8);

    ManufacturedOutputDiffusion problem(true, /*startAway=*/true, /*declareTotals=*/true);
    march(problem, grid, 2, first, 21, std::make_shared<FixtureGeometry>());
    const size_t last = sliceCount(first + ".nc") - 1;
    BOOST_REQUIRE(last > 0);
    const std::vector<double> mass = readTotal(first + ".nc", "Outputs", "mass");
    BOOST_REQUIRE_MESSAGE(std::abs(mass[last] - mass[0]) > 1e-3,
                          "the source run did not move, so this check is vacuous");

    // Through the file and setRestartValues, the production path, which the
    // profile restart check above takes too.
    std::vector<double> Y, dYdt;
    int order = 0;
    {
        netCDF::NcFile restart(first + ".restart.nc", netCDF::NcFile::FileMode::read);
        restart.getGroup("Grid").getVar("PolyOrder").getVar(&order);
        netCDF::NcGroup r = restart.getGroup("RestartData");
        Y.resize(r.getDim("nDOF").getSize());
        dYdt.resize(Y.size());
        r.getVar("Y").getVar(Y.data());
        r.getVar("dYdt").getVar(dYdt.data());
    }

    ManufacturedOutputDiffusion restarted(true, true, true);
    restarted.setRestartValues(Y, dYdt, grid, order);
    {
        SystemSolver sys(grid, 2, &restarted);
        configure(sys, second, 21);
        sys.setEquilibriumModel(std::make_shared<FixtureGeometry>(),
                                SystemSolver::EquilibriumCoupling::Consistent);
        CapturedOutput quiet;
        sys.runSolver(T_FINAL);
    }

    const std::vector<double> got = readTotal(second + ".nc", "Outputs", "mass");
    BOOST_TEST_MESSAGE("restart: mass(t0) = " << got[0] << ", source's last = " << mass[last]
                                              << ", source's first = " << mass[0]);
    BOOST_TEST(std::abs(got[0] - mass[last]) < 1e-8);

    removeOutput(first);
    removeOutput(second);
}

// A total needs no output grid: it is a time series on (t) alone. This is the
// one place the two kinds are gated differently, and it is deliberate -- a run
// configured with a single output point writes no profile and still writes its
// totals.
BOOST_AUTO_TEST_CASE(a_total_is_written_for_a_run_with_no_output_grid)
{
    const std::string stem = "declared_totals_no_grid";
    ManufacturedOutputDiffusion problem(true, false, true);
    Grid grid(0.0, 1.0, 8);
    march(problem, grid, 2, stem, /*nOut=*/1, std::make_shared<FixtureGeometry>());

    const std::vector<double> area = readTotal(stem + ".nc", "Outputs", "area");
    BOOST_TEST(std::abs(area.back() - ManufacturedOutputDiffusion::AREA_EXACT) < 1e-12);
    {
        netCDF::NcFile out(stem + ".nc", netCDF::NcFile::FileMode::read);
        BOOST_TEST(out.getGroup("Outputs").getVar("n").isNull(),
                   "a profile was written for a run with no output grid");
    }
    BOOST_TEST(problem.calls.empty(), "ComputeOutputs was called with no output grid");

    removeOutput(stem);
}

BOOST_AUTO_TEST_SUITE_END()

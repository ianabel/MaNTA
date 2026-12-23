// Tests for the three-phase run lifecycle:
//
//     initialize()  ->  integrate(tFinal)  ->  destroySundials()
//
// runSolver() composes those three, and used to be a single function holding
// every SUNDIALS handle in a local. The handles are now members so a caller can
// allocate, inspect, integrate and free as separate steps -- which is what makes
// PyRunner::G() possible -- and that turns a set of previously-unreachable
// states into reachable ones: destroy without initialize, destroy twice,
// integrate without initialize, initialize again on the same object. Each is
// pinned here.
//
// The other thing the split changed is that cleanup happens when the time loop
// throws. Before, every N_VDestroy and SUNLinSolFree sat after the loop, so a
// failed run leaked the whole SUNDIALS state and left its output streams open.
// Because the handles are members now, that is directly observable:
// a_failed_run_still_frees_its_resources checks they are null afterwards.
//
// A second integration on the same solver now works and is pinned here, by
// a_second_integration_on_one_solver_matches_a_fresh_one. It used to fail with
// IDA_ERR_FAIL on the first step of the second run; that test's comment has the
// diagnosis.

#include <boost/test/unit_test.hpp>

#include "CapturedOutput.hpp"
#include "SystemSolver.hpp"
#include "TestDiffusion.hpp"
#include "Types.hpp"
#include "../../FieldModel.hpp"
#include "../../PhysicsCases/ADTestProblem.hpp"
#include "../../PhysicsCases/ScalarTestLD3.hpp"

#include <ida/ida.h>
#include <netcdf>
#include <kinsol/kinsol.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <numbers>
#include <print>
#include <stdexcept>
#include <string>
#include <toml.hpp>
#include <vector>

using namespace toml::literals::toml_literals;

namespace
{
const toml::value lifecycle_config = u8R"(
    [DiffusionProblem]
    Kappa = 1.0
    Centre = 0.0
)"_toml;

constexpr Index k = 2, nCells = 4;
constexpr double T_FINAL = 0.05;

// A solver configured for a short, cheap run. `stem` decides where the output
// lands: Solver.cpp uses inputFilePath.stem(), so the files appear in the
// working directory whatever path is given.
void configure(SystemSolver &sys, std::string const &stem)
{
    sys.setTau(1.0);
    sys.resetCoeffs();
    sys.setInputFile(stem);
    sys.setOutputCadence(T_FINAL);
    sys.setNOutput(11);
    sys.setInitialTime(0.0);
    sys.setMinStepSize(1e-12);
    sys.setTolerances({1e-8}, 1e-6);
}

// The output a run leaves behind, so each case can clean up after itself.
void removeOutput(std::string const &stem)
{
    for (const char *ext : {".nc", ".restart.nc", ".dat"})
        std::filesystem::remove(stem + ext);
}

// A nonlinear diffusion, for the tests that need a KINSol call to take more than
// one Newton iteration.
//
// TestDiffusion cannot serve: it is linear, so every inner solve converges in a
// single iteration and there is never a second one to reuse a Jacobian across.
// That makes NewtonJacobianReuse unobservable on it -- builds equal solves at
// every setting, which is exactly the degenerate case CLAUDE.md warns about when
// reading the steady diagnostics.
//
// sigma = (1 + u^2) q is the smallest change that fixes it: the flux depends on u,
// so dSigma/du is nonzero and the Jacobian genuinely moves between iterations.
// Dirichlet at both ends, and an initial condition that is not the steady state,
// so the solve has somewhere to go.
class NonlinearDiffusion : public TransportSystem
{
public:
    NonlinearDiffusion() : TransportSystem({.variables = numberedFields(1)}) {};

    Value LowerBoundary(Index, Time) const override { return 1.0; };
    Value UpperBoundary(Index, Time) const override { return 0.0; };

    Value SigmaFn(Index, const State &s, Position, Time) override
    {
        return (1.0 + s.u(0) * s.u(0)) * s.q(0);
    };
    Value Sources(Index, const State &, Position, Time) override { return 1.0; };

    void dSigmaFn_dq(Index, VectorRef v, const State &s, Position, Time) override
    {
        v[0] = 1.0 + s.u(0) * s.u(0);
    };
    void dSigmaFn_du(Index, VectorRef v, const State &s, Position, Time) override
    {
        v[0] = 2.0 * s.u(0) * s.q(0);
    };
    void dSources_du(Index, VectorRef v, const State &, Position, Time) override { v[0] = 0.0; };
    void dSources_dq(Index, VectorRef v, const State &, Position, Time) override { v[0] = 0.0; };
    void dSources_dsigma(Index, VectorRef v, const State &, Position, Time) override { v[0] = 0.0; };

    Value InitialValue(Index, Position x) const override { return 1.0 - x; };
    Value InitialDerivative(Index, Position) const override { return -1.0; };
};

// u at a handful of interior points, read out of yJac -- the only copy of the
// solution that outlives destroySundials().
Vector sample(SystemSolver &sys)
{
    Vector out(5);
    for (Index i = 0; i < 5; ++i)
        out(i) = sys.yJac.u(0)(0.1 + 0.2 * i);
    return out;
}

// ------------------------------------------------------------ the coupled pair --
//
// The lifecycle properties above have to hold with a field model attached too,
// and two of them are only reachable that way: a model may cache things across
// a run, and psi has to survive a restart.

// Linear diffusion whose diffusivity *is* the field model's geometry slot. The
// coupling has to reach u, or a difference in psi would leave the solution
// alone and the comparisons below would be measuring the uncoupled problem.
class GeometricDiffusion : public TransportSystem
{
public:
    GeometricDiffusion()
        : TransportSystem({.variables = {{"u", "the diffused quantity", "",
                                          BoundaryKind::Dirichlet, BoundaryKind::Dirichlet}},
                           .readsGeometry = true,
                           .geometryDerivatives = GeometryDerivatives::Analytic})
    {
    }

    Value SigmaFn(Index, const State &s, Position, Time) override { return s.geom(0) * s.q(0); }
    Value Sources(Index, const State &, Position, Time) override { return 0.0; }

    void dSigmaFn_du(Index, VectorRef v, const State &, Position, Time) override { v[0] = 0.0; }
    void dSigmaFn_dq(Index, VectorRef v, const State &s, Position, Time) override
    {
        v[0] = s.geom(0);
    }
    void dSources_du(Index, VectorRef v, const State &, Position, Time) override { v[0] = 0.0; }
    void dSources_dq(Index, VectorRef v, const State &, Position, Time) override { v[0] = 0.0; }
    void dSources_dsigma(Index, VectorRef v, const State &, Position, Time) override { v[0] = 0.0; }

    void dSigmaFn_dGeometry(Index, VectorRef v, const State &s, Position, Time) override
    {
        v[0] = s.q(0);
    }

    Value InitialValue(Index, Position x) const override
    {
        return std::sin(std::numbers::pi * x);
    }
    Value InitialDerivative(Index, Position x) const override
    {
        return std::numbers::pi * std::cos(std::numbers::pi * x);
    }

    Value LowerBoundary(Index, Time) const override { return 0.0; }
    Value UpperBoundary(Index, Time) const override { return 0.0; }
};

// A field model that warm-starts from the psi it last saw, and clears that cache
// in resetForRun().
//
//     R = dpsi/dt - ( Int u dx - psi ),     psi(0) = 0.5
//
// Three properties, each load-bearing for one of the two cases below.
//
// **The row is differential**, so IDA_YA_YDP_INIT holds psi's *value* fixed and
// whatever InitialFieldValue (or a restart file) supplies is the answer rather
// than a guess. An algebraic psi would be re-solved out of the restored
// transport state by IDACalcIC, and the restart case would then pass without
// ever reading psi off disk -- vacuously, and invisibly so.
//
// **It reads the transport state**, so the coupling is two-way: dR/du is the
// quadrature weights, exactly as ManufacturedField's is.
//
// **The cache is a tripwire.** initialize() calls resetForRun() and *then*
// setInitialConditions, so with the reset honoured the warm start never fires
// and the model is a pure function of its declaration -- which is the point. A
// resetForRun() that did nothing would hand the second run its predecessor's
// final psi, which is the RF_cellwise trap one level out. Nothing else in the
// suite would notice: the run completes, and the answer is plausible.
class WarmStartingField : public FieldModel
{
public:
    static constexpr double PSI0 = 0.5;

    WarmStartingField() : FieldModel(buildSpec()) {}

    static FieldModelSpec buildSpec()
    {
        FieldModelSpec s;
        s.dofs = {{"psi", "the field unknown", "1", /* differential */ true}};
        s.geometry = {{"g", "metric factor multiplying the diffusivity", "1"}};
        s.label = "x";
        // Not the default "Field": the netCDF case below has to be able to tell
        // a group named from the spec from one named by a string literal.
        s.name = "WarmStart";
        return s;
    }

    void FieldResidual(VectorRef out, Vector const &psi, Vector const &dpsidt,
                       GlobalState const &states, std::vector<Position> const &,
                       Vector const &weights, Time) override
    {
        double integral = 0.0;
        for (Index j = 0; j < weights.size(); ++j)
            integral += weights(j) * states[j].u(0);
        out(0) = dpsidt(0) - (integral - psi(0));

        lastPsi = psi(0);
        warm = true;
    }

    void Geometry(VectorRef out, Vector const &psi, Position x, Time) override
    {
        out(0) = 1.0 + psi(0) * std::cos(std::numbers::pi * x);
    }

    void dGeometry_dpsi(MatrixRef out, Vector const &, Position x, Time) override
    {
        out(0, 0) = std::cos(std::numbers::pi * x);
    }

    void FieldResidualPrime(FunctionalDerivativeArray &dR, FunctionalDerivativeArray &, MatrixRef dRdpsi,
                            MatrixRef dRddpsidt, Vector const &, Vector const &,
                            GlobalState const &, std::vector<Position> const &,
                            Vector const &weights, Time) override
    {
        dRdpsi(0, 0) = 1.0;
        dRddpsidt(0, 0) = 1.0;
        // Through Variable(), the whole (nVars, nPoints) matrix: dR[0][j] hands
        // back a State *by value* and the write would be discarded.
        dR[0].Variable().row(0) = -weights.transpose();
    }

    void InitialFieldValue(VectorRef out) override { out(0) = warm ? lastPsi : PSI0; }

    void resetForRun() override
    {
        warm = false;
        lastPsi = 0.0;
    }

    /// True once a residual has been evaluated in this run, i.e. the tripwire is
    /// armed. Asked between runs, so that a reuse test cannot go quietly vacuous
    /// if the model stops being consulted at all.
    bool isWarm() const { return warm; }

private:
    bool warm = false;
    double lastPsi = 0.0;
};

/// Everything a coupled run owns, in destruction order: the solver first, so its
/// SUNContext outlives nothing that was made in it.
struct CoupledSolver
{
    std::unique_ptr<Grid> grid;
    std::unique_ptr<GeometricDiffusion> problem;
    std::shared_ptr<WarmStartingField> field;
    std::unique_ptr<SystemSolver> sys;
};

/// A coupled solver configured like `configure` above, plus the field model.
CoupledSolver makeCoupledSolver(Index cells, Index order, std::string const &stem)
{
    CoupledSolver c;
    c.grid = std::make_unique<Grid>(0.0, 1.0, cells);
    c.problem = std::make_unique<GeometricDiffusion>();
    c.field = std::make_shared<WarmStartingField>();
    c.sys = std::make_unique<SystemSolver>(*c.grid, order, c.problem.get());

    c.sys->setTau(1.0);
    c.sys->resetCoeffs();
    c.sys->setInputFile(stem);
    c.sys->setOutputCadence(T_FINAL);
    c.sys->setNOutput(11);
    c.sys->setInitialTime(0.0);
    c.sys->setMinStepSize(1e-12);
    c.sys->setTolerances({1e-8}, 1e-6);
    c.sys->setFieldModel(c.field);
    return c;
}

/// u at five interior points followed by every field unknown, out of yJac -- the
/// only copy of the solution that outlives destroySundials(). psi is in here
/// deliberately: a defect that moved only the field block and left u alone would
/// otherwise be invisible.
Vector coupledSample(SystemSolver &sys)
{
    Vector out(5 + sys.getFieldDOF());
    for (Index i = 0; i < 5; ++i)
        out(i) = sys.getSolution().u(0)(0.1 + 0.2 * i);
    for (Index f = 0; f < sys.getFieldDOF(); ++f)
        out(5 + f) = sys.getSolution().Field(f);
    return out;
}

double maxAbsDifference(Vector const &a, Vector const &b)
{
    BOOST_REQUIRE_EQUAL(a.size(), b.size());
    return (a - b).cwiseAbs().maxCoeff();
}

// TestDiffusion, counting physics evaluations. That is the unit PERFORMANCE.md
// asks for, and the only one in which the SER knobs below can be shown to do
// anything: they change how many continuation steps a solve takes, not what it
// converges to, and nothing exposes the step count.
class CountingDiffusion : public TestDiffusion
{
public:
    using TestDiffusion::TestDiffusion;

    Value SigmaFn(Index i, const State &s, Position x, Time t) override
    {
        ++calls;
        return TestDiffusion::SigmaFn(i, s, x, t);
    }

    // Counted separately because the two are billed separately: a flux sweep is
    // ComputePhysics over every node, a derivative sweep is
    // ComputePhysicsDerivatives, and a solve spends different numbers of each.
    void dSigmaFn_dq(Index i, VectorRef v, const State &s, Position x, Time t) override
    {
        ++derivCalls;
        TestDiffusion::dSigmaFn_dq(i, v, s, x, t);
    }

    int calls = 0;
    int derivCalls = 0;
};

// TestDiffusion, recording the time each output slice's diagnostics are
// evaluated at, and throwing from that hook when asked to.
class DiagnosticDiffusion : public TestDiffusion
{
public:
    using TestDiffusion::TestDiffusion;

    void writeDiagnostics(DGSoln const &, DGSoln const &, double t, NetCDFIO &, size_t) override
    {
        times.push_back(t);
        if (fail)
            throw std::runtime_error("the diagnostics hook failed");
    }

    std::vector<double> times;
    bool fail = false;
};

} // namespace

BOOST_AUTO_TEST_SUITE(solver_lifecycle_tests)

BOOST_AUTO_TEST_CASE(the_three_phases_reproduce_runSolver_exactly)
{
    // The point of the refactor: runSolver() is now literally these three calls,
    // so the answers must agree bit for bit, not merely to a tolerance.
    Grid grid(0.0, 1.0, nCells);

    TestDiffusion composedProblem(lifecycle_config);
    SystemSolver composed(grid, k, &composedProblem);
    configure(composed, "lifecycle_composed");

    TestDiffusion phasedProblem(lifecycle_config);
    SystemSolver phased(grid, k, &phasedProblem);
    configure(phased, "lifecycle_phased");

    {
        CapturedOutput quiet;
        composed.runSolver(T_FINAL);

        phased.initialize();
        phased.integrate(T_FINAL);
        phased.destroySundials();
    }

    const Vector a = sample(composed), b = sample(phased);
    for (Index i = 0; i < a.size(); ++i)
        BOOST_TEST(a(i) == b(i), boost::test_tools::tolerance(0.0));

    // Not vacuous: the solution is actually nonzero.
    BOOST_TEST(a.norm() > 1e-8);

    removeOutput("lifecycle_composed");
    removeOutput("lifecycle_phased");
}

BOOST_AUTO_TEST_CASE(destroy_is_safe_without_initialize_and_when_repeated)
{
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, "lifecycle_destroy");

    // Never initialised: every handle is still null and there is nothing to do.
    BOOST_CHECK_NO_THROW(sys.destroySundials());

    {
        CapturedOutput quiet;
        sys.initialize();
        sys.integrate(T_FINAL);
    }

    // Idempotent. runSolver's catch-and-rethrow depends on this: it calls
    // destroySundials() on the failure path and again on the normal one.
    BOOST_CHECK_NO_THROW(sys.destroySundials());
    BOOST_CHECK_NO_THROW(sys.destroySundials());
    BOOST_CHECK_NO_THROW(sys.destroySundials());

    removeOutput("lifecycle_destroy");
}

BOOST_AUTO_TEST_CASE(integrate_without_initialize_is_reported)
{
    // Reachable only now that the phases are separate, and the failure it would
    // otherwise produce is a null-pointer dereference inside IDA.
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, "lifecycle_uninit");

    BOOST_CHECK_THROW(sys.integrate(T_FINAL), std::logic_error);
}

BOOST_AUTO_TEST_CASE(initialize_can_be_called_again_after_destroy)
{
    // `ctx` belongs to the SystemSolver, not to a run, so it must survive
    // destroySundials(): freeing it there is what used to make a second
    // initialize() fail at IDACreate with "Sundials Initialization Error". This
    // pins that one property, and the initial condition it rebuilds.
    //
    // It stops at initialize() deliberately, and covers only what that call
    // rebuilds. Completing a second *integration* is
    // a_second_integration_on_one_solver_matches_a_fresh_one below.
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, "lifecycle_twice");

    {
        CapturedOutput quiet;
        sys.initialize();
        sys.integrate(T_FINAL);
        sys.destroySundials();
    }
    const Vector solved = sample(sys);
    BOOST_TEST(solved.norm() > 1e-8);

    // The part that must still work: allocate again on the same object.
    // Captured without asserting inside -- Boost writes failures to stdout, so an
    // assertion that fires while captured is swallowed (Tests/README.md).
    std::string failure;
    {
        CapturedOutput quiet;
        try
        {
            sys.initialize();
        }
        catch (std::exception const &e)
        {
            failure = e.what();
        }
    }
    BOOST_TEST(failure.empty(), "second initialize() threw: " << failure);

    // And it rebuilt the initial condition rather than keeping the solved state.
    // TestDiffusion decays as exp(-t (pi/2)^2), so after T_FINAL every point is
    // strictly smaller than it started.
    const Vector restarted = sample(sys);
    for (Index i = 0; i < restarted.size(); ++i)
        BOOST_TEST(restarted(i) > solved(i),
                   "point " << i << ": re-initialised " << restarted(i)
                            << " should exceed solved " << solved(i));

    sys.destroySundials();
    removeOutput("lifecycle_twice");
}

BOOST_AUTO_TEST_CASE(yJac_holds_the_initial_condition_after_initialize_alone)
{
    // yJac used to be uninitialised memory until the end of a run, so anything
    // reading "the solution" between initialize() and integrate() -- which only
    // the split makes possible -- got garbage. setInitialConditions now seeds it.
    //
    // TestDiffusion's initial condition is a Gaussian centred at 0, so on [0, 1]
    // it is positive and decreasing. Both properties would be lost on garbage.
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, "lifecycle_ic");

    {
        CapturedOutput quiet;
        sys.initialize();
    }

    const Vector u = sample(sys);
    for (Index i = 0; i < u.size(); ++i)
    {
        BOOST_TEST(std::isfinite(u(i)));
        BOOST_TEST(u(i) > 0.0, "u(" << 0.1 + 0.2 * i << ") = " << u(i));
    }
    for (Index i = 1; i < u.size(); ++i)
        BOOST_TEST(u(i) < u(i - 1));

    sys.destroySundials();
    removeOutput("lifecycle_ic");
}

BOOST_AUTO_TEST_CASE(a_failed_run_still_frees_its_resources)
{
    // The other thing the split bought: runSolver() catches, frees and rethrows.
    // Before, every N_VDestroy and SUNLinSolFree sat after the time loop, so a
    // run that threw leaked the whole SUNDIALS state and left its output streams
    // open.
    //
    // integrate() throws when t0 is past tFinal, which is a failure it can be
    // made to hit deterministically. What is checked afterwards is the state of
    // the object: nulled handles and closed streams mean destroySundials() ran on
    // the exceptional path.
    const std::string stem = "lifecycle_failed";
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    sys.setWriteDatFile(true); // so there is a stream to leave open
    sys.setInitialTime(1.0);   // after tFinal

    // Captured without asserting inside; the message is checked afterwards, which
    // also pins that this is the failure we meant to provoke rather than some
    // other runtime_error on the way.
    std::string message;
    {
        CapturedOutput quiet;
        try
        {
            sys.runSolver(T_FINAL);
        }
        catch (std::runtime_error const &e)
        {
            message = e.what();
        }
    }
    BOOST_TEST(message == "Simulation ends before it begins.", message);

    BOOST_TEST(sys.IDA_mem == nullptr);
    BOOST_TEST(sys.LS == nullptr);
    BOOST_TEST(sys.sunMat == nullptr);
    BOOST_TEST(sys.Y == nullptr);
    BOOST_TEST(sys.dYdt == nullptr);
    BOOST_TEST(sys.constraints == nullptr);
    BOOST_TEST(sys.id == nullptr);
    BOOST_TEST(sys.res == nullptr);
    BOOST_TEST(sys.absTolVec == nullptr);
    BOOST_TEST(!sys.out0.is_open());

    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(a_steady_solve_may_start_after_t_final)
{
    // run_ss() calls runSolver(0), and integrate() used to refuse any t0 past
    // tFinal before it knew the run was a steady one -- so no steady solve could
    // start at t_initial > 0. That is the only way to steady-solve a case whose
    // inputs switch on in time, since a steady solve freezes them at t_initial.
    // Every steady mode, TimeMarch included: armed termination runs its time
    // loop past tFinal. a_failed_run_still_frees_its_resources pins that a
    // transient started after tFinal is still refused.
    //
    // TestDiffusion's lower boundary is u(0, t) = exp(-pi^2 t / 4), so the
    // answers also pin what t_initial means. PseudoTransient and Newton freeze
    // the datum at t_initial = 1 and land on exp(-pi^2/4) (1 - x); TimeMarch
    // advances time, the datum decays, and it lands near zero.
    for (auto mode : {SystemSolver::SteadyMode::PseudoTransient,
                      SystemSolver::SteadyMode::Newton,
                      SystemSolver::SteadyMode::TimeMarch})
    {
        const std::string stem = "lifecycle_late_steady";
        Grid grid(0.0, 1.0, nCells);
        TestDiffusion problem(lifecycle_config);
        SystemSolver sys(grid, k, &problem);
        configure(sys, stem);
        sys.setSteadyMode(mode);
        sys.setSteadyStateTolerance(1e-10);
        sys.setInitialTime(1.0);

        std::string message;
        {
            CapturedOutput quiet;
            try
            {
                sys.runSolver(0.0);
            }
            catch (std::runtime_error const &e)
            {
                message = e.what();
            }
        }
        BOOST_TEST(message.empty(), message);

        const Vector u = sample(sys);
        const double frozen = std::exp(-M_PI_2 * M_PI_2);
        for (Index i = 0; i < u.size(); ++i)
        {
            const double x = 0.1 + 0.2 * i;
            if (mode == SystemSolver::SteadyMode::TimeMarch)
                BOOST_TEST(std::abs(u(i)) < 1e-6, "u(" << x << ") = " << u(i));
            else
                BOOST_TEST(u(i) == frozen * (1.0 - x), boost::test_tools::tolerance(1e-8));
        }

        removeOutput(stem);
    }
}

BOOST_AUTO_TEST_CASE(aggressive_timesteps_is_accepted_and_gives_the_same_answer)
{
    // IDASetEtaMax changes how fast IDA may grow the step, not what it converges
    // to, so the answer must agree to the integration tolerance.
    Grid grid(0.0, 1.0, nCells);

    TestDiffusion defaultProblem(lifecycle_config);
    SystemSolver defaultSteps(grid, k, &defaultProblem);
    configure(defaultSteps, "lifecycle_eta_default");

    TestDiffusion aggressiveProblem(lifecycle_config);
    SystemSolver aggressiveSteps(grid, k, &aggressiveProblem);
    configure(aggressiveSteps, "lifecycle_eta_aggressive");
    aggressiveSteps.setAggressiveTimesteps(true);

    std::string failure;
    {
        CapturedOutput quiet;
        defaultSteps.runSolver(T_FINAL);
        try
        {
            aggressiveSteps.runSolver(T_FINAL);
        }
        catch (std::exception const &e)
        {
            failure = e.what();
        }
    }
    BOOST_TEST(failure.empty(), "aggressive timesteps threw: " << failure);

    const Vector a = sample(defaultSteps), b = sample(aggressiveSteps);
    for (Index i = 0; i < a.size(); ++i)
        BOOST_TEST(a(i) == b(i), boost::test_tools::tolerance(1e-5));

    removeOutput("lifecycle_eta_default");
    removeOutput("lifecycle_eta_aggressive");
}

BOOST_AUTO_TEST_CASE(the_id_vector_marks_u_differential_and_nothing_else)
{
    // IDASetId tells IDA which components are differential and which algebraic,
    // and IDA_YA_YDP_INIT uses that to decide which parts of y to solve for and
    // which parts of y' to compute. Getting it wrong does not fail loudly -- it
    // just initialises a different problem.
    //
    // Which is what happened. initialize() built the vector with
    //
    //     isDifferential.u(v).getCoeff(i).second.Constant(k + 1, 1.0);
    //
    // and Eigen's Constant is a *static factory*: legal through an instance,
    // returns a fresh expression, result discarded. So the loop did nothing, `id`
    // kept the zeros from zeroCoeffs(), and IDA was told the whole system was
    // algebraic. Nothing warned, because Constant is not [[nodiscard]] and the
    // statement declares no unused variable -- so the only thing that can catch a
    // repeat is a test that looks at the vector.
    //
    // Exact counts, not just "nonzero": u contributes one per coefficient per cell
    // and everything else -- q, sigma, lambda, and the aux and scalar blocks -- has
    // to stay algebraic, so the L1 norm pins both halves at once.
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, "lifecycle_id");

    {
        CapturedOutput quiet;
        sys.initialize();
    }

    // TestDiffusion is one variable with no scalars and no aux variables.
    const double expected = 1.0 * nCells * (k + 1);
    BOOST_TEST(N_VL1Norm(sys.id) == expected, boost::test_tools::tolerance(0.0));
    BOOST_TEST(N_VMaxNorm(sys.id) == 1.0, boost::test_tools::tolerance(0.0));

    {
        CapturedOutput quiet;
        sys.destroySundials();
    }
    removeOutput("lifecycle_id");
}

BOOST_AUTO_TEST_CASE(initialize_leaves_the_corrected_initial_condition_in_Y)
{
    // t0 output reports the state the time integration actually starts from, which
    // means the CalcIC-corrected one, not the guess fed to CalcIC.
    //
    // IDACalcIC keeps its answer inside IDA; Y and dYdt only receive it when
    // IDAGetConsistentIC is called. That call used to happen inside the debugDat
    // branch and, later, for an armed dG/dt gate -- so the t0 timeslice reported the
    // pre-CalcIC state on an ordinary run and the corrected one under
    // WriteDebugDatFiles. It is unconditional now, and this pins that: asking IDA
    // again must produce no further change, because Y already holds what IDA has.
    //
    // The difference is confined to the algebraic fields. u is differential, so
    // CalcIC holds it fixed and the u in t0 output is unchanged by any of this --
    // which is why the regression suite, which compares only u, cannot see the
    // change at all.
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, "lifecycle_consistent_ic");

    {
        CapturedOutput quiet;
        sys.initialize();
    }

    N_Vector Ycheck = N_VClone(sys.Y), dYcheck = N_VClone(sys.dYdt);
    IDAGetConsistentIC(sys.IDA_mem, Ycheck, dYcheck);

    N_VLinearSum(1.0, sys.Y, -1.0, Ycheck, Ycheck);
    N_VLinearSum(1.0, sys.dYdt, -1.0, dYcheck, dYcheck);

    const double dY = N_VMaxNorm(Ycheck), ddY = N_VMaxNorm(dYcheck);
    N_VDestroy(Ycheck);
    N_VDestroy(dYcheck);

    BOOST_TEST(dY == 0.0, boost::test_tools::tolerance(0.0));
    BOOST_TEST(ddY == 0.0, boost::test_tools::tolerance(0.0));

    {
        CapturedOutput quiet;
        sys.destroySundials();
    }
    removeOutput("lifecycle_consistent_ic");
}

BOOST_AUTO_TEST_CASE(a_cold_start_begins_with_consistent_algebraic_derivatives)
{
    // IDA_YA_YDP_INIT makes algebraic *values* and differential *derivatives*
    // consistent, and leaves the algebraic components of y' at zero. On a
    // diffusing u, q and sigma are moving, so IDA's predictor carried an error
    // of h |y'| in them -- first order where its error test expects second --
    // and at a tight tolerance the first step had to fall below MinStepSize's
    // default to pass. initialize() now solves G_z z' = -G_t - G_u u' after
    // IDACalcIC on a cold start, as it does on a projected restart. So the
    // algebraic rows' total derivative along (1, y') vanishes, which it does not
    // with z' = 0. TestDiffusion's Dirichlet data move with time, so this also
    // needs its dLowerBoundary_dt and dUpperBoundary_dt: without them the q rows
    // of the cell at each end are out by exactly the omitted term.
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, "lifecycle_cold_algebraic");
    {
        CapturedOutput quiet;
        sys.initialize();
    }
    BOOST_REQUIRE(sys.initialConditionWasCorrected());
    BOOST_TEST(sys.consistentDerivativeChange <= 1e-14);

    // d/dt of the algebraic rows along (1, y'), y' held fixed.
    auto alongTrajectory = [&](N_Vector dY)
    {
        const double e = 1e-6;
        N_Vector Yp = N_VClone(sys.Y), Ym = N_VClone(sys.Y), Fp = N_VClone(sys.Y), Fm = N_VClone(sys.Y);
        N_VLinearSum(1.0, sys.Y, e, dY, Yp);
        N_VLinearSum(1.0, sys.Y, -e, dY, Ym);
        sys.residual(e, Yp, dY, Fp);
        sys.residual(-e, Ym, dY, Fm);
        double const *pp = N_VGetArrayPointer(Fp), *m = N_VGetArrayPointer(Fm),
                     *isDiff = N_VGetArrayPointer(sys.id);
        double worst = 0.0;
        for (sunindextype i = 0; i < N_VGetLength(Fp); ++i)
            if (isDiff[i] == 0.0)
                worst = std::max(worst, std::abs(pp[i] - m[i]) / (2.0 * e));
        for (N_Vector v : {Yp, Ym, Fp, Fm})
            N_VDestroy(v);
        return worst;
    };
    const double consistent = alongTrajectory(sys.dYdt);
    N_Vector differentialOnly = N_VClone(sys.dYdt);
    N_VProd(sys.dYdt, sys.id, differentialOnly);
    const double zeroed = alongTrajectory(differentialOnly);
    N_VDestroy(differentialOnly);
    BOOST_TEST_MESSAGE("d/dt of the algebraic rows along y': " << consistent << " solved, "
                                                               << zeroed << " with z' = 0");
    BOOST_TEST(zeroed > 1e-2);
    BOOST_TEST(consistent < 1e-6 * zeroed);

    {
        CapturedOutput quiet;
        sys.destroySundials();
    }
    removeOutput("lifecycle_cold_algebraic");
}

BOOST_AUTO_TEST_CASE(the_algebraic_derivative_solve_raises_alpha_until_it_converges)
{
    // The refinement contracts by about s / alpha per correction, s being the
    // problem's fastest rate, so an alpha below s stalls it. alpha used to be
    // 1e8 / delta_t, and Shestakov's delta_t = 1e3 made it 1e5: the defect sat
    // at 4-18% and IDA started from that. Started here from alpha = 1, far
    // below this discretisation's stiffness, the solve has to find its own
    // alpha -- and land on the y' the default start gives, because alpha sets
    // the rate and not the answer.
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, "lifecycle_alpha");
    {
        CapturedOutput quiet;
        sys.initialize();
    }
    BOOST_REQUIRE(sys.initialConditionWasCorrected());
    const double defaultAlpha = sys.consistentDerivativeAlpha;
    BOOST_TEST(sys.consistentDerivativeBuilds == 1);

    N_Vector reference = N_VClone(sys.dYdt), fromLow = N_VClone(sys.dYdt);
    N_VScale(1.0, sys.dYdt, reference);
    N_VScale(1.0, sys.dYdt, fromLow);
    sys.consistentDerivativeAlpha = 1.0;
    sys.consistentAlgebraicDerivatives(sys.Y, fromLow, 0.0);
    sys.consistentDerivativeAlpha = defaultAlpha;
    BOOST_TEST_MESSAGE("from alpha = 1: " << sys.consistentDerivativePasses << " passes, "
                                          << sys.consistentDerivativeBuilds << " builds, alpha "
                                          << sys.consistentDerivativeAlphaUsed << ", last change "
                                          << sys.consistentDerivativeChange);
    BOOST_TEST(sys.consistentDerivativeBuilds > 1);
    BOOST_TEST(sys.consistentDerivativeAlphaUsed > 1e3);
    BOOST_TEST(sys.consistentDerivativeChange <= 1e-14);

    double gap = 0.0, size = 0.0;
    double const *r = N_VGetArrayPointer(reference), *l = N_VGetArrayPointer(fromLow);
    for (sunindextype i = 0; i < N_VGetLength(reference); ++i)
    {
        gap = std::max(gap, std::abs(r[i] - l[i]));
        size = std::max(size, std::abs(r[i]));
    }
    BOOST_TEST_MESSAGE("|y'(alpha = 1 start) - y'(default start)| = " << gap << " against " << size);
    BOOST_TEST(gap <= 1e-10 * size);
    N_VDestroy(reference);
    N_VDestroy(fromLow);

    {
        CapturedOutput quiet;
        sys.destroySundials();
    }
    removeOutput("lifecycle_alpha");
}

BOOST_AUTO_TEST_CASE(algebraic_derivatives_do_not_depend_on_alpha_where_an_algebraic_row_reads_du_dt)
{
    // ScalarTestLD3's controller scalar J is algebraic and its row reads dM/dt,
    // i.e. du/dt, so differentiating it brings in u'', which only the
    // differentiated differential rows pin down. J(alpha)'s algebraic rows are
    // G_y + alpha G_y' there: a right-hand side of -G_t alone left
    // alpha G_y' u' in the answer, and holding x_d = u' threw u'' away and left
    // a mode the iteration could not damp at any alpha -- raising alpha to beat
    // it took it to 1e33 and the regression config's first step failed. Solved as
    // the total derivative of every row, the answer does not involve alpha: three
    // starts a decade apart must converge and agree, to the alpha eps |G_y' u'|
    // that row's cancellation leaves.
    const toml::value config = u8R"(
        [DiffusionProblem]
        gamma = 1.0
        gamma_d = -0.1
        gamma_I = -0.5
    )"_toml;
    Grid grid(-1.0, 1.0, 8);
    ScalarTestLD3 problem(config, grid);
    SystemSolver sys(grid, 3, &problem);
    configure(sys, "lifecycle_ld3_alpha");
    sys.setTolerances({1e-3}, 1e-4);
    {
        CapturedOutput quiet;
        sys.initialize();
    }
    BOOST_REQUIRE(sys.initialConditionWasCorrected());

    N_Vector start = N_VClone(sys.dYdt);
    N_VScale(1.0, sys.dYdt, start);
    std::vector<std::vector<double>> answers;
    const double defaultAlpha = sys.consistentDerivativeAlpha;
    const double alphaStarts[] = {1e6, 1e7, 1e8};
    double alphaMax = 0.0;
    for (double a : alphaStarts)
        alphaMax = std::max(alphaMax, a);
    for (double alpha0 : alphaStarts)
    {
        N_Vector dY = N_VClone(sys.dYdt);
        N_VScale(1.0, start, dY);
        sys.consistentDerivativeAlpha = alpha0;
        sys.consistentAlgebraicDerivatives(sys.Y, dY, 0.0);
        BOOST_TEST_MESSAGE("from alpha = " << alpha0 << ": " << sys.consistentDerivativePasses
                                           << " passes, " << sys.consistentDerivativeBuilds
                                           << " builds, alpha " << sys.consistentDerivativeAlphaUsed
                                           << ", last change " << sys.consistentDerivativeChange);
        BOOST_TEST(sys.consistentDerivativeChange <= 1e-12);
        BOOST_TEST(sys.consistentDerivativeAlphaUsed <= 1e10);
        double const *p = N_VGetArrayPointer(dY);
        answers.emplace_back(p, p + N_VGetLength(dY));
        N_VDestroy(dY);
    }
    sys.consistentDerivativeAlpha = defaultAlpha;
    N_VDestroy(start);

    double gap = 0.0, size = 0.0;
    for (std::size_t i = 0; i < answers[0].size(); ++i)
    {
        size = std::max(size, std::abs(answers[1][i]));
        gap = std::max({gap, std::abs(answers[0][i] - answers[1][i]), std::abs(answers[2][i] - answers[1][i])});
    }
    // The bound is the cancellation the comment above names, not a round
    // figure: agreement is limited by alpha eps, and alpha reaches 1e8 here, so
    // eps alphaMax is already 2.2e-8. The fixed 1e-8 this once asserted was
    // therefore tighter than its own justification allows, and held only
    // because -march=native happened to resolve to AVX2. On a host where it
    // reaches AVX-512 the extra fused multiply-adds take the spread to 1.1e-8
    // relative and the test failed with nothing wrong. The factor of four is
    // headroom over the constant in front of alpha eps, which is not 1; an
    // actual dependence on alpha is O(1) relative, seven orders above this.
    const double tol = 4.0 * alphaMax * std::numeric_limits<double>::epsilon();
    BOOST_TEST_MESSAGE("y' spread over the three starts: " << gap << " against " << size
                                                           << ", tolerance " << tol * size);
    BOOST_TEST(gap <= tol * size);

    {
        CapturedOutput quiet;
        sys.destroySundials();
    }
    removeOutput("lifecycle_ld3_alpha");
}

BOOST_AUTO_TEST_CASE(a_second_integration_on_one_solver_matches_a_fresh_one)
{
    // A second full integration on the same SystemSolver used to fail: IDASolve
    // returned IDA_ERR_FAIL (-3) on the first step of the second run. This pins
    // that it now works, and that it gives the *same answer* a fresh solver
    // would -- bit for bit, which is a stronger claim than "it completes" and is
    // the one that broke first.
    //
    // Two defects combined to produce that failure, and it took both:
    //
    //  * `id` was all zeros (Eigen's Constant used as though it mutated in
    //    place), so IDASetId told IDA the whole system was algebraic and
    //    IDA_YA_YDP_INIT solved the wrong initialisation problem. A first run
    //    survived it; and IDACalcIC's return value was discarded, so when a
    //    second run did not survive it, the run carried on from IDA's partial,
    //    constraint-violating state. IDA's error test includes the algebraic
    //    components, whose error estimate is then independent of h, so the step
    //    could not be made small enough to pass -- hence ten error-test failures
    //    and IDA_ERR_FAIL. Both fixed in 536d856.
    //
    //  * What made the *second* run different from the first: initialiseMatrices
    //    filled RF_cellwise and L_global with boundary data at a hardcoded
    //    t = 0.0, and initialize() skips it when already initialised. So on a
    //    re-initialise those arrays still held the previous run's *final-time*
    //    boundary values, and setInitialConditions solved its initial dydt out
    //    of them. They are now sized there and filled by
    //    updateBoundaryConditions(t0), which is also what makes a first run with
    //    t0 != 0 correct.
    //
    // The bit-for-bit tolerance is deliberate and load bearing: with the stale
    // boundary data the second run still completed, and still looked right to
    // any reasonable tolerance -- it was off by 1.7e-10. Only an exact
    // comparison against a fresh solver saw it.
    Grid grid(0.0, 1.0, nCells);

    TestDiffusion freshProblem(lifecycle_config);
    SystemSolver fresh(grid, k, &freshProblem);
    configure(fresh, "lifecycle_reuse_fresh");

    TestDiffusion reusedProblem(lifecycle_config);
    SystemSolver reused(grid, k, &reusedProblem);
    configure(reused, "lifecycle_reuse_reused");

    {
        CapturedOutput quiet;
        fresh.runSolver(T_FINAL);

        // Three runs, not two: the second is the one that used to fail, and a
        // third catches anything that accumulates rather than simply differing
        // from the first.
        reused.runSolver(T_FINAL);
        reused.runSolver(T_FINAL);
        reused.runSolver(T_FINAL);
    }

    const Vector want = sample(fresh), got = sample(reused);
    for (Index i = 0; i < want.size(); ++i)
        BOOST_TEST(got(i) == want(i), boost::test_tools::tolerance(0.0));

    // Not vacuous.
    BOOST_TEST(want.norm() > 1e-8);

    removeOutput("lifecycle_reuse_fresh");
    removeOutput("lifecycle_reuse_reused");
}

BOOST_AUTO_TEST_CASE(the_initial_condition_uses_boundary_data_at_t0)
{
    // The other half of the fix above, isolated. RF_cellwise and L_global carry
    // the Dirichlet and Neumann boundary data that the initial dydt is solved out
    // of, and they are functions of time. initialiseMatrices used to fill them at
    // a hardcoded 0.0; they are now sized there and filled by
    // updateBoundaryConditions(t0) from setInitialConditions.
    //
    // What this pins is the *time they were evaluated at*, which is the whole of
    // the invariant and is not otherwise observable: with every fixture in the
    // tree starting at zero, a return to the hardcoded 0.0 would go unnoticed.
    //
    // Deliberately not asserted here: that the initial condition satisfies the t0
    // boundary conditions. TestDiffusion's InitialValue is its exact solution at
    // t = 0, so at any other t0 the initial profile and the boundary functions
    // genuinely disagree -- the same trap that got LinearDiffusion's UseMMS
    // removed. That is a property of the fixture, not of the solver.
    constexpr double T_START = 0.5;
    Grid grid(0.0, 1.0, nCells);

    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, "lifecycle_t0_boundaries");
    sys.setInitialTime(T_START);

    // The boundary data really is time dependent here, or the test proves nothing.
    BOOST_TEST(problem.LowerBoundary(0, T_START) != problem.LowerBoundary(0, 0.0));

    auto boundaryData = [&sys]
    {
        Vector out(sys.RF_cellwise.size() * sys.RF_cellwise[0].size() +
                   sys.L_global.size());
        Index at = 0;
        for (auto const &rf : sys.RF_cellwise)
        {
            out.segment(at, rf.size()) = rf;
            at += rf.size();
        }
        out.segment(at, sys.L_global.size()) = sys.L_global;
        return out;
    };

    {
        CapturedOutput quiet;
        sys.initialize();
    }
    const Vector afterInitialize = boundaryData();

    sys.updateBoundaryConditions(0.0);
    const Vector atZero = boundaryData();

    sys.updateBoundaryConditions(T_START);
    const Vector atT0 = boundaryData();

    // The state initialize() left behind is the t0 one, not the t = 0 one.
    for (Index i = 0; i < afterInitialize.size(); ++i)
        BOOST_TEST(afterInitialize(i) == atT0(i), boost::test_tools::tolerance(0.0));
    BOOST_TEST((afterInitialize - atZero).norm() > 1e-8,
               "boundary data at t0 = " << T_START << " is indistinguishable from t = 0; "
               "either the fixture stopped being time dependent or the fill is hardcoded again");

    {
        CapturedOutput quiet;
        sys.destroySundials();
    }
    removeOutput("lifecycle_t0_boundaries");
}

// How many residual evaluations IDA itself has made. Zero until something asks
// IDA to solve: IDAInit clears the counter, and nothing else in initialize()
// goes through IDA. So on a path that skips IDACalcIC this stays at zero, and
// MaNTA's own nResidualEvals -- which the debug .dat blocks and the steady solve
// also increment -- would not distinguish the two. The IDAReInit that hands IDA
// the consistent algebraic derivatives clears the counter again, so what it had
// counted by then is added back.
long idaResidualEvals(SystemSolver &sys)
{
    long n = -1;
    BOOST_REQUIRE(IDAGetNumResEvals(sys.IDA_mem, &n) == IDA_SUCCESS);
    return n + sys.idaResidualEvalsBeforeReinit;
}

BOOST_AUTO_TEST_CASE(the_reported_dirichlet_trace_follows_the_boundary_datum)
{
    // A Dirichlet trace entry is an unknown that appears in no equation: its row
    // and column in K_global are identically zero, imposeDirichletTraceRows pins
    // the correction to zero and residual() never writes the row, so nothing in
    // the integration can move it. It therefore has to be written by whoever
    // wants it right, and the datum it should hold is a function of time.
    //
    // It used to be written once, by setInitialConditions, and then left --
    // reporting g_D(t0) for the whole run, or on a cold start not even that,
    // since EvaluateLambda overwrites the datum with {{u}} a few lines after
    // ApplyDirichletBCs applies it. Measured on Tests/RegressionTests/MatTest,
    // whose g_D decays like exp(-t pi^2 / 4): at t = 0.5 the restart file's
    // lower-face trace held 0.99999993 against a datum of 0.29121, with the
    // first interior trace node at 0.28962 -- discontinuous from its own
    // neighbour by a factor of three.
    //
    // TestDiffusion's boundaries are its exact solution sampled at the two ends,
    // so they genuinely move; that is checked below rather than assumed, because
    // every other fixture here has constant boundary data and would pass this
    // test with the fix removed.
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, "lifecycle_dirichlet_trace");

    const double gLower = problem.LowerBoundary(0, T_FINAL);
    const double gUpper = problem.UpperBoundary(0, T_FINAL);
    BOOST_TEST(gLower != problem.LowerBoundary(0, 0.0));
    BOOST_TEST(gUpper != problem.UpperBoundary(0, 0.0));

    {
        CapturedOutput quiet;
        sys.runSolver(T_FINAL);
    }

    // yJac is what outlives the run and what PyRunner::getSolution reads; it is
    // filled by captureState() from the same memory the restart file's DOF
    // vector is written from, so this covers both.
    BOOST_TEST(sys.yJac.lambda(0)(0) == gLower, boost::test_tools::tolerance(1e-15));
    BOOST_TEST(sys.yJac.lambda(0)(nCells) == gUpper, boost::test_tools::tolerance(1e-15));

    {
        CapturedOutput quiet;
        sys.destroySundials();
    }
    removeOutput("lifecycle_dirichlet_trace");
}

BOOST_AUTO_TEST_CASE(only_a_time_marching_run_pays_for_calcic)
{
    // IDACalcIC exists to make the state IDA takes its *first step* from
    // consistent with the algebraic constraints. A PseudoTransient or Newton run
    // never takes one -- solveSteadyState drives the whole residual to zero from
    // Y with KINSOL -- so everything CalcIC computes there is overwritten by the
    // first accepted continuation step.
    //
    // It is not free and it is not safe. It is a damped Newton solve in its own
    // right, and it fails on initial conditions a steady solve handles without
    // difficulty: python-examples/jardin-critical-gradient records IDA_CONV_FAIL
    // (-4) from starting at the *exact* steady state, which is the one guess a
    // steady solve would have accepted immediately. Requiring it ahead of a solve
    // that does not need it turns runs that would converge into runs that never
    // start.
    //
    // Measured on python-examples/park-convergence at 8 cells, k = 3: 256 -> 192
    // physics evaluations for Newton and 352 -> 288 for PseudoTransient, with the
    // converged answer identical bit for bit in both.
    //
    // Three solvers, because the condition is solvesForSteadyState() -- the
    // conjunction of steady-state *termination* and a mode that is not TimeMarch
    // -- and each half of it has to be shown to matter. Only initialize() is
    // called: the counter is read before anything can add to it.
    struct Case
    {
        const char *stem;
        bool armTermination;
        SystemSolver::SteadyMode mode;
        bool expectCalcIC;
    };

    const Case cases[] = {
        // A plain transient. No termination armed, so the mode is not consulted
        // at all and the default PseudoTransient must not be read as a steady
        // solve -- that pairing is the trap solvesForSteadyState() exists for.
        {"lifecycle_calcic_transient", false, SystemSolver::SteadyMode::PseudoTransient, true},
        // Termination armed, but the mode says integrate to it. This is
        // run_ss() with SteadyStateSolver = "TimeMarch", which does take IDA
        // steps and so still needs a consistent state to start from.
        {"lifecycle_calcic_timemarch", true, SystemSolver::SteadyMode::TimeMarch, true},
        // The steady path proper.
        {"lifecycle_calcic_steady", true, SystemSolver::SteadyMode::PseudoTransient, false},
    };

    for (Case const &c : cases)
    {
        Grid grid(0.0, 1.0, nCells);
        TestDiffusion problem(lifecycle_config);
        SystemSolver sys(grid, k, &problem);
        configure(sys, c.stem);
        sys.setSteadyMode(c.mode);
        if (c.armTermination)
            sys.setSteadyStateTolerance(1e-10);

        BOOST_TEST(sys.solvesForSteadyState() == !c.expectCalcIC);

        {
            CapturedOutput quiet;
            sys.initialize();
        }

        const long nre = idaResidualEvals(sys);
        if (c.expectCalcIC)
            BOOST_TEST(nre > 0,
                       "" << c.stem << ": IDACalcIC was skipped on a run that "
                          "will hand the state to IDA");
        else
            BOOST_TEST(nre == 0,
                       "" << c.stem << ": IDA evaluated the residual " << nre
                          << " times during initialize(), so IDACalcIC still ran "
                             "on a path that discards its answer");

        {
            CapturedOutput quiet;
            sys.destroySundials();
        }
        removeOutput(c.stem);
    }
}

BOOST_AUTO_TEST_CASE(skipping_calcic_leaves_the_steady_answer_alone)
{
    // The other half of the case above: what the steady solve converges to must
    // not depend on whether a discarded correction was computed first. Same
    // closed form as a_steady_solve_writes_its_answer_to_the_output_file --
    // TestDiffusion with Centre = 0 has the exact steady state u = 1 - x, degree
    // 1 and so exactly representable -- but checked here at both modes, because
    // Newton starts from an infinite pseudo-timestep and is the mode least
    // tolerant of a poor initial iterate.
    for (auto mode : {SystemSolver::SteadyMode::PseudoTransient,
                      SystemSolver::SteadyMode::Newton})
    {
        const std::string stem = "lifecycle_calcic_answer";
        Grid grid(0.0, 1.0, nCells);
        TestDiffusion problem(lifecycle_config);
        SystemSolver sys(grid, k, &problem);
        configure(sys, stem);
        sys.setSteadyMode(mode);
        sys.setSteadyStateTolerance(1e-10);

        {
            CapturedOutput quiet;
            sys.runSolver(T_FINAL);
        }

        const Vector u = sample(sys);
        for (Index i = 0; i < u.size(); ++i)
        {
            const double x = 0.1 + 0.2 * i;
            BOOST_TEST(u(i) == 1.0 - x, boost::test_tools::tolerance(1e-8));
        }

        removeOutput(stem);
    }
}

BOOST_AUTO_TEST_CASE(a_steady_solve_writes_its_answer_to_the_output_file)
{
    // Every output call used to live inside the time loop, so a PseudoTransient
    // or Newton run wrote nothing at all: the .nc held the single t0 timeslice
    // that initialiseNetCDF puts there during initialize(), which is the
    // *initial condition*, and the .dat held one block of the same. The answer
    // reached yJac and the restart file's Y, so the Python surface -- which
    // reads yJac -- always looked right and only the files were wrong. Every
    // steady run in this tree is driven from Python, which is how it survived.
    //
    // TestDiffusion is kappa u_xx = 0 with Dirichlet ends frozen at t0, and
    // Centre = 0 puts those at u(0) = cos(0) = 1 and u(1) = cos(pi/2) = 0. The
    // steady state is therefore u = 1 - x exactly -- degree 1, so it sits in P_k
    // with room to spare and can be checked against the closed form rather than
    // against itself.
    const std::string stem = "lifecycle_steady_output";
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    sys.setSteadyStateTolerance(1e-10);

    {
        CapturedOutput quiet;
        sys.runSolver(T_FINAL);
    }

    // The solver reached the right answer, so anything missing below is the
    // output path rather than the solve.
    const Vector u = sample(sys);
    for (Index i = 0; i < u.size(); ++i)
    {
        const double x = 0.1 + 0.2 * i;
        BOOST_TEST(u(i) == 1.0 - x, boost::test_tools::tolerance(1e-8));
    }

    netCDF::NcFile out;
    BOOST_CHECK_NO_THROW(out.open(stem + ".nc", netCDF::NcFile::FileMode::read));

    // Two slices: the initial condition, and the converged state.
    const size_t nSlices = out.getDim("t").getSize();
    BOOST_TEST(nSlices == 2u);

    std::vector<double> t(nSlices);
    out.getVar("t").getVar(t.data());
    BOOST_TEST(t[0] == 0.0, boost::test_tools::tolerance(0.0));
    BOOST_TEST(t[1] == SystemSolver::STEADY_STATE_TIME, boost::test_tools::tolerance(0.0));

    const size_t nX = out.getDim("x").getSize();
    std::vector<double> x(nX);
    out.getVar("x").getVar(x.data());

    // The last slice, read back through the same (t, x) layout WriteTimeslice
    // wrote it in.
    std::vector<double> uOut(nX), uInitial(nX);
    netCDF::NcVar uVar = out.getGroup(problem.getVariableName(0)).getVar("u");
    uVar.getVar({nSlices - 1, 0}, {1, nX}, uOut.data());
    uVar.getVar({0, 0}, {1, nX}, uInitial.data());

    for (size_t i = 0; i < nX; ++i)
        BOOST_TEST(uOut[i] == 1.0 - x[i], boost::test_tools::tolerance(1e-8));

    // Not vacuous: the two slices really are different states, so a regression
    // that wrote the initial condition twice would fail here rather than pass.
    double spread = 0.0;
    for (size_t i = 0; i < nX; ++i)
        spread = std::max(spread, std::abs(uOut[i] - uInitial[i]));
    BOOST_TEST(spread > 1e-2,
               "the two timeslices are indistinguishable; the converged state was not written");

    out.close();
    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(a_steady_slice_is_evaluated_at_t_initial_not_at_its_stamp)
{
    // The converged state is stamped STEADY_STATE_TIME in the file, but that is
    // a label: the solve froze every input at t_initial, and the restart file
    // writes the same state against t_initial. The slice's diagnostics -- and a
    // geometry source's slots, which take the same time -- must be evaluated
    // there too, or a case with time-dependent physics writes diagnostics of a
    // state at a time it was never solved at.
    for (auto mode : {SystemSolver::SteadyMode::PseudoTransient, SystemSolver::SteadyMode::Newton})
    {
        const std::string stem = "lifecycle_steady_eval_time";
        constexpr double T_INITIAL = 0.3;
        Grid grid(0.0, 1.0, nCells);
        DiagnosticDiffusion problem(lifecycle_config);
        SystemSolver sys(grid, k, &problem);
        configure(sys, stem);
        sys.setSteadyMode(mode);
        sys.setSteadyStateTolerance(1e-10);
        sys.setInitialTime(T_INITIAL);

        {
            CapturedOutput quiet;
            sys.runSolver(0.0);
        }

        BOOST_TEST(problem.times.size() == 1u);
        for (double t : problem.times)
            BOOST_TEST(t == T_INITIAL, boost::test_tools::tolerance(0.0));

        // The stamp itself is unchanged.
        netCDF::NcFile out;
        out.open(stem + ".nc", netCDF::NcFile::FileMode::read);
        std::vector<double> t(out.getDim("t").getSize());
        out.getVar("t").getVar(t.data());
        BOOST_TEST(t.back() == SystemSolver::STEADY_STATE_TIME, boost::test_tools::tolerance(0.0));
        out.close();

        removeOutput(stem);
    }
}

BOOST_AUTO_TEST_CASE(a_failure_writing_the_output_does_not_hide_the_solve_failure)
{
    // A failed run writes its last state and then rethrows. When the writing
    // throws too, the caller has to hear about the solve -- the failure that
    // happened first and that the output was only reporting -- and the files
    // still have to be closed. The output's throw used to escape in place of the
    // solve's, past the close.
    //
    // The failed solve is a_failed_steady_solve_still_writes_the_last_state_it_reached's.
    const std::string stem = "lifecycle_steady_failed_output";
    Grid grid(0.0, 1.0, nCells);
    DiagnosticDiffusion problem(lifecycle_config);
    problem.fail = true;
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    sys.setSteadyStateTolerance(1e-30);
    sys.setSteadyTest(SystemSolver::SteadyTest::Residual);
    sys.setMaxRejectedSteps(std::numeric_limits<unsigned int>::max());

    std::string message;
    {
        CapturedOutput quiet;
        try
        {
            sys.runSolver(T_FINAL);
        }
        catch (std::runtime_error const &e)
        {
            message = e.what();
        }
    }
    BOOST_TEST(message.find("Steady solve did not converge") != std::string::npos, message);
    // Not vacuous: the hook really did throw on the way.
    BOOST_TEST(problem.times.size() == 1u);

    // Closed, so readable, and holding the slice the hook failed in: the solution
    // groups are written before the diagnostics.
    BOOST_TEST(!sys.out0.is_open());
    netCDF::NcFile out;
    BOOST_CHECK_NO_THROW(out.open(stem + ".nc", netCDF::NcFile::FileMode::read));
    BOOST_TEST(out.getDim("t").getSize() == 2u);
    out.close();

    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(a_converged_steady_state_leaves_no_stale_derivative)
{
    // solveSteadyState damps through a scratch vector and never touched dYdt, so
    // on return it still held whatever IDACalcIC left at t0. Two things read it
    // afterwards: WriteRestartFile, so a restart resumed from a state whose y
    // was the steady one and whose y' was the initial one, and a physics case's
    // writeDiagnostics. Measured on AdjointPoster before the fix, ||dYdt|| was
    // 103.4 at a converged steady state.
    //
    // Stops before destroySundials(), which nulls dYdt -- the point is the state
    // integrate() leaves behind, not what cleanup does to it.
    const std::string stem = "lifecycle_steady_dydt";
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    sys.setSteadyStateTolerance(1e-10);

    {
        CapturedOutput quiet;
        sys.initialize();
    }

    // Not vacuous, but no longer for the reason it once was. setInitialConditions
    // skips solving the initial du/dt out of the u row on a steady solve -- the
    // derivative reaches nobody there and the sweep that builds it is thrown
    // away -- so dYdt is already zero here, and a guard asserting otherwise
    // would now be asserting the waste. What makes the zero below a property of
    // the steady path rather than of this fixture is that the *same* fixture
    // time-marched does fill it.
    BOOST_TEST(N_VMaxNorm(sys.dYdt) == 0.0, boost::test_tools::tolerance(0.0));

    {
        SystemSolver marching(grid, k, &problem);
        configure(marching, stem + "_tm");
        CapturedOutput quiet;
        marching.initialize();
        BOOST_TEST(N_VMaxNorm(marching.dYdt) > 1e-3);
        marching.destroySundials();
    }
    removeOutput(stem + "_tm");

    {
        CapturedOutput quiet;
        sys.integrate(T_FINAL);
    }

    // Exactly zero, not merely small: it is set rather than converged to.
    BOOST_TEST(N_VMaxNorm(sys.dYdt) == 0.0, boost::test_tools::tolerance(0.0));

    {
        CapturedOutput quiet;
        sys.destroySundials();
    }
    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(a_steady_solve_spends_the_physics_sweeps_it_has_to_and_no_others)
{
    // What a steady solve costs an expensive transport model, pinned sweep by
    // sweep. Two of the sweeps this used to make were duplicates and are gone;
    // the test exists so they cannot come back unremarked, because nothing else
    // here would notice -- a duplicate sweep changes no answer, only the bill.
    //
    // Newton mode, from a cold start, spends exactly five:
    //
    //   1  setInitialConditions, building sigma from the initial u and q
    //   2  the merit function's ||F|| at the initial state, which is also the
    //      already-converged test -- the one sweep a warm start may pay alone
    //   3  KINSOL's system function at the initial iterate, forming the RHS
    //   4  the Jacobian (a derivative sweep, not a flux one)
    //   5  KINSOL's system function at the new iterate, the convergence test
    //
    // so four flux sweeps and one derivative sweep, and in general
    // 2 + 2*steps flux sweeps in Newton mode against 2 + 3*steps damped, the
    // extra one being the merit evaluation a finite dt still has to make.
    //
    // Sweep 3 duplicates sweep 2, and there is no KINSOL interface for handing
    // it a residual it did not compute, so it stays. What went were the initial
    // du/dt solve -- a sweep whose whole product a steady solve discards -- and
    // the merit evaluation after KINSol, which at dt = infinity recomputes what
    // KINSOL's last call already produced at the same state.
    Grid grid(0.0, 1.0, nCells);
    CountingDiffusion problem(lifecycle_config);
    const long nodes = nCells * (k + 1);

    for (auto mode : {SystemSolver::SteadyMode::Newton,
                      SystemSolver::SteadyMode::PseudoTransient})
    {
        const bool newton = mode == SystemSolver::SteadyMode::Newton;
        const std::string stem =
            newton ? "lifecycle_sweeps_newton" : "lifecycle_sweeps_ptc";

        SystemSolver sys(grid, k, &problem);
        configure(sys, stem);
        sys.setSteadyMode(mode);
        sys.setSteadyStateTolerance(1e-10);
        sys.setSteadyTest(SystemSolver::SteadyTest::Residual);
        if (!newton)
            sys.setPseudoTransientInitialStep(1.0);

        problem.calls = problem.derivCalls = 0;
        {
            CapturedOutput quiet;
            sys.initialize();
            sys.integrate(T_FINAL);
        }

        // Whole sweeps, or the count means something other than it says.
        BOOST_TEST(problem.calls % nodes == 0);
        BOOST_TEST(problem.derivCalls % nodes == 0);

        const long flux = problem.calls / nodes;
        const long deriv = problem.derivCalls / nodes;
        const long steps = sys.lastSteadyStats().steps;
        BOOST_TEST_MESSAGE(std::format("{}: {} continuation steps, {} flux sweeps, "
                                       "{} derivative sweeps",
                                       newton ? "Newton" : "PseudoTransient", steps,
                                       flux, deriv));

        // One derivative sweep per continuation step, which is KINSOL taking a
        // fresh factorisation each time -- msbset is irrelevant at one Newton
        // iteration per call, which is what a linear inner problem gives.
        BOOST_TEST(deriv == steps);

        // Two fixed sweeps -- sigma, and the initial ||F|| -- and then per step
        // KINSOL's two, plus the merit evaluation afterwards on the damped path
        // only. At dt = infinity that third one is the duplicate the cache now
        // serves, which is the whole saving. Newton damps to a finite dt only on
        // a rejected step, so the count below assumes none; assert it rather
        // than rely on it, or a fixture that starts rejecting would report a
        // broken cache instead of a changed solve.
        BOOST_TEST(sys.lastSteadyStats().rejected == 0);
        BOOST_TEST(flux == 2 + (newton ? 2 : 3) * steps);

        {
            CapturedOutput quiet;
            sys.destroySundials();
        }
        removeOutput(stem);
    }
}

BOOST_AUTO_TEST_CASE(the_SER_rate_and_floor_change_the_cost_and_not_the_answer)
{
    // PseudoTransientSERFloor is the least dt may grow on a step that reduced
    // the residual, and it exists because plain SER is self-perpetuating from a
    // conservative dt0: the ratio is only as large as the residual reduction,
    // and the reduction is only as large as dt allows. So the floor should be
    // visible as *cost* and invisible in the answer, and both halves are worth
    // pinning -- an option that changed the converged state would be a bug, and
    // one that changed nothing at all would be inert.
    //
    // Floor 1.0 is plain SER, i.e. no floor. The starting step is pinned so the
    // comparison is between schedules rather than between starting points.
    auto solve = [](double rate, double floorValue, int &calls)
    {
        Grid grid(0.0, 1.0, nCells);
        CountingDiffusion problem(lifecycle_config);
        SystemSolver sys(grid, k, &problem);
        configure(sys, "lifecycle_ser");
        sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
        sys.setSteadyStateTolerance(1e-10);
        sys.setPseudoTransientInitialStep(1e-3);
        sys.setPseudoTransientSERRate(rate);
        sys.setPseudoTransientSERFloor(floorValue);

        {
            CapturedOutput quiet;
            sys.runSolver(T_FINAL);
        }
        calls = problem.calls;
        return sample(sys);
    };

    int floored = 0, plain = 0, steeper = 0;
    const Vector withFloor = solve(1.0, 2.0, floored);
    const Vector withoutFloor = solve(1.0, 1.0, plain);

    // The rate, isolated: with the floor out of the way at 1.0, leaning harder
    // on the residual ratio is the only thing left that can grow dt.
    solve(2.0, 1.0, steeper);

    BOOST_TEST_MESSAGE("physics evaluations -- rate 1 floor 2 (defaults): " << floored
                       << "; rate 1 floor 1 (plain SER): " << plain
                       << "; rate 2 floor 1: " << steeper);

    // Same steady state either way -- u = 1 - x, from Dirichlet ends of 1 and 0
    // frozen at t0.
    for (Index i = 0; i < withFloor.size(); ++i)
    {
        const double x = 0.1 + 0.2 * i;
        BOOST_TEST(withFloor(i) == 1.0 - x, boost::test_tools::tolerance(1e-8));
        BOOST_TEST(withoutFloor(i) == 1.0 - x, boost::test_tools::tolerance(1e-8));
    }

    // ...reached more cheaply with the floor. If this ever inverts, the floor is
    // no longer earning its default and the default should move, not the test.
    BOOST_TEST(floored < plain,
               "the SER floor cost " << floored << " evaluations against plain SER's "
               << plain << "; it is meant to be the cheaper of the two");

    // And a steeper rate is cheaper than plain SER for the same reason, by a
    // different route: measured 636 against 1236 here, where the floor gets it
    // to 180. Both knobs reach the schedule, which is the claim.
    BOOST_TEST(steeper < plain,
               "SER rate 2 cost " << steeper << " evaluations against rate 1's " << plain
               << "; leaning harder on the residual ratio should grow dt faster");

    removeOutput("lifecycle_ser");
}

BOOST_AUTO_TEST_CASE(a_steady_solve_says_what_it_is_about_to_do)
{
    // The entry banner is unconditional, because TimeMarch's equivalent is:
    // "Writing output at ..." per slice, then three IDA totals. A steady run
    // printed nothing at all. The INFO-level logmsg calls inside the loop are
    // not a substitute -- Logging.hpp gates max_log_level at compile time, and
    // it is WARNING unless the build sets VERBOSE or DEBUG, so in an ordinary
    // build they emit nothing.
    //
    // Diagnostics deliberately left off here: this is the part that does not
    // need asking for.
    const std::string stem = "lifecycle_steady_banner";
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    sys.setSteadyStateTolerance(1e-10);
    sys.setSteadyTest(SystemSolver::SteadyTest::Residual);

    std::string log;
    {
        CapturedOutput capture;
        sys.runSolver(T_FINAL);
        log = capture.text();
    }

    BOOST_TEST(log.find("Steady solve: PseudoTransient") != std::string::npos, log);
    BOOST_TEST(log.find("initial ||F||") != std::string::npos, log);
    BOOST_TEST(log.find("SER rate") != std::string::npos, log);
    BOOST_TEST(log.find("converged") != std::string::npos, log);

    // Off by default, and this is what says so.
    BOOST_TEST(log.find("Steady solve statistics") == std::string::npos, log);

    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(the_steady_diagnostics_count_the_whole_solve_not_the_last_step)
{
    // KINSOL zeroes its own counters at the top of every KINSol call, so the
    // continuation loop has to sum them as it goes. Reading them once at the end
    // -- the obvious thing, and what this did first -- reports the final inner
    // solve alone: 1 Newton iteration against 5 continuation steps and 35
    // Jacobian solves, which is self-evidently impossible but looks like a
    // number. The invariants below are what makes that visible.
    const std::string stem = "lifecycle_steady_stats";
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    sys.setSteadyStateTolerance(1e-10);
    sys.setSteadyTest(SystemSolver::SteadyTest::Residual);
    sys.setSteadyStateDiagnostics(true);

    std::string log;
    {
        CapturedOutput capture;
        sys.runSolver(T_FINAL);
        log = capture.text();
    }

    BOOST_TEST(log.find("Steady solve statistics -- converged") != std::string::npos, log);
    BOOST_TEST(log.find("KINSOL Newton iterations") != std::string::npos, log);
    BOOST_TEST(log.find("Jacobian solves") != std::string::npos, log);

    const auto s = sys.lastSteadyStats();
    BOOST_TEST_MESSAGE("steps " << s.steps << ", newton " << s.newtonIters
                       << ", residual " << s.residualEvals << " (KINSOL " << s.kinFuncEvals
                       << "), jac builds " << s.jacBuilds << ", jac solves " << s.jacSolves);

    BOOST_TEST(s.steps > 0);
    BOOST_TEST(s.rejected == 0);

    // Each continuation step is one KINSol call, and a KINSol call that returns
    // has taken at least one Newton iteration. This is the invariant the
    // per-call reset broke.
    BOOST_TEST(s.newtonIters >= s.steps,
               "only " << s.newtonIters << " Newton iterations for " << s.steps
               << " continuation steps; the KINSOL counters are being read once "
               "rather than accumulated");

    // The merit function costs one residual per step plus one on entry, and
    // those are MaNTA's, not KINSOL's -- so the total strictly exceeds KINSOL's
    // own count by exactly that. Pins the snapshot being taken before the first
    // steadyNorm(), which it was not to begin with.
    //
    // PseudoTransient, and the offset is why. At a finite dt the damped
    // residual KINSOL drives to zero and the steady residual this loop measures
    // are different functions, so every step pays for both. In Newton mode they
    // are the same function at the same state, the per-step merit evaluation is
    // served from what KINSOL already computed, and the offset is 1 rather than
    // steps + 1 -- a correct solve that would fail this line.
    BOOST_TEST(s.residualEvals == s.kinFuncEvals + s.steps + 1);

    // One linear solve per Newton iteration, with a direct solver.
    BOOST_TEST(s.jacSolves == s.newtonIters);

    // Every Jacobian build here came from KINSOL asking for one, and a build is
    // never gratuitous: KINSOL reuses a factorisation across iterations, so
    // builds are at most solves. They are *equal* on this fixture, which is the
    // uninteresting case rather than the general one -- TestDiffusion is linear,
    // so each KINSol converges in a single Newton iteration and there is nothing
    // to reuse across. The separation appears on a nonlinear problem:
    // AdjointPoster at k = 3 on 6 cells gives 7 builds against 35 solves, which
    // is what makes the two counts worth reporting separately at all.
    BOOST_TEST(s.jacBuilds == s.kinJacEvals);
    BOOST_TEST(s.jacBuilds <= s.jacSolves);

    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(the_per_step_records_sum_to_the_totals)
{
    // The totals say what a steady solve cost; the per-step records say where.
    // They are gathered by two different routes -- the totals difference MaNTA's
    // monotonic counters across the whole solve, each record differences them
    // across one step -- so agreeing is a real check rather than a restatement,
    // and it is what would catch a step whose record was never closed. Two of
    // the three exits from the loop body are a `return` and a `throw`, so that
    // is not a hypothetical failure mode.
    const std::string stem = "lifecycle_steady_steps";
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    sys.setSteadyStateTolerance(1e-10);
    sys.setSteadyTest(SystemSolver::SteadyTest::Residual);

    {
        CapturedOutput quiet;
        sys.runSolver(T_FINAL);
    }

    const auto total = sys.lastSteadyStats();
    const auto &steps = sys.lastSteadyStepStats();

    // Filled with neither diagnostic armed. Printing and recording are separate
    // decisions: a driver that wants the trace should not have to put it through
    // stdout to get it.
    BOOST_TEST(steps.size() == static_cast<size_t>(total.steps));
    BOOST_TEST(steps.size() > 1u);

    long newton = 0, kinFunc = 0, kinJac = 0, residual = 0, builds = 0, solves = 0;
    for (size_t i = 0; i < steps.size(); ++i)
    {
        BOOST_TEST(steps[i].step == static_cast<int>(i),
                   "record " << i << " is labelled step " << steps[i].step
                   << "; the records are out of order or one is missing");

        // A KINSol that returned took at least one Newton iteration, and with a
        // direct solver each one costs exactly one linear solve. The aggregate
        // versions of both are in the test above; per step they are sharper,
        // because a missing record would still satisfy the aggregate.
        BOOST_TEST(steps[i].newtonIters >= 1);
        BOOST_TEST(steps[i].jacSolves == steps[i].newtonIters);
        BOOST_TEST(std::isfinite(steps[i].residualNorm));

        newton += steps[i].newtonIters;
        kinFunc += steps[i].kinFuncEvals;
        kinJac += steps[i].kinJacEvals;
        residual += steps[i].residualEvals;
        builds += steps[i].jacBuilds;
        solves += steps[i].jacSolves;
    }

    BOOST_TEST(newton == total.newtonIters);
    BOOST_TEST(kinFunc == total.kinFuncEvals);
    BOOST_TEST(kinJac == total.kinJacEvals);

    // Nothing builds or solves outside the continuation loop, so these are
    // equalities rather than bounds.
    BOOST_TEST(builds == total.jacBuilds);
    BOOST_TEST(solves == total.jacSolves);

    // The one deliberate offset: the merit function is evaluated once on entry,
    // before any step exists to charge it to. Every *other* merit evaluation
    // falls inside the step that provoked it, which is why the records are
    // closed after steadyNorm() rather than straight after KINSol.
    BOOST_TEST(residual + 1 == total.residualEvals,
               "per-step residual evaluations " << residual << " against a total of "
               << total.residualEvals << "; the offset should be exactly the one "
               "merit evaluation made before the loop");

    // Cleared per solve, not appended to. PyRunner runs many solves on one
    // solver, so a trace that accumulated across them would describe no solve at
    // all -- and would agree with the totals on neither.
    {
        CapturedOutput quiet;
        sys.runSolver(T_FINAL);
    }
    BOOST_TEST(sys.lastSteadyStepStats().size() ==
               static_cast<size_t>(sys.lastSteadyStats().steps));

    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(newton_jacobian_reuse_trades_builds_for_solves)
{
    // KINSOL's msbset, which is what decides whether a Newton iteration reuses
    // the previous factorisation or asks for a new one. It is the setting the
    // per-step table's "jac" and "solves" columns measure, so this test reads the
    // knob through the diagnostics rather than through KINSOL -- there is no
    // KINGet for msbset, and behaviour is the thing worth pinning anyway.
    //
    // Nonlinear on purpose. On a linear problem each inner solve converges in one
    // iteration, builds equal solves at every setting, and this test would pass
    // while measuring nothing. Newton mode, because a damped continuation step
    // is a single iteration and has nothing to reuse a Jacobian across.
    auto run = [](long reuse)
    {
        const std::string stem = "lifecycle_reuse_" + std::to_string(reuse);
        Grid grid(0.0, 1.0, nCells);
        NonlinearDiffusion problem;
        SystemSolver sys(grid, k, &problem);
        configure(sys, stem);
        sys.setSteadyMode(SystemSolver::SteadyMode::Newton);
        sys.setSteadyStateTolerance(1e-10);
        // Tight, so the answers can be compared at 1e-8: modified Newton
        // converges linearly and stops near the threshold it is given.
        sys.setSteadyStateStepTolerance(1e-4);
        sys.setNewtonJacobianReuse(reuse);
        {
            CapturedOutput quiet;
            sys.runSolver(T_FINAL);
        }
        const auto stats = sys.lastSteadyStats();
        const Vector u = sample(sys);
        removeOutput(stem);
        return std::make_pair(stats, u);
    };

    const auto [full, uFull] = run(1);
    const auto [lazy, uLazy] = run(10);

    BOOST_TEST_MESSAGE("reuse=1:  builds " << full.jacBuilds << ", solves " << full.jacSolves
                       << ", residuals " << full.residualEvals);
    BOOST_TEST_MESSAGE("reuse=10: builds " << lazy.jacBuilds << ", solves " << lazy.jacSolves
                       << ", residuals " << lazy.residualEvals);

    // The fixture has to be nonlinear enough to need more than one iteration per
    // inner solve, or the comparison below is vacuous. Checked rather than
    // assumed, because a change to the fixture could quietly make it linear.
    BOOST_TEST(lazy.jacSolves > lazy.steps,
               "the fixture converges in one Newton iteration per continuation step, "
               "so Jacobian reuse cannot be observed on it");

    // reuse = 1 is full Newton: a build for every solve.
    BOOST_TEST(full.jacBuilds == full.jacSolves);

    // reuse = 10 must actually reuse. This is the assertion that fails if the
    // setting never reaches KINSOL.
    BOOST_TEST(lazy.jacBuilds < lazy.jacSolves);
    BOOST_TEST(lazy.jacBuilds < full.jacBuilds);

    // Same answer either way -- this trades work against work, not accuracy.
    for (Index i = 0; i < uFull.size(); ++i)
        BOOST_TEST(uFull(i) == uLazy(i), boost::test_tools::tolerance(1e-8));
}

BOOST_AUTO_TEST_CASE(newton_max_iterations_caps_every_inner_solve)
{
    // The hardcoded 20 is now a setting, and this is what says it reaches KINSOL.
    // Read per step rather than in total: a total could be held down by the solve
    // simply needing fewer iterations, where a per-step maximum of exactly the cap
    // can only come from the cap binding.
    const std::string stem = "lifecycle_maxiter";
    Grid grid(0.0, 1.0, nCells);
    NonlinearDiffusion problem;
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    sys.setSteadyStateTolerance(1e-10);
    sys.setSteadyTest(SystemSolver::SteadyTest::Residual);
    sys.setNewtonMaxIterations(1);

    {
        CapturedOutput quiet;
        sys.runSolver(T_FINAL);
    }

    const auto &steps = sys.lastSteadyStepStats();
    BOOST_TEST(steps.size() > 0u);

    long worst = 0;
    for (auto const &r : steps)
        worst = std::max(worst, r.newtonIters);
    BOOST_TEST_MESSAGE("most Newton iterations in any one KINSol: " << worst
                       << " over " << steps.size() << " steps");
    BOOST_TEST(worst == 1, "a cap of 1 let a KINSol take " << worst << " iterations");

    // And the run still reaches a steady state: KIN_MAXITER_REACHED is one of the
    // two returns the continuation loop treats as ordinary, so capping the inner
    // solve makes the outer loop work harder rather than making it fail.
    BOOST_TEST(sys.lastSteadyStats().steps > 0);

    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(the_newton_settings_refuse_values_that_cannot_work)
{
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);

    // Zero iterations cannot make progress; zero reuse is KINSOL's "use the
    // default" sentinel and would silently mean 10 rather than what was asked.
    BOOST_CHECK_THROW(sys.setNewtonMaxIterations(0), std::logic_error);
    BOOST_CHECK_THROW(sys.setNewtonJacobianReuse(0), std::logic_error);
    BOOST_CHECK_THROW(sys.setNewtonStepTolerance(-1.0), std::logic_error);

    // Zero *is* meaningful for the step tolerance -- it means "KINSOL's default",
    // which KINSetScaledStepTol implements itself.
    BOOST_CHECK_NO_THROW(sys.setNewtonStepTolerance(0.0));
    BOOST_CHECK_NO_THROW(sys.setNewtonJacobianReuse(1));
}

BOOST_AUTO_TEST_CASE(the_per_step_diagnostics_print_without_the_summary)
{
    // The two flags are independent, and this is the direction that is easy to
    // get wrong: a per-step report implemented as extra detail *inside* the
    // summary would make the trace unreachable without the block, which is
    // backwards -- the trace is the more specialised request of the two.
    const std::string stem = "lifecycle_steady_steplog";
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    sys.setSteadyStateTolerance(1e-10);
    sys.setSteadyTest(SystemSolver::SteadyTest::Residual);
    sys.setSteadyStateStepDiagnostics(true);

    std::string log;
    {
        CapturedOutput capture;
        sys.runSolver(T_FINAL);
        log = capture.text();
    }

    BOOST_TEST(log.find("outcome") != std::string::npos, log);
    BOOST_TEST(log.find("accepted") != std::string::npos, log);
    BOOST_TEST(log.find("Steady solve statistics") == std::string::npos, log);

    // One row per continuation step. Counted from the outcome column rather
    // than by counting lines, so an extra line printed elsewhere in the run
    // cannot make this pass.
    size_t accepted = 0;
    for (size_t at = log.find("accepted"); at != std::string::npos;
         at = log.find("accepted", at + 1))
        ++accepted;
    BOOST_TEST(accepted == static_cast<size_t>(sys.lastSteadyStats().steps));

    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(a_failed_steady_solve_still_writes_the_last_state_it_reached)
{
    // A failed steady solve is exactly when the state is worth looking at, and
    // it was the one case that produced nothing: solveSteadyState threw, the
    // throw reached runSolver, and runSolver freed everything without writing.
    // The time loop has done this for a failed IDASolve all along.
    //
    // Provoked with a tolerance nothing can reach. The solve gets to ~1e-16 and
    // then stalls, which is the ordinary "ran out of continuation steps" exit --
    // deliberately that path rather than a KINSol crash, because it is
    // deterministic and the Solver.cpp catch is `catch (...)` either way.
    const std::string stem = "lifecycle_steady_failed";
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    sys.setSteadyStateTolerance(1e-30);
    sys.setSteadyTest(SystemSolver::SteadyTest::Residual);
    // Out of the way: a stalled solve rejects step after step, and the
    // rejected-step budget would otherwise stop it first -- which returns rather
    // than throws, and is the next test's subject.
    sys.setMaxRejectedSteps(std::numeric_limits<unsigned int>::max());

    std::string message;
    {
        CapturedOutput quiet;
        try
        {
            sys.runSolver(T_FINAL);
        }
        catch (std::runtime_error const &e)
        {
            message = e.what();
        }
    }
    BOOST_TEST(message.find("Steady solve did not converge") != std::string::npos, message);

    // The stats survive the throw, which is half the point of filling them in
    // before it.
    BOOST_TEST(sys.lastSteadyStats().steps > 1);

    // So does the per-step trace, and it is complete: the run that failed is the
    // one whose trace is worth having, and a record closed only at the bottom of
    // the loop body would drop whichever step went wrong. This exit -- out of
    // continuation steps -- closes every record normally; the KINSol-failure
    // exit closes the failing one explicitly on its way past.
    const auto &steps = sys.lastSteadyStepStats();
    BOOST_TEST(steps.size() == static_cast<size_t>(sys.lastSteadyStats().steps));
    BOOST_TEST(steps.back().step == sys.lastSteadyStats().steps - 1);

    netCDF::NcFile out;
    BOOST_CHECK_NO_THROW(out.open(stem + ".nc", netCDF::NcFile::FileMode::read));

    const size_t nSlices = out.getDim("t").getSize();
    BOOST_TEST(nSlices == 2u);

    const size_t nX = out.getDim("x").getSize();
    std::vector<double> uOut(nX), uInitial(nX), x(nX);
    out.getVar("x").getVar(x.data());
    netCDF::NcVar uVar = out.getGroup(problem.getVariableName(0)).getVar("u");
    uVar.getVar({nSlices - 1, 0}, {1, nX}, uOut.data());
    uVar.getVar({0, 0}, {1, nX}, uInitial.data());

    // It got most of the way there before running out of steps, so the state
    // written is the near-converged one rather than the initial condition. A
    // loose tolerance: the assertion is "this is the solve's own state", not
    // "it converged".
    double worst = 0.0, spread = 0.0;
    for (size_t i = 0; i < nX; ++i)
    {
        worst = std::max(worst, std::abs(uOut[i] - (1.0 - x[i])));
        spread = std::max(spread, std::abs(uOut[i] - uInitial[i]));
    }
    BOOST_TEST(worst < 1e-6, "last state written is " << worst << " from u = 1 - x");
    BOOST_TEST(spread > 1e-2, "the two timeslices are indistinguishable");

    out.close();
    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(running_out_of_rejected_steps_returns_the_last_accepted_state)
{
    // MaxRejectedSteps is a budget, not a failure: the same stalled solve as
    // above, stopped by it, returns OutOfSteps without throwing, and the run goes
    // on to write the last accepted state as its result. Its trace is complete:
    // the step that took the last rejection is recorded and counted.
    const std::string stem = "lifecycle_steady_rejected";
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    sys.setSteadyStateTolerance(1e-30);
    sys.setSteadyTest(SystemSolver::SteadyTest::Residual);
    sys.setMaxRejectedSteps(5);

    {
        CapturedOutput quiet;
        BOOST_CHECK_NO_THROW(sys.runSolver(T_FINAL));
    }

    BOOST_TEST((sys.lastSteadyOutcome() == SystemSolver::SteadyOutcome::OutOfSteps));
    BOOST_TEST(sys.lastSteadyStats().rejected == 6);
    BOOST_TEST(sys.lastSteadyStats().steps < sys.getMaxContinuationSteps());
    const auto &steps = sys.lastSteadyStepStats();
    BOOST_TEST(steps.size() == static_cast<size_t>(sys.lastSteadyStats().steps));
    BOOST_TEST(steps.back().step == sys.lastSteadyStats().steps - 1);

    // Written as the result, near u = 1 - x.
    netCDF::NcFile out;
    BOOST_CHECK_NO_THROW(out.open(stem + ".nc", netCDF::NcFile::FileMode::read));
    const size_t nSlices = out.getDim("t").getSize();
    const size_t nX = out.getDim("x").getSize();
    std::vector<double> uOut(nX), x(nX);
    out.getVar("x").getVar(x.data());
    out.getGroup(problem.getVariableName(0)).getVar("u").getVar({nSlices - 1, 0}, {1, nX},
                                                               uOut.data());
    double worst = 0.0;
    for (size_t i = 0; i < nX; ++i)
        worst = std::max(worst, std::abs(uOut[i] - (1.0 - x[i])));
    BOOST_TEST(worst < 1e-6, "last state written is " << worst << " from u = 1 - x");

    out.close();
    removeOutput(stem);
}

// ------------------------------------ restarting at a different degree ----
//
// A restart used to require the run's discretisation to match the file's
// exactly, and could not do otherwise: makeGrid reads both CellBoundaries and
// PolyOrder from the file and ignored PolynomialDegree, so the degrees always
// agreed and DGSoln::copy -- which throws on a different order -- was never
// asked for anything else. The config's degree is honoured now, and
// setInitialConditions projects rather than copies when it differs.

namespace
{
// Initialise a solver at degree `order`, optionally from a state left by an
// earlier one, and return its u sampled at five interior points along with the
// state it finished with.
struct RestartSnapshot
{
    Vector sampled;
    std::vector<double> Y, dYdt;
};

RestartSnapshot initialiseAt(TestDiffusion &problem, Grid const &grid, Index order,
                             std::string const &stem)
{
    SystemSolver sys(grid, order, &problem);
    configure(sys, stem);

    {
        CapturedOutput quiet;
        sys.initialize();
    }

    RestartSnapshot out;
    out.sampled = sample(sys);

    const size_t nDOF = sys.yJac.getDoF();
    out.Y.assign(sys.yJacMem, sys.yJacMem + nDOF);
    out.dYdt.assign(sys.dydtJacMem, sys.dydtJacMem + nDOF);

    sys.destroySundials();
    return out;
}
} // namespace

// Everything a restart file carries that a warm start needs.
//
// Through the file rather than through setRestartValues on an in-memory vector,
// which is what the three degree-transfer cases below do. The point here is the
// production path: the netCDF round trip is part of what decides whether the
// state the solver is handed is still consistent.
struct RestartFileData
{
    std::vector<double> Y, dYdt;
    std::vector<Position> cellBoundaries;
    Index order = 0;
};

RestartFileData readRestart(std::string const &path)
{
    RestartFileData out;
    netCDF::NcFile f;
    f.open(path, netCDF::NcFile::FileMode::read);

    netCDF::NcGroup g = f.getGroup("Grid");
    out.cellBoundaries.resize(g.getDim("Index").getSize());
    g.getVar("CellBoundaries").getVar(out.cellBoundaries.data());
    g.getVar("PolyOrder").getVar(&out.order);

    netCDF::NcGroup r = f.getGroup("RestartData");
    out.Y.resize(r.getDim("nDOF").getSize());
    out.dYdt.resize(out.Y.size());
    r.getVar("Y").getVar(out.Y.data());
    r.getVar("dYdt").getVar(out.dYdt.data());
    f.close();
    return out;
}

// A restart must resume the problem the run was solving, boundary data
// included. setRestartValues recovers uL/uR from the restarted profile for a
// case with no boundary data of its own, and it used to do so for every case --
// so an AutodiffTransportSystem, whose uL/uR are its configured data, resumed
// with them replaced by values sampled off the solution. ADTest's zero-flux
// axis became q_h(0), which HDG's weak imposition leaves nonzero, and its
// Dirichlet 0.3 became u_h(1). The resumed run was then a different problem:
// at these tolerances it failed its first step with ten error-test failures,
// a dsm of 1.17 that no step size moved, and at rtol 1e-4 it completed 8.3e-4
// away from the uninterrupted run in q. Through the file, as production does.
BOOST_AUTO_TEST_CASE(a_restart_keeps_the_boundary_data_the_case_owns)
{
    const toml::value config = u8R"(
        [AutodiffTransportSystem]
        uL = [0.0]
        isLowerDirichlet = false
        uR = [0.3]
        isUpperDirichlet = true
        InitialHeights = [0.3]
        InitialProfile = ["Uniform"]
        [ADTestProblem]
        kappa = 1.0
    )"_toml;
    constexpr Index order = 5;
    constexpr double tSplit = 0.5, tEnd = 1.0;
    auto setUp = [](SystemSolver &sys, std::string const &stem, double t0)
    {
        sys.setTau(1.0);
        sys.resetCoeffs();
        sys.setInputFile(stem);
        sys.setOutputCadence(0.25);
        sys.setNOutput(11);
        sys.setInitialTime(t0);
        sys.setMinStepSize(1e-14);
        sys.setTolerances({1e-5}, 1e-6);
        sys.setWriteDatFile(false);
    };
    auto qAndU = [](SystemSolver &sys)
    {
        Vector out(10);
        for (Index j = 0; j < 5; ++j)
        {
            out(j) = sys.getSolution().u(0)(0.1 + 0.2 * j);
            out(5 + j) = sys.getSolution().q(0)(0.2 * j);
        }
        return out;
    };

    Vector uninterrupted;
    {
        Grid grid(0.0, 1.0, 5);
        ADTestProblem problem(config, grid);
        SystemSolver sys(grid, order, &problem);
        setUp(sys, "lifecycle_owned_bcs_full", 0.0);
        sys.setWriteOutput(false);
        CapturedOutput quiet;
        sys.runSolver(tEnd);
        uninterrupted = qAndU(sys);
    }
    {
        Grid grid(0.0, 1.0, 5);
        ADTestProblem problem(config, grid);
        SystemSolver sys(grid, order, &problem);
        setUp(sys, "lifecycle_owned_bcs", 0.0);
        CapturedOutput quiet;
        sys.runSolver(tSplit);
    }

    const RestartFileData rf = readRestart("lifecycle_owned_bcs.restart.nc");
    Grid grid(rf.cellBoundaries);
    ADTestProblem problem(config, grid);
    problem.setRestartValues(rf.Y, rf.dYdt, grid, rf.order);

    // The case's own data, exactly; what the profile would have given is not
    // close enough to pass for it.
    DGSoln file(1, grid, rf.order, const_cast<double *>(rf.Y.data()));
    BOOST_TEST(problem.LowerBoundary(0, tSplit) == 0.0);
    BOOST_TEST(problem.UpperBoundary(0, tSplit) == 0.3);
    BOOST_TEST(std::abs(file.q(0)(0.0)) > 1e-6);
    BOOST_TEST(std::abs(file.u(0)(1.0) - 0.3) > 1e-8);

    SystemSolver sys(grid, rf.order, &problem);
    setUp(sys, "lifecycle_owned_bcs_rest", tSplit);
    sys.setWriteOutput(false);
    {
        CapturedOutput quiet;
        BOOST_REQUIRE_NO_THROW(sys.runSolver(tEnd));
    }
    // Measured 2.1e-13: resuming from a converged state, with the same data,
    // the two runs take the same steps.
    const double gap = (qAndU(sys) - uninterrupted).cwiseAbs().maxCoeff();
    BOOST_TEST_MESSAGE("restarted against uninterrupted: " << gap);
    BOOST_TEST(gap < 1e-5);
    removeOutput("lifecycle_owned_bcs");
}


BOOST_AUTO_TEST_CASE(a_warm_start_from_a_restart_file_does_not_run_calcic)
{
    // IDACalcIC has no cheap path. Its convergence test is on the Newton step,
    // so IDANewtonIC calls lsolve and only then tests ||J^-1 F|| against epsNewt
    // (ida_ic.c:404-417); IDAnlsIC calls lsetup unconditionally before that
    // (ida_ic.c:345); and the outer loop repeats the whole thing on success to
    // refresh the error weights (ida_ic.c:232). Measured floor, handing it a
    // state it had itself just converged to: two residual evaluations, two
    // Jacobian builds and two Jacobian solves, with zero Newton iterations --
    // every time, whatever the state. A build is updateMatricesForJacSolve(),
    // i.e. assemble and factorise every per-cell MX.
    //
    // A warm start is exactly the case where all of that is wasted, and warm
    // starts are a large share of production runs. So a restart skips IDACalcIC
    // *by default*, and this case pins that default -- it sets no key at all.
    //
    // IDAGetNumResEvals is the observable: it counts residuals IDA asked for, and
    // nothing else in initialize() goes through IDA, so zero means CalcIC never
    // ran. MaNTA's own nResidualEvals would not do -- the precheck increments it.
    //
    // The decision is made from what the run *is* rather than from a residual
    // threshold, because ||F|| cannot be calibrated against what IDACalcIC tests
    // -- see setForceConsistentIC for the measured per-row amplification. So this
    // case asserts two separate things: that a restart really does suppress
    // CalcIC, and that the warm start it suppresses it on was in fact consistent.
    // The run is integrated below rather than merely initialised, so what is
    // pinned is that skipping is safe *here*, not only that it happened.
    const std::string stem = "lifecycle_warm_start";
    const double tSplit = T_FINAL;

    // A real run, and the restart file it leaves behind.
    {
        Grid grid(0.0, 1.0, nCells);
        TestDiffusion problem(lifecycle_config);
        SystemSolver sys(grid, k, &problem);
        configure(sys, stem);
        CapturedOutput quiet;
        sys.runSolver(tSplit);
    }

    const RestartFileData rf = readRestart(stem + ".restart.nc");
    BOOST_TEST_REQUIRE(rf.order == k);
    BOOST_TEST_REQUIRE(rf.Y.size() > 0u);

    Grid grid(rf.cellBoundaries);
    TestDiffusion problem(lifecycle_config);
    problem.setRestartValues(rf.Y, rf.dYdt, grid, rf.order);
    BOOST_TEST_REQUIRE(problem.isRestarting());

    SystemSolver sys(grid, rf.order, &problem);
    configure(sys, stem);
    sys.setInitialTime(tSplit);   // a restart resumes where the file was written

    {
        CapturedOutput quiet;
        sys.initialize();
    }

    BOOST_TEST_MESSAGE("warm start: weighted residual " << sys.getInitialResidualNorm());

    // Not what the skip is decided on any more -- the flag is -- but it is what
    // makes the skip *sound*, so it is still checked. A warm start is supposed to
    // arrive consistent, and if this ever stops holding the integrate() below is
    // passing for a reason nobody chose.
    constexpr double warmStartIsConsistent = 1e-2;
    BOOST_TEST(sys.getInitialResidualNorm() < warmStartIsConsistent,
               "the state the restart file was turned into has a weighted residual of "
                   << sys.getInitialResidualNorm() << ", above the "
                   << warmStartIsConsistent << " a warm start is expected to reach");

    BOOST_TEST(!sys.initialConditionWasCorrected(),
               "IDACalcIC ran on a warm start whose residual was already "
                   << sys.getInitialResidualNorm());

    long idaResEvals = -1;
    BOOST_REQUIRE(IDAGetNumResEvals(sys.IDA_mem, &idaResEvals) == IDA_SUCCESS);
    BOOST_TEST(idaResEvals == 0,
               "IDA evaluated the residual " << idaResEvals
                   << " times during a warm start's initialize(), so IDACalcIC ran");

    // And the run that follows must actually work. Skipping IDACalcIC is only
    // sound if the state left behind can be integrated from, and a residual norm
    // does not establish that: AuxVarTest used to warm-start at 1.6e-4 -- lower
    // than the number here -- and fail at its first step unless CalcIC had run.
    // That case turned out to be a missing Jacobian block in the fixture rather
    // than a property of the norm, but the norm is still the wrong measure (its
    // ||J^-1 F|| was 6.3x *worse* where ||F|| was 2.4x better), so this
    // integrates rather than stopping at initialize().
    {
        CapturedOutput quiet;
        BOOST_CHECK_NO_THROW(sys.integrate(2.0 * tSplit));
    }

    // Not vacuous, in two directions. A cold start of the same problem is three
    // orders of magnitude further from consistent -- so the fixture can tell warm
    // from cold -- and it *is* corrected, which is what stops this case passing
    // were the skip wired to happen unconditionally.
    {
        Grid coldGrid(0.0, 1.0, nCells);
        TestDiffusion coldProblem(lifecycle_config);
        SystemSolver cold(coldGrid, k, &coldProblem);
        configure(cold, "lifecycle_warm_start_cold");
        {
            CapturedOutput quiet;
            cold.initialize();
        }
        BOOST_TEST_MESSAGE("cold start: weighted residual " << cold.getInitialResidualNorm());
        BOOST_TEST(cold.initialConditionWasCorrected(),
                   "IDACalcIC did not run on a cold time-marching start, which is "
                   "the one case that must always have it");
        BOOST_TEST(cold.getInitialResidualNorm() > 10.0 * sys.getInitialResidualNorm(),
                   "the cold and warm starts are only " << cold.getInitialResidualNorm()
                       << " and " << sys.getInitialResidualNorm() << " apart, so this "
                       "fixture cannot tell the two apart");
        {
            CapturedOutput quiet;
            cold.destroySundials();
        }
        removeOutput("lifecycle_warm_start_cold");
    }

    {
        CapturedOutput quiet;
        sys.destroySundials();
    }

    // And ForceConsistentIC puts it back, on the same restart, which is the whole
    // of what that key does. Worth pinning separately: the skip is now decided by
    // what the run *is*, so without this nothing would notice the key being
    // ignored -- every other case here would pass just as well.
    {
        SystemSolver forced(grid, rf.order, &problem);
        configure(forced, stem);
        forced.setInitialTime(tSplit);
        forced.setForceConsistentIC(true);
        {
            CapturedOutput quiet;
            forced.initialize();
        }

        BOOST_TEST(forced.initialConditionWasCorrected(),
                   "ForceConsistentIC did not put IDACalcIC back on a restart");

        long forcedResEvals = -1;
        BOOST_REQUIRE(IDAGetNumResEvals(forced.IDA_mem, &forcedResEvals) == IDA_SUCCESS);
        BOOST_TEST(forcedResEvals > 0,
                   "IDA evaluated no residuals, so IDACalcIC did not actually run");

        {
            CapturedOutput quiet;
            forced.destroySundials();
        }
    }

    problem.clearRestart();
    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(the_warm_start_keeps_the_trace_the_file_carries)
{
    // Why the case above can pass at all. setInitialConditions used to finish
    // every restart with EvaluateLambda(), which sets lambda to {{u}} -- the DG
    // average of the two cell traces (DGSoln.hpp), not the HDG trace equation
    // Csigma sigma + Cq q + G_c u + H lambda = L(t) that lambda actually solves.
    // On a restart that discards a converged trace and replaces it with
    // something that solves nothing.
    //
    // Measured here: it is the whole of the difference. Keeping the file's trace
    // takes the warm start's weighted residual from above the tolerance to three
    // orders below it, and it is why a restart used to need about ten times as
    // many residual evaluations inside IDACalcIC as a cold start.
    //
    // The projection path still builds a trace, because there is none to keep --
    // copy() refuses a different degree and only u, q, aux and the scalars are
    // transferred. a_restart_at_a_higher_degree_reproduces_the_state_exactly and
    // its two siblings cover that path.
    const std::string stem = "lifecycle_warm_trace";
    {
        Grid grid(0.0, 1.0, nCells);
        TestDiffusion problem(lifecycle_config);
        SystemSolver sys(grid, k, &problem);
        configure(sys, stem);
        CapturedOutput quiet;
        sys.runSolver(T_FINAL);
    }

    const RestartFileData rf = readRestart(stem + ".restart.nc");
    Grid grid(rf.cellBoundaries);
    TestDiffusion problem(lifecycle_config);
    problem.setRestartValues(rf.Y, rf.dYdt, grid, rf.order);

    SystemSolver sys(grid, rf.order, &problem);
    configure(sys, stem);
    sys.setInitialTime(T_FINAL);

    // Armed, because this fixture's warm start cannot run IDACalcIC at all:
    // configure() uses rtol 1e-6 / atol 1e-8, and at that tolerance CalcIC on a
    // TestDiffusion restart fails with IDA_CONV_FAIL -- before this change as
    // well as after, so it is the tolerance rather than the trace. AuxVarTest
    // used to be the opposite case -- CalcIC was what made its resumed run work
    // -- until the missing dSigma_dPhi block in that fixture was declared; it now
    // resumes either way, so this is the only direction still exercised.
    // Nothing to set: a restart skips IDACalcIC by default.

    double kept = 0.0, reAveraged = 0.0;
    {
        CapturedOutput quiet;
        sys.initialize();
        kept = sys.getInitialResidualNorm();

        // What the old code did, applied to the state it built: re-average the
        // trace and measure again. Nothing else changes.
        sys.y.EvaluateLambda();
        reAveraged = sys.weightedResidualNorm(T_FINAL, sys.Y, sys.dYdt);
        sys.destroySundials();
    }

    BOOST_TEST_MESSAGE("warm start weighted residual: trace kept " << kept
                       << ", trace re-averaged " << reAveraged
                       << "  (factor " << reAveraged / kept << ")");

    BOOST_TEST(reAveraged > 100.0 * kept,
               "re-averaging the trace only moved the residual from " << kept << " to "
                   << reAveraged << "; either the trace is being rebuilt again "
                   "somewhere or this fixture no longer shows the difference");

    problem.clearRestart();
    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(a_restart_at_a_higher_degree_reproduces_the_state_exactly)
{
    // The sharp case, and the reason a projection is the right transfer rather
    // than a resampling: a degree-2 element polynomial lies *inside* the
    // degree-3 space, so the L2 projection onto it is not an approximation at
    // all. The refined run must reproduce the coarse state to round-off.
    //
    // Note what this compares. TestDiffusion's initial condition is
    // cos((x - Centre) * pi/2), which neither space represents exactly -- so
    // the assertion is against the *coarse run's own* state, not against the
    // exact function. Comparing to cos would be a discretisation test wearing a
    // transfer test's clothes, and would pass just as well if the transfer did
    // nothing at all and the refined run simply re-projected cos itself.
    const std::string stem = "lifecycle_restart_refine";
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);

    const RestartSnapshot coarse = initialiseAt(problem, grid, 2, stem);

    problem.setRestartValues(coarse.Y, coarse.dYdt, grid, 2);
    BOOST_TEST(problem.isRestarting());

    const RestartSnapshot refined = initialiseAt(problem, grid, 3, stem);

    double worst = 0.0;
    for (Index i = 0; i < coarse.sampled.size(); ++i)
        worst = std::max(worst, std::abs(refined.sampled(i) - coarse.sampled(i)));

    BOOST_TEST_MESSAGE("k = 2 -> 3 transfer, worst |du| at five interior points: " << worst);
    BOOST_TEST(worst < 1e-12,
               "the refined run differs from the coarse state it was given by " << worst
               << "; a degree-2 polynomial is in the degree-3 space and the transfer "
               "should be exact");

    problem.clearRestart();
    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(a_restart_at_a_lower_degree_lands_where_a_fresh_run_would)
{
    // Coarsening loses information -- a degree-3 polynomial does not fit in the
    // degree-2 space -- but it loses *only* that, and the statement is exact:
    // L2 projections onto nested spaces compose, so P2(P3(f)) = P2(f) whenever
    // V2 is contained in V3. Transferring a k = 3 state down to k = 2 therefore
    // lands on precisely the state a cold k = 2 run builds, to round-off, and
    // the transfer contributes no error of its own.
    //
    // That nesting is per cell and needs the same mesh. A projection onto a
    // *different* mesh would not compose, and this test would not hold -- worth
    // knowing before anyone extends the transfer to a remesh.
    const std::string stem = "lifecycle_restart_coarsen";
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);

    const RestartSnapshot cold2 = initialiseAt(problem, grid, 2, stem);
    const RestartSnapshot fine3 = initialiseAt(problem, grid, 3, stem);

    problem.setRestartValues(fine3.Y, fine3.dYdt, grid, 3);
    const RestartSnapshot coarsened = initialiseAt(problem, grid, 2, stem);

    double worst = 0.0, spread = 0.0;
    for (Index i = 0; i < cold2.sampled.size(); ++i)
    {
        worst = std::max(worst, std::abs(coarsened.sampled(i) - cold2.sampled(i)));
        spread = std::max(spread, std::abs(fine3.sampled(i) - cold2.sampled(i)));
    }

    BOOST_TEST_MESSAGE("k = 3 -> 2 transfer differs from a cold k = 2 run by " << worst
                       << "; the k=3 and k=2 spaces differ by " << spread);

    // Guard first: if the two spaces did not visibly differ on this problem the
    // assertion below would hold for the wrong reason. Measured 2.8e-4.
    BOOST_TEST(spread > 1e-6,
               "k = 2 and k = 3 agree to " << spread << " here, so this fixture "
               "cannot tell a working transfer from a broken one");

    BOOST_TEST(worst < 1e-12,
               "coarsening moved the state " << worst << " away from where a cold "
               "k = 2 run lands; nested projections compose, so this should be exact");

    problem.clearRestart();
    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(only_a_copied_restart_is_treated_as_already_consistent)
{
    // A restart skips IDACalcIC by default, on the grounds that it resumes from a
    // state the previous run had already driven onto the constraint manifold. That
    // is true of the *copy* path and not of the projection one: a restart onto a
    // different degree transfers u, q, aux and the scalars and then rebuilds sigma
    // and the trace, so what it hands IDA is a guess like any other.
    //
    // Skipping there is not a missed optimisation, it is a broken run. Measured on
    // the AuxVarTest regression case resuming at a lower degree, which fails with
    // IDA_ERR_FAIL when IDACalcIC is skipped and completes when it runs. So the
    // default is conditional on the transfer having been a copy, and this pins
    // both halves of that -- without the second, the projection path would quietly
    // start from an inconsistent state.
    const std::string stem = "lifecycle_restart_consistency";
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);

    const RestartSnapshot source = initialiseAt(problem, grid, k, stem);

    auto calcICRanAt = [&](Index runOrder)
    {
        problem.setRestartValues(source.Y, source.dYdt, grid, k);
        SystemSolver sys(grid, runOrder, &problem);
        configure(sys, stem);
        {
            CapturedOutput quiet;
            sys.initialize();
        }
        const bool ran = sys.initialConditionWasCorrected();
        {
            CapturedOutput quiet;
            sys.destroySundials();
        }
        problem.clearRestart();
        return ran;
    };

    BOOST_TEST(!calcICRanAt(k),
               "a restart at the file's own degree took the copy path, so its state "
               "is the one the previous run converged to and IDACalcIC has nothing "
               "to do -- but it ran anyway");

    BOOST_TEST(calcICRanAt(k + 1),
               "a restart at a different degree is projected, not copied, so its "
               "sigma and trace are rebuilt and the state is not consistent -- "
               "IDACalcIC must still run there");

    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(a_restart_at_the_same_degree_still_takes_the_copy_path)
{
    // The no-regression half. Equal degrees must keep going through
    // DGSoln::copy, bit for bit -- that is what the restart round-trip cases in
    // the regression suite compare, and it is why restartRunOrder returns the
    // file's order unchanged when the two agree rather than dropping everyone
    // into the projection.
    const std::string stem = "lifecycle_restart_same";
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);

    const RestartSnapshot first = initialiseAt(problem, grid, 2, stem);

    problem.setRestartValues(first.Y, first.dYdt, grid, 2);
    const RestartSnapshot second = initialiseAt(problem, grid, 2, stem);

    for (Index i = 0; i < first.sampled.size(); ++i)
        BOOST_TEST(second.sampled(i) == first.sampled(i));

    problem.clearRestart();
    removeOutput(stem);
}

// ------------------------------------------- the steady merit function ----
//
// steadyResidualNorm is what the whole steady solve is measured against: the
// early return, the convergence test and the SER ratio all read it, and KINSOL
// is handed the same tolerance against its own norm of the same vector.
//
// It used to be a flat 2-norm, which went like sqrt(h) -- so steady_state_tol
// meant a different thing on every mesh and dt could not be carried across a
// remesh. It is now weighted by 1/sqrt(h) on the rows that are pairings against
// the basis, which is the discrete L2 norm of the equation residual. The four
// below split into what it *is* (a formula, pinned exactly), what it *is not*
// (damped), what it *does* (does not move with the mesh, and agrees with
// KINSOL), and where that claim stops holding.

BOOST_AUTO_TEST_CASE(the_steady_merit_function_is_the_undamped_residual_two_norm)
{
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, "lifecycle_norm_formula");

    {
        CapturedOutput quiet;
        sys.initialize();
    }

    const double norm = sys.steadyResidualNorm();

    // Recomputed from the outside: zero derivative, residual at t0 and Y, then
    // sum (w_i F_i)^2 with the weights written out here rather than read from the
    // solver -- 1/sqrt(h) on the cell rows, 1 on the lambda rows and the scalars.
    // Equal to round-off: the same squares on the same data, summed by two
    // different pieces of code (see the tolerance on the check below).
    //
    // Written out by hand deliberately. Reading resScale back and reusing it
    // would pin the *contraction* and say nothing about the weights, which are
    // the whole content of the change; this way a wrong weight fails here.
    N_Vector zero = N_VClone(sys.Y);
    N_Vector scratch = N_VClone(sys.Y);
    N_VConst(0.0, zero);
    sys.residual(sys.t0, sys.Y, zero, scratch);

    const sunindextype n = N_VGetLength(sys.Y);
    const Index perCell = 3 * (k + 1); // nVars = 1, nAux = 0
    const double h = 1.0 / static_cast<double>(nCells);

    double sumsq = 0.0, flat = 0.0;
    double *data = N_VGetArrayPointer(scratch);
    for (sunindextype i = 0; i < n; ++i)
    {
        const double w = (i < nCells * perCell) ? 1.0 / std::sqrt(h) : 1.0;
        sumsq += (w * data[i]) * (w * data[i]);
        flat += data[i] * data[i];
    }

    // To a few ulps rather than bit for bit. N_VWL2Norm and the loop above sum
    // the same squares, but not as the same code, and clang 21 contracts one of
    // them into fused multiply-adds: measured one ulp apart there
    // (1.1114515388469293 against ...95) and identical under gcc. Still tight
    // enough to fail on any wrong weight, which moves the norm in the third digit.
    BOOST_TEST(norm == std::sqrt(sumsq), boost::test_tools::tolerance(1e-15));
    BOOST_TEST(norm > 0.0, "the initial condition is already a steady state; "
                           "this fixture cannot say anything about the norm");

    // ...and it is not the flat norm, nor an RMS one. Trivial arithmetic, but it
    // records which of the three steady_state_tol is quoted in, and a fixture
    // where they happened to coincide would test nothing. h = 0.25 here, so the
    // weighted norm is 2x the flat one.
    BOOST_TEST_MESSAGE("weighted ||F|| = " << norm << "; flat would be " << std::sqrt(flat)
                       << ", RMS " << std::sqrt(flat / static_cast<double>(n)));
    BOOST_TEST(norm != std::sqrt(flat));
    BOOST_TEST(norm != std::sqrt(flat / static_cast<double>(n)));

    // Undamped, whatever the continuation step currently is. steadyResidual --
    // the one KINSOL calls -- adds id*(u - uPrev)/dt, so setting a small dt and
    // a distant anchor changes that by a lot and this by nothing at all. Which
    // is the property that makes it a merit function: the damped residual can
    // be driven to zero by shrinking dt without going anywhere.
    N_VConst(-5.0, sys.uPrev);
    sys.ptcStep = 1e-4;
    BOOST_TEST(sys.steadyResidualNorm() == norm);

    sys.steadyResidual(sys.Y, scratch);
    double damped = 0.0;
    data = N_VGetArrayPointer(scratch);
    for (sunindextype i = 0; i < n; ++i)
        damped += data[i] * data[i];
    BOOST_TEST(std::sqrt(damped) > 10.0 * norm,
               "the damped residual is " << std::sqrt(damped) << " against an undamped "
               << norm << "; this fixture is not separating them");

    N_VDestroy(zero);
    N_VDestroy(scratch);
    sys.destroySundials();
    removeOutput("lifecycle_norm_formula");
}

BOOST_AUTO_TEST_CASE(the_steady_merit_function_does_not_move_with_the_mesh)
{
    // The headline property, and the whole object of weighting the norm. Same
    // physics, same order, same t0, same initial *function* -- only the mesh
    // differs, and ||F|| must not change. That is what lets steady_state_tol mean
    // one thing on every mesh and lets dt cross a remesh, since SER's ratio would
    // otherwise compare two norms measured in different units.
    //
    // This case used to assert the opposite, that the ratios were 1/sqrt(2) --
    // measured 0.70806 and 0.70742 against a flat 2-norm -- and said in its own
    // comment that it should be rewritten to say this once the norm was
    // normalised. It has been. The sqrt(h) it recorded is now divided out by
    // residualWeights().
    //
    // Both halves are asserted, because either alone is worthless. That the
    // states agree is what makes "the same physical state" true; that the norms
    // agree is then a statement about the operator rather than about the state.
    auto normOn = [](Index cells, Vector &state)
    {
        Grid grid(0.0, 1.0, cells);
        TestDiffusion problem(lifecycle_config);
        SystemSolver sys(grid, k, &problem);
        configure(sys, "lifecycle_norm_mesh");

        {
            CapturedOutput quiet;
            sys.initialize();
        }
        const double norm = sys.steadyResidualNorm();
        state = sample(sys);
        sys.destroySundials();
        return norm;
    };

    Vector coarseState, midState, fineState;
    const double coarse = normOn(nCells, coarseState);
    const double mid = normOn(2 * nCells, midState);
    const double fine = normOn(4 * nCells, fineState);

    BOOST_TEST_MESSAGE("||F|| on " << nCells << "/" << 2 * nCells << "/" << 4 * nCells
                       << " cells: " << coarse << " / " << mid << " / " << fine
                       << "; ratios " << mid / coarse << ", " << fine / mid);

    // The same state, to the accuracy the coarse mesh represents it -- these are
    // L2 projections of one function onto two spaces, corrected by IDACalcIC, so
    // they agree to discretisation error and not to round-off. Measured worst
    // case 1.0e-3 relative at k = 2 over 4 against 16 cells.
    for (Index i = 0; i < coarseState.size(); ++i)
    {
        BOOST_TEST(coarseState(i) == midState(i), boost::test_tools::tolerance(5e-3));
        BOOST_TEST(coarseState(i) == fineState(i), boost::test_tools::tolerance(5e-3));
    }

    // ...and the same number for it. Measured 1.111452 / 1.112943 / 1.113438 over
    // a 4x refinement: ratios 1.00134 and 1.00044, i.e. converging on a limit
    // rather than merely being close. Extended to 64 cells while this was being
    // written it reaches 1.111452, 1.112943, 1.113438, 1.113577, 1.113613, whose
    // departures from that last value fall by 3.2, 3.8 then 4.8 -- so the residue
    // is second-order discretisation error in the state, not a leftover mesh
    // factor, and the limit is real.
    //
    // Held to 1%, which is twenty times tighter than the sqrt(h) it replaced
    // could pass -- a flat norm gives 0.708 here, so this discriminates by a
    // factor of 300 against the defect it was written for. Not tightened to the
    // measured 0.13%, because the residue *is* the state's discretisation error
    // and a finer or coarser fixture would legitimately differ.
    BOOST_TEST(mid / coarse == 1.0, boost::test_tools::tolerance(0.01));
    BOOST_TEST(fine / mid == 1.0, boost::test_tools::tolerance(0.01));

    // The successive departures shrink -- measured by a factor of 3.0 here -- which
    // is what separates "converging on a limit" from "close on these three
    // meshes". A norm still carrying a fractional power of h would hold the ratio
    // constant instead, and the 1% window alone would not always catch that.
    const double first = std::abs(mid / coarse - 1.0);
    const double second = std::abs(fine / mid - 1.0);
    BOOST_TEST_MESSAGE("departures from 1: " << first << " then " << second
                       << ", shrinking by " << first / second);
    BOOST_TEST(second < 0.6 * first,
               "the departure from mesh-independence is not shrinking with h ("
               << first << " then " << second << "), so what is left is a mesh "
               "factor rather than discretisation error in the state");

    removeOutput("lifecycle_norm_mesh");
}

BOOST_AUTO_TEST_CASE(KINSOL_measures_the_same_thing_the_continuation_loop_does)
{
    // The coupling that makes normalising steadyResidualNorm alone a mistake.
    // KINSetFuncNormTol is given steady_state_tol, and KINSOL's own stopping test
    // is N_VWL2Norm(fval, fscale). So the way to keep the inner and outer tests
    // measuring one quantity is to hand KINSOL the *same weights* as f_scale
    // rather than to normalise one side -- which is what solveSteadyState does,
    // passing resScale where it used to pass kinScale twice. The agreement is
    // then structural instead of a coincidence that held while both were flat.
    //
    // Newton mode is what makes this checkable exactly: dt is infinite, so
    // steadyResidual's damping term is identically zero and KINSOL's residual
    // *is* the steady one. Under PseudoTransient the two would differ by the
    // damping, and any agreement would be a statement about how far dt had
    // grown rather than about the units.
    const std::string stem = "lifecycle_norm_units";
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    sys.setSteadyMode(SystemSolver::SteadyMode::Newton);
    sys.setSteadyStateTolerance(1e-10);
    sys.setSteadyTest(SystemSolver::SteadyTest::Residual);

    {
        CapturedOutput quiet;
        sys.initialize();
        sys.solveSteadyState();
    }

    // The two vectors are different things and both matter. u_scale stays unit --
    // KINSOL uses it for the step-length test and the Newton step clamp, which are
    // about the solution's units -- while f_scale carries the residual weights.
    // Conflating them is the easy mistake here, and the previous version of this
    // case asserted all-ones on the one vector that then served as both.
    double *uScale = N_VGetArrayPointer(sys.kinScale);
    for (sunindextype i = 0; i < N_VGetLength(sys.kinScale); ++i)
        BOOST_TEST(uScale[i] == 1.0);

    // ...and f_scale is not all ones, or this case would be checking that two flat
    // norms agree, which they did before the change and would prove nothing about
    // it. h = 0.25 on this fixture, so the cell rows carry 2.
    double *fScale = N_VGetArrayPointer(sys.resScale);
    const Index perCell = 3 * (k + 1);
    BOOST_TEST(fScale[0] == 2.0);
    BOOST_TEST(fScale[nCells * perCell] == 1.0); // the first lambda row

    double kinNorm = -1.0;
    BOOST_TEST(KINGetFuncNorm(sys.kin_mem, &kinNorm) == KIN_SUCCESS);

    const double ourNorm = sys.steadyResidualNorm();
    BOOST_TEST_MESSAGE("KINSOL's ||F|| = " << kinNorm << "; ours = " << ourNorm);

    // Same vector, same weights, same norm, same point: measured bit-identical.
    // Held to a relative tolerance rather than to equality only because that
    // agreement is not something the code promises.
    //
    // Both are at round-off because TestDiffusion is linear and Newton reaches
    // the answer in one step whatever the tolerance says, so this is not a test
    // that ||F|| is *small*. It is a test of units, and it still discriminates at
    // round-off: an unweighted KINSOL against a weighted merit function would put
    // the factor of 2 above between these two.
    BOOST_TEST(kinNorm == ourNorm, boost::test_tools::tolerance(1e-10));

    sys.destroySundials();
    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(the_weighted_norm_is_mesh_independent_only_near_a_solution)
{
    // Where the case above stops holding, pinned so that nobody reads
    // "mesh-independent" as more than it is -- including whoever carries dt across
    // a remesh on the strength of it.
    //
    // The weights turn a pairing <R, phi_i> ~ h R(x_i) back into a density, which
    // is right for a row that *is* such a pairing. Not every row is. Overwrite u
    // with a fixed function and leave sigma, q and lambda stale, and the q and
    // lambda rows hold the trace and derivative terms of the weak form instead --
    // O(1) per row, with no h to divide out, because the 1/h from phi' cancels the
    // h from the measure. Then the flat norm *grows* like 1/sqrt(h) and the
    // weighted one like 1/h, so weighting makes that state worse rather than
    // better.
    //
    // Measured, flat, on 4/8/16/32/64 cells: 4.275, 6.166, 8.834, 12.58, 17.86 --
    // ratios of sqrt(2) up, against sqrt(2) *down* for the consistent state in the
    // case above. Two mechanisms, opposite signs, and which dominates is a
    // property of the state. So no fixed row weighting is mesh-independent
    // everywhere, and this one is not claimed to be: what it fixes is the regime
    // the convergence test fires in, which is the one where the residual is small.
    auto normOn = [](Index cells)
    {
        Grid grid(0.0, 1.0, cells);
        TestDiffusion problem(lifecycle_config);
        SystemSolver sys(grid, k, &problem);
        configure(sys, "lifecycle_norm_farfield");

        {
            CapturedOutput quiet;
            sys.initialize();
        }

        // u alone, so the algebraic rows are left inconsistent. sigma is untouched
        // by this on purpose and stays satisfied -- TestDiffusion's sigma_hat is
        // kappa*q, which does not see u -- so what this exercises is the q and
        // lambda rows specifically.
        sys.y.AssignU([](Index, Position x) { return 0.1 * std::sin(2.0 * M_PI * x); });

        const double norm = sys.steadyResidualNorm();
        sys.destroySundials();
        return norm;
    };

    const double coarse = normOn(nCells);
    const double mid = normOn(2 * nCells);
    const double fine = normOn(4 * nCells);

    BOOST_TEST_MESSAGE("weighted ||F|| far from a solution, "
                       << nCells << "/" << 2 * nCells << "/" << 4 * nCells
                       << " cells: " << coarse << " / " << mid << " / " << fine
                       << "; ratios " << mid / coarse << ", " << fine / mid);

    // Growing, and by about 2 per doubling: the weighted norm goes like 1/h here.
    // Asserted as a bound rather than as a value, because the exact constant is
    // this fixture's and the *direction* is the finding.
    BOOST_TEST(mid > 1.5 * coarse,
               "the far-field norm is not growing with refinement (" << coarse
               << " then " << mid << "), so this fixture no longer separates the "
               "two regimes and the case above is claiming more than is measured");
    BOOST_TEST(fine > 1.5 * mid);

    removeOutput("lifecycle_norm_farfield");
}

BOOST_AUTO_TEST_CASE(a_coupled_solver_reused_matches_a_fresh_one_bit_for_bit)
{
    // At exactly zero tolerance, like the uncoupled version above. The tolerance
    // is the point: the last defect there left the second run completing,
    // plausible, and wrong in the eleventh digit. A field model that caches
    // anything across runs and does not reset it fails here and nowhere else --
    // initialize() skips initialiseMatrices() when already initialised, so
    // resetForRun() is called from the unconditional part of it instead, and
    // nothing but this says that it is.
    //
    // WarmStartingField is exactly that model: it remembers the psi it last saw
    // and starts from it. With resetForRun() honoured the memory is cleared
    // before setInitialConditions asks, so the second run starts from PSI0 like
    // the first; without it the second run starts from the first run's *final*
    // psi, which is measurably different -- see the report for this task.
    auto fresh = makeCoupledSolver(8, 2, "lifecycle_coupled_fresh");
    auto reused = makeCoupledSolver(8, 2, "lifecycle_coupled_reused");

    bool armedBetweenRuns = false;
    {
        CapturedOutput quiet;
        fresh.sys->runSolver(T_FINAL);

        // Three runs, not two: the second is the one a missing reset breaks, and
        // a third catches anything that accumulates rather than simply differing
        // from the first.
        reused.sys->runSolver(T_FINAL);

        // The cache really was populated by the run that just finished, so the
        // next initialize() has something to clear. Without this the case would
        // go quietly vacuous the day FieldResidual stops being called.
        armedBetweenRuns = reused.field->isWarm();

        reused.sys->runSolver(T_FINAL);
        reused.sys->runSolver(T_FINAL);
    }

    BOOST_TEST(armedBetweenRuns,
               "the field model's per-run cache was never populated, so this case would "
               "pass whether or not resetForRun() is called");

    BOOST_TEST(maxAbsDifference(coupledSample(*reused.sys), coupledSample(*fresh.sys)) == 0.0,
               boost::test_tools::tolerance(0.0));

    // Not vacuous, and the coupling is live: psi has moved away from its initial
    // value, so geometry -- and therefore u -- is not the same as an uncoupled
    // run's would have been.
    const Vector want = coupledSample(*fresh.sys);
    BOOST_TEST(want.head(5).norm() > 1e-8);
    BOOST_TEST(std::abs(want(5) - WarmStartingField::PSI0) > 1e-8);

    removeOutput("lifecycle_coupled_fresh");
    removeOutput("lifecycle_coupled_reused");
}

BOOST_AUTO_TEST_CASE(psi_round_trips_through_a_restart)
{
    // The restart file has carried psi since the DoF accounting stopped being
    // open-coded -- Y is written at y.getDoF() bytes and the field block is last.
    // What it did not carry was any record of *how much* of Y that is, so the
    // reader could not shape a DGSoln over it and setInitialConditions refused
    // the combination outright. RestartData/nField is that record.
    //
    // The field DOF is differential, which is what stops this passing vacuously:
    // IDA_YA_YDP_INIT solves for algebraic *values*, so an algebraic psi would be
    // recomputed from the restored transport state and would come back right
    // whatever the file said. A differential value is held fixed, so the number
    // compared below is the number that was read off disk.
    const std::string stem = "lifecycle_coupled_restart";
    const double T_RESTART = 0.25, T_LATER = 0.5;

    auto original = makeCoupledSolver(8, 2, stem);
    original.sys->setOutputCadence(T_RESTART);

    {
        CapturedOutput quiet;
        original.sys->initialize();
        original.sys->integrate(T_RESTART);
    }
    const double psiBefore = original.sys->getSolution().Field(0);
    const Vector uBefore = coupledSample(*original.sys).head(5);
    {
        CapturedOutput quiet;
        original.sys->destroySundials();
    }

    // ---- read it back the way runManta does ----------------------------------

    netCDF::NcFile restartFile;
    BOOST_REQUIRE_NO_THROW(
        restartFile.open(stem + ".restart.nc", netCDF::NcFile::FileMode::read));

    netCDF::NcGroup gridGroup = restartFile.getGroup("Grid");
    std::vector<Position> cellBoundaries(gridGroup.getDim("Index").getSize());
    gridGroup.getVar("CellBoundaries").getVar(cellBoundaries.data());
    Index order = 0;
    gridGroup.getVar("PolyOrder").getVar(&order);

    netCDF::NcGroup restartGroup = restartFile.getGroup("RestartData");
    const size_t nDOF_file = restartGroup.getDim("nDOF").getSize();
    std::vector<double> Y(nDOF_file), dYdt(nDOF_file);
    restartGroup.getVar("Y").getVar(Y.data());
    restartGroup.getVar("dYdt").getVar(dYdt.data());

    // The point of the format change. Without it a reader has to infer nField by
    // subtracting the uncoupled DoF formula from nDOF, which is the arithmetic
    // that was wrong in three places before y.getDoF() became the authority.
    netCDF::NcVar nFieldVar = restartGroup.getVar("nField");
    BOOST_REQUIRE(!nFieldVar.isNull());
    int nField_file = -1;
    nFieldVar.getVar(&nField_file);
    restartFile.close();

    BOOST_TEST(nField_file == 1);

    // **The oracle is the file, not getSolution().**
    //
    // psiBefore above comes from yJac, which setJacEvalY fills with
    // DGSoln::copy -- the very function this task taught to carry the field
    // block. Comparing yJac against yJac therefore agrees perfectly when
    // `psi_ = other.psi_` is deleted: both sides are zero, the case passes, and
    // a regression in the field block of copy() ships silently. Verified by
    // deleting that line, which leaves the earlier form of this test green.
    //
    // Y is the raw array out of the netCDF file and has been nowhere near
    // DGSoln. The field block is last in the layout, so with nField_file == 1
    // the last entry is psi.
    const double psiFromFile = Y[nDOF_file - 1];
    BOOST_TEST(psiFromFile == psiBefore, boost::test_tools::tolerance(0.0));

    // Not vacuous, twice over. `!= PSI0` says the run actually moved psi, so a
    // file that stored nothing would not round-trip through this by accident --
    // but PSI0 is 0.5, so that distance is *satisfied by zero*, and a guard a
    // zeroed value satisfies is not a guard. Hence the second line.
    BOOST_TEST(std::abs(psiFromFile - WarmStartingField::PSI0) > 1e-6);
    BOOST_TEST(std::abs(psiFromFile) > 1e-6);

    Grid restartGrid(cellBoundaries);
    GeometricDiffusion restartedProblem;
    restartedProblem.setRestartValues(Y, dYdt, restartGrid, order, nField_file);

    auto field = std::make_shared<WarmStartingField>();
    SystemSolver restarted(restartGrid, order, &restartedProblem);
    restarted.setTau(1.0);
    restarted.resetCoeffs();
    restarted.setInputFile(stem + "_resumed");
    // Below T_RESTART. A restart takes the output cadence as IDA's first step
    // (Solver.cpp), and a cadence longer than what is left of the run is a first
    // step longer than the run.
    restarted.setOutputCadence(T_RESTART / 5.0);
    restarted.setNOutput(11);
    restarted.setInitialTime(T_RESTART);
    restarted.setMinStepSize(1e-12);
    restarted.setTolerances({1e-8}, 1e-6);
    restarted.setWriteOutput(false);
    restarted.setFieldModel(field);

    // initialize() alone: yJac holds the initial condition after it, and the
    // initial condition is what a restart is. Integrating further would only add
    // the resumed run's own error to the comparison.
    {
        CapturedOutput quiet;
        restarted.initialize();
    }

    // 1e-12 is slack, not a measured bound: this comes back *bit* exact, and
    // structurally so. psi is a differential value, IDA_YA_YDP_INIT holds every
    // differential value fixed, and netCDF stores a double as a double -- so the
    // number below is the one the file carries, not one re-derived from it. If
    // this ever stops being exact, something is recomputing psi rather than
    // resuming it, and the tolerance is not the thing to adjust.
    BOOST_CHECK_SMALL(std::abs(restarted.getSolution().Field(0) - psiFromFile), 1e-12);

    // ...and y' with it: every component but du/dt, bit for bit. IDACalcIC is
    // skipped on this path, so whatever dydt holds is what IDA's first step
    // predicts from. It used to be zero everywhere but du/dt -- psi' included,
    // though psi is differential here and moving -- and IDA's predictor then saw
    // a state whose algebraic and field components stood still. The first step's
    // error estimate went like h |y'| instead of h^2, and on AuxVarTest that was
    // eight error-test failures of the ten allowed. du/dt itself is solved out
    // of the u row, so it is checked against that and not against the file.
    {
        std::vector<double> resumedCopy(N_VGetArrayPointer(restarted.dYdt),
                                        N_VGetArrayPointer(restarted.dYdt) + nDOF_file);
        std::vector<double> fileCopy(dYdt);
        DGSoln resumedMap(1, restartGrid, order, resumedCopy.data(), 0, 0, nField_file);
        DGSoln fileMap(1, restartGrid, order, fileCopy.data(), 0, 0, nField_file);
        // Blank du/dt in both, then compare everything else exactly.
        resumedMap.u(0).zeroCoeffs();
        fileMap.u(0).zeroCoeffs();
        size_t mismatched = 0;
        for (size_t i = 0; i < nDOF_file; ++i)
            if (resumedCopy[i] != fileCopy[i])
                ++mismatched;
        BOOST_TEST(mismatched == 0u, mismatched << " entries of y' other than du/dt differ from the restart file's");
        // Not vacuous: the file's y' is not zero where the old path put zeros.
        BOOST_TEST(std::abs(dYdt[nDOF_file - 1]) > 1e-6, "psi' in the file is " << dYdt[nDOF_file - 1]);
    }

    // ...and the transport state came back with it, so the psi above is the psi
    // of the same solution rather than of some other one.
    for (Index i = 0; i < 5; ++i)
        BOOST_CHECK_SMALL(std::abs(restarted.getSolution().u(0)(0.1 + 0.2 * i) - uBefore(i)),
                          1e-10);

    // ---- and the resumed state is usable, not merely readable ----------------
    //
    // Everything above says psi came back. It does not say the run can go on
    // from there: a state that is read correctly and then cannot be integrated
    // is a restart that does not work. So continue to T_LATER and compare
    // against a single uninterrupted run to the same time.
    //
    // Not bit for bit, and it cannot be: the two routes re-initialise the
    // integrator at different points and take genuinely different step
    // sequences, which is why the regression suite's round trips compare in L2
    // at a tolerance too. Measured, at atol 1e-8 / rtol 1e-6, they agree to
    // 1.0e-8 in psi and 6.4e-8 in u -- so the 1e-6 below carries about a
    // decade and a half of slack, which is the right amount for a quantity
    // set by where two different step sequences land inside their own
    // tolerance.
    {
        CapturedOutput quiet;
        restarted.integrate(T_LATER);
    }

    auto straight = makeCoupledSolver(8, 2, stem + "_straight");
    straight.sys->setOutputCadence(T_LATER);
    straight.sys->setWriteOutput(false);
    {
        CapturedOutput quiet;
        straight.sys->runSolver(T_LATER);
    }

    BOOST_CHECK_SMALL(std::abs(restarted.getSolution().Field(0) -
                               straight.sys->getSolution().Field(0)),
                      1e-6);
    for (Index i = 0; i < 5; ++i)
        BOOST_CHECK_SMALL(std::abs(restarted.getSolution().u(0)(0.1 + 0.2 * i) -
                                   straight.sys->getSolution().u(0)(0.1 + 0.2 * i)),
                          1e-6);

    // The continuation actually went somewhere, so the agreement above is not
    // two runs sitting still together.
    BOOST_TEST(std::abs(restarted.getSolution().Field(0) - psiFromFile) > 1e-4);

    {
        CapturedOutput quiet;
        restarted.destroySundials();
    }
    removeOutput(stem);
    removeOutput(stem + "_resumed");
    removeOutput(stem + "_straight");
}

BOOST_AUTO_TEST_CASE(a_coupled_run_writes_the_field_group)
{
    // The netCDF group is the only part of the coupling a user ever sees, and
    // there is deliberately no regression case that would exercise it -- no field
    // model is registered, so no `.conf` can select one. This is its cover.
    const std::string stem = "lifecycle_coupled_output";
    auto run = makeCoupledSolver(8, 2, stem);

    {
        CapturedOutput quiet;
        run.sys->runSolver(T_FINAL);
    }

    netCDF::NcFile out;
    BOOST_REQUIRE_NO_THROW(out.open(stem + ".nc", netCDF::NcFile::FileMode::read));

    // Named from the spec, not from a string literal in NetCDFIO.cpp.
    netCDF::NcGroup group = out.getGroup("WarmStart");
    BOOST_REQUIRE(!group.isNull());

    // The coordinate the geometry is expressed against, so a run records what its
    // x meant.
    std::string label;
    group.getAtt("label").getValues(label);
    BOOST_TEST(label == "x");

    // psi is a time series -- it has no x dependence -- and the geometry slot is
    // a spatial field, like u. Getting those two the wrong way round is the
    // mistake this checks: both would still be "present".
    netCDF::NcVar psi = group.getVar("psi");
    BOOST_REQUIRE(!psi.isNull());
    BOOST_TEST(psi.getDimCount() == 1);

    netCDF::NcVar g = group.getVar("g");
    BOOST_REQUIRE(!g.isNull());
    BOOST_TEST(g.getDimCount() == 2);

    std::string units;
    psi.getAtt("units").getValues(units);
    BOOST_TEST(units == "1");

    const size_t nTimes = psi.getDim(0).getSize();
    BOOST_TEST(nTimes >= 2u);

    std::vector<double> psiSeries(nTimes);
    psi.getVar(psiSeries.data());
    BOOST_TEST(psiSeries[0] == WarmStartingField::PSI0, boost::test_tools::tolerance(1e-12));
    BOOST_TEST(std::abs(psiSeries[nTimes - 1] - WarmStartingField::PSI0) > 1e-8);

    // g = 1 + psi cos(pi x) at the final psi, sampled at the output grid. Checked
    // at the ends, where cos(pi x) is +-1 and the two would differ by 2 psi if
    // the geometry were written at the wrong time or the wrong psi.
    const size_t nx = g.getDim(1).getSize();
    std::vector<double> gFinal(nx);
    g.getVar({nTimes - 1, 0}, {1, nx}, gFinal.data());
    BOOST_TEST(gFinal.front() == 1.0 + psiSeries[nTimes - 1], boost::test_tools::tolerance(1e-12));
    BOOST_TEST(gFinal.back() == 1.0 - psiSeries[nTimes - 1], boost::test_tools::tolerance(1e-12));

    out.close();
    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(initialize_starts_at_a_nonzero_time)
{
    // IDACalcIC's tout1 is an absolute *time* -- "the first value of t at which a
    // solution will be requested" -- and initialize() used to pass the *interval*,
    // `dt0 > 0 ? dt0 : dt`. Those are the same number only at t0 = 0, which is
    // where every other fixture in this file starts, so nothing caught it.
    //
    // Set the initial time equal to the output cadence and tout1 lands exactly on
    // t0. IDA rejects that outright -- IDA_ILL_INPUT (-22), "tout1 too close to t0
    // to attempt initial condition calculation", before it evaluates a single
    // residual -- and initialize() turns the failure into a throw, so the run dies
    // with a message pointing into SUNDIALS. A restart is the ordinary way to
    // reach this, since it resumes at the time the file was written, but nothing
    // about it needs a restart: t_initial = delta_t is enough.
    //
    // Both halves are asserted. The equal case is the one that used to throw; the
    // larger t0 is the quieter half of the same error, where tout1 came out
    // *behind* t0 and handed IDA the wrong direction of integration. IDA does not
    // reject that, so it never announced itself.
    constexpr double CADENCE = T_FINAL;

    for (double t0 : {CADENCE, 4.0 * CADENCE})
    {
        Grid grid(0.0, 1.0, nCells);
        TestDiffusion problem(lifecycle_config);
        SystemSolver sys(grid, k, &problem);
        configure(sys, "lifecycle_nonzero_t0");
        sys.setInitialTime(t0);

        // Reached directly: dt is MANTA_TEST_PRIVATE, and the premise of this
        // case is that the cadence and t0 coincide.
        BOOST_TEST_REQUIRE(sys.dt == CADENCE,
                           "configure() no longer sets the cadence this case needs");

        {
            CapturedOutput quiet;
            BOOST_CHECK_NO_THROW(sys.initialize());
        }

        // Not vacuous: IDACalcIC has to have run and done something, or the case
        // would pass just as well if the call were removed.
        const long idaResEvals = idaResidualEvals(sys);
        BOOST_TEST(idaResEvals > 0,
                   "IDACalcIC evaluated no residuals at t0 = " << t0
                       << ", so it cannot have run");

        {
            CapturedOutput quiet;
            BOOST_CHECK_NO_THROW(sys.integrate(t0 + 2.0 * CADENCE));
            sys.destroySundials();
        }
    }

    removeOutput("lifecycle_nonzero_t0");
}

BOOST_AUTO_TEST_CASE(a_resumed_steady_solve_does_not_re_climb_the_ser_ramp)
{
    // A solve stopped by MaxContinuationSteps is stopped by its budget, not by
    // its method: the state it reached and the pseudo-time step SER climbed to
    // are both still good, and continueSteadyState() picks up both.
    //
    // A fresh solveSteadyState() picks up neither knowingly -- it re-enters at
    // PseudoTransientInitialStep, so each slice repeats the ramp the previous
    // one paid for. On a problem whose dt has to climb several orders of
    // magnitude that ramp *is* the solve, which is why this is measured in
    // continuation steps against one uninterrupted solve rather than asserted
    // as an inequality between the two sliced variants.
    constexpr int SLICE = 3;

    auto build = [](SystemSolver &sys)
    {
        configure(sys, "lifecycle_resume");
        sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
        sys.setSteadyStateTolerance(1e-10);
        sys.setPseudoTransientInitialStep(1e-4);
    };

    // The reference: one uninterrupted solve.
    int wholeSteps = 0;
    Vector wholeU;
    {
        Grid grid(0.0, 1.0, nCells);
        NonlinearDiffusion problem;
        SystemSolver sys(grid, k, &problem);
        build(sys);
        CapturedOutput quiet;
        sys.initialize();
        sys.solveSteadyState();
        wholeSteps = sys.lastSteadyStats().steps;
        wholeU = sample(sys);
        sys.destroySundials();
    }
    BOOST_TEST_MESSAGE("uninterrupted: " << wholeSteps << " continuation steps");
    BOOST_REQUIRE(wholeSteps > 2 * SLICE);

    // The same solve in slices. `resume` chooses between continueSteadyState()
    // and a fresh solveSteadyState(), which is the whole comparison.
    auto sliced = [&](bool resume)
    {
        Grid grid(0.0, 1.0, nCells);
        NonlinearDiffusion problem;
        SystemSolver sys(grid, k, &problem);
        build(sys);
        sys.setMaxContinuationSteps(SLICE);

        int total = 0, slices = 0;
        CapturedOutput quiet;
        sys.initialize();
        while (slices < 40)
        {
            ++slices;
            try
            {
                if (resume && slices > 1)
                    sys.continueSteadyState();
                else
                    sys.solveSteadyState();
            }
            catch (std::exception const &)
            {
                // Out of steps for this slice, which is the expected exit until
                // the last one. The state stays in Y; nothing has been freed,
                // because this drives the phases rather than runSolver().
            }
            total += sys.lastSteadyStats().steps;
            if (sys.lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged)
                break;
        }
        const bool converged =
            (sys.lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged);
        Vector u = sample(sys);
        sys.destroySundials();
        return std::tuple{converged, total, u};
    };

    const auto [resumedOK, resumedSteps, resumedU] = sliced(true);
    const auto [restartedOK, restartedSteps, restartedU] = sliced(false);
    BOOST_TEST_MESSAGE("resumed:   converged=" << resumedOK << ", "
                       << resumedSteps << " continuation steps");
    BOOST_TEST_MESSAGE("restarted: converged=" << restartedOK << ", "
                       << restartedSteps << " continuation steps");

    // Resuming reaches the same answer, and pays no more than one extra step
    // per slice for the interruptions -- a slice cut off part way through a
    // step has that step retried by the next one.
    BOOST_TEST(resumedOK);
    const int slicesUsed = (resumedSteps + SLICE - 1) / SLICE;
    BOOST_TEST(resumedSteps <= wholeSteps + slicesUsed,
               "resuming cost " << resumedSteps << " steps against "
                   << wholeSteps << " uninterrupted");

    // Same answer, to the tolerance both solves were converged at.
    for (Index i = 0; i < wholeU.size(); ++i)
        BOOST_TEST(std::abs(resumedU(i) - wholeU(i)) < 1e-8,
                   "u differs at sample " << i << ": resumed " << resumedU(i)
                       << " against " << wholeU(i));

    // Not vacuous: without the resume the ramp restarts every slice, so the
    // same budget buys strictly less progress.
    BOOST_TEST(restartedSteps > resumedSteps,
               "restarting each slice cost " << restartedSteps
                   << " steps, no more than resuming's " << resumedSteps
                   << " -- the SER ramp cannot be being re-climbed");

    removeOutput("lifecycle_resume");
}

// SteadyStateSolver = "TimeMarch" stops on the steady solvers' own
// SteadyStateTest, made at each output time (timeMarchIsSteady), so a tolerance
// means one thing whichever solver reaches the steady state. It used to test the
// trace's change over an output interval against a floor that governed at any
// SteadyStateTolerance tighter than 1e-3, so the key moved nothing.
namespace
{
struct TimeMarchStop
{
    double t;      // when the run reported a steady state
    double measure; // the test's own quantity at the state it stopped at
};

// Integrate to a steady state under TimeMarch with `test`, and measure the
// state it stopped at with that test's own norm. The phases are driven
// separately so Y is still allocated when the run ends.
TimeMarchStop timeMarchStop(SystemSolver::SteadyTest test, double steadyTol, double stepTol,
                            std::string const &stem)
{
    Grid grid(0.0, 1.0, nCells);
    TestDiffusion problem(lifecycle_config);
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    sys.setOutputCadence(0.02);
    sys.setSteadyMode(SystemSolver::SteadyMode::TimeMarch);
    sys.setSteadyTest(test);
    sys.setSteadyStateTolerance(steadyTol);
    sys.setSteadyStateStepTolerance(stepTol);

    std::string text;
    {
        CapturedOutput out;
        sys.initialize();
        sys.integrate(10.0);
        text = out.text();
    }

    const std::string marker = "Steady State achieved at time t = ";
    const auto at = text.find(marker);
    BOOST_TEST_REQUIRE(at != std::string::npos, "the run never reported a steady state");
    // Printed to six figures; the stop is an output time, a multiple of the
    // cadence. TestDiffusion's data does not depend on t either way.
    TimeMarchStop stop{};
    stop.t = std::round(std::stod(text.substr(at + marker.size())) / 0.02) * 0.02;
    stop.measure = test == SystemSolver::SteadyTest::Residual ? sys.steadyResidualNorm(stop.t)
                                                              : sys.steadyCorrectionNorm(stop.t);
    sys.destroySundials();
    removeOutput(stem);
    return stop;
}
} // namespace

BOOST_AUTO_TEST_CASE(a_time_march_stops_on_the_steady_residual_under_residual)
{
    // Under Residual, SteadyStateTolerance bounds the weighted ||F|| here as it
    // does for PseudoTransient and Newton: a tighter one stops later, and the
    // state stopped at meets it.
    std::vector<TimeMarchStop> stops;
    for (double tol : {1e-2, 1e-4, 1e-6})
    {
        stops.push_back(timeMarchStop(SystemSolver::SteadyTest::Residual, tol, 0.33,
                                      "lifecycle_timemarch_residual"));
        BOOST_TEST_MESSAGE("Residual, SteadyStateTolerance " << tol << ": stops at t = "
                                                             << stops.back().t << ", ||F|| = "
                                                             << stops.back().measure);
        BOOST_TEST(stops.back().measure <= tol);
    }
    BOOST_TEST(stops[0].t < stops[1].t);
    BOOST_TEST(stops[1].t < stops[2].t);
}

BOOST_AUTO_TEST_CASE(a_time_march_stops_on_the_newton_correction_under_newton_step)
{
    // Under NewtonStep, the default, SteadyStateStepTolerance bounds the
    // undamped Newton correction in the error weights, and SteadyStateTolerance
    // is not read -- as for the steady solvers.
    std::vector<TimeMarchStop> stops;
    for (double tol : {1.0, 0.33, 1e-2})
    {
        stops.push_back(timeMarchStop(SystemSolver::SteadyTest::NewtonStep, 1e-3, tol,
                                      "lifecycle_timemarch_newton"));
        BOOST_TEST_MESSAGE("NewtonStep, SteadyStateStepTolerance " << tol << ": stops at t = "
                                                                   << stops.back().t
                                                                   << ", correction "
                                                                   << stops.back().measure);
        BOOST_TEST(stops.back().measure <= tol);
    }
    BOOST_TEST(stops[0].t < stops[1].t);
    BOOST_TEST(stops[1].t < stops[2].t);

    const TimeMarchStop other = timeMarchStop(SystemSolver::SteadyTest::NewtonStep, 1e-9, 0.33,
                                              "lifecycle_timemarch_newton");
    BOOST_TEST(other.t == stops[1].t);
}

BOOST_AUTO_TEST_CASE(a_time_march_check_does_not_perturb_the_integration)
{
    // The NewtonStep check factorises the Jacobian at alpha = 0 over the one IDA
    // is reusing, and has to put IDA's back. Every slice written before the stop
    // must be bit for bit the slice a run that never checks writes.
    auto slices = [](bool check, double tFinal, std::string const &stem)
    {
        Grid grid(0.0, 1.0, nCells);
        TestDiffusion problem(lifecycle_config);
        SystemSolver sys(grid, k, &problem);
        configure(sys, stem);
        sys.setOutputCadence(0.02);
        if (check)
        {
            sys.setSteadyMode(SystemSolver::SteadyMode::TimeMarch);
            sys.setSteadyTest(SystemSolver::SteadyTest::NewtonStep);
            sys.setSteadyStateTolerance(1e-3);
            sys.setSteadyStateStepTolerance(1e-2);
        }
        {
            CapturedOutput quiet;
            sys.runSolver(tFinal);
        }
        netCDF::NcFile out;
        out.open(stem + ".nc", netCDF::NcFile::FileMode::read);
        const size_t nt = out.getDim("t").getSize(), nx = out.getDim("x").getSize();
        std::vector<double> t(nt);
        out.getVar("t").getVar(t.data());
        std::vector<std::vector<double>> fields;
        for (const char *name : {"u", "q", "sigma"})
        {
            std::vector<double> v(nt * nx);
            out.getGroup(problem.getVariableName(0)).getVar(name).getVar(v.data());
            fields.push_back(std::move(v));
        }
        out.close();
        removeOutput(stem);
        return std::pair{t, fields};
    };

    const auto [tChecked, checked] = slices(true, 10.0, "lifecycle_timemarch_checked");
    const double tStop = tChecked.back();
    const auto [tPlain, plain] = slices(false, tStop, "lifecycle_timemarch_plain");

    BOOST_TEST_REQUIRE(tChecked.size() > 3u);
    BOOST_TEST_REQUIRE(tPlain.size() == tChecked.size());
    for (size_t f = 0; f < checked.size(); ++f)
        BOOST_TEST(checked[f] == plain[f], boost::test_tools::per_element());
}

BOOST_AUTO_TEST_SUITE_END()

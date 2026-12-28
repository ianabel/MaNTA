// SteadyStateTest = NewtonStep: a steady solve that stops on IDA's corrector
// test applied to the undamped Newton correction, rather than on ||F||.
//
// What these pin:
//
//  * the failure that motivated it -- a channel whose residual rows are small
//    converges invisibly under the Residual test -- and that NewtonStep does not
//    have it;
//  * that NewtonStep and a tight Residual solve agree where both converge;
//  * that the test fires at the tolerance it is given, and that tolerance
//    controls the error;
//  * the sweep budget, one flux and one derivative sweep per Newton iteration;
//  * that a sliced solve resumes exactly where it stopped;
//  * that a solve whose dt is capped still finishes after an undamped attempt
//    fails;
//  * that a step landing outside the case's domain is undone, whether the
//    case says so in its residual, by throwing, or only in its Jacobian;
//  * that maxNewtonStep keeps a damped step from overshooting at all, and is
//    laid out on u and its trace and nothing else.
//  * that the reversal safeguard's cosine is taken IN the error weights and
//    not in their reciprocal.

#include <boost/test/unit_test.hpp>

#include "CapturedOutput.hpp"
#include "SystemSolver.hpp"
#include "Types.hpp"

#include <nvector/nvector_serial.h>

#include <cmath>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <filesystem>
#include <format>
#include <string>
#include <tuple>

namespace
{

constexpr Index k = 2, nCells = 6;

void configure(SystemSolver &sys, std::string const &stem)
{
    sys.setTau(1.0);
    sys.resetCoeffs();
    sys.setInputFile(stem);
    sys.setOutputCadence(1.0);
    sys.setNOutput(11);
    sys.setInitialTime(0.0);
    sys.setMinStepSize(1e-12);
    sys.setTolerances({1e-8}, 1e-6);
    sys.setWriteOutput(false);
    sys.setEstimateObjectiveOnFinish(false);
}

void removeOutput(std::string const &stem)
{
    for (const char *ext : {".nc", ".restart.nc", ".dat"})
        std::filesystem::remove(stem + ext);
}

// Two channels on very different scales. Channel 0 is nonlinear diffusion with
// a unit source, which is what makes continuation take steps. Channel 1 is
// linear diffusion whose flux and source both carry EPS, so its steady state,
// u1 = x(1 - x)/2, is O(1) while every one of its residual rows is O(EPS): the
// shape of T3D's density, whose flux vanishes at steady state.
class TwoScaleDiffusion : public TransportSystem
{
public:
    static constexpr double EPS = 1e-4;

    TwoScaleDiffusion() : TransportSystem({.variables = numberedFields(2)}) {}

    Value LowerBoundary(Index i, Time) const override { return i == 0 ? 1.0 : 0.0; }
    Value UpperBoundary(Index, Time) const override { return 0.0; }

    Value SigmaFn(Index i, const State &s, Position, Time) override
    {
        return i == 0 ? (1.0 + s.u(0) * s.u(0)) * s.q(0) : EPS * s.q(1);
    }
    Value Sources(Index i, const State &, Position, Time) override
    {
        return i == 0 ? 1.0 : EPS;
    }

    void dSigmaFn_dq(Index i, VectorRef v, const State &s, Position, Time) override
    {
        if (i == 0)
            v[0] = 1.0 + s.u(0) * s.u(0);
        else
            v[1] = EPS;
    }
    void dSigmaFn_du(Index i, VectorRef v, const State &s, Position, Time) override
    {
        if (i == 0)
            v[0] = 2.0 * s.u(0) * s.q(0);
    }
    void dSources_du(Index, VectorRef, const State &, Position, Time) override {}
    void dSources_dq(Index, VectorRef, const State &, Position, Time) override {}
    void dSources_dsigma(Index, VectorRef, const State &, Position, Time) override {}

    Value InitialValue(Index i, Position x) const override { return i == 0 ? 1.0 - x : 0.0; }
    Value InitialDerivative(Index i, Position) const override { return i == 0 ? -1.0 : 0.0; }

    static double exactU1(double x) { return 0.5 * x * (1.0 - x); }
};

// Nonlinear diffusion that counts its flux and derivative calls, per point.
class CountingNonlinearDiffusion : public TransportSystem
{
public:
    CountingNonlinearDiffusion() : TransportSystem({.variables = numberedFields(1)}) {}

    Value LowerBoundary(Index, Time) const override { return 1.0; }
    Value UpperBoundary(Index, Time) const override { return 0.0; }

    Value SigmaFn(Index, const State &s, Position, Time) override
    {
        ++calls;
        return (1.0 + s.u(0) * s.u(0)) * s.q(0);
    }
    Value Sources(Index, const State &, Position, Time) override { return 1.0; }

    void dSigmaFn_dq(Index, VectorRef v, const State &s, Position, Time) override
    {
        ++derivCalls;
        v[0] = 1.0 + s.u(0) * s.u(0);
    }
    void dSigmaFn_du(Index, VectorRef v, const State &s, Position, Time) override
    {
        v[0] = 2.0 * s.u(0) * s.q(0);
    }
    void dSources_du(Index, VectorRef, const State &, Position, Time) override {}
    void dSources_dq(Index, VectorRef, const State &, Position, Time) override {}
    void dSources_dsigma(Index, VectorRef, const State &, Position, Time) override {}

    Value InitialValue(Index, Position x) const override { return 1.0 - x; }
    Value InitialDerivative(Index, Position) const override { return -1.0; }

    long calls = 0;
    long derivCalls = 0;
};

// A source that drives u to 1 everywhere, S = S0 (1 - u|u|), between Dirichlet
// ends at 1: the steady state is u = 1 exactly. Started from a profile that
// dips to 0.01 mid-way, where the linearised source has almost no restoring
// term, a damped step at dt ~ 1 overshoots far past 1. Above U_MAX the case is
// outside its domain: it returns NaN or, with `throws`, throws -- the two ways a
// case says so. With `nanJacobian` it says so only in its derivative, as a case
// does where a value has underflowed and its derivative has not: the residual
// stays finite everywhere and dS/du is NaN above U_NAN_JACOBIAN, which is lower
// than U_MAX because the overshoot passes U_MAX at a face before it does at the
// nodes the Jacobian is taken at. `maxNewtonStep` is the variable's.
class OvershootingSource : public TransportSystem
{
public:
    static constexpr double S0 = 100.0, U_MAX = 2.0, U_NAN_JACOBIAN = 1.5;

    explicit OvershootingSource(bool throws, bool nanJacobian = false,
                                std::optional<double> maxNewtonStep = std::nullopt)
        : TransportSystem(spec(maxNewtonStep)), throws(throws), nanJacobian(nanJacobian)
    {
    }

    static SystemSpec spec(std::optional<double> maxNewtonStep)
    {
        SystemSpec s{.variables = numberedFields(1)};
        s.variables[0].maxNewtonStep = maxNewtonStep;
        return s;
    }

    Value LowerBoundary(Index, Time) const override { return 1.0; }
    Value UpperBoundary(Index, Time) const override { return 1.0; }

    Value SigmaFn(Index, const State &s, Position, Time) override { return guard(s, s.q(0)); }
    Value Sources(Index, const State &s, Position, Time) override
    {
        return guard(s, S0 * (1.0 - s.u(0) * std::abs(s.u(0))));
    }

    void dSigmaFn_dq(Index, VectorRef v, const State &, Position, Time) override { v[0] = 1.0; }
    void dSigmaFn_du(Index, VectorRef, const State &, Position, Time) override {}
    void dSources_du(Index, VectorRef v, const State &s, Position, Time) override
    {
        v[0] = nanJacobian && s.u(0) > U_NAN_JACOBIAN ? std::numeric_limits<double>::quiet_NaN()
                                                      : -2.0 * S0 * std::abs(s.u(0));
    }
    void dSources_dq(Index, VectorRef, const State &, Position, Time) override {}
    void dSources_dsigma(Index, VectorRef, const State &, Position, Time) override {}

    Value InitialValue(Index, Position x) const override { return 1.0 - 3.96 * x * (1.0 - x); }
    Value InitialDerivative(Index, Position x) const override { return -3.96 * (1.0 - 2.0 * x); }

private:
    Value guard(const State &s, Value v) const
    {
        if (s.u(0) <= U_MAX || nanJacobian)
            return v;
        if (throws)
            throw std::runtime_error("u outside the case's domain");
        return std::numeric_limits<double>::quiet_NaN();
    }
    bool throws, nanJacobian;
};

struct Answer
{
    bool converged = false;
    Vector u0, u1;
    SystemSolver::SteadyStats stats;
};

// One steady solve of TwoScaleDiffusion; `setup` chooses the test and mode.
template <typename Setup>
Answer solveTwoScale(std::string const &stem, Setup setup)
{
    Grid grid(0.0, 1.0, nCells);
    TwoScaleDiffusion problem;
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    setup(sys);

    Answer a;
    {
        CapturedOutput quiet;
        sys.initialize();
        sys.solveSteadyState();
        sys.captureState();
    }
    a.converged = sys.lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged;
    a.stats = sys.lastSteadyStats();
    a.u0.resize(9);
    a.u1.resize(9);
    for (Index i = 0; i < 9; ++i)
    {
        const double x = 0.1 * (i + 1);
        a.u0(i) = sys.yJac.u(0)(x);
        a.u1(i) = sys.yJac.u(1)(x);
    }
    {
        CapturedOutput quiet;
        sys.destroySundials();
    }
    removeOutput(stem);
    return a;
}

double u1Error(Answer const &a)
{
    double e = 0.0;
    for (Index i = 0; i < a.u1.size(); ++i)
        e = std::max(e, std::abs(a.u1(i) - TwoScaleDiffusion::exactU1(0.1 * (i + 1))));
    return e;
}

} // namespace

BOOST_AUTO_TEST_SUITE(steady_newton_step_tests)

BOOST_AUTO_TEST_CASE(newton_step_converges_the_channel_the_residual_test_cannot_see)
{
    // The failure in the design's "Why": a channel whose residual rows are
    // small hardly enters ||F||, so the Residual test fires on the other
    // channel and returns this one wherever continuation had got to. Its
    // steady state is quadratic, so it lies in the k = 2 space and the only
    // error left is the solver's.
    const Answer residual = solveTwoScale("newton_step_two_scale_residual", [](SystemSolver &sys)
    {
        sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
        sys.setPseudoTransientInitialStep(1e-2);
        sys.setSteadyStateTolerance(1e-3);
        sys.setSteadyTest(SystemSolver::SteadyTest::Residual);
    });
    const Answer newtonStep = solveTwoScale("newton_step_two_scale_ns", [](SystemSolver &sys)
    {
        sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
        sys.setPseudoTransientInitialStep(1e-2);
        sys.setSteadyStateTolerance(1e-3); // arms the solve; unread under NewtonStep
        sys.setSteadyTest(SystemSolver::SteadyTest::NewtonStep);
    });

    BOOST_TEST_MESSAGE(std::format("u1 error: Residual {:.2e} in {} steps, NewtonStep {:.2e} in {} steps",
                                   u1Error(residual), residual.stats.steps,
                                   u1Error(newtonStep), newtonStep.stats.steps));
    BOOST_TEST(residual.converged);
    BOOST_TEST(newtonStep.converged);

    // Residual stops with the small channel nowhere near its answer...
    BOOST_TEST(u1Error(residual) > 1e-2);
    // ...and NewtonStep converges it to its tolerances: rtol 1e-6 on an O(0.1)
    // answer, atol 1e-8.
    BOOST_TEST(u1Error(newtonStep) < 1e-6);
}

BOOST_AUTO_TEST_CASE(newton_step_agrees_with_a_tight_residual_solve)
{
    // Where both tests converge everything, they converge to one answer, from
    // either mode. The Residual reference is run far tighter than any
    // tolerance here so that it is the fixed point.
    const Answer reference = solveTwoScale("newton_step_reference", [](SystemSolver &sys)
    {
        sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
        sys.setPseudoTransientInitialStep(1e-2);
        sys.setSteadyStateTolerance(1e-13);
        sys.setSteadyTest(SystemSolver::SteadyTest::Residual);
    });
    BOOST_REQUIRE(reference.converged);

    for (auto mode : {SystemSolver::SteadyMode::PseudoTransient, SystemSolver::SteadyMode::Newton})
    {
        const Answer a = solveTwoScale("newton_step_agrees", [mode](SystemSolver &sys)
        {
            sys.setSteadyMode(mode);
            sys.setPseudoTransientInitialStep(1e-2);
            sys.setSteadyStateTolerance(1e-3);
            sys.setSteadyTest(SystemSolver::SteadyTest::NewtonStep);
        });
        BOOST_TEST(a.converged);
        const double d0 = (a.u0 - reference.u0).cwiseAbs().maxCoeff();
        const double d1 = (a.u1 - reference.u1).cwiseAbs().maxCoeff();
        BOOST_TEST_MESSAGE(std::format("{}: |du0| {:.2e}, |du1| {:.2e}, {} steps",
                                       mode == SystemSolver::SteadyMode::Newton ? "Newton" : "PseudoTransient",
                                       d0, d1, a.stats.steps));
        BOOST_TEST(d0 < 1e-6);
        BOOST_TEST(d1 < 1e-6);
    }
}

BOOST_AUTO_TEST_CASE(the_test_passes_at_the_tolerance_it_is_given)
{
    // The reported ss * ||d|| is the quantity tested, so on convergence it is
    // at or below the tolerance -- and, on a linearly convergent iteration, not
    // far below it, which is what says the test fired rather than being jumped
    // past. A hundredfold tighter tolerance (IDACalcIC's against the
    // corrector's) then buys a correspondingly smaller error. Measured:
    // ss|d| 0.11 and 6.3e-4, errors 1.5e-8 and 8.2e-11.
    const Answer reference = solveTwoScale("newton_step_tol_reference", [](SystemSolver &sys)
    {
        sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
        sys.setPseudoTransientInitialStep(1e-2);
        sys.setSteadyStateTolerance(1e-13);
        sys.setSteadyTest(SystemSolver::SteadyTest::Residual);
    });

    double lastError = std::numeric_limits<double>::infinity();
    for (double tol : {0.33, 0.0033})
    {
        const Answer a = solveTwoScale("newton_step_tol", [tol](SystemSolver &sys)
        {
            // Newton mode: one undamped solve from the initial state, so the
            // test is made on a solve that has a long way to go.
            sys.setSteadyMode(SystemSolver::SteadyMode::Newton);
            sys.setSteadyStateTolerance(1e-3);
            sys.setSteadyTest(SystemSolver::SteadyTest::NewtonStep);
            sys.setSteadyStateStepTolerance(tol);
            // Modified Newton: one Jacobian per solve, so the iteration
            // converges linearly and the test crosses its threshold near the
            // tolerance, rather than jumping past it to round-off as the
            // quadratic convergence of full Newton does.
            sys.setNewtonJacobianReuse(1000);
            sys.setNewtonMaxIterations(200);
        });
        BOOST_REQUIRE(a.converged);
        BOOST_TEST(a.stats.correctionTest <= tol);
        BOOST_TEST(a.stats.correctionTest > 0.1 * tol);
        const double err = std::max((a.u0 - reference.u0).cwiseAbs().maxCoeff(),
                                    (a.u1 - reference.u1).cwiseAbs().maxCoeff());
        BOOST_TEST_MESSAGE(std::format("tol {:g}: ss|d| = {:.2e}, error {:.2e}", tol,
                                       a.stats.correctionTest, err));
        // Within the run's tolerances (rtol 1e-6 on O(1) values)...
        BOOST_TEST(err < 1e-6);
        // ...and the tighter test is worth at least a factor of ten.
        BOOST_TEST(err < 0.1 * lastError);
        lastError = err;
    }
}

BOOST_AUTO_TEST_CASE(a_newton_step_solve_spends_one_flux_and_one_derivative_sweep_per_iteration)
{
    // Newton mode, full Newton (NewtonJacobianReuse = 1). One flux sweep builds
    // sigma from the initial condition; then each Newton iteration evaluates
    // the residual at its iterate and builds the Jacobian there. Accepting the
    // converged iterate evaluates nothing, as IDA never evaluates its converged
    // corrector; the last flux sweep is the residual reported for the state
    // returned (finalResidualNorm). 2 + n against the Residual path's 2 + 2n.
    Grid grid(0.0, 1.0, nCells);
    CountingNonlinearDiffusion problem;
    SystemSolver sys(grid, k, &problem);
    configure(sys, "newton_step_sweeps");
    sys.setSteadyMode(SystemSolver::SteadyMode::Newton);
    sys.setSteadyStateTolerance(1e-3);
    sys.setSteadyTest(SystemSolver::SteadyTest::NewtonStep);
    sys.setNewtonMaxIterations(50);

    {
        CapturedOutput quiet;
        sys.initialize();
        sys.solveSteadyState();
    }

    const long nodes = nCells * (k + 1);
    BOOST_TEST(problem.calls % nodes == 0);
    BOOST_TEST(problem.derivCalls % nodes == 0);
    const long flux = problem.calls / nodes, deriv = problem.derivCalls / nodes;
    const auto stats = sys.lastSteadyStats();
    BOOST_TEST_MESSAGE(std::format("{} Newton iterations: {} flux sweeps, {} derivative sweeps",
                                   stats.newtonIters, flux, deriv));

    BOOST_TEST((sys.lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged));
    BOOST_TEST(stats.rejected == 0);
    BOOST_TEST(stats.steps == 1);
    BOOST_TEST(flux == 2 + stats.newtonIters);
    BOOST_TEST(stats.residualEvals == 1 + stats.newtonIters);
    BOOST_TEST(deriv == stats.newtonIters);

    {
        CapturedOutput quiet;
        sys.destroySundials();
    }
    removeOutput("newton_step_sweeps");
}

BOOST_AUTO_TEST_CASE(a_sliced_newton_step_solve_resumes_exactly)
{
    // Everything the loop carries from one step to the next -- dt, the SER
    // reference, the undamped-attempt state -- survives a slice, so a solve
    // cut into slices of two steps takes the same steps as an uninterrupted
    // one and reaches the same answer to the bit.
    constexpr int SLICE = 2;

    auto build = [](SystemSolver &sys)
    {
        configure(sys, "newton_step_resume");
        sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
        sys.setPseudoTransientInitialStep(1e-4);
        sys.setSteadyStateTolerance(1e-3);
        sys.setSteadyTest(SystemSolver::SteadyTest::NewtonStep);
    };

    auto solve = [&](int slice)
    {
        Grid grid(0.0, 1.0, nCells);
        TwoScaleDiffusion problem;
        SystemSolver sys(grid, k, &problem);
        build(sys);
        if (slice > 0)
            sys.setMaxContinuationSteps(slice);

        int total = 0;
        CapturedOutput quiet;
        sys.initialize();
        for (int slices = 0; slices < 200; ++slices)
        {
            try
            {
                if (slices > 0)
                    sys.continueSteadyState();
                else
                    sys.solveSteadyState();
            }
            catch (std::exception const &)
            {
                // Out of steps for this slice.
            }
            total += sys.lastSteadyStats().steps;
            if (sys.lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged)
                break;
        }
        const bool converged = sys.lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged;
        sys.captureState();
        Vector u(9);
        for (Index i = 0; i < 9; ++i)
            u(i) = sys.yJac.u(0)(0.1 * (i + 1)) + sys.yJac.u(1)(0.1 * (i + 1));
        sys.destroySundials();
        return std::tuple{converged, total, u};
    };

    const auto [wholeOK, wholeSteps, wholeU] = solve(0);
    const auto [slicedOK, slicedSteps, slicedU] = solve(SLICE);
    BOOST_TEST_MESSAGE(std::format("uninterrupted {} steps, sliced {} steps", wholeSteps, slicedSteps));
    BOOST_REQUIRE(wholeOK);
    BOOST_REQUIRE(wholeSteps > 2 * SLICE);
    BOOST_TEST(slicedOK);
    BOOST_TEST(slicedSteps == wholeSteps);
    for (Index i = 0; i < wholeU.size(); ++i)
        BOOST_TEST(slicedU(i) == wholeU(i));

    removeOutput("newton_step_resume");
}

BOOST_AUTO_TEST_CASE(the_reported_residual_is_the_returned_states)
{
    // The loop's own last norm is of the state its last step started from. The
    // number reported has to be F at the state the solve returns: on
    // convergence, and at the end of a slice, where it must be what the next
    // slice's first step then finds at the state it starts from.
    Grid grid(0.0, 1.0, nCells);
    TwoScaleDiffusion problem;
    SystemSolver sys(grid, k, &problem);
    configure(sys, "newton_step_reported_residual");
    sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    sys.setPseudoTransientInitialStep(1e-2);
    sys.setSteadyStateTolerance(1e-3);
    sys.setSteadyTest(SystemSolver::SteadyTest::NewtonStep);
    sys.setMaxContinuationSteps(2);

    int slices = 0;
    double last = 0.0;
    for (; slices < 200; ++slices)
    {
        try
        {
            CapturedOutput quiet;
            if (slices == 0)
            {
                sys.initialize();
                sys.solveSteadyState();
            }
            else
                sys.continueSteadyState();
        }
        catch (std::exception const &)
        {
            // Out of steps for this slice.
        }
        const auto steps = sys.lastSteadyStepStats();
        BOOST_REQUIRE(!steps.empty());
        if (slices > 0)
            BOOST_TEST(steps.front().residualNorm == last);
        last = sys.lastSteadyStats().residualNorm;
        BOOST_TEST(last == sys.steadyResidualNorm());
        if (sys.lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged)
            break;
    }
    BOOST_TEST(slices > 1);
    BOOST_TEST((sys.lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged));
    {
        CapturedOutput quiet;
        sys.destroySundials();
    }
    removeOutput("newton_step_reported_residual");

    // One continuation step takes a nonlinear case from its initial condition to its
    // answer, so the two norms are far apart there.
    CountingNonlinearDiffusion nonlinear;
    SystemSolver newton(grid, k, &nonlinear);
    configure(newton, "newton_step_reported_residual");
    newton.setSteadyMode(SystemSolver::SteadyMode::Newton);
    newton.setSteadyStateTolerance(1e-3);
    newton.setSteadyTest(SystemSolver::SteadyTest::NewtonStep);
    newton.setNewtonMaxIterations(50);
    {
        CapturedOutput quiet;
        newton.initialize();
        newton.solveSteadyState();
    }
    const double start = newton.lastSteadyStepStats().back().residualNorm;
    const double returned = newton.lastSteadyStats().residualNorm;
    BOOST_TEST_MESSAGE(std::format("||F|| {:.2e} where the last step started, {:.2e} returned",
                                   start, returned));
    BOOST_TEST((newton.lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged));
    BOOST_TEST(returned == newton.steadyResidualNorm());
    BOOST_TEST(returned < 1e-3 * start);
    {
        CapturedOutput quiet;
        newton.destroySundials();
    }
    removeOutput("newton_step_reported_residual");
}

BOOST_AUTO_TEST_CASE(a_damped_step_onto_a_state_with_no_residual_is_undone)
{
    // A damped step is one Newton iteration, accepted before the residual at its
    // result is evaluated. When that residual is NaN, or the case throws there,
    // or the residual is finite and a derivative of it is not, the next step
    // cannot start: retrying from the same state at a smaller dt evaluates the
    // same residual and the same derivatives. So the loop goes back to where
    // the bad step started, with a quarter of its dt. It used to retry in
    // place -- the NaN case then rejected every step until MaxRejectedSteps --
    // and to end the solve on the throw. The NaN Jacobian it did worse with:
    // the NaN did not reach the correction, and the solve "converged" on its
    // correction at |F| = 6520, u between 2 and 6.
    enum class Outside { NaN, Throws, NaNJacobian };
    for (Outside outside : {Outside::NaN, Outside::Throws, Outside::NaNJacobian})
    {
        const bool throws = outside == Outside::Throws;
        const char *name = outside == Outside::NaN ? "NaN" : throws ? "throwing" : "NaN Jacobian";
        const std::string stem = "newton_step_undo";
        Grid grid(0.0, 1.0, nCells);
        OvershootingSource problem(throws, outside == Outside::NaNJacobian);
        SystemSolver sys(grid, k, &problem);
        configure(sys, stem);
        sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
        sys.setPseudoTransientInitialStep(1.0);
        sys.setSteadyStateTolerance(1e-3);
        sys.setSteadyTest(SystemSolver::SteadyTest::NewtonStep);

        std::string message;
        {
            CapturedOutput quiet;
            sys.initialize();
            try
            {
                sys.solveSteadyState();
            }
            catch (std::exception const &e)
            {
                message = e.what();
            }
            sys.captureState();
        }
        BOOST_TEST(message.empty(), name << ": " << message);
        BOOST_TEST((sys.lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged),
                   name << " case did not converge");

        // Undone at the overshoot's result: no residual there, or, for the NaN
        // Jacobian, a finite one and no correction.
        int undone = 0;
        for (auto const &rec : sys.lastSteadyStepStats())
            if (!rec.accepted && (outside == Outside::NaNJacobian
                                      ? std::isfinite(rec.residualNorm) && !std::isfinite(rec.firstCorrection)
                                      : !std::isfinite(rec.residualNorm)))
                ++undone;
        BOOST_TEST(undone >= 1, name << ": the fixture never overshot, so it tests nothing");

        for (Index i = 0; i < 9; ++i)
            BOOST_TEST(sys.yJac.u(0)(0.1 * (i + 1)) == 1.0, boost::test_tools::tolerance(1e-6));

        {
            CapturedOutput quiet;
            sys.destroySundials();
        }
        removeOutput(stem);
    }
}

BOOST_AUTO_TEST_CASE(a_capped_solve_retries_its_undamped_attempt)
{
    // Only an undamped solve can pass the NewtonStep test, so a run has to
    // attempt one again after an attempt fails -- which it does once dt has
    // grown sixteenfold since. Under PseudoTransientMaxStep dt may not be able
    // to: the wait then has to end some other way, or the run converges under
    // its damped steps and never says so. Here dt starts at the cap, so the
    // first attempt is made from a state that still dips to 0.01, where an
    // undamped Newton step overshoots: it fails, and without the second wait
    // the solve ran out of 400 steps without attempting again. It must attempt
    // again once its damped steps' correction is within one tolerance unit, and
    // converge.
    const std::string stem = "newton_step_capped";
    constexpr double CAP = 1e-3;
    Grid grid(0.0, 1.0, nCells);
    OvershootingSource problem(false);
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    sys.setPseudoTransientInitialStep(CAP);
    sys.setPseudoTransientMaxStep(CAP);
    sys.setSteadyStateTolerance(1e-3);
    sys.setSteadyTest(SystemSolver::SteadyTest::NewtonStep);
    sys.setMaxContinuationSteps(400);

    std::string message;
    {
        CapturedOutput quiet;
        sys.initialize();
        try
        {
            sys.solveSteadyState();
        }
        catch (std::exception const &e)
        {
            message = e.what();
        }
        sys.captureState();
    }

    int failed = 0, attempts = 0;
    double failedAt = 0.0;
    for (auto const &rec : sys.lastSteadyStepStats())
    {
        if (!rec.undamped)
            continue;
        ++attempts;
        if (!rec.accepted)
        {
            ++failed;
            failedAt = rec.step;
        }
    }
    BOOST_TEST_MESSAGE(std::format("{} undamped attempts, {} failed, the last failure at step {}, {} steps",
                                   attempts, failed, failedAt, sys.lastSteadyStats().steps));
    BOOST_TEST(failed >= 1, "no undamped attempt failed, so the fixture tests nothing");
    BOOST_TEST(message.empty(), message);
    BOOST_TEST((sys.lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged),
               "a capped solve never attempted an undamped solve again");
    for (Index i = 0; i < 9; ++i)
        BOOST_TEST(sys.yJac.u(0)(0.1 * (i + 1)) == 1.0, boost::test_tools::tolerance(1e-6));

    {
        CapturedOutput quiet;
        sys.destroySundials();
    }
    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(a_limited_newton_step_never_leaves_the_domain)
{
    // The fixture above overshoots far past U_MAX on its first damped step.
    // With maxNewtonStep = 0.25 on u, no correction moves u by more than 0.25 at
    // a node, so no step can reach U_MAX from below 1.25: the solve converges
    // to the same answer without ever being undone or rejected, and the clipped
    // components are counted.
    const std::string stem = "newton_step_limited";
    constexpr double LIMIT = 0.25;
    Grid grid(0.0, 1.0, nCells);
    OvershootingSource problem(false, false, LIMIT);
    SystemSolver sys(grid, k, &problem);
    configure(sys, stem);
    sys.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    sys.setPseudoTransientInitialStep(1.0);
    sys.setSteadyStateTolerance(1e-3);
    sys.setSteadyTest(SystemSolver::SteadyTest::NewtonStep);

    std::string message;
    {
        CapturedOutput quiet;
        sys.initialize();
        try
        {
            sys.solveSteadyState();
        }
        catch (std::exception const &e)
        {
            message = e.what();
        }
        sys.captureState();
    }
    BOOST_TEST(message.empty(), message);
    BOOST_TEST((sys.lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged));
    BOOST_TEST(sys.lastSteadyStats().limitedCorrections > 0, "nothing was limited, so this tests nothing");
    for (auto const &rec : sys.lastSteadyStepStats())
        BOOST_TEST(std::isfinite(rec.residualNorm), "step " << rec.step << " left the domain");
    BOOST_TEST(sys.lastSteadyStats().rejected == 0);
    for (Index i = 0; i < 9; ++i)
        BOOST_TEST(sys.yJac.u(0)(0.1 * (i + 1)) == 1.0, boost::test_tools::tolerance(1e-6));

    {
        CapturedOutput quiet;
        sys.destroySundials();
    }
    removeOutput(stem);
}

BOOST_AUTO_TEST_CASE(the_newton_step_limit_is_on_u_and_its_trace)
{
    // A limited variable's limit covers its value at every node and its trace
    // at every face; sigma and q are found from the rest and are not limited,
    // and nor is anything in a run that limits nothing.
    constexpr double LIMIT = 0.25, BIG = 10.0;
    for (bool limited : {true, false})
    {
        const std::string stem = "newton_step_layout";
        Grid grid(0.0, 1.0, nCells);
        OvershootingSource problem(false, false, limited ? std::optional<double>{LIMIT} : std::nullopt);
        SystemSolver sys(grid, k, &problem);
        configure(sys, stem);
        {
            CapturedOutput quiet;
            sys.initialize();
        }
        const Index dof = static_cast<Index>(DGSoln::getDoF(1, nCells, k, 0, 0, 0));
        N_Vector x = N_VClone(sys.Y);
        BOOST_REQUIRE(N_VGetLength(x) == dof);
        N_VConst(-BIG, x);
        const long clipped = sys.limitNewtonCorrection(x);

        DGSoln view(1, grid, k, N_VGetArrayPointer(x));
        if (limited)
        {
            BOOST_TEST(clipped == static_cast<long>(nCells * (k + 1) + nCells + 1));
            for (Index c = 0; c < static_cast<Index>(nCells); ++c)
                for (Index l = 0; l <= k; ++l)
                {
                    BOOST_TEST(view.u(0).getCoeff(c).second(l) == -LIMIT);
                    BOOST_TEST(view.q(0).getCoeff(c).second(l) == -BIG);
                    BOOST_TEST(view.sigma(0).getCoeff(c).second(l) == -BIG);
                }
            for (Index f = 0; f <= static_cast<Index>(nCells); ++f)
                BOOST_TEST(view.lambda(0)(f) == -LIMIT);
        }
        else
        {
            BOOST_TEST(clipped == 0);
            for (Index j = 0; j < dof; ++j)
                BOOST_TEST(NV_Ith_S(x, j) == -BIG);
        }
        N_VDestroy(x);
        {
            CapturedOutput quiet;
            sys.destroySundials();
        }
        removeOutput(stem);
    }
}

BOOST_AUTO_TEST_CASE(a_newton_step_limit_must_be_positive)
{
    for (double bad : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN()})
        BOOST_CHECK_THROW(OvershootingSource(false, false, bad), std::invalid_argument);
    BOOST_CHECK_NO_THROW(OvershootingSource(false, false, std::numeric_limits<double>::infinity()));
}


// The damped step halves its relaxation when a correction reverses the last
// one, and "reverses" is measured by a cosine. getErrorWeights returns
// w = 1/(rtol|y| + atol), so a TIGHTLY toleranced component carries a LARGE
// weight and the error-weighted correction is delta * w -- the same scaling
// N_VWrmsNorm applies. Dividing by w instead measures the pair in the tolerance
// scale, where the loosely toleranced components dominate: the opposite
// weighting, and a uniform rescaling cancels in a cosine, so it only shows up
// where the weights vary across components. They do, across u, q, sigma, lambda
// and aux, and the scalar and field rows carry a sqrt(N) of their own.
BOOST_AUTO_TEST_CASE(the_reversal_cosine_is_taken_in_the_error_weights)
{
    SUNContext ctx = nullptr;
    BOOST_REQUIRE_EQUAL(SUNContext_Create(SUN_COMM_NULL, &ctx), 0);

    N_Vector ewt = N_VNew_Serial(2, ctx);
    N_VGetArrayPointer(ewt)[0] = 10.0;  // tight tolerance, large weight
    N_VGetArrayPointer(ewt)[1] = 0.1;   // loose

    // Opposed on the tight component, agreed on the loose one.
    N_Vector prev = N_VNew_Serial(2, ctx), curr = N_VNew_Serial(2, ctx);
    N_VGetArrayPointer(prev)[0] = -1.0;
    N_VGetArrayPointer(prev)[1] = 1.0;
    N_VGetArrayPointer(curr)[0] = 1.0;
    N_VGetArrayPointer(curr)[1] = 1.0;

    N_Vector a = N_VNew_Serial(2, ctx), b = N_VNew_Serial(2, ctx);
    SystemSolver::stepInErrorWeights(prev, ewt, a);
    SystemSolver::stepInErrorWeights(curr, ewt, b);
    const double cosine = SystemSolver::cosineBetween(a, b);

    // What the other weighting would have said, so the test records the bug it
    // guards rather than only the answer.
    N_VDiv(prev, ewt, a);
    N_VDiv(curr, ewt, b);
    const double reciprocal = SystemSolver::cosineBetween(a, b);

    BOOST_TEST_MESSAGE("in the weights " << cosine << ", in their reciprocal " << reciprocal);
    BOOST_CHECK_LT(cosine, -0.5);       // REVERSAL_COSINE: the safeguard fires
    BOOST_CHECK_GT(reciprocal, 0.0);    // ...and would not have, weighted the other way

    for (N_Vector v : {ewt, prev, curr, a, b})
        N_VDestroy(v);
    SUNContext_Free(&ctx);
}

BOOST_AUTO_TEST_SUITE_END()

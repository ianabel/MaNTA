// General boundary ends: TraceRow and FluxRow (SystemSpec.hpp).
//
// A general end's rows couple the variables there, and may be nonlinear. Its
// static matrices hold only each row's tau terms, and the rest is assembled
// from the state: addBoundaryRows in the residual, applyBoundaryRowJacobian in
// the Jacobian. What is checked here:
//
//   * closed forms. Steady linear diffusion with no source has linear
//     profiles, which every P_k with k >= 1 holds exactly, and at the exact
//     state lambda is u's trace, so every row reduces to the condition it
//     states. The discrete solution is then the exact one to round-off, which
//     is what lets these catch a sign: get one wrong and the method converges,
//     at the right rate, to some other straight line;
//   * equivalences: a diagonal linear flux row is a Mixed end, and a unit trace
//     row a Dirichlet one, solved for rather than eliminated;
//   * a nonlinear row, from the hook, against its closed form;
//   * the Jacobian, against a finite difference of the residual: a general row
//     is not a zero row, so a general end leaves nothing undefined;
//   * dF/dt, against a central difference of the residual in t;
//   * the refusals: a spec whose rows are malformed, and an end whose rows leave
//     a trace undetermined.

#include <boost/test/unit_test.hpp>

#include "CapturedOutput.hpp"
#include "AdjointProblem.hpp"
#include "FiniteDifferenceJacobian.hpp"
#include "SystemSolver.hpp"
#include "Types.hpp"

#include <sundials/sundials_context.h>

#include <cmath>
#include <filesystem>
#include <numbers>
#include <vector>

namespace
{

// sigma_hat_i = kappa_i q_i, kappa = (1, 2): the stored sigma, q and sigma_hat
// are distinguishable numbers for the second variable, so a d coefficient
// cannot pass for a b one. A source s_i, zero by default.
class CoupledDiffusion : public TransportSystem
{
public:
    CoupledDiffusion(std::vector<BoundaryCondition> lower, std::vector<BoundaryCondition> upper)
        : TransportSystem(spec(lower, upper))
    {
    }

    static SystemSpec spec(std::vector<BoundaryCondition> const &lower, std::vector<BoundaryCondition> const &upper)
    {
        SystemSpec s;
        for (std::size_t i = 0; i < lower.size(); ++i)
            s.variables.push_back({"u" + std::to_string(i), "a diffused quantity", "", lower[i], upper[i]});
        return s;
    }

    double kappa(Index i) const { return i == 0 ? 1.0 : 2.0; }

    Value SigmaFn(Index i, const State &s, Position, Time) override { return kappa(i) * s.q(i); }
    Value Sources(Index i, const State &, Position, Time) override { return source[i]; }

    void dSigmaFn_dq(Index i, VectorRef v, const State &, Position, Time) override { v[i] = kappa(i); }
    void dSigmaFn_du(Index, VectorRef, const State &, Position, Time) override {}
    void dSources_du(Index, VectorRef, const State &, Position, Time) override {}
    void dSources_dq(Index, VectorRef, const State &, Position, Time) override {}
    void dSources_dsigma(Index, VectorRef, const State &, Position, Time) override {}

    // Something to relax from: a smooth profile that is not the answer.
    Value InitialValue(Index i, Position x) const override { return 1.0 + 0.5 * i + std::sin(std::numbers::pi * x); }
    Value InitialDerivative(Index, Position x) const override
    {
        return std::numbers::pi * std::cos(std::numbers::pi * x);
    }

    Value LowerBoundary(Index i, Time t) const override { return cLower[i] + rate * t; }
    Value UpperBoundary(Index i, Time) const override { return cUpper[i]; }
    Value dLowerBoundary_dt(Index, Time) const override { return rate; }

    std::vector<double> cLower = {0.0, 0.0}, cUpper = {0.0, 0.0}, source = {0.0, 0.0};
    double rate = 0.0;
};

void configure(SystemSolver &sys, std::string const &stem, double tau = 1.0)
{
    sys.setTau(tau);
    sys.resetCoeffs();
    sys.setInputFile(stem);
    sys.setOutputCadence(10.0);
    sys.setNOutput(11);
    sys.setInitialTime(0.0);
    sys.setMinStepSize(1e-12);
    sys.setTolerances({1e-9}, 1e-8);
    sys.setSuppressAlgebraicError(true);
    sys.setWriteOutput(false);
    sys.setWriteDatFile(false);
}

void removeOutput(std::string const &stem)
{
    for (const char *ext : {".nc", ".restart.nc", ".dat"})
        std::filesystem::remove(stem + ext);
}

const std::vector<double> samplePoints{0.0, 0.125, 0.25, 0.5, 0.75, 0.875, 1.0};

// Relax to steady state (~100 diffusion times) and sample every variable.
Matrix relaxed(TransportSystem &problem, std::string const &stem, Index order = 3, Index nCells = 6)
{
    Grid grid(0.0, 1.0, nCells);
    SystemSolver sys(grid, order, &problem);
    configure(sys, stem);
    {
        CapturedOutput quiet;
        sys.initialize();
        sys.integrate(10.0);
        sys.destroySundials();
    }
    removeOutput(stem);

    const Index nv = problem.getNumVars();
    Matrix out(nv, static_cast<Eigen::Index>(samplePoints.size()));
    for (Index v = 0; v < nv; ++v)
        for (std::size_t i = 0; i < samplePoints.size(); ++i)
            out(v, static_cast<Eigen::Index>(i)) = sys.yJac.u(v)(samplePoints[i]);
    return out;
}

Vector line(double intercept, double slope)
{
    Vector out(static_cast<Eigen::Index>(samplePoints.size()));
    for (std::size_t i = 0; i < samplePoints.size(); ++i)
        out(static_cast<Eigen::Index>(i)) = intercept + slope * samplePoints[i];
    return out;
}

// One variable, sigma_hat = kappa q with a unit source, so the steady profile is
// a quadratic: something the two ends actually shape.
class SourcedDiffusion : public TransportSystem
{
public:
    SourcedDiffusion(BoundaryCondition lower, BoundaryCondition upper)
        : TransportSystem({.variables = {{"u", "the diffused quantity", "", lower, upper}}})
    {
    }

    Value SigmaFn(Index, const State &s, Position, Time) override { return 2.0 * s.q(0); }
    Value Sources(Index, const State &, Position, Time) override { return 1.0; }
    void dSigmaFn_dq(Index, VectorRef v, const State &, Position, Time) override { v[0] = 2.0; }
    void dSigmaFn_du(Index, VectorRef, const State &, Position, Time) override {}
    void dSources_du(Index, VectorRef, const State &, Position, Time) override {}
    void dSources_dq(Index, VectorRef, const State &, Position, Time) override {}
    void dSources_dsigma(Index, VectorRef, const State &, Position, Time) override {}

    Value InitialValue(Index, Position x) const override { return 1.0 + x * (1.0 - x); }
    Value InitialDerivative(Index, Position x) const override { return 1.0 - 2.0 * x; }

    Value LowerBoundary(Index, Time) const override { return 0.7; }
    Value UpperBoundary(Index, Time) const override { return 0.3; }
};

// w = log n, with sigma_hat = e^w w_x = n_x and no source, so the steady n is
// linear and w = log n is not a polynomial: the row is checked against a closed
// form at an order, not to round-off. The lower end is the flux condition
// n_x = g, which in w is the nonlinear flux row Phi = e^lambda q - g; the upper
// is Dirichlet, w = log n_R.
class LogVariableNeumann : public TransportSystem
{
public:
    LogVariableNeumann()
        : TransportSystem({.variables = {{"w", "log density", "", BoundaryCondition::fluxRow(),
                                          BoundaryKind::Dirichlet}}})
    {
    }

    static constexpr double g = 0.5, nR = 2.0;
    static double n(Position x) { return nR + g * (x - 1.0); }

    Value SigmaFn(Index, const State &s, Position, Time) override { return std::exp(s.u(0)) * s.q(0); }
    Value Sources(Index, const State &, Position, Time) override { return 0.0; }
    void dSigmaFn_du(Index, VectorRef v, const State &s, Position, Time) override
    {
        v[0] = std::exp(s.u(0)) * s.q(0);
    }
    void dSigmaFn_dq(Index, VectorRef v, const State &s, Position, Time) override { v[0] = std::exp(s.u(0)); }
    void dSources_du(Index, VectorRef, const State &, Position, Time) override {}
    void dSources_dq(Index, VectorRef, const State &, Position, Time) override {}
    void dSources_dsigma(Index, VectorRef, const State &, Position, Time) override {}

    void BoundaryRows(BoundarySide side, State const &face, Time, VectorRef out) override
    {
        BOOST_REQUIRE(side == BoundarySide::Lower);
        out[0] = std::exp(face.u(0)) * face.q(0) - g;
    }
    void dBoundaryRows(BoundarySide, State const &face, Time, BoundaryRowJacobian &out) override
    {
        out.lambda(0, 0) = std::exp(face.u(0)) * face.q(0);
        out.q(0, 0) = std::exp(face.u(0));
    }
    void dBoundaryRows_dt(BoundarySide, State const &, Time, VectorRef out) override { out[0] = 0.0; }

    // A start that is neither the answer nor far from positive n.
    Value InitialValue(Index, Position x) const override { return std::log(1.0 + x); }
    Value InitialDerivative(Index, Position x) const override { return 1.0 / (1.0 + x); }
    Value UpperBoundary(Index, Time) const override { return std::log(nR); }
};

// A nonlinear coupled trace row, the product lambda_0 lambda_1 = p, beside a
// flux row for the second variable: a fixed wall "pressure" with a prescribed
// gradient of one factor. Linear steady profiles again, so exact to round-off.
class PressureRow : public CoupledDiffusion
{
public:
    PressureRow()
        : CoupledDiffusion({BoundaryCondition::traceRow(), BoundaryCondition::fluxRow({0.0, 0.0}, {0.0, 1.0}, {0.0, 0.0})},
                           {BoundaryKind::Dirichlet, BoundaryKind::Dirichlet})
    {
        cLower = {0.0, 0.5}; // the flux row's datum, q_1 = 0.5
        cUpper = {1.0, 2.0};
    }

    static constexpr double p = 2.0;

    void BoundaryRows(BoundarySide, State const &face, Time, VectorRef out) override
    {
        out[0] = face.u(0) * face.u(1) - p;
    }
    void dBoundaryRows(BoundarySide, State const &face, Time, BoundaryRowJacobian &out) override
    {
        out.lambda(0, 0) = face.u(1);
        out.lambda(0, 1) = face.u(0);
    }
    void dBoundaryRows_dt(BoundarySide, State const &, Time, VectorRef out) override { out[0] = 0.0; }
};

// Build a solver, initialise it, and hand it back for a direct look at its
// residual and Jacobian.
struct Initialised
{
    Grid grid;
    SystemSolver sys;
    SUNContext ctx = nullptr;

    Initialised(TransportSystem &problem, std::string const &stem, Index order = 2, Index cells = 3)
        : grid(0.0, 1.0, cells), sys(grid, order, &problem)
    {
        configure(sys, stem);
        SUNContext_Create(SUN_COMM_NULL, &ctx);
        CapturedOutput quiet;
        sys.initialize();
    }
    ~Initialised()
    {
        {
            CapturedOutput quiet;
            sys.destroySundials();
        }
        SUNContext_Free(&ctx);
    }
};

// J dy = g over every row the finite-differenced J defines, and the rows it
// leaves undefined: one per Dirichlet end, exactly.
void checkJacobian(SystemSolver &sys, SUNContext ctx, std::size_t expectedUndefined)
{
    const Index n = N_VGetLength(sys.Y);
    const double t = 0.0, cj = 2.0;
    sys.setJacTime(t);
    sys.setAlpha(cj);
    sys.setJacEvalY(sys.Y, sys.dYdt);
    sys.updateBoundaryConditions(t);
    sys.updateMatricesForJacSolve();

    const Matrix J = fdjac::jacobian(sys, sys.Y, sys.dYdt, t, cj);
    const std::vector<Index> undefined = fdjac::undefinedRows(J);
    BOOST_TEST(undefined.size() == expectedUndefined);

    N_Vector g = N_VNew_Serial(n, ctx);
    N_Vector dy = N_VClone(g);
    double *ga = N_VGetArrayPointer(g);
    for (Index i = 0; i < n; ++i)
        ga[i] = 0.1 + 0.01 * static_cast<double>((i * 7) % 13);
    {
        CapturedOutput quiet;
        sys.solveJacEq(g, dy);
    }
    Vector dyv(n), gv(n);
    const double *dya = N_VGetArrayPointer(dy);
    for (Index i = 0; i < n; ++i)
    {
        dyv(i) = dya[i];
        gv(i) = ga[i];
    }
    BOOST_TEST(fdjac::relativeResidual(J, dyv, gv, undefined) < 1e-6);
    N_VDestroy(g);
    N_VDestroy(dy);
}

} // namespace

BOOST_AUTO_TEST_SUITE(general_boundary_tests)

// ------------------------------------------------------------- the spec ------

BOOST_AUTO_TEST_CASE(a_malformed_row_is_refused)
{
    using BC = BoundaryCondition;
    auto build = [](BC lower)
    { CoupledDiffusion problem({lower, BoundaryKind::Dirichlet}, {BoundaryKind::Dirichlet, BoundaryKind::Dirichlet}); };

    // One coefficient per variable.
    BOOST_CHECK_THROW(build(BC::traceRow({1.0})), std::invalid_argument);
    BOOST_CHECK_THROW(build(BC::fluxRow({0.0, 0.0}, {1.0}, {0.0, 0.0})), std::invalid_argument);
    // A trace row has to constrain something, and a flux row a derivative.
    BOOST_CHECK_THROW(build(BC::traceRow({0.0, 0.0})), std::invalid_argument);
    BOOST_CHECK_THROW(build(BC::fluxRow({1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0})), std::invalid_argument);
    // Coefficients belong to the general kinds only.
    BC mixed = BC::mixed(0.0, 1.0, 0.0);
    mixed.rowA = {1.0, 0.0};
    BOOST_CHECK_THROW(build(mixed), std::invalid_argument);

    BOOST_CHECK_NO_THROW(build(BC::traceRow({1.0, 2.0})));
    BOOST_CHECK_NO_THROW(build(BC::fluxRow({0.0, 0.0}, {0.0, 1.0}, {0.0, 0.0})));
    BOOST_CHECK_NO_THROW(build(BC::traceRow()));
}

BOOST_AUTO_TEST_CASE(an_end_that_leaves_a_trace_undetermined_is_refused)
{
    // lambda_1 = c beside a flux row for variable 1: nothing pins lambda_0 as
    // tau grows, and the face system [[0, 1], [0, 1]] is singular.
    CoupledDiffusion problem({BoundaryCondition::traceRow({0.0, 1.0}),
                              BoundaryCondition::fluxRow({0.0, 0.0}, {0.0, 1.0}, {0.0, 0.0})},
                             {BoundaryKind::Dirichlet, BoundaryKind::Dirichlet});
    Grid grid(0.0, 1.0, 3);
    SystemSolver sys(grid, 2, &problem);
    configure(sys, "general_singular");
    CapturedOutput quiet;
    BOOST_CHECK_THROW(sys.initialize(), std::invalid_argument);
    removeOutput("general_singular");
}

// ---------------------------------------------------------- closed forms ----

BOOST_AUTO_TEST_CASE(a_coupled_trace_row_reaches_its_closed_form)
{
    // Lower: lambda_0 + 2 lambda_1 = 3, and q_1 = 0.5 as a flux row for
    // variable 1. Upper: u = (1, 2), Dirichlet. So u_1 = 1.5 + 0.5 x, u_1(0) =
    // 1.5, u_0(0) = 3 - 3 = 0, and u_0 = x.
    CoupledDiffusion problem({BoundaryCondition::traceRow({1.0, 2.0}),
                              BoundaryCondition::fluxRow({0.0, 0.0}, {0.0, 1.0}, {0.0, 0.0})},
                             {BoundaryKind::Dirichlet, BoundaryKind::Dirichlet});
    problem.cLower = {3.0, 0.5};
    problem.cUpper = {1.0, 2.0};
    const Matrix u = relaxed(problem, "general_trace_closed");
    BOOST_TEST((u.row(0).transpose() - line(0.0, 1.0)).cwiseAbs().maxCoeff() < 1e-8);
    BOOST_TEST((u.row(1).transpose() - line(1.5, 0.5)).cwiseAbs().maxCoeff() < 1e-8);
}

BOOST_AUTO_TEST_CASE(a_coupled_flux_row_reaches_its_closed_form)
{
    // Lower: sigma_0 + sigma_1 = 0 on the stored flux, which is
    // kappa_0 q_0 + kappa_1 q_1 = 0, i.e. no net flux; and lambda_1 - lambda_0 =
    // 0.5. Upper: u = (1, 0). With u_i = a_i + s_i x: s_0 + 2 s_1 = 0,
    // a_1 - a_0 = 0.5, a_0 + s_0 = 1, a_1 + s_1 = 0, so s_1 = -0.5, s_0 = 1,
    // a_0 = 0, a_1 = 0.5.
    CoupledDiffusion problem({BoundaryCondition::fluxRow({0.0, 0.0}, {0.0, 0.0}, {1.0, 1.0}),
                              BoundaryCondition::traceRow({-1.0, 1.0})},
                             {BoundaryKind::Dirichlet, BoundaryKind::Dirichlet});
    problem.cLower = {0.0, 0.5};
    problem.cUpper = {1.0, 0.0};
    const Matrix u = relaxed(problem, "general_flux_closed");
    BOOST_TEST((u.row(0).transpose() - line(0.0, 1.0)).cwiseAbs().maxCoeff() < 1e-8);
    BOOST_TEST((u.row(1).transpose() - line(0.5, -0.5)).cwiseAbs().maxCoeff() < 1e-8);
}

BOOST_AUTO_TEST_CASE(a_general_upper_end_reaches_its_closed_form)
{
    // The mirror image, to catch the outward normal at the upper end: lower
    // Dirichlet u = (0, 1); upper q_0 + q_1 = 0.5 (a flux row on the gradients)
    // and lambda_0 = lambda_1. With u_0 = s_0 x, u_1 = 1 + s_1 x: s_0 + s_1 =
    // 0.5 and s_0 = 1 + s_1, so s_0 = 0.75, s_1 = -0.25.
    CoupledDiffusion problem({BoundaryKind::Dirichlet, BoundaryKind::Dirichlet},
                             {BoundaryCondition::fluxRow({0.0, 0.0}, {1.0, 1.0}, {0.0, 0.0}),
                              BoundaryCondition::traceRow({1.0, -1.0})});
    problem.cLower = {0.0, 1.0};
    problem.cUpper = {0.5, 0.0};
    const Matrix u = relaxed(problem, "general_upper_closed");
    BOOST_TEST((u.row(0).transpose() - line(0.0, 0.75)).cwiseAbs().maxCoeff() < 1e-8);
    BOOST_TEST((u.row(1).transpose() - line(1.0, -0.25)).cwiseAbs().maxCoeff() < 1e-8);
}

BOOST_AUTO_TEST_CASE(a_nonlinear_coupled_trace_row_reaches_its_closed_form)
{
    // lambda_0 lambda_1 = 2 and q_1 = 0.5 below, u = (1, 2) above: u_1 =
    // 1.5 + 0.5 x, u_0(0) = 2 / 1.5 = 4/3, u_0 = 4/3 - x/3.
    PressureRow problem;
    const Matrix u = relaxed(problem, "general_pressure_closed");
    BOOST_TEST((u.row(0).transpose() - line(4.0 / 3.0, -1.0 / 3.0)).cwiseAbs().maxCoeff() < 1e-8);
    BOOST_TEST((u.row(1).transpose() - line(1.5, 0.5)).cwiseAbs().maxCoeff() < 1e-8);
}

BOOST_AUTO_TEST_CASE(a_log_variable_flux_row_reaches_its_closed_form)
{
    LogVariableNeumann problem;
    const Matrix w = relaxed(problem, "general_log_closed", 4, 8);
    double worst = 0.0;
    for (std::size_t i = 0; i < samplePoints.size(); ++i)
        worst = std::max(worst, std::abs(w(0, static_cast<Eigen::Index>(i)) -
                                         std::log(LogVariableNeumann::n(samplePoints[i]))));
    BOOST_TEST_MESSAGE("max |w - log n| = " << worst);
    BOOST_TEST(worst < 1e-7);
}

// ---------------------------------------------------------- equivalences ----

BOOST_AUTO_TEST_CASE(a_diagonal_flux_row_is_mixed)
{
    // The same row through the static path and through the general one. The
    // arithmetic is not the same, so this is round-off, not bits.
    SourcedDiffusion mixed(BoundaryCondition::mixed(2.0, -1.0, 0.5), BoundaryCondition::mixed(1.0, 1.0, 0.0));
    SourcedDiffusion general(BoundaryCondition::fluxRow({2.0}, {-1.0}, {0.5}),
                             BoundaryCondition::fluxRow({1.0}, {1.0}, {0.0}));
    const Matrix a = relaxed(mixed, "general_vs_mixed_a");
    const Matrix b = relaxed(general, "general_vs_mixed_b");
    BOOST_TEST_MESSAGE("max |Mixed - FluxRow| = " << (a - b).cwiseAbs().maxCoeff());
    BOOST_TEST((a - b).cwiseAbs().maxCoeff() < 1e-9);
}

BOOST_AUTO_TEST_CASE(a_unit_trace_row_is_dirichlet)
{
    // lambda = g strongly, solved for, against the Dirichlet elimination.
    SourcedDiffusion dirichlet(BoundaryKind::Dirichlet, BoundaryKind::Dirichlet);
    SourcedDiffusion general(BoundaryCondition::traceRow({1.0}), BoundaryCondition::traceRow({1.0}));
    const Matrix a = relaxed(dirichlet, "general_vs_dirichlet_a");
    const Matrix b = relaxed(general, "general_vs_dirichlet_b");
    BOOST_TEST_MESSAGE("max |Dirichlet - TraceRow| = " << (a - b).cwiseAbs().maxCoeff());
    BOOST_TEST((a - b).cwiseAbs().maxCoeff() < 1e-7);
}

// --------------------------------------------------------------- Jacobian ---

BOOST_AUTO_TEST_CASE(general_rows_appear_in_the_finite_differenced_jacobian)
{
    {
        // Linear coupled rows below, Dirichlet above: two undefined rows.
        CoupledDiffusion problem({BoundaryCondition::traceRow({1.0, 2.0}),
                                  BoundaryCondition::fluxRow({0.3, 0.0}, {0.0, 1.0}, {0.2, 0.0})},
                                 {BoundaryKind::Dirichlet, BoundaryKind::Dirichlet});
        problem.cLower = {3.0, 0.5};
        problem.cUpper = {1.0, 2.0};
        Initialised run(problem, "general_fdjac_linear");
        checkJacobian(run.sys, run.ctx, 2);
    }
    {
        // A nonlinear trace row from the hook.
        PressureRow problem;
        Initialised run(problem, "general_fdjac_pressure");
        checkJacobian(run.sys, run.ctx, 2);
    }
    {
        // A nonlinear flux row from the hook, under a Constant tau, built twice:
        // the second build must not accumulate the first one's row derivative.
        LogVariableNeumann problem;
        Initialised run(problem, "general_fdjac_log");
        checkJacobian(run.sys, run.ctx, 1);
        checkJacobian(run.sys, run.ctx, 1);
    }
    for (auto stem : {"general_fdjac_linear", "general_fdjac_pressure", "general_fdjac_log"})
        removeOutput(stem);
}

// ------------------------------------------------------------------ dF/dt ---

BOOST_AUTO_TEST_CASE(the_explicit_time_derivative_includes_the_rows)
{
    // Moving data on both a trace row and a flux row, against a central
    // difference of the residual in t.
    CoupledDiffusion problem({BoundaryCondition::traceRow({1.0, 2.0}),
                              BoundaryCondition::fluxRow({0.3, 0.0}, {0.0, 1.0}, {0.2, 0.0})},
                             {BoundaryKind::Dirichlet, BoundaryKind::Dirichlet});
    problem.cLower = {3.0, 0.5};
    problem.cUpper = {1.0, 2.0};
    problem.rate = 0.7;
    Initialised run(problem, "general_dfdt");
    SystemSolver &sys = run.sys;

    const double t = 0.37, eps = 1e-5;
    N_Vector Fp = N_VClone(sys.Y), Fm = N_VClone(sys.Y), dFdt = N_VClone(sys.Y);
    sys.residual(t + eps, sys.Y, sys.dYdt, Fp);
    sys.residual(t - eps, sys.Y, sys.dYdt, Fm);
    N_VConst(0.0, dFdt);
    DGSoln Yh(sys.nVars, run.grid, 2, N_VGetArrayPointer(sys.Y));
    DGSoln dYh(sys.nVars, run.grid, 2, N_VGetArrayPointer(sys.dYdt));
    DGSoln out(sys.nVars, run.grid, 2, N_VGetArrayPointer(dFdt));
    sys.explicitTimeDerivative(Yh, dYh, t, out);

    double const *p = N_VGetArrayPointer(Fp), *m = N_VGetArrayPointer(Fm), *a = N_VGetArrayPointer(dFdt);
    double worst = 0.0, scale = 0.0;
    for (sunindextype i = 0; i < N_VGetLength(Fp); ++i)
    {
        const double fd = (p[i] - m[i]) / (2.0 * eps);
        worst = std::max(worst, std::abs(a[i] - fd));
        scale = std::max(scale, std::abs(fd));
    }
    BOOST_TEST_MESSAGE("|dF/dt - central difference| = " << worst << " against |dF/dt| = " << scale);
    BOOST_TEST(scale > 0.1);
    BOOST_TEST(worst < 1e-8 * scale);

    for (N_Vector v : {Fp, Fm, dFdt})
        N_VDestroy(v);
    removeOutput("general_dfdt");
}

// ------------------------------------------------------- evaluation plan ----

BOOST_AUTO_TEST_CASE(the_plan_lists_the_hook_rows_and_only_those)
{
    {
        LogVariableNeumann problem;
        Grid grid(0.0, 1.0, 4);
        SystemSolver sys(grid, 2, &problem);
        sys.setTau(1.0);
        const EvaluationPlan plan = sys.evaluationPlan();
        auto sites = plan.sitesOf(EvaluationKind::BoundaryRows);
        BOOST_TEST(sites.size() == 3u);
        for (auto const &s : sites)
        {
            BOOST_TEST(!s.isBatched());
            BOOST_TEST(s.points == std::vector<Position>{0.0});
        }
    }
    {
        // Linear rows ask the case for their datum only.
        CoupledDiffusion problem({BoundaryCondition::traceRow({1.0, 2.0}),
                                  BoundaryCondition::fluxRow({0.0, 0.0}, {0.0, 1.0}, {0.0, 0.0})},
                                 {BoundaryKind::Dirichlet, BoundaryKind::Dirichlet});
        Grid grid(0.0, 1.0, 4);
        SystemSolver sys(grid, 2, &problem);
        sys.setTau(1.0);
        BOOST_TEST(sys.evaluationPlan().sitesOf(EvaluationKind::BoundaryRows).empty());
    }
}

// ------------------------------------------------------------- refusals -----

BOOST_AUTO_TEST_CASE(a_hook_row_with_no_override_says_so)
{
    SourcedDiffusion problem(BoundaryCondition::fluxRow(), BoundaryKind::Dirichlet);
    Grid grid(0.0, 1.0, 3);
    SystemSolver sys(grid, 2, &problem);
    configure(sys, "general_no_hook");
    CapturedOutput quiet;
    try
    {
        sys.initialize();
        BOOST_FAIL("initialize() accepted a hook row with no hook");
    }
    catch (std::runtime_error const &e)
    {
        BOOST_TEST(std::string(e.what()).find("BoundaryRows") != std::string::npos);
    }
    removeOutput("general_no_hook");
}


// ----------------------------------------------------- the adjoint ------
//
// Step 3 of BOUNDARY-CONDITIONS-PLAN.md. The adjoint operator is the forward
// Jacobian's transpose, block for block, so a general end's rows belong in both
// or in neither: missing from the adjoint they give a silently wrong gradient
// beside a correct G. These check the transpose itself, which localises a
// failure to the operator rather than to anything downstream of it.

namespace
{

/// G = Int u_0 dx, with one parameter nothing depends on: enough to drive the
/// adjoint machinery, since these tests check the operator, not a gradient.
class GeneralBoundaryAdjoint : public AdjointProblem
{
public:
    GeneralBoundaryAdjoint()
    {
        ng = 1;
        np = 1;
        np_boundary = 0;
    }

    Value dGFndp(Index, Index, DGSoln &) const override { return 0.0; }
    Value gFn(Index, const State &s, Position) const override { return s.u(0); }
    void dgFn_du(Index, VectorRef v, const State &, Position) override { v[0] = 1.0; }
    void dgFn_dq(Index, VectorRef v, const State &, Position) override { v.setZero(); }
    void dgFn_dsigma(Index, VectorRef v, const State &, Position) override { v.setZero(); }
    void dgFn_dphi(Index, VectorRef v, const State &, Position) override { v.setZero(); }
    void dSigmaFn_dp(Index, Index, Value &out, const State &, Position) override { out = 0.0; }
    void dSources_dp(Index, Index, Value &out, const State &, Position) override { out = 0.0; }
};

/// A solver initialised and carrying an assembled adjoint operator, at alpha =
/// 0: the adjoint is the *steady* Jacobian's transpose.
struct AdjointInitialised
{
    Grid grid;
    SystemSolver sys;
    GeneralBoundaryAdjoint adjoint;
    N_Vector Y = nullptr, dYdt = nullptr;

    AdjointInitialised(TransportSystem &problem, Index order = 2, Index cells = 4)
        : grid(0.0, 1.0, cells), sys(grid, order, &problem)
    {
        sys.setTau(0.75);
        sys.setInitialTime(0.0);
        sys.setAdjointProblem(&adjoint);
        sys.resetCoeffs();
        sys.initialiseMatrices();

        Y = N_VNew_Serial(sys.getSolution().getDoF(), sys.ctx);
        dYdt = N_VClone(Y);
        N_VConst(0.0, Y);
        N_VConst(0.0, dYdt);
        sys.setInitialConditions(Y, dYdt);

        sys.setJacTime(0.0);
        sys.setAlpha(0.0);
        sys.setJacEvalY(Y, dYdt);
        sys.updateBoundaryConditions(0.0);
        CapturedOutput quiet;
        sys.initializeMatricesForAdjointSolve();
    }
    ~AdjointInitialised()
    {
        for (N_Vector v : {Y, dYdt})
            if (v)
                N_VDestroy(v);
    }
};

/// ||J^T z - g|| / ||g||: the adjoint solve must invert the transpose of the
/// finite-differenced residual, for a right-hand side not shaped like any
/// particular objective's.
// `dropBoundaryRows` is the negative control: the adjoint operator is assembled
// and then its general-end rows are zeroed, which is exactly the state the
// adjoint was in before Part A -- a correct forward solve beside an operator
// missing a block. G is untouched (it is a forward quantity), so nothing about
// the answer looks wrong; only J^T z = g fails.
double adjointTransposeResidual(AdjointInitialised &h, int trial, bool dropBoundaryRows = false)
{
    SystemSolver &sys = h.sys;
    const Index nCells = static_cast<Index>(sys.nCells);
    const Index localDOF = static_cast<Index>(sys.localDOF);

    const Matrix J = fdjac::jacobian(sys, h.Y, h.dYdt, 0.0, 0.0);
    const std::vector<Index> dead = fdjac::undefinedRows(J);

    Vector g = Vector::Zero(J.rows());
    for (Index i = 0; i < nCells; ++i)
    {
        Vector cell(localDOF);
        for (Index j = 0; j < localDOF; ++j)
            cell(j) = std::sin(0.4 + (trial + 1) * 0.9 * static_cast<double>(i * localDOF + j));
        sys.G_y[i] = cell;
        g.segment(i * localDOF, localDOF) = cell;
    }

    if (dropBoundaryRows)
    {
        // Restore the *static* trace blocks for the boundary cell: Csigma, Cq,
        // G and H_cellwise, with no general-row derivative added. That is the
        // operator the adjoint had before Part A, and it is not zero -- the
        // static blocks still carry the rows' tau terms, which is exactly why
        // this failure is quiet. Zeroing the rows instead would empty a trace
        // row and make the factorisation report a singular matrix, a louder
        // failure than the real one.
        for (BoundarySide side : {BoundarySide::Lower, BoundarySide::Upper})
        {
            if (!sys.problem->hasGeneralBoundary(side))
                continue;
            const auto f = sys.boundaryFace(side);
            const Index c = f.cell;
            const Index nv = static_cast<Index>(sys.nVars);
            const Index kp = static_cast<Index>(sys.k) + 1;
            Matrix CG = Matrix::Zero(2 * nv, localDOF);
            CG.block(0, 0, 2 * nv, nv * kp) = sys.Csigma_cellwise[c];
            CG.block(0, nv * kp, 2 * nv, nv * kp) = sys.Cq_cellwise[c];
            CG.block(0, 2 * nv * kp, 2 * nv, nv * kp) = sys.G_cellwise[c];
            sys.adjoint_CGBlocks[c] = CG.transpose();
            sys.adjoint_H_cellwise[c] = sys.H_cellwise[c];
        }
        CapturedOutput quiet;
        sys.factoriseAdjointTrace();
    }

    {
        CapturedOutput quiet;
        sys.solveAdjointState();
    }

    const Index nLambda = sys.adjoint_lambdas.size();
    Vector z(nCells * localDOF + nLambda);
    for (Index i = 0; i < nCells; ++i)
        z.segment(i * localDOF, localDOF) = sys.adjoint_squ[i];
    z.segment(nCells * localDOF, nLambda) = sys.adjoint_lambdas;

    return fdjac::relativeResidual(Matrix(J.transpose()), z, g, dead);
}

} // namespace

BOOST_AUTO_TEST_CASE(the_adjoint_operator_carries_a_linear_general_ends_rows)
{
    // A coupled flux row and a coupled trace row at the lower end. The static
    // trace blocks hold only their tau terms, so an adjoint built from those
    // alone is wrong by exactly the rows' derivatives.
    CoupledDiffusion problem(
        {BoundaryCondition::traceRow({1.0, -1.0}), BoundaryCondition::fluxRow({0.5, 0.0}, {1.0, 0.25}, {0.0, 0.0})},
        {BoundaryKind::Dirichlet, BoundaryKind::Dirichlet});
    problem.cLower = {0.0, 0.3};
    problem.cUpper = {1.0, 2.0};

    for (int trial = 0; trial < 2; ++trial)
    {
        AdjointInitialised h(problem);
        const double r = adjointTransposeResidual(h, trial);
        BOOST_TEST_MESSAGE("linear general end, trial " << trial << ": ||J^T z - g||/||g|| = " << r);
        BOOST_TEST(r < 1e-7);
    }
}

BOOST_AUTO_TEST_CASE(the_adjoint_operator_carries_a_hook_rows_derivative)
{
    // The nonlinear row u_0 u_1 = p, whose derivative depends on the state: the
    // one case a static block cannot hold at all.
    PressureRow problem;

    for (int trial = 0; trial < 2; ++trial)
    {
        AdjointInitialised h(problem);
        const double r = adjointTransposeResidual(h, trial);
        BOOST_TEST_MESSAGE("hook row, trial " << trial << ": ||J^T z - g||/||g|| = " << r);
        BOOST_TEST(r < 1e-7);
    }
}

BOOST_AUTO_TEST_CASE(an_adjoint_without_the_boundary_rows_is_quietly_wrong)
{
    // The negative control, and the failure the "both or neither" rule exists
    // to stop. The damaged operator is the one the adjoint had before Part A:
    // the static trace blocks, which carry the rows' tau terms but not their
    // derivatives. Only the adjoint's copies are touched, and only after
    // assembly, so the forward Jacobian and the residual -- and hence G and
    // the solution -- are bit for bit what they were.
    //
    // "Quietly" means nothing is raised, not that the error is small. The
    // solve returns, so a caller gets a gradient beside an exact G and no
    // indication of trouble; the gradient is simply meaningless. Zeroing the
    // rows outright instead leaves a trace row empty and the factorisation
    // reports a singular matrix -- the same defect, loud, and reached only
    // because zeroing is a harsher edit than the real omission.
    CoupledDiffusion problem(
        {BoundaryCondition::traceRow({1.0, -1.0}), BoundaryCondition::fluxRow({0.5, 0.0}, {1.0, 0.25}, {0.0, 0.0})},
        {BoundaryKind::Dirichlet, BoundaryKind::Dirichlet});
    problem.cLower = {0.0, 0.3};
    problem.cUpper = {1.0, 2.0};

    AdjointInitialised intact(problem);
    const double good = adjointTransposeResidual(intact, 0, false);

    AdjointInitialised damaged(problem);
    const double bad = adjointTransposeResidual(damaged, 0, true);

    BOOST_TEST_MESSAGE("||J^T z - g||/||g||: rows carried " << good << ", rows dropped " << bad);
    BOOST_TEST(good < 1e-7);
    // Not a rounding difference and not a bounded one either: the residual
    // here is ~1e15, so without the rows the trace matrix is singular to
    // working precision and z is garbage rather than subtly wrong. The
    // threshold is loose on purpose -- the assertion worth making is "nothing
    // like the right answer", and pinning a number that large would be
    // pinning the conditioning of this particular fixture.
    BOOST_TEST(bad > 1e-3);
}

BOOST_AUTO_TEST_SUITE_END()

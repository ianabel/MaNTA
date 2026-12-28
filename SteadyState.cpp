// Pseudo-transient continuation to a steady state.
//
// The solver's original route to a steady state is to integrate until an
// output time passes the steady test (timeMarchIsSteady, below), and IDA sizes
// every step from a local error estimate on a transient nobody wants. Measured on the three benchmarks under
// python-examples/, that costs 113-375 evaluations of the physics per point,
// where the schemes in refs/ reach the same state in 10-15.
//
// Pseudo-transient continuation (Kelley & Keyes) keeps a backward-Euler mass
// term purely as a damping device and sizes dt from the *residual* rather than
// from an error estimate:
//
//     F(u; dt) = residual( u, dYdt = id * (u - u_prev)/dt ) = 0
//     dt <- dt * ||F_prev|| / ||F_now||                      (SER)
//
// As dt grows the damping vanishes and the iteration becomes Newton's method on
// the steady problem. dt = infinity from the outset is exactly that, which is
// why SteadyMode::Newton needs no separate code here.
//
// Two pieces of the existing solver make this cheap. setAlpha already scales the
// mass term in the u row -- IDA's cj for the forward solve, and 0 where dF/dy
// alone is wanted -- so alpha = 1/dt and alpha = 0 are both already supported
// and exercised. And SunLinSolWrapper is solver-agnostic: its Setup is
// a no-op and its Solve calls solveJacEq, so KINSOL drives the same static
// condensation IDA does.
//
// Why KIN_NONE and not KIN_LINESEARCH: in the Kelley-Keyes formulation the 1/dt
// term *is* the globalisation, so a line search on top is redundant, and dt is
// then the only step control -- which is what makes the SER schedule below mean
// anything.
//
// This was very nearly justified on a different and false ground. docs/dev/solver.md
// describes the Dirichlet constraints as "imposed inside the linear solve",
// which would make ||F|| blind to a Dirichlet violation and rule out any merit
// function built on it. The code says otherwise: the block in solveHDGJac that
// would force del_y.lambda to (boundary value - current lambda) is commented
// out, above the words "We really should do something here", and the boundary
// data reaches the residual instead -- Dirichlet through RF_cellwise into the
// q and u rows, Neumann through L_global into the lambda row. So ||F|| does
// see the boundary conditions, and KIN_LINESEARCH is a legitimate thing to try
// later. It is simply not needed here.

#include <kinsol/kinsol.h>
#include <kinsol/kinsol_ls.h>   /* KINGetNumJacEvals */
#include <nvector/nvector_serial.h>
#include <sunnonlinsol/sunnonlinsol_newton.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <print>
#include <string_view>

#include "ErrorChecker.hpp"
#include "Logging.hpp"
#include "SunLinSolWrapper.hpp"
#include "SunMatrixWrapper.hpp"
#include "SystemSolver.hpp"

namespace
{
    // KINSOL solves F(u) = 0 and knows nothing about dt; the damping term and
    // the matching alpha are set by the outer loop before each KINSol call.
    int SteadyResidual(N_Vector u, N_Vector fval, void *user_data)
    {
        return reinterpret_cast<SystemSolver *>(user_data)->steadyResidual(u, fval);
    }

    int SteadyJacSetup(N_Vector u, N_Vector /* fu */, SUNMatrix /* J */,
                       void *user_data, N_Vector /* tmp1 */, N_Vector /* tmp2 */)
    {
        auto *solver = reinterpret_cast<SystemSolver *>(user_data);
        try
        {
            solver->steadyJacSetup(u);
        }
        catch (NonFiniteJacobian const &e)
        {
            // KINSOL ends the call with KIN_LSETUP_FAIL, which the loop takes
            // as a rejected step when this flag says why.
            solver->noteNonFiniteJacobian(e.what());
            return 1;
        }
        return 0;
    }

    // SUNNonlinSol's callbacks for a NewtonStep solve. `mem` is what
    // SUNNonlinSolSolve is handed, which is the solver.
    int NlsSys(N_Vector ycor, N_Vector F, void *mem)
    {
        return static_cast<SystemSolver *>(mem)->nlsSys(ycor, F);
    }

    int NlsLSetup(sunbooleantype /* jbad */, sunbooleantype *jcur, void *mem)
    {
        // Every setup builds at the current iterate, so the Jacobian is always
        // current afterwards -- which is also what stops SUNNonlinSol retrying a
        // failed solve with a "fresh" Jacobian it already has.
        *jcur = SUNTRUE;
        return static_cast<SystemSolver *>(mem)->nlsLSetup();
    }

    int NlsLSolve(N_Vector b, void *mem)
    {
        return static_cast<SystemSolver *>(mem)->nlsLSolve(b);
    }

    int NlsConvTest(SUNNonlinearSolver NLS, N_Vector /* ycor */, N_Vector del,
                    sunrealtype tol, N_Vector ewt, void *data)
    {
        return static_cast<SystemSolver *>(data)->nlsConvTest(NLS, del, tol, ewt);
    }

    // IDA's constants (ida_nls.c, ida.c), so that the steady test is IDA's
    // corrector test and not a lookalike.
    constexpr double NLS_SS_FIRST = 20.0; // ss on the first iteration after a setup
    constexpr double NLS_RATEMAX = 0.9;   // a slower contraction is a convergence failure
    // IDA's RATEMAX suits a corrector started from a good predictor, and
    // applies here only to an undamped probe from a damped continuation, which
    // should fail fast. A damped step is a single iteration and is never
    // tested. An undamped solve that is the run itself -- Newton mode, or the
    // fallback after a rejection -- may need several iterations to reach
    // Newton's quadratic basin from far off, with corrections that grow on the
    // way, so it has no divergence test, as under KINSOL: NewtonMaxIterations
    // is its cap, and only a non-finite correction fails it at once.
    constexpr double NLS_PASS_OUTRIGHT = 1.0e-8; // 0.0001 * toldel, toldel = 0.0001 * epsNewt

    // Returned by nlsSys to end SUNNonlinSolSolve at the state it has just
    // evaluated. Negative, so SUNNonlinSol returns it at once rather than
    // retrying, and none of SUNDIALS' own codes.
    constexpr int NLS_FLUX_STOP = -98765;

    // An undamped solve is attempted from a damped step only once that step's
    // first correction is within one tolerance unit -- the state has stopped
    // moving at this dt -- and, after an attempt fails, only once dt has grown
    // by UNDAMPED_ATTEMPT_BACKOFF since. A failed attempt costs two residuals
    // and two builds (the rate test stops a diverging Newton at its second
    // correction), so the backoff bounds what probing costs while dt climbs.
    // Where PseudoTransientMaxStep stops dt short of that, the wait is on the
    // correction instead: the next attempt comes once the damped step's first
    // correction is within one tolerance unit, and after each further failure
    // within a sixteenth of the last such bound. A wait on dt alone would never
    // end, and with it the solve, since only an undamped solve can pass the test.
    constexpr double UNDAMPED_ATTEMPT_CORRECTION = 1.0;

    // A single Newton iteration per damped step cycles where the flux has a
    // kink the damping cannot reach: the kink is in sigma_hat(q), and sigma and
    // q are algebraic, so no dt makes the step small there. The signature is a
    // correction that reverses the last one -- the state bouncing between two
    // points -- and the response is to halve the step, which for a bounce
    // either side of a square-root kink lands near the root. Measured on the
    // two-temperature problem 0.0054 above its threshold: without it,
    // residuals alternated 0.34 and 1.76 for 200 steps at every dt from 3.7e5
    // down to 1. The cosine is in the error weights.
    constexpr double REVERSAL_COSINE = -0.5;
    constexpr double UNDAMPED_ATTEMPT_BACKOFF = 16.0;

} // namespace

// Masked only when SuppressAlgebraicError was set, never by the default a field
// brings. This is a Newton test, and masking it stops the iteration on u's
// correction alone; IDASetSuppressAlg leaves IDA's Newton test whole and masks
// only the truncation-error test, which is why the field default can apply
// there and not here. Measured: a tier-0 theta pinch -- Newton linear, no
// coupling in its Jacobian -- solved to steady state under Newton lands 3.2e-8
// from the coupled answer with the test masked, against 3.6e-10 unmasked.
double SystemSolver::errorWeightedNorm(N_Vector v, N_Vector ewt) const
{
    return suppressAlgebraicError.value_or(false) ? N_VWrmsNormMask(v, ewt, id) : N_VWrmsNorm(v, ewt);
}

void SystemSolver::allocateNewtonStepScratch()
{
    if (steadyNLS != nullptr)
        return;

    nlsYcor = N_VClone(Y);
    nlsU = N_VClone(Y);
    nlsEwt = N_VClone(Y);
    nlsTmp = N_VClone(Y);
    nlsDprev = N_VClone(Y);
    nsLastGood = N_VClone(Y);
    if (nlsYcor == nullptr || nlsU == nullptr || nlsEwt == nullptr || nlsTmp == nullptr ||
        nlsDprev == nullptr || nsLastGood == nullptr)
        throw std::runtime_error("N_VClone failed in solveSteadyState");

    steadyNLS = SUNNonlinSol_Newton(Y, ctx);
    if (steadyNLS == nullptr)
        throw std::runtime_error("SUNNonlinSol_Newton failed");

    if (SUNNonlinSolSetSysFn(steadyNLS, NlsSys) != SUN_SUCCESS ||
        SUNNonlinSolSetLSetupFn(steadyNLS, NlsLSetup) != SUN_SUCCESS ||
        SUNNonlinSolSetLSolveFn(steadyNLS, NlsLSolve) != SUN_SUCCESS ||
        SUNNonlinSolSetConvTestFn(steadyNLS, NlsConvTest, this) != SUN_SUCCESS)
        throw std::runtime_error("Configuring SUNNonlinSol_Newton failed");
}

int SystemSolver::nlsSys(N_Vector ycor, N_Vector F)
{
    const bool atStart = nlsAtStart;
    nlsAtStart = false;
    N_VLinearSum(1.0, uPrev, 1.0, ycor, nlsU);
    try
    {
        const int retval = steadyResidual(nlsU, F);
        if (atStart && retval == 0)
            nlsStartNorm = N_VWL2Norm(F, resScale);
        if (retval == 0 && steadyTest == SteadyTest::FluxBalance)
        {
            // The iterate Sys has just evaluated is the state judged, and the
            // one returned: the solve ends here, before correcting it again.
            nlsFluxVerdict = judgeFluxBalance(atStart);
            if (nlsFluxVerdict != FluxVerdict::Continue)
                return NLS_FLUX_STOP;
        }
        return retval;
    }
    catch (...)
    {
        // At ycor = 0 the state is one a previous step accepted, so a case
        // throwing there is not a step to damp away; anywhere else it is the
        // ordinary sign of a step that left the case's domain, and a
        // recoverable failure is the answer, as static_residual gives IDA. The
        // loop may still undo the accepted step that led here (nsLastGood).
        if (atStart)
        {
            nlsException = std::current_exception();
            nlsStartThrew = true;
            return -1;
        }
        return 1;
    }
}

int SystemSolver::nlsLSetup()
{
    try
    {
        steadyJacSetup(nlsU);
    }
    catch (NonFiniteJacobian const &e)
    {
        // Recoverable: SUNNonlinSolSolve returns it, the step has no correction,
        // and the loop undoes the step that led here (see nsLastGood).
        noteNonFiniteJacobian(e.what());
        return 1;
    }
    catch (...)
    {
        nlsException = std::current_exception();
        return -1;
    }
    nlsSolvesSinceBuild = 0;
    nlsSS = NLS_SS_FIRST;
    return 0;
}

void SystemSolver::noteNonFiniteJacobian(std::string_view what)
{
    nonFiniteJacobian = true;
    logmsg<LOG_LEVEL::WARNING>("{}", what);
}

int SystemSolver::nlsLSolve(N_Vector b)
{
    try
    {
        // Jacobian reuse within the solve. SUNNonlinSol only sets up at the
        // start (and on a retry), so a fresher Jacobian -- every iteration
        // under the default NewtonJacobianReuse = 1, full Newton -- is built
        // here, at the iterate Sys has just evaluated.
        if (nlsSolvesSinceBuild >= newtonJacReuse)
        {
            steadyJacSetup(nlsU);
            nlsSolvesSinceBuild = 0;
        }
        solveJacEq(b, nlsTmp);
    }
    catch (NonFiniteJacobian const &e)
    {
        noteNonFiniteJacobian(e.what());
        return 1;
    }
    catch (std::exception &e)
    {
        std::println("Caught exception in the linear solve : {} ; Retrying. ", e.what());
        return 1;
    }
    guardNewtonCorrection();
    N_VScale(1.0, nlsTmp, b);
    ++nlsSolvesSinceBuild;
    return 0;
}

// The two guards on a NewtonStep correction, in nlsTmp, taken from the iterate
// Sys last evaluated, nlsU: maxNewtonStep clips components, then the
// fraction-to-the-boundary rule scales what is left as a whole, which keeps
// the direction. Either way the correction is no longer the Newton step, so
// nlsConvTest is told, with the norm the step had before. Nothing runs, and
// nothing is computed, for a case with neither a step limit nor an active
// bound rule.
void SystemSolver::guardNewtonCorrection()
{
    nlsStepModified = false;
    const bool rule = boundStepRuleActive();
    if (newtonStepLimit.empty() && !rule)
        return;

    const double full = errorWeightedNorm(nlsTmp, nlsEwt);
    const long clipped = limitNewtonCorrection(nlsTmp);
    double lambda = 1.0;
    if (rule)
    {
        const DGSoln U(nVars, grid, k, N_VGetArrayPointer(nlsU), nScalars, nAux, nField);
        const DGSoln D(nVars, grid, k, N_VGetArrayPointer(nlsTmp), nScalars, nAux, nField);
        lambda = boundStepFactor(U, D);
        if (lambda < 1.0)
        {
            N_VScale(lambda, nlsTmp, nlsTmp);
            ++nShortenedSteps;
            nlsMinStepFactor = std::min(nlsMinStepFactor, lambda);
        }
    }
    if (clipped > 0 || lambda < 1.0)
    {
        nlsStepModified = true;
        nlsFullNorm = full;
    }
}

// idaNlsConvTest (ida_nls.c), with MaNTA's masked norm, IDA's RATEMAX only where
// it suits (see NLS_RATEMAX), and a rate estimate guarded for long iterations.
int SystemSolver::nlsConvTest(SUNNonlinearSolver NLS, N_Vector del, double tol, N_Vector ewt)
{
    const double delnrm = errorWeightedNorm(del, ewt);
    nlsLastNorm = delnrm;

    int m = 0;
    if (SUNNonlinSolGetCurIter(NLS, &m) != SUN_SUCCESS)
        return -1;

    // A damped step takes its one iteration whatever it measures; only a
    // correction that is not a number fails it. Its first correction is the
    // loop's gauge of how far the state still wants to move, so a guarded one
    // reports the norm it had before the guard.
    if (nlsSingleIteration)
    {
        nlsFirstNorm = nlsStepModified ? nlsFullNorm : delnrm;
        nlsLastTest = std::numeric_limits<double>::quiet_NaN();
        return std::isfinite(delnrm) ? SUN_SUCCESS : SUN_NLS_CONV_RECVR;
    }

    // A correction that maxNewtonStep clipped or the bound rule scaled is
    // shorter than the Newton step by a factor the guard chose, so it is no
    // measure of the distance left: near a bound it can be arbitrarily small
    // with the iterate nowhere near converged. The iteration continues, and
    // the rate is measured afresh from the next whole correction, since a
    // ratio of norms across the guard measures the guard. KINSOL makes the
    // same judgement after its own constraints shorten a step: a tiny step is
    // "stuck", not converged (kinsol.c, STEP_TOO_SMALL).
    if (nlsStepModified)
    {
        if (m == 0)
            nlsFirstNorm = nlsFullNorm;
        nlsRateValid = false;
        nlsObjectiveTest = nlsObjectivePrevTest = std::numeric_limits<double>::quiet_NaN();
        nlsLastTest = std::numeric_limits<double>::infinity();
        return SUN_NLS_CONTINUE;
    }

    // The correction is at round-off in the error weights: the iteration has
    // nothing left to do, whichever test is being made.
    const bool stoppedMoving = delnrm <= NLS_PASS_OUTRIGHT * tol;

    if (objectiveTestActive())
    {
        // A C callback: anything the objective's dg throws is carried out to
        // steadyNewtonSolve and rethrown there, as nlsSys does.
        try
        {
            estimateObjectiveError(del);
        }
        catch (...)
        {
            nlsException = std::current_exception();
            return -1;
        }
    }

    if (m == 0 || !nlsRateValid)
    {
        // The rate's baseline: the first correction, or the first whole one
        // after a guarded one, which is then tested as IDA tests a first
        // iteration, with ss at NLS_SS_FIRST.
        if (m > 0)
            nlsSS = NLS_SS_FIRST;
        else
            nlsFirstNorm = delnrm;
        nlsOldNorm = delnrm;
        nlsPrevNorm = delnrm;
        nlsRateBase = m;
        nlsRateValid = true;
        if (stoppedMoving)
        {
            nlsLastTest = nlsSS * delnrm;
            return objectiveTestActive() ? objectiveVerdict(true, true) : SUN_SUCCESS;
        }
        // No rate yet, so nothing says Newton has reached its own regime. The
        // estimate is trusted on a first correction already within one unit
        // of the error weights -- the gauge the continuation uses for a state
        // that has stopped moving -- and otherwise only once the corrections
        // are seen to contract.
        if (objectiveTestActive())
        {
            nlsLastTest = nlsSS * delnrm;
            return objectiveVerdict(delnrm <= UNDAMPED_ATTEMPT_CORRECTION, false);
        }
    }
    else
    {
        // IDA's rate is the geometric mean contraction since the first
        // correction, which is the right estimate over IDA's four iterations
        // at most. Over the twenty a continuation step may take, a fast first
        // drop followed by a slow linear tail -- an approximate Jacobian's
        // signature -- makes the mean underestimate the rate the iteration
        // has *now*, and the test then stops early. So the rate is the larger
        // of IDA's and the last ratio, CVODE's estimate. Measured on the T3D
        // ReLU benchmark at rtol = atol = 1e-2: p_H's error at the stop fell
        // from 10% to 4.5% with exact derivatives, p_e's from 6.5% to 3.3%
        // with T3D's finite-differenced ones, for at most 4 more box calls.
        // Where IDA's estimate is accurate the two agree.
        const double meanRate = std::pow(delnrm / nlsOldNorm, 1.0 / (m - nlsRateBase));
        const double rate = std::max(meanRate, delnrm / nlsPrevNorm);
        nlsPrevNorm = delnrm;
        // RATEMAX is IDA's test, on IDA's rate.
        const bool diverging = nlsStrictDivergence ? meanRate > NLS_RATEMAX : !std::isfinite(delnrm);
        if (diverging)
        {
            nlsLastTest = std::numeric_limits<double>::infinity();
            return SUN_NLS_CONV_RECVR;
        }
        // Not yet contracting overall: no estimate of the distance left, so no
        // claim of convergence either.
        if (rate >= 1.0)
        {
            nlsLastTest = std::numeric_limits<double>::infinity();
            return objectiveTestActive()
                       ? objectiveVerdict(false, stoppedMoving || objectiveStalled(delnrm, tol))
                       : SUN_NLS_CONTINUE;
        }
        // Never less than 1: the distance left is taken to be at least the
        // last correction, as in Deuflhard's error-oriented Newton termination.
        // IDA can trust a rate measured from one ratio because its predictor
        // starts it near the answer; a steady solve from a cold start need not
        // be in Newton's asymptotic regime after two iterations. Measured on
        // two-temperature-critical-gradient: corrections of 1883 then 22.6
        // tolerance units gave rate 0.012, so ss * |d| = 0.27 passed -- with
        // T_e still 13 tolerance units (RMS) from the converged state.
        nlsSS = std::max(rate / (1.0 - rate), 1.0);
    }

    nlsLastTest = nlsSS * delnrm;
    if (objectiveTestActive())
        return objectiveVerdict(true, stoppedMoving || objectiveStalled(nlsLastTest, tol));
    return nlsLastTest <= tol ? SUN_SUCCESS : SUN_NLS_CONTINUE;
}

// The second way an iteration stops moving, for a run whose error weights are
// too tight for the correction ever to reach NLS_PASS_OUTRIGHT: the solution
// passes NewtonStep's own test, so it is converged to the run's tolerances, and
// the objective estimate has stopped falling -- it is at the floor the
// arithmetic leaves it, or contracting slower than IDA allows a corrector
// (NLS_RATEMAX). Iterating on would only run the solve to its cap.
bool SystemSolver::objectiveStalled(double correctionTest, double tol) const
{
    return correctionTest <= tol && std::isfinite(nlsObjectivePrevTest) &&
           !(nlsObjectiveTest < NLS_RATEMAX * nlsObjectivePrevTest);
}

int SystemSolver::objectiveVerdict(bool trusted, bool stoppedMoving)
{
    // At round-off the estimate is as small as the correction it came with, and
    // trusted for that reason.
    if ((trusted || stoppedMoving) && nlsObjectiveTest <= 1.0)
        return SUN_SUCCESS;
    // Converged as far as the iteration can go, with the test unmet: stopping
    // is all that is left, and the solve says so rather than calling it a
    // convergence or iterating to its cap.
    if (stoppedMoving)
    {
        nlsObjectiveStalled = true;
        return SUN_SUCCESS;
    }
    return SUN_NLS_CONTINUE;
}

void SystemSolver::setObjectiveTolerance(std::vector<double> relative, std::vector<double> absolute)
{
    auto check = [](std::vector<double> const &v, const char *name)
    {
        if (v.empty())
            throw std::logic_error(std::format("{} needs at least one value.", name));
        for (double x : v)
            if (!(x >= 0.0) || !std::isfinite(x))
                throw std::logic_error(std::format(
                    "{} must be finite and non-negative; got {:g}.", name, x));
    };
    check(relative, "ObjectiveTolerance");
    check(absolute, "ObjectiveAbsoluteTolerance");
    if (relative.size() > 1 && absolute.size() > 1 && relative.size() != absolute.size())
        throw std::logic_error(std::format(
            "ObjectiveTolerance gives {} values and ObjectiveAbsoluteTolerance {}; each is one "
            "value for every objective or one per objective, so two lists must agree.",
            relative.size(), absolute.size()));
    objectiveRelTol = std::move(relative);
    objectiveAbsTol = std::move(absolute);
}

void SystemSolver::setObjectiveBudget(double discretisation, double algebraic)
{
    if (!(discretisation >= 0.0) || !(algebraic >= 0.0) || !std::isfinite(discretisation) ||
        !std::isfinite(algebraic) || std::abs(discretisation + algebraic - 1.0) > 1.0e-12)
        throw std::logic_error(std::format(
            "ObjectiveBudget is the (discretisation, algebraic) shares of ObjectiveTolerance: "
            "two non-negative numbers summing to 1. Got ({:g}, {:g}).",
            discretisation, algebraic));
    objectiveBudgetDiscretisation = discretisation;
    objectiveBudgetAlgebraic = algebraic;
}

void SystemSolver::checkObjectiveTest() const
{
    if (adjointProblem == nullptr)
        throw std::invalid_argument(
            "SteadyStateTest = \"Objective\" stops on the objectives the adjoint problem "
            "defines, and this run has none: set solveAdjoint, on a case that provides "
            "createAdjointProblem.");
    if (tauScaling != TauScaling::Constant)
        throw std::invalid_argument(
            "SteadyStateTest = \"Objective\" cannot be used under tauScaling = "
            "\"Diffusive\": the adjoint operator carries no d tau / dy.");
    if (!(objectiveBudgetAlgebraic > 0.0))
        throw std::invalid_argument(
            "SteadyStateTest = \"Objective\" spends the algebraic share of ObjectiveBudget, "
            "and it is zero.");

    const Index ng = adjointProblem->getNg();
    for (auto const &[v, name] : {std::pair{&objectiveRelTol, "ObjectiveTolerance"},
                                  std::pair{&objectiveAbsTol, "ObjectiveAbsoluteTolerance"}})
        if (v->size() != 1 && static_cast<Index>(v->size()) != ng)
            throw std::invalid_argument(std::format(
                "{} gives {} values, and the adjoint problem defines {} objectives: give one "
                "value for all of them or one each.",
                name, v->size(), ng));
    for (Index g = 0; g < ng; ++g)
        if (!(objectiveRelTol[objectiveRelTol.size() == 1 ? 0 : g] > 0.0) &&
            !(objectiveAbsTol[objectiveAbsTol.size() == 1 ? 0 : g] > 0.0))
            throw std::invalid_argument(std::format(
                "Objective {} is given neither a relative nor an absolute tolerance; a "
                "tolerance of zero cannot be met.",
                g));
}

double SystemSolver::objectiveAlgebraicTolerance(Index g, double G) const
{
    const double rel = objectiveRelTol[objectiveRelTol.size() == 1 ? 0 : g];
    const double abs = objectiveAbsTol[objectiveAbsTol.size() == 1 ? 0 : g];
    return objectiveBudgetAlgebraic * std::max(rel * std::abs(G), abs);
}

// See the declaration. z^T F is the dual-weighted estimate of G(y) - G(y*), and
// with J^T z = dG/dy it is (dG/dy) J^-1 F: the first-order change in G that the
// Newton correction from y makes. The iteration has just solved for that
// correction with the build at nlsU, so the estimate is a dot product with it --
// the same number an adjoint solve from that build would give, without the
// assembly, the nCells factorisations and the per-objective solves
// solveAdjointAt spends on its own copy of J^T: a quarter to a third of a whole
// Newton iteration on a C++ case whose physics is cheap.
void SystemSolver::estimateObjectiveError(N_Vector correction)
{
    const Index ng = adjointProblem->getNg();
    DGSoln state(nVars, grid, k, N_VGetArrayPointer(nlsU), nScalars, nAux, nField);
    double const *d = N_VGetArrayPointer(correction);
    const Index cellDOF = static_cast<Index>(localDOF);
    DGSoln correctionMap(nVars, grid, k, N_VGetArrayPointer(correction), nScalars, nAux, nField);

    nlsObjectivePrevTest = nlsObjectiveTest;
    // At tier 1 the geometry's part of the correction, G' P correction, from
    // the build the correction was solved with: one applyResponse.
    const Vector correctionGeom = reducedCoupling() ? reducedResponse(correction) : Vector();
    nlsObjectiveError.resize(ng);
    nlsObjectiveTolerance.resize(ng);
    double worst = 0.0;
    for (Index g = 0; g < ng; ++g)
    {
        // dG/dy has no trace block, so the cells contribute; with global scalars
        // the scalars' part of the correction through dG/dmu, and with a field
        // model the field's through dG/dpsi.
        Vector Gmu, Gpsi, Ggeom;
        const std::vector<Vector> Gy =
            assembleObjectiveGradient(*adjointProblem, g, state, t0, &Gmu, &Gpsi, &Ggeom);
        double change = 0.0;
        for (Index i = 0; i < static_cast<Index>(nCells); ++i)
            change += Gy[i].dot(Eigen::Map<const Vector>(d + i * cellDOF, cellDOF));
        if (nScalars > 0)
            change += Gmu.dot(correctionMap.Scalars());
        if (nField > 0)
            change += Gpsi.dot(Vector(correctionMap.getField()));
        if (reducedCoupling())
            change += Ggeom.dot(correctionGeom);

        const double G = objectiveValue(*adjointProblem, g, state, t0);
        nlsObjectiveError(g) = std::abs(change);
        nlsObjectiveTolerance(g) = objectiveAlgebraicTolerance(g, G);
        const double ratio = nlsObjectiveError(g) == 0.0
                                 ? 0.0
                                 : nlsObjectiveError(g) / nlsObjectiveTolerance(g);
        // Written so that a NaN carries through and fails the test.
        if (!(ratio <= worst))
            worst = ratio;
    }
    nlsObjectiveTest = worst;
}

void SystemSolver::stepInErrorWeights(N_Vector ycor, N_Vector ewt, N_Vector out)
{
    // MULTIPLY. getErrorWeights returns w = 1/(rtol|y| + atol), the weights
    // N_VWrmsNorm multiplies by, so the correction in those weights is
    // delta * w. Dividing measures it in the tolerance scale instead, which is
    // the opposite weighting: the components with the loosest tolerances
    // dominate and the tightest barely count. A uniform rescaling cancels in a
    // cosine, so that only shows where the weights vary across components --
    // which they do, across u, q, sigma, lambda and aux, and the scalar and
    // field rows carry a sqrt(localDOF * nCells) of their own.
    N_VProd(ycor, ewt, out);
}

double SystemSolver::cosineBetween(N_Vector a, N_Vector b)
{
    const double norms = std::sqrt(N_VDotProd(a, a) * N_VDotProd(b, b));
    return norms > 0.0 ? N_VDotProd(a, b) / norms : 0.0;
}

int SystemSolver::steadyNewtonSolve(SteadyStepStats &rec)
{
    // The error weights at the step's starting state, fixed for the solve, as
    // IDA fixes ewt for a step.
    getErrorWeights(Y, nlsEwt);
    N_VScale(1.0, Y, uPrev);
    N_VConst(0.0, nlsYcor);

    nlsAtStart = true;
    nlsStartNorm = std::numeric_limits<double>::quiet_NaN();
    nlsFirstNorm = nlsLastNorm = nlsLastTest = std::numeric_limits<double>::quiet_NaN();
    nlsObjectiveTest = nlsObjectivePrevTest = std::numeric_limits<double>::quiet_NaN();
    nlsObjectiveError.resize(0);
    nlsObjectiveTolerance.resize(0);
    nlsObjectiveStalled = false;
    nlsException = nullptr;
    nlsStartThrew = false;
    nlsBoundRejected = false;
    nonFiniteJacobian = false;
    nlsRateBase = 0;
    nlsRateValid = false;
    nlsStepModified = false;
    nlsFluxVerdict = FluxVerdict::Continue;

    SUNNonlinSolSetMaxIters(steadyNLS, static_cast<int>(newtonMaxIters));
    SUNNonlinSolSetup(steadyNLS, nlsYcor, this);
    const int retval = SUNNonlinSolSolve(steadyNLS, uPrev, nlsYcor, nlsEwt, steadyStepTol,
                                         SUNTRUE, this);

    long iters = 0;
    SUNNonlinSolGetNumIters(steadyNLS, &iters);
    rec.newtonIters = iters;
    rec.nlsRetval = retval;
    rec.residualNorm = nlsStartNorm;
    rec.firstCorrection = nlsFirstNorm;
    rec.correctionNorm = nlsLastNorm;
    rec.correctionTest = nlsLastTest;
    rec.objectiveTest = nlsObjectiveTest;

    if (nlsException)
    {
        std::exception_ptr e = nlsException;
        nlsException = nullptr;
        std::rethrow_exception(e);
    }

    if (steadyTest == SteadyTest::FluxBalance && fbNow.valid)
        rec.fluxBalanceTest = fbNow.test;
    if (nlsFluxVerdict != FluxVerdict::Continue)
    {
        N_VScale(1.0, nlsU, Y);
        return SUN_SUCCESS;
    }

    if (retval != SUN_SUCCESS)
        return retval;

    if (nlsSingleIteration)
    {
        // REVERSAL_COSINE: halve on a reversal, recover by doubling.
        stepInErrorWeights(nlsYcor, nlsEwt, nlsTmp);
        if (nsHaveDprev)
        {
            const double cosine = cosineBetween(nlsTmp, nlsDprev);
            // Recovery waits for two steps without a reversal: doubling after
            // one let a bounce of period four replace the period-two one.
            if (cosine < REVERSAL_COSINE)
            {
                nsLambda *= 0.5;
                nsCalmSteps = 0;
            }
            else if (++nsCalmSteps >= 2)
            {
                nsLambda = std::min(1.0, 2.0 * nsLambda);
                nsCalmSteps = 0;
            }
        }
        N_VScale(1.0, nlsTmp, nlsDprev);
        nsHaveDprev = true;
        rec.relaxation = nsLambda;
        N_VLinearSum(1.0, uPrev, nsLambda, nlsYcor, Y);
    }
    else
        N_VLinearSum(1.0, uPrev, 1.0, nlsYcor, Y);

    // The step's result is checked before it is accepted, not at the start of
    // the next step: a breach there would have to be undone, here it is only
    // not taken. Y goes back to where the step started, and the step is not
    // converged -- which the loop answers as it answers any failed step, by a
    // smaller dt. The reversal memory describes a step that did not happen.
    if (refuseBreach(Y))
    {
        N_VScale(1.0, uPrev, Y);
        nlsBoundRejected = true;
        nsHaveDprev = false;
        nsCalmSteps = 0;
        return SUN_NLS_CONV_RECVR;
    }
    return retval;
}

double SystemSolver::steadyCorrectionNorm()
{
    return steadyCorrectionNorm(t0);
}

double SystemSolver::steadyCorrectionNorm(Time t)
{
    allocateNewtonStepScratch();

    // Restored on the way out, as estimateObjective does: alpha belongs to
    // whatever is driving the solver.
    const double alphaOnEntry = alpha;

    N_Vector zeroDeriv = N_VClone(Y);
    N_VConst(0.0, zeroDeriv);

    setJacTime(t);
    setAlpha(0.0);
    setJacEvalY(Y, zeroDeriv);
    updateBoundaryConditions(t);
    updateMatricesForJacSolve();
    residual(t, Y, zeroDeriv, nlsTmp);
    solveJacEq(nlsTmp, nlsU);
    getErrorWeights(Y, nlsEwt);
    const double norm = errorWeightedNorm(nlsU, nlsEwt);

    N_VDestroy(zeroDeriv);
    setAlpha(alphaOnEntry);
    return norm;
}

bool SystemSolver::timeMarchIsSteady(Time t)
{
    if (steadyTest == SteadyTest::Residual)
    {
        const double norm = steadyResidualNorm(t);
        if (physics_debug)
            std::println(" steady residual norm at t = {:g} is {:g}", t, norm);
        return norm <= steady_state_tol;
    }

    // The build IDA last made, to put back afterwards. yJac and dydtJac own
    // their memory, so this is the whole of what updateMatricesForJacSolve reads
    // that the check below changes.
    const size_t dof = yJac.getDoF();
    const std::vector<double> yIDA(yJacMem, yJacMem + dof), dydtIDA(dydtJacMem, dydtJacMem + dof);
    const double jtIDA = jt, alphaIDA = alpha;

    const double norm = steadyCorrectionNorm(t);

    std::copy(yIDA.begin(), yIDA.end(), yJacMem);
    std::copy(dydtIDA.begin(), dydtIDA.end(), dydtJacMem);
    setJacTime(jtIDA);
    setAlpha(alphaIDA);
    updateMatricesForJacSolve();

    if (physics_debug)
        std::println(" steady Newton correction at t = {:g} is {:g}", t, norm);
    return norm <= steadyStepTol;
}

int SystemSolver::steadyResidual(N_Vector u, N_Vector fval)
{
    // A state breaching a bound is not evaluated: a recoverable failure, which
    // KINSOL answers by halving its step and a NewtonStep solve by failing the
    // iteration. A no-op for a case that bounds nothing.
    if (refuseBreach(u))
        return 1;

    if (std::isfinite(ptcStep))
    {
        // ptcDYdt = id * (u - uPrev)/dt. Multiplying by `id` is what keeps the
        // damping off the algebraic rows: sigma, q, lambda and phi have no time
        // derivative in the residual, and adding one would change the equations
        // rather than damp them.
        N_VLinearSum(1.0 / ptcStep, u, -1.0 / ptcStep, uPrev, ptcDYdt);
        N_VProd(ptcDYdt, id, ptcDYdt);
    }
    else
    {
        N_VConst(0.0, ptcDYdt);
    }

    const int retval = residual(t0, u, ptcDYdt, fval);

    // With ptcDYdt identically zero this call *is* steadyResidualNorm()'s call: same
    // state, same time, same zero derivative, same physics sweep. Recording the
    // norm here is what lets the loop below skip evaluating it again -- and it
    // is recorded rather than recomputed so the number is bit for bit what
    // steadyResidualNorm() would have returned, which keeps the SER schedule, and so
    // every run's step sequence, exactly as it was.
    //
    // Only on success: a recoverable failure leaves fval unfinished, and a norm
    // of it would be a plausible number rather than a measurement.
    if (retval == 0 && !std::isfinite(ptcStep))
    {
        kinSteadyNorm = N_VWL2Norm(fval, resScale);
        ++kinSteadyNormStamp;
    }

    return retval;
}

void SystemSolver::steadyJacSetup(N_Vector u)
{
    setJacTime(t0);
    setAlpha(std::isfinite(ptcStep) ? 1.0 / ptcStep : 0.0);
    setJacEvalY(u, ptcDYdt);
    updateBoundaryConditions(t0);
    updateMatricesForJacSolve();
}

// Read what the KINSol call that just returned did. Must be called after *every*
// KINSol, because KINSOL zeroes these at the top of each call (KINSolInit) --
// reading them once at the end reports the final inner solve and nothing else.
// That per-call reset is also what makes these numbers per-step for free: there
// is nothing to difference, and a difference would in fact be wrong.
//
// A read that fails leaves the field at zero rather than taking the run down:
// this is diagnostics, and a counter is not worth an exception.
void SystemSolver::readKinStats(SteadyStepStats &s) const
{
    if (kin_mem == nullptr)
        return;

    long v = 0;
    if (KINGetNumNonlinSolvIters(kin_mem, &v) == KIN_SUCCESS)
        s.newtonIters = v;
    if (KINGetNumFuncEvals(kin_mem, &v) == KIN_SUCCESS)
        s.kinFuncEvals = v;
    if (KINGetNumJacEvals(kin_mem, &v) == KIN_SUCCESS)
        s.kinJacEvals = v;
}

// One line per continuation step, printed as the step finishes rather than
// collected and dumped at the end -- a solve that is going to fail is one whose
// trace you want *while* it runs, and the failure paths below throw.
//
// The header is printed by the caller, once, so this stays a single row and the
// column widths live in one place. Widths are sized for the numbers a healthy
// solve produces and are allowed to overflow rather than truncate: a step that
// takes 1000 residual evaluations has told you something, and eliding a digit
// to keep the table straight would be the one case where the alignment costs
// more than it is worth.
void SystemSolver::reportSteadyStep(SteadyStepStats const &s) const
{
    if (!steadyStepDiagnostics)
        return;

    std::println("  {:>4}  {:>10.3e}  {:>10.3e}  {:>5}  {:>5}  {:>5}  {:>6}  {}",
                 s.step, s.dt, s.residualNorm, s.newtonIters, s.residualEvals,
                 s.jacBuilds, s.jacSolves,
                 s.kinRetval < 0 && s.kinRetval != KIN_MAXITER_REACHED &&
                         s.kinRetval != KIN_MXNEWT_5X_EXCEEDED &&
                         s.kinRetval != KIN_STEP_LT_STPTOL
                     ? std::format("FAILED ({})", s.kinRetval)
                 : s.accepted ? "accepted"
                              : "rejected");
}

// One line per objective, when the estimate carries a discretisation error --
// which it does only when asked for, so an ordinary run prints nothing new.
void SystemSolver::reportObjectiveEstimate(ObjectiveEstimate const &e) const
{
    if (!e.valid || !e.discretisation.valid)
        return;
    for (Index g = 0; g < e.value.size(); ++g)
        std::println("  objective {}: G = {:.10g}, algebraic error {:.3e}, discretisation "
                     "error {:.3e}, so G ~ {:.10g}",
                     g, e.value(g), e.value(g) - e.corrected(g), e.discretisation.total(g),
                     e.corrected(g) - e.discretisation.total(g));
}

void SystemSolver::reportSteadyStats(std::string_view outcome, SteadyStats const &s) const
{
    if (!steadyDiagnostics)
        return;

    std::println("Steady solve statistics -- {}", outcome);
    std::println("  continuation steps      : {}  ({} rejected)", s.steps, s.rejected);
    std::println("  KINSOL Newton iterations: {}", s.newtonIters);
    std::println("  residual evaluations    : {}  (of which KINSOL: {})",
                 s.residualEvals, s.kinFuncEvals);
    std::println("  Jacobian builds         : {}  (KINSOL asked for {})",
                 s.jacBuilds, s.kinJacEvals);
    std::println("  Jacobian solves         : {}", s.jacSolves);
}

// Scratch vectors live as long as the solver so a second call reuses them,
// which is what keeps repeated configure/run cycles cheap.
void SystemSolver::allocateSteadyScratch()
{
    if (uPrev != nullptr)
        return;

    uPrev = N_VClone(Y);
    ptcDYdt = N_VClone(Y);
    kinScale = N_VClone(Y);
    resScale = N_VClone(Y);
    fScaleScratch = N_VClone(Y);
    if (uPrev == nullptr || ptcDYdt == nullptr || kinScale == nullptr ||
        resScale == nullptr || fScaleScratch == nullptr)
        throw std::runtime_error("N_VClone failed in solveSteadyState");

    // The grid cannot change under a live solver, so these are filled once. Note
    // that a *second* run on the same solver reuses them, which is only safe
    // because of that -- see the RF_cellwise trap in CLAUDE.md for the version of
    // this that was not.
    residualWeights();
}

// Why the merit function is weighted at all, and why by this.
//
// The residual's cell rows are pairings against the basis: residual() forms them
// through the cell mass matrix, so row i holds <R, phi_i> ~ h * R(x_i) for a
// residual density R. A flat 2-norm over nCells*(k+1) such rows therefore goes
// like sqrt((1/h) * h^2) = sqrt(h) -- measured on TestDiffusion at 4/8/16/32/64
// cells as 0.5557, 0.3935, 0.2784, 0.1969, 0.1392, ratios converging on
// 1/sqrt(2). Dividing each by sqrt(h) recovers sqrt(sum h R_i^2), the discrete
// L2 norm of the equation residual, which is a property of the *function* and not
// of the mesh: the same five runs give 1.11145, 1.11294, 1.11344, 1.11358,
// 1.11361, converging at O(h^2) over a 16x refinement.
//
// The lambda rows are not pairings -- lambda is a trace unknown and its row is a
// flux condition at a single face, with no h in it -- so they are left at 1
// rather than given a weight there is no argument for. The same goes for the
// global scalars, whose rows are not spatial at all. Near a solution this makes
// no measurable difference either way, because those rows are the algebraic
// constraints and the solve has driven them to round-off: 1.4e-24 of the total
// on the fixture above. It matters for honesty rather than for the number.
//
// What this does *not* do, and it is worth being exact about it because the
// obvious reading of "mesh-independent norm" is stronger than what is on offer:
// the sqrt(h) above is the scaling near a solution, where the algebraic rows are
// satisfied and the u row carries the residual. Far from one it is not. Overwrite
// u with a fixed function and leave sigma/q/lambda stale -- the q and lambda rows
// then hold the O(1) trace and derivative terms rather than an O(h) pairing, and
// the flat norm *grows* like 1/sqrt(h) instead: 4.275, 6.166, 8.834, 12.58, 17.86
// on those same meshes. The weight below makes that case worse, not better. So no
// fixed row weighting makes this norm mesh-independent for every state, because
// the two mechanisms scale oppositely and which dominates is a property of the
// state. What is fixed here is the regime the *tolerance* is tested in -- the
// convergence test fires when the residual is small, which is the sqrt(h) regime
// -- and that is the claim the tests pin.
void SystemSolver::residualWeights()
{
    double *w = N_VGetArrayPointer(resScale);
    const Index perCell = (3 * nVars + nAux) * (k + 1);

    for (Index c = 0; c < static_cast<Index>(nCells); ++c)
    {
        const double scale = 1.0 / std::sqrt(grid[c].h());
        for (Index j = 0; j < perCell; ++j)
            w[c * perCell + j] = scale;
    }

    // lambda, then the scalars: everything after the cell blocks.
    for (sunindextype i = static_cast<sunindextype>(nCells) * perCell;
         i < N_VGetLength(resScale); ++i)
        w[i] = 1.0;
}

double SystemSolver::steadyResidualNorm()
{
    return steadyResidualNorm(t0);
}

double SystemSolver::steadyResidualNorm(Time t)
{
    if (!initialised)
        throw std::runtime_error("steadyResidualNorm called before initialize()");

    allocateSteadyScratch();

    // Zeroing ptcDYdt is what makes this the steady residual rather than the
    // damped one: no backward-Euler term, whatever ptcStep currently is.
    N_VConst(0.0, ptcDYdt);
    residual(t, Y, ptcDYdt, res);

    // The same norm KINSOL forms from the same weights, which is what keeps the
    // inner and outer stopping tests measuring one quantity.
    return N_VWL2Norm(res, resScale);
}

// The loop accepts a step on its correction and never evaluates F at the result,
// as IDA never evaluates its converged corrector iterate, so the last norm it
// has is of the state the last step started from -- 1e26 on one converged run.
// One flux sweep, or none when the objective estimate has just evaluated F here.
// tau is whatever the solve last held; refreshing it would cost a derivative
// sweep and move the operator the adjoint reads.
double SystemSolver::finalResidualNorm()
{
    if (estimateObjectiveOnFinish && objectiveEstimate.valid)
        return objectiveEstimate.residualNorm;
    // The flux balance test returns a state whose residual it has evaluated.
    if (fluxSourcesAt(Y) && std::isfinite(fluxSourceNorm))
        return fluxSourceNorm;
    try
    {
        return steadyResidualNorm();
    }
    catch (std::exception const &e)
    {
        // Only a diagnostic, so it does not end a solve that ran out of steps on
        // a state outside the case's domain; the next slice undoes that step.
        logmsg<LOG_LEVEL::WARNING>("No residual at the state the steady solve ended on: {}", e.what());
        return std::numeric_limits<double>::quiet_NaN();
    }
}

void SystemSolver::solveSteadyState(bool resume)
{
    if (!initialised)
        throw std::runtime_error("solveSteadyState called before initialize()");

    // MEQ's AS-4 safe point: between the stages of a steady solve, which is
    // what `resume` marks. A fresh solve needs none -- initialize() has just
    // reset the model and dropped every cache -- so this is the boundary
    // between slices and nothing else. Before any Newton work, so no residual
    // and no Jacobian of this slice has been taken on the old mesh yet.
    //
    // No Jacobian has to be forced out of the way, despite what MaNTA's reply
    // to MEQ of 2026-12-15 says. A factorisation does not cross this boundary:
    // SUNNonlinSolSolve is handed callLSetup = SUNTRUE below, and SUNDIALS'
    // Newton runs LSetup at the start of every nonlinear solve
    // (sunnonlinsol_newton.c), so every continuation step -- the first of a
    // resumed slice included -- begins with steadyJacSetup and a fresh
    // factorisation. NewtonJacobianReuse governs reuse *within* a step's Newton
    // iterations, and an adapt never lands inside a step. The KINSOL path is
    // the same: KINSetMaxSetupCalls caps reuse within one KINSol, which sets up
    // on its first iteration. an_adapt_between_slices_leaves_no_stale_jacobian
    // pins that invariant, so making callLSetup conditional breaks there rather
    // than quietly serving the old generation's Jacobian.
    if (resume && adaptEquilibrium(y, t0))
        clearFluxHistory(); // judged on the geometry this replaced
    // The model may have moved it under a balance measured at this state, too.
    if (equilibriumModel)
    {
        fbState.clear();
        fluxSourceState.clear();
    }

    // Objective is NewtonStep's loop with another test in its undamped solve, and
    // FluxBalance with another on every state it evaluates.
    if (steadyTest != SteadyTest::Residual)
    {
        solveSteadyStateNewtonStep(resume);
        return;
    }

    allocateSteadyScratch();

    // u_scale is unit unless NewtonScaling = ErrorWeights fills it below, per
    // continuation step: KINSOL uses it for the step-length test and the max
    // Newton step clamp, which are about the solution's units. f_scale carries
    // the residual weights (resScale), times the error weights in that mode.
    N_VConst(1.0, kinScale);

    if (kin_mem == nullptr)
    {
        kin_mem = KINCreate(ctx);
        if (ErrorChecker::check_retval(kin_mem, "KINCreate", 0))
            throw std::runtime_error("KINCreate failed");

        int retval = KINSetUserData(kin_mem, static_cast<void *>(this));
        if (ErrorChecker::check_retval(&retval, "KINSetUserData", 1))
            throw std::runtime_error("KINSetUserData failed");

        retval = KINInit(kin_mem, SteadyResidual, Y);
        if (ErrorChecker::check_retval(&retval, "KINInit", 1))
            throw std::runtime_error("KINInit failed");

        // Its own wrapper over the same solveJacEq; sunMat is stateless and is
        // shared with IDA.
        kinLS = SunLinSolWrapper::SunLinSol(this, kin_mem, ctx);
        retval = KINSetLinearSolver(kin_mem, kinLS, sunMat);
        if (ErrorChecker::check_retval(&retval, "KINSetLinearSolver", 1))
            throw std::runtime_error("KINSetLinearSolver failed");

        retval = KINSetJacFn(kin_mem, SteadyJacSetup);
        if (ErrorChecker::check_retval(&retval, "KINSetJacFn", 1))
            throw std::runtime_error("KINSetJacFn failed");
    }

    // Each inner solve only has to make progress, not converge to the eventual
    // tolerance: SER re-damps and tries again. Asking for the final tolerance at
    // a small dt would burn Newton iterations chasing a heavily damped problem.
    // That is why NewtonMaxIterations defaults to a tenth of KINSOL's own 200.
    //
    // Set on every call rather than once when kin_mem is created: PyRunner
    // reconfigures and re-runs on one solver, so a value that changed between
    // runs would otherwise be ignored on the second.
    KINSetFuncNormTol(kin_mem, steady_state_tol);
    KINSetNumMaxIters(kin_mem, newtonMaxIters);

    // How many Newton iterations may share one Jacobian factorisation, and the
    // scaled-step stopping test. Both are pass-through: KINSOL restores its own
    // default when handed zero, which is what newtonStepTol's zero sentinel
    // relies on.
    KINSetMaxSetupCalls(kin_mem, newtonJacReuse);
    KINSetScaledStepTol(kin_mem, newtonStepTol);

    // Take KINSOL's step clamp out of the picture. Its default maximum Newton
    // step is 1000*||u_0||, which is *zero* when the initial condition is zero
    // -- and a zero initial state is entirely ordinary here; Park's benchmark
    // starts from u = 0. Every step is then clamped to nothing: KINSol returns
    // KIN_MXNEWT_5X_EXCEEDED (-7) on a linear problem that should converge in
    // one step, and pseudo-transient continuation crawls, because SER only ever
    // sees the tiny residual reduction a clamped step produces. dt is the step
    // control here; there is no second one wanted.
    KINSetMaxNewtonStep(kin_mem, 1.0e10);

    // PseudoTransientInitialStep, then initialTimestep, then delta_t. dt0 is
    // *not* a safe fallback on its own: `initialTimestep` defaults to zero,
    // meaning "let IDA choose", and zero here makes 1/dt infinite, the damping
    // term NaN and every continuation step a no-op -- which is exactly what it
    // did, silently, until the residual trace showed dt = 0.
    const double fallback = (dt0 > 0.0) ? dt0 : dt;
    // A resumed solve keeps the step SER has already climbed to. Re-entering at
    // PseudoTransientInitialStep would repeat the ramp the previous call paid
    // for, which on a solve that stopped against MaxContinuationSteps rather
    // than against its tolerance is the entire cost of the previous call.
    if (!(resume && ptcStep > 0.0))
        ptcStep = (steadyMode == SteadyMode::Newton)
                      ? std::numeric_limits<double>::infinity()
                      : (ptcInitialStep > 0.0 ? ptcInitialStep : fallback);

    if (!(ptcStep > 0.0))
        throw std::runtime_error(
            "Pseudo-transient continuation needs a positive initial step and "
            "could not find one: set PseudoTransientInitialStep, initialTimestep "
            "or delta_t.");

    N_VScale(1.0, Y, uPrev);

    // Under a tau frozen per continuation step, tau is brought to the current
    // state before the merit function is measured, so that "converged" means
    // F(y; tau(y)) = 0 rather than zero for the tau the step happened to start
    // with. That also leaves tau right for the next step, which therefore only
    // has to refresh it after a rejection.
    bool tauAtY = false;
    auto refreshTau = [&]()
    {
        DGSoln Yh(nVars, grid, k, N_VGetArrayPointer(Y), nScalars, nAux, nField);
        freezeTauAt(Yh, t0);
        tauAtY = true;
    };
    auto steadyNorm = [&]() -> double
    {
        if (tauFrozenPerStep())
            refreshTau();
        return steadyResidualNorm();
    };

    // What this call costs. MaNTA's counters are monotonic over the solver --
    // IDA writes to them too -- so they are differenced against here, which is
    // also what makes a second solve on one object report its own cost.
    //
    // Snapshotted *before* the first steadyResidualNorm() below, or that goes
    // unreported: the merit function is part of what a steady solve pays for,
    // and it costs one residual per continuation step plus this one.
    SteadyStats stats;
    const long residualEvals0 = nResidualEvals, jacBuilds0 = nJacBuilds,
               jacSolves0 = nJacSolves, adjointSolves0 = nAdjointSolves;

    // Cleared, not appended to: this describes one solve, and PyRunner runs many
    // on one solver.
    steadyStepStats.clear();

    // Likewise the outcome, and for a sharper reason than tidiness: finish()
    // is the only thing that sets it, so an exception raised from anywhere else
    // -- a physics case throwing, say -- would otherwise leave the *previous*
    // solve's verdict standing. A caller classifying that exception by asking
    // what the outcome was would then be told OutOfSteps, and a driver looping
    // on OutOfSteps would loop forever.
    steadyOutcome = SteadyOutcome::NotRun;

    // After the outcome is cleared, so a refusal here is not read as the last
    // solve's verdict.
    checkSteadyStartWithinBounds();
    const long boundRejections0 = nBoundRejections;

    double Fprev = steadyNorm();

    // Every way out of the loop goes through here, including the two that then
    // throw. That is what lets a caught failure still carry a partial answer:
    // the objective estimate below is taken at whatever state the solve reached,
    // and it comes with a bound saying how much that state is worth.
    auto finish = [&](std::string_view outcome, int steps, int rejected,
                      SteadyOutcome why, double Fnorm)
    {
        steadyOutcome = why;

        // Only when there is an objective to estimate, so a run without
        // solveAdjoint pays nothing. One Jacobian build and one solve against a
        // whole continuation, and it is what tells a sweep whether a difference
        // between two parameter points is the answer moving or the solver
        // stopping short.
        //
        // Charged per *solve*, so a solve driven in slices pays it per slice.
        // EstimateObjectiveOnFinish turns it off for a driver that only wants
        // the estimate at the end.
        //
        // Before the counters are differenced, so its cost lands in the stats
        // of the solve that paid it. After them it would fall between two
        // slices and be charged to neither, which is exactly the number a
        // driver deciding whether to go on estimating needs to see.
        if (estimateObjectiveOnFinish)
            objectiveEstimate = estimateObjective();

        // The NewtonStep test's quantity at the state this solve stopped in,
        // so the two tests can be compared on one run.
        if (measureSteadyCorrection)
            stats.correctionNorm = steadyCorrectionNorm();

        stats.steps = steps;
        stats.rejected = rejected;
        stats.residualNorm = Fnorm;
        if (why != SteadyOutcome::SolverFailed)
            finishFluxBalance(stats);
        stats.residualEvals = nResidualEvals - residualEvals0;
        stats.jacBuilds = nJacBuilds - jacBuilds0;
        stats.jacSolves = nJacSolves - jacSolves0;
        stats.adjointSolves = nAdjointSolves - adjointSolves0;
        steadyStats = stats;

        reportSteadyStats(outcome, stats);
        if (estimateObjectiveOnFinish)
            reportObjectiveEstimate(objectiveEstimate);
    };

    // Entering the loop. Unconditional and on stdout, because the equivalent for
    // TimeMarch -- "Writing output at ...", then the three IDA totals -- is, and
    // a steady run used to print nothing at all between "Done." and whatever the
    // physics case logged. The logmsg calls through the loop stay at INFO, which
    // is compile-time gated (Logging.hpp: WARNING unless VERBOSE or DEBUG), so
    // they are not a substitute for this.
    std::println("Steady solve: {} on {} cells at k = {}, tolerance {:g}",
                 steadyMode == SteadyMode::Newton ? "Newton" : "PseudoTransient",
                 nCells, k, steady_state_tol);
    std::println("  initial ||F|| = {:g}, dt = {:g}, SER rate {:g}, floor {:g}, "
                 "max step {:g}",
                 Fprev, ptcStep, ptcSERRate, ptcSERFloor, ptcMaxStep);
    logmsg<LOG_LEVEL::INFO>("Steady solve: initial ||F|| = {:g}, dt = {:g}", Fprev, ptcStep);

    if (Fprev < steady_state_tol)
    {
        logmsg<LOG_LEVEL::INFO>("Steady solve: initial state already converged");
        std::println("  the initial state is already converged; nothing to do.");
        setJacEvalY(Y, ptcDYdt);
        finish("converged (no continuation steps needed)", 0, 0, SteadyOutcome::Converged,
               Fprev);
        return;
    }

    // The per-step table's header, once. Printed here rather than from
    // reportSteadyStep so that the widths and the labels are declared together
    // and a row cannot drift from its column.
    //
    // "res" is MaNTA's count for the whole step, so it includes the merit
    // function's one evaluation and KINSOL's count is therefore one lower --
    // that offset is deliberate and is what the totals' two residual numbers
    // separate. dt is the step the call was damped with, ||F|| the *steady*
    // residual afterwards, which is not the norm KINSol converged: KINSol sees
    // the damped residual, which any small enough dt makes small.
    if (steadyStepDiagnostics)
        std::println("  {:>4}  {:>10}  {:>10}  {:>5}  {:>5}  {:>5}  {:>6}  {}",
                     "step", "dt", "||F||", "iters", "res", "jac", "solves",
                     "outcome");

    int step = 0;
    unsigned int rejected = 0;
    for (; step < maxContinuationSteps; ++step)
    {
        // What this one continuation step costs. MaNTA's counters are monotonic,
        // so they are differenced across the whole step body -- not just across
        // KINSol -- which is what puts the merit evaluation below into the step
        // that paid for it. KINSOL's own counters need no snapshot: it zeroes
        // them in KINSolInit, so they are already per-call.
        SteadyStepStats rec;
        rec.step = step;
        rec.dt = ptcStep;
        const long stepResidualEvals0 = nResidualEvals, stepJacBuilds0 = nJacBuilds,
                   stepJacSolves0 = nJacSolves, stepLimited0 = nLimitedCorrections;

        // Bring the record up to date with everything counted so far. Called at
        // each exit from the step, because two of the three leave through a
        // `return` or a `throw` and a record completed only at the bottom of the
        // loop would be missing exactly the steps worth looking at.
        auto closeRecord = [&](double Fnow, bool accepted)
        {
            rec.residualNorm = Fnow;
            rec.accepted = accepted;
            rec.residualEvals = nResidualEvals - stepResidualEvals0;
            rec.jacBuilds = nJacBuilds - stepJacBuilds0;
            rec.jacSolves = nJacSolves - stepJacSolves0;
            rec.limitedCorrections = nLimitedCorrections - stepLimited0;
            stats.add(rec);
            steadyStepStats.push_back(rec);
            reportSteadyStep(rec);
        };

        // uPrev is both the backward-Euler anchor for this attempt and the state
        // to fall back to if the attempt makes things worse.
        N_VScale(1.0, Y, uPrev);

        // tau for this step, from the state it starts at. Already there unless
        // the last step was rejected and Y put back.
        if (tauFrozenPerStep() && !tauAtY)
            refreshTau();

        // Refreshed here rather than once on entry, because the weights are a
        // function of Y and Y moves a long way over a continuation run -- on
        // AdjointPoster ||F|| falls thirteen orders. Scaling fixed at the initial
        // state would be calibrated for a state the solve left immediately.
        // KINSol reads the vectors afresh on every call, so changing them between
        // calls is exactly as intended; within a call they are constant, which is
        // what KINSOL requires.
        //
        // f_scale is resScale, the merit function's weights, so that KINSOL's
        // func norm -- N_VWL2Norm(F, f_scale) -- and the loop's own test below
        // are one quantity rather than two that happen to agree. Under
        // ErrorWeights it is those times the error weights, which is the
        // dimensionless scaling that mode exists for; the loop's test stays the
        // mesh-weighted norm either way.
        N_Vector fScale = resScale;
        if (newtonScaling == NewtonScaling::ErrorWeights)
        {
            getErrorWeights(Y, kinScale);
            N_VProd(kinScale, resScale, fScaleScratch);
            fScale = fScaleScratch;
        }

        // Snapshotted so the read below can tell "KINSOL evaluated the steady
        // residual during this call" from "kinSteadyNorm is left over from an
        // earlier step, or an earlier solve".
        const long kinNormStamp = kinSteadyNormStamp;

        const long stepBoundRejections0 = nBoundRejections;
        nonFiniteJacobian = false;
        const int retval = KINSol(kin_mem, Y, KIN_NONE, kinScale, fScale);
        rec.kinRetval = retval;

        // Immediately: KINSOL zeroes its counters at the top of each KINSol.
        readKinStats(rec);

        // A step the bounds refused. steadyResidual will not evaluate a
        // breaching state, and KINSOL answers that by halving its step; five
        // halvings that all still breach end the call with
        // KIN_REPTD_SYSFUNC_ERR, which is a rejected step like any other here,
        // not a broken solve. Every iterate KINSOL accepts was evaluated, so
        // the check of Y itself is belt and braces.
        //
        // Likewise a Jacobian build that met a derivative that is not finite
        // (NonFiniteJacobian, which SteadyJacSetup turns into KIN_LSETUP_FAIL):
        // an iterate outside the case's domain, which a smaller dt keeps the
        // next call's iterates away from.
        if ((retval == KIN_LSETUP_FAIL && nonFiniteJacobian) ||
            (boundsActive() &&
             ((retval == KIN_REPTD_SYSFUNC_ERR && nBoundRejections != stepBoundRejections0) ||
              refuseBreach(Y))))
        {
            closeRecord(std::numeric_limits<double>::quiet_NaN(), false);
            N_VScale(1.0, uPrev, Y);
            tauAtY = false;
            ptcStep = std::isfinite(ptcStep) ? ptcStep * 0.25 : fallback;
            ++rejected;
            if (rejected > maxRejectedSteps)
            {
                finish("stopped: MaxRejectedSteps reached", step + 1, rejected,
                       SteadyOutcome::OutOfSteps, Fprev);
                logmsg<LOG_LEVEL::WARNING>(
                    "Steady solve stopped after {} rejected continuation steps "
                    "(MaxRejectedSteps = {}) with ||F|| = {:g}; the last accepted state is the "
                    "result.{}",
                    rejected, maxRejectedSteps, Fprev, boundRejectionNote(boundRejections0));
                return;
            }
            continue;
        }

        // Only a genuinely broken solve is fatal. "Ran out of iterations"
        // (KIN_MAXITER_REACHED) and "the Newton direction kept coming back
        // enormous" (KIN_MXNEWT_5X_EXCEEDED) are both the ordinary way an attempt
        // at too large a dt ends, and answering them by damping is the entire
        // point of pseudo-transient continuation. Treating them as failures is
        // what made the Jardin and Shestakov benchmarks throw at dt = 1000 rather
        // than back off to a dt they could solve.
        //
        // -7 was fatal here until it was measured not to be. It is KINSOL's
        // report that five consecutive Newton steps hit the maximum length, and
        // KINSetMaxNewtonStep above is 1e10, so it means the direction really is
        // that long -- but that is a statement about the *iteration*, not about
        // the problem, and the response the loop already has for -6 is the right
        // one. On Shestakov's degenerate D0 q^3/u^2 flux it is the only thing
        // between a converged answer and an exception: 20 cells at k = 2 threw at
        // continuation step 12, and every schedule lever -- PseudoTransientMaxStep
        // from 1 to infinity, the SER rate and floor, an initial dt from 1e-4 to
        // 1e3, the tolerance over eight orders -- failed at the *same* step with
        // the *same* residual, which is what says the schedule was never the
        // problem. Treated as a rejected step it converges.
        //
        // KIN_STEP_LT_STPTOL used to be excluded here too and never did anything:
        // it is +2, a warning-level return, so it cannot reach a `retval < 0`
        // branch. Dropped rather than left looking load-bearing.
        //
        // KIN_LINESEARCH_NONCONV (-5) is the analogue for KIN_LINESEARCH and is
        // deliberately not listed: this loop passes KIN_NONE, so it cannot occur,
        // and adding it would imply a globalisation strategy that is not in use.
        if (retval < 0 && retval != KIN_MAXITER_REACHED &&
            retval != KIN_MXNEWT_5X_EXCEEDED)
        {
            // NaN rather than Fprev: no steady residual was evaluated after this
            // call, and reporting the previous step's norm as this one's would
            // be a plausible number that is not a measurement.
            closeRecord(std::numeric_limits<double>::quiet_NaN(), false);
            finish(std::format("FAILED: KINSol returned {}", retval), step, rejected,
                   SteadyOutcome::SolverFailed,
                   std::numeric_limits<double>::quiet_NaN());
            throw std::runtime_error(std::format(
                "Steady solve failed: KINSol returned {} at continuation step {} "
                "with dt = {:g} and ||F|| = {:g}. Consider SteadyStateSolver = "
                "\"TimeMarch\", or a smaller PseudoTransientInitialStep.",
                retval, step, ptcStep, Fprev));
        }

        // KINSol's last act is to evaluate its system function at the iterate
        // it returns -- KIN_NONE takes no line search, so nothing rolls the
        // iterate back behind that evaluation. At dt = infinity that function
        // is the steady residual, so its norm is already known and the merit
        // evaluation here is a duplicate physics sweep. Worth one of the seven
        // a Newton solve of python-examples/park-convergence spends.
        //
        // Both conditions are needed. A finite dt makes KINSOL's residual the
        // damped one, which is a different function -- any small enough dt
        // makes it small, which is the whole reason the loop measures the
        // steady norm separately. And a KINSol that returned without a
        // successful evaluation leaves the stamp untouched, so the previous
        // step's norm can never be read as this one's.
        //
        // Not under a frozen tau: KINSOL's last evaluation used the step's tau,
        // and the merit function wants tau at the state the step reached.
        const bool kinHasIt = !std::isfinite(ptcStep) && kinSteadyNormStamp != kinNormStamp &&
                              !tauFrozenPerStep();
        const double Fnow = kinHasIt ? kinSteadyNorm : steadyNorm();
        logmsg<LOG_LEVEL::INFO>("Steady solve: step {}, dt = {:g}, ||F|| = {:g}",
                                step, ptcStep, Fnow);

        if (Fnow < steady_state_tol)
        {
            logmsg<LOG_LEVEL::INFO>("Steady state reached in {} continuation steps", step + 1);
            // yJac is the copy that outlives the solve, and the adjoint solve
            // and the output path both read it.
            N_VConst(0.0, ptcDYdt);
            setJacEvalY(Y, ptcDYdt);

            // dYdt is IDA's derivative vector, and nothing in this function has
            // touched it -- the damping above runs on the scratch ptcDYdt. So on
            // return it still holds the t0 derivative initialize() left there,
            // which since this path skips IDACalcIC (Solver.cpp) is the guess
            // setInitialConditions solved out of the u row. Either way it is
            // simply wrong for a converged steady state: the defining property of
            // the answer is that dy/dt vanishes. Two things read it afterwards
            // and both were getting the t0 derivative -- WriteRestartFile
            // (Solver.cpp), so a restart resumed from a state whose y was the
            // steady one and whose y' was not, and writeDiagnostics, which a
            // physics case is entitled to differentiate. Measured before the
            // fix on AdjointPoster: ||dYdt|| = 103.4 at convergence.
            //
            // Zeroed here rather than at either reader, because integrate()
            // ends with its own setJacEvalY(Y, dYdt) (Solver.cpp) -- so the
            // zero setJacEvalY just put in dydtJac was overwritten on the way
            // out with the stale value anyway. Fixing the vector is what makes
            // all three agree.
            N_VConst(0.0, dYdt);

            // Accepted by construction: the loop only reaches here with
            // Fnow < steady_state_tol, and Fprev is at least the tolerance or
            // the early return above would have taken it.
            closeRecord(Fnow, true);

            std::println("  converged: ||F|| = {:g} after {} continuation steps.",
                         Fnow, step + 1);
            finish("converged", step + 1, rejected, SteadyOutcome::Converged, Fnow);
            return;
        }

        // Closed here, before Fprev moves: "accepted" is the same test the
        // branch below makes, and taking it after the assignment would record
        // every step as accepted.
        closeRecord(Fnow, Fnow < Fprev);

        if (Fnow < Fprev)
        {
            // Switched Evolution Relaxation, with a floor on the growth that SER
            // on its own badly needs: the ratio is only as large as the residual
            // reduction, and the residual reduction is only as large as dt
            // allows, so a conservative dt0 is self-perpetuating. Measured on
            // Park's benchmark from dt0 = 1e-2, plain SER grew dt by 4% a step
            // and took 62 continuation steps; doubling on any step that made
            // progress brings that to 15, and costs nothing in safety because a
            // step that fails is rejected outright below.
            //
            // Both numbers are configurable -- PseudoTransientSERRate and
            // PseudoTransientSERFloor -- because what they trade off is
            // problem-dependent: the measurement above is Park's, and
            // Shestakov's degenerate flux is the case where growing dt fast is
            // exactly what makes the inner solve start rejecting steps.
            // Defaults 1.0 and 2.0, which is what this line has always done.
            if (std::isfinite(ptcStep))
            {
                // pow(x, 1.0) is exact for the default, so the ordinary path is
                // bit for bit what the plain ratio gave.
                const double growth = ptcSERRate == 1.0
                                          ? Fprev / Fnow
                                          : std::pow(Fprev / Fnow, ptcSERRate);
                ptcStep *= std::max(growth, ptcSERFloor);
                if (ptcStep > ptcMaxStep)
                    ptcStep = ptcMaxStep;

                if (writeDatFile)
                {
				          print(out0, ptcStep, nOut, true);
                }

            }
            Fprev = Fnow;
        }
        else
        {
            // Rejected. Put the state back and damp hard: an accepted step is
            // the only thing that may move Y, so a bad dt costs one solve rather
            // than corrupting the iterate. In Newton mode there is no dt to
            // damp, so drop to a finite one and continue as pseudo-transient --
            // which is the honest thing to do when the undamped step failed.
            N_VScale(1.0, uPrev, Y);
            tauAtY = false;
            ptcStep = std::isfinite(ptcStep) ? ptcStep * 0.25 : fallback;
            ++rejected;
            logmsg<LOG_LEVEL::PDEBUG>("Rejected steps: {}, Max rejected steps: {}", rejected, maxRejectedSteps);
        }
        // A budget, not a failure: the solve stops and returns OutOfSteps with
        // the last accepted state in Y, which is often a usable answer -- a
        // residual stalled just above a tolerance at its round-off floor rejects
        // step after step without the state being wrong. So it returns rather
        // than throws, and the run goes on to write that state; a sliced solve
        // can resume it. This step's record is already closed, so step + 1 of
        // them were taken.
        if (rejected > maxRejectedSteps)
        {
            finish("stopped: MaxRejectedSteps reached", step + 1, rejected,
                   SteadyOutcome::OutOfSteps, Fprev);
            logmsg<LOG_LEVEL::WARNING>(
                "Steady solve stopped after {} rejected continuation steps "
                "(MaxRejectedSteps = {}) with ||F|| = {:g} against a tolerance of {:g}; "
                "the last accepted state is the result.{}",
                rejected, maxRejectedSteps, Fprev, steady_state_tol,
                boundRejectionNote(boundRejections0));
            return;
        }
    }

    finish("FAILED: ran out of continuation steps", step, rejected,
           SteadyOutcome::OutOfSteps, Fprev);

    throw std::runtime_error(std::format(
        "Steady solve did not converge in {} continuation steps: ||F|| = {:g} "
        "against a tolerance of {:g}, with dt = {:g}. The residual is not "
        "falling; SteadyStateSolver = \"TimeMarch\" is the fallback.{}",
        maxContinuationSteps, Fprev, steady_state_tol, ptcStep,
        boundRejectionNote(boundRejections0)));
}

// The NewtonStep path: IDA's corrector test on the undamped Newton correction,
// reached by Kelley and Keyes's pseudo-transient continuation.
//
// Each damped continuation step is one Newton iteration from Y at the step's
// dt, accepted as it stands. Only an *undamped* solve -- dt = infinity, iterated
// until the test passes -- can end the run, because at a finite dt the
// correction is (J0 + M/dt)^-1 F, and a small enough dt makes it small whatever
// F is: the damping hides exactly the slow modes (a density whose flux
// vanishes) that the test exists to see. So once a damped step has stopped
// moving the state, an undamped solve is attempted from it; if it converges the
// solve is done, and if not the state is put back and continuation carries on.
//
// The SER schedule reads the steady residual, which costs nothing here: the
// first evaluation of every solve is at ycor = 0, where the damping term is
// identically zero. It is therefore known at the *start* of a step, and the
// growth applied after accepted step n is the reduction step n-1 achieved --
// one step behind. The floor applies to a step that reduced the residual, and
// one that raised it shrinks dt by the same ratio.
void SystemSolver::solveSteadyStateNewtonStep(bool resume)
{
    const bool objectiveTest = steadyTest == SteadyTest::Objective;
    const bool fluxTest = steadyTest == SteadyTest::FluxBalance;
    if (objectiveTest)
        checkObjectiveTest();
    if (fluxTest)
        checkFluxBalanceTest();
    if (!resume)
        resetFluxBalance();

    allocateSteadyScratch();
    allocateNewtonStepScratch();

    const double fallback = (dt0 > 0.0) ? dt0 : dt;
    if (!(resume && ptcStep > 0.0))
    {
        ptcStep = (steadyMode == SteadyMode::Newton)
                      ? std::numeric_limits<double>::infinity()
                      : (ptcInitialStep > 0.0 ? ptcInitialStep : fallback);
        nsFprev = std::numeric_limits<double>::quiet_NaN();
        nsNextUndampedDt = 0.0;
        nsUndampedCorrectionLimit = std::numeric_limits<double>::infinity();
        // Undamped from the start in Newton mode; otherwise when a damped step
        // asks for it.
        nsUndampedNext = !std::isfinite(ptcStep);
        nsLambda = 1.0;
        nsCalmSteps = 0;
        nsHaveDprev = false;
        nsHaveLastGood = false;
    }

    if (!(ptcStep > 0.0))
        throw std::runtime_error(
            "Pseudo-transient continuation needs a positive initial step and "
            "could not find one: set PseudoTransientInitialStep, initialTimestep "
            "or delta_t.");

    N_VScale(1.0, Y, uPrev);

    bool tauAtY = false;
    auto refreshTau = [&]()
    {
        DGSoln Yh(nVars, grid, k, N_VGetArrayPointer(Y), nScalars, nAux, nField);
        freezeTauAt(Yh, t0);
        tauAtY = true;
    };

    SteadyStats stats;
    const long residualEvals0 = nResidualEvals, jacBuilds0 = nJacBuilds,
               jacSolves0 = nJacSolves, adjointSolves0 = nAdjointSolves;
    steadyStepStats.clear();
    steadyOutcome = SteadyOutcome::NotRun;
    checkSteadyStartWithinBounds();
    const long boundRejections0 = nBoundRejections;

    auto finish = [&](std::string_view outcome, int steps, int rejected, SteadyOutcome why)
    {
        steadyOutcome = why;
        if (estimateObjectiveOnFinish)
            objectiveEstimate = estimateObjective();

        stats.steps = steps;
        stats.rejected = rejected;
        // Before the counters are differenced, so its sweep is in the stats.
        stats.residualNorm = why == SteadyOutcome::SolverFailed
                                 ? std::numeric_limits<double>::quiet_NaN()
                                 : finalResidualNorm();
        if (why != SteadyOutcome::SolverFailed)
            finishFluxBalance(stats);
        stats.residualEvals = nResidualEvals - residualEvals0;
        stats.jacBuilds = nJacBuilds - jacBuilds0;
        stats.jacSolves = nJacSolves - jacSolves0;
        stats.adjointSolves = nAdjointSolves - adjointSolves0;
        steadyStats = stats;
        reportSteadyStats(outcome, stats);
        if (estimateObjectiveOnFinish)
            reportObjectiveEstimate(objectiveEstimate);
    };

    if (objectiveTest)
        std::println("Steady solve: {} on {} cells at k = {}, Objective test on {} objective(s), "
                     "algebraic share {:g} of ObjectiveTolerance",
                     steadyMode == SteadyMode::Newton ? "Newton" : "PseudoTransient", nCells, k,
                     adjointProblem->getNg(), objectiveBudgetAlgebraic);
    else if (fluxTest)
        std::println("Steady solve: {} on {} cells at k = {}, FluxBalance test at {:g}",
                     steadyMode == SteadyMode::Newton ? "Newton" : "PseudoTransient", nCells, k,
                     *std::min_element(fluxBalanceTol.begin(), fluxBalanceTol.end()));
    else
        std::println("Steady solve: {} on {} cells at k = {}, NewtonStep test at {:g}",
                     steadyMode == SteadyMode::Newton ? "Newton" : "PseudoTransient",
                     nCells, k, steadyStepTol);
    std::println("  dt = {:g}, SER rate {:g}, floor {:g}, max step {:g}",
                 ptcStep, ptcSERRate, ptcSERFloor, ptcMaxStep);

    // ||F|| is the steady residual at the start of the step; |d1| and |d| the
    // step's first and last corrections, and ss|d| the tested quantity, all
    // WRMS in the error weights. Under the objective test the tested quantity
    // is "obj", max |z^T F| / tolerance, after them; under the flux balance test
    // "balance", max |r| / target at the last state judged.
    if (steadyStepDiagnostics)
        std::println("  {:>4}  {:>10}  {:>10}  {:>5}  {:>5}  {:>5}  {:>6}  {:>10}  {:>10}  {}{}",
                     "step", "dt", "||F||", "iters", "res", "jac", "solves", "|d1|",
                     "ss|d|",
                     objectiveTest ? std::format("{:>10}  ", "obj")
                     : fluxTest    ? std::format("{:>10}  ", "balance")
                                   : "",
                     "outcome");

    int step = 0;
    unsigned int rejected = 0;
    for (; step < maxContinuationSteps; ++step)
    {
        SteadyStepStats rec;
        rec.step = step;
        rec.undamped = nsUndampedNext;
        rec.dt = nsUndampedNext ? std::numeric_limits<double>::infinity() : ptcStep;
        const long stepResidualEvals0 = nResidualEvals, stepJacBuilds0 = nJacBuilds,
                   stepJacSolves0 = nJacSolves, stepAdjointSolves0 = nAdjointSolves,
                   stepLimited0 = nLimitedCorrections, stepShortened0 = nShortenedSteps;
        nlsMinStepFactor = 1.0;

        auto closeRecord = [&](bool accepted, std::string_view outcome)
        {
            rec.accepted = accepted;
            rec.residualEvals = nResidualEvals - stepResidualEvals0;
            rec.jacBuilds = nJacBuilds - stepJacBuilds0;
            rec.jacSolves = nJacSolves - stepJacSolves0;
            rec.adjointSolves = nAdjointSolves - stepAdjointSolves0;
            rec.limitedCorrections = nLimitedCorrections - stepLimited0;
            rec.shortenedSteps = nShortenedSteps - stepShortened0;
            rec.smallestStepFactor = nlsMinStepFactor;
            stats.add(rec);
            steadyStepStats.push_back(rec);
            // The states it was judged on are not on the solve's path any more.
            if (fluxTest && !accepted)
                clearFluxHistory();
            if (steadyStepDiagnostics)
                std::println("  {:>4}  {:>10.3e}  {:>10.3e}  {:>5}  {:>5}  {:>5}  {:>6}  {:>10.3e}  {:>10.3e}  {}{}{}{}",
                             rec.step, rec.dt, rec.residualNorm, rec.newtonIters,
                             rec.residualEvals, rec.jacBuilds, rec.jacSolves,
                             rec.firstCorrection, rec.correctionTest,
                             objectiveTest ? std::format("{:>10.3e}  ", rec.objectiveTest)
                             : fluxTest    ? std::format("{:>10.3e}  ", rec.fluxBalanceTest)
                                           : "",
                             outcome,
                             rec.limitedCorrections > 0
                                 ? std::format(" ({} limited)", rec.limitedCorrections)
                                 : std::string{},
                             rec.shortenedSteps > 0
                                 ? std::format(" ({} shortened, least factor {:.3g})", rec.shortenedSteps,
                                               rec.smallestStepFactor)
                                 : std::string{});
        };

        if (tauFrozenPerStep() && !tauAtY)
            refreshTau();

        // steadyResidual and steadyJacSetup damp with ptcStep, so an undamped
        // attempt from a damped continuation sets it to infinity for the solve
        // and puts it back afterwards.
        const double dampedStep = ptcStep;
        ptcStep = rec.dt;
        // IDA's divergence test for an undamped probe from a damped
        // continuation, whose failure should be cheap; none for a solve that is
        // the continuation itself (see NLS_RATEMAX).
        nlsStrictDivergence = rec.undamped && std::isfinite(dampedStep);
        nlsSingleIteration = !rec.undamped;
        int retval = 0;
        bool startThrew = false;
        try
        {
            retval = steadyNewtonSolve(rec);
        }
        catch (std::exception const &e)
        {
            ptcStep = dampedStep;
            // Thrown at the step's starting state, which the last damped step
            // produced: undo that step below rather than end the solve. With no
            // step to undo, the initial state itself is outside the case's
            // domain, and that is fatal.
            if (!(nlsStartThrew && nsHaveLastGood))
                throw;
            logmsg<LOG_LEVEL::WARNING>("The case threw at the state the last continuation step "
                                       "produced ({}); going back to the state before it.",
                                       e.what());
            startThrew = true;
        }
        catch (...)
        {
            ptcStep = dampedStep;
            throw;
        }
        ptcStep = dampedStep;

        // The step's starting state has no finite residual, or a finite one and
        // no finite correction -- most often a derivative the case returned
        // that is not finite (NonFiniteJacobian), sometimes a linear solve that
        // gave NaN: the last damped step was accepted before its result was
        // evaluated, and landed outside the case's domain. The physics'
        // derivatives do not depend on dt, so a smaller dt in place meets the
        // same ones, and the result cannot be retried from: go back to where
        // that step started, with a quarter of its dt.
        const bool noCorrection =
            !rec.undamped && retval > 0 && !std::isfinite(rec.firstCorrection);
        if ((startThrew || !std::isfinite(rec.residualNorm) || noCorrection) && nsHaveLastGood)
        {
            closeRecord(false, !noCorrection        ? "no residual at the last step's result: undone"
                               : nonFiniteJacobian ? "no finite Jacobian at the last step's result: undone"
                                                   : "no correction at the last step's result: undone");
            N_VScale(1.0, nsLastGood, Y);
            ptcStep = nsLastGoodDt * 0.25;
            nsFprev = nsLastGoodFprev;
            nsHaveLastGood = false;
            nsHaveDprev = false;
            nsCalmSteps = 0;
            nsUndampedNext = false;
            tauAtY = false;
            ++rejected;
            if (rejected > maxRejectedSteps)
            {
                finish("stopped: MaxRejectedSteps reached", step + 1, rejected,
                       SteadyOutcome::OutOfSteps);
                logmsg<LOG_LEVEL::WARNING>(
                    "Steady solve stopped after {} rejected continuation steps "
                    "(MaxRejectedSteps = {}); the last accepted state is the result.{}",
                    rejected, maxRejectedSteps, boundRejectionNote(boundRejections0));
                return;
            }
            continue;
        }

        // Negative is unrecoverable: a callback reported a failure it could not
        // turn into a damped retry.
        if (retval < 0)
        {
            closeRecord(false, std::format("FAILED ({})", retval));
            finish(std::format("FAILED: SUNNonlinSolSolve returned {}", retval), step + 1,
                   rejected, SteadyOutcome::SolverFailed);
            throw std::runtime_error(std::format(
                "Steady solve failed: the Newton solve returned {} at continuation step {} "
                "with dt = {:g}. Consider SteadyStateSolver = \"TimeMarch\", or a smaller "
                "PseudoTransientInitialStep.",
                retval, step, rec.dt));
        }

        const bool converged = (retval == SUN_SUCCESS);

        // Balanced at two states running, levelled off above the target, or
        // converged by NewtonStep's test, whose result is judged once here.
        if (fluxTest && converged && (rec.undamped || nlsFluxVerdict != FluxVerdict::Continue))
        {
            if (nlsFluxVerdict == FluxVerdict::Continue)
            {
                // The one state judged outside nlsSys, whose guard turns a throw
                // from the case into a failed step. Here there is no step left.
                try
                {
                    FluxBalance const &b = fluxBalanceHere(Y);
                    if (!b.model.allFinite() || !b.needed.allFinite())
                        throw std::runtime_error(describe(b) + ", which is not finite");
                    rec.fluxBalanceTest = b.test;
                }
                catch (std::exception const &e)
                {
                    closeRecord(false, "failed");
                    finish("failed: no flux balance at the converged state", step + 1, rejected,
                           SteadyOutcome::SolverFailed);
                    throw std::runtime_error(std::format(
                        "The steady solve converged, but the case could not be evaluated at the "
                        "cell faces to judge its flux balance: {}", e.what()));
                }
            }
            const bool met = nlsFluxVerdict == FluxVerdict::Pass ||
                             (nlsFluxVerdict == FluxVerdict::Continue && rec.fluxBalanceTest <= 1.0);
            stats.correctionNorm = rec.correctionNorm;
            stats.correctionTest = rec.correctionTest;
            closeRecord(true, met ? "converged" : "mesh-limited");
            N_VConst(0.0, ptcDYdt);
            setJacEvalY(Y, ptcDYdt);
            N_VConst(0.0, dYdt);
            std::println("  {} after {} steps.", met ? "converged" : "stopped: limited by the mesh",
                         step + 1);
            finish(met ? "converged" : "stopped: the mesh does not meet the flux balance asked for",
                   step + 1, rejected, met ? SteadyOutcome::Converged : SteadyOutcome::MeshLimited);
            if (!met)
                logmsg<LOG_LEVEL::WARNING>(
                    "The steady solve has gone as far as it can and its flux balance is {:g} times "
                    "FluxBalanceTolerance: {}. The rest is the mesh's error: refine it there, or "
                    "raise the degree.",
                    rec.fluxBalanceTest, describe(fluxBalanceHere(Y)));
            return;
        }

        // The objective test's verdict at the last undamped iteration, kept
        // whether or not it passed: a solve that ends short of its tolerance
        // reports how far short.
        if (objectiveTest && rec.undamped && nlsObjectiveError.size() > 0)
        {
            stats.objectiveTest = rec.objectiveTest;
            stats.objectiveError = nlsObjectiveError;
            stats.objectiveTolerance = nlsObjectiveTolerance;
        }

        if (converged && rec.undamped)
        {
            const bool stalled = nlsObjectiveStalled;
            stats.correctionNorm = rec.correctionNorm;
            stats.correctionTest = rec.correctionTest;
            closeRecord(true, stalled ? "stalled" : "converged");

            // As the Residual path: yJac is what outlives the solve, and dy/dt
            // vanishes at a steady state by definition.
            N_VConst(0.0, ptcDYdt);
            setJacEvalY(Y, ptcDYdt);
            N_VConst(0.0, dYdt);

            if (stalled)
            {
                std::println("  stalled: the correction reached round-off with max |z^T F| / "
                             "tolerance = {:g} after {} steps.",
                             rec.objectiveTest, step + 1);
                finish("stopped: the objective tolerance is below what the solve resolves",
                       step + 1, rejected, SteadyOutcome::Stalled);
                logmsg<LOG_LEVEL::WARNING>(
                    "Steady solve stalled: the Newton correction is at round-off, and the "
                    "estimated error in an objective is still {:g} times its tolerance. The "
                    "state is as converged as the solve can make it; an objective near zero "
                    "needs ObjectiveAbsoluteTolerance.",
                    rec.objectiveTest);
                return;
            }

            if (objectiveTest)
                std::println("  converged: max |z^T F| / tolerance = {:g} after {} steps.",
                             rec.objectiveTest, step + 1);
            else
                std::println("  converged: ss|d| = {:g} after {} steps.", rec.correctionTest,
                             step + 1);
            finish("converged", step + 1, rejected, SteadyOutcome::Converged);
            return;
        }

        if (converged)
        {
            // An accepted damped step: remember where it started, in case its
            // result turns out to have no residual (see nsLastGood).
            N_VScale(1.0, uPrev, nsLastGood);
            nsHaveLastGood = true;
            nsLastGoodDt = rec.dt;
            nsLastGoodFprev = nsFprev;

            // Y has moved, so a held tau is stale.
            closeRecord(true, rec.relaxation < 1.0
                                  ? std::format("accepted, step x {:g}", rec.relaxation)
                                  : std::string("accepted"));
            tauAtY = false;

            // SER, lagged a step: the residual at this step's start is the one
            // its Sys evaluated first. The floor applies to a step that reduced
            // the residual; one that raised it shrinks dt by the same rule,
            // which is what lets single-iteration steps be accepted as they
            // stand.
            const double Fnow = rec.residualNorm;
            double growth = ptcSERFloor;
            if (std::isfinite(nsFprev) && Fnow > 0.0)
            {
                const double ser = std::pow(nsFprev / Fnow, ptcSERRate);
                growth = Fnow <= nsFprev ? std::max(ser, ptcSERFloor) : ser;
            }
            nsFprev = Fnow;
            ptcStep = std::min(ptcStep * growth, ptcMaxStep);

            nsUndampedNext = (rec.firstCorrection <= UNDAMPED_ATTEMPT_CORRECTION ||
                            ptcStep >= ptcMaxStep) &&
                           ptcStep >= nsNextUndampedDt &&
                           !(rec.firstCorrection > nsUndampedCorrectionLimit);
            continue;
        }

        // Not converged. Y was never moved -- the solve iterates on its own
        // correction -- so there is nothing to put back.
        if (rec.undamped && std::isfinite(ptcStep))
        {
            // A probe from a damped continuation failed: carry on damped from
            // the same state and dt, and wait for dt to grow before probing
            // again -- or, where the cap stops it growing that far, for the
            // damped steps' correction to fall (UNDAMPED_ATTEMPT_CORRECTION).
            closeRecord(false, nlsBoundRejected ? "undamped attempt breaches a bound"
                                                : "undamped attempt failed");
            nsNextUndampedDt = ptcStep * UNDAMPED_ATTEMPT_BACKOFF;
            if (nsNextUndampedDt > ptcMaxStep)
            {
                nsNextUndampedDt = ptcMaxStep;
                nsUndampedCorrectionLimit =
                    std::min(UNDAMPED_ATTEMPT_CORRECTION,
                             nsUndampedCorrectionLimit / UNDAMPED_ATTEMPT_BACKOFF);
            }
            nsUndampedNext = false;
            continue;
        }

        // A rejected step. In Newton mode there is no dt to damp, so drop to a
        // finite one and continue as pseudo-transient, as the Residual path does.
        closeRecord(false, nlsBoundRejected    ? "result breaches a bound: rejected"
                           : nonFiniteJacobian ? "no finite Jacobian: rejected"
                                               : "rejected");
        ptcStep = std::isfinite(ptcStep) ? ptcStep * 0.25 : fallback;
        nsUndampedNext = false;
        ++rejected;
        if (rejected > maxRejectedSteps)
        {
            finish("stopped: MaxRejectedSteps reached", step + 1, rejected,
                   SteadyOutcome::OutOfSteps);
            logmsg<LOG_LEVEL::WARNING>(
                "Steady solve stopped after {} rejected continuation steps "
                "(MaxRejectedSteps = {}); the last accepted state is the result.{}",
                rejected, maxRejectedSteps, boundRejectionNote(boundRejections0));
            return;
        }
    }

    finish("FAILED: ran out of continuation steps", step, rejected, SteadyOutcome::OutOfSteps);
    if (objectiveTest)
        throw std::runtime_error(std::format(
            "Steady solve did not converge in {} continuation steps (Objective test; last "
            "max |z^T F| / tolerance {:g}), with dt = {:g}. SteadyStateSolver = \"TimeMarch\" "
            "is the fallback.{}",
            maxContinuationSteps, stats.objectiveTest, ptcStep, boundRejectionNote(boundRejections0)));
    if (fluxTest)
        throw std::runtime_error(std::format(
            "Steady solve did not converge in {} continuation steps (FluxBalance test; last "
            "max |r| / target {:g}), with dt = {:g}. SteadyStateSolver = \"TimeMarch\" is the "
            "fallback.{}",
            maxContinuationSteps, stats.fluxBalance.test, ptcStep,
            boundRejectionNote(boundRejections0)));
    throw std::runtime_error(std::format(
        "Steady solve did not converge in {} continuation steps (NewtonStep test at {:g}), "
        "with dt = {:g}. SteadyStateSolver = \"TimeMarch\" is the fallback.{}",
        maxContinuationSteps, steadyStepTol, ptcStep, boundRejectionNote(boundRejections0)));
}

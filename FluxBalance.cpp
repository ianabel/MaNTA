// The flux-balance measure, and the steady test built on it.
//
// In steady state the flux through a surface is fixed by the source between it
// and a surface where the flux is known. So at every cell face there are two
// values for it: the one balance needs, N, and the one the case's flux function
// gives for the computed profile, F. Their relative difference is an estimate of
// the relative error in F, with no unknown constant in it, whether what is left
// is the mesh's error or the solve's. docs/running.rst has the use of it and its
// measured range; docs/superpowers/specs/2026-12-28-flux-balance-test-design.md
// the argument.
//
// Everything here is in the sign of sigma_hat, the physical flux, for which the
// steady equation is d_x sigma_hat = -S.

#include "SystemSolver.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>

namespace
{
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

// Below this fraction of the source passing through it, a variable's needed flux
// is zero to round-off everywhere.
constexpr double NO_FLUX = 1.0e-12;

// The levelled-off rule: the largest change in a face's ratio, against the
// largest ratio, and the least contraction of the Newton correction.
constexpr double LEVEL_CHANGE = 0.1;
constexpr double LEVEL_CONTRACTION = 0.5;

bool sameState(std::vector<double> const &a, N_Vector b)
{
    const double *p = N_VGetArrayPointer(b);
    return !a.empty() && static_cast<sunindextype>(a.size()) == N_VGetLength(b) &&
           std::equal(a.begin(), a.end(), p);
}

void keepState(std::vector<double> &a, N_Vector b)
{
    const double *p = N_VGetArrayPointer(b);
    a.assign(p, p + N_VGetLength(b));
}
} // namespace

void SystemSolver::setFluxBalanceTolerance(std::vector<double> tol)
{
    if (tol.empty())
        throw std::logic_error("FluxBalanceTolerance needs at least one value.");
    for (double x : tol)
        if (!(x > 0.0) || !std::isfinite(x))
            throw std::logic_error(
                std::format("FluxBalanceTolerance must be finite and positive; got {:g}.", x));
    fluxBalanceTol = std::move(tol);
}

void SystemSolver::setFluxBalanceFloor(double floor)
{
    if (!(floor > 0.0) || !(floor <= 1.0))
        throw std::logic_error(std::format(
            "FluxBalanceFloor is a fraction of a variable's largest needed flux, in (0, 1]; got {:g}.",
            floor));
    fluxBalanceFloor = floor;
}

void SystemSolver::checkFluxBalanceTest() const
{
    if (fluxBalanceTol.empty())
        throw std::invalid_argument(
            "SteadyStateTest = \"FluxBalance\" needs FluxBalanceTolerance: the relative "
            "difference allowed between the flux balance needs and the flux the model gives.");
    if (fluxBalanceTol.size() != 1 && static_cast<Index>(fluxBalanceTol.size()) != nVars)
        throw std::invalid_argument(std::format(
            "FluxBalanceTolerance gives {} values for {} variables: give one value for all of "
            "them or one each.",
            fluxBalanceTol.size(), nVars));
    if (nScalars > 0)
        throw std::invalid_argument(
            "SteadyStateTest = \"FluxBalance\" cannot stop a solve with global scalars: the "
            "flux balance does not see their equations converge. MeasureFluxBalance reports it.");
    if (fieldModel)
        throw std::invalid_argument(
            "SteadyStateTest = \"FluxBalance\" cannot stop a solve with a FieldModel: the flux "
            "balance does not see the field's equations converge. MeasureFluxBalance reports it.");
}

SystemSolver::FluxAnchor SystemSolver::fluxAnchor(Index var, BoundarySide side) const
{
    const BoundaryCondition bc =
        side == BoundarySide::Lower ? effectiveLowerBoundary(var) : effectiveUpperBoundary(var);
    if (bc.kind != BoundaryKind::Mixed || bc.a != 0.0)
        return FluxAnchor::None;
    if (bc.b == 0.0 && bc.d != 0.0)
        return FluxAnchor::Flux;
    if (bc.b != 0.0 && bc.d == 0.0)
        return FluxAnchor::Gradient;
    return FluxAnchor::None;
}

std::optional<BoundarySide> SystemSolver::fluxAnchorSide(Index var) const
{
    for (BoundarySide side : {BoundarySide::Lower, BoundarySide::Upper})
        if (fluxAnchor(var, side) != FluxAnchor::None)
            return side;
    return std::nullopt;
}

std::vector<BoundarySide> SystemSolver::gradientAnchorSides() const
{
    std::vector<BoundarySide> out;
    for (BoundarySide side : {BoundarySide::Lower, BoundarySide::Upper})
        for (Index v = 0; v < nVars; ++v)
            if (fluxAnchorSide(v) == side && fluxAnchor(v, side) == FluxAnchor::Gradient)
            {
                out.push_back(side);
                break;
            }
    return out;
}

void SystemSolver::keepFluxSources(N_Vector Y, N_Vector dYdt, std::vector<Values> const &sources)
{
    // The balance is of a steady state, so a source evaluated with a du/dt in it
    // is not one to keep.
    if (N_VMaxNorm(dYdt) != 0.0)
    {
        fluxSourceState.clear();
        return;
    }
    const Index per = superconvergent ? k + 2 : k + 1;
    fluxSources.resize(nVars, nCells);
    for (Index i = 0; i < static_cast<Index>(nCells); ++i)
    {
        // The rule that pairs the source with the test function 1, so this is
        // the integral the u rows balance the numerical flux against.
        const Vector w = superconvergent ? Vector(postprocessor->starWeights(i))
                                         : Vector(y.getBasis().getIntegrationWeights(grid[i]));
        for (Index v = 0; v < nVars; ++v)
            fluxSources(v, i) = w.dot(sources[v].segment(i * per, per));
    }
    keepState(fluxSourceState, Y);
    fluxSourceNorm = NaN; // until residual() has assembled it
}

bool SystemSolver::fluxSourcesAt(N_Vector Yvec) const
{
    return sameState(fluxSourceState, Yvec);
}

SystemSolver::FluxBalance SystemSolver::fluxBalanceAt(N_Vector Yvec, Time tEval)
{
    if (!fluxSourcesAt(Yvec))
    {
        allocateSteadyScratch();
        N_VConst(0.0, ptcDYdt);
        residual(tEval, Yvec, ptcDYdt, res);
    }

    const DGSoln Y(nVars, grid, k, N_VGetArrayPointer(Yvec), nScalars, nAux, nField);
    const Index nc = nCells, nFaces = 2 * nc;
    FaceStates faces = faceStates(Y, tEval);
    // The case is never handed a negative value of a NonNegative variable, and no
    // bound constrains the trace (clampForPhysics does this at the nodes).
    for (Index v : clampedVars)
    {
        auto u = faces.states.Variable().row(v);
        u = u.cwiseMax(0.0).eval();
    }
    const PhysicsOutput atFaces = problem->ComputePhysics(faces.states, faces.points, tEval);

    // The flux where an anchoring end fixes the gradient: the case's own flux at
    // the datum, in place of the cell's q there. One point per such end.
    Matrix anchorFlux = Matrix::Zero(nVars, 2);
    if (const std::vector<BoundarySide> sides = gradientAnchorSides(); !sides.empty())
    {
        GlobalState ends(sides.size(), 0, nVars, nScalars, nAux, nGeom);
        std::vector<Position> points;
        for (size_t s = 0; s < sides.size(); ++s)
        {
            const Index p = sides[s] == BoundarySide::Lower ? 0 : nFaces - 1;
            State st = faces.states[p];
            for (Index v = 0; v < nVars; ++v)
                if (fluxAnchor(v, sides[s]) == FluxAnchor::Gradient)
                {
                    const BoundaryCondition bc = sides[s] == BoundarySide::Lower
                                                     ? effectiveLowerBoundary(v)
                                                     : effectiveUpperBoundary(v);
                    st.q(v) = boundaryDatum(v, sides[s], tEval) / bc.b;
                }
            ends.setWithState(s, st);
            points.push_back(faces.points[p]);
        }
        const PhysicsOutput atEnds = problem->ComputePhysics(ends, points, tEval);
        for (size_t s = 0; s < sides.size(); ++s)
            for (Index v = 0; v < nVars; ++v)
                anchorFlux(v, sides[s] == BoundarySide::Lower ? 0 : 1) = atEnds[0][v](s);
    }

    FluxBalance out;
    out.points = faces.points;
    out.needed.resize(nVars, nFaces);
    out.model.resize(nVars, nFaces);
    out.ratio.resize(nVars, nFaces);
    out.value = 0.0;
    double worst = -1.0;

    for (Index v = 0; v < nVars; ++v)
    {
        const std::optional<BoundarySide> anchor = fluxAnchorSide(v);
        const double total = fluxSources.row(v).sum();
        auto known = [&](BoundarySide side)
        {
            if (fluxAnchor(v, side) == FluxAnchor::Gradient)
                return anchorFlux(v, side == BoundarySide::Lower ? 0 : 1);
            const BoundaryCondition bc =
                side == BoundarySide::Lower ? effectiveLowerBoundary(v) : effectiveUpperBoundary(v);
            // d multiplies the stored sigma, which is -sigma_hat.
            return -boundaryDatum(v, side, tEval) / bc.d;
        };

        double N;
        if (anchor == BoundarySide::Lower)
            N = known(BoundarySide::Lower);
        else if (anchor == BoundarySide::Upper)
            N = known(BoundarySide::Upper) + total;
        else
        {
            // Neither end gives the flux: the scheme's own, sigma n + tau (u -
            // lambda) with n = -1.
            const double u = Y.u(v)(grid.lowerBoundary(), grid[0]);
            const double sigma = Y.sigma(v)(grid.lowerBoundary(), grid[0]);
            N = -(sigma - tauRes(v, 0) * (u - faces.states[0].u(v)));
        }

        const double through = std::abs(N) + fluxSources.row(v).cwiseAbs().sum();
        for (Index i = 0; i < nc; ++i)
        {
            out.needed(v, 2 * i) = N;
            N -= fluxSources(v, i);
            out.needed(v, 2 * i + 1) = N;
        }
        for (Index p = 0; p < nFaces; ++p)
            out.model(v, p) = atFaces[0][v](p);

        const double peak = out.needed.row(v).cwiseAbs().maxCoeff();
        // Without an anchor the needed flux is itself a number the solve computed,
        // so where there is none it is noise and not zero: the variable's absolute
        // tolerance is then the least flux to be relative to.
        const double absTol = atol[atol.size() == 1 ? 0 : v];
        const double least = std::max(fluxBalanceFloor * peak, anchor ? 0.0 : absTol);
        if (anchor && peak <= NO_FLUX * through)
        {
            // Nothing for the ratio to be relative to. A flux inside the run's
            // absolute tolerance for this variable is none.
            for (Index p = 0; p < nFaces; ++p)
                out.ratio(v, p) = std::abs(out.model(v, p)) <= absTol
                                      ? 0.0
                                      : std::numeric_limits<double>::infinity();
        }
        else
            for (Index p = 0; p < nFaces; ++p)
                out.ratio(v, p) =
                    (out.needed(v, p) - out.model(v, p)) /
                    std::max(std::abs(out.needed(v, p)), least);

        for (Index p = 0; p < nFaces; ++p)
        {
            const double r = std::abs(out.ratio(v, p)), scaled = r / fluxBalanceTarget(v);
            // Written so that a NaN is the worst there is, and stays so.
            if (!std::isnan(out.value) && !(r <= out.value))
                out.value = r;
            if (!std::isnan(worst) && !(scaled <= worst))
            {
                worst = scaled;
                out.variable = v;
                out.point = p;
            }
        }
    }
    out.test = fluxBalanceTol.empty() ? NaN : worst;
    out.valid = true;
    return out;
}

double SystemSolver::fluxBalanceTarget(Index var) const
{
    if (fluxBalanceTol.empty())
        return 1.0;
    return fluxBalanceTol[fluxBalanceTol.size() == 1 ? 0 : var];
}

SystemSolver::FluxBalance const &SystemSolver::fluxBalanceHere(N_Vector Yvec)
{
    if (!fbNow.valid || !sameState(fbState, Yvec))
    {
        fbNow = FluxBalance{};
        fbJudged = false;
        fbNow = fluxBalanceAt(Yvec, t0);
        keepState(fbState, Yvec);
    }
    return fbNow;
}

void SystemSolver::finishFluxBalance(SteadyStats &stats)
{
    if (!fluxBalanceWanted())
        return;
    try
    {
        stats.fluxBalance = fluxBalanceHere(Y);
    }
    catch (std::exception const &e)
    {
        // A diagnostic, like finalResidualNorm: it does not replace the solve's
        // own outcome.
        logmsg<LOG_LEVEL::WARNING>("No flux balance at the state the steady solve ended on: {}", e.what());
        return;
    }
    if (std::isnan(stats.fluxBalance.value))
        return;
    std::println("  flux balance: {}", describe(stats.fluxBalance));
}

std::string SystemSolver::describe(FluxBalance const &b) const
{
    const Index v = b.variable, p = b.point;
    const std::string name = problem->getVariableName(v);
    if (std::isinf(b.ratio(v, p)))
        return std::format("no flux of {} is needed anywhere, and the model gives {:.3g} at x = {:g}, "
                           "above its absolute tolerance",
                           name, b.model(v, p), b.points[p]);
    return std::format("off by {:.3g}, worst for {} at x = {:g} (needed {:.4g}, model {:.4g})",
                       std::abs(b.ratio(v, p)), name, b.points[p], b.needed(v, p), b.model(v, p));
}

void SystemSolver::clearFluxHistory()
{
    fbPasses = fbLevel = 0;
    fbJudged = false;
    fbPrevScaled.resize(0, 0);
    fbPrevAux.resize(0, 0);
    fbPrevCorrection = NaN;
}

void SystemSolver::resetFluxBalance()
{
    clearFluxHistory();
    fbNow = FluxBalance{};
    fbState.clear();
    fluxSourceState.clear();
}

// Called by nlsSys with the residual at nlsU just evaluated. `atStart` is a
// step's starting state, which no undamped correction of this solve produced.
SystemSolver::FluxVerdict SystemSolver::judgeFluxBalance(bool atStart)
{
    // The state judged last, met again: SUNNonlinSol evaluates a solve's start
    // twice when it retries. One state is one pass.
    if (fbJudged && sameState(fbState, nlsU))
        return FluxVerdict::Continue;

    // The faces are points no residual evaluates, so a case can fail there at an
    // iterate the solve is right to go on from. Such a state is not judged, and
    // the solve reports the failure if the converged state has it too.
    try
    {
        fluxBalanceHere(nlsU);
    }
    catch (std::exception const &)
    {
        clearFluxHistory();
        return FluxVerdict::Continue;
    }
    FluxBalance const &b = fbNow;
    fbJudged = true;

    Matrix scaled = b.ratio;
    double target = std::numeric_limits<double>::infinity();
    for (Index v = 0; v < nVars; ++v)
    {
        scaled.row(v) /= fluxBalanceTarget(v);
        target = std::min(target, fluxBalanceTarget(v));
    }

    // The ratio does not see G_j = 0 converge, so a pass also asks that the last
    // change in each auxiliary variable is within the target.
    const DGSoln U(nVars, grid, k, N_VGetArrayPointer(nlsU), nScalars, nAux, nField);
    Matrix aux(nAux, nCells * (k + 1));
    for (Index a = 0; a < nAux; ++a)
        for (Index i = 0; i < static_cast<Index>(nCells); ++i)
            aux.block(a, i * (k + 1), 1, k + 1) = U.Aux(a).getCoeff(i).second.transpose();
    bool auxSettled = nAux == 0 || fbPrevAux.size() > 0;
    if (nAux > 0 && auxSettled)
        for (Index a = 0; a < nAux; ++a)
            if (!((aux.row(a) - fbPrevAux.row(a)).cwiseAbs().maxCoeff() <=
                  target * aux.row(a).cwiseAbs().maxCoeff()))
                auxSettled = false;

    // Nor does it see the case's flux inside the cells, where a NaN would be the
    // residual's.
    fbPasses = b.test <= 1.0 && auxSettled && std::isfinite(fluxSourceNorm) ? fbPasses + 1 : 0;

    // Levelled off: judged on whole undamped corrections alone, and only while
    // they contract, since a small dt, a guard or a slow solve also leaves the
    // ratio where it was.
    if (atStart || nlsSingleIteration)
    {
        fbLevel = 0;
        fbPrevCorrection = NaN;
    }
    else
    {
        double change = 0.0, largest = 0.0;
        if (fbPrevScaled.size() > 0)
            for (Index v = 0; v < nVars; ++v)
            {
                // Every variable has to have stopped changing, against the
                // largest still above its target.
                const double r = scaled.row(v).cwiseAbs().maxCoeff();
                const double d = (scaled.row(v) - fbPrevScaled.row(v)).cwiseAbs().maxCoeff();
                if (!(d <= change))
                    change = d;
                if (!(r <= 1.0) && !(r <= largest))
                    largest = r;
            }
        const bool level = !nlsStepModified && fbPrevScaled.size() > 0 && largest > 0.0 &&
                           nlsLastNorm <= LEVEL_CONTRACTION * fbPrevCorrection &&
                           change <= LEVEL_CHANGE * largest;
        fbLevel = level ? fbLevel + 1 : 0;
        fbPrevCorrection = nlsStepModified ? NaN : nlsLastNorm;
    }

    fbPrevScaled = std::move(scaled);
    fbPrevAux = std::move(aux);

    if (fbPasses >= 2)
        return FluxVerdict::Pass;
    if (fbLevel >= 2)
        return FluxVerdict::MeshLimited;
    return FluxVerdict::Continue;
}

// A Dirichlet datum that reads the geometry at its own face.
//
// The case this exists for is a mirror's wall density, g_D = V'(x_wall) n_wall:
// a boundary value that is a function of the field, so the first and last
// cells' Dirichlet rows acquire a dependence on psi that A1 did not carry.
//
// What is pinned here, and what each check would miss without the others:
//
//  * That the hook is handed the geometry at its *own* face, at every tier --
//    not the other end's, and not the geometry at some nearby node. The two
//    ends of the manufactured field differ (1 + psi against 1 - psi), so a
//    swapped pair is a wrong number rather than a coincidence.
//  * That the datum reaches the solution: the reported trace at a Dirichlet
//    face is the datum itself, to round-off, and the interior profile follows
//    the closed form. The family's history is that a boundary datum checked
//    only by a convergence rate is not checked at all -- a datum wrong by a
//    constant factor converges beautifully to the wrong function -- so each
//    end is fixed by closed form first, and the rate comes after.
//  * The negative control: the same case with a datum that ignores the
//    geometry, which must miss the closed form by O(g - 1).
//  * The coupled Jacobian's new boundary entries, against a finite difference
//    of the residual, with the entries zeroed as the control. A missing block
//    there costs Newton iterations and nothing else, so only this sees it.
//  * The same, for a datum on a Neumann, Mixed or linear general end, whose
//    term is a *trace*-row block (A1_trace, ReducedBlocks::boundaryTraceAg)
//    rather than a cell-row one. Each end again has a closed form of its own
//    first, and the coupled Jacobian's new block is checked against a finite
//    difference with the block zeroed as the control. These were refused
//    outright until the blocks existed.
//  * The one refusal that is left: a tier-1 adjoint, whose transposed coupling
//    variable has no room for the two faces.
//  * The adjoint, whose boundary term is A1^T's -- the cell half by wholesale
//    transposition, the trace half transposed beside it.
#include <boost/test/unit_test.hpp>

#include <Eigen/Core>
#include <Eigen/Dense>

#include "CapturedOutput.hpp"
#include "FiniteDifferenceJacobian.hpp"
#include "ManufacturedFields.hpp"
#include "../../FieldModelEquilibrium.hpp"
#include "../../AdjointProblem.hpp"
#include "../../SystemSolver.hpp"
#include "../../Types.hpp"

#include <boost/math/quadrature/gauss.hpp>
#include <nvector/nvector_serial.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace
{

using std::numbers::pi;

/// ManufacturedField's geometry: g(x; psi) = 1 + psi cos(pi x). At the two ends
/// of [0, 1] that is 1 + psi and 1 - psi, which is why a datum handed the wrong
/// face fails rather than passing by symmetry.
double closedFormGeometry(double psi, Position x) { return 1.0 + psi * std::cos(pi * x); }

// --------------------------------------------------------------- the case --
//
// One variable, Dirichlet at both ends, pure diffusion with no source:
//
//     sigma_hat = q,   S = 0,   g_D(side, t) = (1 + t) * geometry(x_wall)
//
// so the steady solution is the straight line between the two data, and each
// end's datum is a different function of psi.
class GeometricBoundaryDiffusion : public TransportSystem
{
public:
    explicit GeometricBoundaryDiffusion(bool datumReadsGeometry = true,
                                        BoundaryCondition upperKind = BoundaryKind::Dirichlet)
        : TransportSystem({.variables = {{"u", "the diffused quantity", "", BoundaryKind::Dirichlet,
                                          upperKind}},
                           .readsGeometry = true,
                           .geometryDerivatives = GeometryDerivatives::Analytic,
                           .boundaryReadsGeometry = datumReadsGeometry}),
          readsGeometry(datumReadsGeometry)
    {
    }

    /// What one call to the datum hook was handed.
    struct Seen
    {
        Index var;
        BoundarySide side;
        Time t;
        double geometry; ///< slot 0, or NaN if the hook was handed none
    };
    mutable std::vector<Seen> calls;
    void forget() const { calls.clear(); }

    /// The geometry-free datum: what the case would do with no field at all,
    /// and the negative control the closed-form test compares against.
    static double bareDatum(BoundarySide side, Time t)
    {
        return (1.0 + t) * (side == BoundarySide::Lower ? 1.0 : 1.0);
    }

    Value LowerBoundary(Index, Time t) const override { return bareDatum(BoundarySide::Lower, t); }
    Value UpperBoundary(Index, Time t) const override { return bareDatum(BoundarySide::Upper, t); }

    Value BoundaryValue(Index i, BoundarySide side, Time t, GeometryView g) const override
    {
        const double geom = g.size() > 0 ? g(0) : std::numeric_limits<double>::quiet_NaN();
        calls.push_back({i, side, t, geom});
        if (!readsGeometry || g.size() == 0)
            return bareDatum(side, t);
        return (1.0 + t) * g(0);
    }

    // d(datum)/d(geometry slot 0) = 1 + t, the derivative of (1 + t) g.
    void dBoundaryValue_dGeometry(Index, BoundarySide, VectorRef out, Time t,
                                  GeometryView g) const override
    {
        if (!readsGeometry || g.size() == 0)
            return;
        out(0) = 1.0 + t;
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
    void dSources_dsigma(Index, VectorRef out, const State &, Position, Time) override { out.setZero(); }

    Value InitialValue(Index, Position x) const override { return 1.0 + 0.1 * std::sin(pi * x); }
    Value InitialDerivative(Index, Position x) const override { return 0.1 * pi * std::cos(pi * x); }

private:
    bool readsGeometry;
};

// ------------------------------------------------------------- the harness --

enum class Tier
{
    Field,      ///< tier 2: the model's psi is a solver unknown
    Consistent, ///< tier 0: the equilibrium is a black box
    Reduced,    ///< tier 1: coupled through the equilibrium's response
};

char const *tierName(Tier tier)
{
    switch (tier)
    {
    case Tier::Field:
        return "tier 2";
    case Tier::Consistent:
        return "tier 0";
    case Tier::Reduced:
        return "tier 1";
    }
    return "?";
}

void attach(SystemSolver &sys, std::shared_ptr<ManufacturedField> const &field, Tier tier)
{
    switch (tier)
    {
    case Tier::Field:
        sys.setFieldModel(field);
        return;
    case Tier::Consistent:
        sys.setEquilibriumModel(std::make_shared<FieldModelEquilibrium>(field, false),
                                SystemSolver::EquilibriumCoupling::Consistent);
        return;
    case Tier::Reduced:
        sys.setEquilibriumModel(std::make_shared<FieldModelEquilibrium>(field, false),
                                SystemSolver::EquilibriumCoupling::Reduced);
        return;
    }
}

/// Declaration order is load bearing, as in ScalarGeometryTests.cpp: the
/// destructor frees the N_Vectors before ~SystemSolver frees their SUNContext.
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

    std::unique_ptr<GeometricBoundaryDiffusion> problem;
    std::shared_ptr<ManufacturedField> field;
    std::unique_ptr<Grid> grid;
    std::unique_ptr<SystemSolver> sys;
    N_Vector Y = nullptr, dYdt = nullptr;
    double cj = 1.7, t = 0.0;
};

/// A solver at a state with psi pushed off its initial value, so nothing is
/// evaluated at a solution of its own row.
std::unique_ptr<Harness> atState(Tier tier, Index nCells = 4, Index k = 3, double psiOffset = 0.2,
                                 bool datumReadsGeometry = true,
                                 BoundaryCondition upperKind = BoundaryKind::Dirichlet)
{
    auto h = std::make_unique<Harness>();
    h->problem = std::make_unique<GeometricBoundaryDiffusion>(datumReadsGeometry, upperKind);
    h->field = std::make_shared<ManufacturedField>();
    h->grid = std::make_unique<Grid>(0.0, 1.0, nCells);
    h->sys = std::make_unique<SystemSolver>(*h->grid, k, h->problem.get());
    h->sys->setTau(0.75);
    h->sys->setInitialTime(h->t);
    attach(*h->sys, h->field, tier);
    h->sys->resetCoeffs();
    h->sys->initialiseMatrices();

    const size_t dof = h->sys->getSolution().getDoF();
    h->Y = N_VNew_Serial(dof, h->sys->ctx);
    h->dYdt = N_VClone(h->Y);
    N_VConst(0.0, h->Y);
    N_VConst(0.0, h->dYdt);
    h->sys->setInitialConditions(h->Y, h->dYdt);

    DGSoln yMap(h->sys->nVars, *h->grid, k, N_VGetArrayPointer(h->Y), h->sys->nScalars, h->sys->nAux,
                h->sys->getFieldDOF());
    for (Index m = 0; m < h->sys->getFieldDOF(); ++m)
        yMap.Field(m) += psiOffset;

    h->sys->setJacTime(h->t);
    h->sys->setAlpha(h->cj);
    h->sys->setJacEvalY(h->Y, h->dYdt);
    h->sys->updateBoundaryConditions(h->t);
    h->sys->updateMatricesForJacSolve();
    return h;
}

/// Manufacture an increment, push it through the finite-differenced J, and ask
/// the exact coupled solve to recover it. ScalarGeometryTests.cpp's, without
/// the scalars.
struct SolveReport
{
    double solutionError, residual;
};

SolveReport checkExactSolve(Harness &h, int trial = 0,
                            SystemSolver::FieldSolveMode mode = SystemSolver::FieldSolveMode::Exact)
{
    SystemSolver &sys = *h.sys;
    const Matrix J = fdjac::jacobian(sys, h.Y, h.dYdt, h.t, h.cj);
    const Index n = J.rows();

    // The Dirichlet trace unknowns: a zero row and a zero column of J, so a
    // null direction whose component the solve may return as anything.
    const std::vector<Index> dead = fdjac::undefinedRows(J);
    for (Index i : dead)
        BOOST_REQUIRE_EQUAL(J.col(i).cwiseAbs().maxCoeff(), 0.0);

    Vector dy(n);
    for (Index i = 0; i < n; ++i)
        dy(i) = std::sin(1.0 + static_cast<double>(i) * (trial + 1) * 0.7);
    for (Index i : dead)
        dy(i) = 0.0;
    const Vector g = J * dy;

    N_Vector gVec = N_VNew_Serial(n, sys.ctx), out = N_VClone(gVec);
    std::copy(g.data(), g.data() + n, N_VGetArrayPointer(gVec));
    N_VConst(0.0, out);
    sys.setFieldSolveMode(mode);
    sys.solveJacEq(gVec, out);

    Vector recovered = fdjac::toVector(out);
    for (Index i : dead)
        recovered(i) = 0.0;
    N_VDestroy(gVec);
    N_VDestroy(out);
    return {(recovered - dy).norm() / dy.norm(), fdjac::relativeResidual(J, recovered, g, dead)};
}

/// A mutable view over the harness's state vector: getSolution() is const, and
/// ApplyDirichletBCs writes the trace.
DGSoln stateOf(Harness const &h, Index k = 3)
{
    return DGSoln(h.sys->nVars, *h.grid, k, N_VGetArrayPointer(h.Y), h.sys->nScalars, h.sys->nAux,
                  h.sys->getFieldDOF());
}

/// psi at the harness's state: the model's own unknown at tier 2, and at tiers
/// 0 and 1 the value the equilibrium's row defines, Int u dx.
double psiAt(Harness const &h, Tier tier)
{
    DGSoln const &y = h.sys->getSolution();
    if (tier == Tier::Field)
        return y.Field(0);
    // Gauss-Legendre on the interpolant, which is exact at this degree. A
    // composite midpoint rule is not: it stood here first and was out by 1.8e-4
    // relative, which looked like a production error at the second decimal of
    // the tolerance and was the oracle.
    boost::math::quadrature::gauss<double, 20> gauss;
    double integral = 0.0;
    const Index cells = static_cast<Index>(h.grid->getNCells());
    for (Index i = 0; i < cells; ++i)
        integral += gauss.integrate([&](double x) -> double { return y.u(0)(x); }, (*h.grid)[i].x_l,
                                    (*h.grid)[i].x_u);
    return integral;
}

} // namespace

BOOST_AUTO_TEST_SUITE(boundary_geometry_tests)

// The plumbing, before anything is done with it: each end's datum is evaluated
// with the geometry at *that* end, at every tier. The two ends differ by 2 psi,
// so a hook handed the wrong face, or handed the geometry at a node near the
// face rather than at it, is a wrong number here rather than a near miss.
BOOST_AUTO_TEST_CASE(a_dirichlet_datum_is_handed_the_geometry_at_its_own_face)
{
    for (Tier tier : {Tier::Field, Tier::Consistent, Tier::Reduced})
        BOOST_TEST_CONTEXT(tierName(tier))
        {
            auto h = atState(tier);
            const double psi = psiAt(*h, tier);

            h->problem->forget();
            h->sys->updateBoundaryConditions(h->t);

            BOOST_TEST_REQUIRE(h->problem->calls.size() == 2u,
                               "the solver asked for " << h->problem->calls.size()
                                                       << " boundary data, not one per end");

            bool sawLower = false, sawUpper = false;
            for (auto const &c : h->problem->calls)
            {
                const Position x = c.side == BoundarySide::Lower ? 0.0 : 1.0;
                BOOST_TEST(c.geometry == closedFormGeometry(psi, x),
                           boost::test_tools::tolerance(1e-10));
                (c.side == BoundarySide::Lower ? sawLower : sawUpper) = true;
            }
            BOOST_TEST(sawLower);
            BOOST_TEST(sawUpper);
        }
}

// What the run reports at a Dirichlet face is the datum itself, not u_h's trace
// there, so this is the value a closed-form comparison and a restart both read.
// Checked against the closed form at each end separately -- the whole lesson of
// this family is that a boundary datum checked only by a convergence rate is
// not checked, because a datum wrong by a constant converges beautifully to the
// wrong function.
BOOST_AUTO_TEST_CASE(the_reported_trace_at_a_dirichlet_face_is_the_geometry_datum)
{
    for (Tier tier : {Tier::Field, Tier::Consistent, Tier::Reduced})
        BOOST_TEST_CONTEXT(tierName(tier))
        {
            auto h = atState(tier);
            const double psi = psiAt(*h, tier);
            const double tReport = 0.4;

            DGSoln Y = stateOf(*h);
            h->sys->ApplyDirichletBCs(Y, tReport);

            const Index nCells = static_cast<Index>(h->grid->getNCells());
            BOOST_TEST(Y.lambda(0)(0) == (1.0 + tReport) * closedFormGeometry(psi, 0.0),
                       boost::test_tools::tolerance(1e-10));
            BOOST_TEST(Y.lambda(0)(nCells) == (1.0 + tReport) * closedFormGeometry(psi, 1.0),
                       boost::test_tools::tolerance(1e-10));
        }
}

// The negative control for the two above: the same case with a datum that
// ignores the geometry is today's behaviour, and must miss by O(g - 1) -- psi
// at the lower end and -psi at the upper. Without this a datum that silently
// fell back to the geometry-free pair would pass nothing but this file's own
// arithmetic.
BOOST_AUTO_TEST_CASE(a_datum_that_ignores_the_geometry_misses_by_the_geometry)
{
    auto h = atState(Tier::Field, 4, 3, 0.2, /*datumReadsGeometry=*/false);
    const double psi = psiAt(*h, Tier::Field);
    const double tReport = 0.4;
    BOOST_TEST_REQUIRE(std::abs(psi) > 0.05, "the control needs a geometry that is not 1");

    DGSoln Y = stateOf(*h);
    h->sys->ApplyDirichletBCs(Y, tReport);

    const Index nCells = static_cast<Index>(h->grid->getNCells());
    BOOST_TEST(Y.lambda(0)(0) == 1.0 + tReport, boost::test_tools::tolerance(1e-12));
    BOOST_TEST(Y.lambda(0)(nCells) == 1.0 + tReport, boost::test_tools::tolerance(1e-12));

    // ... and that is a different answer from the geometry-reading one, by the
    // geometry's own departure from 1.
    BOOST_TEST(std::abs(Y.lambda(0)(0) - (1.0 + tReport) * closedFormGeometry(psi, 0.0)) >
               0.5 * std::abs(psi));
}

// The coupled Jacobian carries the datum's dependence on the field: a finite
// difference of the residual in psi (tier 2) or in the geometry (tier 1) moves
// the two boundary cells' rows through g_D, and the exact coupled solve has to
// recover the increment that produced it.
//
// The guard is specific. The *q* rows of A1 have been identically zero since
// A1 existed -- "the q rows and the trace rows have no geometry dependence" --
// and a Dirichlet datum is the one thing that writes them, through the
// < g_D, v . n > term of the first and last cells. So the q rows of
// A1_cellwise at the two boundary cells are this feature and nothing else:
// nonzero says the block was assembled, and zeroing them must cost the solve
// orders of magnitude.
BOOST_AUTO_TEST_CASE(the_boundary_geometry_coupling_matches_a_finite_difference)
{
    for (Tier tier : {Tier::Field, Tier::Reduced})
        BOOST_TEST_CONTEXT(tierName(tier))
        {
            auto h = atState(tier, 4, 3);
            SystemSolver &sys = *h->sys;
            const SolveReport coupled = checkExactSolve(*h);
            BOOST_TEST_MESSAGE(tierName(tier) << ": solution error " << coupled.solutionError
                                              << ", residual " << coupled.residual);
            BOOST_TEST(coupled.residual < 1e-6);
            BOOST_TEST(coupled.solutionError < 1e-6);

            // The block the check is seeing, and then without it.
            //
            // The two tiers are guarded differently because the datum's share
            // is isolated in different places. At tier 2 it is mixed into A1
            // with the physics, except in the q rows, which the physics never
            // writes -- so those rows are the datum and nothing else. At tier 1
            // it has a block of its own, boundaryAg, which is entirely the
            // datum, so the whole of it can go.
            const Index nCells = static_cast<Index>(h->grid->getNCells());
            const Index kk = 3;
            const Index qRow0 = sys.nVars * (kk + 1); // [ sigma | q | u | aux ]
            if (tier == Tier::Field)
            {
                double worst = 0.0;
                for (Index cell : {Index{0}, nCells - 1})
                    worst = std::max(worst, sys.A1_cellwise[cell]
                                                .middleRows(qRow0, sys.nVars * (kk + 1))
                                                .cwiseAbs()
                                                .maxCoeff());
                BOOST_TEST_REQUIRE(worst > 1e-6,
                                   "A1's q rows at the boundary cells are zero, so the datum's "
                                   "coupling was never assembled and the check above is blind");
                for (Index cell : {Index{0}, nCells - 1})
                    sys.A1_cellwise[cell].middleRows(qRow0, sys.nVars * (kk + 1)).setZero();
            }
            else
            {
                BOOST_TEST_REQUIRE(sys.reducedBlocks.boundaryAg[0].size() > 0,
                                   "tier 1 assembled no boundary A_g at all");
                // The two faces are in the coupling variable, after the
                // physics points.
                BOOST_TEST(sys.reducedBlocks.couplingPoints.size() ==
                           sys.reducedBlocks.physicsPoints.size() + 2u);
                BOOST_TEST(sys.reducedBlocks.couplingPoints.rbegin()[1] == 0.0);
                BOOST_TEST(sys.reducedBlocks.couplingPoints.back() == 1.0);
                for (Index e = 0; e < 2; ++e)
                {
                    BOOST_TEST(sys.reducedBlocks.boundaryAg[e].cwiseAbs().maxCoeff() > 1e-6);
                    sys.reducedBlocks.boundaryAg[e].setZero();
                }
            }
            const SolveReport blind = checkExactSolve(*h);
            BOOST_TEST_MESSAGE(tierName(tier) << ": residual " << coupled.residual << " coupled, "
                                              << blind.residual << " with the datum's coupling zeroed");
            BOOST_TEST(blind.residual > 1e2 * coupled.residual);
        }
}

// The whole problem has a closed form, and the datum is what puts it there.
//
// sigma_hat = q and S = 0, so a steady solution is the straight line between
// the two data; the field row is psi = Int u dx, so
//
//     g_L = (1+t)(1 + psi),  g_U = (1+t)(1 - psi),  Int u = (g_L + g_U)/2
//
// closes on psi = 1 + t with no approximation at all. At t = 0 that is
// u(x) = 2(1 - x), psi = 1, q = -2, sigma_hat = -2.
//
// u is linear, so it is *in* the discrete space at any k >= 1: this is not a
// convergence study with a tolerance to argue about, it is an exact solution
// and the residual on it has to be machine zero. That is the strongest form of
// the check the plan asks for, and the reason to prefer it: a datum wrong by a
// constant factor converges beautifully to the wrong function, so a rate alone
// would not see it. Here a wrong datum is simply not a solution.
BOOST_AUTO_TEST_CASE(the_closed_form_solution_leaves_no_residual)
{
    for (Tier tier : {Tier::Field, Tier::Consistent, Tier::Reduced})
        BOOST_TEST_CONTEXT(tierName(tier))
        {
            // psiOffset 0: the exact psi is written below.
            auto h = atState(tier, 4, 3, 0.0);
            SystemSolver &sys = *h->sys;

            DGSoln Y = stateOf(*h);
            Y.AssignU([](Index, Position x) { return 2.0 * (1.0 - x); });
            Y.AssignQ([](Index, Position) { return -2.0; });
            for (Index m = 0; m < sys.getFieldDOF(); ++m)
                Y.Field(m) = 1.0;
            sys.assignSigmaFromFlux(Y, 0.0);
            Y.EvaluateLambda();
            sys.ApplyDirichletBCs(Y, 0.0);

            // The data themselves, before the residual: the closed form says
            // 2 and 0, and a run that got those from the wrong geometry would
            // pass the residual check for the wrong reason.
            const Index nCells = static_cast<Index>(h->grid->getNCells());
            BOOST_TEST(Y.lambda(0)(0) == 2.0, boost::test_tools::tolerance(1e-10));
            BOOST_TEST(Y.lambda(0)(nCells) == 0.0, boost::test_tools::tolerance(1e-10));

            N_Vector res = N_VClone(h->Y);
            N_VConst(0.0, res);
            N_VConst(0.0, h->dYdt);
            BOOST_REQUIRE_EQUAL(sys.residual(0.0, h->Y, h->dYdt, res), 0);
            const double worst = fdjac::toVector(res).cwiseAbs().maxCoeff();
            N_VDestroy(res);
            BOOST_TEST_MESSAGE(tierName(tier) << ": ||residual||_inf on the closed form = " << worst);
            BOOST_TEST(worst < 1e-12);
        }
}

// The control: the same state, the same everything, with a datum that ignores
// the geometry. It is then not a solution at all -- the data are 1 and 1 rather
// than 2 and 0 -- and the residual says so. Without this the test above would
// pass on any state that happened to satisfy the rows.
BOOST_AUTO_TEST_CASE(the_closed_form_is_not_a_solution_without_the_geometry)
{
    auto h = atState(Tier::Field, 4, 3, 0.0, /*datumReadsGeometry=*/false);
    SystemSolver &sys = *h->sys;

    DGSoln Y = stateOf(*h);
    Y.AssignU([](Index, Position x) { return 2.0 * (1.0 - x); });
    Y.AssignQ([](Index, Position) { return -2.0; });
    for (Index m = 0; m < sys.getFieldDOF(); ++m)
        Y.Field(m) = 1.0;
    sys.assignSigmaFromFlux(Y, 0.0);
    Y.EvaluateLambda();
    sys.ApplyDirichletBCs(Y, 0.0);

    N_Vector res = N_VClone(h->Y);
    N_VConst(0.0, res);
    N_VConst(0.0, h->dYdt);
    BOOST_REQUIRE_EQUAL(sys.residual(0.0, h->Y, h->dYdt, res), 0);
    const double worst = fdjac::toVector(res).cwiseAbs().maxCoeff();
    N_VDestroy(res);
    BOOST_TEST_MESSAGE("geometry-free datum: ||residual||_inf on the same state = " << worst);
    BOOST_TEST(worst > 0.1);
}

// ---------------------------------------- a datum on a trace row -----------
//
// The other half of the feature, and the half that was refused outright until
// A1 grew trace rows. A Neumann, Mixed or linear general end's datum does not
// reach the first or last cell's rows at all: it goes into L_global, which the
// trace row subtracts. So its share of the coupled Jacobian is a block on the
// *traces*, which no coupling block had.
//
// Each end has a closed form of its own, as the Dirichlet pair does, and for
// the same reason: a datum wrong by a constant factor converges to the wrong
// function at the right rate.

/// The exact steady state for a lower Dirichlet end and an upper end of `kind`,
/// at t = 0, with g(x) = 1 + psi cos(pi x) so the data are (1 + psi) and
/// (1 - psi).
///
/// sigma_hat = q and S = 0, so q is constant and u is the straight line
/// u(x) = u0 + q x; the field row closes it with psi = Int u dx. Each kind
/// gives one more equation:
///
///   Neumann        q(1) = 1 - psi            -> psi = 3,   u = 4 - 2x
///   Mixed(1,b,0)   u(1) + b q(1) = 1 - psi   -> b = 1/2:   psi = 3/2, u = 5/2 - 2x
///
/// Both have q = -2, which is a coincidence of the arithmetic and not a
/// property worth relying on; the test reads u0 and q from here.
struct ClosedForm
{
    double psi, u0, q;
};

ClosedForm closedFormFor(BoundaryCondition const &kind)
{
    if (kind == BoundaryKind::Neumann)
        return {3.0, 4.0, -2.0};
    // a u(1) + b q(1) = 1 - psi with u(1) = u0 + q, u0 = 1 + psi and
    // psi = u0 + q/2.
    const double a = kind.a, b = kind.b;
    // (1 + psi) a + (a + b) q = 1 - psi  and  psi = 1 + psi + q/2 - 0  =>
    // solve the 2x2 directly rather than restate it per coefficient pair.
    Matrix M(2, 2);
    Vector r(2);
    // unknowns (psi, q):  a psi + (a + b) q + a = 1 - psi  ->  (a + 1) psi + (a + b) q = 1 - a
    M(0, 0) = a + 1.0;
    M(0, 1) = a + b;
    r(0) = 1.0 - a;
    //                      psi = (1 + psi) + q/2        ->  0 psi - q/2 = 1
    M(1, 0) = 0.0;
    M(1, 1) = -0.5;
    r(1) = 1.0;
    const Vector x = M.partialPivLu().solve(r);
    return {x(0), 1.0 + x(0), x(1)};
}

char const *kindName(BoundaryCondition const &kind)
{
    return kind == BoundaryKind::Neumann ? "Neumann" : "Mixed";
}

// The plumbing first, as for the Dirichlet pair: a Neumann end's datum is asked
// for with the geometry at *its* face. The two ends differ by 2 psi, so a hook
// handed the other face's geometry is a wrong number rather than a near miss.
//
// This is not the Dirichlet test over again: assembleBoundaryData reaches the
// datum down a different branch for a non-Dirichlet end -- the value goes to
// L_global rather than to RF_cellwise -- and a case that asked only on the
// Dirichlet branch would pass that test and fail this one.
BOOST_AUTO_TEST_CASE(a_trace_row_datum_is_handed_the_geometry_at_its_own_face)
{
    for (Tier tier : {Tier::Field, Tier::Consistent, Tier::Reduced})
        for (BoundaryCondition kind :
             {BoundaryCondition(BoundaryKind::Neumann), BoundaryCondition::mixed(1.0, 0.5, 0.0)})
            BOOST_TEST_CONTEXT(tierName(tier) << ", upper end " << kindName(kind))
            {
                auto h = atState(tier, 4, 3, 0.2, true, kind);
                const double psi = psiAt(*h, tier);

                h->problem->forget();
                h->sys->updateBoundaryConditions(h->t);

                BOOST_TEST_REQUIRE(h->problem->calls.size() == 2u,
                                   "the solver asked for " << h->problem->calls.size()
                                                           << " boundary values, not 2");
                for (auto const &c : h->problem->calls)
                {
                    const double want = closedFormGeometry(psi, c.side == BoundarySide::Lower ? 0.0 : 1.0);
                    BOOST_TEST(c.geometry == want, boost::test_tools::tolerance(1e-10));
                }
            }
}

// The closed form, end by end. u is linear, so it is in the discrete space at
// any k >= 1 and the residual on the exact state has to be machine zero -- the
// same argument the Dirichlet closed form rests on, with the datum now reaching
// the trace row instead.
BOOST_AUTO_TEST_CASE(a_trace_row_closed_form_leaves_no_residual)
{
    for (Tier tier : {Tier::Field, Tier::Consistent, Tier::Reduced})
        for (BoundaryCondition kind :
             {BoundaryCondition(BoundaryKind::Neumann), BoundaryCondition::mixed(1.0, 0.5, 0.0)})
            BOOST_TEST_CONTEXT(tierName(tier) << ", upper end " << kindName(kind))
            {
                const ClosedForm exact = closedFormFor(kind);
                auto h = atState(tier, 4, 3, 0.0, true, kind);
                SystemSolver &sys = *h->sys;

                DGSoln Y = stateOf(*h);
                Y.AssignU([&](Index, Position x) { return exact.u0 + exact.q * x; });
                Y.AssignQ([&](Index, Position) { return exact.q; });
                for (Index m = 0; m < sys.getFieldDOF(); ++m)
                    Y.Field(m) = exact.psi;
                sys.assignSigmaFromFlux(Y, 0.0);
                Y.EvaluateLambda();
                sys.ApplyDirichletBCs(Y, 0.0);

                // The lower trace is the Dirichlet datum; the upper is an
                // unknown, so it is u_h's own trace there. Both are checked
                // before the residual, so a state that satisfied the rows for
                // the wrong reason is caught here rather than passing below.
                const Index nCells = static_cast<Index>(h->grid->getNCells());
                BOOST_TEST(Y.lambda(0)(0) == exact.u0, boost::test_tools::tolerance(1e-10));
                BOOST_TEST(Y.lambda(0)(nCells) == exact.u0 + exact.q,
                           boost::test_tools::tolerance(1e-10));

                N_Vector res = N_VClone(h->Y);
                N_VConst(0.0, res);
                N_VConst(0.0, h->dYdt);
                BOOST_REQUIRE_EQUAL(sys.residual(0.0, h->Y, h->dYdt, res), 0);
                const double worst = fdjac::toVector(res).cwiseAbs().maxCoeff();
                N_VDestroy(res);
                BOOST_TEST_MESSAGE(tierName(tier) << ", " << kindName(kind)
                                                  << ": ||residual||_inf = " << worst);
                BOOST_TEST(worst < 1e-12);
            }
}

// The control: the same states, with a datum that ignores the geometry. The
// upper datum is then 1 rather than 1 - psi and the state is not a solution.
BOOST_AUTO_TEST_CASE(a_trace_row_closed_form_is_not_a_solution_without_the_geometry)
{
    const BoundaryCondition kind = BoundaryKind::Neumann;
    const ClosedForm exact = closedFormFor(kind);
    auto h = atState(Tier::Field, 4, 3, 0.0, /*datumReadsGeometry=*/false, kind);
    SystemSolver &sys = *h->sys;

    DGSoln Y = stateOf(*h);
    Y.AssignU([&](Index, Position x) { return exact.u0 + exact.q * x; });
    Y.AssignQ([&](Index, Position) { return exact.q; });
    for (Index m = 0; m < sys.getFieldDOF(); ++m)
        Y.Field(m) = exact.psi;
    sys.assignSigmaFromFlux(Y, 0.0);
    Y.EvaluateLambda();
    sys.ApplyDirichletBCs(Y, 0.0);

    N_Vector res = N_VClone(h->Y);
    N_VConst(0.0, res);
    N_VConst(0.0, h->dYdt);
    BOOST_REQUIRE_EQUAL(sys.residual(0.0, h->Y, h->dYdt, res), 0);
    const double worst = fdjac::toVector(res).cwiseAbs().maxCoeff();
    N_VDestroy(res);
    BOOST_TEST_MESSAGE("geometry-free datum on a Neumann end: ||residual||_inf = " << worst);
    BOOST_TEST(worst > 0.1);
}

// The coupled Jacobian's trace block, against a finite difference of the
// residual it is supposed to be the derivative of -- and then with the block
// zeroed, which must cost the solve orders of magnitude.
//
// The guard is exact at both tiers, and more so than the Dirichlet one: the
// trace block is the datum and nothing else at *either* tier, because no other
// coupling writes a trace row at all. Zeroing it is therefore precisely "ship
// the forward feature without its Jacobian".
BOOST_AUTO_TEST_CASE(the_trace_row_geometry_coupling_matches_a_finite_difference)
{
    for (Tier tier : {Tier::Field, Tier::Reduced})
        for (BoundaryCondition kind :
             {BoundaryCondition(BoundaryKind::Neumann), BoundaryCondition::mixed(1.0, 0.5, 0.0)})
            BOOST_TEST_CONTEXT(tierName(tier) << ", upper end " << kindName(kind))
            {
                auto h = atState(tier, 4, 3, 0.2, true, kind);
                SystemSolver &sys = *h->sys;
                const SolveReport coupled = checkExactSolve(*h);
                BOOST_TEST_MESSAGE(tierName(tier)
                                   << ", " << kindName(kind) << ": solution error "
                                   << coupled.solutionError << ", residual " << coupled.residual);
                BOOST_TEST(coupled.residual < 1e-6);
                BOOST_TEST(coupled.solutionError < 1e-6);

                if (tier == Tier::Field)
                {
                    BOOST_TEST_REQUIRE(sys.A1_trace[1].size() > 0,
                                       "A1 has no trace block at all, so the check above is blind");
                    BOOST_TEST_REQUIRE(sys.A1_trace[1].cwiseAbs().maxCoeff() > 1e-6);
                    // The lower end is Dirichlet, so its trace block is there
                    // and zero: the datum goes to the cell rows instead.
                    BOOST_TEST(sys.A1_trace[0].cwiseAbs().maxCoeff() == 0.0);
                    for (Index e = 0; e < 2; ++e)
                        sys.A1_trace[static_cast<size_t>(e)].setZero();
                }
                else
                {
                    BOOST_TEST_REQUIRE(sys.reducedBlocks.boundaryTraceAg[1].size() > 0,
                                       "tier 1 assembled no trace A_g at all");
                    BOOST_TEST_REQUIRE(
                        sys.reducedBlocks.boundaryTraceAg[1].cwiseAbs().maxCoeff() > 1e-6);
                    BOOST_TEST(sys.reducedBlocks.boundaryTraceAg[0].cwiseAbs().maxCoeff() == 0.0);
                    // The two faces are in the coupling variable once, for both
                    // halves of the data: the lower end is Dirichlet and the
                    // upper is not, so both blocks are live and the pair is
                    // appended once.
                    BOOST_TEST(sys.reducedBlocks.couplingPoints.size() ==
                               sys.reducedBlocks.physicsPoints.size() + 2u);
                    for (Index e = 0; e < 2; ++e)
                        sys.reducedBlocks.boundaryTraceAg[static_cast<size_t>(e)].setZero();
                }
                const SolveReport blind = checkExactSolve(*h);
                BOOST_TEST_MESSAGE(tierName(tier)
                                   << ", " << kindName(kind) << ": residual " << coupled.residual
                                   << " coupled, " << blind.residual << " with the trace block zeroed");
                BOOST_TEST(blind.residual > 1e2 * coupled.residual);
            }
}

// The other two ways the block is applied. The exact solve reaches it through
// scatterA1Column, one column of A1 at a time; the sweep and GMRES reach it
// through subtractA1Times, a whole dpsi at once. Those are different lines of
// code with the same sign to get right, and the exact path -- which is the
// verification tool, not the default -- is the only one the check above
// exercises. FieldSolve = "iterative" is what a production run uses.
BOOST_AUTO_TEST_CASE(every_coupled_solve_mode_carries_the_trace_block)
{
    for (auto mode : {SystemSolver::FieldSolveMode::Iterative, SystemSolver::FieldSolveMode::Krylov})
        for (Tier tier : {Tier::Field, Tier::Reduced})
            BOOST_TEST_CONTEXT(tierName(tier) << ", mode " << static_cast<int>(mode))
            {
                auto h = atState(tier, 4, 3, 0.2, true, BoundaryKind::Neumann);
                const SolveReport r = checkExactSolve(*h, 0, mode);
                BOOST_TEST_MESSAGE(tierName(tier) << ", mode " << static_cast<int>(mode)
                                                  << ": solution error " << r.solutionError
                                                  << ", residual " << r.residual);
                BOOST_TEST(r.residual < 1e-6);
                BOOST_TEST(r.solutionError < 1e-6);

                // And blind, as above: the same solve with the block gone.
                if (tier == Tier::Field)
                    for (Index e = 0; e < 2; ++e)
                        h->sys->A1_trace[static_cast<size_t>(e)].setZero();
                else
                    for (Index e = 0; e < 2; ++e)
                        h->sys->reducedBlocks.boundaryTraceAg[static_cast<size_t>(e)].setZero();
                const SolveReport blind = checkExactSolve(*h, 0, mode);
                BOOST_TEST_MESSAGE("  blind: residual " << blind.residual);
                BOOST_TEST(blind.residual > 1e2 * r.residual);
            }
}

// Inertness, stated as a property of the blocks rather than left to cmp: a case
// whose datum ignores the geometry assembles no trace block at either tier, so
// nothing downstream can read one.
BOOST_AUTO_TEST_CASE(a_datum_that_ignores_the_geometry_assembles_no_trace_block)
{
    for (Tier tier : {Tier::Field, Tier::Reduced})
        BOOST_TEST_CONTEXT(tierName(tier))
        {
            auto h = atState(tier, 4, 3, 0.2, /*datumReadsGeometry=*/false, BoundaryKind::Neumann);
            if (tier == Tier::Field)
                BOOST_TEST(h->sys->A1_trace[0].size() == 0);
            else
                BOOST_TEST(h->sys->reducedBlocks.boundaryTraceAg[0].size() == 0);
        }
}

// ------------------------------------------------------------ the refusals

/// A whole run, for the refusals, which are made where a run starts.
struct Run
{
    std::unique_ptr<GeometricBoundaryDiffusion> problem;
    std::shared_ptr<ManufacturedField> field;
    std::unique_ptr<Grid> grid;
    std::unique_ptr<SystemSolver> sys;
};

Run makeRun(Tier tier, BoundaryCondition upperKind = BoundaryKind::Dirichlet)
{
    Run r;
    r.problem = std::make_unique<GeometricBoundaryDiffusion>(true, upperKind);
    r.field = std::make_shared<ManufacturedField>();
    r.grid = std::make_unique<Grid>(0.0, 1.0, 4);
    r.sys = std::make_unique<SystemSolver>(*r.grid, 2, r.problem.get());
    r.sys->setTau(1.0);
    r.sys->resetCoeffs();
    r.sys->setInputFile("boundary_geometry");
    r.sys->setOutputCadence(0.05);
    r.sys->setNOutput(11);
    r.sys->setInitialTime(0.0);
    r.sys->setMinStepSize(1e-14);
    r.sys->setTolerances({1e-8}, 1e-6);
    r.sys->setWriteOutput(false);
    r.sys->setWriteDatFile(false);
    attach(*r.sys, r.field, tier);
    return r;
}

// Every kind of end is accepted, at every tier. This was a refusal until the
// coupled blocks grew trace rows: "A boundary datum that reads the geometry is
// carried on a Dirichlet end only". The refusal is gone rather than narrowed,
// so the test that pinned it is replaced by the statement that nothing throws
// -- and by the Jacobian checks above, which are what make acceptance mean
// something. A run that merely initialised, with the coupling silently absent,
// is the failure this pair guards against together.
BOOST_AUTO_TEST_CASE(a_geometry_datum_on_a_trace_row_is_accepted_when_coupled)
{
    for (Tier tier : {Tier::Field, Tier::Consistent, Tier::Reduced})
        for (BoundaryCondition kind :
             {BoundaryCondition(BoundaryKind::Dirichlet), BoundaryCondition(BoundaryKind::Neumann),
              BoundaryCondition::mixed(1.0, 0.5, 0.0)})
            BOOST_TEST_CONTEXT(tierName(tier) << ", upper end kind " << static_cast<int>(kind.kind))
            {
                Run r = makeRun(tier, kind);
                CapturedOutput quiet;
                BOOST_CHECK_NO_THROW(r.sys->initialize());
            }
}

// Tier 1's adjoint is refused: its transposed coupling variable is the geometry
// at the physics nodes cell by cell, and the datum's two faces are not among
// them -- the forward solve carries them in boundaryAg, which the transpose has
// no place for. Tier 2's is not refused, because A1^T is a wholesale transpose
// of the forward A1 and carries the datum without being asked.
//
// Refused at both the points the scalar refusal uses: initialize() for a run,
// and assembleAdjointOperator for an adjoint asked for on demand.
BOOST_AUTO_TEST_CASE(a_tier_one_adjoint_with_a_geometry_datum_is_refused)
{
    {
        Run r = makeRun(Tier::Reduced);
        r.sys->setSolveAdjoint(true);
        CapturedOutput quiet;
        try
        {
            r.sys->initialize();
            BOOST_FAIL("a tier-1 adjoint with a geometry-reading datum was accepted by initialize()");
        }
        catch (std::invalid_argument const &e)
        {
            const std::string what = e.what();
            BOOST_TEST(what.find("boundary's share") != std::string::npos, what);
        }
    }

    // Discriminating: without the adjoint the same run initialises.
    {
        Run r = makeRun(Tier::Reduced);
        CapturedOutput quiet;
        BOOST_CHECK_NO_THROW(r.sys->initialize());
    }

    // On demand, from the last build's derivatives.
    {
        auto h = atState(Tier::Reduced);
        BOOST_CHECK_THROW(h->sys->assembleAdjointOperator(h->sys->jacobianDerivatives),
                          std::logic_error);
    }

    // Tier 2 is not refused at either point.
    {
        Run r = makeRun(Tier::Field);
        r.sys->setSolveAdjoint(true);
        CapturedOutput quiet;
        BOOST_CHECK_NO_THROW(r.sys->initialize());
    }
    {
        auto h = atState(Tier::Field);
        BOOST_CHECK_NO_THROW(h->sys->assembleAdjointOperator(h->sys->jacobianDerivatives));
    }
}

// ------------------------------------------------------------- the adjoint

/// G = Int u dx on the basis's own interpolatory weights -- the quadrature
/// initializeMatricesForAdjointSolve differentiates to build G_y, so the
/// objective and the gradient are a function and its derivative.
class BoundaryAdjoint : public AdjointProblem
{
public:
    BoundaryAdjoint()
    {
        ng = 1;
        np = 1;
        np_boundary = 0;
    }

    // GFn is the base's: Int I_h[g] dx on the basis's own interpolatory
    // weights, which is the quadrature initializeMatricesForAdjointSolve
    // differentiates to build G_y.
    Value dGFndp(Index, Index, DGSoln &) const override { return 0.0; }

    // The parameter enters nowhere: these tests are statements about the
    // transpose, not about F_p.
    void dSigmaFn_dp(Index, Index, Value &out, const State &, Position) override { out = 0.0; }
    void dSources_dp(Index, Index, Value &out, const State &, Position) override { out = 0.0; }

    Value gFn(Index, const State &s, Position) const override { return s.u(0); }
    void dgFn_du(Index, VectorRef v, const State &, Position) override { v[0] = 1.0; }
    void dgFn_dq(Index, VectorRef v, const State &, Position) override { v[0] = 0.0; }
    void dgFn_dsigma(Index, VectorRef v, const State &, Position) override { v[0] = 0.0; }
    void dgFn_dphi(Index, VectorRef v, const State &, Position) override
    {
        for (Index i = 0; i < v.size(); ++i)
            v[i] = 0.0;
    }
};

/// The harness again, at alpha = 0 and with the adjoint matrices built: the
/// adjoint operator is the *steady* Jacobian's transpose.
struct AdjointHarness
{
    AdjointHarness() = default;
    AdjointHarness(AdjointHarness const &) = delete;
    AdjointHarness &operator=(AdjointHarness const &) = delete;
    ~AdjointHarness()
    {
        for (N_Vector v : {Y, dYdt})
            if (v)
                N_VDestroy(v);
    }

    std::unique_ptr<GeometricBoundaryDiffusion> problem;
    std::unique_ptr<BoundaryAdjoint> adjoint;
    std::shared_ptr<ManufacturedField> field;
    std::unique_ptr<Grid> grid;
    std::unique_ptr<SystemSolver> sys;
    N_Vector Y = nullptr, dYdt = nullptr;
    double t = 0.0;
};

std::unique_ptr<AdjointHarness> atAdjointState(Index nCells = 5, Index k = 2,
                                              BoundaryCondition upperKind = BoundaryKind::Dirichlet)
{
    auto h = std::make_unique<AdjointHarness>();
    h->problem = std::make_unique<GeometricBoundaryDiffusion>(true, upperKind);
    h->adjoint = std::make_unique<BoundaryAdjoint>();
    h->field = std::make_shared<ManufacturedField>();
    h->grid = std::make_unique<Grid>(0.0, 1.0, nCells);
    h->sys = std::make_unique<SystemSolver>(*h->grid, k, h->problem.get());
    h->sys->setTau(0.75);
    h->sys->setInitialTime(0.0);
    h->sys->setAdjointProblem(h->adjoint.get());
    h->sys->setFieldModel(h->field);
    h->sys->resetCoeffs();
    h->sys->initialiseMatrices();

    const size_t dof = h->sys->getSolution().getDoF();
    h->Y = N_VNew_Serial(dof, h->sys->ctx);
    h->dYdt = N_VClone(h->Y);
    N_VConst(0.0, h->Y);
    N_VConst(0.0, h->dYdt);
    h->sys->setInitialConditions(h->Y, h->dYdt);

    DGSoln yMap(h->sys->nVars, *h->grid, k, N_VGetArrayPointer(h->Y), h->sys->nScalars,
                h->sys->nAux, h->sys->getFieldDOF());
    for (Index m = 0; m < h->sys->getFieldDOF(); ++m)
        yMap.Field(m) += 0.2;

    h->sys->setJacTime(0.0);
    h->sys->setAlpha(0.0);
    h->sys->setJacEvalY(h->Y, h->dYdt);
    h->sys->updateBoundaryConditions(h->t);
    h->sys->initializeMatricesForAdjointSolve();
    return h;
}

/// ||J^T z - g|| / ||g||, over the rows the residual defines.
double adjointTransposeResidual(AdjointHarness &h, int trial)
{
    SystemSolver &sys = *h.sys;
    const Index nCells = static_cast<Index>(sys.nCells);
    const Index localDOF = static_cast<Index>(sys.localDOF);

    const Matrix J = fdjac::jacobian(sys, h.Y, h.dYdt, h.t, 0.0);
    const std::vector<Index> dead = fdjac::undefinedRows(J);
    for (Index i : dead)
        BOOST_REQUIRE_EQUAL(J.col(i).cwiseAbs().maxCoeff(), 0.0);

    Vector g = Vector::Zero(J.rows());
    for (Index i = 0; i < nCells; ++i)
    {
        Vector cell(localDOF);
        for (Index j = 0; j < localDOF; ++j)
            cell(j) = std::sin(0.4 + (trial + 1) * 0.9 * static_cast<double>(i * localDOF + j));
        sys.G_y[i] = cell;
        g.segment(i * localDOF, localDOF) = cell;
    }
    for (Index f = 0; f < sys.getFieldDOF(); ++f)
        sys.G_field(f) = std::cos(0.3 + 1.7 * static_cast<double>(f) + trial);
    if (sys.getFieldDOF() > 0)
        g.tail(sys.getFieldDOF()) = sys.G_field;

    sys.solveAdjointState();

    const Index nLambda = sys.adjoint_lambdas.size();
    const Index nField = sys.getFieldDOF();
    Vector z(nCells * localDOF + nLambda + nField);
    for (Index i = 0; i < nCells; ++i)
        z.segment(i * localDOF, localDOF) = sys.adjoint_squ[i];
    z.segment(nCells * localDOF, nLambda) = sys.adjoint_lambdas;
    if (nField > 0)
        z.tail(nField) = sys.adjoint_field;

    return fdjac::relativeResidual(Matrix(J.transpose()), z, g, dead);
}

// Step 8, and the reason it ships here rather than in a PR of its own: the
// datum's term goes where it naturally goes, into A1, and
// assembleAdjointOperator rebuilds A1 from the forward blocks at alpha = 0 and
// transposes wholesale -- so the transposition arrives without being written.
// This is the check that it actually did.
//
// The finite-differenced *coupled* residual, transposed, against the adjoint
// solve, so a failure localises to the transposes rather than to anything
// downstream. The control is the same one the forward Jacobian uses: with the
// datum's q rows zeroed in the forward A1 -- before the adjoint operator is
// assembled from them -- the transpose misses by orders.
BOOST_AUTO_TEST_CASE(the_adjoint_inverts_the_transpose_through_a_geometry_datum)
{
    for (int trial = 0; trial < 2; ++trial)
    {
        auto h = atAdjointState();
        h->sys->setFieldSolveMode(SystemSolver::FieldSolveMode::Exact);
        const double r = adjointTransposeResidual(*h, trial);
        BOOST_TEST_MESSAGE("trial " << trial << ": ||J^T z - g||/||g|| = " << r);
        BOOST_TEST(r < 1e-7);
    }

    // The control. A1's q rows at the boundary cells are the datum and nothing
    // else, so zeroing them before the adjoint operator is built is exactly
    // "ship the forward coupling without its transpose".
    auto h = atAdjointState();
    h->sys->setFieldSolveMode(SystemSolver::FieldSolveMode::Exact);
    SystemSolver &sys = *h->sys;
    const Index nCells = static_cast<Index>(sys.nCells);
    const Index kk = 2;
    const Index qRow0 = sys.nVars * (kk + 1);
    // The record initializeMatricesForAdjointSolve built from
    // (adjointDerivativesAt, not the forward build's), and then the operator
    // reassembled from it -- rather than initializeMatricesForAdjointSolve
    // again, which would evaluate the derivatives afresh and undo this.
    BOOST_TEST_REQUIRE(sys.adjointDerivatives.valid);
    for (Index cell : {Index{0}, nCells - 1})
    {
        BOOST_TEST_REQUIRE(sys.adjointDerivatives.field.A1[cell]
                               .middleRows(qRow0, sys.nVars * (kk + 1))
                               .cwiseAbs()
                               .maxCoeff() > 1e-6);
        sys.adjointDerivatives.field.A1[cell].middleRows(qRow0, sys.nVars * (kk + 1)).setZero();
    }
    sys.assembleAdjointOperator(sys.adjointDerivatives);
    const double blind = adjointTransposeResidual(*h, 0);
    BOOST_TEST_MESSAGE("with the datum's transposed rows dropped: " << blind);
    BOOST_TEST(blind > 1e-3);
}


// The trace half of the same transposition, which did *not* arrive free. The
// cell half is a wholesale transpose of A1_cellwise, and the plan expected the
// trace half to come the same way; it does not, because a trace unknown lives
// on a face between two cells and so has no cellwise block to be transposed
// with. transposeFieldCoupling builds A1_trace_transpose beside the cellwise
// one, and applyA1TraceTranspose pairs it with the adjoint lambdas that
// solveTransportAdjoint returns.
//
// Checked the same way: the finite-differenced coupled residual, transposed,
// against the adjoint solve, with the forward trace block zeroed before the
// adjoint operator is built from it as the control.
BOOST_AUTO_TEST_CASE(the_adjoint_inverts_the_transpose_through_a_trace_row_datum)
{
    for (int trial = 0; trial < 2; ++trial)
    {
        auto h = atAdjointState(5, 2, BoundaryKind::Neumann);
        h->sys->setFieldSolveMode(SystemSolver::FieldSolveMode::Exact);
        const double r = adjointTransposeResidual(*h, trial);
        BOOST_TEST_MESSAGE("Neumann, trial " << trial << ": ||J^T z - g||/||g|| = " << r);
        BOOST_TEST(r < 1e-7);
    }

    // And through a Mixed end, whose row reads the trace as well as q.
    {
        auto h = atAdjointState(5, 2, BoundaryCondition::mixed(1.0, 0.5, 0.0));
        h->sys->setFieldSolveMode(SystemSolver::FieldSolveMode::Exact);
        const double r = adjointTransposeResidual(*h, 0);
        BOOST_TEST_MESSAGE("Mixed: ||J^T z - g||/||g|| = " << r);
        BOOST_TEST(r < 1e-7);
    }

    // The control. The upper end's trace block is the datum and nothing else --
    // no other coupling writes a trace row -- so zeroing it before the adjoint
    // operator is assembled is exactly "ship the forward coupling without its
    // transpose".
    auto h = atAdjointState(5, 2, BoundaryKind::Neumann);
    h->sys->setFieldSolveMode(SystemSolver::FieldSolveMode::Exact);
    SystemSolver &sys = *h->sys;
    BOOST_TEST_REQUIRE(sys.adjointDerivatives.valid);
    BOOST_TEST_REQUIRE(sys.adjointDerivatives.field.A1trace[1].size() > 0);
    BOOST_TEST_REQUIRE(sys.adjointDerivatives.field.A1trace[1].cwiseAbs().maxCoeff() > 1e-6);
    for (Index e = 0; e < 2; ++e)
        sys.adjointDerivatives.field.A1trace[static_cast<size_t>(e)].setZero();
    sys.assembleAdjointOperator(sys.adjointDerivatives);
    const double blind = adjointTransposeResidual(*h, 0);
    BOOST_TEST_MESSAGE("with the datum's transposed trace rows dropped: " << blind);
    BOOST_TEST(blind > 1e-3);
}

BOOST_AUTO_TEST_SUITE_END()

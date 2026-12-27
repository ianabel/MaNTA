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
//  * The refusals: a Neumann or Mixed datum reading geometry at tiers 1 and 2,
//    which would need a trace-row block A1 does not have.
//  * The adjoint, whose boundary term is A1^T's and arrives by transposition.
#include <boost/test/unit_test.hpp>

#include <Eigen/Core>
#include <Eigen/Dense>

#include "CapturedOutput.hpp"
#include "FiniteDifferenceJacobian.hpp"
#include "ManufacturedFields.hpp"
#include "../../FieldModelEquilibrium.hpp"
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
    explicit GeometricBoundaryDiffusion(bool datumReadsGeometry = true)
        : TransportSystem({.variables = {{"u", "the diffused quantity", "", BoundaryKind::Dirichlet,
                                          BoundaryKind::Dirichlet}},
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
                                 bool datumReadsGeometry = true)
{
    auto h = std::make_unique<Harness>();
    h->problem = std::make_unique<GeometricBoundaryDiffusion>(datumReadsGeometry);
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

SolveReport checkExactSolve(Harness &h, int trial = 0)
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
    sys.setFieldSolveMode(SystemSolver::FieldSolveMode::Exact);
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

BOOST_AUTO_TEST_SUITE_END()

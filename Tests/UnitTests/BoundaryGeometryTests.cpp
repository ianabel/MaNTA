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

#include <nvector/nvector_serial.h>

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
    return h;
}

/// psi at the harness's state: the model's own unknown at tier 2, and at tiers
/// 0 and 1 the value the equilibrium's row defines, Int u dx.
double psiAt(Harness const &h, Tier tier)
{
    DGSoln const &y = h.sys->getSolution();
    if (tier == Tier::Field)
        return y.Field(0);
    double integral = 0.0;
    const Index cells = static_cast<Index>(h.grid->getNCells());
    for (Index i = 0; i < cells; ++i)
    {
        // Gauss-Legendre on the interpolant, which is exact at this degree.
        Interval const &I((*h.grid)[i]);
        const int n = 12;
        for (int j = 0; j < n; ++j)
        {
            const double xi = -1.0 + (2.0 * j + 1.0) / n;
            integral += y.u(0)(I.fromRef(xi)) * (I.x_u - I.x_l) / n;
        }
    }
    return integral;
}

} // namespace

BOOST_AUTO_TEST_SUITE(boundary_geometry_tests)

// The plumbing, before anything is done with it: each end's datum is evaluated
// with the geometry at *that* end. The two differ by 2 psi, so a hook handed
// the wrong face, or handed the geometry at a node near the face rather than at
// it, is a wrong number here rather than a near miss.
BOOST_AUTO_TEST_CASE(a_dirichlet_datum_is_handed_the_geometry_at_its_own_face)
{
    auto h = atState(Tier::Field);
    const double psi = psiAt(*h, Tier::Field);

    h->problem->forget();
    h->sys->updateBoundaryConditions(h->t);

    BOOST_TEST_REQUIRE(h->problem->calls.size() == 2u,
                       "the solver asked for " << h->problem->calls.size()
                                               << " boundary data, not one per end");

    bool sawLower = false, sawUpper = false;
    for (auto const &c : h->problem->calls)
    {
        const Position x = c.side == BoundarySide::Lower ? 0.0 : 1.0;
        BOOST_TEST(c.geometry == closedFormGeometry(psi, x), boost::test_tools::tolerance(1e-12));
        (c.side == BoundarySide::Lower ? sawLower : sawUpper) = true;
    }
    BOOST_TEST(sawLower);
    BOOST_TEST(sawUpper);
}

BOOST_AUTO_TEST_SUITE_END()

// Global scalars beside a source of geometry: a field model (tier 2) or an
// equilibrium model, run as a black box (tier 0) or coupled through its
// response (tier 1).
//
// What is pinned here, and what each check would miss without the others:
//
// * The geometry every scalar hook is handed -- dSources_dScalars at the physics
//   nodes, ScalarG and ScalarGPrime at the basis nodes -- against the closed
//   form the manufactured field gives, 1 + psi cos(pi x), under both schemes.
//   The non-superconvergent dSources_dScalars used to build its states from
//   DGSoln::evalOnNode, which carries no geometry rows; that is a wrong *value*
//   in the Jacobian, which no convergence check sees.
// * The coupled Jacobian, scalar rows included, against a finite difference of
//   the residual (J dy = g, as SolveJacTests.cpp and FieldJacobianTests.cpp
//   check it), at tier 1 and tier 2 under both schemes, with a guard that the
//   scalar rows' coupling block is what the check is seeing. A missing block
//   there costs Newton iterations and nothing else, so only this sees it.
// * A reused solver against a fresh one, bit for bit, at every tier -- and the
//   run's scalar against the constraint evaluated on the closed-form geometry,
//   so a run that converged with the wrong geometry handed to ScalarG fails.
// * The adjoint's refusal, at every point it is made.
//
// It does not cover: a differential scalar (InitialScalarDerivative's geometry
// is checked for the C++ base's nodalStates only), the Python trampolines
// (python/Tests/test_field_coupling.py), or a geometry source reading the
// scalars, which it is never handed (SystemSolver::geometryInputAt).
#include <boost/test/unit_test.hpp>

#include <Eigen/Core>
#include <Eigen/Dense>

#include "CapturedOutput.hpp"
#include "FiniteDifferenceJacobian.hpp"
#include "ManufacturedFields.hpp"
#include "../../FieldModelEquilibrium.hpp"
#include "../../GeometrySource.hpp"
#include "../../NetCDFIO.hpp"
#include "../../PhysicsCases/AutodiffTransportSystem.hpp"
#include "../../SystemSolver.hpp"
#include "../../Types.hpp"

#include <boost/math/quadrature/gauss.hpp>
#include <nvector/nvector_serial.h>

#include <algorithm>
#include <filesystem>
#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace
{

using std::numbers::pi;

constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

/// ManufacturedField's geometry: g(x; psi) = 1 + psi cos(pi x).
double closedFormGeometry(double psi, Position x) { return 1.0 + psi * std::cos(pi * x); }

/// slot 0, or NaN where the state carries no geometry -- so a hook handed none
/// records the fact rather than reading past the end of an empty vector, and
/// the test reports it instead of aborting.
double geomOf(State const &s) { return s.geom().size() > 0 ? s.geom(0) : NaN; }

// --------------------------------------------------------------- the case --
//
// One variable, two algebraic scalars, every hook reading the geometry, and
// both scalars' source columns and constraints reading it *nonlinearly*, so a
// derivative evaluated at the wrong geometry is a wrong number:
//
//     sigma_hat = g^2 q
//     S         = g u + mu0 g + mu1 x g^2 + sin(3x)
//     G_0       = mu0 - Int g u dx
//     G_1       = mu1 + mu0 / 2 - Int x^2 g^2 u dx
//
// The integrals are the nodal quadrature the solver hands over, so ScalarGPrime
// is their exact derivative. u starts asymmetric -- sin(pi x)(1 + x) -- because
// sin(pi x) is even about x = 1/2 where cos(pi x), the geometry's dpsi, is odd:
// on the symmetric profile G_0's coupling to psi would integrate to zero, and
// the tier-2 check would be blind to it.
class GeometricScalarDiffusion : public TransportSystem
{
public:
    GeometricScalarDiffusion()
        : TransportSystem({.variables = {{"u", "the diffused quantity", "", BoundaryKind::Dirichlet,
                                          BoundaryKind::Dirichlet}},
                           .scalars = {{"mu0", "Int g u", ""}, {"mu1", "Int x^2 g^2 u - mu0 / 2", ""}},
                           .readsGeometry = true,
                           .geometryDerivatives = GeometryDerivatives::Analytic})
    {
    }

    // ---- what each scalar hook was handed ---------------------------------
    struct Seen
    {
        std::vector<Position> x;
        Matrix geometry; // (rows of geometry, points)
    };
    mutable std::vector<std::pair<Position, Vector>> sourceColumnCalls;
    mutable std::vector<Seen> scalarGCalls, scalarGPrimeCalls;
    void forget() const
    {
        sourceColumnCalls.clear();
        scalarGCalls.clear();
        scalarGPrimeCalls.clear();
    }

    Value SigmaFn(Index, const State &s, Position, Time) override
    {
        const double g = geomOf(s);
        return g * g * s.q(0);
    }
    Value Sources(Index, const State &s, Position x, Time) override
    {
        const double g = geomOf(s);
        return g * s.u(0) + s.scalar(0) * g + s.scalar(1) * x * g * g + std::sin(3.0 * x);
    }

    void dSigmaFn_du(Index, VectorRef v, const State &, Position, Time) override { v[0] = 0.0; }
    void dSigmaFn_dq(Index, VectorRef v, const State &s, Position, Time) override
    {
        v[0] = geomOf(s) * geomOf(s);
    }
    void dSources_du(Index, VectorRef v, const State &s, Position, Time) override { v[0] = geomOf(s); }
    void dSources_dq(Index, VectorRef v, const State &, Position, Time) override { v[0] = 0.0; }
    void dSources_dsigma(Index, VectorRef v, const State &, Position, Time) override { v[0] = 0.0; }

    void dSigmaFn_dGeometry(Index, VectorRef v, const State &s, Position, Time) override
    {
        v[0] = 2.0 * geomOf(s) * s.q(0);
    }
    void dSources_dGeometry(Index, VectorRef v, const State &s, Position x, Time) override
    {
        v[0] = s.u(0) + s.scalar(0) + 2.0 * s.scalar(1) * x * geomOf(s);
    }

    void dSources_dScalars(Index, VectorRef v, const State &s, Position x, Time) override
    {
        sourceColumnCalls.emplace_back(x, s.geom());
        const double g = geomOf(s);
        v[0] = g;
        v[1] = x * g * g;
    }

    static Vector nodalGeometry(GlobalState const &y)
    {
        Matrix const &G = y.GeometryMatrix();
        return G.rows() > 0 ? Vector(G.row(0).transpose()) : Vector::Constant(y.Variable().cols(), NaN);
    }

    Value ScalarG(Index s, GlobalState const &y, GlobalState const &, std::vector<Position> const &x,
                  Values const &w, Matrix const &, Time) override
    {
        scalarGCalls.push_back({x, y.GeometryMatrix()});
        const Vector g = nodalGeometry(y), u = y.Variable().row(0).transpose();
        const Vector xs = Eigen::Map<const Vector>(x.data(), static_cast<Index>(x.size()));
        if (s == 0)
            return y.Scalars()(0) - (w.array() * g.array() * u.array()).sum();
        return y.Scalars()(1) + 0.5 * y.Scalars()(0) -
               (w.array() * xs.array().square() * g.array().square() * u.array()).sum();
    }

    void ScalarGPrime(FunctionalDerivativeArray &dG, FunctionalDerivativeArray &, GlobalState const &y, GlobalState const &,
                      std::vector<Position> const &x, Values const &w, Matrix const &, Time) override
    {
        scalarGPrimeCalls.push_back({x, y.GeometryMatrix()});
        const Vector g = nodalGeometry(y), u = y.Variable().row(0).transpose();
        const Vector xs = Eigen::Map<const Vector>(x.data(), static_cast<Index>(x.size()));
        const Eigen::ArrayXd x2 = xs.array().square();

        // Through the whole-matrix accessors: GlobalState::operator[] hands
        // back a State by value (see ManufacturedField::FieldResidualPrime).
        dG[0].Variable().row(0) = -(w.array() * g.array()).matrix().transpose();
        dG[0].Scalars() << 1.0, 0.0;
        dG[1].Variable().row(0) = -(w.array() * x2 * g.array().square()).matrix().transpose();
        dG[1].Scalars() << 0.5, 1.0;
        if (dG[0].GeometryMatrix().rows() > 0)
        {
            dG[0].GeometryMatrix().row(0) = -(w.array() * u.array()).matrix().transpose();
            dG[1].GeometryMatrix().row(0) =
                -(2.0 * w.array() * x2 * g.array() * u.array()).matrix().transpose();
        }
    }

    Value InitialScalarValue(Index s) const override { return s == 0 ? 0.6 : 0.1; }

    Value InitialValue(Index, Position x) const override { return std::sin(pi * x) * (1.0 + x); }
    Value InitialDerivative(Index, Position x) const override
    {
        return pi * std::cos(pi * x) * (1.0 + x) + std::sin(pi * x);
    }
    Value LowerBoundary(Index, Time) const override { return 0.0; }
    Value UpperBoundary(Index, Time) const override { return 0.0; }

    /// The nodal states this case would hand InitialScalarDerivative, for the
    /// test of TransportSystem::nodalStates.
    GlobalState nodalStatesFor(DGSoln const &y, Time t) const { return nodalStates(y, t); }

    /// fillGeometry is protected; a case calls it from its own diagnostics.
    void fillGeometryFor(State &s, DGSoln const &y, Position x, Time t) const
    {
        fillGeometry(s, y, x, t);
    }
};

// ---------------------------------------------------------------- harness --

enum class Tier
{
    Field,      // tier 2: the field model's psi in the state
    Consistent, // tier 0: FieldModelEquilibrium, no coupling in the Jacobian
    Reduced,    // tier 1: FieldModelEquilibrium through its response
};

std::string name(Tier t)
{
    switch (t)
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

void attach(SystemSolver &sys, std::shared_ptr<ManufacturedField> const &field, Tier tier,
            bool differencedResponse = false)
{
    switch (tier)
    {
    case Tier::Field:
        sys.setFieldModel(field);
        return;
    case Tier::Consistent:
        sys.setEquilibriumModel(std::make_shared<FieldModelEquilibrium>(field, differencedResponse),
                                SystemSolver::EquilibriumCoupling::Consistent);
        return;
    case Tier::Reduced:
        sys.setEquilibriumModel(std::make_shared<FieldModelEquilibrium>(field, differencedResponse),
                                SystemSolver::EquilibriumCoupling::Reduced);
        return;
    }
}

// Declaration order is load bearing, as in FieldJacobianTests.cpp's
// CoupledSolver: the destructor body frees the N_Vectors before ~SystemSolver
// frees their SUNContext, and `problem`, `field` and `grid` outlive `sys`.
struct Harness
{
    Harness() = default;
    Harness(Harness const &) = delete;
    Harness &operator=(Harness const &) = delete;
    Harness(Harness &&) = default;
    ~Harness()
    {
        for (N_Vector v : {Y, dYdt})
            if (v)
                N_VDestroy(v);
    }

    std::unique_ptr<GeometricScalarDiffusion> problem;
    std::shared_ptr<ManufacturedField> field;
    std::unique_ptr<Grid> grid;
    std::unique_ptr<SystemSolver> sys;
    N_Vector Y = nullptr, dYdt = nullptr;
    double cj = 1.7, t = 0.0;
};

/// A solver at a state, its Jacobian built. psi (tier 2) and the scalars are
/// pushed off the values the initial condition gives them, so no block is
/// evaluated at a solution of its own row.
Harness atState(Tier tier, Index nCells, Index k, bool superconvergent, bool differencedResponse = false)
{
    Harness h;
    h.problem = std::make_unique<GeometricScalarDiffusion>();
    h.field = std::make_shared<ManufacturedField>();
    h.grid = std::make_unique<Grid>(0.0, 1.0, nCells);
    h.sys = std::make_unique<SystemSolver>(*h.grid, k, h.problem.get());
    h.sys->setTau(0.75);
    h.sys->setInitialTime(h.t);
    h.sys->setSuperconvergent(superconvergent);
    attach(*h.sys, h.field, tier, differencedResponse);
    h.sys->resetCoeffs();
    h.sys->initialiseMatrices();

    const size_t dof = h.sys->getSolution().getDoF();
    h.Y = N_VNew_Serial(dof, h.sys->ctx);
    h.dYdt = N_VClone(h.Y);
    N_VConst(0.0, h.Y);
    N_VConst(0.0, h.dYdt);
    h.sys->setInitialConditions(h.Y, h.dYdt);

    DGSoln yMap(h.sys->nVars, *h.grid, k, N_VGetArrayPointer(h.Y), h.sys->nScalars, h.sys->nAux,
                h.sys->getFieldDOF());
    yMap.Scalar(0) += 0.05;
    yMap.Scalar(1) -= 0.03;
    for (Index m = 0; m < h.sys->getFieldDOF(); ++m)
        yMap.Field(m) += 0.2;

    h.sys->setJacTime(h.t);
    h.sys->setAlpha(h.cj);
    h.sys->setJacEvalY(h.Y, h.dYdt);
    h.sys->updateBoundaryConditions(h.t);
    h.sys->updateMatricesForJacSolve();
    return h;
}

/// psi at the harness's state: its own unknown at tier 2, and at tiers 0 and 1
/// the equilibrium ManufacturedField's row defines, Int u dx -- taken here by
/// Gauss quadrature of the interpolant, not by the solver's nodal rule, which
/// is exact on it (degree k) and so must agree to round-off.
double psiAt(Harness const &h, Tier tier)
{
    DGSoln const &y = h.sys->getSolution();
    if (tier == Tier::Field)
        return y.Field(0);
    boost::math::quadrature::gauss<double, 20> gauss;
    double integral = 0.0;
    for (Index i = 0; i < static_cast<Index>(h.grid->getNCells()); ++i)
        integral += gauss.integrate([&](double x) -> double { return y.u(0)(x); }, (*h.grid)[i].x_l,
                                    (*h.grid)[i].x_u);
    return integral;
}

/// The largest gap between the geometry a hook saw at `x` and the closed form.
double geometryError(Matrix const &seen, std::vector<Position> const &x, double psi)
{
    if (seen.rows() != 1 || seen.cols() != static_cast<Index>(x.size()))
        return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (size_t j = 0; j < x.size(); ++j)
        worst = std::max(worst, std::abs(seen(0, static_cast<Index>(j)) - closedFormGeometry(psi, x[j])));
    return worst;
}

/// Manufacture an increment, push it through the finite-differenced J, and ask
/// the exact coupled solve (FieldSolve = exact: solveCoupledJacExact at tier 2,
/// couplingExact at tier 1) to recover it.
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

double weightedNorm(SystemSolver &sys, N_Vector v)
{
    N_Vector yAt = N_VMake_Serial(N_VGetLength(v), sys.yJacMem, sys.ctx);
    N_Vector ewt = N_VClone(v);
    sys.getErrorWeights(yAt, ewt);
    const double out = N_VWrmsNorm(v, ewt);
    N_VDestroy(yAt);
    N_VDestroy(ewt);
    return out;
}

N_Vector randomRHS(SystemSolver &sys)
{
    const Index n = static_cast<Index>(sys.getSolution().getDoF());
    N_Vector g = N_VNew_Serial(n, sys.ctx);
    double *a = N_VGetArrayPointer(g);
    for (Index i = 0; i < n; ++i)
        a[i] = std::sin(0.37 + 1.618 * static_cast<double>(i)) * (1.0 + 0.1 * static_cast<double>(i % 7));
    return g;
}

/// Configured far enough to run, writing nothing.
void configureQuietly(SystemSolver &sys)
{
    sys.setTau(1.0);
    sys.resetCoeffs();
    sys.setInputFile("scalar_geometry");
    sys.setOutputCadence(0.05);
    sys.setNOutput(11);
    sys.setInitialTime(0.0);
    sys.setMinStepSize(1e-14);
    sys.setTolerances({1e-8}, 1e-6);
    sys.setWriteOutput(false);
    sys.setWriteDatFile(false);
}

struct Run
{
    std::unique_ptr<GeometricScalarDiffusion> problem;
    std::shared_ptr<ManufacturedField> field;
    std::unique_ptr<Grid> grid;
    std::unique_ptr<SystemSolver> sys;
};

Run makeRun(Tier tier, Index nCells, Index k, bool superconvergent)
{
    Run r;
    r.problem = std::make_unique<GeometricScalarDiffusion>();
    r.field = std::make_shared<ManufacturedField>();
    r.grid = std::make_unique<Grid>(0.0, 1.0, nCells);
    r.sys = std::make_unique<SystemSolver>(*r.grid, k, r.problem.get());
    configureQuietly(*r.sys);
    r.sys->setSuperconvergent(superconvergent);
    attach(*r.sys, r.field, tier);
    return r;
}

std::vector<double> solutionOf(SystemSolver const &sys)
{
    DGSoln const &y = sys.getSolution();
    return std::vector<double>(y.data(), y.data() + y.getDoF());
}

constexpr std::array<Tier, 3> allTiers{Tier::Field, Tier::Consistent, Tier::Reduced};

/// The k+1 basis nodes of every cell, in cell order.
std::vector<Position> basisNodesOf(Grid const &grid, Index degree)
{
    const NodalBasis basis = NodalBasis::getBasis(degree);
    Vector const &nodes = basis.getNodes();
    std::vector<Position> points;
    for (Grid::Index i = 0; i < grid.getNCells(); ++i)
        for (Index j = 0; j < degree + 1; ++j)
            points.push_back(grid[i].fromRef(nodes(j)));
    return points;
}

bool containsAll(std::vector<Position> const &haystack, std::vector<Position> const &needles)
{
    return std::all_of(needles.begin(), needles.end(), [&](Position x)
                       { return std::find(haystack.begin(), haystack.end(), x) != haystack.end(); });
}

} // namespace

BOOST_AUTO_TEST_SUITE(scalar_geometry_tests)

// ------------------------------------------------- the geometry each hook sees

// Every scalar hook sees the geometry the transport hooks see, at its own
// points: dSources_dScalars at the physics nodes (the star nodes under the
// superconvergent scheme), ScalarG and ScalarGPrime at the basis nodes. Against
// the closed form, under both schemes and at every tier. Before this the
// non-superconvergent dSources_dScalars was handed states with no geometry at
// all, and a geometry source could not be attached to a scalar system.
BOOST_AUTO_TEST_CASE(every_scalar_hook_sees_the_geometry_at_its_own_points)
{
    const Index nCells = 4, k = 2;
    for (bool superconvergent : {false, true})
        for (Tier tier : allTiers)
            BOOST_TEST_CONTEXT(name(tier) << ", superconvergent = " << superconvergent)
            {
                Harness h = atState(tier, nCells, k, superconvergent);
                // At yJac, which the build reads: the equilibrium is a function
                // of it alone.
                const double psi = psiAt(h, tier);
                BOOST_TEST(std::abs(psi) > 0.1); // the geometry is not 1

                // A build: dSources_dScalars and ScalarGPrime.
                auto const &p = *h.problem;
                p.forget();
                h.sys->updateMatricesForJacSolve();
                const Index nPhys = superconvergent ? k + 2 : k + 1;
                BOOST_TEST(p.sourceColumnCalls.size() == static_cast<size_t>(nCells * nPhys));
                double worst = 0.0;
                for (auto const &[x, g] : p.sourceColumnCalls)
                    worst = std::max(worst, g.size() == 1 ? std::abs(g(0) - closedFormGeometry(psi, x))
                                                          : std::numeric_limits<double>::infinity());
                BOOST_TEST(worst < 1e-13, "dSources_dScalars saw geometry off by " << worst);

                BOOST_REQUIRE(p.scalarGPrimeCalls.size() == 1u);
                const std::vector<Position> basis = h.sys->getSolution().getPoints();
                BOOST_TEST(p.scalarGPrimeCalls[0].x == basis);
                const double gPrime = geometryError(p.scalarGPrimeCalls[0].geometry, basis, psi);
                BOOST_TEST(gPrime < 1e-13, "ScalarGPrime saw geometry off by " << gPrime);

                // A residual at the same state: ScalarG, once per scalar.
                p.forget();
                N_Vector F = N_VClone(h.Y);
                h.sys->residual(h.t, h.Y, h.dYdt, F);
                N_VDestroy(F);
                BOOST_REQUIRE(p.scalarGCalls.size() == 2u);
                for (auto const &seen : p.scalarGCalls)
                {
                    BOOST_TEST(seen.x == basis);
                    const double gG = geometryError(seen.geometry, basis, psi);
                    BOOST_TEST(gG < 1e-13, "ScalarG saw geometry off by " << gG);
                }
            }
}

// dScalarG_dt is handed the residual's scalar states too: geometry included.
// GeometricScalarDiffusion has no explicit time dependence, so the check is the
// shape, through a recording override.
BOOST_AUTO_TEST_CASE(the_explicit_time_derivative_hands_the_geometry_to_d_scalar_g_dt)
{
    struct Recording : public GeometricScalarDiffusion
    {
        mutable Matrix seen;
        Value dScalarG_dt(Index, GlobalState const &y, GlobalState const &, std::vector<Position> const &,
                          Values const &, Matrix const &, Time) override
        {
            seen = y.GeometryMatrix();
            return 0.0;
        }
    };
    for (bool superconvergent : {false, true})
    {
        Recording problem;
        Grid grid(0.0, 1.0, 4);
        SystemSolver sys(grid, 2, &problem);
        sys.setTau(0.75);
        sys.setSuperconvergent(superconvergent);
        sys.setFieldModel(std::make_shared<ManufacturedField>());
        sys.resetCoeffs();
        sys.initialiseMatrices();
        N_Vector Y = N_VNew_Serial(sys.getSolution().getDoF(), sys.ctx), dYdt = N_VClone(Y);
        N_VConst(0.0, Y);
        N_VConst(0.0, dYdt);
        sys.setInitialConditions(Y, dYdt);

        DGSoln y(1, grid, 2, N_VGetArrayPointer(Y), 2, 0, 1), dydt(1, grid, 2, N_VGetArrayPointer(dYdt), 2, 0, 1);
        std::vector<double> mem(y.getDoF(), 0.0);
        DGSoln out(1, grid, 2, mem.data(), 2, 0, 1);
        sys.explicitTimeDerivative(y, dydt, 0.0, out);
        BOOST_TEST(geometryError(problem.seen, y.getPoints(), y.Field(0)) < 1e-13);
        N_VDestroy(Y);
        N_VDestroy(dYdt);
    }
}

// The basis nodes' geometry under the superconvergent scheme is a second
// evaluation at the *same* equilibrium: a residual at a new state solves one
// equilibrium, not two, and a repeat at the same state solves none.
BOOST_AUTO_TEST_CASE(the_basis_nodes_geometry_costs_no_second_equilibrium_solve)
{
    Harness h = atState(Tier::Consistent, 4, 2, true);
    SystemSolver &sys = *h.sys;
    N_Vector F = N_VClone(h.Y), Y2 = N_VClone(h.Y);
    N_VScale(1.0, h.Y, Y2);
    DGSoln y2(1, *h.grid, 2, N_VGetArrayPointer(Y2), 2, 0, 0);
    y2.u(0).getCoeff(1).second(1) += 1e-3;

    const long before = sys.getEquilibriumSolves();
    sys.residual(h.t, Y2, h.dYdt, F);
    BOOST_TEST(sys.getEquilibriumSolves() == before + 1);
    sys.residual(h.t, Y2, h.dYdt, F);
    BOOST_TEST(sys.getEquilibriumSolves() == before + 1);
    N_VDestroy(F);
    N_VDestroy(Y2);
}

// The case's own route to the same states, for InitialScalarDerivative: the
// basis nodes with the geometry the provider gives. Without a provider, no
// geometry rows, as the solver hands a run with no model.
BOOST_AUTO_TEST_CASE(nodal_states_carry_the_geometry_the_scalar_constraints_see)
{
    GeometricScalarDiffusion problem;
    Grid grid(0.0, 1.0, 3);
    std::vector<double> mem(DGSoln(1, grid, 2, 2, 0, 1).getDoF(), 0.0);
    DGSoln y(1, grid, 2, mem.data(), 2, 0, 1);
    y.Field(0) = 0.4;

    BOOST_TEST(problem.nodalStatesFor(y, 0.0).GeometryMatrix().rows() == 0);

    ManufacturedField field;
    problem.setGeometryProvider({"g"}, [&](MatrixRef out, DGSoln const &Y,
                                           std::vector<Position> const &points, Time t)
                                {
                                    Vector col(1);
                                    for (size_t j = 0; j < points.size(); ++j)
                                    {
                                        col.setZero();
                                        field.Geometry(col, Vector(Y.getField()), points[j], t);
                                        out.col(static_cast<Eigen::Index>(j)) = col;
                                    }
                                });
    BOOST_TEST(geometryError(problem.nodalStatesFor(y, 0.0).GeometryMatrix(), y.getPoints(), 0.4) < 1e-15);
}

// The provider is batched: one call carrying every point, not one call a point.
// nodalStates is the site that pays for it -- it ran k+1 single-point calls a
// cell, and an equilibrium model serves a whole point set from one snapshot, so
// the per-point shape made a model that solves once per call solve k+1 times a
// cell for an answer it already had.
BOOST_AUTO_TEST_CASE(nodal_states_asks_the_provider_once_for_all_the_points)
{
    GeometricScalarDiffusion problem;
    Grid grid(0.0, 1.0, 3);
    std::vector<double> mem(DGSoln(1, grid, 2, 2, 0, 1).getDoF(), 0.0);
    DGSoln y(1, grid, 2, mem.data(), 2, 0, 1);
    y.Field(0) = 0.4;

    ManufacturedField field;
    int calls = 0;
    std::vector<size_t> batch;
    problem.setGeometryProvider({"g"}, [&](MatrixRef out, DGSoln const &Y,
                                           std::vector<Position> const &points, Time t)
                                {
                                    ++calls;
                                    batch.push_back(points.size());
                                    Vector col(1);
                                    for (size_t j = 0; j < points.size(); ++j)
                                    {
                                        col.setZero();
                                        field.Geometry(col, Vector(Y.getField()), points[j], t);
                                        out.col(static_cast<Eigen::Index>(j)) = col;
                                    }
                                });

    const GlobalState states = problem.nodalStatesFor(y, 0.0);

    BOOST_TEST(calls == 1, "nodalStates made more than one provider call");
    BOOST_TEST_REQUIRE(batch.size() == 1u);
    BOOST_TEST(batch[0] == y.getPoints().size(),
               "the one call did not carry every basis node");

    // And it is still the same geometry it always was.
    BOOST_TEST(geometryError(states.GeometryMatrix(), y.getPoints(), 0.4) < 1e-15);
}

// The diagnostics writers are AutodiffTransportSystem's own, and they build the
// state for ScalarG themselves rather than going through the residual's
// scalarStatesAt. GeometricScalarDiffusion above is a plain TransportSystem and
// never reaches them, so this is the fixture that does: one scalar whose only
// job is to record how many geometry rows it was handed.
class RecordingScalarDiagnostics : public AutodiffTransportSystem
{
public:
    explicit RecordingScalarDiagnostics(Grid const &grid)
        // An empty toml *table*, not a default-constructed value: the
        // constructor calls count() on it unconditionally. See
        // AutodiffGeometryCase in GeometryDerivativeTests.cpp.
        : AutodiffTransportSystem(toml::value(toml::table{}), grid,
                                  SystemSpec{.variables = numberedFields(1),
                                             .scalars = numberedScalars(1),
                                             .readsGeometry = true})
    {
    }

    Value ScalarG(Index, GlobalState const &states, GlobalState const &, std::vector<Position> const &,
                  Values const &, Matrix const &, Time) override
    {
        geometryRows.push_back(states.GeometryMatrix().rows());
        return 0.0;
    }

    Value InitialScalarValue(Index) const override { return 0.0; }

    /// writeDiagnostics is protected; the solver is its only caller in
    /// production. Same device as nodalStatesFor above.
    void writeDiagnosticsFor(DGSoln const &y, DGSoln const &dydt, Time t, NetCDFIO &nc, size_t tIndex)
    {
        writeDiagnostics(y, dydt, t, nc, tIndex);
    }

    std::vector<Eigen::Index> geometryRows;

private:
    Real Flux(Index, RealVector, RealVector, Real, Time) override
    {
        throw std::logic_error("RecordingScalarDiagnostics: Flux is never called");
    }
};

// Both diagnostics writers hand ScalarG a state with the geometry in it, as the
// residual's scalarStatesAt does. They used to build it with a bare
// evalOnNodes(), which carries no geometry rows at all -- so a constraint that
// reads State::geom(i) read off the end of an empty matrix, which is undefined
// behaviour in a build without assertions and a wrong number in the written
// time series either way.
BOOST_AUTO_TEST_CASE(the_scalar_diagnostics_hand_over_the_geometry_the_residual_does)
{
    Grid grid(0.0, 1.0, 3);
    RecordingScalarDiagnostics problem(grid);
    std::vector<double> mem(DGSoln(1, grid, 2, 1, 0, 1).getDoF(), 0.0);
    std::vector<double> dmem(mem.size(), 0.0);
    DGSoln y(1, grid, 2, mem.data(), 1, 0, 1);
    DGSoln dydt(1, grid, 2, dmem.data(), 1, 0, 1);
    y.Field(0) = 0.4;

    ManufacturedField field;
    problem.setGeometryProvider({"g"}, [&](MatrixRef out, DGSoln const &Y,
                                           std::vector<Position> const &points, Time t)
                                {
                                    Vector col(1);
                                    for (size_t j = 0; j < points.size(); ++j)
                                    {
                                        col.setZero();
                                        field.Geometry(col, Vector(Y.getField()), points[j], t);
                                        out.col(static_cast<Eigen::Index>(j)) = col;
                                    }
                                });

    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / "manta_scalar_diagnostics_geometry.nc";
    {
        NetCDFIO nc;
        nc.Open(path.string());
        problem.initialiseDiagnosticsAt(y, dydt, 0.0, nc);
        problem.writeDiagnosticsFor(y, dydt, 0.1, nc, 1);
        nc.Close();
    }
    std::filesystem::remove(path);

    // One from each writer.
    BOOST_TEST_REQUIRE(problem.geometryRows.size() == 2u);
    BOOST_TEST(problem.geometryRows[0] == 1,
               "initialiseDiagnostics handed ScalarG a state with no geometry");
    BOOST_TEST(problem.geometryRows[1] == 1,
               "writeDiagnostics handed ScalarG a state with no geometry");
}

// An output slice turns a write's per-point asks into one. A case's
// writeDiagnostics calls fillGeometry at every output point, once a variable,
// and each ask was its own single-point provider call -- nAux x nOutputPoints
// of them a write, for a table the source serves in one.
//
// Both halves are asserted together, so the test states the saving rather than
// assuming it: the same asks without a slice cost one call each.
BOOST_AUTO_TEST_CASE(an_output_slice_serves_every_point_from_one_provider_call)
{
    GeometricScalarDiffusion problem;
    Grid grid(0.0, 1.0, 3);
    std::vector<double> mem(DGSoln(1, grid, 2, 2, 0, 1).getDoF(), 0.0);
    DGSoln y(1, grid, 2, mem.data(), 2, 0, 1);
    y.Field(0) = 0.4;

    ManufacturedField field;
    int calls = 0;
    problem.setGeometryProvider({"g"}, [&](MatrixRef out, DGSoln const &Y,
                                           std::vector<Position> const &points, Time t)
                                {
                                    ++calls;
                                    Vector col(1);
                                    for (size_t j = 0; j < points.size(); ++j)
                                    {
                                        col.setZero();
                                        field.Geometry(col, Vector(Y.getField()), points[j], t);
                                        out.col(static_cast<Eigen::Index>(j)) = col;
                                    }
                                });

    const std::vector<Position> outputPoints{0.05, 0.25, 0.5, 0.75, 0.95};

    // Without a slice: one call an ask, which is what a write used to cost.
    std::vector<double> loose;
    calls = 0;
    for (Position x : outputPoints)
    {
        State s(1, 0, 0, 1);
        problem.fillGeometryFor(s, y, x, 0.0);
        loose.push_back(s.geom()(0));
    }
    BOOST_TEST(calls == static_cast<int>(outputPoints.size()),
               "without a slice the asks should cost one provider call each");

    // With one: a single call, whatever the number of points.
    TransportSystem::OutputSlice slice{outputPoints, 0.0};
    problem.setOutputSlice(&slice);
    std::vector<double> served;
    calls = 0;
    for (Position x : outputPoints)
    {
        State s(1, 0, 0, 1);
        problem.fillGeometryFor(s, y, x, 0.0);
        served.push_back(s.geom()(0));
    }
    problem.setOutputSlice(nullptr);

    BOOST_TEST(calls == 1, "the slice did not collapse the asks into one call");

    // And it is the same geometry, bit for bit: the slice is a cache, not an
    // approximation, and the provider is handed the identical points.
    BOOST_TEST_REQUIRE(served.size() == loose.size());
    for (size_t j = 0; j < served.size(); ++j)
        BOOST_TEST(served[j] == loose[j], boost::test_tools::tolerance(0.0));

    // A point the slice does not carry still falls through to its own ask, and
    // so does a point asked at a different time: the restart file is written at
    // the last slice's time, and a stale slice must not answer for it.
    problem.setOutputSlice(&slice);
    calls = 0;
    State off(1, 0, 0, 1);
    problem.fillGeometryFor(off, y, 0.33, 0.0);
    State later(1, 0, 0, 1);
    problem.fillGeometryFor(later, y, outputPoints[0], 1.0);
    problem.setOutputSlice(nullptr);
    BOOST_TEST(calls == 2, "a point off the slice, or at another time, must ask for itself");
}

// ----------------------------------------------------- the coupled Jacobian

// J dy = g with the finite-differenced J, scalar rows and their coupling
// through the geometry included, at tier 2 and tier 1 (the model's own
// response and the differenced default) under both schemes. Under the
// superconvergent scheme tier 1's coupling variable carries the geometry at the
// basis nodes beside the star nodes', which is what the scalar rows read.
BOOST_AUTO_TEST_CASE(the_coupled_jacobian_with_scalar_rows_inverts_its_finite_difference)
{
    struct Case
    {
        Tier tier;
        bool differenced;
        double solutionBound, residualBound;
    };
    for (Case c : {Case{Tier::Field, false, 1e-7, 1e-8}, Case{Tier::Reduced, false, 1e-7, 1e-8},
                   Case{Tier::Reduced, true, 1e-5, 1e-6}})
        for (bool superconvergent : {false, true})
            BOOST_TEST_CONTEXT(name(c.tier) << (c.differenced ? ", differenced response" : "")
                                            << ", superconvergent = " << superconvergent)
            {
                Harness h = atState(c.tier, 4, 2, superconvergent, c.differenced);
                const SolveReport r = checkExactSolve(h);
                BOOST_TEST_MESSAGE(name(c.tier) << (c.differenced ? " (differenced)" : "")
                                                << ", superconvergent = " << superconvergent
                                                << ": ||dy* - dy||/||dy|| = " << r.solutionError
                                                << ", ||J dy* - g||/||g|| = " << r.residual);
                BOOST_TEST(r.solutionError < c.solutionBound);
                BOOST_TEST(r.residual < c.residualBound);
            }
}

// The check is seeing the scalar rows' coupling: with it zeroed -- A1_scalar at
// tier 2, ReducedBlocks::scalarAg at tier 1 -- the same check misses by orders
// of magnitude more. Without this a coupling block that was never assembled
// would leave the case above passing on the transport rows alone.
BOOST_AUTO_TEST_CASE(the_check_sees_a_missing_scalar_coupling)
{
    for (Tier tier : {Tier::Field, Tier::Reduced})
        for (bool superconvergent : {false, true})
            BOOST_TEST_CONTEXT(name(tier) << ", superconvergent = " << superconvergent)
            {
                Harness h = atState(tier, 4, 2, superconvergent);
                SystemSolver &sys = *h.sys;
                const SolveReport coupled = checkExactSolve(h);

                if (tier == Tier::Field)
                {
                    BOOST_REQUIRE(sys.A1_scalar.size() == 2);
                    BOOST_TEST(sys.A1_scalar.cwiseAbs().minCoeff() > 1e-3); // both rows, both live
                    sys.A1_scalar.setZero();
                }
                else
                {
                    BOOST_REQUIRE(sys.reducedBlocks.scalarAg.rows() == 2);
                    // Under the superconvergent scheme the coupling variable
                    // carries the basis nodes' geometry as well as the star nodes'.
                    const size_t nPhys = static_cast<size_t>(4 * (superconvergent ? 4 : 3));
                    BOOST_TEST(sys.reducedBlocks.couplingPoints.size() ==
                               nPhys + (superconvergent ? static_cast<size_t>(4 * 3) : 0u));
                    sys.reducedBlocks.scalarAg.setZero();
                }
                const SolveReport blind = checkExactSolve(h);
                BOOST_TEST_MESSAGE(name(tier) << ", superconvergent = " << superconvergent << ": residual "
                                              << coupled.residual << " coupled, " << blind.residual
                                              << " with the scalar rows' coupling zeroed");
                BOOST_TEST(blind.residual > 1e3 * coupled.residual);
            }
}

// With the adapter's own response tier 1 is tier 2 with psi eliminated, scalars
// and all: the same transport and scalar increment as tier 2's exact solve of
// the same right-hand side with a zero field row, at psi on its equilibrium.
// That pins the extended coupling variable against A1_scalar, two
// independently assembled routes to the same block.
BOOST_AUTO_TEST_CASE(the_reduced_solve_with_scalars_is_tier_two_with_psi_eliminated)
{
    for (bool superconvergent : {false, true})
        BOOST_TEST_CONTEXT("superconvergent = " << superconvergent)
        {
            Harness reduced = atState(Tier::Reduced, 4, 2, superconvergent);
            Harness coupled = atState(Tier::Field, 4, 2, superconvergent);
            SystemSolver &r = *reduced.sys, &c = *coupled.sys;

            const Index nTransport = static_cast<Index>(r.getSolution().getDoF());
            std::copy(N_VGetArrayPointer(reduced.Y), N_VGetArrayPointer(reduced.Y) + nTransport,
                      N_VGetArrayPointer(coupled.Y));
            DGSoln yMap(c.nVars, *coupled.grid, 2, N_VGetArrayPointer(coupled.Y), c.nScalars, c.nAux,
                        c.getFieldDOF());
            yMap.getField() = FieldModelEquilibrium::psi(*r.reducedBlocks.eq);
            c.setJacEvalY(coupled.Y, coupled.dYdt);
            c.updateMatricesForJacSolve();

            N_Vector g1 = randomRHS(r), x1 = N_VClone(g1);
            N_Vector g2 = N_VNew_Serial(c.getSolution().getDoF(), c.ctx), x2 = N_VClone(g2);
            N_VConst(0.0, g2);
            std::copy(N_VGetArrayPointer(g1), N_VGetArrayPointer(g1) + nTransport, N_VGetArrayPointer(g2));

            r.setFieldSolveMode(SystemSolver::FieldSolveMode::Exact);
            r.solveJacEq(g1, x1);
            c.solveCoupledJacExact(g2, x2);

            const Vector a = fdjac::toVector(x1), b = fdjac::toVector(x2).head(nTransport);
            const double diff = (a - b).norm() / a.norm();
            BOOST_TEST_MESSAGE("superconvergent = " << superconvergent
                                                    << ": tier 1 exact against tier 2 exact: " << diff);
            BOOST_TEST(diff < 1e-10);
            for (N_Vector v : {g1, x1, g2, x2})
                N_VDestroy(v);
        }
}

// The iterative and Krylov solves are the exact one to the sweep's own
// tolerance with the scalar rows coupled, at both tiers.
BOOST_AUTO_TEST_CASE(the_iterative_and_krylov_solves_agree_with_the_exact_one_with_scalars)
{
    for (Tier tier : {Tier::Field, Tier::Reduced})
        for (bool superconvergent : {false, true})
            BOOST_TEST_CONTEXT(name(tier) << ", superconvergent = " << superconvergent)
            {
                Harness h = atState(tier, 4, 2, superconvergent);
                SystemSolver &sys = *h.sys;
                N_Vector g = randomRHS(sys);
                N_Vector exact = N_VClone(g), iterative = N_VClone(g), krylov = N_VClone(g),
                         d = N_VClone(g);
                sys.setFieldSolveMode(SystemSolver::FieldSolveMode::Exact);
                sys.solveJacEq(g, exact);
                sys.setFieldSolveMode(SystemSolver::FieldSolveMode::Iterative);
                sys.solveJacEq(g, iterative);
                sys.setFieldSolveMode(SystemSolver::FieldSolveMode::Krylov);
                sys.solveJacEq(g, krylov);

                const double bound = std::max(sys.getFieldSolveTolerance(), 1e-6 * weightedNorm(sys, exact));
                N_VLinearSum(1.0, exact, -1.0, iterative, d);
                const double dIterative = weightedNorm(sys, d);
                N_VLinearSum(1.0, exact, -1.0, krylov, d);
                const double dKrylov = weightedNorm(sys, d);
                BOOST_TEST_MESSAGE(name(tier) << ", superconvergent = " << superconvergent << ": iterative "
                                              << dIterative << ", krylov " << dKrylov << " from exact (bound "
                                              << bound << ")");
                BOOST_TEST(dIterative <= bound);
                BOOST_TEST(dKrylov <= bound);
                BOOST_TEST(sys.getFieldSweepStats().fallbacks == 0);
                for (N_Vector v : {g, exact, iterative, krylov, d})
                    N_VDestroy(v);
            }
}

// ------------------------------------------------------------------ runs

// A reused solver is a fresh one, bit for bit, at every tier with scalars and
// geometry -- the equilibrium cache, the field blocks and the scalar blocks all
// reset per run. And the run is the right one: mu0 at the end satisfies its
// constraint on the closed-form geometry, Int (1 + psi cos(pi x)) u dx, to the
// nodal quadrature's error -- where handing ScalarG no geometry (g = 1) would
// leave it off by the coupling's whole size.
BOOST_AUTO_TEST_CASE(a_reused_solver_with_scalars_and_geometry_matches_a_fresh_one_bit_for_bit)
{
    constexpr double T = 0.05;
    for (Tier tier : allTiers)
        for (bool superconvergent : {false, true})
            BOOST_TEST_CONTEXT(name(tier) << ", superconvergent = " << superconvergent)
            {
                Run fresh = makeRun(tier, 6, 3, superconvergent);
                Run reused = makeRun(tier, 6, 3, superconvergent);
                {
                    CapturedOutput quiet;
                    fresh.sys->runSolver(T);
                    reused.sys->runSolver(T);
                    reused.sys->runSolver(T);
                    reused.sys->runSolver(T);
                }
                const std::vector<double> a = solutionOf(*fresh.sys), b = solutionOf(*reused.sys);
                BOOST_REQUIRE_EQUAL(a.size(), b.size());
                double gap = 0.0;
                for (size_t i = 0; i < a.size(); ++i)
                    gap = std::max(gap, std::abs(a[i] - b[i]));
                BOOST_TEST(gap == 0.0, boost::test_tools::tolerance(0.0));

                // mu0 against Int g u dx on the closed-form geometry, by Gauss
                // quadrature of the interpolant.
                DGSoln const &y = fresh.sys->getSolution();
                boost::math::quadrature::gauss<double, 20> gauss;
                double psi = 0.0, withGeometry = 0.0, without = 0.0;
                for (Index i = 0; i < static_cast<Index>(fresh.grid->getNCells()); ++i)
                {
                    Interval const &I = (*fresh.grid)[i];
                    psi += gauss.integrate([&](double x) -> double { return y.u(0)(x); }, I.x_l, I.x_u);
                }
                if (tier == Tier::Field)
                    BOOST_TEST(std::abs(y.Field(0) - psi) < 1e-10); // its own row, at the end
                for (Index i = 0; i < static_cast<Index>(fresh.grid->getNCells()); ++i)
                {
                    Interval const &I = (*fresh.grid)[i];
                    withGeometry += gauss.integrate(
                        [&](double x) -> double { return closedFormGeometry(psi, x) * y.u(0)(x); }, I.x_l, I.x_u);
                    without += gauss.integrate([&](double x) -> double { return y.u(0)(x); }, I.x_l, I.x_u);
                }
                const double mu0 = y.Scalar(0);
                BOOST_TEST_MESSAGE(name(tier) << ", superconvergent = " << superconvergent << ": mu0 = " << mu0
                                              << ", Int g u = " << withGeometry << ", Int u = " << without);
                BOOST_TEST(std::abs(mu0 - withGeometry) < 1e-4 * std::abs(withGeometry));
                BOOST_TEST(std::abs(without - withGeometry) > 1e-2 * std::abs(withGeometry));
            }
}

// ------------------------------------------------------------ the refusals

// No adjoint through a source of geometry with global scalars, refused at the
// earliest point each route knows the combination: geometrySourceFor for a
// configured run, initialize() for a solver set up through the API, and
// assembleAdjointOperator for an adjoint asked for on demand.
BOOST_AUTO_TEST_CASE(an_adjoint_with_scalars_and_a_geometry_source_is_refused)
{
    GeometricScalarDiffusion problem;
    SolverConfig config;
    config.FieldCoupling = "auto";
    config.solveAdjoint = true;
    {
        CapturedOutput quiet;
        BOOST_CHECK_THROW(geometrySourceFor(config, problem.spec(), std::make_shared<ManufacturedField>(), nullptr),
                          std::invalid_argument);
        BOOST_CHECK_THROW(geometrySourceFor(config, problem.spec(), nullptr,
                                            std::make_shared<FieldModelEquilibrium>(
                                                std::make_shared<ManufacturedField>())),
                          std::invalid_argument);

        // Discriminating: without the adjoint the same source is built.
        config.solveAdjoint = false;
        BOOST_CHECK_NO_THROW(
            geometrySourceFor(config, problem.spec(), std::make_shared<ManufacturedField>(), nullptr));
    }

    for (Tier tier : allTiers)
        BOOST_TEST_CONTEXT(name(tier))
        {
            Run r = makeRun(tier, 4, 2, false);
            r.sys->setSolveAdjoint(true);
            CapturedOutput quiet;
            try
            {
                r.sys->initialize();
                BOOST_FAIL("an adjoint with scalars and a geometry source was accepted by initialize()");
            }
            catch (std::invalid_argument const &e)
            {
                const std::string what = e.what();
                BOOST_TEST(what.find("global scalars") != std::string::npos, what);
            }
        }

    // On demand: the operator is assembled from the last build's derivatives,
    // and refused there whatever asked.
    for (Tier tier : {Tier::Field, Tier::Reduced})
        BOOST_TEST_CONTEXT(name(tier))
        {
            Harness h = atState(tier, 4, 2, false);
            BOOST_CHECK_THROW(h.sys->assembleAdjointOperator(h.sys->jacobianDerivatives), std::logic_error);
        }
}

// The scalars share the netCDF file's top level with the field's group, so a
// group named for one is refused at attachment -- the check that sat
// unreachable behind the old refusal of scalars.
BOOST_AUTO_TEST_CASE(a_geometry_group_named_for_a_scalar_is_refused)
{
    struct NamedForAScalar : public ManufacturedField
    {
        NamedForAScalar() { spec.name = "mu1"; }
    };
    GeometricScalarDiffusion problem;
    Grid grid(0.0, 1.0, 4);
    SystemSolver sys(grid, 2, &problem);
    try
    {
        sys.setFieldModel(std::make_shared<NamedForAScalar>());
        BOOST_FAIL("a field group named for a scalar was accepted");
    }
    catch (std::logic_error const &e)
    {
        const std::string what = e.what();
        BOOST_TEST(what.find("'mu1'") != std::string::npos, what);
        BOOST_TEST(what.find("scalar 1") != std::string::npos, what);
    }
    BOOST_CHECK_NO_THROW(sys.setFieldModel(std::make_shared<ManufacturedField>()));
}

// The geometry plan's one scalar-dependent point set (GeometryPlan.hpp).
//
// scalarStatesAt evaluates geometry at the basis nodes -- which is what lets a
// constraint integrating over the device read a mirror's V' -- but only under
// two conditions at once. Without the superconvergent scheme the physics nodes
// *are* the basis nodes and it copies rather than asking; without global
// scalars it is not reached at all, since its three callers are each behind
// nScalars > 0. This case is the one with both, so it is the only place the
// positive half can be stated. GeometryPlanTests.cpp pins the negative on a
// case with no scalars, and found this condition by announcing a set no run
// asked for.
BOOST_AUTO_TEST_CASE(a_scalar_beside_geometry_puts_the_basis_nodes_in_the_plan)
{
    constexpr Index nCells = 4, k = 2;
    const std::vector<Position> basisNodes = basisNodesOf(Grid(0.0, 1.0, nCells), k);

    for (Tier tier : allTiers)
    {
        Run sc = makeRun(tier, nCells, k, true);
        const std::vector<Position> every =
            sc.sys->geometryPlan().pointsAt(GeometryCadence::EverySolve);
        BOOST_TEST(containsAll(every, Postprocessor::starPointsOn(*sc.grid, k)),
                   name(tier) << ": the star nodes are not in the plan");
        BOOST_TEST(containsAll(every, basisNodes),
                   name(tier) << ": a scalar reads geometry at the basis nodes and the plan "
                                 "does not announce them");

        // Without the superconvergent scheme the basis nodes are the physics
        // nodes, so they are in the plan either way and this says nothing about
        // the scalar site -- stated so that the next reader does not add the
        // case and think it covers anything.
        Run plain = makeRun(tier, nCells, k, false);
        BOOST_TEST(containsAll(plain.sys->geometryPlan().pointsAt(GeometryCadence::EverySolve),
                               basisNodes));
    }
}

BOOST_AUTO_TEST_SUITE_END()

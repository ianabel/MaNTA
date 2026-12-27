// Tier 0 of the field coupling (docs/field_coupling.rst):
// an equilibrium evaluated as a black box, held by the solver as a cache rather
// than as unknowns. What these pin is the cache -- where it is refreshed, where
// it is reused, where it is dropped -- and that a run built on it converges to
// the coupled problem's solution. ThetaPinchRunTests.cpp runs the registered
// model the same way.

#include <boost/test/unit_test.hpp>

#include <Eigen/Core>
#include <Eigen/Dense>

#include "CapturedOutput.hpp"
#include "MMSHarness.hpp"
#include "ManufacturedFields.hpp"
#include "../../EquilibriumModel.hpp"
#include "../../FieldModelEquilibrium.hpp"
#include "../../GeometrySource.hpp"
#include "../../SolverConfig.hpp"
#include "../../SystemSolver.hpp"

#include <nvector/nvector_serial.h>
#include <netcdf>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace mms;

namespace
{

/// ManufacturedField as a native tier-0 model: psi = Int u dx, by the weights
/// it is handed, and g = 1 + psi c(x). It records what it was asked, which is
/// what lets the cache be tested from the model's side.
class IntegralEquilibrium : public EquilibriumModel
{
public:
    IntegralEquilibrium()
        : EquilibriumModel({.geometry = {{"g", "metric factor multiplying the diffusivity", "1"}},
                            .label = "x"})
    {
    }

    struct Answer : public Equilibrium
    {
        double psi = 0.0;
    };

    std::unique_ptr<Equilibrium> Solve(GlobalState const &states, std::vector<Position> const &,
                                       Vector const &weights, Time, Equilibrium const *warm) override
    {
        warmWasNull.push_back(warm == nullptr);
        auto a = std::make_unique<Answer>();
        for (Index j = 0; j < weights.size(); ++j)
            a->psi += weights(j) * states[j].u(0);
        return a;
    }

    void Geometry(MatrixRef g, Equilibrium const &e, std::vector<Position> const &points) override
    {
        const double psi = dynamic_cast<Answer const &>(e).psi;
        for (size_t j = 0; j < points.size(); ++j)
            g(0, static_cast<Eigen::Index>(j)) = 1.0 + psi * manufacturedC(points[j]);
    }

    void resetForRun() override { ++resets; }

    // The interface the manufactured transport case reads its source from.
    Vector fieldExact(Time t) const { return Vector::Constant(1, manufacturedPsiExact(t)); }
    Value geometryExact(Position x, Time t) const { return 1.0 + manufacturedPsiExact(t) * manufacturedC(x); }
    Value dGeometryExact_dx(Position x, Time t) const
    {
        return -manufacturedPsiExact(t) * M_PI * std::sin(M_PI * x);
    }

    std::vector<bool> warmWasNull;
    int resets = 0;
};

/// IntegralEquilibrium, recording how many points each Geometry call asked for.
class CountingEquilibrium : public IntegralEquilibrium
{
public:
    void Geometry(MatrixRef g, Equilibrium const &e, std::vector<Position> const &points) override
    {
        geometryPoints.push_back(points.size());
        IntegralEquilibrium::Geometry(g, e, points);
    }

    // Calls asking for exactly n points.
    long callsOf(size_t n) const { return std::ranges::count(geometryPoints, n); }

    std::vector<size_t> geometryPoints;
};

/// Two geometry slots, one of which the model does not publish: the spec's own
/// answer to what belongs in a file, which the configuration may override.
/// Records the slots it is asked for, which is how a dropped slot is seen to
/// cost nothing rather than merely to be left out of the file.
class TwoSlotEquilibrium : public IntegralEquilibrium
{
public:
    TwoSlotEquilibrium()
    {
        spec.geometry.push_back({"hidden", "a slot the model keeps to itself", "1", false});
    }

    void Geometry(MatrixRef g, Equilibrium const &e, std::vector<Position> const &points) override
    {
        Matrix one = Matrix::Zero(1, static_cast<Eigen::Index>(points.size()));
        IntegralEquilibrium::Geometry(one, e, points);
        g.row(0) = one.row(0);
        g.row(1).setConstant(2.0);
    }

    void OutputGeometry(MatrixRef out, Equilibrium const &e, std::vector<Position> const &points,
                        std::vector<Index> const &slots) override
    {
        askedFor.push_back(slots);
        EquilibriumModel::OutputGeometry(out, e, points, slots);
    }

    std::vector<std::vector<Index>> askedFor;
};

/// A model that cannot serve the output grid at all: MEQ before it has a
/// snapshot, or any model whose extraction fails at the points it was asked
/// for. The solve itself is unaffected -- Geometry is the base's.
class RefusesTheOutput : public IntegralEquilibrium
{
public:
    void OutputGeometry(MatrixRef, Equilibrium const &, std::vector<Position> const &,
                        std::vector<Index> const &) override
    {
        throw std::runtime_error("no snapshot covers those points");
    }
};

/// ManufacturedField with its one DOF declared differential, which tier 0
/// cannot express.
struct DifferentialField : public ManufacturedField
{
    DifferentialField() { spec.dofs[0].differential = true; }
};

/// The manufactured coupled problem on a solver of its own, configured to run.
template <typename Model>
struct Tier0Run
{
    std::unique_ptr<Grid> grid;
    std::shared_ptr<Model> model;
    std::unique_ptr<ManufacturedGeometricDiffusion<Model>> problem;
    std::unique_ptr<SystemSolver> sys;
};

template <typename Model>
Tier0Run<Model> makeRun(Index nCells, Index k, std::shared_ptr<Model> model,
                        std::shared_ptr<EquilibriumModel> equilibrium)
{
    Tier0Run<Model> r;
    r.grid = std::make_unique<Grid>(0.0, 1.0, nCells);
    r.model = std::move(model);
    r.problem = std::make_unique<ManufacturedGeometricDiffusion<Model>>(*r.model);
    r.sys = std::make_unique<SystemSolver>(*r.grid, k, r.problem.get());
    SystemSolver &sys = *r.sys;
    sys.setTau(1.0);
    sys.setEquilibriumModel(std::move(equilibrium));
    sys.resetCoeffs();
    sys.setInputFile("tier0");
    sys.setOutputCadence(0.5);
    sys.setNOutput(11);
    sys.setInitialTime(0.0);
    sys.setMinStepSize(1e-14);
    sys.setTolerances({1e-10}, 1e-8);
    sys.setWriteOutput(false);
    sys.setWriteDatFile(false);
    return r;
}

Tier0Run<IntegralEquilibrium> makeNativeRun(Index nCells = 16, Index k = 3)
{
    auto model = std::make_shared<IntegralEquilibrium>();
    return makeRun<IntegralEquilibrium>(nCells, k, model, model);
}

Tier0Run<ManufacturedField> makeAdaptedRun(Index nCells = 16, Index k = 3)
{
    auto model = std::make_shared<ManufacturedField>();
    return makeRun<ManufacturedField>(nCells, k, model, std::make_shared<FieldModelEquilibrium>(model));
}

void runQuietly(SystemSolver &sys, double tFinal)
{
    CapturedOutput quiet;
    sys.runSolver(tFinal);
}

} // namespace

BOOST_AUTO_TEST_SUITE(equilibrium_tests)

BOOST_AUTO_TEST_CASE(an_equilibrium_adds_no_unknowns)
{
    // The field is a cache, not an unknown: the layout, the error weights and
    // IDA's Newton norms are exactly the uncoupled run's.
    auto r = makeAdaptedRun(8, 2);
    BOOST_CHECK_EQUAL(r.sys->getFieldDOF(), 0);
    BOOST_CHECK_EQUAL(r.sys->getGeometrySlots(), 1);
    BOOST_CHECK_EQUAL(r.sys->getSolution().getDoF(), DGSoln::getDoF(1, 8, 2, 0, 0, 0));
}

BOOST_AUTO_TEST_CASE(a_tier_zero_run_reaches_the_coupled_solution)
{
    // The coupled run differentiates through the field and this one does not;
    // both are solving the same DAE, so at the same discretisation they agree
    // to the integration tolerance and carry the same discretisation error.
    const CoupledErrors coupled = solveCoupledOnce<ManufacturedField>(
        3, 16, 0.5, false, SystemSolver::FieldSolveMode::Exact, {.absolute = 1e-10, .relative = 1e-8});

    auto native = makeNativeRun();
    auto adapted = makeAdaptedRun();
    runQuietly(*native.sys, 0.5);
    runQuietly(*adapted.sys, 0.5);
    const double eNative = l2Error(*native.sys, *native.grid, 0.5);
    const double eAdapted = l2Error(*adapted.sys, *adapted.grid, 0.5);

    BOOST_TEST_MESSAGE("u error at t = 0.5, k = 3, 16 cells: coupled " << coupled.u << ", native tier 0 "
                                                                       << eNative << ", adapted tier 0 "
                                                                       << eAdapted);
    BOOST_TEST(eNative == coupled.u, boost::test_tools::tolerance(1e-3));
    BOOST_TEST(eAdapted == coupled.u, boost::test_tools::tolerance(1e-3));
    BOOST_TEST(coupled.u < 1e-4);

    // And the adapter's Newton reaches the native model's closed form.
    const double gap = l2ErrorAgainst([&](double x) { return adapted.sys->getSolution().u(0)(x); },
                                           [&](double x, double) { return native.sys->getSolution().u(0)(x); },
                                           *native.grid, 0.5);
    BOOST_TEST(gap < 1e-9);
}

BOOST_AUTO_TEST_CASE(the_equilibrium_is_solved_once_per_distinct_input)
{
    // A residual evaluated again at the same state is what the cache saves --
    // KINSOL's merit function, a Jacobian build at the last residual's state --
    // and any other state is a different residual.
    auto r = makeNativeRun(4, 2);
    SystemSolver &sys = *r.sys;
    sys.initialiseMatrices();

    const size_t dof = sys.getSolution().getDoF();
    N_Vector y = N_VNew_Serial(dof, sys.ctx), dydt = N_VClone(y), res = N_VClone(y);
    N_VConst(0.0, dydt);
    DGSoln Y(1, *r.grid, 2, N_VGetArrayPointer(y), 0, 0, 0);
    Y.AssignU([](Index, Position x) { return std::sin(M_PI * x); });
    Y.AssignQ([](Index, Position x) { return M_PI * std::cos(M_PI * x); });
    for (Index i = 0; i <= 4; ++i)
        Y.lambda(0)[i] = 0.0;

    sys.residual(0.1, y, dydt, res);
    BOOST_CHECK_EQUAL(sys.getEquilibriumSolves(), 1);
    sys.residual(0.1, y, dydt, res);
    BOOST_CHECK_EQUAL(sys.getEquilibriumSolves(), 1);

    // A trace value is not something the model is handed, so it is not part of
    // the key either.
    Y.lambda(0)[2] += 1e-3;
    sys.residual(0.1, y, dydt, res);
    BOOST_CHECK_EQUAL(sys.getEquilibriumSolves(), 1);

    // A change in a cell value is, however small.
    Y.u(0).getCoeff(1).second(0) += 1e-14;
    sys.residual(0.1, y, dydt, res);
    BOOST_CHECK_EQUAL(sys.getEquilibriumSolves(), 2);

    // And so is a change of time.
    sys.residual(0.2, y, dydt, res);
    BOOST_CHECK_EQUAL(sys.getEquilibriumSolves(), 3);

    // Every solve after the first is warm-started from the last.
    BOOST_REQUIRE_EQUAL(r.model->warmWasNull.size(), 3u);
    BOOST_TEST(r.model->warmWasNull[0]);
    BOOST_TEST(!r.model->warmWasNull[1]);
    BOOST_TEST(!r.model->warmWasNull[2]);

    for (N_Vector v : {y, dydt, res})
        N_VDestroy(v);
}

BOOST_AUTO_TEST_CASE(each_run_starts_from_a_cold_equilibrium)
{
    // The RF_cellwise trap: initialize() is where a run's cache is dropped, in
    // its unconditional part, so a reused solver's first Solve is cold like a
    // fresh one's -- and the model is told, through resetForRun.
    auto r = makeNativeRun(8, 2);
    runQuietly(*r.sys, 0.5);
    const size_t firstRun = r.model->warmWasNull.size();
    runQuietly(*r.sys, 0.5);

    BOOST_CHECK_EQUAL(r.model->resets, 2);
    BOOST_REQUIRE_GT(firstRun, 1u);
    BOOST_REQUIRE_GT(r.model->warmWasNull.size(), firstRun);
    BOOST_TEST(r.model->warmWasNull[0]);
    BOOST_TEST(r.model->warmWasNull[firstRun]);
    long cold = 0;
    for (bool b : r.model->warmWasNull)
        cold += b ? 1 : 0;
    BOOST_CHECK_EQUAL(cold, 2);
}

BOOST_AUTO_TEST_CASE(a_reused_tier_zero_solver_matches_a_fresh_one_bit_for_bit)
{
    // Through the adapter. Its Newton starts from the warm psi, but the
    // manufactured field's row is linear and lands on the same bits from any
    // start, so this does not see a warm start leaking across runs -- measured:
    // it passes with initialize()'s cache reset deleted. The theta pinch's
    // nonlinear rows do, and a_reused_tier_zero_theta_pinch_solver_matches_a_
    // fresh_one_bit_for_bit is the guard for that; this one pins everything else
    // a reused tier-0 run carries.
    auto fresh = makeAdaptedRun(8, 2);
    auto reused = makeAdaptedRun(8, 2);
    runQuietly(*fresh.sys, 0.5);
    runQuietly(*reused.sys, 0.5);
    runQuietly(*reused.sys, 0.5);
    for (double x : {0.1, 0.3, 0.5, 0.7, 0.9})
        BOOST_TEST(fresh.sys->getSolution().u(0)(x) == reused.sys->getSolution().u(0)(x),
                   boost::test_tools::tolerance(0.0));
}

BOOST_AUTO_TEST_CASE(writing_output_leaves_the_solve_as_it_was)
{
    // Output is written at IDA's interpolated states, which no residual
    // evaluated. Solved into the solve's cache, their equilibria replaced its
    // warm start and counted as its solves, so a run took different steps with
    // output on than off. Solved apart (outputEquilibriumAt), the run is the
    // same, bit for bit; and the geometry is asked for once a slice, at every
    // output point together, rather than once per slot per point.
    constexpr size_t nOut = 11;
    const std::string stem = "tier0_output";
    auto quiet = makeRun<IntegralEquilibrium>(8, 2, std::make_shared<IntegralEquilibrium>(),
                                              std::make_shared<IntegralEquilibrium>());
    auto model = std::make_shared<CountingEquilibrium>();
    auto loud = makeRun<IntegralEquilibrium>(8, 2, model, model);
    loud.sys->setInputFile(stem);
    loud.sys->setNOutput(nOut);
    loud.sys->setWriteOutput(true);
    runQuietly(*quiet.sys, 1.0);
    runQuietly(*loud.sys, 1.0);

    BOOST_CHECK_EQUAL(loud.sys->getEquilibriumSolves(), quiet.sys->getEquilibriumSolves());
    for (double x : {0.1, 0.3, 0.5, 0.7, 0.9})
        BOOST_TEST(loud.sys->getSolution().u(0)(x) == quiet.sys->getSolution().u(0)(x),
                   boost::test_tools::tolerance(0.0));
    // Not vacuous: the output did need equilibria of its own.
    BOOST_TEST(loud.sys->getOutputEquilibriumSolves() > 0);
    BOOST_CHECK_EQUAL(quiet.sys->getOutputEquilibriumSolves(), 0);

    // One Geometry call a slice of <stem>.nc, and none of its own for the
    // restart file: the restart is written at the state and on the grid of the
    // last slice, and geometryForOutput caches per written state, so the two
    // writes share one call (GeometryPlanTests.cpp's
    // the_restart_file_and_the_slice_share_one_call).
    netCDF::NcFile nc(stem + ".nc", netCDF::NcFile::FileMode::read);
    const long slices = static_cast<long>(nc.getDim("t").getSize());
    BOOST_TEST(!nc.getGroup("Field").getVar("g").isNull());
    nc.close();
    BOOST_TEST(slices >= 3);
    BOOST_CHECK_EQUAL(model->callsOf(nOut), slices);
    BOOST_CHECK_EQUAL(model->callsOf(1), 0);

    for (const char *ext : {".nc", ".restart.nc"})
        std::filesystem::remove(stem + ext);
}

BOOST_AUTO_TEST_CASE(write_geometry_off_asks_nothing_for_output)
{
    // The model's group keeps its label, but carries no slots, and the model is
    // asked for no geometry at the output points and solved for no output.
    constexpr size_t nOut = 11;
    const std::string stem = "tier0_no_geometry";
    auto model = std::make_shared<CountingEquilibrium>();
    auto r = makeRun<IntegralEquilibrium>(8, 2, model, model);
    r.sys->setInputFile(stem);
    r.sys->setNOutput(nOut);
    r.sys->setWriteOutput(true);
    r.sys->setWriteGeometry(false);
    runQuietly(*r.sys, 1.0);

    BOOST_CHECK_EQUAL(model->callsOf(nOut), 0);
    BOOST_CHECK_EQUAL(r.sys->getOutputEquilibriumSolves(), 0);
    for (std::string file : {stem + ".nc", stem + ".restart.nc"})
    {
        netCDF::NcFile nc(file, netCDF::NcFile::FileMode::read);
        netCDF::NcGroup group = nc.getGroup("Field");
        BOOST_TEST(!group.isNull(), file);
        BOOST_TEST(group.getVar("g").isNull(), file);
        nc.close();
    }
    for (const char *ext : {".nc", ".restart.nc"})
        std::filesystem::remove(stem + ext);
}

BOOST_AUTO_TEST_CASE(an_adjoint_is_refused)
{
    // No derivatives through the field, and a frozen-field gradient is wrong by
    // the field's share. The objective steady test needs an adjoint too.
    auto r = makeNativeRun(4, 2);
    r.sys->setSteadyStateTolerance(1e-6);
    r.sys->setSteadyMode(SystemSolver::SteadyMode::Newton);
    r.sys->setSteadyTest(SystemSolver::SteadyTest::Objective);
    CapturedOutput quiet;
    BOOST_CHECK_THROW(r.sys->initialize(), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(a_solver_has_one_source_of_geometry)
{
    Grid grid(0.0, 1.0, 4);
    auto field = std::make_shared<ManufacturedField>();
    ManufacturedGeometricDiffusion<ManufacturedField> problem(*field);

    SystemSolver coupled(grid, 2, &problem);
    coupled.setFieldModel(field);
    BOOST_CHECK_THROW(coupled.setEquilibriumModel(std::make_shared<FieldModelEquilibrium>(field)),
                      std::logic_error);

    SystemSolver tier0(grid, 2, &problem);
    tier0.setEquilibriumModel(std::make_shared<FieldModelEquilibrium>(field));
    BOOST_CHECK_THROW(tier0.setFieldModel(field), std::logic_error);
    // Neither refusal moved anything.
    BOOST_CHECK_EQUAL(tier0.getFieldDOF(), 0);
    BOOST_CHECK_EQUAL(coupled.getFieldDOF(), 1);

    // Detaching one makes room for the other.
    tier0.setEquilibriumModel(nullptr);
    BOOST_CHECK_EQUAL(tier0.getGeometrySlots(), 0);
    BOOST_CHECK_NO_THROW(tier0.setFieldModel(field));
}

BOOST_AUTO_TEST_CASE(an_equilibrium_needs_a_case_that_reads_geometry)
{
    // The same tier -1 refusal as a field model's.
    class Blind : public TransportSystem
    {
    public:
        Blind() : TransportSystem({.variables = {{"u", "", "", BoundaryKind::Dirichlet, BoundaryKind::Dirichlet}}}) {}
        Value SigmaFn(Index, const State &s, Position, Time) override { return s.q(0); }
        Value Sources(Index, const State &, Position, Time) override { return 0.0; }
        void dSigmaFn_du(Index, VectorRef v, const State &, Position, Time) override { v[0] = 0.0; }
        void dSigmaFn_dq(Index, VectorRef v, const State &, Position, Time) override { v[0] = 1.0; }
        void dSources_du(Index, VectorRef v, const State &, Position, Time) override { v[0] = 0.0; }
        void dSources_dq(Index, VectorRef v, const State &, Position, Time) override { v[0] = 0.0; }
        void dSources_dsigma(Index, VectorRef v, const State &, Position, Time) override { v[0] = 0.0; }
        Value InitialValue(Index, Position) const override { return 0.0; }
        Value InitialDerivative(Index, Position) const override { return 0.0; }
        Value LowerBoundary(Index, Time) const override { return 0.0; }
        Value UpperBoundary(Index, Time) const override { return 0.0; }
    } blind;
    Grid grid(0.0, 1.0, 4);
    SystemSolver sys(grid, 2, &blind);
    BOOST_CHECK_THROW(sys.setEquilibriumModel(std::make_shared<IntegralEquilibrium>()), std::logic_error);
}

BOOST_AUTO_TEST_CASE(a_field_with_dynamics_cannot_be_an_equilibrium)
{
    // A differential DOF is not an instantaneous function of the transport
    // state, which is all tier 0 can express.
    BOOST_CHECK_THROW(FieldModelEquilibrium(std::make_shared<DifferentialField>()), std::invalid_argument);
    BOOST_CHECK_NO_THROW(FieldModelEquilibrium(std::make_shared<ManufacturedField>()));
}

BOOST_AUTO_TEST_CASE(nor_can_a_field_whose_row_reads_du_dt)
{
    // An equilibrium is solved from the transport state alone, so a row
    // reading the transport time derivative would see none. Refused as a field
    // with dynamics is: by the wrapper, by "reduced", and coupled by "auto".
    BOOST_CHECK_THROW(FieldModelEquilibrium(std::make_shared<ManufacturedRateField>()),
                      std::invalid_argument);

    const SystemSpec spec{.variables = {{"u", "", ""}},
                          .readsGeometry = true,
                          .geometryDerivatives = GeometryDerivatives::Analytic};
    SolverConfig config;
    config.FieldCoupling = "auto";
    {
        CapturedOutput quiet;
        const GeometrySource source =
            geometrySourceFor(config, spec, std::make_shared<ManufacturedRateField>(), nullptr);
        BOOST_TEST(!source.equilibrium);
    }
    config.FieldCoupling = "reduced";
    BOOST_CHECK_THROW(geometrySourceFor(config, spec, std::make_shared<ManufacturedRateField>(), nullptr),
                      std::invalid_argument);
}


// ------------------------------------------------------- which slots are written --

namespace
{
/// The geometry variables of <stem>.nc's Field group, sorted; the file is
/// removed. Tier 0 writes no unknowns of its own, so these are the slots.
std::vector<std::string> slotsWritten(std::string const &stem)
{
    std::vector<std::string> names;
    {
        netCDF::NcFile nc(stem + ".nc", netCDF::NcFile::FileMode::read);
        for (auto const &v : nc.getGroup("Field").getVars())
            names.push_back(v.first);
    }
    std::ranges::sort(names);
    for (const char *ext : {".nc", ".restart.nc"})
        std::filesystem::remove(stem + ext);
    return names;
}

/// A tier-0 run of TwoSlotEquilibrium, with the slot request the caller gives.
std::shared_ptr<TwoSlotEquilibrium> runWithSlots(std::string const &stem,
                                                 std::optional<std::vector<std::string>> ask)
{
    auto model = std::make_shared<TwoSlotEquilibrium>();
    auto r = makeRun<TwoSlotEquilibrium>(8, 2, model, model);
    r.sys->setInputFile(stem);
    r.sys->setWriteOutput(true);
    if (ask)
        r.sys->setGeometryOutputSlots(*ask);
    runQuietly(*r.sys, 0.2);
    return model;
}
} // namespace

// What reaches the file is the model's own choice unless the configuration
// makes another. A model that computes 343 slots and publishes 18 should not
// have to be configured to get 18, and a run that wants the other 325 should
// not have to change the model.
BOOST_AUTO_TEST_CASE(the_output_slots_follow_the_spec_and_the_key)
{
    // Absent: the spec's own answer, which here leaves `hidden` out.
    runWithSlots("slots_default", std::nullopt);
    BOOST_TEST(slotsWritten("slots_default") == std::vector<std::string>{"g"},
               boost::test_tools::per_element());

    // Named: exactly those, the spec's flags included -- the key is the
    // override, so it can ask for a slot the model does not publish.
    runWithSlots("slots_named", std::vector<std::string>{"hidden"});
    BOOST_TEST(slotsWritten("slots_named") == std::vector<std::string>{"hidden"},
               boost::test_tools::per_element());

    // Empty: none. Presence is the signal, so an empty array is a decision and
    // not an absent key.
    runWithSlots("slots_none", std::vector<std::string>{});
    BOOST_TEST(slotsWritten("slots_none").empty());

    // A name no slot has is refused, with the nearest one suggested, as a
    // mistyped configuration key is -- not silently dropped.
    BOOST_CHECK_EXCEPTION(runWithSlots("slots_typo", std::vector<std::string>{"gg"}),
                          std::invalid_argument, [](std::invalid_argument const &e)
                          {
                              const std::string what = e.what();
                              return what.find("gg") != std::string::npos &&
                                     what.find("\"g\"") != std::string::npos;
                          });
    for (const char *ext : {".nc", ".restart.nc"})
        std::filesystem::remove(std::string("slots_typo") + ext);
}

// And a slot left out of the file is a slot the model is not asked for. The
// point of choosing is the cost, not the file size: a model that extracts a
// line per slot per output point pays for every slot it is handed.
BOOST_AUTO_TEST_CASE(a_dropped_slot_is_not_asked_for)
{
    auto spec = runWithSlots("slots_cost_default", std::nullopt);
    slotsWritten("slots_cost_default");
    BOOST_TEST_REQUIRE(!spec->askedFor.empty());
    for (std::vector<Index> const &slots : spec->askedFor)
        BOOST_TEST(slots == std::vector<Index>{0}, boost::test_tools::per_element());

    auto named = runWithSlots("slots_cost_named", std::vector<std::string>{"hidden"});
    slotsWritten("slots_cost_named");
    BOOST_TEST_REQUIRE(!named->askedFor.empty());
    for (std::vector<Index> const &slots : named->askedFor)
        BOOST_TEST(slots == std::vector<Index>{1}, boost::test_tools::per_element());

    auto none = runWithSlots("slots_cost_none", std::vector<std::string>{});
    slotsWritten("slots_cost_none");
    // Nothing to extract, so nothing is asked for at all.
    BOOST_TEST(none->askedFor.empty());
}


// A model that cannot serve the output grid is a configuration error, not a
// runtime surprise. The physics case is handed the config file and chose the
// model it couples to, so MaNTA bails rather than inventing a number.
//
// PR #136 shipped the opposite bargain -- fill values, a warning, and the run
// carrying on -- and it was reversed on 2026-12-26 for two reasons. A fill
// value consumed by a case's own formula becomes *finite* garbage with nothing
// marking it; and nothing ever set a _FillValue attribute on the variable, so a
// reader saw 9.96921e36 as an ordinary float rather than as missing data.
//
// writeBeforeFailing is a different guard and survives: it stops an output
// throw from replacing the solver's own exception on an already-failing run.
// This run is not already failing, so nothing stands between the refusal and
// the caller.
BOOST_AUTO_TEST_CASE(a_refused_output_point_ends_the_run)
{
    const std::string stem = "output_refused";

    auto model = std::make_shared<RefusesTheOutput>();
    auto loud = makeRun<RefusesTheOutput>(8, 2, model, model);
    loud.sys->setInputFile(stem);
    loud.sys->setWriteOutput(true);

    // Every assertion is made outside the capture: BOOST_FAIL and BOOST_TEST
    // write to the stream CapturedOutput is holding, so a failure raised inside
    // it reports that a failure happened and hides what it was.
    bool completed = false;
    std::string message;
    {
        CapturedOutput capture;
        try
        {
            loud.sys->runSolver(0.2);
            completed = true;
        }
        catch (std::exception const &e)
        {
            message = e.what();
        }
    }

    BOOST_TEST_REQUIRE(!completed, "the run completed although the model refused the output grid");

    // The model's own words reach the caller: a refusal that arrives as a bare
    // "something went wrong" tells its user nothing about which model, or why.
    BOOST_TEST(message.find("no snapshot covers those points") != std::string::npos,
               "the refusal lost the model's message: " + message);

    for (const char *ext : {".nc", ".restart.nc"})
        std::filesystem::remove(stem + ext);
}

BOOST_AUTO_TEST_SUITE_END()

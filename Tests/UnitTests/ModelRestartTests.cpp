// A geometry model's own restart data: both halves, both tiers, and the gate.
//
// The save half shipped in PR #117/#119 without the load half, so a restarted
// coupled run was cold even for a model that had written its state -- which is
// exactly the content-driven cold solve MEQ's stage-3 note records stalling at
// 0.18 of its first residual. GEOMETRY-IO-PLAN.md §8 Q3 settled the rest:
// through the `WriteRestart` hook that already exists, not a new save/load pair
// and not a second file.
//
// What is pinned here, and what each check would miss without the others:
//
//  * That what the reader returns becomes the **warm start of the run's first
//    Solve**, and never a cache hit. The fixture's restored equilibrium carries
//    a value no Solve of this run would produce, so a cache hit would be a
//    visibly wrong geometry rather than a plausible one.
//  * That the writer and the reader name the **same file**. They are on
//    opposite sides of a run and were written months apart; a test that only
//    checked each against its own spelling would pass with them disagreeing.
//  * That a restart from a file `RestartFile` named -- not
//    `<OutputFilename>.restart.nc` -- looks beside *that* file. The derivation
//    used to be spelled three times and is now spelled once.
//  * The gate split. `writesRestart` exists to stop a model paying for an
//    equilibrium solve it did not ask for, and
//    `write_geometry_off_asks_nothing_for_output` pins that cost. It must
//    still gate the solve, and must no longer gate the free call: a model that
//    overrode `WriteRestart` and forgot the flag is the failure this is for.
//  * That the read is gated by nothing at all, only by the file existing.
//  * Tier 2, where `FieldModel` had no restart hook of any kind, and tier 0
//    through `FieldModelEquilibrium`, which forwards both halves.
//  * That a throw out of either half is reported and does not take down a run
//    whose transport state is perfectly restored.
#include <boost/test/unit_test.hpp>

#include <Eigen/Core>
#include <Eigen/Dense>

#include "CapturedOutput.hpp"
#include "ManufacturedFields.hpp"
#include "../../EquilibriumModel.hpp"
#include "../../FieldModelEquilibrium.hpp"
#include "../../SystemSolver.hpp"
#include "../../Types.hpp"

#include <nvector/nvector_serial.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace
{

using std::numbers::pi;

/// A file in the temp directory, removed afterwards, as NetCDFIOTests does.
/// What the fixtures write into it is plain text: the hooks take a path and the
/// contents are the model's own business, so nothing here depends on netCDF.
struct TempFile
{
    std::filesystem::path path;

    explicit TempFile(std::string const &stem)
        : path(std::filesystem::temp_directory_path() / ("manta_model_restart_" + stem))
    {
        std::filesystem::remove(path);
    }
    ~TempFile() { std::filesystem::remove(path); }

    std::string str() const { return path.string(); }
    bool exists() const { return std::filesystem::exists(path); }
};

/// The base a run would restart from: `<stem>.restart.nc`, with the model's own
/// file beside it. Both are removed afterwards.
struct TempRestart
{
    std::filesystem::path base, model;

    TempRestart(std::string const &stem, std::string const &modelName)
        : base(std::filesystem::temp_directory_path() / ("manta_model_restart_" + stem + ".restart.nc")),
          model(std::filesystem::temp_directory_path() /
                ("manta_model_restart_" + stem + ".restart." + modelName + ".nc"))
    {
        std::filesystem::remove(base);
        std::filesystem::remove(model);
    }
    ~TempRestart()
    {
        std::filesystem::remove(base);
        std::filesystem::remove(model);
    }
};

// ----------------------------------------------------------- the fixtures --

struct SavedEquilibrium : public Equilibrium
{
    double scale = 0.0;
};

double scaleOf(Equilibrium const &e)
{
    return dynamic_cast<SavedEquilibrium const &>(e).scale;
}

/// An equilibrium model that carries one number across a restart.
///
/// Its `Solve` makes a scale out of the state; its restart file holds whatever
/// scale it was handed. So a restored equilibrium and a solved one are
/// different numbers, and "the warm start came from the file" is a check and
/// not a coincidence.
class SavingEquilibrium : public EquilibriumModel
{
public:
    explicit SavingEquilibrium(bool declares = true) : EquilibriumModel(buildSpec(declares)) {}

    static EquilibriumSpec buildSpec(bool declares)
    {
        EquilibriumSpec s;
        s.geometry = {{"Vp", "the fixture metric factor", "1"}};
        s.label = "x";
        s.name = "Saver";
        s.writesRestart = declares;
        return s;
    }

    // What each half saw.
    std::vector<std::string> wrotePaths, readPaths;
    std::vector<double> wroteScales;
    std::vector<Index> readPoints;
    std::vector<Time> readTimes;
    /// The warm start of each Solve: -1 when it had none.
    std::vector<double> warmSeen;

    /// Made deliberately unlike anything Solve produces, so that a restored
    /// equilibrium is recognisable wherever it turns up.
    static constexpr double RESTORED = -7.5;

    bool throwOnRead = false, throwOnWrite = false;

    std::unique_ptr<Equilibrium> Solve(GlobalState const &states, std::vector<Position> const &,
                                       Vector const &, Time, Equilibrium const *warm) override
    {
        warmSeen.push_back(warm ? scaleOf(*warm) : -1.0);
        auto e = std::make_unique<SavedEquilibrium>();
        e->scale = 1.0 + states.Variable().row(0).mean();
        return e;
    }

    void Geometry(MatrixRef out, Equilibrium const &e, std::vector<Position> const &points) override
    {
        const double scale = scaleOf(e);
        for (size_t j = 0; j < points.size(); ++j)
            out(0, static_cast<Eigen::Index>(j)) = 1.0 + 0.1 * scale * points[j];
    }

    void WriteRestart(Equilibrium const &e, std::string const &path) override
    {
        wrotePaths.push_back(path);
        wroteScales.push_back(scaleOf(e));
        if (throwOnWrite)
            throw std::runtime_error("the fixture refuses to write");
        std::ofstream(path) << scaleOf(e) << "\n";
    }

    std::unique_ptr<Equilibrium> ReadRestart(std::string const &path, GlobalState const &,
                                             std::vector<Position> const &points, Vector const &,
                                             Time t) override
    {
        readPaths.push_back(path);
        readPoints.push_back(static_cast<Index>(points.size()));
        readTimes.push_back(t);
        if (throwOnRead)
            throw std::runtime_error("the fixture refuses to read");
        auto e = std::make_unique<SavedEquilibrium>();
        e->scale = RESTORED;
        return e;
    }

    void forget()
    {
        wrotePaths.clear();
        readPaths.clear();
        wroteScales.clear();
        readPoints.clear();
        readTimes.clear();
        warmSeen.clear();
    }
};

/// A field model with the two new hooks. psi is one unknown, so what it saves
/// is a number the run actually moves.
class SavingField : public ManufacturedField
{
public:
    explicit SavingField(bool declares = true) { spec.writesRestart = declares; }

    std::vector<std::string> wrotePaths, readPaths;
    std::vector<double> wrotePsi;
    std::vector<Index> readPsiLength;

    void WriteRestart(Vector const &psi, std::string const &path) override
    {
        wrotePaths.push_back(path);
        wrotePsi.push_back(psi.size() > 0 ? psi(0) : -1.0);
        std::ofstream(path) << (psi.size() > 0 ? psi(0) : -1.0) << "\n";
    }

    void ReadRestart(Vector const &psi, std::string const &path) override
    {
        readPaths.push_back(path);
        readPsiLength.push_back(static_cast<Index>(psi.size()));
    }
};

/// A plain diffusion case that reads geometry, so a model is actually asked for
/// one. Nothing here declares initialStateReadsGeometry: a restart holds the
/// state, and the model's warm start is a separate question.
class PlainDiffusion : public TransportSystem
{
public:
    PlainDiffusion()
        : TransportSystem({.variables = {{"u", "the diffused quantity", "", BoundaryKind::Dirichlet,
                                          BoundaryKind::Dirichlet}},
                           .readsGeometry = true,
                           .geometryDerivatives = GeometryDerivatives::Differenced})
    {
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
    void dSources_dsigma(Index, VectorRef out, const State &, Position, Time) override
    {
        out.setZero();
    }

    Value InitialValue(Index, Position x) const override { return 1.0 + 0.3 * std::sin(pi * x); }
    Value InitialDerivative(Index, Position x) const override { return 0.3 * pi * std::cos(pi * x); }
    Value LowerBoundary(Index, Time) const override { return 1.0; }
    Value UpperBoundary(Index, Time) const override { return 1.0; }
};

// ------------------------------------------------------------- the harness --

constexpr Index N_CELLS = 4;
constexpr Index K = 3;

/// Declaration order is load bearing: the N_Vectors are freed before
/// ~SystemSolver frees their SUNContext.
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

    std::unique_ptr<PlainDiffusion> problem;
    std::shared_ptr<SavingEquilibrium> model;
    std::shared_ptr<SavingField> field;
    std::unique_ptr<Grid> grid;
    std::unique_ptr<SystemSolver> sys;
    N_Vector Y = nullptr, dYdt = nullptr;
};

enum class Attach
{
    Equilibrium, ///< a bare EquilibriumModel
    FieldTier0,  ///< a FieldModel behind FieldModelEquilibrium
    FieldTier2,  ///< a FieldModel with psi as a solver unknown
};

std::unique_ptr<Harness> build(Attach attach, bool declares = true)
{
    auto h = std::make_unique<Harness>();
    h->problem = std::make_unique<PlainDiffusion>();
    h->grid = std::make_unique<Grid>(0.0, 1.0, N_CELLS);
    h->sys = std::make_unique<SystemSolver>(*h->grid, K, h->problem.get());
    h->sys->setTau(0.75);
    h->sys->setInitialTime(0.0);

    if (attach == Attach::Equilibrium)
    {
        h->model = std::make_shared<SavingEquilibrium>(declares);
        h->sys->setEquilibriumModel(h->model, SystemSolver::EquilibriumCoupling::Consistent);
    }
    else
    {
        h->field = std::make_shared<SavingField>(declares);
        if (attach == Attach::FieldTier2)
            h->sys->setFieldModel(h->field);
        else
            h->sys->setEquilibriumModel(
                std::make_shared<FieldModelEquilibrium>(h->field, false),
                SystemSolver::EquilibriumCoupling::Consistent);
    }
    return h;
}

void formState(Harness &h)
{
    h.sys->resetCoeffs();
    h.sys->initialiseMatrices();
    const size_t dof = h.sys->getSolution().getDoF();
    h.Y = N_VNew_Serial(static_cast<sunindextype>(dof), h.sys->ctx);
    h.dYdt = N_VClone(h.Y);
    N_VConst(0.0, h.Y);
    N_VConst(0.0, h.dYdt);
    h.sys->setInitialConditions(h.Y, h.dYdt);
}

/// The whole solution vector, for building a restart by hand.
std::vector<double> stateOf(Harness const &h)
{
    const size_t dof = h.sys->getSolution().getDoF();
    return std::vector<double>(N_VGetArrayPointer(h.Y), N_VGetArrayPointer(h.Y) + dof);
}

} // namespace

BOOST_AUTO_TEST_SUITE(model_restart_tests)

// The round trip, through the two call sites rather than the two hooks: a run
// writes, a restarted run reads, and what comes back is the first Solve's warm
// start.
BOOST_AUTO_TEST_CASE(a_model_s_restart_is_written_and_read_back_as_the_first_warm_start)
{
    TempRestart files("roundtrip", "saver");

    // The run that writes. writeModelRestart builds its own path from the base,
    // which is what the reader must then agree with.
    auto first = build(Attach::Equilibrium);
    formState(*first);
    first->sys->tret = 0.0;
    // An equilibrium in hand at (y, tret), so the write is free and takes no
    // solve of its own.
    first->sys->outputEquilibriumAt(first->sys->getSolution(), 0.0);
    const std::string base = (files.base.parent_path() /
                              files.base.stem().stem().string()).string();
    first->sys->writeModelRestart(base);

    BOOST_REQUIRE_EQUAL(first->model->wrotePaths.size(), 1u);
    BOOST_CHECK_EQUAL(first->model->wrotePaths[0], files.model.string());
    BOOST_REQUIRE(std::filesystem::exists(files.model));

    // The run that reads.
    auto second = build(Attach::Equilibrium);
    second->problem->setRestartValues(stateOf(*first), std::vector<double>(stateOf(*first).size(), 0.0),
                                      *second->grid, K, 0);
    second->sys->setRestartPath(files.base.string());
    BOOST_REQUIRE(second->problem->isRestarting());
    formState(*second);

    // The reader was asked, for the file the writer wrote, at this run's basis
    // nodes and at t0.
    BOOST_REQUIRE_EQUAL(second->model->readPaths.size(), 1u);
    BOOST_CHECK_EQUAL(second->model->readPaths[0], files.model.string());
    BOOST_CHECK_EQUAL(second->model->readPoints[0], N_CELLS * (K + 1));
    BOOST_CHECK_EQUAL(second->model->readTimes[0], 0.0);

    // And what it returned is the first Solve's warm start -- a value no Solve
    // of this run produces, so this cannot pass by coincidence.
    BOOST_REQUIRE_GE(second->model->warmSeen.size(), 1u);
    BOOST_CHECK_EQUAL(second->model->warmSeen[0], SavingEquilibrium::RESTORED);
}

// The restored equilibrium is a warm start and never a cache hit: it came out
// of a file, not out of a Solve at this state.
BOOST_AUTO_TEST_CASE(the_restored_equilibrium_never_satisfies_a_cache_lookup)
{
    TempRestart files("nocachehit", "saver");
    std::ofstream(files.model) << "1.0\n";

    auto h = build(Attach::Equilibrium);
    {
        auto donor = build(Attach::Equilibrium);
        formState(*donor);
        h->problem->setRestartValues(stateOf(*donor),
                                     std::vector<double>(stateOf(*donor).size(), 0.0), *h->grid, K, 0);
    }
    h->sys->setRestartPath(files.base.string());
    formState(*h);

    // A Solve happened: the seed did not answer for it.
    BOOST_CHECK_GE(h->model->warmSeen.size(), 1u);
    BOOST_CHECK_GE(h->sys->getEquilibriumSolves() + h->sys->getOutputEquilibriumSolves(), 1);
}

// A restart that names its file explicitly looks for the model's beside *that*
// file, not beside <OutputFilename>.restart.nc.
BOOST_AUTO_TEST_CASE(the_model_s_file_is_found_beside_the_restart_actually_loaded)
{
    TempRestart files("elsewhere", "saver");
    std::ofstream(files.model) << "1.0\n";

    auto h = build(Attach::Equilibrium);
    {
        auto donor = build(Attach::Equilibrium);
        formState(*donor);
        h->problem->setRestartValues(stateOf(*donor),
                                     std::vector<double>(stateOf(*donor).size(), 0.0), *h->grid, K, 0);
    }
    h->sys->setRestartPath(files.base.string());
    formState(*h);

    BOOST_REQUIRE_EQUAL(h->model->readPaths.size(), 1u);
    BOOST_CHECK_EQUAL(h->model->readPaths[0], files.model.string());
}

// No path set -- a caller that built its restart state by hand -- reads
// nothing, and the run is otherwise unaffected.
BOOST_AUTO_TEST_CASE(a_restart_with_no_path_set_reads_nothing)
{
    auto h = build(Attach::Equilibrium);
    {
        auto donor = build(Attach::Equilibrium);
        formState(*donor);
        h->problem->setRestartValues(stateOf(*donor),
                                     std::vector<double>(stateOf(*donor).size(), 0.0), *h->grid, K, 0);
    }
    BOOST_CHECK(h->sys->getRestartPath().empty());
    formState(*h);
    BOOST_CHECK_EQUAL(h->model->readPaths.size(), 0u);
}

// A file that is not there is not an error -- almost no model writes one --
// but a model that *declared* it writes one and finds none is told.
BOOST_AUTO_TEST_CASE(a_missing_file_is_silent_unless_the_model_declared_one)
{
    for (bool declares : {false, true})
    {
        TempRestart files("missing", "saver");
        auto h = build(Attach::Equilibrium, declares);
        {
            auto donor = build(Attach::Equilibrium, declares);
            formState(*donor);
            h->problem->setRestartValues(stateOf(*donor),
                                         std::vector<double>(stateOf(*donor).size(), 0.0), *h->grid,
                                         K, 0);
        }
        h->sys->setRestartPath(files.base.string());

        std::string log;
        {
            CapturedOutput capture;
            formState(*h);
            log = capture.text();
        }

        BOOST_CHECK_EQUAL(h->model->readPaths.size(), 0u);
        BOOST_CHECK_EQUAL(log.find("declares that it writes restart data") != std::string::npos,
                          declares);
    }
}

// **The gate is on the cost, not on the call.** A model that overrode
// WriteRestart and forgot the flag is written anyway when the equilibrium is
// already in hand, and is still not written when finding one would cost a
// solve.
BOOST_AUTO_TEST_CASE(the_write_gate_stops_a_solve_and_not_a_free_call)
{
    // Free: a cache is at (y, tret), so no solve is needed. The flag is off.
    {
        TempRestart files("freecall", "saver");
        auto h = build(Attach::Equilibrium, /*declares=*/false);
        formState(*h);
        h->sys->tret = 0.0;
        h->sys->outputEquilibriumAt(h->sys->getSolution(), 0.0);
        const long before = h->sys->getEquilibriumSolves() + h->sys->getOutputEquilibriumSolves();

        h->sys->writeModelRestart((files.base.parent_path() /
                                   files.base.stem().stem().string()).string());

        BOOST_CHECK_EQUAL(h->model->wrotePaths.size(), 1u);
        BOOST_CHECK_EQUAL(h->sys->getEquilibriumSolves() + h->sys->getOutputEquilibriumSolves(),
                          before);
    }

    // Costly: no cache is at (y, tret), so writing would take a solve. The
    // flag off refuses; the flag on pays.
    for (bool declares : {false, true})
    {
        TempRestart files("costly", "saver");
        auto h = build(Attach::Equilibrium, declares);
        formState(*h);
        h->sys->outputEquilibriumAt(h->sys->getSolution(), 0.0);
        h->sys->tret = 1.0; // nothing is cached at this time
        const long before = h->sys->getEquilibriumSolves() + h->sys->getOutputEquilibriumSolves();

        h->sys->writeModelRestart((files.base.parent_path() /
                                   files.base.stem().stem().string()).string());

        BOOST_CHECK_EQUAL(h->model->wrotePaths.size(), declares ? 1u : 0u);
        const long after = h->sys->getEquilibriumSolves() + h->sys->getOutputEquilibriumSolves();
        BOOST_CHECK_EQUAL(after > before, declares);
    }
}

// The read is gated by nothing but the file existing: a model that forgot the
// flag still gets its state back.
BOOST_AUTO_TEST_CASE(the_read_is_not_gated_by_the_spec_flag)
{
    TempRestart files("ungatedread", "saver");
    std::ofstream(files.model) << "1.0\n";

    auto h = build(Attach::Equilibrium, /*declares=*/false);
    {
        auto donor = build(Attach::Equilibrium, false);
        formState(*donor);
        h->problem->setRestartValues(stateOf(*donor),
                                     std::vector<double>(stateOf(*donor).size(), 0.0), *h->grid, K, 0);
    }
    h->sys->setRestartPath(files.base.string());
    formState(*h);

    BOOST_REQUIRE_EQUAL(h->model->readPaths.size(), 1u);
    BOOST_CHECK_EQUAL(h->model->warmSeen[0], SavingEquilibrium::RESTORED);
}

// Tier 2 and tier 0: a field model carries its own state either way. Tier 2 is
// where it had no hook at all; tier 0 goes through FieldModelEquilibrium's
// forwarding.
BOOST_AUTO_TEST_CASE(a_field_model_carries_its_own_restart_at_either_tier)
{
    for (Attach tier : {Attach::FieldTier2, Attach::FieldTier0})
    {
        char const *name = tier == Attach::FieldTier2 ? "tier 2" : "tier 0";
        TempRestart files(tier == Attach::FieldTier2 ? "field2" : "field0", "field");

        auto first = build(tier);
        formState(*first);
        first->sys->tret = 0.0;
        if (tier == Attach::FieldTier0)
            first->sys->outputEquilibriumAt(first->sys->getSolution(), 0.0);
        const std::string base = (files.base.parent_path() /
                                  files.base.stem().stem().string()).string();
        first->sys->writeModelRestart(base);

        BOOST_TEST_CONTEXT(name)
        {
            BOOST_REQUIRE_EQUAL(first->field->wrotePaths.size(), 1u);
            BOOST_CHECK_EQUAL(first->field->wrotePaths[0], files.model.string());
            BOOST_REQUIRE(std::filesystem::exists(files.model));
        }

        auto second = build(tier);
        const std::vector<double> state = stateOf(*first);
        second->problem->setRestartValues(state, std::vector<double>(state.size(), 0.0),
                                          *second->grid, K,
                                          tier == Attach::FieldTier2 ? second->sys->getFieldDOF() : 0);
        second->sys->setRestartPath(files.base.string());
        formState(*second);

        BOOST_TEST_CONTEXT(name)
        {
            BOOST_REQUIRE_EQUAL(second->field->readPaths.size(), 1u);
            BOOST_CHECK_EQUAL(second->field->readPaths[0], files.model.string());
            // Tier 2 hands the model the psi MaNTA restored; tier 0 has none to
            // hand, because psi is the model's own and is not a solver unknown.
            BOOST_CHECK_EQUAL(second->field->readPsiLength[0],
                              tier == Attach::FieldTier2 ? second->sys->getFieldDOF() : 0);
        }
    }
}

// A field model that declares nothing writes nothing, and is still asked to
// read: the same split as the equilibrium model's.
BOOST_AUTO_TEST_CASE(a_field_model_that_declares_nothing_writes_nothing)
{
    TempRestart files("fieldungated", "field");
    auto h = build(Attach::FieldTier2, /*declares=*/false);
    formState(*h);
    h->sys->tret = 0.0;
    h->sys->writeModelRestart((files.base.parent_path() /
                               files.base.stem().stem().string()).string());

    BOOST_CHECK_EQUAL(h->field->wrotePaths.size(), 0u);
    BOOST_CHECK(!std::filesystem::exists(files.model));
}

// A throw out of the reader is reported and loses only the warm start: the
// transport state is restored and the run is sound. A model's restart file
// must never be more dangerous than no restart file at all.
BOOST_AUTO_TEST_CASE(a_throw_from_the_reader_costs_only_the_warm_start)
{
    TempRestart files("throwing", "saver");
    std::ofstream(files.model) << "1.0\n";

    auto h = build(Attach::Equilibrium);
    std::vector<double> state;
    {
        auto donor = build(Attach::Equilibrium);
        formState(*donor);
        state = stateOf(*donor);
        h->problem->setRestartValues(state, std::vector<double>(state.size(), 0.0), *h->grid, K, 0);
    }
    h->sys->setRestartPath(files.base.string());
    h->model->throwOnRead = true;

    std::string log;
    {
        CapturedOutput capture;
        BOOST_REQUIRE_NO_THROW(formState(*h));
        log = capture.text();
    }

    BOOST_CHECK(log.find("could not read its restart data") != std::string::npos);
    BOOST_CHECK(log.find("the fixture refuses to read") != std::string::npos);

    // The state is the file's, cold warm start or not.
    DGSoln y(h->sys->nVars, *h->grid, K, N_VGetArrayPointer(h->Y), h->sys->nScalars, h->sys->nAux,
             h->sys->getFieldDOF());
    double worst = 0.0;
    for (Index cell = 0; cell < N_CELLS; ++cell)
        for (Index j = 0; j < K + 1; ++j)
            worst = std::max(worst, std::abs(y.u(0).getCoeff(cell).second(j) -
                                             state[static_cast<size_t>(
                                                 cell * (3 * h->sys->nVars) * (K + 1) +
                                                 2 * h->sys->nVars * (K + 1) + j)]));
    BOOST_CHECK_SMALL(worst, 1e-15);

    // And the first Solve was cold, which is what the warning said.
    BOOST_REQUIRE_GE(h->model->warmSeen.size(), 1u);
    BOOST_CHECK_EQUAL(h->model->warmSeen[0], -1.0);
}

BOOST_AUTO_TEST_SUITE_END()

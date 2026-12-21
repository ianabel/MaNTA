// MEQ's AS-4: an EquilibriumModel that moves its own mesh inside a coupled run.
//
// Two optional hooks (EquilibriumModel::Adapt, EquilibriumModel::WriteRestart),
// one safe-point entry (SystemSolver::adaptEquilibrium) and the two call sites
// that use it. What these pin is the contract a model is held to -- the
// defaults, the identity convention for "unchanged", and above all that
// *nothing built on the old equilibrium survives an adapt*: the cache key is
// the state's bytes and holds no mesh generation, so an adapt at an unchanged
// state would otherwise be served the equilibrium it just replaced.
//
// EquilibriumTests.cpp owns the cache itself; this file owns what an adapt does
// to it.

#include <boost/test/unit_test.hpp>

#include <Eigen/Core>
#include <Eigen/Dense>

#include "CapturedOutput.hpp"
#include "MMSHarness.hpp"
#include "ManufacturedFields.hpp"
#include "../../EquilibriumModel.hpp"
#include "../../SystemSolver.hpp"

#include <nvector/nvector_serial.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace mms;

namespace
{

/// The smallest model there is: an equilibrium carrying nothing but the
/// generation it was made in, so that a test can tell two of them apart. It
/// defines Solve and Geometry and nothing else, which is the point -- every
/// other hook must be optional, and this class is what proves it.
class MinimalEquilibrium : public EquilibriumModel
{
public:
    MinimalEquilibrium()
        : EquilibriumModel({.geometry = {{"g", "a metric factor", "1"}}, .label = "x", .name = "Minimal"})
    {
    }

    struct Answer : public Equilibrium
    {
        int generation = 0;
    };

    std::unique_ptr<Equilibrium> Solve(GlobalState const &, std::vector<Position> const &, Vector const &,
                                       Time, Equilibrium const *) override
    {
        ++solves;
        auto a = std::make_unique<Answer>();
        a->generation = generation;
        return a;
    }

    void Geometry(MatrixRef g, Equilibrium const &e, std::vector<Position> const &points) override
    {
        const int gen = dynamic_cast<Answer const &>(e).generation;
        for (size_t j = 0; j < points.size(); ++j)
            g(0, static_cast<Eigen::Index>(j)) = static_cast<double>(gen);
    }

    int generation = 0;
    int solves = 0;
};

/// IntegralEquilibrium (EquilibriumTests.cpp) with a mesh generation on it:
/// psi = Int u dx by the weights it is handed, g = 1 + psi c(x) as the
/// manufactured problem wants, and a second slot carrying the generation, so a
/// test can see *which* equilibrium the solver served without reaching into the
/// cache. Its Adapt is whatever the test sets `behaviour` to.
class GenerationEquilibrium : public EquilibriumModel
{
public:
    enum class Behaviour
    {
        Keep,  ///< null: the mesh did not move
        Move,  ///< a new equilibrium, one generation on
        Throw, ///< what MEQ does when its own configuration is not adaptive
    };

    GenerationEquilibrium()
        : EquilibriumModel({.geometry = {{"g", "metric factor multiplying the diffusivity", "1"},
                                         {"gen", "the mesh generation this equilibrium is on", "1"}},
                            .label = "x",
                            .name = "Generation"})
    {
    }

    struct Answer : public Equilibrium
    {
        double psi = 0.0;
        int generation = 0;
    };

    std::unique_ptr<Equilibrium> Solve(GlobalState const &states, std::vector<Position> const &,
                                       Vector const &weights, Time, Equilibrium const *) override
    {
        ++solves;
        auto a = std::make_unique<Answer>();
        a->generation = generation;
        for (Index j = 0; j < weights.size(); ++j)
            a->psi += weights(j) * states[j].u(0);
        return a;
    }

    void Geometry(MatrixRef g, Equilibrium const &e, std::vector<Position> const &points) override
    {
        auto const &a = dynamic_cast<Answer const &>(e);
        for (size_t j = 0; j < points.size(); ++j)
        {
            g(0, static_cast<Eigen::Index>(j)) = 1.0 + a.psi * manufacturedC(points[j]);
            g(1, static_cast<Eigen::Index>(j)) = static_cast<double>(a.generation);
        }
    }

    std::unique_ptr<Equilibrium> Adapt(Equilibrium const &e, GlobalState const &,
                                       std::vector<Position> const &, Vector const &, Time t) override
    {
        ++adapts;
        adaptTimes.push_back(t);
        if (behaviour == Behaviour::Throw)
            throw std::runtime_error("the session adapts only under its own [adaptivity]");
        if (behaviour == Behaviour::Keep)
            return nullptr;

        // A new equilibrium at the same inputs, in the next generation: MEQ's
        // own contract. No Solve -- the state did not move, only the mesh.
        auto a = std::make_unique<Answer>();
        a->psi = dynamic_cast<Answer const &>(e).psi;
        a->generation = ++generation;
        return a;
    }

    void resetForRun() override { ++resets; }

    // What ManufacturedGeometricDiffusion reads its source from.
    Vector fieldExact(Time t) const { return Vector::Constant(1, manufacturedPsiExact(t)); }
    Value geometryExact(Position x, Time t) const { return 1.0 + manufacturedPsiExact(t) * manufacturedC(x); }
    Value dGeometryExact_dx(Position x, Time t) const
    {
        return -manufacturedPsiExact(t) * M_PI * std::sin(M_PI * x);
    }

    Behaviour behaviour = Behaviour::Keep;
    int generation = 0;
    int solves = 0;
    int adapts = 0;
    int resets = 0;
    std::vector<Time> adaptTimes;
};

/// The manufactured coupled problem on a solver of its own, as
/// EquilibriumTests.cpp's Tier0Run is, over GenerationEquilibrium.
struct AdaptRun
{
    std::unique_ptr<Grid> grid;
    std::shared_ptr<GenerationEquilibrium> model;
    std::unique_ptr<ManufacturedGeometricDiffusion<GenerationEquilibrium>> problem;
    std::unique_ptr<SystemSolver> sys;
};

AdaptRun makeAdaptRun(Index nCells = 4, Index k = 2, bool adaptKey = true)
{
    AdaptRun r;
    r.grid = std::make_unique<Grid>(0.0, 1.0, nCells);
    r.model = std::make_shared<GenerationEquilibrium>();
    r.problem = std::make_unique<ManufacturedGeometricDiffusion<GenerationEquilibrium>>(*r.model);
    r.sys = std::make_unique<SystemSolver>(*r.grid, k, r.problem.get());
    SystemSolver &sys = *r.sys;
    sys.setTau(1.0);
    sys.setEquilibriumModel(r.model);
    sys.setAdaptEquilibrium(adaptKey);
    sys.resetCoeffs();
    sys.setInputFile("adapt");
    sys.setOutputCadence(0.5);
    sys.setNOutput(11);
    sys.setInitialTime(0.0);
    sys.setMinStepSize(1e-14);
    sys.setTolerances({1e-10}, 1e-8);
    sys.setWriteOutput(false);
    sys.setWriteDatFile(false);
    return r;
}

/// A state the model can be asked about, with its own N_Vector.
struct Scratch
{
    N_Vector y = nullptr;
    std::unique_ptr<DGSoln> Y;

    Scratch(SystemSolver &sys, Grid const &grid, Index k)
    {
        y = N_VNew_Serial(sys.getSolution().getDoF(), sys.ctx);
        Y = std::make_unique<DGSoln>(1, grid, k, N_VGetArrayPointer(y), 0, 0, 0);
        Y->AssignU([](Index, Position x) { return std::sin(M_PI * x); });
        Y->AssignQ([](Index, Position x) { return M_PI * std::cos(M_PI * x); });
    }
    ~Scratch() { N_VDestroy(y); }
};

} // namespace

BOOST_AUTO_TEST_SUITE(equilibrium_adapt_tests)

// The default is "the mesh did not move". Null, not the argument: Solve hands
// back a unique_ptr and the cache holds a shared_ptr<Equilibrium const>, so a
// C++ model has no way to return the equilibrium it was lent.
BOOST_AUTO_TEST_CASE(the_default_adapt_keeps_the_mesh)
{
    MinimalEquilibrium model;
    GlobalState states(1, 1, 1, 0, 0);
    const std::vector<Position> points{0.0, 1.0};
    const Vector weights = Vector::Constant(2, 0.5);

    std::unique_ptr<Equilibrium> e = model.Solve(states, points, weights, 0.0, nullptr);
    BOOST_REQUIRE(e != nullptr);

    BOOST_TEST(model.Adapt(*e, states, points, weights, 0.0) == nullptr);
}

// The default writes nothing -- not an empty file, nothing. A model with no
// state of its own to carry must leave no file for a restart to find and read
// as authoritative.
BOOST_AUTO_TEST_CASE(the_default_write_restart_writes_nothing)
{
    MinimalEquilibrium model;
    GlobalState states(1, 1, 1, 0, 0);
    const std::vector<Position> points{0.0, 1.0};
    const Vector weights = Vector::Constant(2, 0.5);

    std::unique_ptr<Equilibrium> e = model.Solve(states, points, weights, 0.0, nullptr);
    BOOST_REQUIRE(e != nullptr);

    // Under the build directory, never the checkout: a test writes nothing into
    // the source tree (CLAUDE.md), and CI checks it with git status --ignored.
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "manta-equilibrium-adapt-tests";
    std::filesystem::create_directories(dir);
    const std::filesystem::path path = dir / "nothing.nc";
    std::filesystem::remove(path);

    model.WriteRestart(*e, path.string());

    BOOST_TEST(!std::filesystem::exists(path));
    std::filesystem::remove_all(dir);
}


// ------------------------------------------- the cache fix-up after an adapt --

// The hazard MEQ named, and the reason adaptEquilibrium *replaces* the cache
// rather than dropping it. The key is the state's bytes and the time; it holds
// no mesh generation. An adapt moves the mesh at a state that did not move, so
// a kept entry -- or a dropped one, re-solved at the same bytes -- would serve
// the generation the adapt just replaced.
BOOST_AUTO_TEST_CASE(an_adapt_replaces_the_cache_at_an_unchanged_state)
{
    auto r = makeAdaptRun();
    SystemSolver &sys = *r.sys;
    sys.initialiseMatrices();
    r.model->behaviour = GenerationEquilibrium::Behaviour::Move;
    Scratch s(sys, *r.grid, 2);

    sys.equilibriumAt(*s.Y, 0.1);
    BOOST_REQUIRE_EQUAL(r.model->solves, 1);
    BOOST_REQUIRE_EQUAL(sys.geometryAt(*s.Y, {0.25, 0.75}, 0.1).row(1).maxCoeff(), 0.0);

    BOOST_TEST(sys.adaptEquilibrium(*s.Y, 0.1));

    // The new generation, served at the same state, and no second Solve: the
    // adapted equilibrium is the cache's, not something to be solved for again.
    const Matrix g = sys.geometryAt(*s.Y, {0.25, 0.75}, 0.1);
    BOOST_TEST(g(1, 0) == 1.0);
    BOOST_TEST(g(1, 1) == 1.0);
    BOOST_CHECK_EQUAL(r.model->solves, 1);
    BOOST_CHECK_EQUAL(sys.getEquilibriumAdapts(), 1);
}

// The other two things an adapt invalidates. The output cache is the one most
// likely to hold the old generation at this very state, because an output-time
// adapt is taken from it; reducedBlocks holds a shared_ptr to the equilibrium
// its blocks were built on.
BOOST_AUTO_TEST_CASE(an_adapt_drops_the_output_cache_and_the_reduced_blocks)
{
    auto r = makeAdaptRun();
    SystemSolver &sys = *r.sys;
    sys.initialiseMatrices();
    r.model->behaviour = GenerationEquilibrium::Behaviour::Move;
    Scratch s(sys, *r.grid, 2);

    sys.outputEquilibriumAt(*s.Y, 0.1);
    BOOST_REQUIRE(sys.outputEquilibriumCache.eq != nullptr);
    sys.reducedBlocks.eq = sys.outputEquilibriumCache.eq;

    BOOST_TEST(sys.adaptEquilibrium(*s.Y, 0.1));

    BOOST_TEST(sys.outputEquilibriumCache.eq == nullptr);
    BOOST_TEST(sys.outputEquilibriumCache.input.empty());
    BOOST_TEST(sys.reducedBlocks.eq == nullptr);
    // ...and the solve's own cache holds the new generation instead.
    BOOST_REQUIRE(sys.equilibriumCache.eq != nullptr);
    BOOST_TEST(dynamic_cast<GenerationEquilibrium::Answer const &>(*sys.equilibriumCache.eq).generation == 1);
}

// "Null means unchanged" has to cost nothing, or a model that declines to move
// its mesh would still pay for a cache miss on every output step.
BOOST_AUTO_TEST_CASE(an_adapt_that_keeps_the_mesh_changes_nothing)
{
    auto r = makeAdaptRun();
    SystemSolver &sys = *r.sys;
    sys.initialiseMatrices();
    r.model->behaviour = GenerationEquilibrium::Behaviour::Keep;
    Scratch s(sys, *r.grid, 2);

    sys.equilibriumAt(*s.Y, 0.1);
    std::shared_ptr<Equilibrium const> before = sys.equilibriumCache.eq;
    const int solves = r.model->solves;

    BOOST_TEST(!sys.adaptEquilibrium(*s.Y, 0.1));

    BOOST_TEST(sys.equilibriumCache.eq == before);
    BOOST_CHECK_EQUAL(r.model->solves, solves);
    BOOST_CHECK_EQUAL(r.model->adapts, 1);
    BOOST_CHECK_EQUAL(sys.getEquilibriumAdapts(), 0);
}

// MEQ's own adapt() raises when its session has no [adaptivity] table, so a
// throw out of Adapt is a configuration error the user has to see -- with the
// model's own message, and with the run's state intact, since nothing has been
// replaced at the point it can throw.
BOOST_AUTO_TEST_CASE(a_throwing_adapt_reports_its_own_error_and_keeps_the_cache)
{
    auto r = makeAdaptRun();
    SystemSolver &sys = *r.sys;
    sys.initialiseMatrices();
    Scratch s(sys, *r.grid, 2);

    sys.equilibriumAt(*s.Y, 0.1);
    std::shared_ptr<Equilibrium const> before = sys.equilibriumCache.eq;
    r.model->behaviour = GenerationEquilibrium::Behaviour::Throw;

    BOOST_CHECK_EXCEPTION(sys.adaptEquilibrium(*s.Y, 0.1), std::runtime_error,
                          [](std::runtime_error const &e)
                          { return std::string(e.what()).find("[adaptivity]") != std::string::npos; });

    const int solves = r.model->solves;
    BOOST_TEST(sys.equilibriumCache.eq == before);
    BOOST_TEST(&sys.equilibriumAt(*s.Y, 0.1) == before.get());
    BOOST_CHECK_EQUAL(r.model->solves, solves);
    BOOST_CHECK_EQUAL(sys.getEquilibriumAdapts(), 0);
}

// Knowable before anything is allocated, so refused there rather than at the
// first output step -- which on a long run is hours in.
BOOST_AUTO_TEST_CASE(adapt_equilibrium_without_an_equilibrium_model_is_refused)
{
    Grid grid(0.0, 1.0, 4);
    GenerationEquilibrium model;
    ManufacturedGeometricDiffusion<GenerationEquilibrium> problem(model);
    SystemSolver sys(grid, 2, &problem);
    sys.setTau(1.0);
    sys.setAdaptEquilibrium(true);
    sys.resetCoeffs();
    sys.setInputFile("adapt-refusal");
    sys.setInitialTime(0.0);
    sys.setTolerances({1e-10}, 1e-8);
    sys.setWriteOutput(false);
    sys.setWriteDatFile(false);

    CapturedOutput quiet;
    BOOST_CHECK_EXCEPTION(sys.initialize(), std::invalid_argument,
                          [](std::invalid_argument const &e)
                          { return std::string(e.what()).find("AdaptEquilibrium") != std::string::npos; });
}

// The RF_cellwise rule: state a run changes is reset in initialize()'s
// unconditional part, or a reused solver starts where the last run stopped.
BOOST_AUTO_TEST_CASE(the_adapt_count_is_reset_for_a_reused_solver)
{
    auto r = makeAdaptRun();
    SystemSolver &sys = *r.sys;
    sys.initialiseMatrices();
    r.model->behaviour = GenerationEquilibrium::Behaviour::Move;
    Scratch s(sys, *r.grid, 2);

    sys.equilibriumAt(*s.Y, 0.1);
    BOOST_TEST(sys.adaptEquilibrium(*s.Y, 0.1));
    BOOST_REQUIRE_EQUAL(sys.getEquilibriumAdapts(), 1);

    CapturedOutput quiet;
    sys.initialize();
    BOOST_CHECK_EQUAL(sys.getEquilibriumAdapts(), 0);
}


BOOST_AUTO_TEST_SUITE_END()

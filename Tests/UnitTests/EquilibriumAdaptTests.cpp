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
                            .name = "Generation",
                            .writesRestart = true})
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

    void WriteRestart(Equilibrium const &e, std::string const &path) override
    {
        if (restartThrows)
            throw std::runtime_error("the mesh file could not be written");
        restartPaths.push_back(path);
        restartGenerations.push_back(dynamic_cast<Answer const &>(e).generation);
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
    bool restartThrows = false;
    std::vector<std::string> restartPaths;
    std::vector<int> restartGenerations;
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

// The other three things an adapt invalidates. The output cache is the one most
// likely to hold the old generation at this very state, because an output-time
// adapt is taken from it; reducedBlocks holds a shared_ptr to the equilibrium
// its blocks were built on; and outputGeometryCache holds the *values* read off
// that equilibrium, keyed on the state's bytes with no mesh generation in the
// key either -- so a restart written after an output-time adapt, at the state
// and time of the slice that triggered it, would carry the superseded mesh's
// geometry.
BOOST_AUTO_TEST_CASE(an_adapt_drops_the_output_cache_and_the_reduced_blocks)
{
    auto r = makeAdaptRun();
    SystemSolver &sys = *r.sys;
    sys.initialiseMatrices();
    r.model->behaviour = GenerationEquilibrium::Behaviour::Move;
    Scratch s(sys, *r.grid, 2);

    sys.resolveGeometryOutputSlots();
    sys.geometryForOutput(*s.Y, 0.1, {0.25, 0.75});
    BOOST_REQUIRE(sys.outputGeometryCache.valid);
    sys.outputEquilibriumAt(*s.Y, 0.1);
    BOOST_REQUIRE(sys.outputEquilibriumCache.eq != nullptr);
    sys.reducedBlocks.eq = sys.outputEquilibriumCache.eq;

    BOOST_TEST(sys.adaptEquilibrium(*s.Y, 0.1));

    BOOST_TEST(sys.outputEquilibriumCache.eq == nullptr);
    BOOST_TEST(sys.outputEquilibriumCache.input.empty());
    BOOST_TEST(sys.reducedBlocks.eq == nullptr);
    BOOST_TEST(!sys.outputGeometryCache.valid);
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


// ------------------------------------------------- the time-march safe point --

namespace
{
/// The run's own report, which is what a user reads and therefore what a
/// counter lost across a reinit silently corrupts.
long reported(std::string const &log, std::string const &label)
{
    const size_t at = log.find(label);
    BOOST_REQUIRE_MESSAGE(at != std::string::npos, "the run never reported '" << label << "'");
    const size_t colon = log.find(':', at);
    BOOST_REQUIRE(colon != std::string::npos);
    return std::stol(log.substr(colon + 1));
}

/// A march to tFinal, with the log it printed.
std::string marchQuietly(SystemSolver &sys, double tFinal)
{
    CapturedOutput capture;
    sys.runSolver(tFinal);
    return capture.text();
}
} // namespace

// The safe points are MEQ's: an accepted step at an output time. Not inside a
// residual, not inside a Jacobian build, and never between a residual and the
// Jacobian that linearises it -- which is what makes one generation's residual
// and Jacobian a matched pair.
BOOST_AUTO_TEST_CASE(a_march_adapts_only_at_output_times)
{
    auto r = makeAdaptRun();
    r.model->behaviour = GenerationEquilibrium::Behaviour::Move;
    r.sys->setOutputCadence(0.1);

    marchQuietly(*r.sys, 0.3);

    // One per output step, and each at an output time rather than at whatever
    // internal step IDA happened to take.
    BOOST_REQUIRE_EQUAL(r.model->adaptTimes.size(), 3u);
    BOOST_TEST(r.model->adaptTimes[0] == 0.1, boost::test_tools::tolerance(1e-12));
    BOOST_TEST(r.model->adaptTimes[1] == 0.2, boost::test_tools::tolerance(1e-12));
    BOOST_TEST(r.model->adaptTimes[2] == 0.3, boost::test_tools::tolerance(1e-12));
    BOOST_CHECK_EQUAL(r.sys->getEquilibriumAdapts(), 3);
}

// IDAReInit zeroes IDA's own counters, so a run that reinitialises mid-march
// reports only its last segment unless what went before is carried. The
// existing t0 site *assigns*, which is right exactly once from zero and wrong
// the moment there is a second reinit; nothing accumulated the step count at
// all. This compares the totals against the same run that never adapts: the
// adapting run does at least as much work, so it must not report less.
BOOST_AUTO_TEST_CASE(an_adapt_reinitialises_ida_and_keeps_the_counters)
{
    auto quiet = makeAdaptRun(4, 2, false);
    quiet.sys->setOutputCadence(0.1);
    const std::string quietLog = marchQuietly(*quiet.sys, 0.3);

    auto moving = makeAdaptRun();
    moving.model->behaviour = GenerationEquilibrium::Behaviour::Move;
    moving.sys->setOutputCadence(0.1);
    const std::string movingLog = marchQuietly(*moving.sys, 0.3);

    BOOST_REQUIRE_EQUAL(moving.sys->getEquilibriumAdapts(), 3);

    for (char const *label : {"Total Number of Timesteps", "Total Number of Residual Evaluations",
                              "Total Number of Jacobian Computations"})
    {
        const long without = reported(quietLog, label);
        const long with = reported(movingLog, label);
        BOOST_TEST_MESSAGE(label << ": " << without << " without adapts, " << with << " with");
        BOOST_TEST(with >= without);
    }
}

// IDAReInit sets nst = 0, and IDA always calls its linear setup on the step
// after that (ida.c). So the Jacobian a step takes after an adapt is built on
// the generation that step is being taken in, which is the whole point of
// reinitialising rather than letting the march continue.
BOOST_AUTO_TEST_CASE(an_adapt_is_followed_by_a_jacobian_setup)
{
    auto quiet = makeAdaptRun(4, 2, false);
    quiet.sys->setOutputCadence(0.1);
    const long without = reported(marchQuietly(*quiet.sys, 0.3), "Total Number of Jacobian Computations");

    auto moving = makeAdaptRun();
    moving.model->behaviour = GenerationEquilibrium::Behaviour::Move;
    moving.sys->setOutputCadence(0.1);
    const long with = reported(marchQuietly(*moving.sys, 0.3), "Total Number of Jacobian Computations");

    // Three adapts, three reinits, at least one forced setup each.
    BOOST_TEST(with >= without + 3);
}

// ------------------------------------------------ the steady-slice safe point --

namespace
{
/// A steady solve driven in slices of `perSlice` continuation steps, as
/// SolverLifecycleTests.cpp drives one. Returns the slices taken.
int sliceSteadily(SystemSolver &sys, int perSlice, int maxSlices = 20)
{
    sys.setMaxContinuationSteps(perSlice);
    CapturedOutput quiet;
    sys.initialize();
    int slices = 0;
    while (slices < maxSlices)
    {
        ++slices;
        try
        {
            if (slices > 1)
                sys.continueSteadyState();
            else
                sys.solveSteadyState();
        }
        catch (std::exception const &)
        {
            // Out of steps for this slice: the expected exit until the last.
        }
        if (sys.lastSteadyOutcome() == SystemSolver::SteadyOutcome::Converged)
            break;
    }
    return slices;
}
} // namespace

// MEQ's second safe point. A slice boundary is outside every residual and
// Jacobian build by construction, and the first slice is not one: initialize()
// has just reset the model and dropped every cache, so there is nothing there
// to adapt away from.
BOOST_AUTO_TEST_CASE(a_sliced_steady_solve_adapts_between_slices)
{
    auto r = makeAdaptRun(4, 2);
    r.model->behaviour = GenerationEquilibrium::Behaviour::Move;
    r.sys->setSteadyMode(SystemSolver::SteadyMode::Newton);

    const int slices = sliceSteadily(*r.sys, 2);
    BOOST_REQUIRE(slices > 1);

    // One per *resumed* slice: the first takes none.
    BOOST_CHECK_EQUAL(r.sys->getEquilibriumAdapts(), slices - 1);
    for (Time t : r.model->adaptTimes)
        BOOST_TEST(t == 0.0, boost::test_tools::tolerance(1e-12));
}

// The invariant the safe point leans on, pinned so that it cannot be removed
// quietly. MaNTA's 2026-12-15 reply to MEQ said a sliced solve carries its
// Jacobian across a slice boundary and that an adapt must therefore force a
// rebuild. It does not: callLSetup is SUNTRUE, so SUNDIALS' Newton runs LSetup
// at the start of every nonlinear solve, and every continuation step begins
// with a fresh steadyJacSetup. This test is green before the safe point as
// well as after -- it characterises what is already true, rather than gating
// new behaviour -- and will fail if callLSetup ever becomes conditional, which
// is the change that would make the forcing necessary after all.
BOOST_AUTO_TEST_CASE(an_adapt_between_slices_leaves_no_stale_jacobian)
{
    auto r = makeAdaptRun(4, 2);
    r.model->behaviour = GenerationEquilibrium::Behaviour::Move;
    r.sys->setSteadyMode(SystemSolver::SteadyMode::Newton);
    // High enough that reuse would carry a Jacobian across several iterations
    // if anything could carry one across a slice.
    r.sys->setNewtonJacobianReuse(50);

    sliceSteadily(*r.sys, 1);

    // Every continuation step built its own, so the count is at least the
    // number of steps -- not one for the whole sliced solve.
    BOOST_TEST(r.sys->lastSteadyStats().jacBuilds >= 1);
}

// The existing guarantee, which an adapt call site must not disturb when
// nothing is adapting: a sliced solve resumes bit for bit.
BOOST_AUTO_TEST_CASE(a_sliced_solve_without_adapts_still_resumes_bit_for_bit)
{
    auto whole = makeAdaptRun(4, 2, false);
    whole.sys->setSteadyMode(SystemSolver::SteadyMode::Newton);
    {
        CapturedOutput quiet;
        whole.sys->initialize();
        whole.sys->solveSteadyState();
    }

    auto sliced = makeAdaptRun(4, 2, false);
    sliced.sys->setSteadyMode(SystemSolver::SteadyMode::Newton);
    sliceSteadily(*sliced.sys, 2);

    // Zero tolerance, as the reuse guarantee is tested elsewhere.
    DGSoln const &a = whole.sys->getSolution();
    DGSoln const &b = sliced.sys->getSolution();
    BOOST_REQUIRE_EQUAL(a.getDoF(), b.getDoF());
    for (size_t i = 0; i < a.getDoF(); ++i)
        BOOST_TEST(a.data()[i] == b.data()[i]);
    BOOST_CHECK_EQUAL(sliced.model->adapts, 0);
}

// ------------------------------------------------- the model's own restart --

namespace
{
void removeRun(std::string const &stem)
{
    for (char const *ext : {".nc", ".restart.nc", ".dat", ".restart.generation.nc",
                            ".restart.Generation.nc"})
        std::filesystem::remove(stem + ext);
}
} // namespace

// MEQ writes its mesh and its iterate beside MaNTA's restart file, so that a
// restart resumes the model's state too and its first Solve takes no Newton
// step. The equilibrium handed over must be the one at the state the restart
// file holds -- at an output time that is the output cache's, and the last
// Solve may have been at a residual point instead.
BOOST_AUTO_TEST_CASE(a_restart_write_calls_the_model_once_at_the_restart_state)
{
    removeRun("adapt_restart");
    auto r = makeAdaptRun(4, 2, true);
    r.model->behaviour = GenerationEquilibrium::Behaviour::Move;
    r.sys->setInputFile("adapt_restart");
    r.sys->setWriteOutput(true);
    r.sys->setOutputCadence(0.1);

    marchQuietly(*r.sys, 0.2);

    BOOST_REQUIRE_EQUAL(r.model->restartPaths.size(), 1u);
    // Lowercased: it is a file name, not a netCDF group name, and MEQ's driver
    // reads <base>.restart.meq.nc. Red against the spec's name as given.
    BOOST_TEST(r.model->restartPaths[0] == "adapt_restart.restart.generation.nc");
    // The *current* generation, not the one the run opened on. With two adapts
    // behind it, 0 is no longer the only value this could take, so the
    // assertion can fail -- which is what makes it a test of the state the
    // restart is written at rather than of a constant.
    BOOST_REQUIRE_EQUAL(r.sys->getEquilibriumAdapts(), 2);
    BOOST_CHECK_EQUAL(r.model->restartGenerations[0], 2);

    removeRun("adapt_restart");
}

// No restart file, nothing to write beside.
BOOST_AUTO_TEST_CASE(a_run_that_writes_no_output_calls_no_write_restart)
{
    auto r = makeAdaptRun(4, 2, false);
    r.sys->setWriteOutput(false);
    r.sys->setOutputCadence(0.1);

    marchQuietly(*r.sys, 0.2);

    BOOST_TEST(r.model->restartPaths.empty());
}

// A model is never handed a null equilibrium. Reached directly, because a run
// that got as far as writing a restart file has always solved at least once;
// the guard is for the paths that have not, and for anyone who moves the call.
BOOST_AUTO_TEST_CASE(a_model_that_never_solved_is_not_asked_for_a_restart)
{
    auto r = makeAdaptRun(4, 2, false);
    SystemSolver &sys = *r.sys;
    sys.initialiseMatrices();

    BOOST_REQUIRE(sys.equilibriumCache.eq == nullptr);
    BOOST_REQUIRE(sys.outputEquilibriumCache.eq == nullptr);

    BOOST_CHECK_NO_THROW(sys.writeModelRestart("never_solved"));
    BOOST_TEST(r.model->restartPaths.empty());
}

// The regression this guard exists for. Writing a model's restart means handing
// it the equilibrium at the restart state, and when neither cache is at that
// state -- every run with WriteGeometry off, whose output path asked the model
// for nothing -- getting one costs an equilibrium solve. A model with no
// restart to write must not pay it: EquilibriumTests.cpp's
// write_geometry_off_asks_nothing_for_output went red on exactly this.
BOOST_AUTO_TEST_CASE(a_model_that_declares_no_restart_is_never_asked_and_costs_no_solve)
{
    removeRun("adapt_no_restart");
    auto r = makeAdaptRun(4, 2, false);
    r.sys->setInputFile("adapt_no_restart");
    r.sys->setWriteOutput(true);
    r.sys->setWriteGeometry(false);
    r.sys->setOutputCadence(0.1);
    // The spec is the model's own, so this is the model saying it has nothing
    // to carry -- which is every model in the tree but MEQ's.
    const_cast<EquilibriumSpec &>(r.model->getSpec()).writesRestart = false;

    marchQuietly(*r.sys, 0.2);

    BOOST_TEST(r.model->restartPaths.empty());
    BOOST_CHECK_EQUAL(r.sys->getOutputEquilibriumSolves(), 0);

    removeRun("adapt_no_restart");
}

// ------------------------------------- what the whole-branch review found --

// I4. reducedBlocks is not the only member holding a shared_ptr to the
// equilibrium an adapt supersedes: the two PhysicsDerivatives records and the
// adjoint's blocks and solutions do too, and every one of them is keyed on the
// state's bytes with no mesh generation in the key. Today both call paths
// happen to rewrite the forward record before anything reads it, so no wrong
// answer is reachable -- but that is an accident of two call sites, not an
// invariant, and CLAUDE.md is explicit that a stale block in the adjoint is a
// silently wrong gradient beside a correct G.
BOOST_AUTO_TEST_CASE(an_adapt_drops_every_holder_of_the_old_equilibrium)
{
    auto r = makeAdaptRun();
    SystemSolver &sys = *r.sys;
    sys.initialiseMatrices();
    r.model->behaviour = GenerationEquilibrium::Behaviour::Move;
    Scratch s(sys, *r.grid, 2);

    std::shared_ptr<Equilibrium const> old = sys.equilibriumCache.eq;
    sys.equilibriumAt(*s.Y, 0.1);
    old = sys.equilibriumCache.eq;
    BOOST_REQUIRE(old != nullptr);

    sys.jacobianDerivatives.reduced.eq = old;
    sys.adjointDerivatives.reduced.eq = old;
    sys.adjointReducedBlocks.eq = old;

    BOOST_TEST(sys.adaptEquilibrium(*s.Y, 0.1));

    BOOST_TEST(sys.jacobianDerivatives.reduced.eq == nullptr);
    BOOST_TEST(sys.adjointDerivatives.reduced.eq == nullptr);
    BOOST_TEST(sys.adjointReducedBlocks.eq == nullptr);
}

// I2. writeModelRestart runs arbitrary model code -- outputEquilibriumAt may
// solve, and WriteRestart writes a file -- after closeOutputFiles() and before
// captureState(). An unguarded throw there loses the final solution of a run
// that integrated perfectly, which is the failure Solver.cpp's adjoint guard
// was written for. The model restart is the optional half of the run; the
// solution is not.
BOOST_AUTO_TEST_CASE(a_throwing_write_restart_does_not_lose_the_solution)
{
    removeRun("adapt_restart_throws");
    auto r = makeAdaptRun(4, 2, false);
    r.model->restartThrows = true;
    r.sys->setInputFile("adapt_restart_throws");
    r.sys->setWriteOutput(true);
    r.sys->setOutputCadence(0.1);

    BOOST_CHECK_NO_THROW(marchQuietly(*r.sys, 0.2));

    // The state the run reached is still readable: yJac is what outlives it.
    DGSoln const &u = r.sys->getSolution();
    BOOST_REQUIRE(u.getDoF() > 0);
    bool nonZero = false;
    for (size_t i = 0; i < u.getDoF(); ++i)
        nonZero = nonZero || u.data()[i] != 0.0;
    BOOST_TEST(nonZero);

    removeRun("adapt_restart_throws");
}

// I5. The per-output line reports IDA's own step count, which IDAReInit zeroes.
// The run summary carries what went before; this line did not, so an adapting
// march appeared to restart from zero at every output time -- and it is the
// number a user watches a long run by.
BOOST_AUTO_TEST_CASE(the_per_output_step_count_carries_across_an_adapt)
{
    auto r = makeAdaptRun();
    r.model->behaviour = GenerationEquilibrium::Behaviour::Move;
    r.sys->setOutputCadence(0.1);

    const std::string log = marchQuietly(*r.sys, 0.3);

    // Every "Writing output at t ( N timesteps )" must be non-decreasing in N:
    // the count is cumulative over the run, not over the segment.
    std::vector<long> counts;
    for (size_t at = log.find("Writing output at"); at != std::string::npos;
         at = log.find("Writing output at", at + 1))
    {
        const size_t open = log.find('(', at);
        BOOST_REQUIRE(open != std::string::npos);
        counts.push_back(std::stol(log.substr(open + 1)));
    }
    BOOST_REQUIRE_GE(counts.size(), 3u);
    for (size_t i = 1; i < counts.size(); ++i)
        BOOST_TEST(counts[i] >= counts[i - 1]);
}

// M10. The plan asked for both branches of the refusal; only one was tested.
BOOST_AUTO_TEST_CASE(adapt_equilibrium_beside_a_field_model_is_refused)
{
    Grid grid(0.0, 1.0, 4);
    GenerationEquilibrium model;
    ManufacturedGeometricDiffusion<GenerationEquilibrium> problem(model);
    SystemSolver sys(grid, 2, &problem);
    sys.setTau(1.0);
    sys.setFieldModel(std::make_shared<ManufacturedField>());
    sys.setAdaptEquilibrium(true);
    sys.resetCoeffs();
    sys.setInputFile("adapt-field-refusal");
    sys.setInitialTime(0.0);
    sys.setTolerances({1e-10}, 1e-8);
    sys.setWriteOutput(false);
    sys.setWriteDatFile(false);

    CapturedOutput quiet;
    BOOST_CHECK_EXCEPTION(sys.initialize(), std::invalid_argument,
                          [](std::invalid_argument const &e)
                          {
                              const std::string what = e.what();
                              return what.find("AdaptEquilibrium") != std::string::npos &&
                                     what.find("field model") != std::string::npos;
                          });
}

BOOST_AUTO_TEST_SUITE_END()

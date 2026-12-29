#include "SolverConfig.hpp"

#include "Logging.hpp"

// makeGrid and applySolverConfig need the concrete types the header only
// forward-declares, so the weight of <netcdf>, the grid and the solver lands
// here rather than on every consumer of SolverConfig.hpp.
#include <netcdf>

#include "SystemSolver.hpp"
#include "gridStructures.hpp"

#include <map>
#include <set>
#include <stdexcept>

using namespace ConfigSchema;

// --- TomlConfigSource -------------------------------------------------------

TomlConfigSource::TomlConfigSource(toml::value const &configuration,
                                   std::filesystem::path configPath)
    : config(configuration), path(std::move(configPath))
{
}

bool TomlConfigSource::contains(std::string_view key) const
{
    return config.contains(std::string(key));
}

std::vector<std::string> TomlConfigSource::keys() const
{
    std::vector<std::string> out;
    for (auto const &[k, v] : config.as_table())
        out.push_back(k);
    return out;
}

std::string TomlConfigSource::outputFilenameFallback() const
{
    return path.empty() ? std::string{} : path.stem().string();
}

ConfigSchema::Value TomlConfigSource::get(std::string_view key, Type t) const
{
    auto const &node = config.at(std::string(key));
    auto bad = [&](const char *wanted) {
        return std::invalid_argument("Configuration key '" + std::string(key) +
                                     "' must be " + wanted + ".");
    };

    switch (t)
    {
    case Type::Bool:
        if (!node.is_boolean())
            throw bad(typeName(t));
        return node.as_boolean();

    case Type::Int:
        if (!node.is_integer())
            throw bad(typeName(t));
        return static_cast<int>(node.as_integer());

    case Type::UInt:
        if (!node.is_integer() || node.as_integer() < 0)
            throw bad(typeName(t));
        return static_cast<unsigned>(node.as_integer());

    case Type::Double:
        // TOML distinguishes 1 from 1.0, and `tau = 1` is entirely natural --
        // so read an integer node with as_integer(). Calling as_floating() on
        // one throws toml::type_error, which is the defect Config.cpp's comment
        // records and which MaNTA.cpp repeated twice for the boundaries.
        if (node.is_integer())
            return static_cast<double>(node.as_integer());
        if (node.is_floating())
            return node.as_floating();
        throw bad(typeName(t));

    case Type::String:
        if (!node.is_string())
            throw bad(typeName(t));
        return node.as_string();

    case Type::DoubleList:
    {
        std::vector<double> out;
        if (node.is_array())
        {
            for (auto const &e : node.as_array())
            {
                if (e.is_integer())
                    out.push_back(static_cast<double>(e.as_integer()));
                else if (e.is_floating())
                    out.push_back(e.as_floating());
                else
                    throw bad(typeName(t));
            }
        }
        else if (node.is_integer())
            out.push_back(static_cast<double>(node.as_integer()));
        else if (node.is_floating())
            out.push_back(node.as_floating());
        else
            throw bad(typeName(t));
        return out;
    }

    case Type::UIntList:
    {
        // Integer literals only, and non-negative: these are counts and
        // degrees, and 2.5 cells is a configuration error rather than
        // something to round.
        std::vector<unsigned> out;
        auto one = [&](auto const &e)
        {
            if (!e.is_integer() || e.as_integer() < 0)
                throw bad(typeName(t));
            out.push_back(static_cast<unsigned>(e.as_integer()));
        };
        if (node.is_array())
            for (auto const &e : node.as_array())
                one(e);
        else
            one(node);
        return out;
    }

    case Type::StringList:
    {
        if (!node.is_array())
            throw bad(typeName(t));
        std::vector<std::string> out;
        for (auto const &e : node.as_array())
        {
            if (!e.is_string())
                throw bad(typeName(t));
            out.push_back(e.as_string());
        }
        return out;
    }
    }
    throw bad("of a recognised type");
}

// --- loadSolverConfig -------------------------------------------------------

namespace
{

// The spelling actually present for an entry, and a check that only one is.
std::optional<std::string> presentSpelling(ConfigSource const &source, Entry const &e)
{
    std::vector<std::string> found;
    if (source.contains(e.name))
        found.emplace_back(e.name);
    for (auto const &a : e.aliases)
        if (source.contains(a))
            found.emplace_back(a);

    if (found.size() > 1)
    {
        std::string msg = "Configuration key '" + std::string(e.name) +
                          "' was given under more than one spelling: ";
        for (std::size_t i = 0; i < found.size(); ++i)
            msg += (i ? ", " : "") + found[i];
        msg += ". Give it once.";
        throw std::invalid_argument(msg);
    }

    if (found.empty())
        return std::nullopt;

    if (found.front() != e.name)
        logmsg<LOG_LEVEL::WARNING>(
            "Configuration key '{}' is deprecated; use '{}'. Both are accepted for now.",
            found.front(), std::string(e.name));

    return found.front();
}

template <typename T>
T read(ConfigSource const &source, Entry const &e, std::optional<std::string> const &spelling)
{
    if (spelling)
        return std::get<T>(source.get(*spelling, e.type));
    return std::get<T>(e._default);
}

void rejectUnknownKeys(ConfigSource const &source, Reader reader)
{
    for (auto const &k : source.keys())
    {
        auto const *e = findEntry(k);
        if (e == nullptr)
        {
            std::string msg = "Unknown configuration key '" + k + "'.";
            auto suggestion = nearestKey(k);
            if (!suggestion.empty())
                msg += " Did you mean '" + std::string(suggestion) + "'?";
            throw std::invalid_argument(msg);
        }

        // A key that is in the schema but means nothing to this reader.
        // Silently ignoring it is what the old readers did, and is exactly the
        // failure this schema exists to stop: a driver would pass
        // TransportSystem to configure() and never learn it had no effect.
        if (reader == Reader::Dict && e->category == Category::ProblemSelection)
            throw std::invalid_argument(
                "Configuration key '" + k +
                "' selects the physics case and has no meaning for "
                "Runner.configure -- the physics case is chosen when the Runner "
                "is built, either as an object or as the name of a C++ case, "
                "and a plugin is loaded by manta.load_physics_plugin(). Remove "
                "it from the dict.");
    }
}

// Present under its canonical name or any alias.
bool given(ConfigSource const &source, const char *canonical)
{
    Entry const *e = findEntry(canonical);
    if (source.contains(e->name))
        return true;
    for (auto const &a : e->aliases)
        if (source.contains(a))
            return true;
    return false;
}

void checkRequired(ConfigSource const &source, Reader reader)
{
    std::string missing;
    auto want = [&](std::string_view name) {
        missing += (missing.empty() ? "" : ", ") + std::string(name);
    };

    for (auto const &e : schema())
        if (isRequired(e, reader) && !given(source, e.name.data()))
            want(e.name);

    // The grid keys, whose requiredness a flat list cannot express: GridPoints
    // supersedes GridSize, LowerBoundary and UpperBoundary outright -- makeGrid
    // ignores all three when it is present -- and a restart reads the mesh from its
    // file. GridSize used to be unconditionally required even so, which meant a run
    // driven by explicit boundaries had to carry a number that was then discarded;
    // every graded-mesh spike in MESH-REFINEMENT.md passed a dummy for that reason.
    //
    // Folded into this aggregation rather than checked after the parse, so that a
    // config missing several of these is told about all of them at once. Checked
    // against the *source* because absent and 0 are the same parsed value and must
    // not be the same diagnosis.
    const bool restarting = given(source, "restart") &&
                            std::get<bool>(source.get("restart", Type::Bool));
    if (!restarting && !given(source, "GridPoints"))
    {
        for (const char *key : {"GridSize", "LowerBoundary", "UpperBoundary"})
            if (!given(source, key))
                want(key);
    }

    if (!missing.empty())
        throw std::invalid_argument(
            "Missing required configuration key(s): " + missing +
            ". The grid keys among those are not needed if GridPoints is given, or "
            "on a restart, which reads its mesh from the file.");
}

} // namespace

SolverConfig loadSolverConfig(ConfigSource const &source, Reader reader)
{
    rejectUnknownKeys(source, reader);
    checkRequired(source, reader);

    SolverConfig c{};
    auto spelling = [&](const char *name) {
        return presentSpelling(source, *findEntry(name));
    };
    auto E = [&](const char *name) -> Entry const & { return *findEntry(name); };

#define READ(field, T) c.field = read<T>(source, E(#field), spelling(#field))
    READ(restart, bool);
    READ(RestartFile, std::string);
    READ(LowerBoundaryFraction, double);
    READ(UpperBoundaryFraction, double);
    READ(GradedGridBoundary, bool);
    READ(GradingRatio, double);
    READ(GradingCells, int);
    READ(GradingEnd, std::string);
    READ(PolynomialDegree, unsigned);
    READ(GridSize, int);
    READ(GridPoints, std::vector<double>);
    READ(LowerBoundary, double);
    READ(UpperBoundary, double);
    READ(tau, double);
    READ(tauScaling, std::string);
    READ(tauUpdate, std::string);
    READ(tauFloor, double);
    READ(TauKappa, std::string);
    READ(BoundCheck, std::string);
    READ(BoundStepFraction, double);
    READ(delta_t, double);
    READ(t_initial, double);
    READ(RelativeTolerance, double);
    READ(ErrorWeights, std::string);
    READ(AbsoluteTolerance, std::vector<double>);
    READ(MinStepSize, double);
    READ(initialTimestep, double);
    READ(OutputPoints, int);
    READ(OutputFilename, std::string);
    READ(solveAdjoint, bool);
    READ(WriteAdjoints, bool);
    READ(WriteOutput, bool);
    READ(WriteGeometry, bool);
    READ(InitialGeometryIterations, unsigned int);
    READ(WriteDatFile, bool);
    READ(WriteDebugDatFiles, bool);
    READ(zeroFlux, bool);
    READ(AggressiveTimesteps, bool);
    READ(ForceConsistentIC, bool);
    READ(SteadyStateSolver, std::string);
    READ(PseudoTransientInitialStep, double);
    READ(PseudoTransientMaxStep, double);
    READ(PseudoTransientSERRate, double);
    READ(PseudoTransientSERFloor, double);
    READ(EstimateObjectiveOnFinish, bool);
    READ(EstimateDiscretisationError, bool);
    READ(MaxContinuationSteps, unsigned);
    READ(NewtonMaxIterations, unsigned);
    READ(AdaptEquilibrium, bool);
    READ(NewtonJacobianReuse, unsigned);
    READ(NewtonStepTolerance, double);
    READ(NewtonScaling, std::string);
    READ(SteadyStateTest, std::string);
    READ(ObjectiveTolerance, std::vector<double>);
    READ(ObjectiveAbsoluteTolerance, std::vector<double>);
    READ(ObjectiveBudget, std::vector<double>);
    READ(FluxBalanceTolerance, std::vector<double>);
    READ(FluxBalanceFloor, double);
    READ(MeasureFluxBalance, bool);
    READ(SteadyStateStepTolerance, double);
    READ(SteadyStateMeasureCorrection, bool);
    READ(SteadyStateDiagnostics, bool);
    READ(SteadyStateStepDiagnostics, bool);
    READ(SteadyStateSolve, bool);
    READ(MaxRejectedSteps, unsigned);
    READ(DegreeLadder, std::vector<unsigned>);
    READ(GridLadder, std::vector<unsigned>);
    READ(GridLadderRescaling, std::string);
    READ(DegreeAdaptation, bool);
    READ(DegreeTolerance, double);
    READ(MaxPolynomialDegree, unsigned);
    READ(MaxDegreeIncrement, unsigned);
    READ(DegreeAdaptationBase, double);
    READ(AdaptationTarget, std::string);
    READ(MeshAdaptation, bool);
    READ(MeshAdaptationThreshold, double);
    READ(MeshAdaptationNeighbourMargin, double);
    READ(MeshAdaptationAttempts, unsigned);
    READ(RebuildPhysicsOnRegrid, bool);
    READ(PhysicsParallelism, unsigned);
    READ(MaxPhysicsBatch, unsigned);
    READ(TransportSystem, std::string);
    READ(PhysicsPlugins, std::vector<std::string>);
    READ(FieldModel, std::string);
    READ(EquilibriumModel, std::string);
    READ(FieldCoupling, std::string);
    READ(FieldSolve, std::string);
    READ(FieldSolveTolerance, double);
    READ(FieldSolveMaxSweeps, int);
    READ(FieldSolveMaxAdjointSweeps, int);
    READ(FieldSolveAdjointTolerance, double);
#undef READ

    // Those whose presence, rather than value, is the signal.
    if (auto s = spelling("t_final"))
        c.t_final = std::get<double>(source.get(*s, Type::Double));
    if (auto s = spelling("GeometryOutputSlots"))
        c.GeometryOutputSlots = std::get<std::vector<std::string>>(source.get(*s, Type::StringList));

    if (auto s = spelling("SteadyStateTolerance"))
        c.SteadyStateTolerance = std::get<double>(source.get(*s, Type::Double));
    if (auto s = spelling("Superconvergent"))
        c.Superconvergent = std::get<bool>(source.get(*s, Type::Bool));
    if (auto s = spelling("SuppressAlgebraicError"))
        c.SuppressAlgebraicError = std::get<bool>(source.get(*s, Type::Bool));
    c.LowerBoundaryFractionGiven = spelling("LowerBoundaryFraction").has_value();
    c.UpperBoundaryFractionGiven = spelling("UpperBoundaryFraction").has_value();
    c.CellsGiven = spelling("GridSize").has_value() || spelling("GridPoints").has_value();
    c.LowerBoundaryGiven = spelling("LowerBoundary").has_value();
    c.UpperBoundaryGiven = spelling("UpperBoundary").has_value();

    // A restart whose configuration gives no cell count keeps the file's mesh
    // (restartRunGrid), so a key that shapes a mesh without saying how many
    // cells it has would be read and then ignored. Refused by name instead,
    // since the two readings -- "remesh" and "keep the file's" -- give
    // different answers and the config does not say which it meant.
    if (c.restart && !c.CellsGiven)
        for (const char *key : {"LowerBoundary", "UpperBoundary", "GradedGridBoundary"})
            if (auto s = spelling(key))
                throw std::invalid_argument(std::format(
                    "This restart gives {} but neither GridSize nor GridPoints. Without "
                    "a cell count the run keeps the restart file's mesh as it stands, "
                    "and {} would be ignored. Give GridSize to remesh, or remove {} to "
                    "resume on the file's mesh.",
                    *s, *s, *s));

    if (c.OutputFilename.empty())
        c.OutputFilename = source.outputFilenameFallback();

    if (c.FieldCoupling != "auto" && c.FieldCoupling != "coupled" && c.FieldCoupling != "reduced" &&
        c.FieldCoupling != "consistent")
        throw std::invalid_argument(
            "FieldCoupling must be \"auto\", \"coupled\", \"reduced\" or \"consistent\"; got \"" +
            c.FieldCoupling + "\".");

    // One source of geometry, refused here rather than first at attach time
    // (checkGeometrySource) so a config file says so before anything is built;
    // and a native equilibrium has no unknowns to couple.
    if (!c.EquilibriumModel.empty() && !c.FieldModel.empty())
        throw std::invalid_argument("FieldModel = \"" + c.FieldModel + "\" and EquilibriumModel = \"" +
                                    c.EquilibriumModel +
                                    "\" are both given; a run has one source of geometry. Give one.");
    if (!c.EquilibriumModel.empty() && c.FieldCoupling == "coupled")
        throw std::invalid_argument("FieldCoupling = \"coupled\" puts a field model's unknowns into the DAE, "
                                    "and EquilibriumModel = \"" +
                                    c.EquilibriumModel +
                                    "\" has none. Use \"reduced\", \"consistent\" or \"auto\".");

    // The alias machinery warns that the *name* changed. It cannot know that the
    // *mesh* changed too, and it did: High_Grid_Boundary spaced its boundary-layer
    // cells by a cosine rule, and this grades them geometrically. A file saying
    // nothing but High_Grid_Boundary = true keeps its layer widths and its
    // one-third-per-layer split and gets different cells inside them, so it will
    // produce a different answer than an older MaNTA did. Silence would be wrong.
    if (source.contains("High_Grid_Boundary"))
        logmsg<LOG_LEVEL::WARNING>(
            "High_Grid_Boundary now grades its boundary layers geometrically rather "
            "than by the cosine rule it used to, so this run's mesh differs from the "
            "one an older MaNTA built from the same file. GradingRatio (default {}) "
            "sets the spacing; GridPoints reproduces a specific mesh exactly.",
            c.GradingRatio);

    if (c.GradedGridBoundary)
    {
        if (c.GradingEnd != "Lower" && c.GradingEnd != "Upper" && c.GradingEnd != "Both")
            throw std::invalid_argument(
                "GradingEnd must be \"Both\", \"Lower\" or \"Upper\"; got \"" +
                c.GradingEnd + "\".");

        if (!c.GridPoints.empty())
            logmsg<LOG_LEVEL::WARNING>(
                "GradedGridBoundary is set but GridPoints was given too; the "
                "explicit boundaries win and the grading is ignored.");
        else
        {
            // The geometry proper is validated inside gradedMeshPoints, which is
            // where it can be tested without building a configuration. Only what
            // involves *other* keys is checked here. GradingCells is left at 0
            // when absent and resolved by gradingCellsFor, at whatever GridSize
            // the mesh is being built for.
            const int layers = (c.GradingEnd == "Both") ? 2 : 1;
            const int least = 2 * layers + 1;
            if (c.GridSize < least)
                throw std::invalid_argument(std::format(
                    "GradedGridBoundary with GradingEnd = \"{}\" needs at least {} cells "
                    "-- two per graded layer and one outside them -- but GridSize is {}.",
                    c.GradingEnd, least, c.GridSize));
        }
    }

    // Only the dict surface has no file to fall back on. A TomlConfigSource
    // built with no path -- an in-memory configuration, which is what the unit
    // tests use -- has no name to offer either, but the key is not required of
    // it: runManta always passes the config file it parsed, so the fallback is
    // always available on the surface where a file exists. Keying this on the
    // reader rather than on the emptiness of the fallback is what keeps the
    // message ("no config file to take a name from") true wherever it fires.
    // The schema marks OutputFilename required for the dict reader, so an
    // *absent* key is already reported alongside every other missing one --
    // reporting it separately here would mean fixing a config one key per run.
    // This catches the remaining case: the key given, but empty.
    if (reader == Reader::Dict && c.OutputFilename.empty())
        throw std::invalid_argument(
            "Missing required configuration key: OutputFilename -- there is no "
            "config file to take a name from.");

    if (!c.DegreeLadder.empty() || !c.GridLadder.empty())
    {
        // Both lists describe the same sequence of rungs, so they have to be
        // the same length. Either alone is fine and holds the other quantity at
        // its configured value for every rung, which is what makes a pure
        // h-ladder and a pure k-ladder expressible without writing the other
        // list out.
        if (!c.DegreeLadder.empty() && !c.GridLadder.empty() &&
            c.DegreeLadder.size() != c.GridLadder.size())
            throw std::invalid_argument(
                "DegreeLadder and GridLadder describe the same rungs and must be "
                "the same length: " + std::to_string(c.DegreeLadder.size()) +
                " degrees against " + std::to_string(c.GridLadder.size()) +
                " cell counts.");

        for (unsigned k : c.DegreeLadder)
            if (k < 1)
                throw std::invalid_argument(
                    "DegreeLadder entries must be at least 1: the degree-0 basis "
                    "cannot be evaluated away from its node.");

        for (unsigned n : c.GridLadder)
            if (n < 1)
                throw std::invalid_argument(
                    "GridLadder entries must be at least 1 cell.");

        // A rung at another cell count is built by configuredGrid from the same
        // keys as the final mesh, so the keys have to be a rule that can be
        // asked for any count. GridSize with or without GradedGridBoundary is
        // one; a list of boundaries is not, and nor is a restart file's mesh
        // kept as it stands. For those the map rule is available, but only by
        // asking: it keeps the cell density and moves every boundary, and a list
        // does not say whether its boundaries were placed for the density or for
        // where they are.
        if (!c.GridLadder.empty() && meshIsExplicit(c) && c.GridLadderRescaling != "Map")
            throw std::invalid_argument(std::format(
                "GridLadder needs a mesh at each of its cell counts, but {} is one "
                "mesh at one count and no rule for any other. Set GridLadderRescaling "
                "= \"Map\" to sample it as a map from a uniform mesh -- nested when a "
                "rung's count divides the final one, and otherwise moving every "
                "boundary -- or give GridSize instead, or use DegreeLadder alone, "
                "which keeps the mesh and steps the degree.",
                c.GridPoints.empty() ? "a restart file's mesh, kept because this "
                                       "restart gives no GridSize,"
                                     : "GridPoints"));

        // Every rung's graded mesh, checked now rather than when the ladder
        // reaches it after solving the rungs before. The fill can only add
        // cells to a rung, so the configured counts are the ones to check.
        if (c.GradedGridBoundary && c.GridPoints.empty())
        {
            const unsigned layers = (c.GradingEnd == "Both") ? 2u : 1u;
            for (unsigned n : c.GridLadder)
            {
                SolverConfig rung = c;
                rung.GridSize = static_cast<int>(n);
                const unsigned cells = static_cast<unsigned>(gradingCellsFor(rung));
                if (layers * cells >= n)
                    throw std::invalid_argument(std::format(
                        "GridLadder rung of {} cells cannot hold the graded mesh: "
                        "GradingEnd = \"{}\" needs {} x {} graded cells and one outside "
                        "them.{}",
                        n, c.GradingEnd, layers, cells,
                        c.GradingCells != 0 ? " GradingCells is fixed for every rung; "
                                              "leave it unset to scale it with each "
                                              "rung's GridSize."
                                            : ""));
            }
        }

        // Both choose the discretisation a run is solved at, from different
        // information -- a ladder from what the user wrote, adaptation from an
        // error estimate -- so combining them means one silently loses.
        if (c.DegreeAdaptation)
            throw std::invalid_argument(
                "DegreeLadder and DegreeAdaptation both choose the sequence of "
                "discretisations to solve at. Use one or the other.");

        // Same reasoning as DegreeAdaptation's: each rung would take the
        // previous one's final state as its initial condition and integrate the
        // same interval again, which is a wrong answer rather than a slow one.
        if (c.SteadyStateSolver == "TimeMarch")
            throw std::invalid_argument(
                "A ladder is for steady solves, but SteadyStateSolver = "
                "\"TimeMarch\". Use \"PseudoTransient\" or \"Newton\".");

        if (reader == Reader::Toml && !c.SteadyStateTolerance && !c.SteadyStateSolve)
            throw std::invalid_argument(
                "A ladder needs a steady solve: set SteadyStateSolve = true, or "
                "SteadyStateTolerance to name a tolerance. Without either, "
                "steady-state termination is never armed and every rung "
                "time-marches the same interval again.");
    }

    if (c.GridLadderRescaling != "None" && c.GridLadderRescaling != "Map")
        throw std::invalid_argument(
            "GridLadderRescaling must be \"None\" or \"Map\"; got \"" +
            c.GridLadderRescaling + "\".");

    // Asked for and then never read is worth saying, since it most likely means
    // the config expected the mesh to be explicit when it is not.
    if (c.GridLadderRescaling == "Map" && !c.GridLadder.empty() && !meshIsExplicit(c))
        logmsg<LOG_LEVEL::WARNING>(
            "GridLadderRescaling = \"Map\" is ignored: the mesh is described by GridSize, "
            "and each GridLadder rung is built by that rule at its own count.");

    // A machine that evaluates no points at a time has no rounds to count.
    if (c.PhysicsParallelism < 1)
        throw std::invalid_argument(
            "PhysicsParallelism must be at least 1: it is how many points the physics "
            "evaluates at once, and 1 is a machine with no parallelism.");

    // MeshAdaptation *is* the p -> h -> p sequence, and its last stage is the
    // degree loop, so it turns that on rather than requiring the user to ask for
    // both. Set here so every rule below applies to it unchanged -- the steady-only
    // requirement, Superconvergent, and the degree keys' own bounds.
    if (c.MeshAdaptation)
    {
        c.DegreeAdaptation = true;

        // Refused rather than clamped, because at k = 2 the grading decision is
        // *inverted* and not merely uncertain: a two-point fit over the modal
        // coefficients reads a solution that is flat at a boundary -- which is what
        // a zero-flux axis gives -- as slowly decaying. Measured on three problems,
        // it grades the smooth one harder than the singular one. See
        // docs/adaptivity.rst.
        if (c.PolynomialDegree < 3)
            throw std::invalid_argument(std::format(
                "MeshAdaptation = true needs PolynomialDegree >= 3, but it is {}. "
                "The decision to grade is read from the decay of the per-cell modal "
                "coefficients, and two modes are not enough to tell slow decay from "
                "a solution that is simply flat at that boundary -- the verdict at "
                "k = 2 is reversed, not merely noisy. 4 or more is better still.",
                c.PolynomialDegree));

        if (!(c.MeshAdaptationThreshold > 1.0))
            throw std::invalid_argument(std::format(
                "MeshAdaptationThreshold is the factor by which an end must be "
                "rougher than the interior, so it must exceed 1; got {}. At or below "
                "1 every mesh is graded, including one whose ends are already its "
                "smoothest cells.", c.MeshAdaptationThreshold));

        if (c.MeshAdaptationAttempts < 1)
            throw std::invalid_argument(
                "MeshAdaptationAttempts must be at least 1: it is how many graded "
                "meshes may be tried, and zero would decide to grade and then never "
                "attempt it.");

        // The margin is the graded-end test's bar, ratio > 1 + margin, and the
        // mildest singular graded end measured reads 1.36 there.
        if (!(c.MeshAdaptationNeighbourMargin > 0.0))
            throw std::invalid_argument(std::format(
                "MeshAdaptationNeighbourMargin must be positive; got {}. At zero a "
                "graded end whose neighbour reads a hair rougher would be graded "
                "again.", c.MeshAdaptationNeighbourMargin));

        // GridPoints and GradedGridBoundary are starting meshes, not rivals:
        // either keeps every face and has its rough end cells split. See
        // runAdaptiveMesh.

        // A ladder fixes the sequence of discretisations by hand; MeshAdaptation
        // chooses it. Both cannot win.
        if (!c.DegreeLadder.empty() || !c.GridLadder.empty())
            throw std::invalid_argument(
                "MeshAdaptation chooses the mesh and the degree itself, so it cannot "
                "be combined with DegreeLadder or GridLadder. Use one or the other.");
    }

    if (c.DegreeAdaptation)
    {
        // The whole estimate is the gap between u_h and u*, which is only a
        // *better* approximation when the superconvergent scheme is on:
        // docs/superconvergence.rst measures u* failing to superconverge at
        // k = 1 with the flag off, and doing so only transiently for a
        // nonlinear flux -- 6.9, 11.7, 9.1, then 2.3. A loop calibrated against
        // that meets its tolerance on the coarse grids and then stops
        // improving. So asking for adaptation turns the flag on, and asking for
        // it *off* at the same time is a contradiction rather than a
        // preference. Refusing beats silently overriding a key the user wrote.
        if (c.Superconvergent && !*c.Superconvergent)
            throw std::invalid_argument(
                "DegreeAdaptation = true needs Superconvergent = true, but the "
                "configuration sets Superconvergent = false. The error estimate "
                "is the gap between u_h and its postprocessing u*, which is only "
                "the better of the two when the superconvergent scheme is on. "
                "Remove Superconvergent to have it enabled automatically.");

        c.Superconvergent = true;

        // Re-solving a transient from t_initial at a higher degree would mix
        // spatial and temporal error in an estimate that cannot tell them
        // apart, and each level would take the previous one's *final* state as
        // its initial condition and integrate the same interval again -- a
        // wrong answer rather than a poorly-justified one.
        //
        // Two conditions, because naming the mode is not enough: the mode is
        // only consulted once steady-state termination is armed, and arming
        // happens through the presence of SteadyStateTolerance. A config that
        // simply omits it gets the default "PseudoTransient" and time-marches
        // anyway, which is exactly how a transient got through this.
        if (c.SteadyStateSolver == "TimeMarch")
            throw std::invalid_argument(
                "DegreeAdaptation = true is for steady solves, but "
                "SteadyStateSolver = \"TimeMarch\". Use \"PseudoTransient\" or "
                "\"Newton\".");

        // Only of a config file. run_ss() arms termination itself, falling back
        // to 1e-3, so a dict legitimately need not carry the key -- and
        // runAdaptiveDegree checks the solver directly, which catches the dict
        // surface's remaining route in (calling run() rather than run_ss()).
        if (reader == Reader::Toml && !c.SteadyStateTolerance && !c.SteadyStateSolve)
            throw std::invalid_argument(
                "DegreeAdaptation = true needs a steady solve: set "
                "SteadyStateSolve = true, or SteadyStateTolerance to name a "
                "tolerance. Without either, steady-state termination is never "
                "armed, SteadyStateSolver is not consulted, and the run "
                "time-marches every degree.");

        if (c.DegreeTolerance <= 0.0)
            throw std::invalid_argument(
                "DegreeTolerance must be positive; it is a relative L2 error the "
                "loop is trying to get below.");

        if (c.DegreeAdaptationBase < 10.0 || c.DegreeAdaptationBase > 100.0)
            throw std::invalid_argument(
                "DegreeAdaptationBase must be between 10 and 100 -- the range "
                "Giorgiani gives for how much one extra degree may be assumed to "
                "buy. Outside it the rule either creeps up one degree at a time "
                "or overshoots the ceiling in a single step.");

        // Zero would leave the loop asking for a bump it is not allowed to
        // take, so it would re-solve the same degree until the ceiling stopped
        // it -- or forever, if the ceiling is where it already is.
        if (c.MaxDegreeIncrement < 1)
            throw std::invalid_argument(
                "MaxDegreeIncrement must be at least 1: at zero the loop could "
                "never raise the degree and would re-solve the same one.");

        if (c.MaxPolynomialDegree < c.PolynomialDegree)
            throw std::invalid_argument(
                "MaxPolynomialDegree is below PolynomialDegree, so degree "
                "adaptation has nothing it is allowed to do.");
    }

    // What the adaptation drivers measure a level by. Nothing else reads it, so
    // without them it is refused rather than ignored.
    if (auto s = spelling("AdaptationTarget"); s && !c.DegreeAdaptation)
        throw std::invalid_argument(std::format(
            "{} is given, but neither DegreeAdaptation nor MeshAdaptation is on: it says "
            "what they adapt to, and nothing else reads it.",
            *s));
    if (c.AdaptationTarget != "Solution" && c.AdaptationTarget != "Objective")
        throw std::invalid_argument(
            "AdaptationTarget must be \"Solution\" or \"Objective\"; got \"" +
            c.AdaptationTarget + "\".");

    // Adapting to the objectives drives the degree from their discretisation
    // estimate and holds the mesh to where that error is, so it needs what the
    // estimate needs, turns it on, and has no use for the solution target's
    // tolerance. The steady test it pairs with is the one that holds
    // the other half of the same budget, so that is the default; another test
    // may still be named, and then the algebraic error is whatever it leaves.
    if (c.AdaptationTarget == "Objective")
    {
        if (!c.solveAdjoint)
            throw std::invalid_argument(
                "AdaptationTarget = \"Objective\" needs solveAdjoint: it adapts to the "
                "objectives the case's adjoint problem defines, and without solveAdjoint "
                "there is none.");
        if (!c.EstimateObjectiveOnFinish)
            throw std::invalid_argument(
                "AdaptationTarget = \"Objective\" needs EstimateObjectiveOnFinish: each "
                "level is measured by the objective estimate made at the end of its solve.");
        if (spelling("EstimateDiscretisationError") && !c.EstimateDiscretisationError)
            throw std::invalid_argument(
                "AdaptationTarget = \"Objective\" is driven by the discretisation estimate, "
                "but the configuration sets EstimateDiscretisationError = false. Remove it to "
                "have the estimate enabled automatically.");
        c.EstimateDiscretisationError = true;
        if (auto s = spelling("DegreeTolerance"))
            throw std::invalid_argument(std::format(
                "{} is given, but AdaptationTarget = \"Objective\": it is the solution "
                "target's tolerance and would change nothing. ObjectiveTolerance is the "
                "target here.",
                *s));
        if (!spelling("SteadyStateTest"))
            c.SteadyStateTest = "Objective";
        if (c.ObjectiveBudget.size() != 2)
            throw std::invalid_argument(std::format(
                "ObjectiveBudget is the array [discretisation, algebraic]; got {} values.",
                c.ObjectiveBudget.size()));
        if (!(c.ObjectiveBudget[0] > 0.0))
            throw std::invalid_argument(
                "AdaptationTarget = \"Objective\" spends the discretisation share of "
                "ObjectiveBudget, and it is zero.");
    }

    // The objective tolerances are read by the Objective steady test and the
    // Objective adaptation target, so under neither they would be accepted and
    // ignored.
    if (c.SteadyStateTest != "Objective" && c.AdaptationTarget != "Objective")
        for (const char *key : {"ObjectiveTolerance", "ObjectiveAbsoluteTolerance", "ObjectiveBudget"})
            if (auto s = spelling(key))
                throw std::invalid_argument(std::format(
                    "{} is given, but SteadyStateTest is \"{}\" and AdaptationTarget is not "
                    "\"Objective\": the objective tolerances are read by nothing else, and "
                    "would change nothing.",
                    *s, c.SteadyStateTest));

    // The flux balance. What the run is made of -- its scalars, its field model --
    // is not known here; applySolverConfig and the solve's start refuse those.
    if (c.SteadyStateTest == "FluxBalance")
    {
        if (c.FluxBalanceTolerance.empty())
            throw std::invalid_argument(
                "SteadyStateTest = \"FluxBalance\" needs FluxBalanceTolerance: the relative "
                "difference allowed between the flux balance needs and the flux the case gives.");
        if (c.DegreeAdaptation || c.MeshAdaptation || !c.DegreeLadder.empty() || !c.GridLadder.empty())
            throw std::invalid_argument(
                "SteadyStateTest = \"FluxBalance\" cannot be combined with DegreeAdaptation, "
                "MeshAdaptation, DegreeLadder or GridLadder: each level would stop at its own "
                "mesh's limit, which they do not read. MeasureFluxBalance reports the balance "
                "under any other test.");
        if (!c.FieldModel.empty())
            throw std::invalid_argument(
                "SteadyStateTest = \"FluxBalance\" cannot stop a solve with a FieldModel: the "
                "flux balance does not see the field's equations converge. MeasureFluxBalance "
                "reports it under any other test.");
    }
    else if (auto s = spelling("FluxBalanceTolerance"))
        throw std::invalid_argument(std::format(
            "{} is given, but SteadyStateTest is \"{}\": only the FluxBalance test reads it, and "
            "it would change nothing.",
            *s, c.SteadyStateTest));
    else if (auto f = spelling("FluxBalanceFloor"); f && !c.MeasureFluxBalance)
        throw std::invalid_argument(std::format(
            "{} is given, but the run neither stops on the flux balance (SteadyStateTest = "
            "\"FluxBalance\") nor measures it (MeasureFluxBalance).",
            *f));
    if ((c.SteadyStateTest == "FluxBalance" || c.MeasureFluxBalance) && c.SteadyStateSolver == "TimeMarch")
        throw std::invalid_argument(
            "The flux balance is a steady solve's: SteadyStateTest = \"FluxBalance\" and "
            "MeasureFluxBalance need SteadyStateSolver = \"PseudoTransient\" or \"Newton\".");

    return c;
}

// --- makeGrid ---------------------------------------------------------------

// The mesh the configuration asks for, restart or not. Split out because a
// restart needs it as well: the file's mesh says how the stored state is laid
// out, and this says what the run is to be solved on, exactly as fileOrder and
// restartRunOrder split the two degrees.
bool meshIsExplicit(SolverConfig const &config)
{
    return !config.GridPoints.empty() || (config.restart && !config.CellsGiven);
}

int gradingCellsFor(SolverConfig const &config)
{
    if (config.GradingCells != 0)
        return config.GradingCells;

    // A third per layer when grading both ends is what High_Grid_Boundary did, so
    // a config that only ever said High_Grid_Boundary = true gets the same *split*
    // it always had -- the spacing within each layer is what has changed. Half for
    // a single layer. Both are conservative rather than optimal:
    // MESH-REFINEMENT.md §9 measures more graded cells as better on the one
    // problem where this was studied, 9 of 10 beating 5 of 10 by 48x.
    //
    // At least 2, the fewest a layer can have, so that every GridSize the
    // validation admits -- 2 per layer plus one -- builds: a third of 5 is 1.
    const int share = (config.GradingEnd == "Both") ? config.GridSize / 3 : config.GridSize / 2;
    return std::max(share, 2);
}

// See the declaration.
std::string restartFileFor(SolverConfig const &config)
{
    if (!config.restart)
        return {};
    return config.RestartFile.empty() ? config.OutputFilename + ".restart.nc" : config.RestartFile;
}

std::unique_ptr<Grid> configuredGrid(SolverConfig const &config)
{
    if (!config.GridPoints.empty())
        return std::make_unique<Grid>(config.GridPoints);

    if (config.GradedGridBoundary)
    {
        const GradedEnd end = config.GradingEnd == "Lower"   ? GradedEnd::Lower
                              : config.GradingEnd == "Upper" ? GradedEnd::Upper
                                                             : GradedEnd::Both;

        auto points = gradedMeshPoints(
            config.LowerBoundary, config.UpperBoundary,
            static_cast<Grid::Index>(config.GridSize),
            static_cast<Grid::Index>(gradingCellsFor(config)),
            config.LowerBoundaryFraction, config.UpperBoundaryFraction,
            config.GradingRatio, end);

        // The narrowest cell, relative to the domain, and the reason to say so.
        // On Shestakov's problem (docs/adaptivity.rst, "What grading buys") a
        // time-marching run fails once the narrowest cell is around 1e-6 of the
        // span -- IDA's corrector at |h| = MinStepSize, and no setting of
        // MinStepSize, SuppressAlgebraicError or the tolerances gets past it,
        // though a lower MinStepSize buys the decade above -- while Newton and
        // PseudoTransient solve the same meshes down to 1e-15. So
        // the failure that follows points at IDA, not at the mesh, and the run has
        // not run out of accuracy to gain.
        //
        // Taken as a min over every cell rather than from whichever end is graded,
        // so it stays right for Both and cannot be wrong for one end.
        const double span = config.UpperBoundary - config.LowerBoundary;
        double narrowest = span;
        for (std::size_t i = 0; i + 1 < points.size(); ++i)
            narrowest = std::min(narrowest, points[i + 1] - points[i]);

        if (span > 0.0 && narrowest / span < 1.0e-6)
            logmsg<LOG_LEVEL::WARNING>(
                "The graded mesh's narrowest cell is {:.2e} of the domain. Past "
                "roughly 1e-6 a time-marching run is limited by the time integrator, "
                "not the discretisation: expect IDA corrector failures at "
                "|h| = MinStepSize that no setting cures. A Newton or "
                "PseudoTransient steady solve is not limited this way.",
                narrowest / span);

        return std::make_unique<Grid>(points);
    }

    return std::make_unique<Grid>(config.LowerBoundary, config.UpperBoundary,
                                  config.GridSize);
}

std::unique_ptr<Grid> makeGrid(SolverConfig const &config,
                               netCDF::NcFile *restart, unsigned int &k)
{
    if (config.restart)
    {
        if (restart == nullptr)
            throw std::invalid_argument("restart is set but no restart file was opened.");

        netCDF::NcGroup GridGroup = restart->getGroup("Grid");
        auto nPoints = GridGroup.getDim("Index").getSize();
        std::vector<Position> CellBoundaries(nPoints);
        GridGroup.getVar("CellBoundaries").getVar(CellBoundaries.data());
        GridGroup.getVar("PolyOrder").getVar(&k);
        return std::make_unique<Grid>(CellBoundaries);
    }

    k = config.PolynomialDegree;
    return configuredGrid(config);
}

// --- restartRunGrid ---------------------------------------------------------

namespace
{
// "8 uniform cells over [0, 1]" or "9 graded cells over [0, 1], narrowest 0.0054":
// enough to tell two meshes apart in a warning when they share a count and a
// domain, which is exactly when a uniform remesh of a graded file looks like no
// change at all.
std::string describeMesh(Grid const &grid)
{
    const Grid::Index n = grid.getNCells();
    double narrowest = grid[0].h(), widest = grid[0].h();
    for (Grid::Index i = 1; i < n; ++i)
    {
        narrowest = std::min(narrowest, grid[i].h());
        widest = std::max(widest, grid[i].h());
    }
    const bool uniform = widest - narrowest <= 1e-12 * (grid.upperBoundary() - grid.lowerBoundary());
    return uniform ? std::format("{} uniform cells over [{:g}, {:g}]", n,
                                 grid.lowerBoundary(), grid.upperBoundary())
                   : std::format("{} non-uniform cells over [{:g}, {:g}], narrowest {:.2g}", n,
                                 grid.lowerBoundary(), grid.upperBoundary(), narrowest);
}
} // namespace

std::unique_ptr<Grid> restartRunGrid(SolverConfig const &config, Grid const &fileGrid)
{
    // Not a restart, or a restart whose configuration describes no mesh: the
    // file's, cell for cell. The second is what lets a run resume on a mesh no
    // configuration rule produces -- one MeshAdaptation graded, or one written
    // out by hand -- without copying its boundaries into GridPoints.
    if (!config.restart || !config.CellsGiven)
        return std::make_unique<Grid>(fileGrid);

    // An end of the domain the configuration does not give is the file's, not
    // the schema default: "GridSize = 20" on a restart means the file's domain
    // at 20 cells, and a run over [-1, 1] should not be moved onto [0, 1] for
    // want of two keys that nothing required.
    SolverConfig asked = config;
    if (!config.LowerBoundaryGiven)
        asked.LowerBoundary = fileGrid.lowerBoundary();
    if (!config.UpperBoundaryGiven)
        asked.UpperBoundary = fileGrid.upperBoundary();
    std::unique_ptr<Grid> wanted = configuredGrid(asked);

    // The common case, and it returns the file's own object rather than an
    // equal one so that a restart onto the same mesh is the path it always was,
    // down to the cell boundaries being the very doubles the file holds.
    if (*wanted == fileGrid)
        return std::make_unique<Grid>(fileGrid);

    // Loud, for the same reason restartRunOrder is: the configuration has asked
    // for something the file cannot supply directly, and a user who reached
    // this by copying a config from elsewhere should be told which mesh won.
    // Refining is safe -- the stored element polynomials are evaluated at the
    // new nodes -- while coarsening is a genuine approximation, and either way
    // the trace is rebuilt, since lambda lives on faces that have moved.
    logmsg<LOG_LEVEL::WARNING>(
        "Restart file was written on {}, but the configuration asks for {}. The "
        "state will be projected onto the new mesh and the trace rebuilt{}. "
        "Remove GridSize and GridPoints to resume on the file's mesh instead.",
        describeMesh(fileGrid), describeMesh(*wanted),
        wanted->getNCells() < fileGrid.getNCells()
            ? ", which discards information at this resolution"
            : "");

    return wanted;
}

// --- restartRunOrder --------------------------------------------------------

unsigned int restartRunOrder(SolverConfig const &config, unsigned int fileOrder)
{
    if (!config.restart || config.PolynomialDegree == fileOrder)
        return fileOrder;

    // Loud rather than silent, in both directions. Refining puts the stored
    // solution inside the new space and loses nothing; coarsening is a genuine
    // approximation, and a user who reached this by copying a config from
    // elsewhere should be told which number won.
    logmsg<LOG_LEVEL::WARNING>(
        "Restart file was written at PolynomialDegree = {}, but the "
        "configuration asks for {}. The state will be projected onto the new "
        "space rather than copied{}.",
        fileOrder, config.PolynomialDegree,
        config.PolynomialDegree < fileOrder ? ", which discards information at this resolution" : "");

    return config.PolynomialDegree;
}

// --- applySolverConfig ------------------------------------------------------

void applySolverConfig(SolverConfig const &config, SystemSolver &system)
{
    // The only place a configuration reaches the solver. That is the point --
    // it is what stops the TOML path and the dict path configuring differently
    // -- but it also means a block dropped from here un-configures *both*
    // surfaces at once, where the same slip used to affect one.
    system.setOutputCadence(config.delta_t);
    system.setTolerances(config.AbsoluteTolerance, config.RelativeTolerance);
    {
        using W = SystemSolver::ErrorWeights;
        static const std::map<std::string, W> schemes{
            {"Pointwise", W::Pointwise},       {"AlgebraicMax", W::AlgebraicMax},
            {"AllMax", W::AllMax},             {"Derivative", W::Derivative},
            {"DerivativeLocal", W::DerivativeLocal}, {"Hybrid", W::Hybrid},
            {"HybridLocal", W::HybridLocal}};
        auto it = schemes.find(config.ErrorWeights);
        if (it == schemes.end())
            throw std::invalid_argument("ErrorWeights must be one of Pointwise, AlgebraicMax, AllMax, Derivative, "
                                        "DerivativeLocal, Hybrid or HybridLocal; got \"" +
                                        config.ErrorWeights + "\".");
        system.setErrorWeights(it->second);
    }
    system.setTau(config.tau);
    system.setMaxPhysicsBatch(config.MaxPhysicsBatch);

    // Rejected rather than defaulted, as SteadyStateSolver is.
    SystemSolver::TauUpdate tauUpdate;
    if (config.tauUpdate == "Residual")
        tauUpdate = SystemSolver::TauUpdate::Residual;
    else if (config.tauUpdate == "ContinuationStep")
        tauUpdate = SystemSolver::TauUpdate::ContinuationStep;
    else if (config.tauUpdate == "JacobianBuild")
        tauUpdate = SystemSolver::TauUpdate::JacobianBuild;
    else
        throw std::invalid_argument(
            "tauUpdate must be \"Residual\", \"ContinuationStep\" or \"JacobianBuild\"; got \"" +
            config.tauUpdate + "\".");

    SystemSolver::TauKappa tauKappa;
    if (config.TauKappa == "Nodal")
        tauKappa = SystemSolver::TauKappa::Nodal;
    else if (config.TauKappa == "Face")
        tauKappa = SystemSolver::TauKappa::Face;
    else
        throw std::invalid_argument("TauKappa must be \"Nodal\" or \"Face\"; got \"" +
                                    config.TauKappa + "\".");

    if (config.tauScaling == "Constant")
    {
        // A key that changes nothing is refused rather than ignored.
        if (tauUpdate != SystemSolver::TauUpdate::Residual)
            throw std::invalid_argument(
                "tauUpdate only applies under tauScaling = \"Diffusive\"; a Constant tau "
                "is never re-evaluated.");
        if (tauKappa != SystemSolver::TauKappa::Nodal)
            throw std::invalid_argument(
                "TauKappa only applies under tauScaling = \"Diffusive\"; a Constant tau "
                "reads no kappa.");
        system.setTauScaling(SystemSolver::TauScaling::Constant, config.tauFloor);
    }
    else if (config.tauScaling == "Diffusive")
    {
        if (!(config.tau > 0.0) || !(config.tauFloor > 0.0))
            throw std::invalid_argument(
                "tauScaling = \"Diffusive\" needs tau > 0 and tauFloor > 0: the floor is "
                "what keeps a face where kappa vanishes -- a degenerate axis, say -- "
                "from leaving its trace unknown undetermined.");
        // The adjoint is the transpose of a Jacobian that holds tau fixed, so it
        // would be missing d tau / dy and return a gradient that is wrong with
        // nothing to say so.
        if (config.solveAdjoint)
            throw std::invalid_argument(
                "tauScaling = \"Diffusive\" cannot be combined with solveAdjoint: tau "
                "depends on the state and the adjoint does not carry d tau / dy, so the "
                "gradients would be silently wrong. Use tauScaling = \"Constant\".");
        system.setTauScaling(SystemSolver::TauScaling::Diffusive, config.tauFloor, tauUpdate,
                             tauKappa);
    }
    else
        throw std::invalid_argument(
            "tauScaling must be \"Constant\" or \"Diffusive\"; got \"" + config.tauScaling + "\".");
    system.setInitialTime(config.t_initial);
    system.setInitialTimestep(config.initialTimestep);
    system.setInputFile(config.OutputFilename);
    // Where a geometry model's own restart data sits, if this is a restart and
    // the model wrote any. Empty otherwise, which is what says "do not look".
    system.setRestartPath(restartFileFor(config));
    system.setSolveAdjoint(config.solveAdjoint);
    // The adjoint states it would write are solved at the end of a run only when
    // solveAdjoint is set, so without it there is nothing to write.
    if (config.WriteAdjoints && !config.solveAdjoint)
        throw std::invalid_argument(
            "WriteAdjoints needs solveAdjoint: the adjoint states it writes are the ones the "
            "end-of-run adjoint solve leaves.");
    system.setWriteAdjoints(config.WriteAdjoints);
    // The discretisation estimate rides on the objective estimate, which is made
    // at the end of each steady solve for the adjoint problem solveAdjoint
    // attaches; without either there is nothing to estimate, and a time march
    // makes no estimate at all.
    if (config.EstimateDiscretisationError)
    {
        if (!config.solveAdjoint || !config.EstimateObjectiveOnFinish)
            throw std::invalid_argument(
                "EstimateDiscretisationError needs solveAdjoint and EstimateObjectiveOnFinish: "
                "it is made alongside the objective estimate, for the objectives the case's "
                "adjoint problem defines.");
        if (config.SteadyStateSolver == "TimeMarch")
            throw std::invalid_argument(
                "EstimateDiscretisationError applies to SteadyStateSolver = \"PseudoTransient\" "
                "or \"Newton\": it is made at the end of a steady solve, which a time march "
                "does not make.");
    }
    system.setEstimateDiscretisationError(config.EstimateDiscretisationError);
    system.setNOutput(config.OutputPoints);
    system.setMinStepSize(config.MinStepSize);
    system.setZeroFlux(config.zeroFlux);
    // Absent means off, as it always has. loadSolverConfig has already turned
    // it on when DegreeAdaptation asked for it, so by here the optional carries
    // the decision rather than the raw key.
    system.setSuperconvergent(config.Superconvergent.value_or(false));
    system.setWriteOutput(config.WriteOutput);
    system.setWriteGeometry(config.WriteGeometry);
    system.setInitialGeometryIterations(static_cast<Index>(config.InitialGeometryIterations));
    if (config.GeometryOutputSlots)
        system.setGeometryOutputSlots(*config.GeometryOutputSlots);
    system.setWriteDatFile(config.WriteDatFile);
    system.setWriteDebugDatFiles(config.WriteDebugDatFiles);
    system.setAggressiveTimesteps(config.AggressiveTimesteps);
    system.setSuppressAlgebraicError(config.SuppressAlgebraicError);

    // Rejected here rather than defaulted, because a typo in this key would
    // otherwise silently pick a different algorithm.
    if (config.NewtonScaling == "Unit")
        system.setNewtonScaling(SystemSolver::NewtonScaling::Unit);
    else if (config.NewtonScaling == "ErrorWeights")
        system.setNewtonScaling(SystemSolver::NewtonScaling::ErrorWeights);
    else
        throw std::invalid_argument(
            "NewtonScaling must be \"Unit\" or \"ErrorWeights\"; got \"" +
            config.NewtonScaling + "\".");

    if (config.SteadyStateTest == "Residual")
        system.setSteadyTest(SystemSolver::SteadyTest::Residual);
    else if (config.SteadyStateTest == "NewtonStep")
        system.setSteadyTest(SystemSolver::SteadyTest::NewtonStep);
    else if (config.SteadyStateTest == "Objective")
    {
        // The objectives are the adjoint problem's, and only solveAdjoint
        // attaches one.
        if (!config.solveAdjoint)
            throw std::invalid_argument(
                "SteadyStateTest = \"Objective\" needs solveAdjoint: it stops on the objectives "
                "the case's adjoint problem defines, and without solveAdjoint there is none.");
        if (config.SteadyStateSolver == "TimeMarch")
            throw std::invalid_argument(
                "SteadyStateTest = \"Objective\" applies to SteadyStateSolver = "
                "\"PseudoTransient\" or \"Newton\"; a time march stops on \"Residual\" or "
                "\"NewtonStep\".");
        if (config.ObjectiveBudget.size() != 2)
            throw std::invalid_argument(std::format(
                "ObjectiveBudget is the array [discretisation, algebraic]; got {} values.",
                config.ObjectiveBudget.size()));
        system.setSteadyTest(SystemSolver::SteadyTest::Objective);
    }
    else if (config.SteadyStateTest == "FluxBalance")
    {
        system.setFluxBalanceTolerance(config.FluxBalanceTolerance);
        system.setSteadyTest(SystemSolver::SteadyTest::FluxBalance);
        system.checkFluxBalanceTest();
    }
    else
        throw std::invalid_argument(
            "SteadyStateTest must be \"Residual\", \"NewtonStep\", \"Objective\" or \"FluxBalance\"; got \"" +
            config.SteadyStateTest + "\".");
    system.setMeasureSteadyCorrection(config.SteadyStateMeasureCorrection);
    system.setFluxBalanceFloor(config.FluxBalanceFloor);
    system.setMeasureFluxBalance(config.MeasureFluxBalance);

    if (config.SteadyStateSolver == "PseudoTransient")
        system.setSteadyMode(SystemSolver::SteadyMode::PseudoTransient);
    else if (config.SteadyStateSolver == "TimeMarch")
        system.setSteadyMode(SystemSolver::SteadyMode::TimeMarch);
    else if (config.SteadyStateSolver == "Newton")
        system.setSteadyMode(SystemSolver::SteadyMode::Newton);
    else
        throw std::invalid_argument(
            "SteadyStateSolver must be \"PseudoTransient\", \"TimeMarch\" or "
            "\"Newton\"; got \"" + config.SteadyStateSolver + "\".");

    // Rejected rather than defaulted, for the same reason SteadyStateSolver is:
    // a typo here would otherwise silently pick a different algorithm. The
    // FieldModel key is not applied here -- see SolverConfig.hpp.
    if (config.FieldSolve == "iterative")
        system.setFieldSolveMode(SystemSolver::FieldSolveMode::Iterative);
    else if (config.FieldSolve == "exact")
        system.setFieldSolveMode(SystemSolver::FieldSolveMode::Exact);
    else if (config.FieldSolve == "krylov")
        system.setFieldSolveMode(SystemSolver::FieldSolveMode::Krylov);
    else
        throw std::invalid_argument("FieldSolve must be \"iterative\", \"krylov\" or \"exact\"; got \"" +
                                    config.FieldSolve + "\".");

    system.setFieldSolveTolerance(config.FieldSolveTolerance);
    system.setFieldSolveMaxSweeps(config.FieldSolveMaxSweeps);
    system.setFieldSolveMaxAdjointSweeps(config.FieldSolveMaxAdjointSweeps);
    system.setFieldSolveAdjointTolerance(config.FieldSolveAdjointTolerance);

    if (config.PseudoTransientInitialStep > 0.0)
        system.setPseudoTransientInitialStep(config.PseudoTransientInitialStep);
    if (config.PseudoTransientMaxStep > 0.0)
        system.setPseudoTransientMaxStep(config.PseudoTransientMaxStep);

    system.setMaxRejectedSteps(config.MaxRejectedSteps);

    if (config.BoundCheck == "Nodal")
        system.setBoundCheck(SystemSolver::BoundCheck::Nodal);
    else if (config.BoundCheck == "WholeCell")
        system.setBoundCheck(SystemSolver::BoundCheck::WholeCell);
    else
        throw std::invalid_argument("BoundCheck must be \"Nodal\" or \"WholeCell\"; got \"" +
                                    config.BoundCheck + "\".");
    system.setBoundStepFraction(config.BoundStepFraction);

    // Unconditional, unlike the two above: those use 0 as "unset", which works
    // because a zero step is meaningless, but a zero SER *rate* is a legitimate
    // setting -- grow at the floor alone. So the schema's defaults are the real
    // ones and are applied every time. The setters throw std::logic_error on a
    // bad value; loadSolverConfig's contract is std::invalid_argument, so
    // rewrap rather than letting a different exception type escape this path.
    try
    {
        system.setPseudoTransientSERRate(config.PseudoTransientSERRate);
        system.setPseudoTransientSERFloor(config.PseudoTransientSERFloor);
        system.setEstimateObjectiveOnFinish(config.EstimateObjectiveOnFinish);
        system.setMaxContinuationSteps(config.MaxContinuationSteps);
        system.setNewtonMaxIterations(config.NewtonMaxIterations);
        system.setAdaptEquilibrium(config.AdaptEquilibrium);
        system.setNewtonJacobianReuse(config.NewtonJacobianReuse);
        system.setNewtonStepTolerance(config.NewtonStepTolerance);
        system.setSteadyStateStepTolerance(config.SteadyStateStepTolerance);
        system.setObjectiveTolerance(config.ObjectiveTolerance, config.ObjectiveAbsoluteTolerance);
        if (config.ObjectiveBudget.size() == 2)
            system.setObjectiveBudget(config.ObjectiveBudget[0], config.ObjectiveBudget[1]);
        system.setSteadyStateDiagnostics(config.SteadyStateDiagnostics);
        system.setSteadyStateStepDiagnostics(config.SteadyStateStepDiagnostics);

        system.setForceConsistentIC(config.ForceConsistentIC);
    }
    catch (std::logic_error const &e)
    {
        throw std::invalid_argument(e.what());
    }

    // Presence arms it, which is what the TOML reader has always done;
    // Two ways to ask for a steady solve, and they compose: SteadyStateTolerance
    // names a tolerance and arms termination with it, while SteadyStateSolve
    // arms termination and takes the default. A config giving both gets the
    // tolerance it asked for; one giving neither time-marches.
    //
    // The second key exists because arming used to be a side effect of choosing
    // a tolerance, so asking for a steady solve meant having an opinion about
    // how tight it should be -- and a config that named SteadyStateSolver but
    // omitted the tolerance looked like a steady solve and was not one.
    if (config.SteadyStateTolerance)
    {
        logmsg<LOG_LEVEL::INFO>(
            "Running until steady state achieved (variation below {}) or end time reached.",
            *config.SteadyStateTolerance);
        system.setSteadyStateTolerance(*config.SteadyStateTolerance);
    }
    else if (config.SteadyStateSolve)
    {
        logmsg<LOG_LEVEL::INFO>(
            "Running until steady state achieved (default tolerance) or end time reached.");
        system.setSteadyStateTermination(true);
    }
}

FieldCouplingMode chooseFieldCoupling(SolverConfig const &config, SystemSpec const &spec,
                                      bool fieldHasDynamics)
{
    const bool derivatives = spec.geometryDerivatives != GeometryDerivatives::None;

    if (config.FieldCoupling == "consistent")
        return FieldCouplingMode::Consistent;

    if (config.FieldCoupling == "coupled" || config.FieldCoupling == "reduced")
    {
        if (!derivatives)
            throw std::invalid_argument(
                "FieldCoupling = \"" + config.FieldCoupling +
                "\" needs the transport system's derivatives in the "
                "geometry, and it declares none (geometryDerivatives = None). Use \"consistent\" "
                "or \"auto\".");
        if (config.FieldCoupling == "coupled")
            return FieldCouplingMode::Coupled;

        // The reduced mode runs the field as an equilibrium, so what that
        // cannot carry it cannot either.
        if (fieldHasDynamics)
            throw std::invalid_argument(
                "FieldCoupling = \"reduced\" runs the field as an equilibrium of the transport "
                "state, and this field has dynamics (a differential field unknown, or a field row "
                "reading du/dt). Use \"coupled\".");
        return FieldCouplingMode::Reduced;
    }

    // "auto". What forces the coupled field: the black-box mode can neither
    // carry a field with dynamics of its own nor differentiate through one.
    std::vector<std::string> needs;
    if (fieldHasDynamics)
        needs.emplace_back(
            "the field has dynamics (a differential field unknown, or a field row reading du/dt)");
    if (config.solveAdjoint || config.SteadyStateTest == "Objective")
        needs.emplace_back("an adjoint is solved (solveAdjoint, or SteadyStateTest = \"Objective\")");

    if (!derivatives)
    {
        if (!needs.empty())
        {
            std::string why = needs.front();
            for (size_t i = 1; i < needs.size(); ++i)
                why += ", and " + needs[i];
            throw std::invalid_argument(
                "The field must be coupled because " + why +
                ", but the transport system declares no derivatives in the geometry "
                "(geometryDerivatives = None).");
        }
        logmsg<LOG_LEVEL::INFO>("FieldCoupling = \"auto\": consistent, since the transport system "
                                "declares no derivatives in the geometry.");
        return FieldCouplingMode::Consistent;
    }
    if (!needs.empty())
        return FieldCouplingMode::Coupled;

    // A steady solve -- PseudoTransient or Newton; TimeMarch integrates, and is
    // a transient for this purpose -- with derivatives the solver has to
    // difference: nGeometry + 1 value evaluations per Jacobian build cost more
    // than the black box's slower Newton does.
    const bool steady = config.SteadyStateTolerance.has_value() || config.SteadyStateSolve;
    if (spec.geometryDerivatives == GeometryDerivatives::Differenced && steady &&
        config.SteadyStateSolver != "TimeMarch")
    {
        logmsg<LOG_LEVEL::INFO>("FieldCoupling = \"auto\": consistent, for a steady solve with "
                                "differenced geometry derivatives.");
        return FieldCouplingMode::Consistent;
    }
    return FieldCouplingMode::Coupled;
}

// See the declaration. The rule is the field model's with "reduced" in place of
// "coupled", except that a model's differenced response sends steady solves to
// "consistent": it changes no transport cost, but makes tier 1's steady solves
// spend several times tier 0's equilibrium solves to save under a fifth of its
// physics (docs/field_coupling.rst has the table).
FieldCouplingMode chooseEquilibriumCoupling(SolverConfig const &config, SystemSpec const &spec,
                                            bool differencedResponse)
{
    const bool derivatives = spec.geometryDerivatives != GeometryDerivatives::None;
    const bool adjoint = config.solveAdjoint || config.SteadyStateTest == "Objective";

    if (config.FieldCoupling == "coupled")
        throw std::invalid_argument("FieldCoupling = \"coupled\" is not available to a native equilibrium "
                                    "model, which has no unknowns. Use \"reduced\" or \"consistent\".");
    if (config.FieldCoupling == "consistent")
    {
        if (adjoint)
            throw std::invalid_argument(
                "FieldCoupling = \"consistent\" cannot solve an adjoint (solveAdjoint, or SteadyStateTest = "
                "\"Objective\"): the black box has no response to transpose. Use \"reduced\".");
        return FieldCouplingMode::Consistent;
    }
    if (config.FieldCoupling == "reduced")
    {
        if (!derivatives)
            throw std::invalid_argument(
                "FieldCoupling = \"reduced\" needs the transport system's derivatives in the geometry, and it "
                "declares none (geometryDerivatives = None). Use \"consistent\" or \"auto\".");
        return FieldCouplingMode::Reduced;
    }

    // "auto".
    if (adjoint)
    {
        if (!derivatives)
            throw std::invalid_argument(
                "An adjoint is solved (solveAdjoint, or SteadyStateTest = \"Objective\"), which with a native "
                "equilibrium model needs FieldCoupling = \"reduced\", but the transport system declares no "
                "derivatives in the geometry (geometryDerivatives = None).");
        return FieldCouplingMode::Reduced;
    }
    if (!derivatives)
    {
        logmsg<LOG_LEVEL::INFO>("FieldCoupling = \"auto\": consistent, since the transport system "
                                "declares no derivatives in the geometry.");
        return FieldCouplingMode::Consistent;
    }
    const bool steady = config.SteadyStateTolerance.has_value() || config.SteadyStateSolve;
    if (steady && config.SteadyStateSolver != "TimeMarch" &&
        (spec.geometryDerivatives == GeometryDerivatives::Differenced || differencedResponse))
    {
        logmsg<LOG_LEVEL::INFO>("FieldCoupling = \"auto\": consistent, for a steady solve with {}.",
                                differencedResponse ? "a differenced equilibrium response"
                                                    : "differenced geometry derivatives");
        return FieldCouplingMode::Consistent;
    }
    return FieldCouplingMode::Reduced;
}

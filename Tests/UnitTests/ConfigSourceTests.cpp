// Reading a [configuration] table against the schema.
//
// The rules under test here are the ones that used to be open-coded twice and
// differently: what is required, what an absent key defaults to, what happens
// to a key nobody recognises, and the two conditional requirements that a flat
// required-list cannot express.

#include <boost/test/unit_test.hpp>

#include "SolverConfig.hpp"
// applySolverConfig is the single point at which a configuration reaches the
// solver, so the tests below build a real one and read the settings back.
#include "SystemSolver.hpp"
#include "CapturedOutput.hpp"
#include "DegreeAdaptation.hpp"
#include "PhysicsInstance.hpp"
#include "TestDiffusion.hpp"

// SolverConfig.hpp only forward-declares Grid, so that it stays cheap to include
// and pybind11-free. The graded-mesh cases below inspect the Grid makeGrid built,
// so they need the definition; taken here rather than by widening that header.
#include "gridStructures.hpp"

#include <map>
#include <stdexcept>
#include <format>
#include <string>

namespace
{
SolverConfig load(std::string const &body)
{
    auto v = toml::parse_str(body);
    TomlConfigSource src(v);
    return loadSolverConfig(src, ConfigSchema::Reader::Toml);
}

// The smallest config that satisfies every unconditional requirement.
const std::string minimal =
    "PolynomialDegree = 2\n"
    "GridSize = 8\n"
    "delta_t = 0.1\n"
    "t_final = 1.0\n"
    "LowerBoundary = 0.0\n"
    "UpperBoundary = 1.0\n"
    "TransportSystem = \"LinearDiffusion\"\n";

// A second ConfigSource over a plain map, standing in for the dict.
//
// DictConfigSource itself needs pybind11 and so cannot be linked into these
// tests. What these exercise is not pybind's casting but the machinery above
// it -- validation, aliases, defaults -- which is shared. The real dict is
// covered by python/Tests/test_run_config.py.
class MapConfigSource : public ConfigSource
{
public:
    std::map<std::string, ConfigSchema::Value> values;
    std::string fallback;

    bool contains(std::string_view key) const override
    {
        return values.count(std::string(key)) > 0;
    }
    ConfigSchema::Value get(std::string_view key, ConfigSchema::Type) const override
    {
        return values.at(std::string(key));
    }
    std::vector<std::string> keys() const override
    {
        std::vector<std::string> out;
        for (auto const &[k, v] : values)
            out.push_back(k);
        return out;
    }
    std::string outputFilenameFallback() const override { return fallback; }
};
} // namespace

BOOST_AUTO_TEST_SUITE(config_source_tests, *boost::unit_test::tolerance(1e-12))

BOOST_AUTO_TEST_CASE(a_minimal_config_loads_with_every_default_applied)
{
    auto c = load(minimal);

    BOOST_TEST(c.PolynomialDegree == 2u);
    BOOST_TEST(c.GridSize == 8);
    BOOST_TEST(c.tau == 1.0);
    BOOST_TEST(c.RelativeTolerance == 1e-3);
    BOOST_REQUIRE(c.AbsoluteTolerance.size() == 1u);
    BOOST_TEST(c.AbsoluteTolerance[0] == 1e-3);
    BOOST_TEST(c.MinStepSize == 1e-7);
    BOOST_TEST(c.OutputPoints == 301);
    BOOST_TEST(c.WriteOutput);
    BOOST_TEST(!c.WriteDatFile);
    // Superconvergent is a std::optional: absent, rather than present-and-false.
    // Presence is the signal, because DegreeAdaptation defaults it to true and
    // has to be able to tell "not asked for" from "asked against".
    const bool superconvergentAbsent = !c.Superconvergent.has_value();
    BOOST_TEST(superconvergentAbsent);
    BOOST_TEST(!c.AggressiveTimesteps);
    // Absent too, so that the solver can decide by whether a field is attached.
    const bool suppressAbsent = !c.SuppressAlgebraicError.has_value();
    BOOST_TEST(suppressAbsent);
    // Off by default: a steady solve and a restart skip IDACalcIC, and this is
    // what puts it back. See setForceConsistentIC.
    BOOST_TEST(!c.ForceConsistentIC);
    // PseudoTransient, not TimeMarch: run_ss() and a config carrying
    // SteadyStateTolerance both take the continuation path unless told not to.
    BOOST_TEST(c.SteadyStateSolver == "PseudoTransient");
    BOOST_TEST(c.PseudoTransientInitialStep == 0.0);
    BOOST_TEST(c.PseudoTransientMaxStep == 0.0);

    // Unlike the two above, these two are real values rather than "unset"
    // sentinels: a zero SER rate means "grow at the floor alone", so the
    // schema default is what the solver is configured with every time.
    BOOST_TEST(c.PseudoTransientSERRate == 1.0);
    BOOST_TEST(c.PseudoTransientSERFloor == 2.0);
    BOOST_TEST(c.NewtonMaxIterations == 20u);
    BOOST_TEST(c.NewtonJacobianReuse == 1u);
    BOOST_TEST(c.NewtonStepTolerance == 0.0);
    BOOST_TEST(c.NewtonScaling == "Unit");
    BOOST_TEST(c.SteadyStateDiagnostics == false);
    BOOST_TEST(c.SteadyStateStepDiagnostics == false);
}

BOOST_AUTO_TEST_CASE(absolute_tolerance_defaults_to_1e_3)
{
    // It was 1e-2 in MaNTA.cpp and 1e-3 in PyRunner.cpp. All 68 configs in the
    // tree set it explicitly, so the TOML default was unreachable in practice
    // and 1e-3 -- the Python value -- wins.
    auto c = load(minimal);
    BOOST_REQUIRE(c.AbsoluteTolerance.size() == 1u);
    BOOST_TEST(c.AbsoluteTolerance[0] == 1e-3);
}

BOOST_AUTO_TEST_CASE(absolute_tolerance_accepts_a_scalar_or_an_array)
{
    BOOST_TEST(load(minimal + "AbsoluteTolerance = 1e-5\n").AbsoluteTolerance == std::vector<double>{1e-5},
               boost::test_tools::per_element());
    BOOST_TEST(load(minimal + "AbsoluteTolerance = [1e-5, 1e-6]\n").AbsoluteTolerance ==
                   (std::vector<double>{1e-5, 1e-6}),
               boost::test_tools::per_element());
    // The old spelling is an alias: every config written before the rename
    // reads the same.
    BOOST_TEST(load(minimal + "Absolute_tolerance = [1e-5, 1e-6]\n").AbsoluteTolerance ==
                   (std::vector<double>{1e-5, 1e-6}),
               boost::test_tools::per_element());
    // RelativeTolerance was renamed with it, and keeps its old spelling too.
    BOOST_TEST(load(minimal + "RelativeTolerance = 1e-5\n").RelativeTolerance == 1e-5);
    BOOST_TEST(load(minimal + "Relative_tolerance = 1e-5\n").RelativeTolerance == 1e-5);
}

BOOST_AUTO_TEST_CASE(an_integer_is_accepted_where_a_number_is_wanted)
{
    // TOML distinguishes 1 from 1.0, and `tau = 1` is entirely natural.
    BOOST_TEST(load(minimal + "tau = 2\n").tau == 2.0);
}

BOOST_AUTO_TEST_CASE(a_missing_required_key_is_an_error_naming_it)
{
    try
    {
        load("GridSize = 8\ndelta_t = 0.1\nTransportSystem = \"X\"\n");
        BOOST_FAIL("expected a throw");
    }
    catch (std::invalid_argument const &e)
    {
        BOOST_TEST(std::string(e.what()).find("PolynomialDegree") != std::string::npos);
    }
}

BOOST_AUTO_TEST_CASE(every_missing_required_key_is_reported_at_once)
{
    // Reporting only the first turns fixing a config into a guessing game one
    // key at a time.
    try
    {
        load("TransportSystem = \"X\"\n");
        BOOST_FAIL("expected a throw");
    }
    catch (std::invalid_argument const &e)
    {
        std::string msg = e.what();
        BOOST_TEST(msg.find("PolynomialDegree") != std::string::npos);
        BOOST_TEST(msg.find("GridSize") != std::string::npos);
        BOOST_TEST(msg.find("delta_t") != std::string::npos);
    }
}

BOOST_AUTO_TEST_CASE(an_unknown_key_is_an_error_suggesting_the_nearest)
{
    try
    {
        load(minimal + "Superconvergnet = true\n");
        BOOST_FAIL("expected a throw");
    }
    catch (std::invalid_argument const &e)
    {
        std::string msg = e.what();
        BOOST_TEST(msg.find("Superconvergnet") != std::string::npos);
        BOOST_TEST(msg.find("Superconvergent") != std::string::npos);
    }
}

BOOST_AUTO_TEST_CASE(a_deprecated_alias_is_accepted)
{
    BOOST_TEST(load(minimal + "tZero = 0.5\n").t_initial == 0.5);
    BOOST_TEST(load(minimal + "aggressiveTimesteps = true\n").AggressiveTimesteps);
}

BOOST_AUTO_TEST_CASE(a_key_and_its_alias_together_is_an_error)
{
    // Silently preferring one would make the config lie about what it does.
    BOOST_CHECK_THROW(load(minimal + "t_initial = 1.0\ntZero = 2.0\n"),
                      std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(a_wrong_type_names_the_key_and_both_types)
{
    try
    {
        load(minimal + "Superconvergent = \"yes\"\n");
        BOOST_FAIL("expected a throw");
    }
    catch (std::invalid_argument const &e)
    {
        std::string msg = e.what();
        BOOST_TEST(msg.find("Superconvergent") != std::string::npos);
        BOOST_TEST(msg.find("boolean") != std::string::npos);
    }
}

BOOST_AUTO_TEST_CASE(the_cli_keys_are_accepted_and_ignored)
{
    // Eight .conf files in the tree carry these for manta.cli. Rejecting them
    // would break every one.
    auto c = load(minimal +
                  "PythonModuleName = \"case\"\nPythonModuleFile = \"case.py\"\n");
    BOOST_TEST(c.TransportSystem == "LinearDiffusion");
}

BOOST_AUTO_TEST_CASE(a_problem_selection_key_is_an_error_for_the_dict_reader)
{
    // TransportSystem is in the schema -- a config file needs it -- but it
    // means nothing to Runner.configure, which is handed the physics object.
    // Accepting and ignoring it is what the old reader did, and is the exact
    // failure mode this schema exists to stop.
    MapConfigSource src;
    src.values = {
        {"PolynomialDegree", 2u}, {"GridSize", 8}, {"delta_t", 0.1},
        {"LowerBoundary", 0.0},   {"UpperBoundary", 1.0},
        {"OutputFilename", std::string("out")},
        {"TransportSystem", std::string("LinearDiffusion")},
    };

    try
    {
        loadSolverConfig(src, ConfigSchema::Reader::Dict);
        BOOST_FAIL("expected a throw");
    }
    catch (std::invalid_argument const &e)
    {
        std::string msg = e.what();
        BOOST_TEST(msg.find("TransportSystem") != std::string::npos);
        BOOST_TEST(msg.find("object") != std::string::npos);
    }
}

BOOST_AUTO_TEST_CASE(a_problem_selection_key_is_fine_for_the_toml_reader)
{
    BOOST_TEST(load(minimal).TransportSystem == "LinearDiffusion");
}

BOOST_AUTO_TEST_CASE(the_field_model_key_is_read_by_both_surfaces)
{
    // Both surfaces name a registered model: runManta instantiates it from the
    // config file, PyRunner from the dict, through geometrySourceFromConfig.
    BOOST_TEST(load(minimal).FieldModel == "");
    BOOST_TEST(load(minimal + "FieldModel = \"SomeModel\"\n").FieldModel == "SomeModel");

    MapConfigSource src;
    src.values = {
        {"Polynomial_degree", 2u}, {"Grid_size", 8}, {"delta_t", 0.1},
        {"Lower_boundary", 0.0},   {"Upper_boundary", 1.0},
        {"OutputFilename", std::string("out")},
        {"FieldModel", std::string("SomeModel")},
    };
    BOOST_TEST(loadSolverConfig(src, ConfigSchema::Reader::Dict).FieldModel == "SomeModel");
}

// FieldCoupling, resolved against what the case and the model supply. The table
// is the policy docs/field_coupling.rst states: coupled wherever the case has
// geometry derivatives, except a steady solve of a case whose derivatives are
// differenced; consistent without them; and coupled whatever
// the derivatives cost when the run needs it -- a field with dynamics, or an
// adjoint.
BOOST_AUTO_TEST_CASE(field_coupling_auto_takes_what_the_case_and_the_run_allow)
{
    using M = FieldCouplingMode;
    using D = GeometryDerivatives;
    auto spec = [](D d)
    {
        return SystemSpec{.variables = {{"u", "", ""}}, .readsGeometry = true, .geometryDerivatives = d};
    };
    const std::string steady = "SteadyStateTolerance = 1e-6\n";

    BOOST_TEST(load(minimal).FieldCoupling == "auto");

    struct Row
    {
        std::string extra;
        D derivatives;
        bool dynamics;
        M want;
    };
    for (Row const &r : {
             Row{"", D::Analytic, false, M::Coupled},
             Row{"", D::Differenced, false, M::Coupled},
             Row{"", D::None, false, M::Consistent},
             Row{steady, D::Analytic, false, M::Coupled},
             Row{steady, D::Differenced, false, M::Consistent},
             Row{steady, D::None, false, M::Consistent},
             Row{"SteadyStateSolve = true\n", D::Differenced, false, M::Consistent},
             Row{steady + "SteadyStateSolver = \"Newton\"\n", D::Differenced, false, M::Consistent},
             Row{steady + "SteadyStateSolver = \"Newton\"\n", D::Analytic, false, M::Coupled},
             Row{steady + "SteadyStateSolver = \"TimeMarch\"\n", D::Differenced, false, M::Coupled},
             Row{steady + "solveAdjoint = true\n", D::Differenced, false, M::Coupled},
             Row{steady, D::Differenced, true, M::Coupled},
             Row{"FieldCoupling = \"consistent\"\n", D::Analytic, false, M::Consistent},
             Row{"FieldCoupling = \"coupled\"\n" + steady, D::Differenced, false, M::Coupled},
             Row{"FieldCoupling = \"reduced\"\n", D::Analytic, false, M::Reduced},
             Row{"FieldCoupling = \"reduced\"\n" + steady, D::Differenced, false, M::Reduced},
         })
    {
        CapturedOutput quiet;
        const M got = chooseFieldCoupling(load(minimal + r.extra), spec(r.derivatives), r.dynamics);
        BOOST_TEST((got == r.want), "[" << r.extra << "] derivatives " << static_cast<int>(r.derivatives)
                                         << ", dynamics " << r.dynamics);
    }

    // What the run needs and the case cannot supply is refused, naming why.
    auto refusal = [&](std::string const &extra, bool dynamics)
    {
        try
        {
            chooseFieldCoupling(load(minimal + extra), spec(D::None), dynamics);
        }
        catch (std::invalid_argument const &e)
        {
            return std::string(e.what());
        }
        return std::string();
    };
    BOOST_TEST(refusal("", true).find("dynamics") != std::string::npos, refusal("", true));
    BOOST_TEST(refusal("solveAdjoint = true\n", false).find("adjoint") != std::string::npos);
    BOOST_TEST(refusal("FieldCoupling = \"coupled\"\n", false).find("geometryDerivatives = None") !=
               std::string::npos);
    BOOST_TEST(refusal("FieldCoupling = \"reduced\"\n", false).find("geometryDerivatives = None") !=
               std::string::npos);

    // The reduced mode is a field that is a function of the transport state:
    // one with dynamics is refused, by name, whatever the case's derivatives.
    auto reducedRefusal = [&](std::string const &extra, bool dynamics)
    {
        try
        {
            chooseFieldCoupling(load(minimal + "FieldCoupling = \"reduced\"\n" + extra), spec(D::Analytic),
                                dynamics);
        }
        catch (std::invalid_argument const &e)
        {
            return std::string(e.what());
        }
        return std::string();
    };
    BOOST_TEST(reducedRefusal("", true).find("dynamics") != std::string::npos);
    // It has an adjoint, through the transposed response, so asking for one
    // is accepted -- but "auto" with an adjoint still couples the field model,
    // whose adjoint needs no assembled response.
    BOOST_TEST(reducedRefusal("solveAdjoint = true\n", false).empty());
    BOOST_TEST(reducedRefusal(steady + "SteadyStateTest = \"Objective\"\n", false).empty());
    {
        CapturedOutput quiet;
        BOOST_TEST((chooseFieldCoupling(load(minimal + "solveAdjoint = true\n"), spec(D::Analytic), false) ==
                    M::Coupled));
    }
    BOOST_CHECK_THROW(load(minimal + "FieldCoupling = \"couple\"\n"), std::invalid_argument);
}

// A native EquilibriumModel: named on either surface like FieldModel, exclusive
// with it, and never "coupled", all refused at load.
BOOST_AUTO_TEST_CASE(the_equilibrium_model_key_is_exclusive_with_a_field_model)
{
    BOOST_TEST(load(minimal).EquilibriumModel == "");
    BOOST_TEST(load(minimal + "EquilibriumModel = \"SomeModel\"\n").EquilibriumModel == "SomeModel");

    MapConfigSource src;
    src.values = {
        {"Polynomial_degree", 2u}, {"Grid_size", 8}, {"delta_t", 0.1},
        {"Lower_boundary", 0.0},   {"Upper_boundary", 1.0},
        {"OutputFilename", std::string("out")},
        {"EquilibriumModel", std::string("SomeModel")},
    };
    BOOST_TEST(loadSolverConfig(src, ConfigSchema::Reader::Dict).EquilibriumModel == "SomeModel");

    auto refusal = [&](std::string const &extra)
    {
        try
        {
            load(minimal + extra);
        }
        catch (std::invalid_argument const &e)
        {
            return std::string(e.what());
        }
        return std::string();
    };
    const std::string both = refusal("FieldModel = \"A\"\nEquilibriumModel = \"B\"\n");
    BOOST_TEST(both.find("one source of geometry") != std::string::npos, both);
    const std::string coupled = refusal("EquilibriumModel = \"B\"\nFieldCoupling = \"coupled\"\n");
    BOOST_TEST(coupled.find("\"coupled\"") != std::string::npos, coupled);
    BOOST_TEST(coupled.find("has none") != std::string::npos, coupled);
    BOOST_TEST(refusal("EquilibriumModel = \"B\"\nFieldCoupling = \"reduced\"\n").empty());
    BOOST_TEST(refusal("EquilibriumModel = \"B\"\nFieldCoupling = \"consistent\"\n").empty());
}

// FieldCoupling for a native model: the field-model rule with "reduced" for
// "coupled", except that a differenced response sends steady solves to
// "consistent", and an adjoint -- which a native model has only at tier 1 --
// is reduced whatever the derivatives cost.
BOOST_AUTO_TEST_CASE(equilibrium_coupling_auto_takes_what_the_case_the_model_and_the_run_allow)
{
    using M = FieldCouplingMode;
    using D = GeometryDerivatives;
    auto spec = [](D d)
    {
        return SystemSpec{.variables = {{"u", "", ""}}, .readsGeometry = true, .geometryDerivatives = d};
    };
    const std::string steady = "SteadyStateTolerance = 1e-6\n";
    const std::string newton = steady + "SteadyStateSolver = \"Newton\"\n";

    struct Row
    {
        std::string extra;
        D derivatives;
        bool differencedResponse;
        M want;
    };
    for (Row const &r : {
             Row{"", D::Analytic, false, M::Reduced},
             Row{"", D::Differenced, false, M::Reduced},
             Row{"", D::None, false, M::Consistent},
             Row{"", D::Analytic, true, M::Reduced},
             Row{"", D::Differenced, true, M::Reduced},
             Row{steady, D::Analytic, false, M::Reduced},
             Row{newton, D::Analytic, false, M::Reduced},
             Row{steady, D::Differenced, false, M::Consistent},
             Row{newton, D::Differenced, false, M::Consistent},
             Row{steady, D::Analytic, true, M::Consistent},
             Row{newton, D::Analytic, true, M::Consistent},
             Row{"SteadyStateSolve = true\n", D::Differenced, false, M::Consistent},
             Row{steady + "SteadyStateSolver = \"TimeMarch\"\n", D::Differenced, true, M::Reduced},
             Row{steady, D::None, false, M::Consistent},
             Row{steady + "solveAdjoint = true\n", D::Differenced, true, M::Reduced},
             Row{newton + "SteadyStateTest = \"Objective\"\nsolveAdjoint = true\n", D::Analytic, true, M::Reduced},
             Row{"FieldCoupling = \"consistent\"\n", D::Analytic, false, M::Consistent},
             Row{"FieldCoupling = \"reduced\"\n" + steady, D::Differenced, true, M::Reduced},
             Row{"FieldCoupling = \"reduced\"\nsolveAdjoint = true\n", D::Analytic, false, M::Reduced},
         })
    {
        CapturedOutput quiet;
        const M got =
            chooseEquilibriumCoupling(load(minimal + r.extra), spec(r.derivatives), r.differencedResponse);
        BOOST_TEST((got == r.want), "[" << r.extra << "] derivatives " << static_cast<int>(r.derivatives)
                                         << ", differenced response " << r.differencedResponse);
    }

    auto refusal = [&](std::string const &extra, D d)
    {
        try
        {
            CapturedOutput quiet;
            chooseEquilibriumCoupling(load(minimal + extra), spec(d), false);
        }
        catch (std::invalid_argument const &e)
        {
            return std::string(e.what());
        }
        return std::string();
    };
    // Tier 0 has no adjoint; "auto" with one and no derivatives has no tier to
    // go to; "reduced" needs the derivatives.
    const std::string t0 = refusal("FieldCoupling = \"consistent\"\nsolveAdjoint = true\n", D::Analytic);
    BOOST_TEST(t0.find("adjoint") != std::string::npos, t0);
    BOOST_TEST(refusal("solveAdjoint = true\n", D::None).find("geometryDerivatives = None") != std::string::npos);
    BOOST_TEST(refusal("FieldCoupling = \"reduced\"\n", D::None).find("geometryDerivatives = None") !=
               std::string::npos);
    BOOST_TEST(refusal("FieldCoupling = \"coupled\"\n", D::Analytic).find("no unknowns") != std::string::npos);
}

BOOST_AUTO_TEST_CASE(the_field_solve_defaults_are_the_ones_the_solver_starts_with)
{
    // Two defaults that have to agree: the schema's, and SystemSolver's own
    // member initialisers. They are separate declarations, so nothing but a
    // test connects them.
    auto c = load(minimal);
    BOOST_TEST(c.FieldSolve == "iterative");
    BOOST_TEST(c.FieldSolveTolerance == 1e-4);
    BOOST_TEST(c.FieldSolveAdjointTolerance == 1e-8);
    BOOST_TEST(c.FieldSolveMaxSweeps == 20);
    BOOST_TEST(c.FieldSolveMaxAdjointSweeps == 100);

    Grid grid(0.0, 1.0, 4);
    TestDiffusion problem(toml::parse_str("[DiffusionProblem]\nKappa = 1.0\n"));
    SystemSolver sys(grid, 1, &problem);
    BOOST_TEST((sys.getFieldSolveMode() == SystemSolver::FieldSolveMode::Iterative));

    // And the error weights: the schema's default name is the solver's own.
    BOOST_TEST(c.ErrorWeights == "AlgebraicMax");
    BOOST_TEST((sys.getErrorWeightScheme() == SystemSolver::ErrorWeights::AlgebraicMax));
    BOOST_TEST(sys.getFieldSolveTolerance() == 1e-4);
    BOOST_TEST(sys.getFieldSolveAdjointTolerance() == 1e-8);
    BOOST_TEST(sys.getFieldSolveMaxSweeps() == 20);
    BOOST_TEST(sys.getFieldSolveMaxAdjointSweeps() == 100);
}

BOOST_AUTO_TEST_CASE(apply_solver_config_carries_the_field_solve_settings_through)
{
    // The one thing a SolverConfig comparison cannot check. applySolverConfig is
    // where a configuration reaches the solver, so a set* call dropped from it
    // un-configures *both* surfaces at once and
    // both_sources_produce_the_same_solver_config would go on passing --
    // it compares SolverConfigs, not solvers.
    Grid grid(0.0, 1.0, 4);
    TestDiffusion problem(toml::parse_str("[DiffusionProblem]\nKappa = 1.0\n"));
    SystemSolver sys(grid, 1, &problem);

    applySolverConfig(load(minimal + "FieldSolve = \"exact\"\nFieldSolveTolerance = 1e-11\n"
                                     "FieldSolveMaxSweeps = 3\n"
                                     "FieldSolveMaxAdjointSweeps = 9\n"
                                     "FieldSolveAdjointTolerance = 1e-12\n"),
                      sys);

    BOOST_TEST((sys.getFieldSolveMode() == SystemSolver::FieldSolveMode::Exact));
    BOOST_TEST(sys.getFieldSolveTolerance() == 1e-11);
    BOOST_TEST(sys.getFieldSolveMaxSweeps() == 3);
    BOOST_TEST(sys.getFieldSolveMaxAdjointSweeps() == 9);
    BOOST_TEST(sys.getFieldSolveAdjointTolerance() == 1e-12);

    applySolverConfig(load(minimal + "FieldSolve = \"krylov\"\n"), sys);
    BOOST_TEST((sys.getFieldSolveMode() == SystemSolver::FieldSolveMode::Krylov));
    BOOST_CHECK_THROW(applySolverConfig(load(minimal + "FieldSolve = \"gmres\"\n"), sys), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(write_adjoints_reaches_the_solver_and_needs_solve_adjoint)
{
    // The adjoint states WriteAdjoints writes are the ones the end-of-run adjoint
    // solve leaves, so without solveAdjoint there is nothing to write -- refused
    // rather than writing an empty group.
    Grid grid(0.0, 1.0, 4);
    TestDiffusion problem(toml::parse_str("[DiffusionProblem]\nKappa = 1.0\n"));
    SystemSolver sys(grid, 1, &problem);
    BOOST_TEST(!load(minimal).WriteAdjoints);
    BOOST_TEST(!sys.getWriteAdjoints());

    applySolverConfig(load(minimal + "solveAdjoint = true\nWriteAdjoints = true\n"), sys);
    BOOST_TEST(sys.getWriteAdjoints());

    SystemSolver other(grid, 1, &problem);
    BOOST_CHECK_THROW(applySolverConfig(load(minimal + "WriteAdjoints = true\n"), other),
                      std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(estimate_discretisation_error_reaches_the_solver_and_what_it_needs)
{
    // It is made alongside the objective estimate at the end of a steady solve,
    // for the adjoint problem solveAdjoint attaches, so each of those missing is
    // refused rather than silently estimating nothing.
    Grid grid(0.0, 1.0, 4);
    TestDiffusion problem(toml::parse_str("[DiffusionProblem]\nKappa = 1.0\n"));
    SystemSolver sys(grid, 1, &problem);
    BOOST_TEST(!load(minimal).EstimateDiscretisationError);
    BOOST_TEST(!sys.getEstimateDiscretisationError());

    applySolverConfig(load(minimal + "solveAdjoint = true\nEstimateDiscretisationError = true\n"),
                      sys);
    BOOST_TEST(sys.getEstimateDiscretisationError());

    for (std::string const &extra :
         {std::string("EstimateDiscretisationError = true\n"),
          std::string("solveAdjoint = true\nEstimateDiscretisationError = true\n"
                      "EstimateObjectiveOnFinish = false\n"),
          std::string("solveAdjoint = true\nEstimateDiscretisationError = true\n"
                      "SteadyStateSolver = \"TimeMarch\"\n")})
    {
        SystemSolver other(grid, 1, &problem);
        BOOST_CHECK_THROW(applySolverConfig(load(minimal + extra), other), std::invalid_argument);
    }
}

BOOST_AUTO_TEST_CASE(every_error_weight_scheme_reaches_the_solver_by_name)
{
    using W = SystemSolver::ErrorWeights;
    Grid grid(0.0, 1.0, 4);
    TestDiffusion problem(toml::parse_str("[DiffusionProblem]\nKappa = 1.0\n"));
    for (auto [name, scheme] : {std::pair<char const *, W>{"Pointwise", W::Pointwise},
                                {"AlgebraicMax", W::AlgebraicMax},
                                {"AllMax", W::AllMax},
                                {"Derivative", W::Derivative},
                                {"DerivativeLocal", W::DerivativeLocal},
                                {"Hybrid", W::Hybrid},
                                {"HybridLocal", W::HybridLocal}})
    {
        SystemSolver sys(grid, 1, &problem);
        applySolverConfig(load(minimal + "ErrorWeights = \"" + name + "\"\n"), sys);
        BOOST_TEST((sys.getErrorWeightScheme() == scheme), name);
    }
    SystemSolver other(grid, 1, &problem);
    BOOST_CHECK_THROW(applySolverConfig(load(minimal + "ErrorWeights = \"Pointwize\"\n"), other),
                      std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(the_objective_tolerances_reach_the_solver_from_either_source)
{
    // One value for every objective or one each, on both readers, and the
    // budget as its [discretisation, algebraic] pair.
    Grid grid(0.0, 1.0, 4);
    TestDiffusion problem(toml::parse_str("[DiffusionProblem]\nKappa = 1.0\n"));
    SystemSolver sys(grid, 1, &problem);
    applySolverConfig(load(minimal + "solveAdjoint = true\nSteadyStateTest = \"Objective\"\n"
                                     "ObjectiveTolerance = [1e-2, 1e-4]\n"
                                     "ObjectiveAbsoluteTolerance = 1e-9\n"
                                     "ObjectiveBudget = [0.25, 0.75]\n"),
                      sys);
    BOOST_TEST((sys.getSteadyTest() == SystemSolver::SteadyTest::Objective));
    BOOST_TEST(sys.getObjectiveTolerance() == (std::vector<double>{1e-2, 1e-4}),
               boost::test_tools::per_element());
    BOOST_TEST(sys.getObjectiveAbsoluteTolerance() == (std::vector<double>{1e-9}),
               boost::test_tools::per_element());
    BOOST_TEST(sys.getObjectiveBudget().first == 0.25);
    BOOST_TEST(sys.getObjectiveBudget().second == 0.75);

    MapConfigSource map_src;
    map_src.values = {
        {"PolynomialDegree", 2u}, {"GridSize", 8}, {"delta_t", 0.1},
        {"LowerBoundary", 0.0}, {"UpperBoundary", 1.0},
        {"OutputFilename", std::string("objective")},
        {"solveAdjoint", true}, {"SteadyStateTest", std::string("Objective")},
        {"ObjectiveTolerance", std::vector<double>{1e-2, 1e-4}},
        {"ObjectiveAbsoluteTolerance", std::vector<double>{1e-9}},
        {"ObjectiveBudget", std::vector<double>{0.25, 0.75}},
    };
    const auto fromMap = loadSolverConfig(map_src, ConfigSchema::Reader::Dict);
    BOOST_TEST(fromMap.ObjectiveTolerance == (std::vector<double>{1e-2, 1e-4}),
               boost::test_tools::per_element());
    BOOST_TEST(fromMap.ObjectiveAbsoluteTolerance == (std::vector<double>{1e-9}),
               boost::test_tools::per_element());
    BOOST_TEST(fromMap.ObjectiveBudget == (std::vector<double>{0.25, 0.75}),
               boost::test_tools::per_element());

    // The defaults: 1e-3 relative, no floor, half and half.
    SystemSolver other(grid, 1, &problem);
    applySolverConfig(load(minimal), other);
    BOOST_TEST(other.getObjectiveTolerance() == (std::vector<double>{1e-3}),
               boost::test_tools::per_element());
    BOOST_TEST(other.getObjectiveAbsoluteTolerance() == (std::vector<double>{0.0}),
               boost::test_tools::per_element());
    BOOST_TEST(other.getObjectiveBudget().second == 0.5);
}

BOOST_AUTO_TEST_CASE(the_objective_test_refuses_what_cannot_work)
{
    Grid grid(0.0, 1.0, 4);
    TestDiffusion problem(toml::parse_str("[DiffusionProblem]\nKappa = 1.0\n"));
    auto refused = [&](std::string const &body, std::string const &needle)
    {
        SystemSolver sys(grid, 1, &problem);
        try
        {
            applySolverConfig(load(minimal + body), sys);
        }
        catch (std::invalid_argument const &e)
        {
            BOOST_TEST_MESSAGE(e.what());
            return std::string(e.what()).find(needle) != std::string::npos;
        }
        return false;
    };

    // No objective to stop on.
    BOOST_TEST(refused("SteadyStateTest = \"Objective\"\n", "solveAdjoint"));
    // Tolerances that nothing reads.
    BOOST_TEST(refused("ObjectiveTolerance = 1e-2\n", "ObjectiveTolerance"));
    BOOST_TEST(refused("solveAdjoint = true\nObjectiveAbsoluteTolerance = 1e-6\n",
                       "ObjectiveAbsoluteTolerance"));
    BOOST_TEST(refused("SteadyStateTest = \"Residual\"\nObjectiveBudget = [0.5, 0.5]\n",
                       "ObjectiveBudget"));
    // A time march stops on dy/dt.
    BOOST_TEST(refused("solveAdjoint = true\nSteadyStateTest = \"Objective\"\n"
                       "SteadyStateSolver = \"TimeMarch\"\n",
                       "time march"));
    // A budget that is not two shares of one.
    const std::string objective = "solveAdjoint = true\nSteadyStateTest = \"Objective\"\n";
    BOOST_TEST(refused(objective + "ObjectiveBudget = [1.0]\n", "ObjectiveBudget"));
    BOOST_TEST(refused(objective + "ObjectiveBudget = [0.5, 0.6]\n", "ObjectiveBudget"));
    BOOST_TEST(refused(objective + "ObjectiveBudget = [-0.5, 1.5]\n", "ObjectiveBudget"));
    // Negative tolerances, and two lists of different lengths.
    BOOST_TEST(refused(objective + "ObjectiveTolerance = -1e-3\n", "ObjectiveTolerance"));
    BOOST_TEST(refused(objective + "ObjectiveTolerance = [1e-3, 1e-3]\n"
                                   "ObjectiveAbsoluteTolerance = [0.0, 0.0, 0.0]\n",
                       "agree"));
}

BOOST_AUTO_TEST_CASE(the_flux_balance_keys_are_read_and_refused_where_they_mean_nothing)
{
    const std::string steady = "SteadyStateSolve = true\n";
    const std::string test = steady + "SteadyStateTest = \"FluxBalance\"\n";
    const SolverConfig c = load(minimal + test + "FluxBalanceTolerance = [0.02]\nFluxBalanceFloor = 0.2\n");
    BOOST_TEST(c.FluxBalanceTolerance == (std::vector<double>{0.02}), boost::test_tools::per_element());
    BOOST_TEST(c.FluxBalanceFloor == 0.2);
    BOOST_TEST(!c.MeasureFluxBalance);
    BOOST_TEST(load(minimal + steady + "MeasureFluxBalance = true\nFluxBalanceFloor = 0.2\n").MeasureFluxBalance);

    auto refused = [&](std::string const &extra, std::string const &needle)
    {
        try
        {
            load(minimal + extra);
        }
        catch (std::invalid_argument const &e)
        {
            return std::string(e.what()).find(needle) != std::string::npos;
        }
        return false;
    };
    const std::string on = test + "FluxBalanceTolerance = 0.02\n";
    BOOST_TEST(refused(test, "FluxBalanceTolerance"));
    BOOST_TEST(refused(steady + "FluxBalanceTolerance = 0.02\n", "only the FluxBalance test"));
    BOOST_TEST(refused(steady + "FluxBalanceFloor = 0.2\n", "FluxBalanceFloor"));
    BOOST_TEST(refused(on + "SteadyStateSolver = \"TimeMarch\"\n", "steady solve's"));
    BOOST_TEST(refused(steady + "MeasureFluxBalance = true\nSteadyStateSolver = \"TimeMarch\"\n",
                       "steady solve's"));
    BOOST_TEST(refused(on + "DegreeAdaptation = true\n", "cannot be combined"));
    BOOST_TEST(refused(on + "DegreeLadder = [1]\nGridLadder = [2]\n", "cannot be combined"));
    BOOST_TEST(refused(on + "FieldModel = \"Anything\"\n", "FieldModel"));
}

BOOST_AUTO_TEST_CASE(the_objective_adaptation_target_takes_what_it_needs_and_refuses_the_rest)
{
    const std::string steady = "SteadyStateSolve = true\n";
    const std::string target = steady + "DegreeAdaptation = true\nsolveAdjoint = true\n"
                                        "AdaptationTarget = \"Objective\"\n";

    // The default is the solution target, and it reads nothing new.
    const SolverConfig plain = load(minimal + steady + "DegreeAdaptation = true\n");
    BOOST_TEST(plain.AdaptationTarget == "Solution");
    BOOST_TEST(!plain.EstimateDiscretisationError);
    BOOST_TEST(plain.SteadyStateTest == "NewtonStep");

    // The objective target turns the estimate on and makes the Objective steady
    // test the default; a test that is named is kept, and the objective
    // tolerances are read whichever it is.
    const SolverConfig c = load(minimal + target + "ObjectiveTolerance = 1e-4\n");
    BOOST_TEST(c.AdaptationTarget == "Objective");
    BOOST_TEST(c.EstimateDiscretisationError);
    BOOST_TEST(c.SteadyStateTest == "Objective");
    BOOST_TEST(c.ObjectiveTolerance == (std::vector<double>{1e-4}), boost::test_tools::per_element());
    const SolverConfig named =
        load(minimal + target + "SteadyStateTest = \"NewtonStep\"\nObjectiveBudget = [0.8, 0.2]\n");
    BOOST_TEST(named.SteadyStateTest == "NewtonStep");
    BOOST_TEST(named.ObjectiveBudget == (std::vector<double>{0.8, 0.2}), boost::test_tools::per_element());

    // And through the other reader, as Runner.configure gives it.
    MapConfigSource map_src;
    map_src.values = {
        {"PolynomialDegree", 2u}, {"GridSize", 8}, {"delta_t", 0.1},
        {"LowerBoundary", 0.0}, {"UpperBoundary", 1.0},
        {"OutputFilename", std::string("objective")},
        {"DegreeAdaptation", true}, {"solveAdjoint", true},
        {"AdaptationTarget", std::string("Objective")},
        {"ObjectiveTolerance", std::vector<double>{1e-4}},
    };
    const auto fromMap = loadSolverConfig(map_src, ConfigSchema::Reader::Dict);
    BOOST_TEST(fromMap.AdaptationTarget == "Objective");
    BOOST_TEST(fromMap.EstimateDiscretisationError);
    BOOST_TEST(fromMap.SteadyStateTest == "Objective");

    auto refused = [&](std::string const &body, std::string const &needle)
    {
        try
        {
            load(minimal + body);
        }
        catch (std::invalid_argument const &e)
        {
            BOOST_TEST_MESSAGE(e.what());
            return std::string(e.what()).find(needle) != std::string::npos;
        }
        return false;
    };
    // Read by the drivers only.
    BOOST_TEST(refused(steady + "AdaptationTarget = \"Objective\"\n", "neither DegreeAdaptation"));
    BOOST_TEST(refused(steady + "AdaptationTarget = \"Solution\"\n", "neither DegreeAdaptation"));
    BOOST_TEST(refused(steady + "DegreeAdaptation = true\nAdaptationTarget = \"Output\"\n",
                       "\"Solution\" or \"Objective\""));
    // The objectives are the adjoint problem's, measured at the end of each solve.
    BOOST_TEST(refused(steady + "DegreeAdaptation = true\nAdaptationTarget = \"Objective\"\n",
                       "solveAdjoint"));
    BOOST_TEST(refused(target + "EstimateObjectiveOnFinish = false\n", "EstimateObjectiveOnFinish"));
    BOOST_TEST(refused(target + "EstimateDiscretisationError = false\n",
                       "EstimateDiscretisationError = false"));
    // The solution target's tolerance, which would change nothing. The decay
    // keys are read by both targets' mesh decision.
    BOOST_TEST(refused(target + "DegreeTolerance = 1e-6\n", "DegreeTolerance"));
    BOOST_CHECK_NO_THROW(load(minimal + target + "MeshAdaptationThreshold = 3.0\n"));
    // A budget with no discretisation share leaves nothing to adapt to.
    BOOST_TEST(refused(target + "ObjectiveBudget = [0.0, 1.0]\n", "discretisation share"));
    BOOST_TEST(refused(target + "ObjectiveBudget = [1.0]\n", "ObjectiveBudget"));
    // And without the objective target the objective tolerances are still refused
    // under a test that does not read them.
    BOOST_TEST(refused(steady + "DegreeAdaptation = true\nObjectiveTolerance = 1e-4\n",
                       "ObjectiveTolerance"));
}

BOOST_AUTO_TEST_CASE(an_unrecognised_field_solve_is_rejected_rather_than_defaulted)
{
    // As for SteadyStateSolver: a typo would otherwise silently pick a
    // different algorithm.
    Grid grid(0.0, 1.0, 4);
    TestDiffusion problem(toml::parse_str("[DiffusionProblem]\nKappa = 1.0\n"));
    SystemSolver sys(grid, 1, &problem);

    try
    {
        applySolverConfig(load(minimal + "FieldSolve = \"schur\"\n"), sys);
        BOOST_FAIL("expected a throw");
    }
    catch (std::invalid_argument const &e)
    {
        std::string msg = e.what();
        BOOST_TEST(msg.find("FieldSolve") != std::string::npos);
        BOOST_TEST(msg.find("schur") != std::string::npos);
    }
}

BOOST_AUTO_TEST_CASE(apply_solver_config_carries_the_tau_scaling_through)
{
    Grid grid(0.0, 1.0, 4);
    TestDiffusion problem(toml::parse_str("[DiffusionProblem]\nKappa = 1.0\n"));
    SystemSolver sys(grid, 1, &problem);

    applySolverConfig(load(minimal), sys);
    BOOST_TEST((sys.getTauScaling() == SystemSolver::TauScaling::Constant));

    applySolverConfig(load(minimal + "tauScaling = \"Diffusive\"\ntauFloor = 0.02\n"), sys);
    BOOST_TEST((sys.getTauScaling() == SystemSolver::TauScaling::Diffusive));
    BOOST_TEST((sys.getTauUpdate() == SystemSolver::TauUpdate::Residual));
    BOOST_TEST((sys.getTauKappa() == SystemSolver::TauKappa::Nodal));
    BOOST_TEST(sys.tauFloorFraction == 0.02);

    applySolverConfig(load(minimal + "tauScaling = \"Diffusive\"\nTauKappa = \"Face\"\n"), sys);
    BOOST_TEST((sys.getTauKappa() == SystemSolver::TauKappa::Face));

    applySolverConfig(load(minimal + "tauScaling = \"Diffusive\"\ntauUpdate = \"ContinuationStep\"\n"), sys);
    BOOST_TEST((sys.getTauUpdate() == SystemSolver::TauUpdate::ContinuationStep));

    applySolverConfig(load(minimal + "tauScaling = \"Diffusive\"\ntauUpdate = \"JacobianBuild\"\n"), sys);
    BOOST_TEST((sys.getTauUpdate() == SystemSolver::TauUpdate::JacobianBuild));
}

BOOST_AUTO_TEST_CASE(bad_tau_scaling_configurations_are_refused_by_name)
{
    // An unknown scaling for the reason FieldSolve's is refused; a non-positive
    // floor because a face with kappa = 0 would leave its trace undetermined;
    // and Diffusive with the adjoint because the adjoint cannot carry d tau / dy
    // and the gradient would be wrong with nothing to say so.
    Grid grid(0.0, 1.0, 4);
    TestDiffusion problem(toml::parse_str("[DiffusionProblem]\nKappa = 1.0\n"));
    SystemSolver sys(grid, 1, &problem);

    const std::vector<std::pair<std::string, std::string>> cases{
        {"tauScaling = \"Local\"\n", "Local"},
        {"tauScaling = \"Diffusive\"\ntauFloor = 0.0\n", "tauFloor"},
        {"tauScaling = \"Diffusive\"\ntau = -1.0\n", "tau > 0"},
        {"tauScaling = \"Diffusive\"\nsolveAdjoint = true\n", "solveAdjoint"},
        {"tauScaling = \"Diffusive\"\ntauUpdate = \"Newton\"\n", "tauUpdate"},
        {"tauUpdate = \"ContinuationStep\"\n", "Diffusive"},
        {"tauScaling = \"Diffusive\"\nTauKappa = \"Trace\"\n", "TauKappa"},
        {"TauKappa = \"Face\"\n", "Diffusive"},
    };
    for (auto const &[extra, needle] : cases)
    {
        try
        {
            applySolverConfig(load(minimal + extra), sys);
            BOOST_ERROR("expected a throw for: " << extra);
        }
        catch (std::invalid_argument const &e)
        {
            BOOST_TEST(std::string(e.what()).find(needle) != std::string::npos,
                       "message for `" << extra << "` does not name " << needle << ": " << e.what());
        }
    }
}

BOOST_AUTO_TEST_CASE(boundaries_are_required_unless_grid_points_is_given)
{
    const std::string noBounds =
        "PolynomialDegree = 2\nGrid_size = 8\ndelta_t = 0.1\nt_final = 1.0\n"
        "TransportSystem = \"X\"\n";

    BOOST_CHECK_THROW(load(noBounds), std::invalid_argument);

    auto c = load(noBounds + "GridPoints = [0.0, 0.5, 1.0]\n");
    BOOST_TEST(c.GridPoints.size() == 3u);
}

BOOST_AUTO_TEST_CASE(presence_is_recorded_for_the_three_keys_that_need_it)
{
    // These three are armed by being present, not by their value.
    auto without = load(minimal);
    BOOST_TEST(!without.SteadyStateTolerance.has_value());

    auto with = load(minimal + "SteadyStateTolerance = 1e-4\n");
    BOOST_REQUIRE(with.SteadyStateTolerance.has_value());
    BOOST_TEST(*with.SteadyStateTolerance == 1e-4);

    BOOST_REQUIRE(load(minimal).t_final.has_value());
    BOOST_TEST(*load(minimal).t_final == 1.0);
}

BOOST_AUTO_TEST_CASE(output_filename_falls_back_to_the_config_stem)
{
    auto v = toml::parse_str(minimal);
    TomlConfigSource src(v, "/some/where/myrun.conf");
    auto c = loadSolverConfig(src, ConfigSchema::Reader::Toml);
    BOOST_TEST(c.OutputFilename == "myrun");
}

BOOST_AUTO_TEST_CASE(an_explicit_output_filename_wins_over_the_stem)
{
    // On the TOML side this key used to be read by nothing at all.
    auto v = toml::parse_str(minimal + "OutputFilename = \"chosen\"\n");
    TomlConfigSource src(v, "/some/where/myrun.conf");
    auto c = loadSolverConfig(src, ConfigSchema::Reader::Toml);
    BOOST_TEST(c.OutputFilename == "chosen");
}

// The test this whole change exists for.
//
// Two sources carrying the same configuration must produce the same
// SolverConfig, field for field. Every drift that prompted this work -- two
// names for the initial time, two defaults for Absolute_tolerance, four keys on
// one side only -- would have failed here.
//
// MapConfigSource stands in for the dict: DictConfigSource needs pybind11 and
// cannot link into these tests, and what matters is not pybind's casting but
// the shared machinery above it. python/Tests/test_run_config.py covers the
// real dict.
BOOST_AUTO_TEST_CASE(both_sources_produce_the_same_solver_config)
{
    const std::string body = minimal +
        "tau = 2.5\n"
        "RelativeTolerance = 1e-6\n"
        "AbsoluteTolerance = [1e-7, 1e-8]\n"
        "t_initial = 0.25\n"
        "OutputPoints = 51\n"
        "Superconvergent = true\n"
        "AggressiveTimesteps = true\n"
        "SuppressAlgebraicError = true\n"
        "ForceConsistentIC = true\n"
        "SteadyStateSolver = \"Newton\"\n"
        "PseudoTransientInitialStep = 0.25\n"
        "PseudoTransientMaxStep = 1e6\n"
        "PseudoTransientSERRate = 0.5\n"
        "PseudoTransientSERFloor = 1.5\n"
        "NewtonMaxIterations = 7\n"
        "NewtonJacobianReuse = 3\n"
        "NewtonStepTolerance = 1e-9\n"
        "NewtonScaling = \"ErrorWeights\"\n"
        "SteadyStateDiagnostics = true\n"
        "SteadyStateStepDiagnostics = true\n"
        "zeroFlux = true\n"
        "WriteOutput = false\n"
        "SteadyStateTolerance = 1e-5\n"
        "FieldSolve = \"exact\"\n"
        "FieldSolveTolerance = 1e-10\n"
        "FieldSolveMaxSweeps = 7\n"
        "FieldSolveMaxAdjointSweeps = 31\n"
        "FieldSolveAdjointTolerance = 1e-9\n"
        "OutputFilename = \"shared\"\n";

    auto v = toml::parse_str(body);
    TomlConfigSource toml_src(v, "/tmp/ignored.conf");
    auto fromToml = loadSolverConfig(toml_src, ConfigSchema::Reader::Toml);

    // Each entry must hold exactly the alternative the schema declares --
    // MapConfigSource returns the variant as stored rather than converting, so
    // `8` and `8u` are not interchangeable here.
    MapConfigSource map_src;
    map_src.values = {
        {"PolynomialDegree", 2u}, {"GridSize", 8}, {"delta_t", 0.1},
        {"t_final", 1.0}, {"LowerBoundary", 0.0}, {"UpperBoundary", 1.0},
        {"tau", 2.5}, {"RelativeTolerance", 1e-6},
        {"AbsoluteTolerance", std::vector<double>{1e-7, 1e-8}},
        {"t_initial", 0.25}, {"OutputPoints", 51},
        {"Superconvergent", true}, {"AggressiveTimesteps", true},
        {"SuppressAlgebraicError", true}, {"ForceConsistentIC", true},
        {"SteadyStateSolver", std::string("Newton")},
        {"PseudoTransientInitialStep", 0.25}, {"PseudoTransientMaxStep", 1e6},
        {"PseudoTransientSERRate", 0.5}, {"PseudoTransientSERFloor", 1.5},
        {"NewtonMaxIterations", 7u},
        {"NewtonJacobianReuse", 3u},
        {"NewtonStepTolerance", 1e-9},
        {"NewtonScaling", std::string("ErrorWeights")},
        {"SteadyStateDiagnostics", true},
        {"SteadyStateStepDiagnostics", true},
        {"zeroFlux", true}, {"WriteOutput", false},
        {"SteadyStateTolerance", 1e-5}, {"OutputFilename", std::string("shared")},
        {"FieldSolve", std::string("exact")}, {"FieldSolveTolerance", 1e-10},
        {"FieldSolveMaxSweeps", 7}, {"FieldSolveMaxAdjointSweeps", 31},
        {"FieldSolveAdjointTolerance", 1e-9},
    };
    auto fromMap = loadSolverConfig(map_src, ConfigSchema::Reader::Dict);

    BOOST_TEST(fromToml.PolynomialDegree == fromMap.PolynomialDegree);
    BOOST_TEST(fromToml.GridSize == fromMap.GridSize);
    BOOST_TEST(fromToml.delta_t == fromMap.delta_t);
    BOOST_TEST(fromToml.tau == fromMap.tau);
    BOOST_TEST(fromToml.t_initial == fromMap.t_initial);
    BOOST_TEST(fromToml.RelativeTolerance == fromMap.RelativeTolerance);
    BOOST_TEST(fromToml.AbsoluteTolerance == fromMap.AbsoluteTolerance,
               boost::test_tools::per_element());
    BOOST_TEST(fromToml.OutputPoints == fromMap.OutputPoints);
    BOOST_TEST(fromToml.OutputFilename == fromMap.OutputFilename);
    // Wrapped: std::optional has no operator<< for Boost.Test to print.
    const bool superconvergentAgrees =
        fromToml.Superconvergent == fromMap.Superconvergent;
    BOOST_TEST(superconvergentAgrees);
    BOOST_TEST(fromToml.AggressiveTimesteps == fromMap.AggressiveTimesteps);
    const bool suppressAgrees = fromToml.SuppressAlgebraicError == fromMap.SuppressAlgebraicError &&
                                fromToml.SuppressAlgebraicError == std::optional<bool>(true);
    BOOST_TEST(suppressAgrees);
    BOOST_TEST(fromToml.ForceConsistentIC == fromMap.ForceConsistentIC);
    BOOST_TEST(fromToml.SteadyStateSolver == fromMap.SteadyStateSolver);
    BOOST_TEST(fromToml.PseudoTransientInitialStep == fromMap.PseudoTransientInitialStep);
    BOOST_TEST(fromToml.PseudoTransientMaxStep == fromMap.PseudoTransientMaxStep);
    BOOST_TEST(fromToml.PseudoTransientSERRate == fromMap.PseudoTransientSERRate);
    BOOST_TEST(fromToml.PseudoTransientSERFloor == fromMap.PseudoTransientSERFloor);
    BOOST_TEST(fromToml.NewtonMaxIterations == fromMap.NewtonMaxIterations);
    BOOST_TEST(fromToml.NewtonJacobianReuse == fromMap.NewtonJacobianReuse);
    BOOST_TEST(fromToml.NewtonStepTolerance == fromMap.NewtonStepTolerance);
    BOOST_TEST(fromToml.NewtonScaling == fromMap.NewtonScaling);
    BOOST_TEST(fromToml.SteadyStateDiagnostics == fromMap.SteadyStateDiagnostics);
    BOOST_TEST(fromToml.SteadyStateStepDiagnostics == fromMap.SteadyStateStepDiagnostics);
    BOOST_TEST(fromToml.zeroFlux == fromMap.zeroFlux);
    BOOST_TEST(fromToml.WriteOutput == fromMap.WriteOutput);
    BOOST_TEST(fromToml.MinStepSize == fromMap.MinStepSize);
    BOOST_TEST(fromToml.initialTimestep == fromMap.initialTimestep);
    BOOST_TEST(fromToml.WriteDatFile == fromMap.WriteDatFile);
    BOOST_TEST(fromToml.WriteDebugDatFiles == fromMap.WriteDebugDatFiles);
    BOOST_TEST(fromToml.LowerBoundary == fromMap.LowerBoundary);
    BOOST_TEST(fromToml.UpperBoundary == fromMap.UpperBoundary);
    BOOST_TEST(fromToml.restart == fromMap.restart);
    BOOST_TEST(fromToml.solveAdjoint == fromMap.solveAdjoint);
    BOOST_TEST(fromToml.FieldSolve == fromMap.FieldSolve);
    BOOST_TEST(fromToml.FieldSolveTolerance == fromMap.FieldSolveTolerance);
    BOOST_TEST(fromToml.FieldSolveMaxSweeps == fromMap.FieldSolveMaxSweeps);
    BOOST_TEST(fromToml.FieldSolveMaxAdjointSweeps == fromMap.FieldSolveMaxAdjointSweeps);
    BOOST_TEST(fromToml.FieldSolveAdjointTolerance == fromMap.FieldSolveAdjointTolerance);
    BOOST_TEST(fromToml.FieldSolveAdjointTolerance == 1e-9);
    BOOST_TEST(fromToml.FieldModel == fromMap.FieldModel);
    BOOST_REQUIRE(fromToml.SteadyStateTolerance.has_value());
    BOOST_REQUIRE(fromMap.SteadyStateTolerance.has_value());
    BOOST_TEST(*fromToml.SteadyStateTolerance == *fromMap.SteadyStateTolerance);
    BOOST_REQUIRE(fromToml.t_final.has_value());
    BOOST_REQUIRE(fromMap.t_final.has_value());
    BOOST_TEST(*fromToml.t_final == *fromMap.t_final);
}

namespace
{
// A minimal config with the mesh spelled out, since `minimal` already names a
// Grid_size and toml refuses a duplicate key.
std::string meshed(std::string const &mesh, bool restart = true)
{
    return std::string("Polynomial_degree = 2\n")
           + "delta_t = 0.1\n"
             "t_final = 1.0\n"
             "TransportSystem = \"LinearDiffusion\"\n"
           + (restart ? "restart = true\n" : "")
           + mesh;
}

} // namespace

// --- the mesh a restarted run is solved on --------------------------------
//
// restartRunGrid is to Grid_size what restartRunOrder is to Polynomial_degree:
// what the configuration says about the discretisation wins over the file, and
// what it does not say is the file's.
//
// Why it matters beyond tidiness: a ladder written as "solve coarse, restart
// finer, solve again" silently re-solved the coarse problem at every rung and
// reported it converged, which is indistinguishable from success -- resuming a
// converged state at its own resolution costs one residual evaluation and exits
// at the already-converged test, exactly as a genuine rung would look.

BOOST_AUTO_TEST_CASE(a_restart_onto_the_same_mesh_keeps_it)
{
    // The no-regression half, and the reason the comparison is on the Grid
    // rather than on Grid_size: an equal mesh has to come back equal so that
    // setInitialConditions takes the copy path and every existing restart is
    // bit for bit what it was.
    auto c = load(meshed("Grid_size = 8\nLower_boundary = 0.0\nUpper_boundary = 1.0\n"));
    Grid fileGrid(0.0, 1.0, 8);

    auto run = restartRunGrid(c, fileGrid);
    BOOST_TEST((*run == fileGrid));
    BOOST_TEST(run->getNCells() == 8);
}

BOOST_AUTO_TEST_CASE(a_restart_with_no_cell_count_keeps_the_file_mesh_whatever_its_spacing)
{
    // The only way to resume on a mesh no configuration rule produces -- one
    // MeshAdaptation graded, or GridPoints the restart config does not repeat.
    // It used to throw "Strictly positive number of cells", from building the
    // configured mesh out of a GridSize nothing required a restart to give.
    auto c = load(meshed(""));
    BOOST_TEST(!c.CellsGiven);
    const Grid fileGrid(std::vector<Grid::Position>{0.0, 0.16, 0.48, 0.8, 0.94, 0.98, 1.0});

    auto run = restartRunGrid(c, fileGrid);
    BOOST_TEST((*run == fileGrid));
}

BOOST_AUTO_TEST_CASE(a_restart_with_a_cell_count_takes_the_ends_it_does_not_give_from_the_file)
{
    // "Grid_size = 4" on a restart over [-1, 1] means that domain at 4 cells; the
    // schema defaults of [0, 1] would move the run onto a domain nobody asked for.
    CapturedOutput quiet;
    const Grid fileGrid(-1.0, 1.0, 8);

    auto both = restartRunGrid(load(meshed("Grid_size = 4\n")), fileGrid);
    BOOST_TEST(both->getNCells() == 4u);
    BOOST_TEST(both->lowerBoundary() == -1.0);
    BOOST_TEST(both->upperBoundary() == 1.0);

    auto lower = restartRunGrid(load(meshed("Grid_size = 4\nLower_boundary = 0.0\n")), fileGrid);
    BOOST_TEST(lower->lowerBoundary() == 0.0);
    BOOST_TEST(lower->upperBoundary() == 1.0);

    // ...and the same count over the same domain is the file's mesh, copy path.
    auto same = restartRunGrid(load(meshed("Grid_size = 8\n")), fileGrid);
    BOOST_TEST((*same == fileGrid));
}

BOOST_AUTO_TEST_CASE(a_restart_refuses_shaping_a_mesh_it_does_not_count)
{
    // Without a cell count the file's mesh is kept, so these would be ignored --
    // and "remesh" and "keep" are different answers, so the config is asked to say.
    BOOST_CHECK_THROW(load(meshed("Lower_boundary = 0.0\n")), std::invalid_argument);
    BOOST_CHECK_THROW(load(meshed("Upper_boundary = 1.0\n")), std::invalid_argument);
    BOOST_CHECK_THROW(load(meshed("GradedGridBoundary = true\n")), std::invalid_argument);
    BOOST_CHECK_NO_THROW(load(meshed("Grid_size = 8\nLower_boundary = 0.0\n")));
    BOOST_CHECK_NO_THROW(load(meshed("Grid_points = [0.0, 0.5, 1.0]\n")));

    // Not a restart, nothing to keep: the ordinary requiredness rules apply.
    BOOST_CHECK_NO_THROW(load(meshed("Grid_size = 8\nLower_boundary = 0.0\nUpper_boundary = 1.0\n",
                                     false)));
}

BOOST_AUTO_TEST_CASE(a_restart_onto_a_different_mesh_honours_the_configuration)
{
    auto c = load(meshed("Grid_size = 20\nLower_boundary = 0.0\nUpper_boundary = 1.0\n"));
    Grid fileGrid(0.0, 1.0, 5);

    CapturedOutput quiet;
    auto run = restartRunGrid(c, fileGrid);
    BOOST_TEST(run->getNCells() == 20);
    BOOST_TEST(!(*run == fileGrid));
    BOOST_TEST(run->lowerBoundary() == 0.0);
    BOOST_TEST(run->upperBoundary() == 1.0);
}

BOOST_AUTO_TEST_CASE(a_restart_onto_a_coarser_mesh_is_allowed_and_is_the_lossy_direction)
{
    // Refining puts the stored element polynomials inside the new space;
    // coarsening is a genuine approximation. Both are permitted -- a ladder may
    // want either -- and the warning is what distinguishes them, so the test
    // pins only that coarsening is not refused.
    auto c = load(meshed("Grid_size = 4\nLower_boundary = 0.0\nUpper_boundary = 1.0\n"));
    Grid fileGrid(0.0, 1.0, 16);

    CapturedOutput quiet;
    auto run = restartRunGrid(c, fileGrid);
    BOOST_TEST(run->getNCells() == 4);
}

BOOST_AUTO_TEST_CASE(a_restart_onto_a_different_domain_honours_the_configuration)
{
    // The mesh is the cell boundaries, not the cell count, so moving the domain
    // is a mesh change even at the same Grid_size. An end the config omits is
    // the file's (above); one it gives wins, and the warning names both meshes.
    auto c = load(meshed("Grid_size = 8\nLower_boundary = 0.0\nUpper_boundary = 1.0\n"));
    Grid fileGrid(-1.0, 1.0, 8);

    CapturedOutput quiet;
    auto run = restartRunGrid(c, fileGrid);
    BOOST_TEST(run->getNCells() == 8);
    BOOST_TEST(run->lowerBoundary() == 0.0);
    BOOST_TEST(!(*run == fileGrid));
}

BOOST_AUTO_TEST_CASE(grid_points_supersede_grid_size_on_a_restart_too)
{
    auto c = load(meshed("Grid_size = 8\nGrid_points = [0.0, 0.25, 0.9, 1.0]\n"));
    Grid fileGrid(0.0, 1.0, 8);

    CapturedOutput quiet;
    auto run = restartRunGrid(c, fileGrid);
    BOOST_TEST(run->getNCells() == 3);
}

BOOST_AUTO_TEST_CASE(without_restart_the_file_mesh_is_returned_unchanged)
{
    // Defensive: the callers only reach this on a restart, but a function that
    // silently remeshed a cold start would be a bad one to leave lying about.
    auto c = load(meshed("Grid_size = 20\nLower_boundary = 0.0\nUpper_boundary = 1.0\n", false));
    Grid fileGrid(0.0, 1.0, 5);

    auto run = restartRunGrid(c, fileGrid);
    BOOST_TEST((*run == fileGrid));
}

// --- DegreeLadder / GridLadder --------------------------------------------

BOOST_AUTO_TEST_CASE(a_ladder_reaches_the_same_answer_as_a_direct_solve)
{
    // The property the whole design rests on: the last rung is always the
    // configured resolution, so a ladder is a *route* and not a change of
    // destination. Remove the key and the numbers must not move -- which is
    // what makes it safe to try on a problem you already have an answer for.
    //
    // Exactly, not approximately. Both solves end at the same steady tolerance
    // on the same discretisation, so any difference would be a difference in
    // the state Newton converged from, and the point is that that does not
    // survive to the answer.
    const std::string body =
        "Polynomial_degree = 3\n"
        "Grid_size = 8\n"
        "delta_t = 0.1\n"
        "t_final = 1.0\n"
        "Lower_boundary = 0.0\n"
        "Upper_boundary = 1.0\n"
        "OutputFilename = \"ladder_equal\"\n"
        "WriteOutput = false\n"
        "SteadyStateSolver = \"Newton\"\n"
        "TransportSystem = \"LinearDiffusion\"\n";

    const toml::value diffusion = toml::parse_str(
        "[DiffusionProblem]\nKappa = 1.0\nCentre = 0.0\n");

    auto solve = [&](std::string const &extra)
    {
        auto c = load(body + extra);
        Grid grid(0.0, 1.0, 8);
        TestDiffusion problem(diffusion);
        std::unique_ptr<SystemSolver> sys;
        {
            CapturedOutput quiet;
            if (c.DegreeLadder.empty() && c.GridLadder.empty())
            {
                sys = std::make_unique<SystemSolver>(grid, 3, &problem);
                applySolverConfig(c, *sys);
                sys->runSolver(*c.t_final);
            }
            else
            {
                PhysicsInstance physics(problem, grid);
                sys = runLadder(c, physics, grid, 3, *c.t_final);
            }
        }
        auto Y = sys->stateVector();
        {
            CapturedOutput quiet;
            sys->destroySundials();
        }
        return Y;
    };

    const std::string t = "SteadyStateTolerance = 1.0e-12\n";
    const auto direct = solve(t);
    const auto laddered = solve(t + "DegreeLadder = [1, 2]\nGridLadder = [2, 4]\n");
    BOOST_REQUIRE_EQUAL(direct.size(), laddered.size());

    // Every degree of freedom agrees to round-off, not merely to the steady
    // tolerance: both end on the same discretisation with the residual driven to
    // the same place, so it is the same state.
    //
    // The two Dirichlet trace entries used to be exceptions, and the reason had
    // nothing to do with the ladder. A Dirichlet trace row *and column* are
    // identically zero in K_global, so no solve can move those entries: each
    // keeps whatever setInitialConditions seeded it with. The cold path seeds
    // them from EvaluateLambda's {{u}} and the restart path from the boundary
    // datum, and a ladder ends on a restart -- so the ladder reported 1.0 where
    // a cold solve reported 0.9999991, a discretisation error apart and
    // identical at every tolerance from 1e-8 to 1e-14, because neither was
    // converging to anything.
    //
    // The seeds still differ, deliberately, and this now passes
    // anyway, because the datum is written back into those entries at every
    // point the state is reported, writeSteadyState() included. So the whole
    // vector is in scope here, and keeping it that way is the point of the test:
    // it is what would notice a reporting path that got missed.
    double worst = 0.0;
    for (size_t i = 0; i < direct.size(); ++i)
        worst = std::max(worst, std::abs(direct[i] - laddered[i]));
    BOOST_TEST_MESSAGE("ladder against direct: worst |dY| = " << worst);
    BOOST_TEST(worst < 1e-12);

    // And both hold the datum at the lower face, rather than merely agreeing
    // with each other on some extrapolation of the interior.
    const size_t lambda0 = 3 * 4 * 8;
    BOOST_TEST(direct[lambda0] == 1.0, boost::test_tools::tolerance(1e-14));
    BOOST_TEST(laddered[lambda0] == 1.0, boost::test_tools::tolerance(1e-14));
}

BOOST_AUTO_TEST_CASE(the_two_ladders_must_describe_the_same_rungs)
{
    BOOST_CHECK_THROW(load(minimal + "DegreeLadder = [1, 2]\nGridLadder = [4]\n"),
                      std::invalid_argument);
    // Either alone is fine: it holds the other quantity at its configured value.
    BOOST_CHECK_NO_THROW(load(minimal + "DegreeLadder = [1, 2]\n"
                                        "SteadyStateSolve = true\n"));
    BOOST_CHECK_NO_THROW(load(minimal + "GridLadder = [2, 4]\n"
                                        "SteadyStateSolve = true\n"));
}

BOOST_AUTO_TEST_CASE(a_ladder_refuses_what_it_cannot_mean)
{
    // Degree zero has no gradient to postprocess and cannot be evaluated off
    // its node; zero cells is not a mesh.
    BOOST_CHECK_THROW(load(minimal + "DegreeLadder = [0, 2]\nSteadyStateSolve = true\n"),
                      std::invalid_argument);
    BOOST_CHECK_THROW(load(minimal + "GridLadder = [0, 4]\nSteadyStateSolve = true\n"),
                      std::invalid_argument);

    // Both choose the sequence of discretisations, from different information.
    BOOST_CHECK_THROW(load(minimal + "DegreeLadder = [1, 2]\nDegreeAdaptation = true\n"
                                     "SteadyStateSolve = true\n"),
                      std::invalid_argument);

    // A transient rung would take the previous rung's final state and integrate
    // the same interval again -- a wrong answer, not a slow one.
    BOOST_CHECK_THROW(load(minimal + "DegreeLadder = [1, 2]\n"
                                     "SteadyStateSolver = \"TimeMarch\"\n"
                                     "SteadyStateSolve = true\n"),
                      std::invalid_argument);

    // And without a steady solve armed at all, SteadyStateSolver is never
    // consulted and every rung time-marches regardless of what it says.
    BOOST_CHECK_THROW(load(minimal + "DegreeLadder = [1, 2]\n"),
                      std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(a_grid_ladder_needs_a_mesh_it_can_rescale)
{
    // A GridLadder rung's mesh is GridSize's rule at another count. GridPoints is
    // one mesh at one count and no rule, and nor is a restart file's mesh kept as
    // it stands, so both are refused unless the map rule is asked for by name --
    // the rung used to be the uniform [LowerBoundary, UpperBoundary], i.e. [0, 1]
    // when GridPoints left those out.
    const std::string steady = "SteadyStateSolve = true\n";
    const std::string points = "Grid_points = [0.2, 0.3, 0.6, 2.0]\n";
    BOOST_CHECK_THROW(load(meshed(points + "GridLadder = [2]\n" + steady, false)),
                      std::invalid_argument);
    BOOST_CHECK_THROW(load(meshed("GridLadder = [2]\n" + steady)), std::invalid_argument);
    BOOST_CHECK_THROW(load(meshed(points + "GridLadder = [2]\nGridLadderRescaling = \"None\"\n" +
                                  steady, false)),
                      std::invalid_argument);

    // Opted in, both are accepted; anything but the two names is refused.
    const std::string map = "GridLadderRescaling = \"Map\"\n";
    BOOST_CHECK_NO_THROW(load(meshed(points + "GridLadder = [2]\n" + map + steady, false)));
    BOOST_CHECK_NO_THROW(load(meshed("GridLadder = [2]\n" + map + steady)));
    BOOST_CHECK_THROW(load(meshed(points + "GridLadder = [2]\nGridLadderRescaling = \"map\"\n" +
                                  steady, false)),
                      std::invalid_argument);
    BOOST_TEST(load(minimal).GridLadderRescaling == "None");

    // A DegreeLadder keeps the mesh, so it needs no rule and takes either.
    BOOST_CHECK_NO_THROW(load(meshed("Grid_points = [0.2, 0.3, 0.6, 2.0]\nDegreeLadder = [1]\n" +
                                     steady, false)));
    BOOST_CHECK_NO_THROW(load(meshed("DegreeLadder = [1]\n" + steady)));

    // A graded mesh is a rule, and each rung derives its own default layer count:
    // 3 per layer at 9 cells would not fit in 5, and 2 does.
    const std::string graded = "Grid_size = 9\nLower_boundary = 0.0\nUpper_boundary = 1.0\n"
                               "GradedGridBoundary = true\n" + steady;
    BOOST_CHECK_NO_THROW(load(meshed(graded + "GridLadder = [5, 7]\n", false)));

    // An explicit GradingCells is the same on every rung, so a rung too small for
    // it is refused before the ladder starts rather than when it reaches the rung.
    BOOST_CHECK_THROW(load(meshed(graded + "GradingCells = 3\nGridLadder = [5, 7]\n", false)),
                      std::invalid_argument);
    BOOST_CHECK_NO_THROW(load(meshed(graded + "GradingCells = 3\nGridLadder = [7]\n", false)));
}

namespace
{
// A Newton steady solve of TestDiffusion on whatever mesh the config describes,
// through runLadder when the config has a ladder and directly when it does not.
// `onGrid` replaces the mesh configuredGrid would build, standing in for a
// restart's, which the caller works out from the file and hands the driver.
std::vector<double> ladderOrDirect(std::string const &mesh, std::string const &ladder,
                                   Grid const *onGrid = nullptr)
{
    const std::string body = "Polynomial_degree = 3\ndelta_t = 0.1\nt_final = 1.0\n"
                             "OutputFilename = \"ladder_mesh\"\nWriteOutput = false\n"
                             "SteadyStateSolver = \"Newton\"\nSteadyStateTolerance = 1.0e-12\n"
                             "TransportSystem = \"LinearDiffusion\"\n" + mesh + ladder;
    const toml::value diffusion = toml::parse_str(
        "[DiffusionProblem]\nKappa = 1.0\nCentre = 0.0\n");

    auto c = load(body);
    const auto grid = onGrid ? std::make_unique<Grid>(*onGrid) : configuredGrid(c);
    TestDiffusion problem(diffusion);
    std::unique_ptr<SystemSolver> sys;
    {
        CapturedOutput quiet;
        if (ladder.empty())
        {
            sys = std::make_unique<SystemSolver>(*grid, 3, &problem);
            applySolverConfig(c, *sys);
            sys->runSolver(*c.t_final);
        }
        else
        {
            PhysicsInstance physics(problem, *grid);
            sys = runLadder(c, physics, *grid, 3, *c.t_final);
        }
    }
    auto Y = sys->stateVector();
    {
        CapturedOutput quiet;
        sys->destroySundials();
    }
    return std::vector<double>(Y.begin(), Y.end());
}

double worstDifference(std::vector<double> const &a, std::vector<double> const &b)
{
    BOOST_REQUIRE_EQUAL(a.size(), b.size());
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        worst = std::max(worst, std::abs(a[i] - b[i]));
    return worst;
}
} // namespace

BOOST_AUTO_TEST_CASE(a_degree_ladder_keeps_an_explicit_mesh_on_every_rung)
{
    // Off [0, 1] on purpose: the rungs used to be rebuilt as the uniform
    // [LowerBoundary, UpperBoundary], which GridPoints leaves at the schema's
    // [0, 1], and the warm start then failed with "Evaluation outside of grid".
    // On [0, 1] the same defect solved the rungs on a uniform mesh instead,
    // silently; the answer is the last rung's either way, so the test that would
    // see it is this one, where the rung's mesh is not even the right domain.
    const std::string mesh = "Grid_points = [-0.5, -0.3, 0.0, 0.1, 0.4, 1.0, 1.5]\n";
    const auto direct = ladderOrDirect(mesh, "");
    const auto laddered = ladderOrDirect(mesh, "DegreeLadder = [1, 2]\n");
    BOOST_TEST(worstDifference(direct, laddered) < 1e-12);
}

BOOST_AUTO_TEST_CASE(a_grid_ladder_rung_spans_the_domain_the_ladder_ends_on)
{
    // A restart giving GridSize alone resumes over the file's domain, while
    // LowerBoundary and UpperBoundary hold the schema's [0, 1]. A rung built from
    // the keys would sit on [0, 1] and its warm start would miss the final mesh.
    // The ladder is handed the final mesh, as the restart path would hand it.
    const Grid fileDomain(-0.5, 1.5, 8);
    const std::string mesh = "restart = true\nGrid_size = 8\n";
    const auto direct = ladderOrDirect(mesh, "", &fileDomain);
    const auto laddered = ladderOrDirect(mesh, "GridLadder = [4]\n", &fileDomain);
    BOOST_TEST(worstDifference(direct, laddered) < 1e-12);
}

BOOST_AUTO_TEST_CASE(a_grid_ladder_maps_an_explicit_mesh_when_asked)
{
    // Off [0, 1] and non-uniform, at a count the rungs divide (nested: 6 -> 3)
    // and one they do not (6 -> 4, every interior boundary moved). The answer is
    // the final rung's either way, so it is the direct solve's.
    const std::string mesh = "Grid_points = [-0.5, -0.3, 0.0, 0.1, 0.4, 1.0, 1.5]\n"
                             "GridLadderRescaling = \"Map\"\n";
    const auto direct = ladderOrDirect(mesh, "");
    BOOST_TEST(worstDifference(direct, ladderOrDirect(mesh, "GridLadder = [3]\n")) < 1e-12);
    BOOST_TEST(worstDifference(direct, ladderOrDirect(mesh, "GridLadder = [2, 4]\n")) < 1e-12);
}

BOOST_AUTO_TEST_CASE(a_grid_ladder_maps_a_kept_restart_mesh_when_asked)
{
    // A restart giving no cell count keeps the file's mesh, here a graded one;
    // the ladder is handed it, as the restart path would hand it.
    const Grid fileMesh(gradedMeshPoints(0.0, 1.0, 9, 3, 0.2, 0.2, 0.3, GradedEnd::Both));
    const std::string mesh = "restart = true\nGridLadderRescaling = \"Map\"\n";
    const auto direct = ladderOrDirect(mesh, "", &fileMesh);
    const auto laddered = ladderOrDirect(mesh, "GridLadder = [3, 5]\n", &fileMesh);
    BOOST_TEST(worstDifference(direct, laddered) < 1e-12);
}

BOOST_AUTO_TEST_CASE(a_graded_grid_ladder_grades_every_rung_at_its_own_count)
{
    // 9 cells graded at both ends default to 3 per layer, which a 5-cell rung
    // cannot hold; each rung now derives its own. Ended on the configured mesh,
    // so the answer is the direct solve's.
    const std::string mesh = "Grid_size = 9\nLower_boundary = 0.0\nUpper_boundary = 1.0\n"
                             "GradedGridBoundary = true\nGradingRatio = 0.5\n";
    const auto direct = ladderOrDirect(mesh, "");
    const auto laddered = ladderOrDirect(mesh, "GridLadder = [5, 7]\n");
    BOOST_TEST(worstDifference(direct, laddered) < 1e-12);
}

BOOST_AUTO_TEST_CASE(a_ladder_is_a_list_of_whole_numbers)
{
    // UIntList exists rather than reusing DoubleList because these are counts:
    // 2.5 cells is a configuration error and not something to round.
    BOOST_CHECK_THROW(load(minimal + "GridLadder = [2.5]\nSteadyStateSolve = true\n"),
                      std::invalid_argument);
    BOOST_CHECK_THROW(load(minimal + "GridLadder = [-2]\nSteadyStateSolve = true\n"),
                      std::invalid_argument);

    // A bare scalar is a one-rung ladder, matching how DoubleList treats one.
    auto c = load(minimal + "GridLadder = 4\nSteadyStateSolve = true\n");
    BOOST_REQUIRE_EQUAL(c.GridLadder.size(), 1u);
    BOOST_TEST(c.GridLadder[0] == 4u);
}

// ------------------------------------------- geometric mesh grading ----

BOOST_AUTO_TEST_CASE(graded_grid_defaults_are_off_and_harmless)
{
    auto c = load(minimal);
    BOOST_TEST(c.GradedGridBoundary == false);
    BOOST_TEST(c.GradingRatio == 0.3);
    BOOST_TEST(c.GradingCells == 0);      // 0 means "derive from GridSize"
    BOOST_TEST(c.GradingEnd == "Both");

    // Off, so the count is left as the sentinel rather than resolved -- which is
    // the property that keeps a plain config bit for bit what it was.
    unsigned int k = 0;
    auto grid = makeGrid(c, nullptr, k);
    BOOST_TEST(grid->getNCells() == 8u);
    for (Grid::Index i = 0; i < grid->getNCells(); ++i)
        BOOST_TEST((*grid)[i].h() == 0.125, boost::test_tools::tolerance(1e-12));
}

BOOST_AUTO_TEST_CASE(the_layer_fractions_record_whether_they_were_given)
{
    // MeshAdaptation sizes its layer from the sampling mesh unless a fraction is
    // given, so it needs the absent key told apart from the schema default -- a
    // config that writes the default out has asked for it. Either spelling counts.
    auto absent = load(minimal);
    BOOST_TEST(!absent.LowerBoundaryFractionGiven);
    BOOST_TEST(!absent.UpperBoundaryFractionGiven);
    BOOST_TEST(absent.LowerBoundaryFraction == 0.2);

    auto lower = load(minimal + "LowerBoundaryFraction = 0.2\n");
    BOOST_TEST(lower.LowerBoundaryFractionGiven);
    BOOST_TEST(!lower.UpperBoundaryFractionGiven);

    auto alias = load(minimal + "Upper_Boundary_Fraction = 0.1\n");
    BOOST_TEST(!alias.LowerBoundaryFractionGiven);
    BOOST_TEST(alias.UpperBoundaryFractionGiven);
    BOOST_TEST(alias.UpperBoundaryFraction == 0.1);
}

BOOST_AUTO_TEST_CASE(a_graded_grid_config_builds_the_mesh_it_describes)
{
    // The end-to-end path: keys -> SolverConfig -> makeGrid -> Grid. The layer
    // width comes from LowerBoundaryFraction, one key for one meaning rather than
    // a second that would drift from it.
    auto c = load(minimal +
                  "GradedGridBoundary = true\n"
                  "GradingEnd = \"Lower\"\n"
                  "GradingRatio = 0.5\n"
                  "GradingCells = 4\n"
                  "LowerBoundaryFraction = 0.2\n");
    BOOST_TEST(c.GradedGridBoundary == true);
    BOOST_TEST(c.GradingCells == 4);

    unsigned int k = 0;
    auto grid = makeGrid(c, nullptr, k);
    BOOST_TEST(grid->getNCells() == 8u);
    BOOST_TEST(grid->lowerBoundary() == 0.0);
    BOOST_TEST(grid->upperBoundary() == 1.0);

    // h0 = fraction * span * ratio^(cells-1) = 0.2 * 0.5^3
    BOOST_TEST((*grid)[0].h() == 0.2 * 0.125, boost::test_tools::tolerance(1e-12));
    // ...and the four uniform cells beyond the layer
    for (Grid::Index i = 4; i < 8; ++i)
        BOOST_TEST((*grid)[i].h() == 0.8 / 4.0, boost::test_tools::tolerance(1e-12));
}

BOOST_AUTO_TEST_CASE(grading_the_upper_end_reads_the_upper_fraction)
{
    // Which fraction is read depends on GradingEnd, and getting that backwards
    // would still produce a graded mesh -- of the wrong layer width, silently.
    // Distinct fractions here so the two cannot be confused.
    auto c = load(minimal +
                  "GradedGridBoundary = true\n"
                  "GradingEnd = \"Upper\"\n"
                  "GradingRatio = 0.5\n"
                  "GradingCells = 4\n"
                  "LowerBoundaryFraction = 0.4\n"
                  "UpperBoundaryFraction = 0.2\n");

    unsigned int k = 0;
    auto grid = makeGrid(c, nullptr, k);
    BOOST_TEST(grid->getNCells() == 8u);

    // The narrow cell is the last one, and its width is set by 0.2 not 0.4.
    BOOST_TEST((*grid)[7].h() == 0.2 * 0.125, boost::test_tools::tolerance(1e-10));
    BOOST_TEST((*grid)[0].h() == 0.8 / 4.0, boost::test_tools::tolerance(1e-12));
}

BOOST_AUTO_TEST_CASE(grading_both_ends_is_the_default_and_splits_the_grid_in_thirds)
{
    // The default, and what High_Grid_Boundary produced: a third of the cells in
    // each layer. Resolved in loadSolverConfig rather than in the schema, because a
    // schema default cannot see another key.
    auto c = load(minimal +
                  "GradedGridBoundary = true\n"
                  "GradingRatio = 0.5\n"
                  "LowerBoundaryFraction = 0.2\n"
                  "UpperBoundaryFraction = 0.2\n");
    BOOST_TEST(c.GradingEnd == "Both");
    BOOST_TEST(c.GradingCells == 0);      // left unresolved, so a ladder rung derives its own
    BOOST_TEST(gradingCellsFor(c) == 2);  // GridSize is 8, so 8/3

    unsigned int k = 0;
    auto grid = makeGrid(c, nullptr, k);
    BOOST_TEST(grid->getNCells() == 8u);

    // Narrow at both ends, wide in the middle, and symmetric: 2 graded cells per
    // layer with h0 = 0.2 * 0.5 = 0.1, then 4 uniform cells across the middle 60%.
    BOOST_TEST((*grid)[0].h() == 0.1, boost::test_tools::tolerance(1e-12));
    BOOST_TEST((*grid)[7].h() == 0.1, boost::test_tools::tolerance(1e-10));
    for (Grid::Index i = 2; i < 6; ++i)
        BOOST_TEST((*grid)[i].h() == 0.6 / 4.0, boost::test_tools::tolerance(1e-12));

    // Both layers land exactly on the fractions they were given.
    BOOST_TEST((*grid)[1].x_u == 0.2, boost::test_tools::tolerance(1e-12));
    BOOST_TEST((*grid)[6].x_l == 0.8, boost::test_tools::tolerance(1e-12));
}

BOOST_AUTO_TEST_CASE(the_retired_cosine_spelling_still_loads_and_grades_instead)
{
    // High_Grid_Boundary is a deprecated alias of GradedGridBoundary now, so an old
    // config keeps loading -- with two warnings, since both the name *and* the mesh
    // it builds have changed. The alias is the reason this rename touched no
    // .conf file and no driver in the tree.
    auto c = load(minimal + "High_Grid_Boundary = true\n");
    BOOST_TEST(c.GradedGridBoundary == true);
    BOOST_TEST(c.GradingEnd == "Both");
    BOOST_TEST(gradingCellsFor(c) == 2);

    unsigned int k = 0;
    auto grid = makeGrid(c, nullptr, k);
    BOOST_TEST(grid->getNCells() == 8u);

    // Finer at the walls than in the middle, which is the property the old flag
    // was for and the only one an old config was entitled to rely on.
    BOOST_TEST((*grid)[0].h() < (*grid)[4].h());
    BOOST_TEST((*grid)[7].h() < (*grid)[4].h());

    // ...and giving both spellings at once is refused rather than resolved.
    BOOST_CHECK_THROW(load(minimal +
                           "GradedGridBoundary = true\n"
                           "High_Grid_Boundary = true\n"),
                      std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(the_default_layer_count_builds_at_every_grid_size_the_config_admits)
{
    // The fewest cells grading admits is two per layer plus one, and a third of 5
    // -- or half of 3 -- is 1, which gradedMeshPoints refuses. So the default
    // never goes below 2, and every admitted GridSize builds.
    for (const char *end : {"Both", "Lower", "Upper"})
    {
        const int least = std::string(end) == "Both" ? 5 : 3;
        for (int n = least; n <= least + 4; ++n)
        {
            auto c = load(meshed(std::format("Grid_size = {}\nLower_boundary = 0.0\n"
                                             "Upper_boundary = 1.0\nGradedGridBoundary = true\n"
                                             "GradingEnd = \"{}\"\n", n, end),
                                 false));
            BOOST_TEST(gradingCellsFor(c) >= 2);
            unsigned int k = 0;
            BOOST_TEST_CONTEXT("GradingEnd = " << end << ", GridSize = " << n)
            {
                std::unique_ptr<Grid> grid;
                BOOST_CHECK_NO_THROW(grid = makeGrid(c, nullptr, k));
                if (grid)
                    BOOST_TEST(grid->getNCells() == static_cast<Grid::Index>(n));
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(a_graded_grid_config_refuses_geometry_it_cannot_build)
{
    BOOST_CHECK_THROW(load(minimal +
                           "GradedGridBoundary = true\n"
                           "GradingEnd = \"Sideways\"\n"),
                      std::invalid_argument);

    // Grading both ends of a 4-cell grid cannot carry two layers of two plus a
    // cell between them; grading one end of it can.
    const std::string tiny =
        "PolynomialDegree = 2\nGridSize = 4\ndelta_t = 0.1\n"
        "t_final = 1.0\nLowerBoundary = 0.0\nUpperBoundary = 1.0\n"
        "TransportSystem = \"LinearDiffusion\"\nGradedGridBoundary = true\n";
    BOOST_CHECK_THROW(load(tiny), std::invalid_argument);
    BOOST_CHECK_NO_THROW(load(tiny + "GradingEnd = \"Lower\"\n"));

    // The rest is gradedMeshPoints's own validation, reached through makeGrid --
    // checked here so the config path is known to surface it rather than to
    // swallow it.
    auto c = load(minimal + "GradedGridBoundary = true\nGradingRatio = 1.5\n");
    unsigned int k = 0;
    BOOST_CHECK_THROW(makeGrid(c, nullptr, k), std::invalid_argument);

    auto c2 = load(minimal + "GradedGridBoundary = true\nGradingCells = 8\n");
    BOOST_CHECK_THROW(makeGrid(c2, nullptr, k), std::invalid_argument);
}

// -------------------------------------- explicit boundaries, and the rename --

BOOST_AUTO_TEST_CASE(explicit_grid_points_need_no_grid_size_or_boundaries)
{
    // GridPoints supersedes GridSize, LowerBoundary and UpperBoundary outright, so
    // none of them is required alongside it. GridSize used to be required of every
    // config regardless, which meant a run driven by explicit boundaries had to
    // carry a number that was then discarded -- every graded-mesh spike in
    // MESH-REFINEMENT.md passed a dummy for exactly that reason.
    auto c = load("PolynomialDegree = 2\ndelta_t = 0.1\nt_final = 1.0\n"
                  "TransportSystem = \"LinearDiffusion\"\n"
                  "GridPoints = [0.0, 0.1, 0.3, 0.7, 1.0]\n");

    unsigned int k = 0;
    auto grid = makeGrid(c, nullptr, k);
    BOOST_TEST(grid->getNCells() == 4u);
    BOOST_TEST(grid->lowerBoundary() == 0.0);
    BOOST_TEST(grid->upperBoundary() == 1.0);
    BOOST_TEST((*grid)[0].h() == 0.1, boost::test_tools::tolerance(1e-12));
    BOOST_TEST((*grid)[3].h() == 0.3, boost::test_tools::tolerance(1e-12));

    // ...and without it all three are still demanded, in one message rather than
    // one at a time. Checked against the *source* rather than the parsed value,
    // because absent and 0 are the same value and must not be the same diagnosis.
    BOOST_CHECK_THROW(load("PolynomialDegree = 2\ndelta_t = 0.1\nt_final = 1.0\n"
                           "TransportSystem = \"LinearDiffusion\"\n"),
                      std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(the_old_snake_case_grid_spellings_still_work)
{
    // The whole point of renaming through aliases: every .conf and every
    // Runner.configure dict written against the old names keeps working, with a
    // deprecation warning. That is what kept this rename from touching 35 Python
    // files and every config in the tree.
    // Every one of the seven old spellings, in a config that uses no new one --
    // which is the case a user with an existing file actually has. A blanket
    // rename over this tree once turned these into the new names, at which point
    // the test still passed and covered nothing; hence one config, all old.
    auto c = load("Polynomial_degree = 3\nGrid_size = 6\ndelta_t = 0.1\n"
                  "t_final = 1.0\nLower_boundary = -1.0\nUpper_boundary = 2.0\n"
                  "Lower_Boundary_Fraction = 0.3\nUpper_Boundary_Fraction = 0.4\n"
                  "TransportSystem = \"LinearDiffusion\"\n");

    BOOST_TEST(c.PolynomialDegree == 3u);
    BOOST_TEST(c.GridSize == 6);
    BOOST_TEST(c.LowerBoundary == -1.0);
    BOOST_TEST(c.UpperBoundary == 2.0);
    BOOST_TEST(c.LowerBoundaryFraction == 0.3);
    BOOST_TEST(c.UpperBoundaryFraction == 0.4);

    // Grid_points too, which also has to satisfy the conditional rule above under
    // its old spelling -- so no cell count here at all.
    auto p = load("Polynomial_degree = 2\ndelta_t = 0.1\nt_final = 1.0\n"
                  "TransportSystem = \"LinearDiffusion\"\n"
                  "Grid_points = [0.0, 0.5, 1.0]\n");
    BOOST_TEST(p.GridPoints.size() == 3u);

    // One spelling at a time. `minimal` carries GridSize, so this adds the alias.
    BOOST_CHECK_THROW(load(minimal + "Grid_size = 4\n"), std::invalid_argument);
}

BOOST_AUTO_TEST_SUITE_END()

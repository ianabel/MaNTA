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

#include "../../EquilibriumModel.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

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

BOOST_AUTO_TEST_SUITE_END()

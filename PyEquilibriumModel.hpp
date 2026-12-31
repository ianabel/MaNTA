#ifndef PYEQUILIBRIUMMODEL_HPP
#define PYEQUILIBRIUMMODEL_HPP

#include "EquilibriumModel.hpp"
#include "ModelOutput.hpp"
#include "PyModelOutput.hpp"

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <stdexcept>
#include <string>

namespace py = pybind11;

/*
    An EquilibriumModel written in Python: tiers 0 and 1 of the field coupling
    (docs/field_coupling.rst), which a black-box equilibrium code driven from
    Python can supply.

    A subclass defines

      Solve(states, points, weights, t, warm) -> any object
      Geometry(equilibrium, points)           -> (nGeometry, len(points)) array

    and optionally applyResponse / applyResponseTranspose (tier 1, declared
    with response = EquilibriumResponse.Model), responseStep, setTolerances and
    resetForRun. `states` crosses as the GlobalState dict, (nPoints, nVars)
    arrays like a vectorised case's; the object Solve returns is opaque to the
    solver, held in a PyEquilibrium and handed back as `warm` and to Geometry.

    The solver calls these with the GIL held -- PyRunner never releases it --
    and an exception from Solve is what it is from a physics hook: inside a
    residual, a recoverable failure the integrator answers by cutting its step.
 */
class PyEquilibrium : public Equilibrium
{
public:
    explicit PyEquilibrium(py::object v) : value(std::move(v)) {}
    ~PyEquilibrium() override
    {
        // The last reference may be dropped from a C++ frame that does not
        // hold the GIL; releasing a Python object there is undefined.
        py::gil_scoped_acquire gil;
        value = py::object();
    }
    py::object value;
};

class PyEquilibriumModel : public EquilibriumModel, public py::trampoline_self_life_support
{
public:
    explicit PyEquilibriumModel(EquilibriumSpec spec) : EquilibriumModel(std::move(spec)) {}

    std::unique_ptr<Equilibrium> Solve(GlobalState const &states, std::vector<Position> const &points,
                                       Vector const &weights, Time t, Equilibrium const *warm) override
    {
        py::gil_scoped_acquire gil;
        py::function f = required("Solve");
        py::object w = py::none();
        if (warm)
            w = held(*warm);
        return std::make_unique<PyEquilibrium>(f(states, asArray(points), weights, t, w));
    }

    void Geometry(MatrixRef g, Equilibrium const &e, std::vector<Position> const &points) override
    {
        py::gil_scoped_acquire gil;
        py::function f = required("Geometry");
        g = shaped(f(held(e), asArray(points)), g.rows(), g.cols(), "Geometry");
    }

    // Optional: a model that defines no OutputGeometry keeps the base default,
    // which is Geometry with the wanted rows selected -- today's behaviour, and
    // the reason a model that cannot serve the output grid is no worse off than
    // it was. A model that can (MEQ, from its snapshot) overrides it.
    void OutputGeometry(MatrixRef out, Equilibrium const &e, std::vector<Position> const &points,
                        std::vector<Index> const &slots) override
    {
        py::gil_scoped_acquire gil;
        if (py::function f = py::get_override(this, "OutputGeometry"))
        {
            out = shaped(f(held(e), asArray(points), slots), out.rows(), out.cols(), "OutputGeometry");
            return;
        }
        EquilibriumModel::OutputGeometry(out, e, points, slots);
    }

    void applyResponse(MatrixRef dg, Equilibrium const &e, GlobalState const &states, GlobalState const &dp,
                       std::vector<Position> const &inputPoints, Vector const &weights, Time t,
                       std::vector<Position> const &geometryPoints) override
    {
        {
            py::gil_scoped_acquire gil;
            if (py::function f = py::get_override(this, "applyResponse"))
            {
                dg = shaped(f(held(e), states, dp, asArray(inputPoints), weights, t, asArray(geometryPoints)),
                            dg.rows(), dg.cols(), "applyResponse");
                return;
            }
        }
        EquilibriumModel::applyResponse(dg, e, states, dp, inputPoints, weights, t, geometryPoints);
    }

    void applyResponseTranspose(GlobalState &dp, Equilibrium const &e, GlobalState const &states,
                                Matrix const &dg, std::vector<Position> const &inputPoints,
                                Vector const &weights, Time t,
                                std::vector<Position> const &geometryPoints) override
    {
        {
            py::gil_scoped_acquire gil;
            if (py::function f = py::get_override(this, "applyResponseTranspose"))
            {
                // A dict, the GlobalState caster's layout; only the rows the
                // transpose fills are read back, each checked for shape, since
                // the caster builds a state that knows none of the solver's.
                py::dict out = f(held(e), states, dg, asArray(inputPoints), weights, t, asArray(geometryPoints));
                auto row = [&](char const *key, Matrix &into)
                {
                    if (!out.contains(key))
                        return;
                    into = shaped(out[key], into.cols(), into.rows(), "applyResponseTranspose")
                               .transpose();
                };
                row("Variable", dp.Variable());
                row("Derivative", dp.Derivative());
                row("Flux", dp.Flux());
                row("Aux", dp.Aux());
                return;
            }
        }
        EquilibriumModel::applyResponseTranspose(dp, e, states, dg, inputPoints, weights, t, geometryPoints);
    }

    double responseStep() const override
    {
        PYBIND11_OVERRIDE(double, EquilibriumModel, responseStep, );
    }

    bool setTolerances(double relative, double absolute) override
    {
        PYBIND11_OVERRIDE(bool, EquilibriumModel, setTolerances, relative, absolute);
    }

    void resetForRun() override { PYBIND11_OVERRIDE(void, EquilibriumModel, resetForRun, ); }

    // Optional, like responseStep and Adapt: a model that defines no
    // prepareGeometry falls through to the base's no-op rather than being told
    // it must define one. get_override, not required().
    void prepareGeometry(std::shared_ptr<const GeometryPlan> plan) override
    {
        py::gil_scoped_acquire gil;
        if (py::function f = py::get_override(this, "prepareGeometry"))
        {
            // By value, not as the shared_ptr: GeometryPlan is bound with
            // pybind's default holder, and a plan is a small value type whose
            // copy is a snapshot the model cannot invalidate. One copy a
            // delivery, which is once a run.
            f(*plan);
            return;
        }
        EquilibriumModel::prepareGeometry(std::move(plan));
    }

    // Stage 2 of three: the equilibrium a run starts from, solved from the
    // case's physical profiles rather than from a transport state that does not exist
    // yet. Optional -- the base returns null, which means "this model has no
    // initial equilibrium" and leaves the case's InitialState with empty
    // geometry rows.
    //
    // Python returns None for that, where C++ returns a null unique_ptr. Adapt
    // cannot use None the same way (there it would be ambiguous with "the mesh
    // did not move", which is why Adapt maps *identity* to null); here there is
    // nothing for None to collide with.
    std::unique_ptr<Equilibrium> InitialEquilibrium(InitialProfiles const &profiles,
                                                    std::vector<Position> const &points,
                                                    Vector const &weights, Time t0) override
    {
        py::gil_scoped_acquire gil;
        if (py::function f = py::get_override(this, "InitialEquilibrium"))
        {
            py::object result = f(asDict(profiles), asArray(points), weights, t0);
            if (result.is_none())
                return nullptr;
            return std::make_unique<PyEquilibrium>(std::move(result));
        }
        return EquilibriumModel::InitialEquilibrium(profiles, points, weights, t0);
    }

    // The reading half of the model's own restart data: what WriteRestart put
    // down, read back as an equilibrium posed on the restored state. Optional,
    // and the base returns null -- a cold first solve, which is what almost
    // every model wants.
    std::unique_ptr<Equilibrium> ReadRestart(std::string const &path, GlobalState const &states,
                                             std::vector<Position> const &points,
                                             Vector const &weights, Time t0) override
    {
        py::gil_scoped_acquire gil;
        if (py::function f = py::get_override(this, "ReadRestart"))
        {
            py::object result = f(path, states, asArray(points), weights, t0);
            if (result.is_none())
                return nullptr;
            return std::make_unique<PyEquilibrium>(std::move(result));
        }
        return EquilibriumModel::ReadRestart(path, states, points, weights, t0);
    }

    // MEQ's AS-4. Optional, like responseStep: a model that defines no Adapt
    // keeps the base's "the mesh did not move", rather than being told it must
    // define one.
    //
    // The C++ contract is "null means unchanged", which a Python model has no
    // way to say -- it has no unique_ptr to return null in place of. So a
    // Python model keeps MEQ's own contract and returns *the object it was
    // handed*, and the identity is mapped to null here. Anything else is a new
    // equilibrium, wrapped as this model's own.
    std::unique_ptr<Equilibrium> Adapt(Equilibrium const &e, GlobalState const &states,
                                       std::vector<Position> const &points, Vector const &weights,
                                       Time t) override
    {
        py::gil_scoped_acquire gil;
        if (py::function f = py::get_override(this, "Adapt"))
        {
            py::object before = held(e);
            py::object result = f(before, states, asArray(points), weights, t);
            if (result.is_none() || result.is(before))
                return nullptr;
            return std::make_unique<PyEquilibrium>(std::move(result));
        }
        return EquilibriumModel::Adapt(e, states, points, weights, t);
    }

    // Optional for the same reason. The default writes nothing, and a model
    // with no state of its own to carry should leave it that way.
    void WriteRestart(Equilibrium const &e, std::string const &path) override
    {
        py::gil_scoped_acquire gil;
        if (py::function f = py::get_override(this, "WriteRestart"))
        {
            f(held(e), path);
            return;
        }
        EquilibriumModel::WriteRestart(e, path);
    }

    // The model's own output group. Optional, like the two above: a model with
    // nothing of its own to write leaves all three alone, and the spec's
    // writesOutput is what stops the solver asking in the first place.
    //
    // `out` crosses as a handle made for the call and cleared when it returns
    // (PyModelOutput.hpp), not as the writer: the writer belongs to the solver
    // and dies with the run, so a model that kept a reference to it would be
    // reading freed memory rather than being refused.
    void initialiseOutput(ModelOutput &out, Equilibrium const &e, Time t) override
    {
        py::gil_scoped_acquire gil;
        if (py::function f = py::get_override(this, "initialiseOutput"))
        {
            OutputGroupScope scope(out);
            f(scope.object(), held(e), t);
            return;
        }
        EquilibriumModel::initialiseOutput(out, e, t);
    }

    void writeOutput(ModelOutput &out, Equilibrium const &e, Time t, size_t tIndex) override
    {
        py::gil_scoped_acquire gil;
        if (py::function f = py::get_override(this, "writeOutput"))
        {
            OutputGroupScope scope(out);
            f(scope.object(), held(e), t, tIndex);
            return;
        }
        EquilibriumModel::writeOutput(out, e, t, tIndex);
    }

    void finaliseOutput(ModelOutput &out) override
    {
        py::gil_scoped_acquire gil;
        if (py::function f = py::get_override(this, "finaliseOutput"))
        {
            OutputGroupScope scope(out);
            f(scope.object());
            return;
        }
        EquilibriumModel::finaliseOutput(out);
    }

private:

    py::function required(char const *name)
    {
        py::function f = py::get_override(this, name);
        if (!f)
            throw std::runtime_error(std::string("manta.EquilibriumModel subclass does not define ") + name);
        return f;
    }

    static py::object held(Equilibrium const &e)
    {
        auto const *p = dynamic_cast<PyEquilibrium const *>(&e);
        if (!p)
            throw std::logic_error("a Python EquilibriumModel was handed an equilibrium it did not make");
        return p->value;
    }

    /// The case's profiles by name. A dict and not a pair of arrays, because
    /// the names are the whole point of the struct: a model's table-driven
    /// solve is told which column is which.
    static py::dict asDict(InitialProfiles const &profiles)
    {
        py::dict d;
        for (Index i = 0; i < profiles.size(); ++i)
            d[py::str(profiles.names[static_cast<size_t>(i)])] =
                py::cast(Vector(profiles.values.row(i).transpose()));
        return d;
    }

    static py::array_t<double> asArray(std::vector<Position> const &points)
    {
        return py::array_t<double>(static_cast<py::ssize_t>(points.size()), points.data());
    }

    // An array of exactly (rows, cols), or a message naming the hook. Eigen's
    // own resize would accept the transpose of a square one silently.
    static Matrix shaped(py::handle h, Index rows, Index cols, char const *hook)
    {
        auto m = py::cast<Matrix>(h);
        if (m.rows() != rows || m.cols() != cols)
            throw std::invalid_argument(std::string(hook) + " returned an array of shape (" +
                                        std::to_string(m.rows()) + ", " + std::to_string(m.cols()) +
                                        "); expected (" + std::to_string(rows) + ", " +
                                        std::to_string(cols) + ")");
        return m;
    }
};

#endif // PYEQUILIBRIUMMODEL_HPP

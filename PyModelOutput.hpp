#ifndef PYMODELOUTPUT_HPP
#define PYMODELOUTPUT_HPP

#include "ModelOutput.hpp"
#include "Types.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

/*
    The Python face of ModelOutput: manta.OutputGroup.

    ModelOutput already refuses any use outside the hook call it was handed to
    -- ModelOutput::Scope opens it for the call and closes it when the call
    returns, however it returns -- and that is what a C++ model meets. It is not
    enough here, and the difference is lifetime rather than discipline: the
    writer belongs to the solver and dies with the run, so a Python model that
    keeps the object and uses it afterwards would be reading freed memory
    through a reference pybind11 was told not to own. The first version of this
    binding did exactly that, and the symptom was the refusal's own message
    coming back with the group's name missing from it.

    So Python is handed a handle rather than the writer: one per call, pointing
    at the writer for the length of that call and cleared when it returns. A
    model that stashes it is told so, naming its group, whether it writes during
    the run (ModelOutput's own refusal) or after it (this one) -- and nothing it
    can do reaches a dangling pointer.
*/
class OutputGroupHandle
{
public:
    explicit OutputGroupHandle(ModelOutput &out) : m_out(&out), m_groupName(out.groupName()) {}

    ModelOutput &get() const
    {
        if (m_out == nullptr)
            throw std::runtime_error(
                "This OutputGroup for the group '" + m_groupName +
                "' belonged to a hook call that has returned. The writer is usable only "
                "inside initialiseOutput, writeOutput and finaliseOutput; a model that "
                "wants to write at its own convenience writes its own file.");
        return *m_out;
    }

    std::string const &groupName() const { return m_groupName; }

    void close() { m_out = nullptr; }

private:
    ModelOutput *m_out = nullptr;
    // Kept by value: the message must be able to name the group after the
    // writer it names is gone.
    std::string m_groupName;
};

/// One hook call's handle, cleared when the call returns however it returns --
/// ModelOutput::Scope's shape, one level up.
class OutputGroupScope
{
public:
    explicit OutputGroupScope(ModelOutput &out)
        : m_handle(std::make_shared<OutputGroupHandle>(out))
    {
    }
    ~OutputGroupScope() { m_handle->close(); }
    OutputGroupScope(OutputGroupScope const &) = delete;
    OutputGroupScope &operator=(OutputGroupScope const &) = delete;

    py::object object() const { return py::cast(m_handle); }

private:
    std::shared_ptr<OutputGroupHandle> m_handle;
};

/// Anything array-like as a Matrix, for manta.OutputGroup.put.
///
/// The Eigen caster will not take a 1-D array for a dynamic-by-dynamic Matrix,
/// and a model writing a time series naturally hands over one number or one
/// row. ModelOutput::put is already tolerant about the *orientation* of a
/// rank-0 or rank-1 variable, so all that is needed here is to get the values
/// across at all: 0-D becomes 1x1, 1-D a column, 2-D itself.
inline Matrix pyAsMatrix(py::object const &values, char const *what)
{
    auto a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(values);
    if (!a)
        throw std::invalid_argument(std::string(what) + ": values must be numbers, not " +
                                    py::str(py::type::handle_of(values)).cast<std::string>());
    if (a.ndim() > 2)
        throw std::invalid_argument(std::string(what) + ": values has " +
                                    std::to_string(a.ndim()) +
                                    " dimensions; put takes up to two. put_tensor takes any rank.");
    const double *data = a.data();
    if (a.ndim() == 0)
        return Matrix::Constant(1, 1, *data);
    const Index rows = static_cast<Index>(a.shape(0));
    const Index cols = a.ndim() == 2 ? static_cast<Index>(a.shape(1)) : 1;
    // `a` is C-contiguous and Matrix is column-major, so this is a transposing
    // copy and not a reinterpretation.
    return Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
        data, rows, cols);
}

/// The same, flattened row-major, for manta.OutputGroup.put_tensor -- whose
/// contract is already "row-major in `shape`", so an array of any rank is read
/// the way the model declared it.
inline std::vector<double> pyFlattened(py::object const &values, char const *what)
{
    auto a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(values);
    if (!a)
        throw std::invalid_argument(std::string(what) + ": values must be numbers, not " +
                                    py::str(py::type::handle_of(values)).cast<std::string>());
    return std::vector<double>(a.data(), a.data() + a.size());
}

#endif // PYMODELOUTPUT_HPP

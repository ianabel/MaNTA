#include "ModelOutput.hpp"

#include "FieldModelSpec.hpp"
#include "NetCDFIO.hpp"

#include <algorithm>
#include <stdexcept>

using namespace netCDF;

namespace
{
/// Every refusal in this file reads the same way: what the model asked for,
/// what stopped it, and the group it was writing into. A model author sees
/// their own name and their own group, never ncGroup.cpp.
[[noreturn]] void refuse(std::string const &group, std::string const &message)
{
    throw std::invalid_argument("ModelOutput for the group '" + group + "': " + message);
}

std::string shape_to_string(std::vector<size_t> const &shape)
{
    if (shape.empty())
        return "a single value";
    std::string s;
    for (size_t i = 0; i < shape.size(); ++i)
        s += (i ? " x " : "") + std::to_string(shape[i]);
    return s;
}
} // namespace

ModelOutput::ModelOutput(NetCDFIO &file, std::string groupName, std::vector<std::string> reservedVariables)
    : m_file(&file), m_groupName(std::move(groupName)), m_group(file.GetGroup(m_groupName))
{
    if (m_group.isNull())
        refuse(m_groupName, "the group does not exist. MaNTA creates it before the model is asked "
                            "to write into it, so this is a MaNTA bug rather than a model one.");

    for (std::string const &name : reservedVariables)
        m_taken.emplace(name, "a geometry slot or degree of freedom the model declared, which "
                              "shares this output group");

    // The run's own axes. A model is free to write *on* them -- that is what
    // naming them in `dims` does -- and not to redefine them.
    m_taken.emplace("t", "the run's own time dimension");
    m_taken.emplace("x", "the run's own output grid");
}

void ModelOutput::requireOpen(char const *what) const
{
    if (!m_open)
        refuse(m_groupName, std::string("an attempt to ") + what +
                                " outside the call this writer was handed to. It is valid only "
                                "inside initialiseOutput, writeOutput and finaliseOutput; a model "
                                "that keeps it and writes later is writing into a closed file.");
}

void ModelOutput::requireUsableName(std::string const &name, char const *what)
{
    if (name.empty())
        refuse(m_groupName, std::string("an unnamed ") + what);
    FieldModelSpec::checkNetCDFName(name, what);

    auto const it = m_taken.find(name);
    if (it != m_taken.end())
        refuse(m_groupName,
               "'" + name + "' cannot be added as a " + what + ": the name is already " + it->second + ".");

    m_taken.emplace(name, std::string("a ") + what + " this model added");
}

void ModelOutput::addDimension(std::string const &name, std::vector<double> const &coordinate)
{
    requireOpen("add a dimension");
    requireUsableName(name, "dimension");

    if (coordinate.empty())
        refuse(m_groupName, "the dimension '" + name +
                                "' was given no coordinate values. Its length is the number of "
                                "values, so an empty one has no length to give.");

    NcDim dim = m_group.addDim(name, coordinate.size());
    // Written as a variable of the same name: the netCDF coordinate-variable
    // convention, which is how a reader finds out what the axis means. AddArray
    // writes its own dimensions the same way.
    NcVar var = m_group.addVar(name, NcDouble(), dim);
    var.putAtt("description", "Coordinate values of the '" + name + "' dimension");
    var.putVar(coordinate.data());
    m_dimensions.emplace(name, dim);
}

void ModelOutput::addVariable(std::string const &name, std::vector<std::string> const &dims,
                              std::string const &description, std::string const &units)
{
    requireOpen("add a variable");
    requireUsableName(name, "variable");

    std::vector<NcDim> ncDims;
    VariableInfo info;
    for (size_t i = 0; i < dims.size(); ++i)
    {
        std::string const &d = dims[i];
        if (d == "t")
        {
            // netCDF grows only the unlimited dimension and only in first
            // position. Left to netCDF this is an NcBadDim at the first put,
            // long after the declaration that is wrong.
            if (i != 0)
                refuse(m_groupName, "the variable '" + name + "' puts the run's time dimension at position " +
                                        std::to_string(i) +
                                        ". netCDF grows only its unlimited dimension and only in first "
                                        "position, so 't' must come first or not at all.");
            info.timeDependent = true;
            ncDims.push_back(m_file->TimeDimension());
            continue;
        }

        if (d == "x")
        {
            NcDim space = m_file->SpaceDimension();
            if (space.isNull())
                refuse(m_groupName, "the variable '" + name +
                                        "' asks for the run's output grid 'x', which this file has not "
                                        "got: the grid is set before the model is asked to write.");
            ncDims.push_back(space);
            info.shape.push_back(space.getSize());
            continue;
        }

        auto const it = m_dimensions.find(d);
        if (it == m_dimensions.end())
            refuse(m_groupName, "the variable '" + name + "' is on a dimension '" + d +
                                    "' that this model has not added. 't' and 'x' are the run's own; "
                                    "any other dimension comes from addDimension.");
        ncDims.push_back(it->second);
        info.shape.push_back(it->second.getSize());
    }

    info.var = m_group.addVar(name, NcDouble(), ncDims);
    info.var.putAtt("description", description);
    if (!units.empty())
        info.var.putAtt("units", units);
    m_variables.emplace(name, std::move(info));
}

ModelOutput::VariableInfo const &ModelOutput::lookup(std::string const &name, char const *what) const
{
    auto const it = m_variables.find(name);
    if (it == m_variables.end())
        refuse(m_groupName, std::string("an attempt to ") + what + " '" + name +
                                "', which this model has not added. A variable is declared once, "
                                "with its dimensions, before anything is put into it.");
    return it->second;
}

void ModelOutput::putRaw(VariableInfo const &info, std::string const &name,
                         std::vector<double> const &flat, std::vector<size_t> const &shape,
                         std::optional<size_t> tIndex) const
{
    if (info.timeDependent != tIndex.has_value())
        refuse(m_groupName, info.timeDependent
                                ? "'" + name + "' is a time-dependent variable and was given no time index"
                                : "'" + name + "' has no time dimension, so it takes no time index");

    if (shape != info.shape)
        refuse(m_groupName, "'" + name + "' was declared as " + shape_to_string(info.shape) +
                                " and was given " + shape_to_string(shape) + ".");

    std::vector<size_t> start, count;
    if (info.timeDependent)
    {
        start.push_back(*tIndex);
        count.push_back(1);
    }
    for (size_t n : shape)
    {
        start.push_back(0);
        count.push_back(n);
    }

    if (start.empty())
        info.var.putVar(flat.data());
    else
        info.var.putVar(start, count, flat.data());
}

void ModelOutput::put(std::string const &name, Eigen::Ref<const Matrix> values,
                      std::optional<size_t> tIndex)
{
    requireOpen("put values");
    VariableInfo const &info = lookup(name, "put values into");

    if (info.shape.size() > 2)
        refuse(m_groupName, "'" + name + "' has " + std::to_string(info.shape.size()) +
                                " non-time dimensions, which a matrix cannot carry. putTensor takes "
                                "any rank.");

    // The shape the caller actually handed over, read the way the variable's
    // rank says to: a vector is a vector however it is oriented, but a matrix
    // for a one-dimensional variable is not.
    std::vector<size_t> shape;
    const size_t rows = static_cast<size_t>(values.rows());
    const size_t cols = static_cast<size_t>(values.cols());
    if (info.shape.size() == 2)
        shape = {rows, cols};
    else if (info.shape.size() == 1)
    {
        if (rows != 1 && cols != 1)
            refuse(m_groupName, "'" + name + "' has one dimension and was given a " +
                                    std::to_string(rows) + " x " + std::to_string(cols) + " matrix.");
        shape = {rows * cols};
    }
    else if (rows * cols != 1)
        refuse(m_groupName, "'" + name + "' is a single value per slice and was given " +
                                std::to_string(rows * cols) + " of them.");

    // Eigen is column-major here and netCDF is row-major, so the buffer is
    // built rather than pointed at. Never a slice of an Eigen expression: the
    // values are copied out first.
    std::vector<double> flat(rows * cols);
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j)
            flat[i * cols + j] = values(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));

    putRaw(info, name, flat, shape, tIndex);
}

void ModelOutput::putTensor(std::string const &name, std::vector<double> const &values,
                            std::vector<size_t> const &shape, std::optional<size_t> tIndex)
{
    requireOpen("put values");
    VariableInfo const &info = lookup(name, "put values into");

    size_t n = 1;
    for (size_t s : shape)
        n *= s;
    if (values.size() != n)
        refuse(m_groupName, "'" + name + "' was given " + std::to_string(values.size()) +
                                " values for a shape of " + shape_to_string(shape) + ", which needs " +
                                std::to_string(n) + ".");

    putRaw(info, name, values, shape, tIndex);
}

void ModelOutput::addAttribute(std::string const &name, std::string const &value)
{
    requireOpen("add an attribute");
    if (name.empty())
        refuse(m_groupName, "an unnamed attribute");
    // The group's own two. `description` says what the group is and `label`
    // what the model's x means; a run that let a model rewrite either would
    // record something false about itself.
    if (name == "description" || name == "label")
        refuse(m_groupName, "the attribute '" + name +
                                "' is the group's own, written by MaNTA from the model's spec.");
    m_group.putAtt(name, value);
}

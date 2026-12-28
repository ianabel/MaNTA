#ifndef MODELOUTPUT_HPP
#define MODELOUTPUT_HPP

#include <Eigen/Core>
#include <Eigen/Dense>

#include "Types.hpp"

#include <netcdf>

#include <map>
#include <optional>
#include <string>
#include <vector>

class NetCDFIO;

/*
    A writer over one netCDF group, which it cannot leave.

    A geometry source already owns a group in the output file: the one named by
    its spec, holding `label`, the field DOFs and the geometry slots. This is
    how a model writes anything else of its own into it -- MEQ's psi(R, Z) at
    each slice, a flux-surface table, a convergence history -- without being
    handed the file.

    Why not the file itself (GEOMETRY-IO-PLAN.md D3): a raw NcGroup lets a
    model write outside its group, and no netCDF4.Group can be made from a C++
    NcFile handle, so the Python half of the same hook could not exist at all.
    A model that wants a format netCDF cannot hold still writes its own file;
    that is the fallback, not the first resort, because two files mean two time
    axes to keep in step by hand and a restart that knows of only one of them.

    Three things it refuses, each naming what collided and where:

      * a variable or dimension whose name is already the model's own, or is one
        of the group's existing variables -- a geometry slot or a field DOF,
        written or not. Left to netCDF this is an NcNameInUse naming ncGroup.cpp
        and neither the model nor MaNTA, which is the trap the four naming
        refusals in FieldModelSpec::validate already exist to avoid.
      * `t` and `x` as dimension names, and `description` and `label` as
        attributes: the run's own, and a model that redefined them would be
        rewriting what the file says about itself.
      * any use outside the call it was handed to. The writer is alive for the
        length of a run but usable only inside initialiseOutput, writeOutput and
        finaliseOutput, so a model that stashes it and writes at its own
        convenience is told so rather than writing into a closed file.

    `t` and `x` *as variable dimensions* are the run's own and are named as
    such: `addVariable("psi_axis", {"t"}, ...)` is a time series on the run's
    time axis, and `{"t", "x"}` is a profile on its output grid. Any other name
    must have been given to addDimension first. netCDF allows only the
    unlimited dimension to grow, and only in first position, so `t` is refused
    anywhere but first.
 */
class ModelOutput
{
public:
    /// `reservedVariables` are the names the group already holds or will hold:
    /// every geometry slot and every field DOF the model declared, whether or
    /// not this run writes it. Whether it does is configuration
    /// (GeometryOutputSlots), and a collision that only some runs reported
    /// would be worse than one no run reported.
    ModelOutput(NetCDFIO &file, std::string groupName, std::vector<std::string> reservedVariables);

    /// A dimension of the model's own, with its coordinate values, written as a
    /// variable of the same name -- the convention `AddArray` already uses and
    /// the one every netCDF reader understands as an axis.
    void addDimension(std::string const &name, std::vector<double> const &coordinate);

    /// A variable on `dims`, in that order. "t" and "x" are the run's own; any
    /// other name must have come from addDimension.
    void addVariable(std::string const &name, std::vector<std::string> const &dims,
                     std::string const &description, std::string const &units);

    /// Values for one slice of a time-dependent variable, or the whole of a
    /// time-independent one. Up to two non-time dimensions; `putTensor` has the
    /// rest. `tIndex` is required exactly when the variable has `t`.
    void put(std::string const &name, Eigen::Ref<const Matrix> values,
             std::optional<size_t> tIndex = {});

    /// The same for a variable of any rank: `values` row-major in `shape`,
    /// which must be the variable's non-time dimensions.
    void putTensor(std::string const &name, std::vector<double> const &values,
                   std::vector<size_t> const &shape, std::optional<size_t> tIndex = {});

    void addAttribute(std::string const &name, std::string const &value);

    /// The group this writes into, for an error message that wants to name it.
    std::string const &groupName() const { return m_groupName; }

    /// Makes the writer usable for one hook call and takes that back when the
    /// call returns, however it returns. Everything above throws outside one.
    class Scope
    {
    public:
        explicit Scope(ModelOutput &out) : m_out(out) { m_out.m_open = true; }
        ~Scope() { m_out.m_open = false; }
        Scope(Scope const &) = delete;
        Scope &operator=(Scope const &) = delete;

    private:
        ModelOutput &m_out;
    };

private:
    friend class Scope;

    struct VariableInfo
    {
        netCDF::NcVar var;
        bool timeDependent = false;
        // The sizes of the non-time dimensions, in order.
        std::vector<size_t> shape;
    };

    void requireOpen(char const *what) const;
    void requireUsableName(std::string const &name, char const *what);
    VariableInfo const &lookup(std::string const &name, char const *what) const;
    void putRaw(VariableInfo const &info, std::string const &name, std::vector<double> const &flat,
                std::vector<size_t> const &shape, std::optional<size_t> tIndex) const;

    NetCDFIO *m_file = nullptr;
    std::string m_groupName;
    netCDF::NcGroup m_group;
    // Every name the group's variable namespace already holds, against what
    // holds it, so a refusal can name both sides. Seeded with the model's own
    // slots and DOFs and with the run's own `t` and `x`, and added to by every
    // dimension and variable the model creates -- a dimension too, because
    // addDimension writes its coordinate as a variable of the same name.
    std::map<std::string, std::string> m_taken;
    std::map<std::string, netCDF::NcDim> m_dimensions;
    std::map<std::string, VariableInfo> m_variables;
    bool m_open = false;
};

#endif // MODELOUTPUT_HPP

#ifndef PYTRANSPORTSYSTEM_HPP
#define PYTRANSPORTSYSTEM_HPP

#include "PyIntegrator.hpp"
#include "PyState.hpp"
#include "TransportSystem.hpp"
#include "Types.hpp"
#include "extern/pybind11/include/pybind11/pybind11.h"
#include "pybind11/gil.h"
#include <algorithm>
#include <functional>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string_view>

// A case has to say what its flux and source *are*. The five derivative hooks
// used to be required alongside them, which meant a linear diffusion case had
// to write four functions returning nothing but zeros before it would run. They
// are optional now: an absent hook leaves the out-parameter as the framework
// handed it over, and the framework hands over a zeroed one (see State's
// constructor). "I did not write this derivative" and "this derivative is zero"
// are then the same statement, which is what they always were in practice.
constexpr std::array<std::pair<std::string_view, std::string_view>, 2> required_method_names = {{
    {"SigmaFn", "SigmaFn_v"}, {"Sources", "Sources_v"}}};

// Looked up, used when present, and silently zero when not.
constexpr std::array<std::string_view, 12> optional_derivative_names = {
    "dSigmaFn_du",        "dSigmaFn_dq",        "dSources_du",
    "dSources_dq",        "dSources_dsigma",    "dSources_dudot",
    "dSigmaFn_dGeometry", "dSources_dGeometry", "dAuxG_dGeometry",
    "dSigmaFn_dt",        "dSources_dt",        "dAuxG_dt"};

constexpr std::array<std::string_view, 2> required_method_names_vectorized = {
    "ComputePhysics", "ComputePhysicsDerivatives"};

// One hook at a time, over the whole batch: each of these stands in for the
// pointwise hooks beside it, and a case may write any of them and leave the
// rest pointwise. ComputePhysics and ComputePhysicsDerivatives above are all of
// them at once. The value hooks take (i, states, x, t) and return one value per
// point; the derivative hooks return a GlobalState dict, as the states arrive.
//
//   SigmaFn_v     SigmaFn
//   Sources_v     Sources
//   AuxG_v        AuxG
//   dSigma        dSigmaFn_du, dSigmaFn_dq, dSigma_dPhi
//   dSources      dSources_du, dSources_dq, dSources_dsigma, dSources_dPhi
//   AuxGPrime_v   AuxGPrime
constexpr std::array<std::string_view, 6> batched_hook_names = {
    "SigmaFn_v", "Sources_v", "AuxG_v", "dSigma", "dSources", "AuxGPrime_v"};

constexpr std::array<std::string_view, 4> required_scalar_methods = {
    "ScalarG", "ScalarGPrime", "InitialScalarDerivative", "dSources_dScalars"};

// Needed whenever nAux > 0, each in its pointwise or its batched form. A
// vectorised subclass supplies ComputePhysicsDerivatives instead and never
// reaches these.
constexpr std::array<std::pair<std::string_view, std::string_view>, 3> required_aux_methods = {{
    {"AuxGPrime", "AuxGPrime_v"}, {"dSources_dPhi", "dSources"}, {"dSigma_dPhi", "dSigma"}}};

namespace py = pybind11;

class PyTransportSystem : public TransportSystem,
                          public py::trampoline_self_life_support {
public:
  // The spec comes up from Python: a case declares its variables, scalars and
  // aux as data and passes them to super().__init__(). There is no default
  // constructor to inherit any more.
  explicit PyTransportSystem(SystemSpec spec) : TransportSystem(std::move(spec)) {}

  void initializeOverrides() {
    // name.data(), never a temporary's c_str(): every name here is a string
    // literal, so data() is null-terminated and stable, and pybind11 caches a
    // missing override keyed on the name's *pointer* -- a reused temporary
    // buffer makes one name's miss answer for the next name looked up.
    auto insert_if_present = [this](std::string_view name) {
      py::gil_scoped_acquire gil;
      py::function f = py::get_override(this, name.data());
      if (!f)
        return false;
      method_overrides.insert(std::make_pair(name, std::move(f)));
      return true;
    };
    auto present = [this](std::string_view name) {
      return optional_override(name) != nullptr;
    };

    for (const auto &name : optional_derivative_names)
      insert_if_present(name);
    for (const auto &name : batched_hook_names)
      insert_if_present(name);

    bool all_batched = true;
    for (const auto &name : required_method_names_vectorized)
      all_batched = insert_if_present(name) && all_batched;
    vectorized = all_batched;

    // A requirement is met by the pointwise hook or by its batched form.
    std::vector<std::string> missing;
    auto require = [&](std::pair<std::string_view, std::string_view> hook, std::string_view why) {
      const bool pointwise = insert_if_present(hook.first);
      if (!pointwise && !present(hook.second))
        missing.push_back(std::string(hook.first) + " (or, over the whole batch, " +
                          std::string(hook.second) + ")" + std::string(why));
    };

    if (!vectorized) {
      for (const auto &hook : required_method_names)
        require(hook, "");
      // These used to be inserted unconditionally, including when
      // py::get_override returned an empty function -- and the call sites then
      // invoked it. A Python subclass that set nAux = 1 and forgot AuxGPrime
      // therefore *segfaulted* partway through the first Jacobian evaluation,
      // with nothing naming the missing method.
      if (nAux > 0)
        for (const auto &hook : required_aux_methods)
          require(hook, " -- required because this case sets nAux > 0");
    } else if (nAux > 0) {
      for (const auto &hook : required_aux_methods)
        insert_if_present(hook.first);
    }

    if (!missing.empty()) {
      std::string error_message = "The Python transport system subclass is missing:\n";
      for (const auto &m : missing)
        error_message += "  " + m + "\n";
      error_message += "Write each, pointwise or over the whole batch, or implement "
                       "ComputePhysics and ComputePhysicsDerivatives to supply them all "
                       "at once.\n";
      throw std::runtime_error(error_message);
    }

    if (nScalars > 0) {
      std::vector<std::string_view> missing_scalar_method;
      for (const auto &method_name : required_scalar_methods) {
        // A vectorised case's ComputePhysicsDerivatives carries dS/dmu per
        // point in its source dicts' "Scalars", and the solver asks the
        // pointwise hook only where that block is empty -- so there it is
        // optional, and dSources_dScalars below says what is missing if it is
        // ever reached absent.
        const bool optional = vectorized && method_name == "dSources_dScalars";
        if (!insert_if_present(method_name) && !optional)
          missing_scalar_method.push_back(method_name);
      }
      if (!missing_scalar_method.empty()) {
        std::string error_message = "The following required scalar methods are "
                                    "missing in the Python subclass:\n";
        for (const auto &method_name : missing_scalar_method)
          error_message += std::string(method_name) + "\n";
        throw std::runtime_error(error_message);
      }
    }

    initialized = true;
  }

  // A batched derivative hook's dict, into the solver's block -- pre-sized and
  // zeroed -- one slice at a time with its shape checked. GlobalState's own
  // assignment checks nothing, and a slice of the wrong shape would otherwise
  // resize the solver's block under it. An empty slice is a zero one: the dict
  // has to carry every key (the caster reads them all), but a case need not
  // build a block of zeros it has no entries for.
  static void assignBatched(GlobalStateDerivative &out, GlobalStateDerivative const &in,
                            std::string_view hook) {
    auto put = [&](Matrix &dst, Matrix const &src, const char *slice) {
      if (src.size() == 0)
        return;
      if (src.rows() != dst.rows() || src.cols() != dst.cols())
        throw std::runtime_error(std::string(hook) + " returned \"" + slice + "\" of shape (" +
                                 std::to_string(src.cols()) + ", " + std::to_string(src.rows()) +
                                 "); it must be (" + std::to_string(dst.cols()) + ", " +
                                 std::to_string(dst.rows()) + "), (points, variables) like the states.");
      dst = src;
    };
    put(out.Variable(), in.Variable(), "Variable");
    put(out.Derivative(), in.Derivative(), "Derivative");
    put(out.Flux(), in.Flux(), "Flux");
    put(out.Aux(), in.Aux(), "Aux");
    // The per-point dS/dmu, when the dict carries it, (points, nScalars). Not
    // through put: the solver's block is born empty rather than pre-sized, so
    // it is checked against the variables' point count instead.
    if (in.hasScalarDerivatives()) {
      if (in.Scalars().cols() != out.Variable().cols())
        throw std::runtime_error(std::string(hook) + " returned per-point \"Scalars\" for " +
                                 std::to_string(in.Scalars().cols()) + " points; it must be (" +
                                 std::to_string(out.Variable().cols()) +
                                 ", nScalars), (points, scalars) like the states.");
      out.Scalars() = in.Scalars();
    }
  }

  /// The declared outputs of one kind, in declaration order within that kind.
  std::vector<std::string> outputNames(OutputKind kind) const {
    std::vector<std::string> names;
    for (auto const &o : outputs())
      if (o.kind == kind)
        names.push_back(o.name);
    return names;
  }

  /// The same, for an error message.
  std::string namesOf(OutputKind kind) const {
    std::string out;
    for (auto const &name : outputNames(kind))
      out += (out.empty() ? "" : ", ") + name;
    return out;
  }

  /// Exactly these keys and no others, naming the first one that is wrong.
  static void requireExactly(py::dict const &d, std::vector<std::string> const &wanted,
                             char const *hook, char const *what) {
    auto listed = [&] {
      std::string out;
      for (auto const &name : wanted)
        out += (out.empty() ? "" : ", ") + name;
      return out.empty() ? std::string("none") : out;
    };
    for (auto const &item : d) {
      std::string key = py::cast<std::string>(py::str(item.first));
      if (std::find(wanted.begin(), wanted.end(), key) == wanted.end())
        throw std::runtime_error(std::string(hook) + " returned \"" + key +
                                 "\", which this case does not declare as an " + what +
                                 ". It declares: " + listed() + ".");
    }
    for (auto const &name : wanted)
      if (!d.contains(py::str(name)))
        throw std::runtime_error(std::string(hook) + " returned no \"" + name +
                                 "\", which this case declares as an " + what +
                                 ". It must return exactly: " + listed() + ".");
  }

  // A batched value hook's result, checked for one value per point.
  /// A (nPoints, n) block from Python as the solver's (n, nPoints). A 1-D
  /// array is taken as (nPoints, 1), which is what a one-variable case writes
  /// without thinking about it; anything else is a shape error naming both.
  static Matrix blockFromPython(py::handle h, Index nPoints, Index n, char const *key) {
    auto a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(h);
    if (!a)
      throw std::runtime_error(std::string("InitialState's \"") + key +
                               "\" is not an array of numbers.");
    const Index rows = a.ndim() >= 1 ? static_cast<Index>(a.shape(0)) : 1;
    const Index cols = a.ndim() == 2 ? static_cast<Index>(a.shape(1)) : 1;
    if (a.ndim() > 2 || rows != nPoints || cols != n)
      throw std::runtime_error(
          std::string("InitialState returned \"") + key + "\" with shape " +
          std::to_string(rows) + (a.ndim() == 2 ? "x" + std::to_string(cols) : "") +
          ", and it is asked for (" + std::to_string(nPoints) + ", " +
          std::to_string(n) + ") -- one row per point, one column per unknown.");
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
        m(a.data(), rows, cols);
    return m.transpose();
  }

  static Values batchedValues(py::object const &result, Index nPoints, std::string_view hook) {
    Values v = result.cast<Values>();
    if (v.size() != nPoints)
      throw std::runtime_error(std::string(hook) + " returned " + std::to_string(v.size()) +
                               " values for " + std::to_string(nPoints) + " points.");
    return v;
  }

  /// Look up a Python override, failing with its name rather than crashing.
  ///
  /// `method_overrides[name]` default-constructs an empty py::function for a
  /// key that was never inserted, and calling that dereferences null.
  /// Wrap a State so Python sees named, name-indexable fields rather than a
  /// dict of five arrays. Non-owning, so this must not outlive the call.
  ///
  /// const_cast because the hooks take `const State &` but the view is also
  /// what an out-parameter is filled through; nothing writes to a field of a
  /// state passed as input.
  StateView view(const State &s) const {
    return StateView(const_cast<State &>(s), spec(), &geometrySlotNames());
  }

  /// Wrap a boundary datum's geometry so Python indexes it by slot name.
  ///
  /// Read-only, unlike `view` above: this is a column of the solver's
  /// boundaryGeometry, handed over to be read, and nothing fills an
  /// out-parameter through it.
  StateField geometryView(GeometryView g) const {
    return StateField::readOnlyView(g, &geometrySlotNames());
  }

  /// The override, or nullptr if the subclass did not provide one.
  ///
  /// For hooks where not writing one is a legitimate answer -- a derivative
  /// block that is identically zero -- as opposed to override_for below, which
  /// insists.
  py::function const *optional_override(std::string_view name) const {
    auto it = method_overrides.find(name);
    if (it == method_overrides.end() || !it->second)
      return nullptr;
    return &it->second;
  }

  py::function const &override_for(std::string_view name) const {
    auto it = method_overrides.find(name);
    if (it == method_overrides.end() || !it->second)
      throw std::runtime_error(
          "MaNTA needs the Python method \"" + std::string(name) +
          "\", but the transport system subclass does not provide it.");
    return it->second;
  }

  // The coefficient of du/dt. Optional, like the two below: PYBIND11_OVERRIDE
  // falls back to the base implementation when a subclass does not define it, and
  // the base returns 1.0 -- so a case that says nothing gets the equation it
  // expects, and initializeOverrides deliberately does not require it.
  //
  // Not routed through override_for, which *throws* when a method is absent. That
  // is right for a hook MaNTA cannot proceed without and wrong for one with a
  // default.
  Value aFn(Index i, Position x) override {
    PYBIND11_OVERRIDE(Value, TransportSystem, aFn, i, x);
  };
  // Optional in the same way: absent, the base does nothing. The plan crosses
  // as a copy, so a case may keep it beyond the call.
  void prepareEvaluation(EvaluationPlan const &plan) override {
    PYBIND11_OVERRIDE(void, TransportSystem, prepareEvaluation, plan);
  };
  Value LowerBoundary(Index i, Time t) const override {
    PYBIND11_OVERRIDE(Value, TransportSystem, LowerBoundary, i, t);
  };
  Value UpperBoundary(Index i, Time t) const override {
    PYBIND11_OVERRIDE(Value, TransportSystem, UpperBoundary, i, t);
  };
  // Optional, zero when absent, like the base.
  Value dLowerBoundary_dt(Index i, Time t) const override {
    PYBIND11_OVERRIDE(Value, TransportSystem, dLowerBoundary_dt, i, t);
  };
  Value dUpperBoundary_dt(Index i, Time t) const override {
    PYBIND11_OVERRIDE(Value, TransportSystem, dUpperBoundary_dt, i, t);
  };

  /*
      The same datum, handed the geometry at its own face.

      Not PYBIND11_OVERRIDE, for the argument rather than the control flow: the
      geometry crosses as a *named* read-only view, so a Python case writes
      g["Vprime"] the way a physics hook writes state.geom["Vprime"], and the
      macro would hand over a bare array with the slot names lost. The control
      flow is the macro's: no override, and the base runs -- which forwards to
      LowerBoundary / UpperBoundary, themselves trampolines, so a case that
      overrides only the old pair is reached through the default and a case
      that knows nothing about geometry is untouched.

      One hook with a side rather than a Lower/Upper pair, for the reason
      TransportSystem.hpp gives: arity cannot tell the two apart from Python,
      and manta.jax's decorated methods defeat `inspect`.

      The view is empty unless the case declares boundaryReadsGeometry and a
      model is attached, so an override checks len(g) before it indexes.
  */
  Value BoundaryValue(Index i, BoundarySide side, Time t, GeometryView g) const override {
    py::gil_scoped_acquire gil;
    py::function f = py::get_override(this, "BoundaryValue");
    if (!f)
      return TransportSystem::BoundaryValue(i, side, t, g);
    try {
      return f(i, side, t, geometryView(g)).cast<Value>();
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string("Error occurred when trying to calculate BoundaryValue: ") + e.what());
    }
  }

  Value dBoundaryValue_dt(Index i, BoundarySide side, Time t, GeometryView g) const override {
    py::gil_scoped_acquire gil;
    py::function f = py::get_override(this, "dBoundaryValue_dt");
    if (!f)
      return TransportSystem::dBoundaryValue_dt(i, side, t, g);
    try {
      return f(i, side, t, geometryView(g)).cast<Value>();
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string("Error occurred when trying to calculate dBoundaryValue_dt: ") + e.what());
    }
  }

  // Returns rather than fills, like the other three d*_dGeometry hooks: one
  // row of nGeometry. Absent means identically zero, and `out` arrives zeroed,
  // so the base does nothing and so does this.
  void dBoundaryValue_dGeometry(Index i, BoundarySide side, VectorRef out, Time t,
                                GeometryView g) const override {
    py::gil_scoped_acquire gil;
    py::function f = py::get_override(this, "dBoundaryValue_dGeometry");
    if (!f)
      return;
    try {
      Values v = f(i, side, t, geometryView(g)).cast<Values>();
      if (v.size() != out.size())
        throw std::runtime_error("returned " + std::to_string(v.size()) +
                                 " entries, not one per geometry slot (" +
                                 std::to_string(out.size()) + ")");
      out = v;
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string("Error occurred when trying to calculate dBoundaryValue_dGeometry: ") +
          e.what());
    }
  }

  // ---- the declared outputs ------------------------------------------
  //
  // Both hooks return a dict keyed by output name, where the C++ ones fill a
  // row of a matrix or an entry of a vector indexed by position within the
  // kind. Deliberately: a declared output nobody computed is *written*, as
  // zero, and nothing downstream can tell that from a computed zero. Keyed by
  // name, a missing or misspelt output is an error naming it, at the first
  // written slice, which is the only place the mistake is visible at all.
  //
  // Not PYBIND11_OVERRIDE for the same reason as the boundary data: the
  // out-parameter and the return value are different things here, and the
  // absence of an override is not "fall through to the base" but "the case
  // declared outputs and wrote no hook", which is a mistake rather than a
  // default.
  void ComputeOutputs(MatrixRef out, GlobalState const &states,
                      std::vector<Position> const &points, Time t) const override {
    py::gil_scoped_acquire gil;
    py::function f = py::get_override(this, "ComputeOutputs");
    if (!f)
      throw std::runtime_error(
          "This case declares " + std::to_string(numOutputProfiles()) +
          " output profile(s) (" + namesOf(OutputKind::Profile) +
          ") and defines no ComputeOutputs(states, points, t). Write it, "
          "returning {name: one value per point}, or drop the declarations: an "
          "output nobody computes is written as zero, and nothing says so.");

    py::dict d = f(states, points, t).cast<py::dict>();
    std::vector<std::string> wanted = outputNames(OutputKind::Profile);
    requireExactly(d, wanted, "ComputeOutputs", "output profile");

    for (size_t o = 0; o < wanted.size(); ++o) {
      Values v = d[py::str(wanted[o])].cast<Values>();
      if (static_cast<size_t>(v.size()) != points.size())
        throw std::runtime_error("ComputeOutputs returned " + std::to_string(v.size()) +
                                 " values for \"" + wanted[o] + "\" and was given " +
                                 std::to_string(points.size()) + " points.");
      out.row(static_cast<Index>(o)) = v.transpose();
    }
  }

  void ComputeOutputTotals(VectorRef out, GlobalState const &states,
                           std::vector<Position> const &points, Values const &weights,
                           Matrix const &phiBoundary, Time t) const override {
    py::gil_scoped_acquire gil;
    py::function f = py::get_override(this, "ComputeOutputTotals");
    if (!f)
      throw std::runtime_error(
          "This case declares " + std::to_string(numOutputTotals()) + " output total(s) (" +
          namesOf(OutputKind::Total) +
          ") and defines no ComputeOutputTotals(states, points, weights, "
          "phi_boundary, t). Write it, returning {name: one number}, or drop the "
          "declarations: a total nobody computes is written as zero, and nothing "
          "says so.");

    py::dict d = f(states, points, weights, phiBoundary, t).cast<py::dict>();
    std::vector<std::string> wanted = outputNames(OutputKind::Total);
    requireExactly(d, wanted, "ComputeOutputTotals", "output total");

    for (size_t o = 0; o < wanted.size(); ++o)
      out(static_cast<Index>(o)) = d[py::str(wanted[o])].cast<Value>();
  }

  // ---- the initial state formed from the geometry (D5) ------------------
  //
  // All three are optional, and each falls back to the C++ base rather than
  // being demanded: a case that does not set initialStateReadsGeometry never
  // reaches them, and one that does may still want the base's answer for a
  // stage it has nothing to say about. The flag is what opts in; these are
  // what it opts into.

  InitialProfiles InitialProfilesAt(std::vector<Position> const &points,
                                    Time t0) const override {
    py::gil_scoped_acquire gil;
    py::function f = py::get_override(this, "InitialProfilesAt");
    if (!f)
      return TransportSystem::InitialProfilesAt(points, t0);

    py::dict d = f(points, t0).cast<py::dict>();
    InitialProfiles out;
    out.values.setZero(static_cast<Index>(d.size()), static_cast<Index>(points.size()));
    Index row = 0;
    for (auto const &item : d) {
      std::string name = py::cast<std::string>(py::str(item.first));
      Values v = py::cast<Values>(py::reinterpret_borrow<py::object>(item.second));
      if (static_cast<size_t>(v.size()) != points.size())
        throw std::runtime_error(
            "InitialProfilesAt returned " + std::to_string(v.size()) +
            " values for the profile '" + name + "', and it was asked at " +
            std::to_string(points.size()) + " points.");
      out.names.push_back(std::move(name));
      out.values.row(row++) = v.transpose();
    }
    return out;
  }

  void InitialState(GlobalState &out, GlobalState const &at,
                    std::vector<Position> const &points, Time t0) const override {
    py::gil_scoped_acquire gil;
    py::function f = py::get_override(this, "InitialState");
    if (!f) {
      TransportSystem::InitialState(out, at, points, t0);
      return;
    }

    py::dict d = f(at, points, t0).cast<py::dict>();
    const Index n = static_cast<Index>(points.size());

    // Required, because there is no sensible default: leaving it alone is a
    // zero initial condition, which a solve accepts and reports as an answer.
    if (!d.contains("Variable") || d["Variable"].is_none())
      throw std::runtime_error(
          "InitialState returned no \"Variable\". It is the state at the basis "
          "nodes and has no default -- the alternative is a zero initial "
          "condition, which solves and is wrong.");
    out.Variable() = blockFromPython(d["Variable"], n, nVars, "Variable");

    // Required when the case has auxiliary variables, for the same reason:
    // phi is an unknown of the system and a zero guess is a guess.
    if (nAux > 0) {
      if (!d.contains("Aux") || d["Aux"].is_none())
        throw std::runtime_error(
            "InitialState returned no \"Aux\", and this case has " +
            std::to_string(nAux) +
            " auxiliary variable(s). They are unknowns of the system, so "
            "leaving them zero is a guess the case did not make.");
      out.Aux() = blockFromPython(d["Aux"], n, nAux, "Aux");
    }

    // Optional, and the absence is the signal: MaNTA then takes q0 from the
    // derivative of the interpolated u0, which is what a case whose u0 is a
    // product of the geometry wants and cannot easily write.
    if (d.contains("Derivative") && !d["Derivative"].is_none())
      out.useDerivative() = blockFromPython(d["Derivative"], n, nVars, "Derivative");
  }

  Value InitialScalarValueFromState(Index s, GlobalState const &at,
                                    std::vector<Position> const &points,
                                    Vector const &weights, Time t0) const override {
    py::gil_scoped_acquire gil;
    py::function f = py::get_override(this, "InitialScalarValueFromState");
    if (!f)
      return TransportSystem::InitialScalarValueFromState(s, at, points, weights, t0);
    return f(s, at, points, weights, t0).cast<Value>();
  }

  // A general end's hook rows. In Python they return rather than fill: the rows
  // as one array of nVars, and the derivatives as a dict whose "lambda", "q",
  // "sigma" and "aux" entries are the four blocks of BoundaryRowJacobian, an
  // absent entry being zero. Without an override the base throws, naming the
  // hook, as it does for a C++ case.
  void BoundaryRows(BoundarySide side, State const &face, Time t, VectorRef out) override {
    rowsFromPython("BoundaryRows", side, face, t, out);
  }
  void dBoundaryRows_dt(BoundarySide side, State const &face, Time t, VectorRef out) override {
    rowsFromPython("dBoundaryRows_dt", side, face, t, out);
  }
  void dBoundaryRows(BoundarySide side, State const &face, Time t, BoundaryRowJacobian &out) override {
    py::gil_scoped_acquire gil;
    py::function f = py::get_override(this, "dBoundaryRows");
    if (!f) {
      TransportSystem::dBoundaryRows(side, face, t, out);
      return;
    }
    try {
      py::dict blocks = f(side, view(face), t).cast<py::dict>();
      auto take = [&](char const *key, Matrix &block) {
        if (!blocks.contains(key))
          return;
        Matrix m = blocks[key].cast<Matrix>();
        if (m.rows() != block.rows() || m.cols() != block.cols())
          throw std::runtime_error(std::string("block \"") + key + "\" is " + std::to_string(m.rows()) + " x " +
                                   std::to_string(m.cols()) + ", not " + std::to_string(block.rows()) + " x " +
                                   std::to_string(block.cols()));
        block = m;
      };
      take("lambda", out.lambda);
      take("q", out.q);
      take("sigma", out.sigma);
      take("aux", out.aux);
    } catch (const std::exception &e) {
      throw std::runtime_error(std::string("Error occurred when trying to calculate dBoundaryRows: ") + e.what());
    }
  }

private:
  void rowsFromPython(char const *hook, BoundarySide side, State const &face, Time t, VectorRef out) {
    py::gil_scoped_acquire gil;
    py::function f = py::get_override(this, hook);
    if (!f) {
      if (std::string_view(hook) == "BoundaryRows")
        TransportSystem::BoundaryRows(side, face, t, out);
      else
        TransportSystem::dBoundaryRows_dt(side, face, t, out);
      return;
    }
    try {
      Vector v = f(side, view(face), t).cast<Vector>();
      if (v.size() != out.size())
        throw std::runtime_error("returned " + std::to_string(v.size()) + " rows, not one per variable (" +
                                 std::to_string(out.size()) + ")");
      out = v;
    } catch (const std::exception &e) {
      throw std::runtime_error(std::string("Error occurred when trying to calculate ") + hook + ": " + e.what());
    }
  }

public:

  // The explicit time derivatives of the pointwise hooks. Absent means
  // identically zero, which is the base's answer too.
  Value timeDerivative(std::string_view name, Index i, const State &s, Position x, Time t) {
    if (!initialized)
      initializeOverrides();
    try {
      py::gil_scoped_acquire gil;
      if (auto *f = optional_override(name))
        return (*f)(i, view(s), x, t).cast<Value>();
      return 0.0;
    } catch (const std::exception &e) {
      throw std::runtime_error("Error occurred when trying to calculate " + std::string(name) + ": " +
                               e.what());
    }
  }
  Value dSigmaFn_dt(Index i, const State &s, Position x, Time t) override {
    return timeDerivative("dSigmaFn_dt", i, s, x, t);
  }
  Value dSources_dt(Index i, const State &s, Position x, Time t) override {
    return timeDerivative("dSources_dt", i, s, x, t);
  }
  Value dAuxG_dt(Index i, const State &s, Position x, Time t) override {
    return timeDerivative("dAuxG_dt", i, s, x, t);
  }

  PhysicsOutput ComputePhysics(GlobalState const &states,
                               std::vector<Position> const &abscissae,
                               Time time) override {
    py::gil_scoped_acquire gil;
    py::function _override = py::get_override(this, "ComputePhysics");

    if (!_override)
      return TransportSystem::ComputePhysics(states, abscissae, time);
    PhysicsOutput out =
        _override(states, abscissae, time).cast<PhysicsOutput>();
    m_sourceCache.resize(nVars);
    for (Index var = 0; var < nVars; ++var)
      m_sourceCache[var] = out[1][var];
    return out;
  }
  void ComputePhysicsDerivatives(
      std::array<std::reference_wrapper<GlobalDerivativeArray>, NPHYSICS_FUNCTIONS>
          &&out,
      GlobalState const &states, std::vector<Position> const &abscissae,
      Time time) override {
    py::gil_scoped_acquire gil;
    py::function _override =
        py::get_override(this, "ComputePhysicsDerivatives");

    if (!_override) {
      TransportSystem::ComputePhysicsDerivatives(std::move(out), states,
                                                 abscissae, time);
      return;
    }
    // Derivatives, so each dict may carry its scalars per point: "Scalars" of
    // shape (points, nScalars) is the source's dS/dmu at every node, which the
    // solver then takes from here rather than asking dSources_dScalars. The
    // 1-D "Scalars" every dict used to carry is read as "not supplied".
    std::array<std::vector<GlobalStateDerivative>, NPHYSICS_FUNCTIONS> temp =
        _override(states, abscissae, time)
            .cast<std::array<std::vector<GlobalStateDerivative>, NPHYSICS_FUNCTIONS>>();

    GlobalDerivativeArray &dflux = out[0];
    GlobalDerivativeArray &dsource = out[1];
    GlobalDerivativeArray &daux = out[2];

    for (Index var = 0; var < nVars; ++var) {
      dflux[var] = temp[0][var];
      dsource[var] = temp[1][var];
    }
    for (Index aux = 0; aux < nAux; ++aux) {
      daux[aux] = temp[2][aux];
    }
  }
  // The batched dS/d(udot), for a case that took the vectorised path. A
  // separate call rather than a fourth entry in ComputePhysicsDerivatives, for
  // the reason TransportSystem.hpp gives: that array's width is part of the
  // interface, and widening it would break every vectorised case in existence.
  //
  // The Python side returns one GlobalState dict per variable and puts
  // dS_i/d(udot_j) in its "Variable" slice, which is where the C++ default
  // writes it too -- the block has the shape dS_i/du_j has and lands in the
  // same place, one factor of alpha apart. Without an override this falls
  // through to the base, which loops over the pointwise dSources_dudot, so a
  // vectorised case that supplies neither gets the zero block and the
  // "declared but zero" warning the solver prints at startup.
  void ComputeSourceTimeDerivatives(GlobalDerivativeArray &out,
                                    GlobalState const &states,
                                    std::vector<Position> const &abscissae,
                                    Time time) override {
    py::gil_scoped_acquire gil;
    py::function _override =
        py::get_override(this, "ComputeSourceTimeDerivatives");

    if (!_override) {
      TransportSystem::ComputeSourceTimeDerivatives(out, states, abscissae,
                                                    time);
      return;
    }

    auto temp =
        _override(states, abscissae, time).cast<std::vector<GlobalStateDerivative>>();

    if (static_cast<Index>(temp.size()) != nVars)
      throw std::runtime_error(
          "ComputeSourceTimeDerivatives returned " +
          std::to_string(temp.size()) + " entries for " +
          std::to_string(nVars) +
          " variables. It must return one GlobalState per variable, in order, "
          "whatever the spec's sourceReadsTimeDerivatives flags say -- the "
          "ones that declare nothing are simply zero.");

    for (Index var = 0; var < nVars; ++var)
      out[var] = temp[var];
  }

  Value SigmaFn(Index i, const State &s, Position x, Time t) override {
    if (!initialized)
      initializeOverrides();
    try {
      py::gil_scoped_acquire gil;
      return override_for("SigmaFn")(i, view(s), x, t).cast<Value>();
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string("Error occurred when trying to calculate SigmaFn: ") +
          e.what());
    }
  };
  Values SigmaFn(Index i, GlobalState const &states,
                 std::vector<Position> const &abscissae, Time time) override {
    if (!initialized)
      initializeOverrides();
    try {
      py::gil_scoped_acquire gil;
      if (auto *f = optional_override("SigmaFn_v"))
        return batchedValues((*f)(i, states, abscissae, time), states.size(), "SigmaFn_v");
      return TransportSystem::SigmaFn(i, states, abscissae, time); // the pointwise hook, point by point
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string("Error occurred when trying to calculate SigmaFn: ") +
          e.what());
    }
  };

  Value Sources(Index i, const State &s, Position x, Time t) override {
    if (!initialized)
      initializeOverrides();

    try {
      py::gil_scoped_acquire gil;
      return override_for("Sources")(i, view(s), x, t).cast<Value>();
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string("Error occurred when trying to calculate Sources: ") +
          e.what());
    }
  };

  Values Sources(Index i, GlobalState const &states,
                 std::vector<Position> const &abscissae, Time time) override {
    if (!initialized)
      initializeOverrides();

    try {
      py::gil_scoped_acquire gil;
      if (auto *f = optional_override("Sources_v"))
        return batchedValues((*f)(i, states, abscissae, time), states.size(), "Sources_v");
      return TransportSystem::Sources(i, states, abscissae, time); // the pointwise hook, point by point
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string("Error occurred when trying to calculate Sources: ") +
          e.what());
    }
  };

  void dSigmaFn_du(Index i, VectorRef out, const State &s, Position x,
                   Time t) override {
    if (!initialized)
      initializeOverrides();

    try {
      py::gil_scoped_acquire gil;
      // Absent means identically zero, and out arrives zeroed.
      if (auto *f = optional_override("dSigmaFn_du"))
        out = (*f)(i, view(s), x, t).cast<Values>();
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string("Error occurred when trying to calculate dSigmaFn_du: ") +
          e.what());
    }
  };
  void dSigmaFn_dq(Index i, VectorRef out, const State &s, Position x,
                   Time t) override {
    if (!initialized)
      initializeOverrides();
    try {
      py::gil_scoped_acquire gil;
      // Absent means identically zero, and out arrives zeroed.
      if (auto *f = optional_override("dSigmaFn_dq"))
        out = (*f)(i, view(s), x, t).cast<Values>();
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string("Error occurred when trying to calculate dSigmaFn_dq: ") +
          e.what());
    }
  };

  void dSources_du(Index i, VectorRef v, const State &s, Position x,
                   Time t) override {
    if (!initialized)
      initializeOverrides();

    try {
      py::gil_scoped_acquire gil;
      // Absent means identically zero, and v arrives zeroed.
      if (auto *f = optional_override("dSources_du"))
        v = (*f)(i, view(s), x, t).cast<Values>();
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string("Error occurred when trying to calculate dSources_du: ") +
          e.what());
    }
  };

  // Only ever called for a variable whose spec sets
  // source_reads_time_derivatives, so a case that reads `state.udot` in Sources
  // and forgets this gets a Jacobian one term short -- which the solver warns
  // about at startup rather than leaving to be found in the iteration counts.
  void dSources_dudot(Index i, VectorRef v, const State &s, Position x,
                      Time t) override {
    if (!initialized)
      initializeOverrides();

    try {
      py::gil_scoped_acquire gil;
      // Absent means identically zero, and v arrives zeroed.
      if (auto *f = optional_override("dSources_dudot"))
        v = (*f)(i, view(s), x, t).cast<Values>();
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string(
              "Error occurred when trying to calculate dSources_dudot: ") +
          e.what());
    }
  };

  void dSources_dq(Index i, VectorRef v, const State &s, Position x,
                   Time t) override {
    if (!initialized)
      initializeOverrides();

    try {
      py::gil_scoped_acquire gil;
      // Absent means identically zero, and v arrives zeroed.
      if (auto *f = optional_override("dSources_dq"))
        v = (*f)(i, view(s), x, t).cast<Values>();
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string("Error occurred when trying to calculate dSources_dq: ") +
          e.what());
    }
  };

  void dSources_dsigma(Index i, VectorRef v, const State &s, Position x,
                       Time t) override {
    if (!initialized)
      initializeOverrides();
    try {
      py::gil_scoped_acquire gil;
      // Absent means identically zero, and v arrives zeroed.
      if (auto *f = optional_override("dSources_dsigma"))
        v = (*f)(i, view(s), x, t).cast<Values>();
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string(
              "Error occurred when trying to calculate dSources_dsigma: ") +
          e.what());
    }
  };

  void dSigmaFn_dGeometry(Index i, VectorRef v, const State &s, Position x,
                         Time t) override {
    if (!initialized)
      initializeOverrides();
    try {
      py::gil_scoped_acquire gil;
      // Absent means identically zero, and v arrives zeroed.
      if (auto *f = optional_override("dSigmaFn_dGeometry"))
        v = (*f)(i, view(s), x, t).cast<Values>();
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string(
              "Error occurred when trying to calculate dSigmaFn_dGeometry: ") +
          e.what());
    }
  };

  void dSources_dGeometry(Index i, VectorRef v, const State &s, Position x,
                          Time t) override {
    if (!initialized)
      initializeOverrides();
    try {
      py::gil_scoped_acquire gil;
      // Absent means identically zero, and v arrives zeroed.
      if (auto *f = optional_override("dSources_dGeometry"))
        v = (*f)(i, view(s), x, t).cast<Values>();
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string(
              "Error occurred when trying to calculate dSources_dGeometry: ") +
          e.what());
    }
  };

  void dAuxG_dGeometry(Index i, VectorRef v, const State &s, Position x,
                       Time t) override {
    if (!initialized)
      initializeOverrides();
    try {
      py::gil_scoped_acquire gil;
      // Absent means identically zero, and v arrives zeroed.
      if (auto *f = optional_override("dAuxG_dGeometry"))
        v = (*f)(i, view(s), x, t).cast<Values>();
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string(
              "Error occurred when trying to calculate dAuxG_dGeometry: ") +
          e.what());
    }
  };

  void dSigma(Index i, GlobalStateDerivative &out, GlobalState const &states,
              std::vector<Position> const &abscissae, Time time) override {
    if (!initialized)
      initializeOverrides();
    try {
      py::gil_scoped_acquire gil;
      if (auto *f = optional_override("dSigma")) {
        assignBatched(out, (*f)(i, states, abscissae, time).cast<GlobalStateDerivative>(), "dSigma");
        return;
      }
      TransportSystem::dSigma(i, out, states, abscissae, time); // the pointwise hooks
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string("Error occurred when trying to calculate dSigma: ") +
          e.what());
    }
  };

  void dSources(Index i, GlobalStateDerivative &out, GlobalState const &states,
                std::vector<Position> const &abscissae, Time time) override {
    if (!initialized)
      initializeOverrides();
    try {
      py::gil_scoped_acquire gil;
      if (auto *f = optional_override("dSources")) {
        assignBatched(out, (*f)(i, states, abscissae, time).cast<GlobalStateDerivative>(), "dSources");
        return;
      }
      TransportSystem::dSources(i, out, states, abscissae, time); // the pointwise hooks
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string("Error occurred when trying to calculate dSources: ") +
          e.what());
    }
  };

  // Finally one has to provide initial conditions for u & q
  Value InitialValue(Index i, Position x) const override {
    PYBIND11_OVERRIDE_PURE(Value, TransportSystem, InitialValue, i, x);
  };

  Value InitialDerivative(Index i, Position x) const override {
    PYBIND11_OVERRIDE_PURE(Value, TransportSystem, InitialDerivative, i, x);
  };

  Value InitialAuxValue(Index i, Position x) const override {
    PYBIND11_OVERRIDE(Value, TransportSystem, InitialAuxValue, i, x);
  }

  Values AuxG(Index i, GlobalState const &states,
              std::vector<Position> const &abscissae, Time time) override {
    if (!initialized)
      initializeOverrides();
    try {
      py::gil_scoped_acquire gil;
      if (auto *f = optional_override("AuxG_v"))
        return batchedValues((*f)(i, states, abscissae, time), states.size(), "AuxG_v");
      return TransportSystem::AuxG(i, states, abscissae, time); // the pointwise hook, point by point
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string("Error occurred when trying to calculate AuxG_v: ") +
          e.what());
    }
  }

  Value AuxG(Index i, const State &s, Position x, Time t) override {
    if (nAux <= 0)
      throw std::runtime_error("AuxG called with nAux <= 0");

    // Explicit rather than PYBIND11_OVERRIDE_PURE, which would pass the State
    // through the type caster instead of as a named view.
    py::gil_scoped_acquire gil;
    py::function f = py::get_override(this, "AuxG");
    if (!f)
      throw std::runtime_error(
          "This physics case declares auxiliary variables, so it must implement AuxG.");
    return f(i, view(s), x, t).cast<Value>();
  }

  void AuxGPrime(Index i, GlobalStateDerivative &out, GlobalState const &states,
                 std::vector<Position> const &abscissae, Time time) override {
    if (!initialized)
      initializeOverrides();
    try {
      py::gil_scoped_acquire gil;
      if (auto *f = optional_override("AuxGPrime_v")) {
        assignBatched(out, (*f)(i, states, abscissae, time).cast<GlobalStateDerivative>(), "AuxGPrime_v");
        return;
      }
      TransportSystem::AuxGPrime(i, out, states, abscissae, time); // the pointwise hook
    } catch (const std::exception &e) {
      throw std::runtime_error(
          std::string("Error occurred when trying to calculate AuxGPrime: ") +
          e.what());
    }
  }
  void AuxGPrime(Index i, State &out, const State &s, Position x,
                 Time t) override {
    if (!initialized)
      initializeOverrides();
    py::gil_scoped_acquire gil;
    // The out-parameter is passed and filled rather than returned: a StateView
    // is a window onto solver memory and cannot be constructed from Python, and
    // `out` already arrives zeroed so a hook writes only its nonzero entries.
    override_for("AuxGPrime")(i, view(out), view(s), x, t);
  }

  void dSources_dPhi(Index i, VectorRef v, const State &s, Position x,
                     Time t) override {
    if (nAux == 0) {
      v.setZero();
      return;
    }
    if (!initialized)
      initializeOverrides();
    py::gil_scoped_acquire gil;
    v = override_for("dSources_dPhi")(i, view(s), x, t).cast<Values>();
  }

  void dSigma_dPhi(Index i, VectorRef v, const State &s, Position x,
                   Time t) override {
    if (nAux == 0) {
      v.setZero();
      return;
    }
    if (!initialized)
      initializeOverrides();
    py::gil_scoped_acquire gil;
    v = override_for("dSigma_dPhi")(i, view(s), x, t).cast<Values>();
  }

  Value InitialScalarValue(Index s) const override {

    if (nScalars > 0) {
      PYBIND11_OVERRIDE_PURE(Value, TransportSystem, InitialScalarValue, s);
    } else {
      throw std::runtime_error("InitialScalarValue called with nScalars <= 0"); 
    }

    throw std::runtime_error("Control reached beyond PYBIND11_OVERRIDE_PURE. This should never happen");
  }

  // The four-argument overload, so that the state carries the geometry at the
  // basis nodes, as ScalarG's does; the Python hook's signature is unchanged.
  Value InitialScalarDerivative(Index s, const DGSoln &y, const DGSoln &dydt,
                                Time t) const override {

    py::gil_scoped_acquire gil;
    py::function _override = py::get_override(this, "InitialScalarDerivative");

    GlobalState state = nodalStates(y, t);
    GlobalState state_dot = dydt.evalOnNodes();

    Value out =
        _override(s, state, state_dot,
                  m_integrator.integrationWeights(y.getBasis(), y.getGrid()))
            .cast<Value>();
    return out;
  }

  // Straight pass-throughs now. These used to be the translation layer between
  // the C++ scalar interface -- which took DGSoln, a std::function test
  // function and an Interval -- and the flatter one Python could actually be
  // handed. The C++ side has adopted that flatter interface, so there is
  // nothing left to translate.
  Value ScalarG(Index s, GlobalState const &y, GlobalState const &ydot,
                std::vector<Position> const &abscissae, Values const &weights,
                Matrix const &phiBoundary, Time t) override {
    if (!initialized)
      initializeOverrides();

    return override_for("ScalarG")(s, y, ydot, abscissae, weights, phiBoundary, t)
        .cast<Value>();
  }

  void ScalarGPrime(FunctionalDerivativeArray &dG, FunctionalDerivativeArray &dGdot, GlobalState const &y,
                    GlobalState const &ydot, std::vector<Position> const &abscissae,
                    Values const &weights, Matrix const &phiBoundary, Time t) override {
    if (!initialized)
      initializeOverrides();

    auto temp = override_for("ScalarGPrime")(y, ydot, abscissae, weights, phiBoundary, t)
                    .cast<std::array<std::vector<py::dict>, 2>>();

    for (Index i = 0; i < nScalars; i++) {
      // A dict with no "Geometry" key reports no dG_s/d(geometry): zeros of
      // the shape the solver handed over, rather than an empty block that
      // assignment would put in place of the solver's rows.
      GlobalState d = temp[0][i].cast<GlobalState>();
      if (d.GeometryMatrix().rows() == 0)
        d.GeometryMatrix().setZero(dG[i].GeometryMatrix().rows(), d.Variable().cols());
      dG[i] = d;
      dGdot[i] = temp[1][i].cast<GlobalState>();
    }
  }

  void dSources_dScalars(Index s, VectorRef v, const State &state, Position x,
                         Time t) override {

    if (!initialized)
      initializeOverrides();

    // Reached only where the batched source derivative left its per-point
    // scalar block empty. A vectorised case may omit this hook, so the bare
    // "needs the Python method" would contradict the documentation: say which
    // of the two it has to supply instead.
    if (vectorized && optional_override("dSources_dScalars") == nullptr)
      throw std::runtime_error(
          "ComputePhysicsDerivatives returned no per-point \"Scalars\" block "
          "(shape (nPoints, nScalars)) in its source dicts, and the transport "
          "system subclass defines no dSources_dScalars to fall back on. Return "
          "dS/dmu at every point in that block, or define dSources_dScalars.");

    v = override_for("dSources_dScalars")(s, view(state), x, t).cast<Vector>();
  }
  std::unique_ptr<AdjointProblem> createAdjointProblem() override {
    PYBIND11_OVERRIDE(std::unique_ptr<AdjointProblem>, TransportSystem,
                      createAdjointProblem);
  }

public:
  using TransportSystem::nAux;
  using TransportSystem::nScalars;
  using TransportSystem::nVars;

private:
  // See Integrator::Cache. One per case, not one per process.
  mutable Integrator::Cache m_integrator;

  bool initialized = false;
  bool vectorized = false;
  std::map<std::string_view, py::function> method_overrides;
};

#endif // PYTRANSPORTSYSTEM_HPP

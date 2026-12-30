#include <dlfcn.h> // physics plugins loaded by load_physics_plugin
#include <pybind11/functional.h>
#include <pybind11/native_enum.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <optional>
#include <string>
#include <toml.hpp>

#include "AdjointProblem.hpp"
#include "ModelOutput.hpp"
#include "PhysicsCases.hpp"
#include "PyModelOutput.hpp"
#include "PyAdjointProblem.hpp"
#include "PyEquilibriumModel.hpp"
#include "PyGrid.hpp"
#include "PyIntegrator.hpp"
#include "PyRunner.hpp"
#include "PyState.hpp"
// cast_toml lives here now, alongside the Python -> toml direction PyRunner
// needs. TODO: check whether pytoml could replace both.
#include "PyToml.hpp"
#include "PyTransportSystem.hpp"
#include "State.hpp"
#include "TransportSystem.hpp"

namespace py = pybind11;

#ifdef XLA_FFI
#include "ffi.hpp"

namespace ffi = xla::ffi;

template <typename T> py::capsule EncapsulateFfiCall(T *fn) {
  // This check is optional, but it can be helpful for avoiding invalid
  // handlers.
  static_assert(std::is_invocable_r_v<XLA_FFI_Error *, T, XLA_FFI_CallFrame *>,
                "Encapsulated function must be an XLA FFI handler");
  return py::capsule(reinterpret_cast<void *>(fn));
};
#endif

int runManta(std::string const &);
// This allows one to use a python dict as a state variable,
// if the python dict has the right keys in it
namespace pybind11 {
namespace detail {
// State no longer crosses the boundary as a dict -- see PyState.hpp.
// GlobalState still does: it is the vectorised/JAX path's currency, where a
// dict of (nPoints, nVars) arrays is what the numpy and JAX code actually
// wants.
//
// One caster for both kinds (State.hpp): they differ only in "Scalars". For a
// state it is the (nScalars,) vector of global unknowns. For a derivative it
// is d(row)/d(mu) at every point, (nPoints, nScalars), and a 1-D array there
// -- what every derivative dict carried before it could be per point -- is
// read as "not supplied": the block stays empty and the solver asks the
// pointwise dSources_dScalars instead.
template <bool PerPointScalars> struct type_caster<GlobalStateT<PerPointScalars>> {
public:
  using Value = GlobalStateT<PerPointScalars>;
  PYBIND11_TYPE_CASTER(Value, const_name("dict[Sequence[float]]"));

  bool load(handle src, bool) {
    py::dict d = py::cast<py::dict>(src);
    value.Variable() = py::cast<Matrix>(d["Variable"]).transpose();
    value.Derivative() = py::cast<Matrix>(d["Derivative"]).transpose();
    value.Flux() = py::cast<Matrix>(d["Flux"]).transpose();
    value.Aux() = py::cast<Matrix>(d["Aux"]).transpose();
    // Geometry is optional on the way in: every physics case and test fixture
    // that predates field models builds a dict with no "Geometry" key, and
    // GlobalState defaults to zero geometry slots, so a missing key means the
    // same thing an explicitly empty one would. Still size it to (0, nPoints)
    // rather than leave it at PYBIND11_TYPE_CASTER's default-constructed 0x0:
    // operator[] slices every field's column i unconditionally, and a matrix
    // with zero *columns* fails that where zero *rows* would not.
    if (d.contains("Geometry"))
      value.GeometryMatrix() = py::cast<Matrix>(d["Geometry"]).transpose();
    else
      value.GeometryMatrix().setZero(0, value.Variable().cols());

    // VariableDot is optional on the way in, and left *empty* when absent
    // rather than sized like Geometry above. Empty is the state that means "no
    // variable declares sourceReadsTimeDerivatives": GlobalState guards every
    // read of it with hasVariableDot(), where the geometry rows are sliced
    // unconditionally. A dict carrying no such key therefore says the same
    // thing the solver says when it builds one itself.
    if (d.contains("VariableDot"))
      value.setVariableDot(py::cast<Matrix>(d["VariableDot"]).transpose());

    auto scalars = py::cast<py::array_t<double>>(d["Scalars"]);
    if constexpr (PerPointScalars) {
      if (scalars.ndim() == 2)
        value.Scalars() = py::cast<Matrix>(scalars).transpose();
    } else {
      py::buffer_info info = scalars.request();
      double *data = static_cast<double *>(info.ptr);
      value.Scalars() = Eigen::Map<Vector>(data, info.size);
    }

    // PYBIND11_TYPE_CASTER default-constructs `value`, so its size members are
    // whatever the default constructor left them. Derive them from the arrays
    // just assigned; without this, size() and operator[] on a GlobalState that
    // came from Python read uninitialised state.
    value.setShapeFromData();

    return true;
  }

  static handle cast(const Value &src, return_value_policy /* policy */,
                     handle /* parent */) {
    py::dict d;
    d["Variable"] = src.Variable().transpose();
    d["Derivative"] = src.Derivative().transpose();
    d["Flux"] = src.Flux().transpose();
    d["Aux"] = src.Aux().transpose();
    d["Geometry"] = src.GeometryMatrix().transpose();
    // (nPoints, nVars) when some variable declares sourceReadsTimeDerivatives,
    // and an empty array when none does -- which is what a case should test if
    // it wants to know, rather than assuming the run it is in.
    d["VariableDot"] = src.VariableDot().transpose();
    if constexpr (PerPointScalars)
      d["Scalars"] = Matrix(src.Scalars().transpose());
    else
      d["Scalars"] = src.Scalars();
    return d.release();
  }
};
} // namespace detail
}; // namespace pybind11


// Defines the MaNTA module and what can be called
// The extension is private to the `manta` package: python/manta/__init__.py
// re-exports it and adds the parts that are more naturally written in Python
// (the declarative class-attribute spec, chiefly). Users import `manta`.
//
// **No py::mod_gil_not_used(), deliberately, and please do not add it back
// without doing the audit it stands for.** That tag asserts this module is safe
// to run without the GIL. It was here, asserted rather than established, and the
// assertion was false in at least two places:
//
//   * Basis.hpp's three `singletons` maps -- LegendreBasis, ChebyshevBasis and
//     NodalBasis each cache their flyweight in a static std::map that getBasis(k)
//     mutates on first touch. Concurrent insert, or a read racing one, is UB.
//   * PhysicsCases::map, a lazily allocated static registry. Static-init
//     population is single-threaded and fine; registerPhysicsCase is *bound to
//     Python* (below), so it is also mutated at runtime.
//
// Neither can race today, and that is the point: PyRunner never releases the
// GIL -- there is no gil_scoped_release or call_guard anywhere in this module --
// so a Python thread calling run() holds it for the whole solve and the GIL is
// silently doing all the synchronisation. Declaring the tag removes exactly that
// and leaves the statics above unguarded.
//
// Without the tag, importing this on a free-threaded interpreter makes CPython
// re-enable the GIL and say so. That is the conservative outcome and it
// announces itself, where a false declaration does neither. The tag costs
// nothing on an ordinary build either way -- measured, it is inert there.
//
// To make it true: mutexes on those two (about half a day), then a free-threaded
// interpreter, its own ABI-tagged build and a CI leg to test against, plus a
// stated contract for what a user's Python physics case must guarantee once the
// trampolines' gil_scoped_acquire no longer serialises it. Worth doing when
// something actually calls in from several threads -- the XLA FFI path is the
// candidate -- and not before.
PYBIND11_MODULE(_manta, m) {
  m.doc() =
      "Compiled core of the MaNTA Python package; import `manta` instead.";

  m.def("run", runManta, py::return_value_policy::reference,
        "Runs the MaNTA suite using given configuration file");
  m.def("getNodes",
        py::overload_cast<const std::vector<double> &, unsigned int>(&getNodes),
        py::return_value_policy::reference, "Get the points of a grid");
  m.def("getNodes",
        py::overload_cast<Position, Position, Index, unsigned int>(&getNodes),
        py::return_value_policy::reference, "Get the points of a grid");
  m.def("getPhysicsNodes",
        py::overload_cast<const std::vector<double> &, unsigned int, bool>(
            &getPhysicsNodes),
        py::arg("cellBoundaries"), py::arg("k"),
        py::arg("superconvergent") = false,
        "The points the physics is evaluated at, and a spatial adjoint "
        "parameter defined: the k+1 basis nodes per cell, or the k+2 star "
        "nodes with the superconvergent scheme");
  m.def("getPhysicsNodes",
        py::overload_cast<Position, Position, Index, unsigned int, bool>(
            &getPhysicsNodes),
        py::arg("x_l"), py::arg("x_u"), py::arg("nCells"), py::arg("k"),
        py::arg("superconvergent") = false,
        "The points the physics is evaluated at, and a spatial adjoint "
        "parameter defined: the k+1 basis nodes per cell, or the k+2 star "
        "nodes with the superconvergent scheme");
  m.def("getPhysicsWeights",
        py::overload_cast<const std::vector<double> &, unsigned int, bool>(
            &getPhysicsWeights),
        py::arg("cellBoundaries"), py::arg("k"),
        py::arg("superconvergent") = false,
        "One quadrature weight per point getPhysicsNodes returns: weights . g "
        "is the objective MaNTA reports for g sampled there");
  m.def("getPhysicsWeights",
        py::overload_cast<Position, Position, Index, unsigned int, bool>(
            &getPhysicsWeights),
        py::arg("x_l"), py::arg("x_u"), py::arg("nCells"), py::arg("k"),
        py::arg("superconvergent") = false,
        "One quadrature weight per point getPhysicsNodes returns: weights . g "
        "is the objective MaNTA reports for g sampled there");

  // A physics case describes itself as data, in Python exactly as in C++. This
  // replaces setting self.nVars / self.isUpperDirichlet after construction,
  // which could not be validated and left the boundary flags indeterminate if
  // a case forgot them.
  bindState(m);

  py::enum_<BoundaryKind>(m, "BoundaryKind")
      .value("Dirichlet", BoundaryKind::Dirichlet)
      .value("Neumann", BoundaryKind::Neumann)
      .value("Mixed", BoundaryKind::Mixed)
      .value("TraceRow", BoundaryKind::TraceRow)
      .value("FluxRow", BoundaryKind::FluxRow);
  // Also as bare module attributes, so a case reads `lower=manta.Neumann`.
  m.attr("Dirichlet") = BoundaryKind::Dirichlet;
  m.attr("Neumann") = BoundaryKind::Neumann;

  py::enum_<BoundarySide>(m, "BoundarySide")
      .value("Lower", BoundarySide::Lower)
      .value("Upper", BoundarySide::Upper);

  // A whole boundary condition, which for a Mixed end carries the coefficients
  // of `a u + b q + d sigma = c`. `manta.Mixed(...)` is the way to build one;
  // manta.Dirichlet and manta.Neumann stay BoundaryKind values, and the
  // implicitly_convertible registration below is what lets them go on being
  // passed wherever a BoundaryCondition is now wanted -- `lower=manta.Neumann`,
  // and `spec.variables[i].lower = manta.Neumann`, both unchanged.
  py::class_<BoundaryCondition>(m, "BoundaryCondition")
      // This constructor is what makes implicitly_convertible below work:
      // pybind11 implements the conversion by *calling* it, so without a bound
      // init from BoundaryKind every `lower=manta.Neumann` fails to match.
      .def(py::init([](BoundaryKind k) { return BoundaryCondition(k); }),
           py::arg("kind"))
      .def_readonly("kind", &BoundaryCondition::kind)
      .def_readonly("a", &BoundaryCondition::a)
      .def_readonly("b", &BoundaryCondition::b)
      .def_readonly("d", &BoundaryCondition::d)
      .def_readonly("rowA", &BoundaryCondition::rowA)
      .def_readonly("rowB", &BoundaryCondition::rowB)
      .def_readonly("rowD", &BoundaryCondition::rowD)
      // So `f.lower == manta.Dirichlet` keeps working; python-physics'
      // mirror_plasma reads its boundary kinds back out that way.
      .def("__eq__",
           [](BoundaryCondition const &bc, BoundaryKind k) {
             return bc.kind == k;
           },
           py::is_operator())
      .def("__repr__", [](BoundaryCondition const &bc) {
        switch (bc.kind)
        {
        case BoundaryKind::Dirichlet:
          return std::string("BoundaryCondition(Dirichlet)");
        case BoundaryKind::Neumann:
          return std::string("BoundaryCondition(Neumann)");
        case BoundaryKind::Mixed:
          return "BoundaryCondition(Mixed, a=" + std::to_string(bc.a) +
                 ", b=" + std::to_string(bc.b) + ", d=" + std::to_string(bc.d) +
                 ")";
        case BoundaryKind::TraceRow:
        case BoundaryKind::FluxRow:
        {
          auto list = [](std::vector<double> const &c) {
            std::string out = "[";
            for (std::size_t j = 0; j < c.size(); ++j)
              out += (j ? ", " : "") + std::to_string(c[j]);
            return out + "]";
          };
          const bool trace = bc.kind == BoundaryKind::TraceRow;
          std::string out = trace ? "BoundaryCondition(TraceRow" : "BoundaryCondition(FluxRow";
          if (!bc.isLinearRow())
            return out + ", from BoundaryRows)";
          out += ", a=" + list(bc.rowA);
          if (!trace)
            out += ", b=" + list(bc.rowB) + ", d=" + list(bc.rowD);
          return out + ")";
        }
        }
        return std::string("BoundaryCondition(?)");
      });
  py::implicitly_convertible<BoundaryKind, BoundaryCondition>();

  m.def("Mixed", &BoundaryCondition::mixed, py::arg("a") = 0.0,
        py::arg("b") = 0.0, py::arg("d") = 0.0,
        "A mixed/Robin boundary condition a u + b q + d sigma = c, where c is "
        "what LowerBoundary/UpperBoundary returns. sigma is the stored flux, "
        "which is -sigma_hat. At least one of b and d must be nonzero.");

  m.def(
      "TraceRow",
      [](std::optional<std::vector<double>> a) {
        return a ? BoundaryCondition::traceRow(*a) : BoundaryCondition::traceRow();
      },
      py::arg("a") = py::none(),
      "A trace row of a general end, imposed strongly: sum_j a[j] lambda_j = c, "
      "with c from LowerBoundary/UpperBoundary, or with a omitted, the row "
      "Psi(lambda, t) = 0 that the case's BoundaryRows returns.");
  m.def(
      "FluxRow",
      [](std::optional<std::vector<double>> a, std::optional<std::vector<double>> b,
         std::optional<std::vector<double>> d) {
        if (!a && !b && !d)
          return BoundaryCondition::fluxRow();
        auto orZeros = [](std::optional<std::vector<double>> const &c, std::size_t n) {
          return c ? *c : std::vector<double>(n, 0.0);
        };
        const std::size_t n = a ? a->size() : b ? b->size() : d->size();
        return BoundaryCondition::fluxRow(orZeros(a, n), orZeros(b, n), orZeros(d, n));
      },
      py::arg("a") = py::none(), py::arg("b") = py::none(), py::arg("d") = py::none(),
      "A flux row of a general end: n Phi + tau (u - lambda) = 0, with "
      "Phi = sum_j (a[j] lambda_j + b[j] q_j + d[j] sigma_j) - c, c from "
      "LowerBoundary/UpperBoundary and sigma the stored flux; an omitted "
      "coefficient vector is zeros. With all three omitted, Phi is what the "
      "case's BoundaryRows returns.");

  // A bound on a variable's value: SystemSpec.hpp's VariableBound. Bound
  // before Field, so the generated stub names it in Field's signature.
  py::enum_<VariableBound>(m, "Bound")
      .value("Uncontrolled", VariableBound::Uncontrolled)
      .value("Positive", VariableBound::Positive)
      .value("NonNegative", VariableBound::NonNegative);

  py::class_<FieldSpec>(m, "Field")
      .def(py::init([](std::string name, std::string description,
                       std::string units, BoundaryCondition lower,
                       BoundaryCondition upper,
                       bool source_reads_time_derivatives, VariableBound bound,
                       std::optional<double> bound_epsilon,
                       std::optional<double> max_newton_step) {
             return FieldSpec{std::move(name),
                              std::move(description),
                              std::move(units),
                              lower,
                              upper,
                              source_reads_time_derivatives,
                              bound,
                              bound_epsilon,
                              max_newton_step};
           }),
           py::arg("name"), py::arg("description") = "", py::arg("units") = "",
           py::arg("lower") = BoundaryCondition(BoundaryKind::Dirichlet),
           py::arg("upper") = BoundaryCondition(BoundaryKind::Dirichlet),
           py::arg("source_reads_time_derivatives") = false,
           py::arg("bound") = VariableBound::Uncontrolled,
           py::arg("bound_epsilon") = std::optional<double>{},
           py::arg("max_newton_step") = std::optional<double>{})
      .def_readwrite("bound", &FieldSpec::bound,
                     "Positive keeps u > bound_epsilon; NonNegative keeps u >= "
                     "-bound_epsilon and hands the physics max(u, 0). "
                     "Uncontrolled, the default, never looks.")
      .def_readwrite("bound_epsilon", &FieldSpec::boundEpsilon,
                     "The bound's margin. None takes the default: 0 for "
                     "Positive, the variable's absolute tolerance for "
                     "NonNegative.")
      .def_readwrite("max_newton_step", &FieldSpec::maxNewtonStep,
                     "The largest change one Newton correction may make to the value "
                     "at any node, in its own units; a larger component is clipped "
                     "to it. None, the default, limits nothing.")
      .def_readwrite("name", &FieldSpec::name)
      .def_readwrite("description", &FieldSpec::description)
      .def_readwrite("units", &FieldSpec::units)
      .def_readwrite("lower", &FieldSpec::lower)
      .def_readwrite("upper", &FieldSpec::upper)
      .def_readwrite("source_reads_time_derivatives",
                     &FieldSpec::sourceReadsTimeDerivatives,
                     "Set when this variable's Sources reads state.udot. It is "
                     "what makes udot be filled and dSources_dudot be asked "
                     "for.");

  py::class_<ScalarSpec>(m, "Scalar")
      .def(py::init([](std::string name, std::string description,
                       std::string units, bool differential,
                       std::optional<double> max_newton_step) {
             return ScalarSpec{std::move(name), std::move(description),
                               std::move(units), differential, max_newton_step};
           }),
           py::arg("name"), py::arg("description") = "", py::arg("units") = "",
           py::arg("differential") = false,
           py::arg("max_newton_step") = std::optional<double>{})
      .def_readwrite("name", &ScalarSpec::name)
      .def_readwrite("description", &ScalarSpec::description)
      .def_readwrite("units", &ScalarSpec::units)
      .def_readwrite("differential", &ScalarSpec::differential)
      .def_readwrite("max_newton_step", &ScalarSpec::maxNewtonStep,
                     "The largest change one Newton correction may make to the "
                     "scalar, in its own units; a larger one is clipped to it. "
                     "None, the default, limits nothing.");

  py::class_<AuxSpec>(m, "Aux")
      .def(py::init([](std::string name, std::string description,
                       std::string units,
                       std::optional<double> max_newton_step) {
             return AuxSpec{std::move(name), std::move(description),
                            std::move(units), max_newton_step};
           }),
           py::arg("name"), py::arg("description") = "", py::arg("units") = "",
           py::arg("max_newton_step") = std::optional<double>{})
      .def_readwrite("name", &AuxSpec::name)
      .def_readwrite("description", &AuxSpec::description)
      .def_readwrite("units", &AuxSpec::units)
      .def_readwrite("max_newton_step", &AuxSpec::maxNewtonStep,
                     "The largest change one Newton correction may make to the value "
                     "at any node, in its own units; a larger component is clipped "
                     "to it. None, the default, limits nothing.");

  // The Python half of SystemSpec.hpp's numberedFields/Scalars/Aux: a spec
  // whose entries are called Var0, Scalar0, AuxVariable0 and so on. Those are
  // the names baked into the checked-in .ref.nc files, so a case ported from
  // the old `self.nVars = 1` form keeps them. A case written from scratch
  // should name its variables instead.
  m.def(
      "numbered_spec",
      [](Index nVars, Index nScalars, Index nAux, BoundaryCondition lower,
         BoundaryCondition upper, bool differential) {
        return SystemSpec{numberedFields(nVars, lower, upper),
                          numberedScalars(nScalars, differential),
                          numberedAux(nAux)};
      },
      py::arg("nVars"), py::arg("nScalars") = 0, py::arg("nAux") = 0,
      py::arg("lower") = BoundaryCondition(BoundaryKind::Dirichlet),
      py::arg("upper") = BoundaryCondition(BoundaryKind::Dirichlet),
      py::arg("differential") = false,
      "A SystemSpec using the historical placeholder names (Var0, Scalar0, "
      "AuxVariable0).");

  // Whether a case follows a changed evaluation plan: SystemSpec.hpp. Named
  // Regrid, the way a case writes it -- `regrid = manta.Regrid.InPlace`.
  py::enum_<RegridPolicy>(m, "Regrid")
      .value("Fixed", RegridPolicy::Fixed)
      .value("InPlace", RegridPolicy::InPlace);

  // Where the coupled Jacobian's d(physics)/d(geometry) comes from:
  // SystemSpec.hpp. None, the default, cannot be coupled and runs a field as a
  // black box under FieldCoupling = "auto".
  py::enum_<GeometryDerivatives>(m, "GeometryDerivatives")
      .value("None_", GeometryDerivatives::None)
      .value("Analytic", GeometryDerivatives::Analytic)
      .value("Differenced", GeometryDerivatives::Differenced);

  // What a declared output is written as: SystemSpec.hpp's OutputKind. A
  // Profile is a value at each output point, written on (t, x); a Total is one
  // number a written slice, a time series on (t) alone. They come from two
  // different hooks, handed two different states -- a profile the state at the
  // output points, a total the nodal state with the run's own quadrature
  // weights -- which is why the kind is declared rather than inferred from
  // what the case returns.
  py::native_enum<OutputKind>(m, "OutputKind", "enum.Enum",
                              "Whether a declared output is a profile on the output grid "
                              "(ComputeOutputs) or one number a slice (ComputeOutputTotals).")
      .value("Profile", OutputKind::Profile)
      .value("Total", OutputKind::Total)
      .finalize();

  // One declared output: SystemSpec.hpp's OutputSpec. Named `Output` on the
  // Python side, the way a case writes it -- `manta.Output("n", "density")`.
  py::class_<OutputSpec>(m, "Output")
      .def(py::init([](std::string name, std::string description, std::string units,
                       OutputKind kind) {
             return OutputSpec{std::move(name), std::move(description), std::move(units), kind};
           }),
           py::arg("name"), py::arg("description") = "", py::arg("units") = "",
           py::arg("kind") = OutputKind::Profile)
      .def_readwrite("name", &OutputSpec::name)
      .def_readwrite("description", &OutputSpec::description)
      .def_readwrite("units", &OutputSpec::units)
      .def_readwrite("kind", &OutputSpec::kind,
                     "Profile, the default, so a declaration written before totals "
                     "existed still means what it did.")
      .def("__repr__", [](OutputSpec const &o) {
        return "Output('" + o.name + "'" +
               (o.kind == OutputKind::Total ? ", kind=OutputKind.Total" : "") + ")";
      });

  py::class_<SystemSpec>(m, "SystemSpec")
      .def(py::init([](std::vector<FieldSpec> variables,
                       std::vector<ScalarSpec> scalars,
                       std::vector<AuxSpec> aux, RegridPolicy regrid,
                       bool readsGeometry, GeometryDerivatives geometryDerivatives,
                       bool boundaryReadsGeometry, bool initialStateReadsGeometry,
                       std::vector<OutputSpec> outputs, std::string outputGroup) {
             return SystemSpec{.variables = std::move(variables),
                               .scalars = std::move(scalars),
                               .aux = std::move(aux),
                               .regrid = regrid,
                               .readsGeometry = readsGeometry,
                               .geometryDerivatives = geometryDerivatives,
                               .boundaryReadsGeometry = boundaryReadsGeometry,
                               .initialStateReadsGeometry = initialStateReadsGeometry,
                               .outputs = std::move(outputs),
                               .outputGroup = std::move(outputGroup)};
           }),
           py::arg("variables"), py::arg("scalars") = std::vector<ScalarSpec>{},
           py::arg("aux") = std::vector<AuxSpec>{},
           py::arg("regrid") = RegridPolicy::Fixed,
           py::arg("readsGeometry") = false,
           py::arg("geometryDerivatives") = GeometryDerivatives::None,
           py::arg("boundaryReadsGeometry") = false,
           py::arg("initialStateReadsGeometry") = false,
           py::arg("outputs") = std::vector<OutputSpec>{},
           py::arg("outputGroup") = std::string("Outputs"))
      .def_readwrite("variables", &SystemSpec::variables)
      .def_readwrite("scalars", &SystemSpec::scalars)
      .def_readwrite("aux", &SystemSpec::aux)
      .def_readwrite("regrid", &SystemSpec::regrid,
                     "InPlace when the case follows a changed evaluation plan -- a "
                     "new mesh or degree -- through prepareEvaluation. Fixed, the "
                     "default, lets it be evaluated by its first plan only.")
      .def_readwrite("readsGeometry", &SystemSpec::readsGeometry,
                     "Whether the flux, sources or aux rows read State.geom -- the "
                     "only channel from a field into the physics. A field model is "
                     "refused for a case without it.")
      .def_readwrite("geometryDerivatives", &SystemSpec::geometryDerivatives)
      .def_readwrite("boundaryReadsGeometry", &SystemSpec::boundaryReadsGeometry,
                     "Whether any boundary datum reads the geometry at its own face -- "
                     "a wall value that is a density times V', say. Gates the whole "
                     "mechanism: without it BoundaryValue is handed an empty view, no "
                     "geometry is evaluated at the ends and no coupling block is built. "
                     "readsGeometry must be set too, which validate() checks.")
      .def_readwrite("initialStateReadsGeometry", &SystemSpec::initialStateReadsGeometry,
                     "Whether the case forms its whole initial state from the geometry "
                     "at the basis nodes, through InitialProfilesAt and InitialState, "
                     "instead of the pointwise InitialValue / InitialDerivative / "
                     "InitialAuxValue at the Gauss points. Unlike boundaryReadsGeometry "
                     "it does *not* require readsGeometry: with no geometry source "
                     "attached InitialState is still called, with empty geometry rows, "
                     "so a case has one initial-condition path whatever it is coupled "
                     "to. The pointwise hooks are still supplied -- they are the guess "
                     "every case must give before it has a geometry, and they seed pass "
                     "0 of the Picard loop.")
      .def_readwrite("outputs", &SystemSpec::outputs,
                     "Derived quantities the case asks the solver to write, in "
                     "declaration order. Empty in a case that declares none, and then "
                     "nothing about the run changes: no plan site, no states built at "
                     "the output points, no group in the file.")
      .def_readwrite("outputGroup", &SystemSpec::outputGroup,
                     "The netCDF group the declared outputs go in. A group at the "
                     "file's root, so it shares a namespace with the variables' and "
                     "the field's groups; renamable because \"Outputs\" is a plausible "
                     "name for a case's own variable.")
      .def("validate", &SystemSpec::validate);

  // Before TransportSystem, and in this order, because prepareEvaluation()
  // names these types: pybind11 renders a signature from the types registered
  // at the point the method is bound, so binding them later would leave C++
  // names in the generated stub.
  py::class_<Grid>(m, "Grid")
      .def(py::init<>(), py::return_value_policy::reference)
      .def(py::init<Grid::Position, Grid::Position, Grid::Index>(),
           py::return_value_policy::reference)
      // Explicit boundaries, which is how a Python caller reaches a non-uniform
      // mesh now that the `highGridBoundary` flag on the constructor above is
      // gone. Configure a Runner with GridPoints for the same thing from a dict.
      .def(py::init<std::vector<Grid::Position> const &>(),
           py::return_value_policy::reference)
      .def("getNCells", &Grid::getNCells)
      .def("lowerBoundary", &Grid::lowerBoundary)
      .def("upperBoundary", &Grid::upperBoundary)
      // The nCells + 1 cell boundaries, for a case rebuilding anything cell by
      // cell from a plan's grid.
      .def("cellBoundaries", [](Grid const &g) {
        std::vector<Position> out;
        out.reserve(g.getNCells() + 1);
        for (Grid::Index i = 0; i < g.getNCells(); ++i)
          out.push_back(g[i].x_l);
        out.push_back(g.upperBoundary());
        return py::array_t<double>(static_cast<py::ssize_t>(out.size()), out.data());
      });

  // The evaluation plan: EvaluationPlan.hpp. Everything is read-only -- a plan
  // is the solver's statement about itself, and a case that edits its copy
  // changes nothing -- and every point set crosses as a fresh numpy array.
  py::enum_<EvaluationKind>(m, "EvaluationKind")
      .value("Residual", EvaluationKind::Residual)
      .value("Jacobian", EvaluationKind::Jacobian)
      .value("InitialCondition", EvaluationKind::InitialCondition)
      .value("TauFaces", EvaluationKind::TauFaces)
      .value("TauNodes", EvaluationKind::TauNodes)
      .value("ScalarConstraint", EvaluationKind::ScalarConstraint)
      .value("ScalarJacobian", EvaluationKind::ScalarJacobian)
      .value("ScalarCoupling", EvaluationKind::ScalarCoupling)
      .value("FieldCoupling", EvaluationKind::FieldCoupling)
      .value("Adjoint", EvaluationKind::Adjoint)
      .value("InitialProjection", EvaluationKind::InitialProjection)
      .value("MassMatrix", EvaluationKind::MassMatrix)
      .value("DiscretisationEstimate", EvaluationKind::DiscretisationEstimate)
      .value("BoundaryRows", EvaluationKind::BoundaryRows)
      .value("FluxBalance", EvaluationKind::FluxBalance)
      .value("Output", EvaluationKind::Output)
      .value("OutputTotals", EvaluationKind::OutputTotals)
      .value("InitialState", EvaluationKind::InitialState);

  py::enum_<EvaluationEntry>(m, "EvaluationEntry")
      .value("ComputePhysics", EvaluationEntry::ComputePhysics)
      .value("ComputePhysicsDerivatives", EvaluationEntry::ComputePhysicsDerivatives)
      .value("ComputeSourceTimeDerivatives",
             EvaluationEntry::ComputeSourceTimeDerivatives)
      .value("ScalarG", EvaluationEntry::ScalarG)
      .value("ScalarGPrime", EvaluationEntry::ScalarGPrime)
      .value("InitialScalarDerivative", EvaluationEntry::InitialScalarDerivative)
      .value("Pointwise", EvaluationEntry::Pointwise)
      .value("BoundaryRows", EvaluationEntry::BoundaryRows)
      .value("ComputeOutputs", EvaluationEntry::ComputeOutputs)
      .value("ComputeOutputTotals", EvaluationEntry::ComputeOutputTotals)
      .value("InitialState", EvaluationEntry::InitialState);

  py::enum_<EvaluationCadence>(m, "EvaluationCadence")
      .value("PerResidual", EvaluationCadence::PerResidual)
      .value("PerJacobianBuild", EvaluationCadence::PerJacobianBuild)
      .value("PerContinuationStep", EvaluationCadence::PerContinuationStep)
      .value("PerAdjointSolve", EvaluationCadence::PerAdjointSolve)
      .value("OncePerRun", EvaluationCadence::OncePerRun)
      .value("OncePerSolver", EvaluationCadence::OncePerSolver)
      .value("PerObjectiveEstimate", EvaluationCadence::PerObjectiveEstimate)
      .value("PerSteadySolve", EvaluationCadence::PerSteadySolve)
      .value("PerOutput", EvaluationCadence::PerOutput);

  auto positions = [](std::vector<Position> const &x) {
    return py::array_t<double>(static_cast<py::ssize_t>(x.size()), x.data());
  };

  py::class_<EvaluationSite>(m, "EvaluationSite")
      .def_readonly("kind", &EvaluationSite::kind)
      .def_readonly("entry", &EvaluationSite::entry)
      .def_readonly("cadence", &EvaluationSite::cadence)
      .def_readonly("calls", &EvaluationSite::calls)
      .def_readonly("pointsPerCell", &EvaluationSite::pointsPerCell)
      .def_property_readonly(
          "points",
          [positions](EvaluationSite const &s) { return positions(s.points); })
      .def("batchSize", &EvaluationSite::batchSize)
      .def("isBatched", &EvaluationSite::isBatched)
      .def("__repr__", [](EvaluationSite const &s) {
        return std::string("EvaluationSite(") + toString(s.kind) + ", " +
               std::to_string(s.batchSize()) + " points, " +
               std::to_string(s.calls) + " call(s))";
      });

  py::class_<EvaluationPlan>(m, "EvaluationPlan")
      .def_readonly("grid", &EvaluationPlan::grid)
      .def_readonly("k", &EvaluationPlan::k)
      .def_readonly("superconvergent", &EvaluationPlan::superconvergent)
      .def_readonly("steady", &EvaluationPlan::steady)
      .def_readonly("sites", &EvaluationPlan::sites)
      .def("has", &EvaluationPlan::has, py::arg("kind"))
      .def("sitesOf", &EvaluationPlan::sitesOf, py::arg("kind"))
      .def(
          "points",
          [positions](EvaluationPlan const &p, EvaluationKind kind) {
            return positions(p.points(kind));
          },
          py::arg("kind"))
      .def("batchSizes", &EvaluationPlan::batchSizes, py::arg("entry"))
      .def("announces", &EvaluationPlan::announces, py::arg("entry"),
           py::arg("points"),
           "Whether a call through `entry` at `points` is one this plan "
           "announced. A case may assert it in its own hooks: an unannounced "
           "call is a solver bug.");

  // The geometry plan: GeometryPlan.hpp. The same promise, made to the source of
  // geometry rather than to the case, and read-only for the same reason.
  py::enum_<GeometryCadence>(m, "GeometryCadence")
      .value("EverySolve", GeometryCadence::EverySolve)
      .value("AtOutput", GeometryCadence::AtOutput)
      // Added to the enum in C++ and left unbound, so a Python model could not
      // name the cadence the solver was announcing to it: pointsAt refused the
      // value and sitesOf never listed those sites.
      .value("OncePerRun", GeometryCadence::OncePerRun);

  py::class_<GeometrySite>(m, "GeometrySite")
      .def_readonly("cadence", &GeometrySite::cadence)
      .def_readonly("use", &GeometrySite::use)
      .def_property_readonly(
          "points",
          [positions](GeometrySite const &s) { return positions(s.points); })
      .def("__repr__", [](GeometrySite const &s) {
        return std::string("GeometrySite(") + toString(s.cadence) + ", " +
               std::to_string(s.points.size()) + " points, " + s.use + ")";
      });

  py::class_<GeometryPlan>(m, "GeometryPlan")
      .def_readonly("grid", &GeometryPlan::grid)
      .def_readonly("k", &GeometryPlan::k)
      .def_readonly("superconvergent", &GeometryPlan::superconvergent)
      .def_readonly("nGeom", &GeometryPlan::nGeom)
      .def_readonly("sites", &GeometryPlan::sites)
      .def(
          "pointsAt",
          [positions](GeometryPlan const &p, GeometryCadence cadence) {
            return positions(p.pointsAt(cadence));
          },
          py::arg("cadence"),
          "Every point of that cadence, each once and ascending: what a model "
          "freezes. EverySolve is asked on every Solve; AtOutput only when a "
          "slice or a restart file is written.")
      .def("sitesOf", &GeometryPlan::sitesOf, py::arg("cadence"))
      .def("covers", &GeometryPlan::covers, py::arg("x"), py::arg("cadence"),
           "Whether this point was announced at this cadence. MaNTA undertakes "
           "never to ask for geometry anywhere else, so a model may refuse any "
           "point for which this is False.")
      .def("asksForGeometry", &GeometryPlan::asksForGeometry);

  // List all interfaces of the main TransportSystem class which is what has to
  // be derived from in python
  py::class_<TransportSystem, PyTransportSystem, py::smart_holder>(
      m, "TransportSystem")
      .def(py::init<SystemSpec>(), py::arg("spec"))
      // The same thing spelled out, so a case can say what it is at the point
      // it calls up without building a SystemSpec first:
      //     super().__init__(variables=[manta.Field("n", lower=manta.Neumann)])
      .def(py::init([](std::vector<FieldSpec> variables,
                       std::vector<ScalarSpec> scalars,
                       std::vector<AuxSpec> aux) {
             return new PyTransportSystem(SystemSpec{
                 std::move(variables), std::move(scalars), std::move(aux)});
           }),
           py::arg("variables"), py::arg("scalars") = std::vector<ScalarSpec>{},
           py::arg("aux") = std::vector<AuxSpec>{})
      // a_i(x), the coefficient of du_i/dt. Optional: the base returns 1.0, so a
      // case that does not define it gets a d_t u - d_x sigma_hat = S.
      .def("aFn", &TransportSystem::aFn)
      .def("LowerBoundary", &TransportSystem::LowerBoundary)
      .def("UpperBoundary", &TransportSystem::UpperBoundary)
      .def("isLowerBoundaryDirichlet",
           &TransportSystem::isLowerBoundaryDirichlet)
      .def("isUpperBoundaryDirichlet",
           &TransportSystem::isUpperBoundaryDirichlet)
      .def("lowerBoundaryKind", &TransportSystem::lowerBoundaryKind)
      .def("upperBoundaryKind", &TransportSystem::upperBoundaryKind)
      .def("isLowerBoundaryMixed", &TransportSystem::isLowerBoundaryMixed)
      .def("isUpperBoundaryMixed", &TransportSystem::isUpperBoundaryMixed)
      .def("isLowerBoundaryGeneral", &TransportSystem::isLowerBoundaryGeneral)
      .def("isUpperBoundaryGeneral", &TransportSystem::isUpperBoundaryGeneral)
      // The same datum handed the geometry at its own face, and its two
      // derivatives. Bound so the stub carries them and a case can call up to
      // the base; the geometry crosses as a plain array here, since a caller
      // from Python has no slot names to attach, while the *hook* a case
      // writes is handed the named view the trampoline builds.
      .def(
          "BoundaryValue",
          [](TransportSystem &self, Index i, BoundarySide side, Time t, Vector const &g) {
            return self.BoundaryValue(i, side, t, g);
          },
          py::arg("index"), py::arg("side"), py::arg("t"), py::arg("geometry") = Vector(),
          "Variable `index`'s datum at that end, given the geometry there. The "
          "default forwards to LowerBoundary/UpperBoundary, so a case that knows "
          "nothing about geometry needs neither this nor the flag.")
      .def(
          "dBoundaryValue_dt",
          [](TransportSystem &self, Index i, BoundarySide side, Time t, Vector const &g) {
            return self.dBoundaryValue_dt(i, side, t, g);
          },
          py::arg("index"), py::arg("side"), py::arg("t"), py::arg("geometry") = Vector(),
          "d(datum)/dt at *fixed geometry*. Zero by default.")
      .def(
          "dBoundaryValue_dGeometry",
          [](TransportSystem &self, Index i, BoundarySide side, Time t, Vector const &g) {
            Vector out = Vector::Zero(
                static_cast<Index>(self.geometrySlotNames().size()));
            self.dBoundaryValue_dGeometry(i, side, out, t, g);
            return out;
          },
          py::arg("index"), py::arg("side"), py::arg("t"), py::arg("geometry") = Vector(),
          "d(datum)/d(geometry slot) at that face, one entry per slot. "
          "Identically zero by default, which is right for a datum that does "
          "not read the geometry.")
      .def("lowerBoundaryCondition", &TransportSystem::lowerBoundaryCondition,
           py::return_value_policy::copy)
      .def("upperBoundaryCondition", &TransportSystem::upperBoundaryCondition,
           py::return_value_policy::copy)
      // A general end's hook rows, in the form a Python case writes them:
      // returning the rows, and the derivatives as a dict of blocks (see
      // PyTransportSystem.hpp). The base throws, naming the hook.
      .def("BoundaryRows",
           [](TransportSystem &self, BoundarySide side, State const &face, Time t) {
             Vector out = Vector::Zero(self.getNumVars());
             self.BoundaryRows(side, face, t, out);
             return out;
           })
      .def("dBoundaryRows",
           [](TransportSystem &self, BoundarySide side, State const &face, Time t) {
             BoundaryRowJacobian J(self.getNumVars(), self.getNumAux());
             self.dBoundaryRows(side, face, t, J);
             py::dict out;
             out["lambda"] = J.lambda;
             out["q"] = J.q;
             out["sigma"] = J.sigma;
             out["aux"] = J.aux;
             return out;
           })
      .def("dBoundaryRows_dt",
           [](TransportSystem &self, BoundarySide side, State const &face, Time t) {
             Vector out = Vector::Zero(self.getNumVars());
             self.dBoundaryRows_dt(side, face, t, out);
             return out;
           })
      .def("ComputePhysics", &TransportSystem::ComputePhysics)
      // The two declared-output hooks, as discoverability stubs on the base --
      // the shape `Adapt` and `WriteRestart` use on EquilibriumModel, and for
      // the same reason: nothing on the class said these existed, so a reader
      // had only the docstring. They match the C++ defaults, which write
      // nothing, and are never what the solver reaches: py::get_override
      // returns nothing when the attribute resolves to a cpp_function, so a
      // case that defines no ComputeOutputs still falls through to the base,
      // and one that defines it in Python still overrides.
      //
      // The dict a case returns is keyed by output name rather than indexed by
      // position, so a misspelt or missing output is an error naming it rather
      // than a column of zeros -- which is the whole failure mode here, since a
      // declared output nobody computed is written, quietly, as zero.
      .def(
          "ComputeOutputs",
          [](TransportSystem &, py::object, py::object, Time) { return py::dict(); },
          py::arg("states"), py::arg("points"), py::arg("t"),
          "The declared Profile outputs at the output points, as {name: array of "
          "len(points)} -- exactly the names the spec declares with kind "
          "Profile. `states` is the batched state there with its geometry rows "
          "filled: the state the physics would see at that point. One call a "
          "written slice. The base computes nothing.")
      .def(
          "ComputeOutputTotals",
          [](TransportSystem &, py::object, py::object, py::object, py::object, Time) {
            return py::dict();
          },
          py::arg("states"), py::arg("points"), py::arg("weights"),
          py::arg("phi_boundary"), py::arg("t"),
          "The declared Total outputs, as {name: float} -- exactly the names the "
          "spec declares with kind Total. `states` is the nodal state on the k+1 "
          "basis nodes with its geometry, and `weights` the run's own quadrature "
          "over them, so an integral over the domain is "
          "`weights @ states[\"Variable\"][:, i]`. `phi_boundary` is (k+1, 2), the "
          "first and last cells' basis functions at the two ends. One call a "
          "written slice. The base computes nothing.")
      // The three-stage initial condition (GEOMETRY-IO-PLAN.md D5), as
      // discoverability stubs matching the C++ defaults: no profiles, the
      // pointwise guess interpolated at these points, and the geometry-free
      // scalar value. Never what the solver reaches, for the reason the output
      // stubs above give.
      .def(
          "InitialProfilesAt",
          [](TransportSystem &, py::object, Time) { return py::dict(); },
          py::arg("points"), py::arg("t0"),
          "The case's physical profiles at the basis nodes, by name, as {name: "
          "one value per point}. They must depend on no geometry -- that is what "
          "breaks the chicken-and-egg at t0 -- and they are what the geometry "
          "source solves its initial equilibrium from. The base supplies none, "
          "which leaves a model solving from its own configuration.")
      .def(
          "InitialState",
          [](TransportSystem &, py::object, py::object, Time) { return py::dict(); },
          py::arg("at"), py::arg("points"), py::arg("t0"),
          "The transport state at the basis nodes, formed from the geometry "
          "there: {\"Variable\": (nPoints, nVars)[, \"Aux\": (nPoints, nAux)][, "
          "\"Derivative\": (nPoints, nVars)]}. `at` carries the geometry at "
          "`points` and nothing else -- its other rows are zero, because none of "
          "them exists yet -- and the geometry rows are empty when no source is "
          "attached. Leave \"Derivative\" out and MaNTA takes q0 from the "
          "derivative of the interpolated u0, which is the right default for a "
          "case whose u0 is a product of the geometry.")
      .def(
          "InitialScalarValueFromState",
          [](TransportSystem &self, Index s, py::object, py::object, py::object, Time) {
            return self.InitialScalarValue(s);
          },
          py::arg("s"), py::arg("at"), py::arg("points"), py::arg("weights"), py::arg("t0"),
          "A global scalar's initial value, read off the nodal state with the "
          "initial geometry -- a controller whose initial value is an integral "
          "of the state reads V' too. Not an overload of InitialScalarValue: "
          "overriding one of two virtual overloads hides the other, which this "
          "build makes a hard error. The base forwards to InitialScalarValue.")
      .def_property_readonly(
          "declaredOutputs", &TransportSystem::outputs,
          "The spec's declared outputs, in declaration order -- what MaNTA "
          "reads. A case declares them as the class attribute `outputs`, or in "
          "the spec it passes up; this is the list that ended up in the spec.")
      .def_property_readonly("numOutputProfiles", &TransportSystem::numOutputProfiles,
                             "How many declared outputs have kind Profile. Each hook's "
                             "result is indexed within its own kind, so a spec that "
                             "interleaves the two still reads its first profile first.")
      .def_property_readonly("numOutputTotals", &TransportSystem::numOutputTotals)
      .def_property_readonly("outputGroupName", &TransportSystem::outputGroupName)
      // Not exposed, for the same reason as ScalarGPrime: its output parameter
      // is an array of GlobalDerivativeArray references, which has no Python type,
      // so the bound base method was never callable from Python. A vectorised
      // subclass *overrides* it and the trampoline reaches the override
      // directly; binding it only put an unresolvable name in the stub.
      .def("SigmaFn", py::overload_cast<Index, const State &, Position, Time>(
                          &TransportSystem::SigmaFn))
      .def("SigmaFn_v", py::overload_cast<Index, GlobalState const &,
                                          std::vector<Position> const &, Time>(
                            &TransportSystem::SigmaFn))
      .def("Sources", py::overload_cast<Index, const State &, Position, Time>(
                          &TransportSystem::Sources))
      .def("Sources_v", py::overload_cast<Index, GlobalState const &,
                                          std::vector<Position> const &, Time>(
                            &TransportSystem::Sources))
      .def("dSigmaFn_du", &TransportSystem::dSigmaFn_du)
      .def("dSigmaFn_dq", &TransportSystem::dSigmaFn_dq)
      .def("dSources_du", &TransportSystem::dSources_du)
      .def("dSources_dq", &TransportSystem::dSources_dq)
      .def("dSources_dsigma", &TransportSystem::dSources_dsigma)
      // d(Sources)/d(state.udot), asked for only of a variable whose spec sets
      // sourceReadsTimeDerivatives. Bound like the four above so the family is
      // uniform: it is what puts the method in the generated stub, and so what
      // makes a case's own override something mypy checks against a base rather
      // than a new name it has never seen.
      .def("dSources_dudot", &TransportSystem::dSources_dudot)
      // Derivatives with respect to a field model's geometry slots. Optional,
      // like the five above: absent means an identically zero column of the A1
      // coupling block, which is exactly right for a case that does not read
      // geometry. They are live -- Matrices.cpp's fieldChainOnNodes calls all
      // three, once per node, whenever a field model is attached.
      .def("dSigmaFn_dGeometry", &TransportSystem::dSigmaFn_dGeometry)
      .def("dSources_dGeometry", &TransportSystem::dSources_dGeometry)
      .def("dAuxG_dGeometry", &TransportSystem::dAuxG_dGeometry)
      // The explicit time derivatives, zero unless a case overrides them; see
      // TransportSystem.hpp.
      .def("dSigmaFn_dt", &TransportSystem::dSigmaFn_dt)
      .def("dSources_dt", &TransportSystem::dSources_dt)
      .def("dAuxG_dt", &TransportSystem::dAuxG_dt)
      .def("dLowerBoundary_dt", &TransportSystem::dLowerBoundary_dt)
      .def("dUpperBoundary_dt", &TransportSystem::dUpperBoundary_dt)
      // The batched derivative hooks fill a GlobalState out-parameter that
      // crosses as a dict copy, so a Python caller never sees what they write.
      // They stay bound as *drivers*: calling one runs the C++ loop over the
      // pointwise hook, which is how test_jax_aux.py reaches AuxGPrime per
      // point. A case overrides them under these names (batched_hook_names in
      // PyTransportSystem.hpp).
      .def("dSigma", &TransportSystem::dSigma)
      .def("dSources", &TransportSystem::dSources)
      .def("InitialValue", &TransportSystem::InitialValue)
      .def("InitialDerivative", &TransportSystem::InitialDerivative)
      .def("InitialAuxValue", &TransportSystem::InitialAuxValue)
      .def("AuxG", py::overload_cast<Index, const State &, Position, Time>(
                       &TransportSystem::AuxG))
      // The batched overload, as SigmaFn_v and Sources_v are. This was bound to
      // the pointwise one, which made AuxG_v an exact duplicate of AuxG and
      // left the aux path the only one with no way to reach the C++ serial
      // loop from Python -- which is how a test drives a pointwise hook, since
      // a State cannot be constructed on the Python side.
      .def("AuxG_v", py::overload_cast<Index, GlobalState const &,
                                       std::vector<Position> const &, Time>(
                         &TransportSystem::AuxG))
      .def("AuxGPrime",
           py::overload_cast<Index, State &, const State &, Position, Time>(
               &TransportSystem::AuxGPrime))
      .def("AuxGPrime_v",
           py::overload_cast<Index, GlobalStateDerivative &, GlobalState const &,
                             std::vector<Position> const &, Time>(
               &TransportSystem::AuxGPrime))
      .def("dSources_dPhi", &TransportSystem::dSources_dPhi)
      .def("dSigma_dPhi", &TransportSystem::dSigma_dPhi)
      .def("ScalarG", &TransportSystem::ScalarG)
      // ScalarGPrime is deliberately not exposed: its first two parameters are
      // GlobalDerivativeArray, which has no Python type, so the bound base method
      // was never callable. Python subclasses *override* it -- the trampoline
      // reaches the override directly -- and the base default only throws.
      // Leaving it bound put an unresolvable name in the generated stub.
      .def("InitialScalarValue", &TransportSystem::InitialScalarValue)
      .def("dSources_dScalars", &TransportSystem::dSources_dScalars)
      .def("createAdjointProblem", &TransportSystem::createAdjointProblem)
      .def("isScalarDifferential", &TransportSystem::isScalarDifferential)
      // Where and how often the solver will evaluate the case, delivered
      // before the first physics call of a run whose plan is new to this
      // instance. Optional: the base does nothing, and a case that does not
      // define it pays one override lookup per new plan.
      .def("prepareEvaluation", &TransportSystem::prepareEvaluation,
           py::arg("plan"))
      .def("regridPolicy", &TransportSystem::regridPolicy)
      // A copy of the plan prepareEvaluation was last handed, or None before
      // any run has initialised with this case.
      .def_property_readonly(
          "evaluationPlan",
          [](TransportSystem const &s) -> std::optional<EvaluationPlan> {
            if (auto const *plan = s.evaluationPlan())
              return *plan;
            return std::nullopt;
          })
      .def_property_readonly("spec", &TransportSystem::spec)
      // Read-only now: these are derived from the spec. Assigning self.nVars
      // in a subclass __init__ is the pattern this replaces, and leaving it
      // writable would mean the count and the spec could disagree.
      .def_property_readonly("nVars", &TransportSystem::getNumVars)
      .def_property_readonly("nAux", &TransportSystem::getNumAux)
      .def_property_readonly("nScalars", &TransportSystem::getNumScalars);

  py::class_<AdjointProblem, PyAdjointProblem, py::smart_holder>(
      m, "AdjointProblem")
      .def(py::init<>())
      .def("gFn", py::overload_cast<Index, const GlobalState &,
                                    std::vector<Position> const &>(
                      &AdjointProblem::gFn, py::const_))
      .def("dgFndp", &AdjointProblem::dgFndp)
      .def("dgFn_dphi", &AdjointProblem::dgFn_dphi)
      .def("dg", &AdjointProblem::dg)
      // Not exposed: ComputePhysicsDerivatives, dSigma, dSources and dAux. The
      // first takes an array of GlobalDerivativeArray references, which has no
      // Python type, as ScalarGPrime does. The other three take a GlobalState
      // out-parameter, which crosses as a dict *copy*: the bound base wrote into
      // it and the caller never saw a value. All four are reached the other
      // way, from C++ into a subclass's override through the trampoline, and
      // that needs no binding. Binding the last three also made
      // `adjoint.dAux(i, states, x)` look like the solver's entry point when
      // it is not -- on a JAXAdjointProblem it is the decorated method, which
      // expects a converted State, and the trampoline hands an override the raw
      // dict; the solver reaches neither through it, only through
      // ComputePhysicsDerivatives.
      .def("dAux_dp", &AdjointProblem::dAux_dp)
      .def("dScalarG_dp", &AdjointProblem::dScalarG_dp)
      .def("computeUpperBoundarySensitivity",
           &AdjointProblem::computeUpperBoundarySensitivity)
      .def("computeLowerBoundarySensitivity",
           &AdjointProblem::computeLowerBoundarySensitivity)
      .def("dBoundaryRows_dp",
           [](AdjointProblem &self, BoundarySide side, State const &face, Time t) {
               Matrix out;
               self.dBoundaryRows_dp(side, face, t, out);
               return out;
           },
           "d(row)/dp for a general end's hook rows: nVars x np. A linear row "
           "needs no override; its parameter is the datum.")
      .def("getName", &AdjointProblem::getName)
      .def_readwrite("np", &PyAdjointProblem::np)
      .def_readwrite("np_boundary", &PyAdjointProblem::np_boundary)
      .def_readwrite("ng", &PyAdjointProblem::ng)
      .def_readwrite("spatialParameters", &PyAdjointProblem::spatialParameters);

  py::class_<toml::value>(m, "TomlValue")
      .def(py::init<>())
      .def("__getitem__", [](const toml::value &v, const std::string &key) {
        auto temp = v;

        py::object result = py::none();
        if (!v.contains(key)) {
          for (auto &[k, val] : temp.as_table()) {
            result = cast_toml(val[key]);
            if (!result.is_none())
              break;
          }
        } else {
          result = cast_toml(temp[key]);
        }

        if (result.is_none()) {
          throw std::out_of_range("Key " + key + " not found in TOML value.");
        } else {
          return result;
        }
      });
  // Defined here, after TomlValue is registered: pybind11 renders a
  // std::function parameter's signature from the types known at the point of
  // def(), so binding this earlier left the raw
  // `toml::toml11_4_4_0::basic_value<...>` in the docstring -- and hence in the
  // generated stub, where it is not valid Python typing syntax.
  m.def("registerPhysicsCase", &PhysicsCases::RegisterPhysicsCase,
        py::arg("name"), py::arg("factory"), py::return_value_policy::reference,
        "Register a physics case under the name a config file can ask for.");

  // Test support only -- not part of the public API. manta/__init__.py does
  // not re-export this, so it is reachable only as
  // manta._manta._test_dSigmaFn_dGeometry, the same way python/Tests already
  // reaches manta._manta.runner_ffi_ops directly rather than through the
  // curated `manta` surface.
  //
  // It exists because dSigmaFn_dGeometry has no batched (GlobalState-taking)
  // entry point the way SigmaFn/Sources/AuxG do -- the A1 assembly in
  // Matrices.cpp calls the *pointwise* hook per node through a member pointer
  // -- and a State cannot be constructed standalone from Python (see
  // PyState.hpp), so python/Tests/test_trampolines.py had no way at all to
  // drive PyTransportSystem.hpp's pointwise dSigmaFn_dGeometry dispatcher, its
  // optional_override lookup, and the Values cast.
  //
  // A free function rather than a TransportSystem method, deliberately: it
  // adds nothing inheritable or overridable to the interface a physics case
  // implements, unlike a batched virtual would. It builds a State carrying
  // only the given geometry (u/q/sigma/phi are left zero, since this is
  // about the geometry dispatch, not the physics) and calls the pointwise
  // hook directly -- exactly what a C++ test does, and what the real caller
  // does: Matrices.cpp's fieldChainOnNodes builds the A1 column the same way,
  // one pointwise call per node.
  m.def(
      "_test_dSigmaFn_dGeometry",
      [](TransportSystem &sys, Index i, Vector const &geom, Position x, Time t) {
        State s(sys.getNumVars(), sys.getNumScalars(), sys.getNumAux(),
                static_cast<Index>(geom.size()));
        s.geom() = geom;
        Vector out = Vector::Zero(geom.size());
        sys.dSigmaFn_dGeometry(i, out, s, x, t);
        return out;
      },
      py::arg("sys"), py::arg("i"), py::arg("geom"), py::arg("x"), py::arg("t"),
      "Test support only: builds a State carrying the given geometry and calls "
      "the pointwise dSigmaFn_dGeometry dispatcher directly.");

  // An equilibrium model written in Python: tiers 0 and 1 of the field
  // coupling. manta.EquilibriumModel (python/manta/__init__.py) builds the spec
  // from class attributes, as manta.TransportSystem does.
  py::class_<FieldSlot>(m, "GeometrySlot",
                        "One geometry slot an equilibrium model supplies: the only channel from "
                        "the field into the transport physics, read there as State.geom.")
      .def(py::init([](std::string name, std::string description, std::string units, bool output) {
             return FieldSlot{std::move(name), std::move(description), std::move(units), output};
           }),
           py::arg("name"), py::arg("description") = "", py::arg("units") = "", py::arg("output") = true)
      .def_readwrite("name", &FieldSlot::name)
      .def_readwrite("description", &FieldSlot::description)
      .def_readwrite("units", &FieldSlot::units)
      .def_readwrite("output", &FieldSlot::output,
                     "Whether this slot belongs in the output file, unless the GeometryOutputSlots "
                     "key says otherwise. A slot left out is not written and not asked for.")
      .def("__repr__", [](FieldSlot const &f) { return "GeometrySlot('" + f.name + "')"; });

  py::native_enum<EquilibriumResponse>(m, "EquilibriumResponse", "enum.Enum",
                                       "Where an equilibrium model's response dg = G'(p) dp comes from: "
                                       "Differenced, a forward difference of Solve (the default); Model, "
                                       "the model's own applyResponse and applyResponseTranspose.")
      .value("Differenced", EquilibriumResponse::Differenced)
      .value("Model", EquilibriumResponse::Model)
      .finalize();

  // A model's own writer over its own netCDF group: ModelOutput.hpp. Named
  // OutputGroup on the Python side, because that is what it is -- the group the
  // model already owns, with `label`, the field DOFs and the geometry slots in
  // it -- and because `ModelOutput` beside `manta.Output` would read as the
  // same thing.
  //
  // Handed over by reference and never owned here: it lives for the length of a
  // run and is *usable* only inside initialiseOutput, writeOutput and
  // finaliseOutput, which ModelOutput::Scope enforces. So a model that stashes
  // it and writes at its own convenience is refused by the C++ object, naming
  // the group, rather than by a Python-side guard that would have to be kept in
  // step with it.
  py::class_<OutputGroupHandle, std::shared_ptr<OutputGroupHandle>>(m, "OutputGroup")
      .def(
          "add_dimension",
          [](OutputGroupHandle const &h, std::string const &name,
             std::vector<double> const &coordinate) { h.get().addDimension(name, coordinate); },
          py::arg("name"), py::arg("coordinate"),
           "A dimension of the model's own, with its coordinate values, written "
           "as a variable of the same name -- the convention AddArray uses and "
           "the one every netCDF reader understands as an axis.")
      .def(
          "add_variable",
          [](OutputGroupHandle const &h, std::string const &name,
             std::vector<std::string> const &dims, std::string const &description,
             std::string const &units) { h.get().addVariable(name, dims, description, units); },
          py::arg("name"), py::arg("dims"), py::arg("description") = "", py::arg("units") = "",
           "A variable on `dims`, in that order. \"t\" and \"x\" are the run's own "
           "-- a time series is [\"t\"] and a profile on the output grid "
           "[\"t\", \"x\"] -- and any other name must have come from "
           "add_dimension. netCDF grows only the unlimited dimension and only in "
           "first position, so \"t\" is refused anywhere but first.")
      .def(
          "put",
          [](OutputGroupHandle const &h, std::string const &name, py::object values,
             std::optional<size_t> tIndex) {
            h.get().put(name, pyAsMatrix(values, "put"), tIndex);
          },
          py::arg("name"), py::arg("values"), py::arg("t_index") = py::none(),
          "Values for one slice of a time-dependent variable, or the whole of a "
          "time-independent one. Up to two non-time dimensions; put_tensor has "
          "the rest. `t_index` is required exactly when the variable has \"t\".")
      .def(
          "put_tensor",
          [](OutputGroupHandle const &h, std::string const &name, py::object values,
             std::vector<size_t> const &shape, std::optional<size_t> tIndex) {
            h.get().putTensor(name, pyFlattened(values, "put_tensor"), shape, tIndex);
          },
          py::arg("name"), py::arg("values"), py::arg("shape"),
          py::arg("t_index") = py::none(),
          "The same for a variable of any rank: `values` row-major in `shape`, "
          "which must be the variable's non-time dimensions.")
      .def(
          "add_attribute",
          [](OutputGroupHandle const &h, std::string const &name, std::string const &value) {
            h.get().addAttribute(name, value);
          },
          py::arg("name"), py::arg("value"))
      .def_property_readonly("group_name", &OutputGroupHandle::groupName,
                             "The group this writes into, and cannot leave.");

  py::class_<EquilibriumSpec>(m, "EquilibriumSpec")
      .def(py::init([](std::vector<FieldSlot> geometry, std::string label, std::string name,
                       EquilibriumResponse response, bool writesRestart,
                       bool writesOutput) {
             EquilibriumSpec spec{std::move(geometry), std::move(label), std::move(name), response};
             spec.writesRestart = writesRestart;
             spec.writesOutput = writesOutput;
             spec.validate();
             return spec;
           }),
           py::arg("geometry"), py::arg("label"), py::arg("name") = "Field",
           py::arg("response") = EquilibriumResponse::Differenced,
           py::arg("writesRestart") = false, py::arg("writesOutput") = false)
      .def_readonly("geometry", &EquilibriumSpec::geometry)
      .def_readonly("label", &EquilibriumSpec::label)
      .def_readonly("name", &EquilibriumSpec::name)
      .def_readonly("response", &EquilibriumSpec::response)
      .def_readonly("writesRestart", &EquilibriumSpec::writesRestart)
      .def_readonly("writesOutput", &EquilibriumSpec::writesOutput);

  py::class_<EquilibriumModel, PyEquilibriumModel, py::smart_holder>(m, "EquilibriumModel")
      .def(py::init<EquilibriumSpec>(), py::arg("spec"))
      .def_property_readonly("spec", &EquilibriumModel::getSpec)
      .def_property_readonly("nGeometry", &EquilibriumModel::nGeometry)
      .def("responseStep", &EquilibriumModel::responseStep)
      .def("setTolerances", &EquilibriumModel::setTolerances, py::arg("relative"), py::arg("absolute"))
      .def("resetForRun", &EquilibriumModel::resetForRun)
      // Discoverability stubs for the two optional AS-4 hooks (MEQ asked: nothing
      // on the class said they existed, so an adapter could not ask and a Python
      // author had only the docstring). They match the C++ defaults exactly --
      // Adapt says nothing moved, WriteRestart writes nothing -- and are never
      // what the solver reaches: py::get_override returns nothing when the
      // attribute resolves to a cpp_function, so a model that defines no Adapt
      // still falls through to EquilibriumModel::Adapt, and one that defines it
      // in Python still overrides. They take py::object rather than the real
      // types because Equilibrium reaches Python only as the opaque object the
      // model itself returned; binding the C++ signature would need a caster for
      // a type that deliberately has none.
      //
      // Note these are on the base, so `"Adapt" in vars(SomeModel)` is still
      // False -- as it is for Solve, which has worked since tier 0. dir() walks
      // the MRO; vars() does not.
      .def(
          "Adapt",
          [](EquilibriumModel &, py::object, py::object, py::object, py::object, double)
          { return py::none(); },
          py::arg("equilibrium"), py::arg("states"), py::arg("points"), py::arg("weights"),
          py::arg("t"),
          "Offered a safe point to move the model's own mesh at, under "
          "AdaptEquilibrium. Return the equilibrium on the new mesh, or the one you "
          "were handed (or None) to say nothing moved. Raise if this model's own "
          "configuration is not adaptive. The base says nothing moved.")
      .def(
          "WriteRestart", [](EquilibriumModel &, py::object, std::string const &) {},
          py::arg("equilibrium"), py::arg("path"),
          "Write the model's own state beside MaNTA's restart file, at the given "
          "path. Called only when the spec sets writesRestart, since handing the "
          "model the equilibrium at the restart state can cost a solve. The base "
          "writes nothing.")
      .def(
          "InitialEquilibrium",
          [](EquilibriumModel &, py::object, py::object, py::object, double)
          { return py::none(); },
          py::arg("profiles"), py::arg("points"), py::arg("weights"), py::arg("t0"),
          "The equilibrium at the start of a run, solved from the case's physical "
          "profiles rather than from a transport state that does not exist yet. "
          "`profiles` is {name: one value per point} at the basis nodes, empty "
          "when the case declares none. Return None -- the base's answer -- to "
          "say this model has no initial equilibrium, and the case's InitialState "
          "then sees empty geometry rows. A non-null return becomes the warm "
          "start of the run's first Solve and never satisfies a cache lookup: it "
          "is not the equilibrium of the state that is then formed. It must be a "
          "function of its arguments and not of the model's history, or a reused "
          "solver stops matching a fresh one bit for bit.")
      .def(
          "ReadRestart",
          [](EquilibriumModel &, std::string const &, py::object, py::object, py::object,
             double) { return py::none(); },
          py::arg("path"), py::arg("states"), py::arg("points"), py::arg("weights"),
          py::arg("t0"),
          "The model's own state, read back from where WriteRestart put it, as an "
          "equilibrium posed on the restored transport state `states` at this "
          "run's basis nodes `points`. Return None -- the base's answer -- and the "
          "first Solve is cold. Raising is not fatal: the run reports it and "
          "starts cold.")
      .def(
          "OutputGeometry",
          [](EquilibriumModel &, py::object, py::object, std::vector<Index> const &)
          { return py::none(); },
          py::arg("equilibrium"), py::arg("points"), py::arg("slots"),
          "The geometry the output file is written from: rows `slots`, in that "
          "order, at each of `points`, as a (len(slots), len(points)) array. "
          "Asked once a written state, at the plan's AtOutput points, which no "
          "residual visits -- so a model that keeps a snapshot can serve them "
          "without solving again. The base calls Geometry and selects the rows.")
      // The model's own output group, the same shape as Adapt and WriteRestart
      // above: stubs matching the C++ defaults, which write nothing. Called only
      // when the spec sets writesOutput -- the hooks are handed the equilibrium
      // at the state being written, and on a run with WriteGeometry off neither
      // cache is at that state, so finding out would cost an equilibrium solve.
      .def(
          "initialiseOutput", [](EquilibriumModel &, py::object, py::object, double) {},
          py::arg("out"), py::arg("equilibrium"), py::arg("t"),
          "Declare the dimensions and variables of whatever the model wants in "
          "its own group beside the geometry slots -- psi(R, Z) at each slice, a "
          "flux-surface table, a convergence history -- and write the t0 slice. "
          "`out` is valid only inside the call. The base writes nothing.")
      .def(
          "writeOutput",
          [](EquilibriumModel &, py::object, py::object, double, size_t) {},
          py::arg("out"), py::arg("equilibrium"), py::arg("t"), py::arg("t_index"),
          "Write slice `t_index` of what initialiseOutput declared. The base "
          "writes nothing.")
      .def(
          "finaliseOutput", [](EquilibriumModel &, py::object) {}, py::arg("out"),
          "Run once, after the last slice and before the file is closed, for "
          "anything known only at the end. The base writes nothing.")
      .def(
          "prepareGeometry", [](EquilibriumModel &, GeometryPlan const &) {},
          py::arg("plan"),
          "Told every point this run will ask for geometry at, before it asks at "
          "any of them: plan.pointsAt(manta.GeometryCadence.EverySolve) for the "
          "points wanted on every Solve, and AtOutput for the output grid. Set up "
          "whatever you serve them from here; MaNTA never asks anywhere else, so "
          "you may refuse any point the plan does not cover. The base does "
          "nothing.");

  m.def("registerEquilibriumModel", &EquilibriumModels::RegisterEquilibriumModel, py::arg("name"),
        py::arg("factory"),
        "Register an equilibrium model under the name a config file's EquilibriumModel key, or a "
        "Runner.configure dict's, can ask for. factory(config, grid) builds it.");

  m.def("physics_cases", &PhysicsCases::RegisteredNames,
        "Every physics case name manta.Runner(name) will accept, ascending. "
        "Includes the C++ cases compiled into this extension, anything a "
        "loaded plugin registered, and anything registerPhysicsCase was "
        "called with.");

  m.def(
      "load_physics_plugin",
      [](std::string const &path) {
        // RTLD_GLOBAL so a plugin can be linked against another plugin's
        // symbols; RTLD_NOW so an unresolved symbol is reported here rather
        // than at the first call into the case. Both match what runManta does
        // for the PhysicsPlugins key, deliberately -- a plugin must behave the
        // same however it was loaded.
        //
        // The registration is a side effect of loading: the case's
        // PhysicsCaseRegister runs during the shared object's static
        // initialisation and inserts into the same process-global map the
        // built-in cases use. So there is nothing to return, and nothing to
        // keep -- the handle is deliberately not closed, because the map would
        // then hold a factory pointing into unmapped code.
        if (dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL) == nullptr)
          throw std::runtime_error("Could not load physics plugin " + path +
                                   ": " + dlerror());
      },
      py::arg("path"),
      "Load a physics case built outside the MaNTA tree, so that "
      "manta.Runner(name) can reach it. The dict equivalent of a config "
      "file's PhysicsPlugins key. Compile the plugin with the flags "
      "`pkg-config --cflags manta` reports, and do not link it against "
      "-lmanta; see the out-of-tree section of the docs.");

  // A real enum.IntEnum, not a py::enum_, so that its members are ints. Under
  // jit, FFIRunner's slice ops return the outcome as a traced int32 -- a value
  // the compiled program will produce, which no Python enum object can stand
  // for -- and a driver tests it with jnp.equal(outcome,
  // SteadyOutcome.Converged). That needs the member to be a number JAX can read,
  // which a py::enum_ member is not; eagerly it is the same member as ever.
  py::native_enum<SystemSolver::SteadyOutcome>(
      m, "SteadyOutcome", "enum.IntEnum",
      "Why a steady solve, or one slice of one, stopped.\n\n"
      "NotRun: no steady solve has been taken on this solver.\n"
      "Converged: the run's SteadyStateTest was met.\n"
      "OutOfSteps: a budget was spent, MaxContinuationSteps or MaxRejectedSteps. "
      "Not a failure: the state reached is the last accepted one, and "
      "continue_steady() resumes from it and the pseudo-time step.\n"
      "SolverFailed: the solve failed in a way pseudo-transient damping cannot answer.\n"
      "Stalled: SteadyStateTest = Objective only. The Newton correction reached "
      "round-off with an objective's estimated error still above its tolerance; "
      "the state is as converged as the solve can make it.\n"
      "Refined: a sliced solve under DegreeAdaptation converged a level and raised "
      "the degree. Not a failure, and not the end: continue_steady() solves the "
      "next level, starting from this one's answer.\n"
      "MeshLimited: SteadyStateTest = FluxBalance only. The solve is done and the flux "
      "balance is still above its target, which this mesh and degree cannot meet.\n\n"
      "An IntEnum, so a traced outcome compares with the members under jit: "
      "jnp.equal(outcome, SteadyOutcome.Converged).")
      .value("NotRun", SystemSolver::SteadyOutcome::NotRun,
             "No steady solve has been taken on this solver.")
      .value("Converged", SystemSolver::SteadyOutcome::Converged,
             "The run's SteadyStateTest was met.")
      .value("OutOfSteps", SystemSolver::SteadyOutcome::OutOfSteps,
             "A budget was spent: MaxContinuationSteps, or MaxRejectedSteps. Not a "
             "failure: the state reached is the last accepted one, and "
             "continue_steady() resumes from it and the pseudo-time step.")
      .value("SolverFailed", SystemSolver::SteadyOutcome::SolverFailed,
             "The solve failed in a way pseudo-transient damping cannot answer.")
      .value("Stalled", SystemSolver::SteadyOutcome::Stalled,
             "SteadyStateTest = Objective only: the Newton correction reached round-off "
             "with an objective's estimated error still above its tolerance. The state "
             "is as converged as the solve can make it; an objective near zero needs "
             "ObjectiveAbsoluteTolerance.")
      .value("Refined", SystemSolver::SteadyOutcome::Refined,
             "A sliced solve under DegreeAdaptation converged a level and raised the "
             "degree. Not the end: continue_steady() solves the next level from this "
             "one's answer.")
      .value("MeshLimited", SystemSolver::SteadyOutcome::MeshLimited,
             "SteadyStateTest = FluxBalance only: the solve has converged, or its flux "
             "balance has stopped changing, with the balance still above "
             "FluxBalanceTolerance. What is left is the mesh's error: refine it or raise "
             "the degree.")
      .finalize();

  py::class_<PyRunner, py::smart_holder>(m, "Runner")
      .def(py::init<std::shared_ptr<TransportSystem>>())
      // A C++ case by the name a config file's TransportSystem key would give.
      // Registered second, so a TransportSystem object still binds to the
      // overload above rather than being str()'d into this one.
      .def(py::init<std::string>(), py::arg("physics_case"))
      .def_property_readonly("physics_case", &PyRunner::physicsCase,
                             "The registered C++ case name this Runner was "
                             "built from, or \"\" when it was handed a "
                             "transport system object.")
      .def("configure", &PyRunner::configure)
      .def("set_equilibrium_model", &PyRunner::setEquilibriumModel, py::arg("model"),
           "Take the run's geometry from this EquilibriumModel object at the next "
           "configure(), in place of one the dict names. None clears it.")
      .def_property_readonly("equilibrium_model", &PyRunner::getEquilibriumModel)
      // Two overloads: run(tFinal) is the usual way in, run() uses the
      // configuration's t_final -- the same key a config file must carry.
      .def("run", static_cast<void (PyRunner::*)(double)>(&PyRunner::run))
      .def("run", static_cast<void (PyRunner::*)()>(&PyRunner::run))
      .def("run_ss", &PyRunner::run_ss)
      .def("start_steady", &PyRunner::start_steady, py::arg("estimate") = true)
      .def("continue_steady", &PyRunner::continue_steady,
           py::arg("estimate") = true)
      .def("finish_steady", &PyRunner::finish_steady)
      .def("abandon_steady", &PyRunner::abandon_steady)
      .def("steadyStats", &PyRunner::steadyStats)
      .def("G", &PyRunner::G)
      .def("getAdjointGradients", &PyRunner::getAdjointGradients)
      .def("objectiveEstimate", &PyRunner::objectiveEstimate)
      .def("solve_adjoint", &PyRunner::solve_adjoint, py::arg("g") = py::none(),
           "Solve the adjoint J^T z = dG/dy at the current state for objective "
           "g, or for every objective when g is None, from the last Jacobian "
           "build and without calling the physics. Read the answer with "
           "adjoint_state() and objective_sensitivity().")
      .def("adjoint_state", &PyRunner::adjoint_state, py::arg("g"),
           "The adjoint state z of objective g, as nodal arrays per variable, "
           "the traces and the field DOFs. Needs solve_adjoint() at this state.")
      .def("objective_gradient", &PyRunner::objective_gradient, py::arg("g"),
           "dG/dy for objective g at the current state, in adjoint_state()'s "
           "layout: the right-hand side of the adjoint solve.")
      .def("objective_sensitivity", &PyRunner::objective_sensitivity,
           py::arg("g"),
           "dG/dGamma for objective g: how G moves with the flux and the "
           "sources the case returns, per physics node and variable. Needs "
           "solve_adjoint() at this state.")
      .def("getSolution", &PyRunner::getSolution)
      .def("getDerivative", &PyRunner::getDerivative)
      .def("getPostprocessedSolution", &PyRunner::getPostprocessedSolution)
      .def("getCellBoundaries", &PyRunner::getCellBoundaries)
      .def("get_address", [](const PyRunner &runner) // needed for xla interface
           { return reinterpret_cast<std::uint64_t>(&runner); });
#ifdef XLA_FFI
  m.def("runner_ffi_ops", []() {
    py::dict ffi_ops;
    ffi_ops["get_solution_ffi"] = EncapsulateFfiCall(get_solution_ffi_ops);
    ffi_ops["get_adjoint_gradients_ffi"] =
        EncapsulateFfiCall(get_adjoint_gradients_ffi_ops);
    ffi_ops["get_g_val"] = EncapsulateFfiCall(get_g_val_ffi_ops);
    ffi_ops["run_ffi"] = EncapsulateFfiCall(run_ffi_ops);
    ffi_ops["run_ss_ffi"] = EncapsulateFfiCall(run_ss_ffi_ops);
    ffi_ops["start_steady_ffi"] = EncapsulateFfiCall(start_steady_ffi_ops);
    ffi_ops["continue_steady_ffi"] = EncapsulateFfiCall(continue_steady_ffi_ops);
    ffi_ops["finish_steady_ffi"] = EncapsulateFfiCall(finish_steady_ffi_ops);
    ffi_ops["abandon_steady_ffi"] = EncapsulateFfiCall(abandon_steady_ffi_ops);
    return ffi_ops;
  });
#ifdef CUDA
  m.def("runner_ffi_ops_cuda", []() {
    py::dict ffi_ops;
    ffi_ops["get_solution_ffi_cuda"] =
        EncapsulateFfiCall(get_solution_ffi_ops_cuda);
    ffi_ops["get_adjoint_gradients_ffi_cuda"] =
        EncapsulateFfiCall(get_adjoint_gradients_ffi_ops_cuda);
    return ffi_ops;
  });
#endif
#endif
};

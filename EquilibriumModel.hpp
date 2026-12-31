#ifndef EQUILIBRIUMMODEL_HPP
#define EQUILIBRIUMMODEL_HPP

#include <Eigen/Core>
#include <Eigen/Dense>

#include "GeometryPlan.hpp"
#include "FieldModelSpec.hpp"
#include "State.hpp"
#include "Types.hpp"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// By reference only, in the three output hooks below: a model header has no
// business pulling netCDF into every translation unit that includes it.
class ModelOutput;

/*
    A magnetic equilibrium as a black box: tier 0 of the field coupling
    (docs/field_coupling.rst).

    What the transport needs from the field is one map, from the transport state
    at the physics nodes to the geometry at them, g = G(p). A tier-0 model
    supplies exactly that and nothing else -- no unknowns in MaNTA's state
    vector, no residual, no derivatives -- which is what a code driven as a
    black box (VMEC, DESC) can actually answer.

    The solver holds the answer as a cache, not as unknowns:

      * Solve is called whenever the transport input changes, and only then: a
        repeated residual at one state, or a Jacobian build at the last
        residual's state, reuses the last equilibrium. The input is the
        transport state at the basis nodes, every variable, as a FieldModel's
        residual is handed it.
      * Geometry is then asked for the slots at whichever points the solver is
        about to evaluate the physics at.
      * At tier 0 (FieldCoupling = "consistent") the Jacobian carries no
        coupling: the transport derivatives are taken at the geometry of the
        build's state, held fixed. So the solver's Newton converges linearly in
        the coupling, which is the price of asking for nothing but G.
      * At tier 1 (FieldCoupling = "reduced") it carries G' too, through
        applyResponse -- by default a forward difference of Solve, so a model
        still need supply nothing but G, and pays in equilibrium solves rather
        than in Newton iterations.

    `Equilibrium` is opaque to the solver. It holds whatever the model caches --
    a spline, Fourier coefficients, a file handle -- and the solver only stores
    the most recent one and hands it back as the warm start for the next Solve.
 */
class Equilibrium
{
public:
    virtual ~Equilibrium() = default;

private:
    // The response EquilibriumModel::applyResponseTranspose's default assembles,
    // kept with the equilibrium it is the derivative at: so it is built once per
    // equilibrium whatever number of objectives or iterations transpose it, and
    // cannot outlive it. Keyed on the points it was assembled for.
    friend class EquilibriumModel;
    mutable std::vector<Position> assembledInputPoints, assembledGeometryPoints;
    mutable Matrix assembledResponse;
};

/// Where a model's response G'(p) dp comes from (EquilibriumModel::applyResponse).
///
/// `Differenced` is the default implementation, a forward difference of Solve;
/// `Model` declares that the model overrides applyResponse with its own, exact,
/// derivative. Declared as data rather than inferred from the override, the way
/// SystemSpec::geometryDerivatives is, because a default that differences looks
/// from outside exactly like one that does not.
enum class EquilibriumResponse
{
    Differenced,
    Model,
};

/// What a tier-0 model is, as data: FieldModelSpec without the unknowns.
///
/// `name` is the netCDF group the geometry slots are written into and `label`
/// names the coordinate they are a function of, exactly as for a FieldModel, and
/// they are checked the same way.
struct EquilibriumSpec
{
    std::vector<FieldSlot> geometry;
    std::string label;
    std::string name = "Field";
    EquilibriumResponse response = EquilibriumResponse::Differenced;

    /// Whether the model overrides WriteRestart and has state of its own to
    /// carry across a restart (MEQ's mesh and iterate; AS-4 item 4).
    ///
    /// Declared as data rather than inferred from the override, for
    /// `response`'s reason: a default that writes nothing looks from outside
    /// exactly like one that does. It is load-bearing and not merely tidy.
    /// Writing the model's restart means handing it the equilibrium at the
    /// state the restart file holds, and if neither cache is at that state --
    /// which is every run with WriteGeometry off, whose output path asked the
    /// model for nothing -- that costs an equilibrium solve. A model with no
    /// restart to write must not pay it, and
    /// write_geometry_off_asks_nothing_for_output is the test that says so.
    bool writesRestart = false;

    /// Whether the model writes anything of its own into its output group
    /// (initialiseOutput / writeOutput / finaliseOutput).
    ///
    /// Declared as data for `writesRestart`'s reason, and it is load-bearing
    /// for the same one: the hooks are handed the equilibrium at the state
    /// being written, and on a run with WriteGeometry off neither cache is at
    /// that state -- the output path asked the model for nothing -- so finding
    /// out would cost an equilibrium solve. A model with nothing of its own to
    /// write must not pay it, and model_output_off_asks_nothing says so.
    bool writesOutput = false;

    Index nGeometry() const { return static_cast<Index>(geometry.size()); }

    void validate() const
    {
        if (geometry.empty())
            throw std::invalid_argument(
                "EquilibriumSpec: an equilibrium model must declare at least one geometry slot; "
                "geometry is its only channel into the transport physics");
        if (label.empty())
            throw std::invalid_argument("EquilibriumSpec: the spatial label must be named");
        if (name.empty())
            throw std::invalid_argument("EquilibriumSpec: the output group name cannot be empty");
        FieldModelSpec::checkNetCDFName(name, "output group name");
        for (size_t i = 0; i < geometry.size(); ++i)
        {
            if (geometry[i].name.empty())
                throw std::invalid_argument("EquilibriumSpec: an unnamed geometry slot");
            FieldModelSpec::checkNetCDFName(geometry[i].name, "geometry slot");
            for (size_t j = i + 1; j < geometry.size(); ++j)
                if (geometry[i].name == geometry[j].name)
                    throw std::invalid_argument("EquilibriumSpec: duplicate geometry slot name '" +
                                                geometry[i].name + "'");
        }
    }
};

class EquilibriumModel
{
public:
    explicit EquilibriumModel(EquilibriumSpec spec_) : spec(std::move(spec_)) { spec.validate(); }
    virtual ~EquilibriumModel() = default;

    EquilibriumSpec const &getSpec() const { return spec; }
    Index nGeometry() const { return spec.nGeometry(); }

    /// The equilibrium for this transport state.
    ///
    /// `states` are the transport variables at the basis nodes -- every
    /// component, and no global scalars: geometry is a function of the
    /// transport state alone -- `points` those nodes and `weights` the
    /// quadrature weights that integrate a nodal function over the domain. `warm` is this model's own last answer in the
    /// current run, or null on the run's first Solve.
    ///
    /// A failure to converge should throw: inside a residual it is a recoverable
    /// failure, and the integrator cuts its step.
    virtual std::unique_ptr<Equilibrium> Solve(GlobalState const &states,
                                               std::vector<Position> const &points,
                                               Vector const &weights, Time t,
                                               Equilibrium const *warm) = 0;

    /// The equilibrium of the case's *physical* profiles, at t0, before any
    /// transport state exists. Stage 2 of the three an initial state formed
    /// from the geometry is built in; docs/field_coupling.rst, "An initial
    /// state formed from the geometry", has all three.
    ///
    /// This is what breaks the chicken-and-egg at t0: the
    /// geometry is a function of the transport state and the initial state is
    /// a function of the geometry, so neither exists first -- but the physical
    /// profiles depend on neither, and a table-driven solve from them does.
    ///
    /// `profiles` are the case's, by name, at `points` (the basis nodes), with
    /// `weights` the quadrature weights that integrate a nodal function over
    /// the domain; they are empty when the case declares no profiles, which
    /// leaves a model solving from its own configuration. Called once per run,
    /// from setInitialConditions, and never on a restart -- the file holds the
    /// state.
    ///
    /// **Null means "this model has no initial equilibrium"**, which is the
    /// default and today's behaviour: the case's InitialState hook then sees
    /// empty geometry rows. A non-null return becomes the warm start of the
    /// run's first Solve, stored under an empty cache key so that it can never
    /// satisfy a lookup -- it is not the equilibrium of the state that is then
    /// formed, and must not be served as one.
    ///
    /// It must be a function of its arguments and not of the model's history,
    /// or a reused solver stops matching a fresh one bit for bit.
    virtual std::unique_ptr<Equilibrium> InitialEquilibrium(InitialProfiles const & /*profiles*/,
                                                            std::vector<Position> const & /*points*/,
                                                            Vector const & /*weights*/, Time /*t0*/)
    {
        return nullptr;
    }

    /// The geometry slots of `e` at each of `points`: g is (nGeometry, points.size()).
    virtual void Geometry(MatrixRef g, Equilibrium const &e, std::vector<Position> const &points) = 0;

    /// The geometry the output file is written from: rows `slots`, in that
    /// order, at each of `points`. `out` is (slots.size(), points.size()).
    ///
    /// Distinct from Geometry because the two are not the same job. Geometry is
    /// asked inside the solve, at the points the discretisation uses, and has to
    /// be cheap. This is asked once a write, at the output grid, which is points
    /// no residual visits -- and a model that keeps a snapshot of its own answer
    /// can serve them from it without solving again, while a model that cannot
    /// keeps the default. Both are announced in advance (GeometryPlan.hpp,
    /// GeometryCadence::AtOutput), so neither is a surprise.
    ///
    /// The default is Geometry over every slot, with the wanted rows selected:
    /// exactly what the output path did before this hook existed.
    virtual void OutputGeometry(MatrixRef out, Equilibrium const &e,
                                std::vector<Position> const &points,
                                std::vector<Index> const &slots)
    {
        Matrix all = Matrix::Zero(nGeometry(), static_cast<Eigen::Index>(points.size()));
        Geometry(all, e, points);
        for (size_t r = 0; r < slots.size(); ++r)
            out.row(static_cast<Eigen::Index>(r)) = all.row(slots[r]);
    }

    /// The response of the geometry to the input, dg = G'(p) dp: tier 1.
    ///
    /// `e` is the equilibrium Solve returned for `states` (on `inputPoints`, with
    /// `weights`, at `t`), `dp` a direction in that same space -- every component
    /// of the transport state at the basis nodes -- and dg is filled as
    /// (nGeometry, geometryPoints.size()), at the points the solver evaluates the
    /// physics at.
    ///
    /// The default is a forward difference of Solve, warm-started from `e`: one
    /// equilibrium solve per call, at a step of responseStep() relative to the
    /// input (see the definition). A model that can do better -- a code with its
    /// own linearisation, or FieldModelEquilibrium -- overrides this and declares
    /// EquilibriumResponse::Model in its spec.
    virtual void applyResponse(MatrixRef dg, Equilibrium const &e, GlobalState const &states,
                               GlobalState const &dp, std::vector<Position> const &inputPoints,
                               Vector const &weights, Time t,
                               std::vector<Position> const &geometryPoints);

    /// The transposed response, dp = G'(p)^T dg: the adjoint at tier 1.
    ///
    /// `dg` is (nGeometry, geometryPoints.size()), a sensitivity to the geometry
    /// at the points the physics is evaluated at, and `dp` arrives zeroed and
    /// shaped like `states`; its Variable, Derivative, Flux and Aux rows are
    /// filled. The other arguments are applyResponse's.
    ///
    /// **The default assembles G' and transposes it**: one applyResponse per
    /// component of the input -- every row of Variable, Derivative, Flux and Aux
    /// at every input point, so (3 nVars + nAux) times the number of points --
    /// which under the differenced applyResponse is that many equilibrium
    /// solves. Assembled once per equilibrium and kept on it, so every further
    /// call at that equilibrium is a matrix product. A forward difference has no
    /// transpose action of its own; the assembled matrix is the only one there
    /// is. A model that has one -- a code with an adjoint, or
    /// FieldModelEquilibrium -- overrides this, and declares
    /// EquilibriumResponse::Model as it does for applyResponse.
    virtual void applyResponseTranspose(GlobalState &dp, Equilibrium const &e, GlobalState const &states,
                                        Matrix const &dg, std::vector<Position> const &inputPoints,
                                        Vector const &weights, Time t,
                                        std::vector<Position> const &geometryPoints);

    /// The relative step the default applyResponse takes. sqrt(eps), which is
    /// right for an equilibrium converged to round-off. A model that converges
    /// only to a tolerance tol should return about sqrt(tol), or the difference
    /// is its own convergence error divided by the step.
    virtual double responseStep() const;

    /// How accurately the geometry has to be resolved, relative and absolute,
    /// in the units of the slots. Handed over once per run, from initialize().
    ///
    /// An equilibrium converged no tighter than its own looser tolerance puts
    /// that error into every residual, where the integrator reads it as local
    /// error and cuts its step for it. So the solver asks for well below the
    /// run's own tolerances. Return false if that cannot be met: the run goes
    /// ahead, with a warning naming the model.
    virtual bool setTolerances(double /*relative*/, double /*absolute*/) { return true; }

    /// Called at the start of every run, from initialize()'s unconditional
    /// part. The solver drops its own cached equilibrium there too, so a reused
    /// solver starts from the same cold state as a fresh one.
    virtual void resetForRun() {}

    /// Every point this run will ask for geometry at, before it asks
    /// (GeometryPlan.hpp). A model may set up whatever it serves them from --
    /// freezing the lines an equilibrium code extracts, sizing a buffer,
    /// compiling for a batch shape -- and may refuse any point outside the
    /// plan, because MaNTA undertakes never to ask at one.
    ///
    /// Offered on every run, from initialize()'s unconditional part before the
    /// first Solve; the model is told only when the plan differs from the last
    /// one it was handed, so an unchanged configuration rebuilds nothing. The
    /// plan is a function of the discretisation and the configuration alone, so
    /// a restart, a reused solver and a switch between a steady solve and a
    /// time march are all the same plan.
    virtual void prepareGeometry(std::shared_ptr<const GeometryPlan> /*plan*/) {}

    /// Offer the plan. Not virtual: the comparison belongs to every model, and
    /// what a model overrides is what to do when it changes. Held here rather
    /// than on the solver so that a model used by two solvers in turn is told
    /// when *their* plans differ and not otherwise.
    void deliverGeometryPlan(std::shared_ptr<const GeometryPlan> plan)
    {
        if (m_geometryPlan && *m_geometryPlan == *plan)
            return;
        m_geometryPlan = std::move(plan);
        prepareGeometry(m_geometryPlan);
    }

    /// The last plan this model was handed, or null if it has not been handed
    /// one.
    GeometryPlan const *geometryPlan() const { return m_geometryPlan.get(); }

    /// The model's chance to move its own mesh, at a safe point.
    ///
    /// Called only from a safe point -- an accepted step at an output time, or
    /// the start of a resumed steady slice -- and never from a residual, a
    /// Jacobian build, IDACalcIC or KINSOL, so an adapt can never fall between
    /// a residual and the Jacobian that linearises it. Only when
    /// AdaptEquilibrium is set: a model whose own configuration is not adaptive
    /// is entitled to throw, so the solver does not ask unless it was told to.
    ///
    /// `e` is the equilibrium at (states, points, weights, t); the other
    /// arguments are Solve's, and name the same state.
    ///
    /// **Null means unchanged** -- the model kept the mesh it had, or its adapt
    /// failed and left itself as it was. A non-null return is a new equilibrium
    /// at the same inputs on a new mesh, and the solver then drops everything
    /// built on the old one: the output cache, tier 1's reduced blocks, and
    /// IDA's or the Newton loop's factorisation.
    ///
    /// Null rather than "return the argument" because Solve returns a
    /// unique_ptr and the cache holds a shared_ptr<Equilibrium const>: a C++
    /// model has no way to hand back the equilibrium it was lent. A Python
    /// model returns the object it was given, and the trampoline maps that
    /// identity to null.
    virtual std::unique_ptr<Equilibrium> Adapt(Equilibrium const & /*e*/,
                                               GlobalState const & /*states*/,
                                               std::vector<Position> const & /*points*/,
                                               Vector const & /*weights*/, Time /*t*/)
    {
        return nullptr;
    }

    /// The model's own restart data for `e`, written at `path` beside each of
    /// MaNTA's restart files, so that a restart resumes the model's state as
    /// well as the transport's.
    ///
    /// `path` is `<base>.restart.<name>.nc` with `<name>` the spec's name
    /// lowercased, and `e` is the equilibrium at the state the restart file
    /// holds -- which at an output time is the output cache's, not the last
    /// one Solve returned.
    ///
    /// The default writes nothing, and a model with no state to carry should
    /// leave it that way: an empty file is worse than no file, because a
    /// restart would find it and read it as authoritative.
    virtual void WriteRestart(Equilibrium const & /*e*/, std::string const & /*path*/) {}

    /// The other half: the model's own restart data read back, at the start of
    /// a restarted run, from the file WriteRestart wrote.
    ///
    /// `path` is derived from the restart file the run was actually loaded
    /// from -- `RestartFile` names it, and it need not be
    /// `<OutputFilename>.restart.nc` -- with `.nc` replaced by
    /// `.<name>.nc`, `<name>` being the spec's name lowercased. **It is called
    /// only when that file exists**, so a model that wrote nothing is never
    /// asked, and `writesRestart` does not gate it: reading a file costs no
    /// equilibrium solve, and a flag between a model and a free hook is a flag
    /// that gets forgotten.
    ///
    /// **What it returns becomes the warm start of the run's first `Solve`**,
    /// under a cache key that can never satisfy a lookup -- exactly as the
    /// initial equilibrium does on a cold run. Null, the default, means the
    /// first `Solve` is cold and content-driven, which is what every restarted
    /// coupled run gets today.
    ///
    /// It takes `Solve`'s arguments and not just the path, where WriteRestart
    /// takes only the equilibrium, and the asymmetry is the point: the writer
    /// is handed an equilibrium that already carries everything, while the
    /// reader has a file and must be able to *pose* on the restored state --
    /// read its mesh from the file, then answer at the state the run is
    /// resuming from. `states` is the restored transport state at `points`,
    /// which are this run's basis nodes.
    ///
    /// Throwing is not fatal: the run reports it and starts cold.
    virtual std::unique_ptr<Equilibrium> ReadRestart(std::string const & /*path*/,
                                                     GlobalState const & /*states*/,
                                                     std::vector<Position> const & /*points*/,
                                                     Vector const & /*weights*/, Time /*t0*/)
    {
        return nullptr;
    }

    // ---- The model's own output -----------------------------------------
    //
    /// Whatever the model wants in its own netCDF group, beside the geometry
    /// slots MaNTA writes there: psi(R, Z) at each
    /// slice, a flux-surface table, a convergence history.
    ///
    /// Called only when the spec sets `writesOutput`, and only on the run's
    /// output file -- never on either restart file, which carries what is
    /// needed to reconstruct MaNTA's state and nothing derived. `e` is the
    /// equilibrium at the state being written, which at an output time is the
    /// output cache's and not the last one Solve returned.
    ///
    /// initialiseOutput declares the dimensions and variables and writes the
    /// t0 slice; writeOutput writes slice `tIndex`; finaliseOutput runs once,
    /// after the last slice and before the file is closed, for anything that
    /// is known only at the end. `out` is valid only inside the call: a model
    /// that keeps it and writes later is refused, naming the group.
    virtual void initialiseOutput(ModelOutput & /*out*/, Equilibrium const & /*e*/, Time /*t*/) {}
    virtual void writeOutput(ModelOutput & /*out*/, Equilibrium const & /*e*/, Time /*t*/,
                             size_t /*tIndex*/)
    {
    }
    virtual void finaliseOutput(ModelOutput & /*out*/) {}

protected:
    EquilibriumSpec spec;

private:
    // The last plan delivered. Not reset for a run: an unchanged plan is one a
    // model has already prepared for, and telling it again is the cost this
    // avoids.
    std::shared_ptr<const GeometryPlan> m_geometryPlan;
};

// ---- the registry -------------------------------------------------------------
//
// The FieldModel registry's pattern exactly: a process-global map filled by
// static initialisers, a duplicate name and an unknown one both thrown, and
// each model handed the parsed config file and the grid, so it reads its own
// table. `EquilibriumModel = "<name>"` selects one; a model built outside this
// tree reaches the map through PhysicsPlugins the way a physics case does.

#include "gridStructures.hpp"
#include <toml.hpp>

#include <functional>
#include <map>

template <typename T>
std::unique_ptr<EquilibriumModel> createEquilibriumModel(toml::value const &config, Grid const &grid)
{
    return std::make_unique<T>(config, grid);
}

struct EquilibriumModels
{
public:
    typedef std::function<std::unique_ptr<EquilibriumModel>(toml::value const &, Grid const &)> function_type;
    typedef std::map<std::string, function_type> map_type;

    static std::unique_ptr<EquilibriumModel> InstantiateEquilibriumModel(std::string const &s,
                                                                         toml::value const &config,
                                                                         Grid const &grid);

    // Throws on a duplicate name, as the other two registries do.
    static void RegisterEquilibriumModel(std::string const &s, function_type creator);

protected:
    static map_type *getMap();

public:
    static map_type *map;
};

template <typename T>
struct EquilibriumModelRegister
{
    explicit EquilibriumModelRegister(std::string const &name)
    {
        EquilibriumModels::RegisterEquilibriumModel(name, createEquilibriumModel<T>);
    }
};

// A model only appears if its object file is linked in -- nothing references it
// directly, so a missing entry is a link-line problem with no compile error.
#define REGISTER_EQUILIBRIUM_MODEL_HEADER(T) static EquilibriumModelRegister<T> registerEquilibriumModel_##T;
#define REGISTER_EQUILIBRIUM_MODEL_IMPL(T) EquilibriumModelRegister<T> T::registerEquilibriumModel_##T(#T);

#endif // EQUILIBRIUMMODEL_HPP

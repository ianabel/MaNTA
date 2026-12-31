#ifndef FIELDMODEL_HPP
#define FIELDMODEL_HPP

#include <Eigen/Core>
#include <Eigen/Dense>

#include "GeometryPlan.hpp"
#include "FieldModelSpec.hpp"
#include "State.hpp"
#include "Types.hpp"

#include <memory>

// By reference only, in the three output hooks below: a model header has no
// business pulling netCDF into every translation unit that includes it.
class ModelOutput;

/*
    A magnetic-field model: a set of unknowns `psi` carried in the IDA vector,
    an algebraic (or differential) residual constraining them, and a geometry
    map from (psi, x) to the metric fields the transport physics reads.

    The residual is evaluated on every residual call. That is affordable
    because it is the *constraint*, not a solve: the model's own Newton is
    subsumed into IDA's, so its Jacobian is applied once per Newton iteration
    rather than being iterated to convergence per call. See the spec's reading
    of refs/NewtonGSMFEM.pdf.
 */
class FieldModel
{
public:
    explicit FieldModel(FieldModelSpec spec_) : spec(std::move(spec_))
    {
        spec.validate();
        B.setZero(spec.nFieldDOF(), spec.nFieldDOF());
    }
    virtual ~FieldModel() = default;

    FieldModelSpec const &getSpec() const { return spec; }
    Index nFieldDOF() const { return spec.nFieldDOF(); }
    Index nGeometry() const { return spec.nGeometry(); }
    bool isFieldDOFDifferential(Index i) const { return spec.dofs[i].differential; }

    // ---- Residual -------------------------------------------------------

    /// The constraint rows. `out` is length nFieldDOF and arrives zeroed.
    /// `states` and `points` are the transport solution sampled on the k+1
    /// basis nodes -- every component, no global scalars and no geometry: the
    /// field is a function of the transport state alone -- and `weights` is
    /// one quadrature weight per node, so Int f dx is weights.dot(f_at_nodes).
    /// With the spec's readsTransportTimeDerivatives set, `states` also
    /// carries du/dt, read as states[j].udot(v); otherwise udot reads zero.
    ///
    /// A model that cannot evaluate at this state (no x-point, a boundary that
    /// has left the domain) must throw. static_residual catches and returns 1,
    /// which IDA treats as recoverable and retries with a smaller step.
    virtual void FieldResidual(VectorRef out, Vector const &psi, Vector const &dpsidt,
                               GlobalState const &states, std::vector<Position> const &points,
                               Vector const &weights, Time t) = 0;

    /// d/dt of the rows above with every other argument held fixed: their
    /// explicit time dependence -- a coil current programmed in time, say.
    /// `out` arrives zeroed, and zero is the default.
    virtual void dFieldResidual_dt(VectorRef, Vector const &, Vector const &, GlobalState const &,
                                   std::vector<Position> const &, Vector const &, Time)
    {
    }

    // ---- Geometry -------------------------------------------------------

    /// The metric at one point. `out` is length nGeometry and arrives zeroed.
    virtual void Geometry(VectorRef out, Vector const &psi, Position x, Time t) = 0;

    /// The geometry the output file is written from: rows `slots`, in that
    /// order, at each of `points`. `out` is (slots.size(), points.size()).
    /// See EquilibriumModel::OutputGeometry for why this is a hook of its own.
    ///
    /// The default is Geometry point by point with the wanted rows selected,
    /// which is exactly what the output path did before this hook existed --
    /// so a field model that overrides nothing writes the same bytes.
    virtual void OutputGeometry(MatrixRef out, Vector const &psi,
                                std::vector<Position> const &points,
                                std::vector<Index> const &slots, Time t)
    {
        Vector col(nGeometry());
        for (size_t j = 0; j < points.size(); ++j)
        {
            col.setZero();
            Geometry(col, psi, points[j], t);
            for (size_t r = 0; r < slots.size(); ++r)
                out(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(j)) = col(slots[r]);
        }
    }

    /// d(geometry slot g)/d(psi_m), shape (nGeometry, nFieldDOF), arrives zeroed.
    virtual void dGeometry_dpsi(MatrixRef out, Vector const &psi, Position x, Time t) = 0;

    // ---- Derivatives of the residual ------------------------------------

    /// Every field row's derivative at once, in the shape ScalarGPrime uses.
    ///
    ///   dR    -- indexed by field row, d(row)/d(transport DOF at each node)
    ///   dRdot -- the same against d/dt of the transport DOFs
    ///   dRdpsi, dRddpsidt -- (nFieldDOF, nFieldDOF), the model's own block
    ///
    /// All four arrive zeroed. Reporting every row at once is deliberate: it is
    /// what lets a model that solves a coupled system internally do so once.
    ///
    /// dRdot is nonzero only for a model whose spec sets
    /// readsTransportTimeDerivatives: its rows then read du/dt through the
    /// states' udot, and dRdot[f].Variable() is d(row)/d(u') at each node. The
    /// solver weights it by alpha, beside dRddpsidt.
    ///
    /// What must *not* go there is d(row)/d(psi'). That belongs in dRddpsidt,
    /// the block IDA's alpha multiplies on the field's own unknowns and which
    /// initialize() checks a differential DOF against; written into dRdot it
    /// would land in the A2 coupling row at the wrong DOFs entirely, and
    /// nothing would say so -- A2 is only ever applied, never assembled or
    /// printed.
    virtual void FieldResidualPrime(FunctionalDerivativeArray &dR, FunctionalDerivativeArray &dRdot,
                                    MatrixRef dRdpsi, MatrixRef dRddpsidt,
                                    Vector const &psi, Vector const &dpsidt,
                                    GlobalState const &states, std::vector<Position> const &points,
                                    Vector const &weights, Time t) = 0;

    // ---- Initial condition ----------------------------------------------

    /// The starting guess for psi. Arrives zeroed.
    virtual void InitialFieldValue(VectorRef out) = 0;

    // ---- The model's own restart data ------------------------------------
    //
    /// Whatever the model needs to resume that is not in `psi`: a mesh, an
    /// iterate, an open session.
    ///
    /// `psi` itself is **not** what these are for. At tier 2 it is a solver
    /// unknown and travels in MaNTA's own restart file like any other degree
    /// of freedom; it is handed here only as context, so a model can check the
    /// file against the state it is being resumed at. At tier 0, behind
    /// `FieldModelEquilibrium`, psi is the model's alone and is the obvious
    /// thing to put in the file -- and the way it comes back is that a model
    /// which restored it returns it from `InitialFieldValue`, which
    /// `FieldModelEquilibrium::Solve` asks for when it has no warm start.
    ///
    /// `path` is `<the run's restart file, minus .nc>.<name>.nc`, `<name>`
    /// being the spec's name lowercased -- the same file on both halves.
    ///
    /// The write is gated by `FieldModelSpec::writesRestart`; the read is
    /// called whenever the file exists and is gated by nothing, because
    /// reading costs nothing and a flag in front of a free hook is a flag that
    /// gets forgotten. Both default to doing nothing, and a model with no
    /// state to carry should leave them that way: an empty file is worse than
    /// no file, because the reader would find it and read it as authoritative.
    ///
    /// Throwing from either is not fatal: the run reports it and carries on,
    /// cold.
    virtual void WriteRestart(Vector const & /*psi*/, std::string const & /*path*/) {}
    virtual void ReadRestart(Vector const & /*psi*/, std::string const & /*path*/) {}

    /// The same, given the case's physical profiles at the basis nodes: stage 2
    /// of the three an initial state formed from the geometry is built in.
    /// `weights` integrates a nodal function over the domain, as FieldResidual's
    /// does.
    ///
    /// The default forwards to the hook above, so a model that knows nothing of
    /// profiles is untouched. A model that implements this is how psi0 -- and
    /// so the geometry the case's initial state is formed on -- becomes good:
    /// the chicken-and-egg mismatch is exactly the size of psi0's error, and
    /// it is
    /// zero for a differential psi and IDACalcIC's correction for an algebraic
    /// one.
    ///
    /// It must be a function of its arguments, for InitialEquilibrium's reason.
    ///
    /// **Not an overload of InitialFieldValue**, deliberately: a model that
    /// overrode only the hook above would then hide this one, which
    /// -Woverloaded-virtual makes a hard error in this build. A distinct name
    /// costs a longer line and nothing else.
    virtual void InitialFieldFromProfiles(VectorRef out, InitialProfiles const & /*profiles*/,
                                          std::vector<Position> const & /*points*/,
                                          Vector const & /*weights*/, Time /*t0*/)
    {
        InitialFieldValue(out);
    }

    // ---- The model's own output -----------------------------------------

    /// Whatever the model wants in its own netCDF group, beside the field DOFs
    /// and geometry slots MaNTA writes there.
    /// EquilibriumModel's three hooks exactly, with the field unknowns in place
    /// of the equilibrium: called only when the spec sets `writesOutput`, only
    /// on the run's output file and never on a restart file, and `out` is valid
    /// only inside the call.
    virtual void initialiseOutput(ModelOutput & /*out*/, Vector const & /*psi*/, Time /*t*/) {}
    virtual void writeOutput(ModelOutput & /*out*/, Vector const & /*psi*/, Time /*t*/,
                             size_t /*tIndex*/)
    {
    }
    virtual void finaliseOutput(ModelOutput & /*out*/) {}

    // ---- The model's own Jacobian solve ---------------------------------

    /// Assemble B = dRdpsi + alpha * dRddpsidt and prepare a solve. The default
    /// stores B densely and factorises it with a partial-pivot LU, which is
    /// right for a small block and is what the manufactured clients use. A
    /// model with a large or structured block overrides all four of the
    /// following; this is the seam a real Grad-Shafranov solver plugs into.
    virtual void updateFieldJacobian(MatrixRef dRdpsi, MatrixRef dRddpsidt, double alpha)
    {
        B = dRdpsi + alpha * dRddpsidt;
        Blu.compute(B);
    }

    virtual void applyB(VectorRef out, Vector const &v) const { out = B * v; }
    virtual void applyBTranspose(VectorRef out, Vector const &v) const { out = B.transpose() * v; }

    virtual void solveB(VectorRef out, Vector const &rhs) const
    {
        // Never slice an Eigen solve() result: assign first.
        Vector x = Blu.solve(rhs);
        out = x;
    }

    virtual void solveBTranspose(VectorRef out, Vector const &rhs) const
    {
        Vector x = Blu.transpose().solve(rhs);
        out = x;
    }

    /// Discard anything cached for one run. Called from
    /// SystemSolver::initialize on every run, because initialize() skips
    /// initialiseMatrices() when already initialised -- the RF_cellwise trap,
    /// which made a reused solver take its initial condition from the previous
    /// run's final state.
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

protected:
    FieldModelSpec spec;
    Matrix B;
    Eigen::PartialPivLU<Matrix> Blu;

private:
    // The last plan delivered. Not reset for a run: an unchanged plan is one a
    // model has already prepared for, and telling it again is the cost this
    // avoids.
    std::shared_ptr<const GeometryPlan> m_geometryPlan;
};

#include "gridStructures.hpp"
#include <toml.hpp>

#include <functional>
#include <map>

template <typename T>
std::unique_ptr<FieldModel> createFieldModel(toml::value const &config, Grid const &grid)
{
    return std::make_unique<T>(config, grid);
}

struct FieldModels
{
public:
    typedef std::function<std::unique_ptr<FieldModel>(toml::value const &, Grid const &)> function_type;
    typedef std::map<std::string, function_type> map_type;

    static std::unique_ptr<FieldModel> InstantiateFieldModel(std::string const &s,
                                                             toml::value const &config,
                                                             Grid const &grid);

    // Throws on a duplicate name rather than quietly keeping the first, which
    // is what a bare map::insert would do -- a model whose name collided would
    // simply never be instantiated, with nothing said at build or run time.
    static void RegisterFieldModel(std::string const &s, function_type creator);

protected:
    static map_type *getMap();

public:
    static map_type *map;
};

template <typename T>
struct FieldModelRegister
{
    explicit FieldModelRegister(std::string const &name)
    {
        FieldModels::RegisterFieldModel(name, createFieldModel<T>);
    }
};

// A model only appears if its object file is linked in -- nothing references it
// directly, so a missing entry is a link-line problem with no compile error.
#define REGISTER_FIELD_MODEL_HEADER(T) static FieldModelRegister<T> registerFieldModel_##T;
#define REGISTER_FIELD_MODEL_IMPL(T) FieldModelRegister<T> T::registerFieldModel_##T(#T);

#endif // FIELDMODEL_HPP

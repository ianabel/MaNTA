#include "SystemSolver.hpp"
#include "util/ParallelFor.hpp"
#include <sundials/sundials_nvector.h>
#include <sundials/sundials_linearsolver.h> /* Generic Liner Solver Interface */
#include <sundials/sundials_types.h>        /* defs of sunrealtype, sunindextype  */
#include <nvector/nvector_serial.h>         /* access to serial N_Vector            */
#include <sunlinsol/sunlinsol_spgmr.h>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <toml.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cctype>
#include <exception>
#include <filesystem>
#include <format>
#include <numeric>
#include <ostream>
#include <print>

#include "ConfigSchema.hpp"
#include "FieldModel.hpp"
#include "EquilibriumModel.hpp"
#include "State.hpp"
#include "Types.hpp"
#include "gridStructures.hpp"
// The scalar hooks are handed the quadrature weights and the boundary basis
// values, so the case does not have to pick a rule of its own. Both are cached
// here, keyed on basis order and grid.
#include "PyIntegrator.hpp"

SystemSolver::SystemSolver(Grid const &Grid, unsigned int polyNum, TransportSystem *transpSystem)
    : grid(Grid), k(polyNum), nCells(Grid.getNCells()), nVars(transpSystem->getNumVars()), nScalars(transpSystem->getNumScalars()), nAux(transpSystem->getNumAux()), y(nVars, grid, k, nScalars, nAux, nField), dydt(nVars, grid, k, nScalars, nAux, nField), yJac(nVars, grid, k, nScalars, nAux, nField), dydtJac(nVars, grid, k, nScalars, nAux, nField), problem(transpSystem)
{
    if (SUNContext_Create(SUN_COMM_NULL, &ctx) < 0)
        throw std::runtime_error("Unable to allocate SUNDIALS Context, aborting.");
    allocateJacobianStorage();
    S_DOF = k + 1;
    U_DOF = k + 1;
    Q_DOF = k + 1;
    SQU_DOF = U_DOF + Q_DOF + S_DOF;

    AUX_DOF = k + 1;
    localDOF = nVars * SQU_DOF + nAux * AUX_DOF;

    logmsg<LOG_LEVEL::INFO>("Total HDG degrees of freedom {}", (localDOF)*nCells + (nCells + 1) * nVars + nScalars );
    allocateScalarWorkVectors();

    // The clamp to max(u, 0) is a property of the case, applied wherever its
    // physics is evaluated -- including by a solver that never runs.
    for (Index v = 0; v < nVars; ++v)
        if (transpSystem->spec().variables[v].bound == VariableBound::NonNegative)
            clampedVars.push_back(v);
    initialised = false; // Need to know tau to call this
}

// See the declaration. Both are no-ops with no scalars, and free() is idempotent
// and safe to call before any allocate -- which is what lets setFieldModel pair
// them without knowing whether the constructor got there first.
void SystemSolver::allocateScalarWorkVectors()
{
    if (nScalars < 1)
        return;

    v = new N_Vector[nScalars];
    w = new N_Vector[nScalars];
    solveScalarE = new N_Vector[nScalars];
    for (Index i = 0; i < nScalars; ++i)
    {
        v[i] = N_VNew_Serial(y.getDoF(), ctx);
        w[i] = N_VNew_Serial(y.getDoF(), ctx);
        solveScalarE[i] = N_VNew_Serial(y.getDoF(), ctx);
    }
    solveScalarD = N_VNew_Serial(y.getDoF(), ctx);
    solveScalarG = N_VNew_Serial(y.getDoF(), ctx);
}

void SystemSolver::freeScalarWorkVectors()
{
    if (v != nullptr)
        for (Index i = 0; i < nScalars; ++i)
            N_VDestroy(v[i]);
    if (w != nullptr)
        for (Index i = 0; i < nScalars; ++i)
            N_VDestroy(w[i]);
    if (solveScalarE != nullptr)
        for (Index i = 0; i < nScalars; ++i)
            N_VDestroy(solveScalarE[i]);

    delete[] v;
    delete[] w;
    delete[] solveScalarE;
    v = w = solveScalarE = nullptr;

    if (solveScalarD != nullptr)
        N_VDestroy(solveScalarD);
    if (solveScalarG != nullptr)
        N_VDestroy(solveScalarG);
    solveScalarD = solveScalarG = nullptr;
}

SystemSolver::~SystemSolver()
{
    delete[] yJacMem;
    delete[] dydtJacMem;
    freeScalarWorkVectors();
    freeFieldWorkVectors();
    freeCouplingWorkVectors();
    SUNContext_Free(&ctx);
}

N_Vector SystemSolver::workVector(N_Vector &slot, N_Vector like)
{
    if (slot != nullptr && N_VGetLength(slot) != N_VGetLength(like))
    {
        N_VDestroy(slot);
        slot = nullptr;
    }
    if (slot == nullptr)
        slot = N_VClone(like);
    return slot;
}

void SystemSolver::freeCouplingWorkVectors()
{
    CouplingWork &c = couplingWork;
    for (N_Vector *slot : {&c.exactCol, &c.exactAinvR1, &c.sweepWork, &c.sweepEwt, &c.sweepPrev, &c.sweepChange,
                           &c.krylovEwt, &c.krylovWork, &c.krylovZ, &c.genericWork, &c.genericZ})
    {
        if (*slot != nullptr)
            N_VDestroy(*slot);
        *slot = nullptr;
    }
    for (N_Vector v : c.exactAinvA1)
        if (v != nullptr)
            N_VDestroy(v);
    c.exactAinvA1.clear();
}

// a2 belongs to the *solver*, not to a run: it is sized by nField, which
// setFieldModel fixes and nothing afterwards changes. So it is freed here and in
// setFieldModel, and deliberately not in destroySundials -- which frees what
// initialize() allocated, and would otherwise leave a dangling pointer for the
// next Jacobian assembly on a reused solver.
void SystemSolver::freeFieldWorkVectors()
{
    if (a2 == nullptr)
        return;
    for (Index f = 0; f < nField; ++f)
        N_VDestroy(a2[f]);
    delete[] a2;
    a2 = nullptr;
}

// yJac and dydtJac own what they map, unlike y and dydt, which are
// views over memory SUNDIALS allocates per run. Their length depends on nField,
// so attaching a field model has to redo this.
void SystemSolver::allocateJacobianStorage()
{
    delete[] yJacMem;
    delete[] dydtJacMem;

    const size_t dof = yJac.getDoF();
    yJacMem = new double[dof]();
    yJac.Map(yJacMem);
    dydtJacMem = new double[dof]();
    dydtJac.Map(dydtJacMem);
}

// See the declaration. Everything here is knowable before anything is
// allocated, so it is all refused before setFieldModel or setEquilibriumModel
// moves a thing.
void SystemSolver::checkGeometrySource(std::string const &modelName, bool otherSourceAttached) const
{
    // One source of geometry. The two would both fill State::geom, and nothing
    // could say which the physics was meant to read.
    if (otherSourceAttached)
        throw std::logic_error(
            "'" + modelName + "' cannot be attached: this solver already has a source of "
            "geometry. A field model and an equilibrium model are alternatives; detach the "
            "other first.");

    // Not to a case that reads no geometry. The geometry slots are the field's
    // only channel into the transport physics, so attached to such a case the
    // field could not reach the solution: the run would pay for every field
    // solve and change nothing. That is a configuration mistake, and it is
    // knowable here, before anything is allocated.
    if (!problem->spec().readsGeometry)
        throw std::logic_error(
            "The field model '" + modelName +
            "' cannot be attached: the transport system does not read geometry "
            "(SystemSpec::readsGeometry is false), so the field could not reach the "
            "solution.");

    // The model's output group must not collide with anything else at the top
    // level of the netCDF file. FieldModelSpec::validate() cannot see this --
    // it knows nothing about the physics case -- and neither can NetCDFIO,
    // which would find out at the first write and throw NcNameInUse from
    // ncGroup.cpp: a message naming netCDF's own source, hours into a run, for
    // a mistake that was knowable here. Same reasoning as the refusal above, so
    // it goes in the same place.
    //
    // Groups and variables share one namespace in netCDF-4 -- both are HDF5
    // links in the same parent -- so the reserved variables are collisions too,
    // not just the Grid and RestartData groups.
    {
        auto refuse = [&](std::string const &what)
        {
            throw std::logic_error(
                "The field model's output group is named '" + modelName +
                "', which is already " + what +
                " in the netCDF output. Rename it through FieldModelSpec::name.");
        };

        for (char const *reserved : {"Grid", "RestartData", "x", "t", "nVariables"})
            if (modelName == reserved)
                refuse("written by the solver itself");

        for (Index i = 0; i < nVars; ++i)
            if (modelName == problem->getVariableName(i))
                refuse("the group of transport variable " + std::to_string(i));

        for (Index i = 0; i < nAux; ++i)
            if (modelName == problem->getAuxVarName(i))
                refuse("auxiliary variable " + std::to_string(i));

        for (Index i = 0; i < nScalars; ++i)
            if (modelName == problem->getScalarName(i))
                refuse("scalar " + std::to_string(i));
    }
}

void SystemSolver::setFieldModel(std::shared_ptr<FieldModel> model)
{
    // Not after initialise: the five DGSoln members change shape below and three
    // of them are reallocated, so anything already mapping them -- IDA's Y and
    // dYdt above all -- would be reading a vector of the wrong length with
    // nothing to say so.
    if (initialised)
        throw std::logic_error(
            "setFieldModel must be called before the solver is initialised: the field "
            "unknowns are part of the solution vector, whose length is fixed by then.");

    if (model)
    {
        checkGeometrySource(model->getSpec().name, equilibriumModel != nullptr);

        // A coupled field reaches the Jacobian through d(physics)/d(geometry),
        // and a case declaring none would have it built on zero blocks: a
        // Jacobian silently missing the coupling, which converges slowly where it
        // converges at all and gives a wrong gradient. The black-box mode needs
        // no derivatives, so it is the way to run such a case.
        if (problem->spec().geometryDerivatives == GeometryDerivatives::None)
            throw std::logic_error(
                "The field model '" + model->getSpec().name +
                "' cannot be coupled: the transport system supplies no derivatives in the "
                "geometry (SystemSpec::geometryDerivatives is None). Declare Analytic or "
                "Differenced, or run the field as a black box (FieldCoupling = \"consistent\").");
    }

    // Before nField moves: the count of vectors to destroy is the old one.
    freeFieldWorkVectors();
    freeCouplingWorkVectors(); // sized by nField and getDoF(), both about to change

    fieldModel = std::move(model);
    nField = fieldModel ? fieldModel->nFieldDOF() : 0;
    nGeom = fieldModel ? fieldModel->nGeometry() : 0;

    for (DGSoln *soln : {&y, &dydt, &yJac, &dydtJac})
        soln->setFieldDOF(nField);

    // y and dydt are re-Map()ped by setInitialConditions once SUNDIALS has
    // allocated their vectors; these three are ours.
    allocateJacobianStorage();

    // The scalar bordering's work vectors span the whole solution vector, so
    // they are the wrong length too. Rebuilt rather than resized: an N_Vector's
    // length is fixed at creation.
    //
    // Discarding their contents costs nothing, and the argument is stronger than
    // "nothing has run yet". setFieldModel refuses once `initialised` is set,
    // and initialiseMatrices ends by doing N_VConst(0.0, ...) on both of them --
    // so whatever order a caller chooses, v and w are zeroed after this and
    // before the first updateMatricesForJacSolve fills them. There is no
    // sequence in which this throws data away.
    freeScalarWorkVectors();
    allocateScalarWorkVectors();

    // The A2 rows. One per field DOF, each as long as the whole solution vector
    // -- which is why they cannot be allocated in the constructor: nField is
    // zero there for every solver, and becomes known here.
    if (nField > 0)
    {
        a2 = new N_Vector[nField];
        for (Index f = 0; f < nField; ++f)
            a2[f] = N_VNew_Serial(y.getDoF(), ctx);
    }
}

void SystemSolver::setEquilibriumModel(std::shared_ptr<EquilibriumModel> model, EquilibriumCoupling coupling)
{
    // Not after initialise, for symmetry with setFieldModel and because
    // initialize() is where a run's cache is cleared and its tolerances handed
    // over: a model attached after that would start mid-run with neither.
    if (initialised)
        throw std::logic_error("setEquilibriumModel must be called before the solver is initialised.");

    if (model)
    {
        checkGeometrySource(model->getSpec().name, fieldModel != nullptr);

        // As setFieldModel, and for the same reason: the reduced Jacobian
        // reaches the field only through d(physics)/d(geometry), and a case
        // declaring none would have A_g built on zeros -- tier 0 with extra
        // work, which converges no faster and says nothing.
        if (coupling == EquilibriumCoupling::Reduced &&
            problem->spec().geometryDerivatives == GeometryDerivatives::None)
            throw std::logic_error(
                "The equilibrium model '" + model->getSpec().name +
                "' cannot be coupled (FieldCoupling = \"reduced\"): the transport system supplies no "
                "derivatives in the geometry (SystemSpec::geometryDerivatives is None). Declare "
                "Analytic or Differenced, or run the field as a black box (FieldCoupling = "
                "\"consistent\").");
    }

    // Nothing to reshape: an equilibrium adds no unknowns, so the layout, the
    // error weights and every vector are exactly the uncoupled run's.
    equilibriumModel = std::move(model);
    equilibriumCoupling = equilibriumModel ? coupling : EquilibriumCoupling::Consistent;
    reducedBlocks = {};
    nGeom = equilibriumModel ? equilibriumModel->nGeometry() : (fieldModel ? fieldModel->nGeometry() : 0);
    equilibriumCache = {};
    outputEquilibriumCache = {};
    outputGeometryCache = {};
}

// See the declaration. The input is compared byte for byte, not to a tolerance:
// a residual evaluated again at the same state is the case being saved, and any
// other state -- however close -- is a different residual, whose geometry a
// tolerance would get silently wrong by its size.
Equilibrium const &SystemSolver::equilibriumAt(DGSoln const &Y, Time t)
{
    if (Y.data() == nullptr)
        throw std::logic_error("equilibriumAt: the state has no memory mapped, so it cannot key the cache");

    const size_t n = static_cast<size_t>(nCells) * static_cast<size_t>((3 * nVars + nAux) * (k + 1));
    if (equilibriumCache.eq && equilibriumCache.t == t && equilibriumCache.input.size() == n &&
        std::memcmp(equilibriumCache.input.data(), Y.data(), n * sizeof(double)) == 0)
        return *equilibriumCache.eq;

    ++equilibriumSolves;
    std::shared_ptr<Equilibrium const> next =
        equilibriumModel->Solve(geometryInputAt(Y), Y.getPoints(),
                                integrator.integrationWeights(Y.getBasis(), grid), t,
                                equilibriumCache.eq.get());
    equilibriumCache.input.assign(Y.data(), Y.data() + n);
    equilibriumCache.t = t;
    equilibriumCache.eq = std::move(next);
    return *equilibriumCache.eq;
}

// See the declaration. Byte for byte, as equilibriumAt is.
// See the declaration. outputEquilibriumAt's own test, asked without taking
// the solve it would otherwise fall through to.
bool SystemSolver::haveEquilibriumAt(DGSoln const &Y, Time t) const
{
    if (Y.data() == nullptr)
        return false;
    const size_t n = static_cast<size_t>(nCells) * static_cast<size_t>((3 * nVars + nAux) * (k + 1));
    auto at = [&](EquilibriumCache const &c)
    {
        return c.eq && c.t == t && c.input.size() == n &&
               std::memcmp(c.input.data(), Y.data(), n * sizeof(double)) == 0;
    };
    return at(equilibriumCache) || at(outputEquilibriumCache);
}

Equilibrium const &SystemSolver::outputEquilibriumAt(DGSoln const &Y, Time t)
{
    if (Y.data() == nullptr)
        throw std::logic_error("outputEquilibriumAt: the state has no memory mapped, so it cannot key the cache");

    const size_t n = static_cast<size_t>(nCells) * static_cast<size_t>((3 * nVars + nAux) * (k + 1));
    auto at = [&](EquilibriumCache const &c)
    {
        return c.eq && c.t == t && c.input.size() == n &&
               std::memcmp(c.input.data(), Y.data(), n * sizeof(double)) == 0;
    };
    if (at(equilibriumCache))
        return *equilibriumCache.eq;
    if (at(outputEquilibriumCache))
        return *outputEquilibriumCache.eq;

    ++outputEquilibriumSolves;
    // Warm-started from the solve's equilibrium, the nearest the run has to
    // this state; a solve that has not started yet leaves the last output's.
    Equilibrium const *warm = equilibriumCache.eq ? equilibriumCache.eq.get() : outputEquilibriumCache.eq.get();
    std::shared_ptr<Equilibrium const> next = equilibriumModel->Solve(
        geometryInputAt(Y), Y.getPoints(), integrator.integrationWeights(Y.getBasis(), grid), t, warm);
    outputEquilibriumCache.input.assign(Y.data(), Y.data() + n);
    outputEquilibriumCache.t = t;
    outputEquilibriumCache.eq = std::move(next);
    return *outputEquilibriumCache.eq;
}

// MEQ's AS-4 (MANTA-ADAPTIVE-SESSION-REQUESTS-FROM-MEQ.md). See the
// declaration for where this may be called from.
//
// The fix-up is three things, not one, and the first of them is the subtle one.
//
// equilibriumCache is *replaced* with (Y, t, the adapted equilibrium), not
// dropped. The key is the state's bytes and the time; it carries no mesh
// generation. An adapt moves the mesh at a state that did not move, so after a
// mere drop the next lookup at the same Y would miss, solve again -- from a
// null warm start, since the drop took that too -- and charge the run an
// equilibrium solve for a state it already has the answer to. Replacing it
// costs nothing and is what the model's return value is for.
//
// outputEquilibriumCache is dropped: at an output-time adapt it is the cache
// most likely to hold the old generation at this very Y, because the adapt was
// taken from it.
//
// reducedBlocks is dropped: it holds a shared_ptr to the equilibrium its blocks
// were built on, and tier 1's response at an equilibrium of a superseded
// generation is meaningless (MEQ refuses one by name, which is a backstop this
// should never reach).
//
// Everything is built into locals first, so that a throw out of Adapt -- which
// is how MEQ reports a session that is not adaptive -- leaves every cache
// exactly as it was.
bool SystemSolver::adaptEquilibrium(DGSoln const &Y, Time t)
{
    if (!equilibriumModel || !adaptEquilibriumAtSafePoints)
        return false;

    // The equilibrium at this state, from whichever cache holds it; at a safe
    // point one of them does, and outputEquilibriumAt is the lookup that tries
    // both before solving.
    Equilibrium const &here = outputEquilibriumAt(Y, t);

    std::unique_ptr<Equilibrium> next =
        equilibriumModel->Adapt(here, geometryInputAt(Y), Y.getPoints(),
                                integrator.integrationWeights(Y.getBasis(), grid), t);
    if (!next)
        return false;

    const size_t n = static_cast<size_t>(nCells) * static_cast<size_t>((3 * nVars + nAux) * (k + 1));
    EquilibriumCache adapted;
    adapted.input.assign(Y.data(), Y.data() + n);
    adapted.t = t;
    adapted.eq = std::move(next);

    equilibriumCache = std::move(adapted);
    outputEquilibriumCache = {};
    outputGeometryCache = {};
    reducedBlocks = {};
    // Every other holder of the equilibrium just superseded, and for the same
    // reason: each is keyed on the state's bytes with no mesh generation in the
    // key, so at an unchanged state each would serve what it built on the mesh
    // that has gone. Today both call paths happen to rewrite the forward record
    // before anything reads it -- updateMatricesForJacSolve writes
    // jacobianDerivatives unconditionally, and the steady path's LSetup runs
    // first -- so no wrong answer is reachable through them. That is an accident
    // of two call sites, not an invariant, and the adjoint half has no such
    // accident protecting it: adjointDerivativesAt *does* reuse its record.
    // CLAUDE.md: a stale block in the forward Jacobian only slows Newton, the
    // same block in the adjoint is a silently wrong gradient beside a correct G.
    jacobianDerivatives.reduced = {};
    adjointDerivatives.reduced = {};
    adjointReducedBlocks = {};
    adjointSolutions.clear();
    adjointSolutionState.clear();
    ++equilibriumAdapts;

    logmsg<LOG_LEVEL::INFO>("The equilibrium model '{}' adapted its mesh at t = {:g} (adapt {}).",
                            equilibriumModel->getSpec().name, t, equilibriumAdapts);
    return true;
}

void SystemSolver::geometryAt(VectorRef out, DGSoln const &Y, Position x, Time t)
{
    if (fieldModel)
        fieldModel->Geometry(out, Vector(Y.getField()), x, t);
    else if (equilibriumModel)
    {
        Matrix g = Matrix::Zero(nGeom, 1);
        equilibriumModel->Geometry(g, outputEquilibriumAt(Y, t), {x});
        out = g.col(0);
    }
}

Matrix SystemSolver::geometryAt(DGSoln const &Y, std::vector<Position> const &points, Time t)
{
    Matrix g = Matrix::Zero(nGeom, static_cast<Eigen::Index>(points.size()));
    if (fieldModel)
    {
        const Vector psi = Y.getField();
        Vector col(nGeom);
        for (size_t j = 0; j < points.size(); ++j)
        {
            col.setZero();
            fieldModel->Geometry(col, psi, points[j], t);
            g.col(static_cast<Eigen::Index>(j)) = col;
        }
    }
    else if (equilibriumModel)
        equilibriumModel->Geometry(g, outputEquilibriumAt(Y, t), points);
    return g;
}

// See the declaration. Called from initialize(), where the model is attached
// and the configuration is in: a name that matches nothing is refused there,
// before a step is taken, rather than at the first write.
void SystemSolver::resolveGeometryOutputSlots()
{
    geometryOutputSlots.clear();
    if (!fieldModel && !equilibriumModel)
        return;

    std::vector<FieldSlot> const &slots =
        fieldModel ? fieldModel->getSpec().geometry : equilibriumModel->getSpec().geometry;

    if (!geometryOutputSlotNames)
    {
        for (Index g = 0; g < static_cast<Index>(slots.size()); ++g)
            if (slots[g].output)
                geometryOutputSlots.push_back(g);
        return;
    }

    for (std::string const &name : *geometryOutputSlotNames)
    {
        const auto it = std::ranges::find(slots, name, &FieldSlot::name);
        if (it == slots.end())
        {
            std::vector<std::string_view> names;
            for (FieldSlot const &s : slots)
                names.push_back(s.name);
            const std::string_view near = ConfigSchema::nearestOf(name, names);
            throw std::invalid_argument(
                "GeometryOutputSlots asks for \"" + name + "\", which the model has no slot called." +
                (near.empty() ? "" : " Did you mean \"" + std::string(near) + "\"?"));
        }
        geometryOutputSlots.push_back(static_cast<Index>(it - slots.begin()));
    }
}

// See the declaration. One call a written state, through the hook a model may
// override to serve points it never solved at, and off the output equilibrium
// so that writing cannot move the run.
Matrix const &SystemSolver::geometryForOutput(DGSoln const &Y, Time t,
                                              std::vector<Position> const &points)
{
    if (Y.data() == nullptr)
        throw std::logic_error("geometryForOutput: the state has no memory mapped, so it cannot key the cache");

    // The whole vector, not the cell blocks: unlike an equilibrium, which is a
    // function of geometryInputAt and so of the cell blocks alone, a field
    // model's geometry is a function of psi -- which lives past lambda and the
    // scalars, outside any shorter key. getDoF() is the one authority on that
    // length (CLAUDE.md), and keying on all of it costs one memcmp a write.
    const size_t n = static_cast<size_t>(Y.getDoF());
    if (outputGeometryCache.valid && outputGeometryCache.t == t &&
        outputGeometryCache.points == points && outputGeometryCache.input.size() == n &&
        std::memcmp(outputGeometryCache.input.data(), Y.data(), n * sizeof(double)) == 0)
        return outputGeometryCache.g;

    const std::vector<Index> slots = outputGeometrySlotsWanted();
    Matrix g = Matrix::Zero(static_cast<Eigen::Index>(slots.size()),
                            static_cast<Eigen::Index>(points.size()));

    // A model that cannot serve these points throws, and the throw is the
    // answer. The physics case is handed the config file and chose the model it
    // couples to, so a request the model cannot serve is a configuration error,
    // not a runtime surprise worth inventing a number for. PR #136 shipped the
    // opposite -- fill values and a warning -- and it was reversed: a fill
    // value a case's own formula consumes becomes finite garbage with nothing
    // marking it, and nothing ever set a _FillValue attribute, so a reader saw
    // 9.96921e36 as an ordinary float.
    //
    // The place to refuse is earlier still: prepareGeometry announces these
    // points at setup, before any solve, so a model that knows it cannot serve
    // them can say so there and name them. writeBeforeFailing is untouched and
    // still guards the already-failing paths, where an output throw would
    // replace the solver's own exception.
    //
    // Nothing chosen is nothing asked for: a model that pays per slot per
    // point pays nothing at all for a run that writes no geometry.
    if (slots.empty())
        ;
    else if (fieldModel)
        fieldModel->OutputGeometry(g, Vector(Y.getField()), points, slots, t);
    else if (equilibriumModel)
        equilibriumModel->OutputGeometry(g, outputEquilibriumAt(Y, t), points, slots);

    outputGeometryCache.input.assign(Y.data(), Y.data() + n);
    outputGeometryCache.t = t;
    outputGeometryCache.points = points;
    outputGeometryCache.g = std::move(g);
    outputGeometryCache.valid = true;
    return outputGeometryCache.g;
}

// See the declaration.
std::vector<Index> SystemSolver::outputGeometrySlotsWanted() const
{
    if (problem->numOutputs() == 0 || nGeom == 0)
        return geometryOutputSlots;
    std::vector<Index> all(static_cast<size_t>(nGeom));
    std::iota(all.begin(), all.end(), Index{0});
    return all;
}

Index SystemSolver::rowOfOutputSlot(std::vector<Index> const &wanted, Index slot)
{
    auto const it = std::find(wanted.begin(), wanted.end(), slot);
    if (it == wanted.end())
        throw std::logic_error("A geometry slot the output file carries was not among the slots "
                               "computed for it; outputGeometrySlotsWanted must cover them");
    return static_cast<Index>(it - wanted.begin());
}

// See the declaration for why this is once per residual rather than once per
// variable, and why the superconvergent star nodes need no special case.
void SystemSolver::evaluateGeometry(DGSoln const &Y, std::vector<Position> const &points,
                                    GlobalState &states, Time t_eval)
{
    if (!fieldModel && !equilibriumModel)
        return;

    // The states arrive from DGSoln::evalOnNodes or evalOnStarNodes, neither of
    // which knows about geometry, so the rows have to be made before they can be
    // filled.
    states.setGeometrySlots(nGeom);

    if (equilibriumModel)
    {
        Matrix g = Matrix::Zero(nGeom, static_cast<Eigen::Index>(points.size()));
        equilibriumModel->Geometry(g, equilibriumAt(Y, t_eval), points);
        for (size_t j = 0; j < points.size(); ++j)
            states.setGeometry(static_cast<Index>(j), g.col(static_cast<Eigen::Index>(j)));
        return;
    }

    const Vector psi = Y.getField();
    Vector g(nGeom);
    for (size_t j = 0; j < points.size(); ++j)
    {
        g.setZero();
        fieldModel->Geometry(g, psi, points[j], t_eval);
        states.setGeometry(static_cast<Index>(j), g);
    }
}

// All three field blocks, from one FieldResidualPrime call. See the declaration.
void SystemSolver::assembleFieldCoupling(DGSoln const &Y, DGSoln const &Ydot,
                                         PhysicsNodes const &nodes, Time tEval,
                                         double alphaValue)
{
    const ScalarCouplingDerivatives scalar =
        nScalars > 0 ? evaluateScalarCoupling(Y, Ydot, nodes, tEval, nullptr)
                     : ScalarCouplingDerivatives{};
    applyFieldCoupling(evaluateFieldCoupling(Y, Ydot, nodes, tEval, scalar), alphaValue);
}

SystemSolver::FieldCouplingDerivatives
SystemSolver::evaluateFieldCoupling(DGSoln const &Y, DGSoln const &Ydot,
                                    PhysicsNodes const &nodes, Time tEval,
                                    ScalarCouplingDerivatives const &scalar)
{
    FieldCouplingDerivatives d;
    d.dR = FunctionalDerivativeArray(nField);
    d.dRdot = FunctionalDerivativeArray(nField);
    for (Index f = 0; f < nField; ++f)
    {
        d.dR.add(nCells, k, nVars, nScalars, nAux);
        d.dRdot.add(nCells, k, nVars, nScalars, nAux);
    }
    d.dRdpsi = Matrix::Zero(nField, nField);
    d.dRddpsidt = Matrix::Zero(nField, nField);

    // On the k+1 basis nodes even under the superconvergent scheme, and with no
    // geometry on the states -- both because that is how residual() evaluates
    // FieldResidual, and a derivative that is not the derivative of the residual
    // that is actually evaluated is simply a different matrix.
    fieldModel->FieldResidualPrime(d.dR, d.dRdot, d.dRdpsi, d.dRddpsidt,
                                   Vector(Y.getField()), Vector(Ydot.getField()),
                                   fieldStatesAt(Y, Ydot), Y.getPoints(),
                                   integrator.integrationWeights(Y.getBasis(), grid),
                                   tEval);

    // ---- A1, cell by cell: the chain through d(physics)/d(geometry), taken
    // the way the case declares (geometryResponse). Does not depend on alpha,
    // so it is evaluated here, once, for whichever alpha applyFieldCoupling is
    // then given.
    const GeometryResponse response = geometryResponse(nodes, tEval);
    d.A1.assign(nCells, Matrix((3 * nVars + nAux) * (k + 1), nField));
    for (Index i = 0; i < nCells; ++i)
    {
        if (superconvergent)
            dPhysics_dField_StarMat(d.A1[i], Y, response, nodes.points, i, tEval);
        else
            dPhysics_dField_Mat(d.A1[i], Y, response, nodes.points, i, tEval);
    }

    // ---- and the Dirichlet data's own share of A1, in the first and last
    // cells. Not part of the response above: that is the *physics* in the
    // geometry at the physics nodes, and this is a boundary term at a face
    // which is not one of them. It is the same chain -- d(row)/d(g at the face)
    // times the model's dGeometry/dpsi there -- and lands in the q and u rows,
    // where the physics never writes a q row at all.
    //
    // The same assembly whichever scheme is in force: assembleBoundaryData does
    // not branch on it, so neither does its derivative.
    if (problem->boundaryReadsGeometry() && nGeom > 0)
    {
        const Vector psi = Y.getField();
        Matrix dGdPsi(nGeom, nField);
        for (BoundarySide side : {BoundarySide::Lower, BoundarySide::Upper})
        {
            const Matrix rows = boundaryDatumRows(side, tEval);
            // A non-Dirichlet datum's half, which lands in that face's trace
            // rows instead. One dGeometry/dpsi serves both: it is the geometry
            // at one face, and the kinds differ only in which rows read it.
            const Matrix trace = boundaryDatumTraceRows(side, tEval);
            if (rows.isZero(0.0) && trace.isZero(0.0))
                continue;
            const BoundaryFace f = boundaryFace(side);
            dGdPsi.setZero();
            fieldModel->dGeometry_dpsi(dGdPsi, psi, f.x, tEval);
            if (!rows.isZero(0.0))
                d.A1[f.cell].noalias() += rows * dGdPsi;
            if (!trace.isZero(0.0))
                d.A1trace[static_cast<size_t>(f.side)] = trace * dGdPsi;
        }
    }

    // ---- A1's scalar rows: dG_s/d(geometry) at the basis nodes, where the
    // scalar constraints read the geometry whatever the scheme, chained through
    // dGeometry/dpsi there. A scalar row is G_s itself, with no sign of its own.
    if (nScalars > 0)
    {
        d.A1scalar = Matrix::Zero(nScalars, nField);
        if (scalar.dGdGeometry.size() > 0)
        {
            const std::vector<Position> points = Y.getPoints();
            const Vector psi = Y.getField();
            Matrix dGdPsi(nGeom, nField);
            for (size_t p = 0; p < points.size(); ++p)
            {
                dGdPsi.setZero();
                fieldModel->dGeometry_dpsi(dGdPsi, psi, points[p], tEval);
                d.A1scalar.noalias() +=
                    scalar.dGdGeometry.middleCols(static_cast<Index>(p) * nGeom, nGeom) * dGdPsi;
            }
        }
    }
    return d;
}

void SystemSolver::applyFieldCoupling(FieldCouplingDerivatives const &d, double alphaValue)
{
    // ---- A2: one full-length row vector per field row.
    //
    // Laid out as a DGSoln view over a2[f], the way the scalar bordering lays
    // out `w`, so that contracting it with a solution vector is one N_VDotProd.
    //
    // Only the sigma, q, u and aux entries are written; the lambda, scalar and
    // field entries keep the zero row.zeroCoeffs() left them at. That is not an
    // omission: GlobalState has no trace slot, so a field residual has no way to
    // depend on lambda, and its dependence on psi is B rather than A2.
    //
    // The `alphaValue * dRdot` term mirrors what the scalar `w` vectors carry:
    // a field row reading du/dt (FieldModelSpec::readsTransportTimeDerivatives)
    // reports d(row)/d(u') there, and IDA's Jacobian weights it by alpha. It is
    // invisible at alpha = 0, so field_jacobian_tests checks it at cj = 3.7.
    //
    // Only its u entries can be nonzero, since du/dt is all the model is
    // handed. A model writing d(row)/d(psi') here instead of into dRddpsidt
    // corrupts this row silently -- A2 is only ever applied, never assembled or
    // printed -- which FieldModel.hpp says at the declaration.
    for (Index f = 0; f < nField; ++f)
    {
        DGSoln row(nVars, grid, k, N_VGetArrayPointer(a2[f]), nScalars, nAux, nField);
        row.zeroCoeffs();

        GlobalState const &s = d.dR[f];
        GlobalState const &s_dt = d.dRdot[f];

        for (Index i = 0; i < nCells; ++i)
            for (Index l = 0; l < k + 1; ++l)
            {
                // GlobalState::operator[] builds a State by *value*, so this is
                // read-only -- which is all that is wanted here, and is why it
                // is hoisted rather than called once per variable.
                const State sg = s[i * (k + 1) + l];
                const State sg_dt = s_dt[i * (k + 1) + l];

                for (Index v = 0; v < nVars; ++v)
                {
                    row.sigma(v).getCoeff(i).second(l) =
                        sg.sigma(v) + alphaValue * sg_dt.sigma(v);
                    row.q(v).getCoeff(i).second(l) = sg.q(v) + alphaValue * sg_dt.q(v);
                    row.u(v).getCoeff(i).second(l) = sg.u(v) + alphaValue * sg_dt.u(v);
                }
                for (Index a = 0; a < nAux; ++a)
                    row.Aux(a).getCoeff(i).second(l) = sg.phi(a) + alphaValue * sg_dt.phi(a);
            }
    }

    // ---- B: the model's own block, which it factorises for itself. Handed
    // copies: the hook takes its arguments by mutable reference, and the
    // evaluation is applied again whenever the forward blocks are put back.
    Matrix dRdpsi = d.dRdpsi, dRddpsidt = d.dRddpsidt;
    fieldModel->updateFieldJacobian(dRdpsi, dRddpsidt, alphaValue);

    // ---- A1, as evaluated, and its trace and scalar rows.
    for (Index i = 0; i < nCells; ++i)
        A1_cellwise[i] = d.A1[i];
    // Both ends together: a record with one end's block filled and the other's
    // empty has to leave the other empty here, not stale from a previous build.
    A1_trace = d.A1trace;
    if (A1_trace[0].size() == 0 && A1_trace[1].size() > 0)
        A1_trace[0] = Matrix::Zero(nVars, nField);
    if (A1_trace[1].size() == 0 && A1_trace[0].size() > 0)
        A1_trace[1] = Matrix::Zero(nVars, nField);
    A1_scalar = d.A1scalar;
}

// See the declaration: A1's column m as a full-length vector.
void SystemSolver::scatterA1Column(Index m, N_Vector out) const
{
    VectorWrapper v(N_VGetArrayPointer(out), N_VGetLength(out));
    v.setZero();
    for (Index i = 0; i < nCells; ++i)
        v.segment(i * localDOF, localDOF) = A1_cellwise[i].col(m);
    scatterA1TraceColumn(m, out);
    if (A1_scalar.size() > 0)
        DGSoln(nVars, grid, k, N_VGetArrayPointer(out), nScalars, nAux, nField).Scalars() = A1_scalar.col(m);
}

// See the declaration: the A1 dpsi term of the block Gauss-Seidel sweep, applied
// in place to work's cellwise [sigma | q | u | aux] segments.
void SystemSolver::subtractA1Times(Vector const &dpsi, N_Vector work) const
{
    VectorWrapper w(N_VGetArrayPointer(work), N_VGetLength(work));
    for (Index i = 0; i < nCells; ++i)
        w.segment(i * localDOF, localDOF) -= A1_cellwise[i] * dpsi;
    addA1TraceTo(dpsi, work, -1.0);
    if (A1_scalar.size() > 0)
        DGSoln(nVars, grid, k, N_VGetArrayPointer(work), nScalars, nAux, nField).Scalars() -= A1_scalar * dpsi;
}

// Every site below names the code that makes the evaluation, and has to move
// with it: EvaluationPlanTests.cpp records what a case is actually handed and
// requires each call to match a site here, so a new evaluation that is not
// added to this list fails there rather than surprising a case that compiled
// for the shapes the plan promised.
// See the declaration. The one authority on where a slice is written, which
// three callers want and used to spell out for themselves: the geometry plan's
// AtOutput set, the evaluation plan's Output site, and initialiseNetCDF, whose
// SetOutputGrid is what the file actually carries. A point announced to a
// source or a case has to be the point it is later asked at, to the last bit,
// so the arithmetic lives once -- the lesson DGSoln::getDoF() is in CLAUDE.md
// for.
//
// nOut == 1 gives an empty grid rather than dividing by zero. That is a
// pre-existing edge of the output path, not a new one: the callers all guarded
// it, and the guard is now here.
std::vector<Position> SystemSolver::outputGridFor(Grid const &gridPlan) const
{
    if (nOut <= 1)
        return {};
    std::vector<Position> points(static_cast<size_t>(nOut));
    for (int i = 0; i < nOut; ++i)
        points[static_cast<size_t>(i)] =
            gridPlan.lowerBoundary() +
            i * (gridPlan.upperBoundary() - gridPlan.lowerBoundary()) / (nOut - 1);
    return points;
}

// See the declaration. The one place this arithmetic is written.
std::vector<Position> SystemSolver::basisNodesOf(Grid const &g, unsigned int kk)
{
    // DGSoln::getPoints, for a level a solver's y need not be at. By value:
    // getBasis returns a copy.
    const NodalBasis basis = NodalBasis::getBasis(kk);
    Vector const &nodes = basis.getNodes();
    const Index cells = g.getNCells();
    std::vector<Position> out;
    out.reserve(static_cast<size_t>(cells) * (kk + 1));
    for (Index i = 0; i < cells; ++i)
        for (Index j = 0; j < static_cast<Index>(kk) + 1; ++j)
            out.push_back(g[i].fromRef(nodes(j)));
    return out;
}

EvaluationPlan SystemSolver::evaluationPlanFor(Grid const &grid, unsigned int kPlan) const
{
    using Kind = EvaluationKind;
    using Entry = EvaluationEntry;
    using Cadence = EvaluationCadence;

    // `grid` is the parameter, which shadows the member: everything below is
    // about the level asked for, and nothing about the one this solver was
    // built for.
    const Index k = kPlan;
    const Index nCells = grid.getNCells();

    EvaluationPlan plan;
    plan.grid = grid;
    plan.k = k;
    plan.superconvergent = superconvergent;
    plan.steady = solvesForSteadyState();

    auto add = [&plan](Kind kind, Entry entry, Cadence cadence, Index calls,
                       Index perCell, std::vector<Position> const &points)
    {
        plan.sites.push_back({kind, entry, cadence, calls, perCell, points});
    };

    // The physics nodes: the k+2 star nodes under the superconvergent scheme,
    // the k+1 basis nodes otherwise. residual(), evaluatePhysicsDerivatives(),
    // the adjoint and the initial condition all choose between them the same way
    // (physicsNodesAt). The scalar and field rows use the basis nodes whatever
    // the flag.
    const std::vector<Position> basisNodes = basisNodesOf(grid, kPlan);
    const std::vector<Position> physicsNodes =
        superconvergent ? Postprocessor::starPointsOn(grid, k) : basisNodes;
    const Index physicsPerCell = superconvergent ? k + 2 : k + 1;
    const Index basisPerCell = k + 1;

    // residual()
    add(Kind::Residual, Entry::ComputePhysics, Cadence::PerResidual, 1, physicsPerCell,
        physicsNodes);
    if (nScalars > 0)
        add(Kind::ScalarConstraint, Entry::ScalarG, Cadence::PerResidual, nScalars,
            basisPerCell, basisNodes);

    // updateMatricesForJacSolve(), and checkEffectiveMassMatrix() once at the
    // start of a run whose sources read du/dt.
    add(Kind::Jacobian, Entry::ComputePhysicsDerivatives, Cadence::PerJacobianBuild, 1,
        physicsPerCell, physicsNodes);
    if (problem->anySourceReadsTimeDerivatives())
    {
        add(Kind::Jacobian, Entry::ComputeSourceTimeDerivatives, Cadence::PerJacobianBuild, 1,
            physicsPerCell, physicsNodes);
        add(Kind::Jacobian, Entry::ComputePhysicsDerivatives, Cadence::OncePerRun, 1,
            physicsPerCell, physicsNodes);
        add(Kind::Jacobian, Entry::ComputeSourceTimeDerivatives, Cadence::OncePerRun, 1,
            physicsPerCell, physicsNodes);
    }
    if (nScalars > 0)
    {
        add(Kind::ScalarCoupling, Entry::Pointwise, Cadence::PerJacobianBuild, 1,
            physicsPerCell, physicsNodes);
        add(Kind::ScalarJacobian, Entry::ScalarGPrime, Cadence::PerJacobianBuild, 1,
            basisPerCell, basisNodes);
    }
    if (fieldModel || reducedCoupling())
    {
        // The hooks pointwise, or one batched evaluation per geometry slot and
        // one at the nodes as they stand (differencedGeometryResponse). The
        // same at tier 1, whose A_g is A1 before the chain through dg/dpsi.
        if (problem->spec().geometryDerivatives == GeometryDerivatives::Differenced)
            add(Kind::FieldCoupling, Entry::ComputePhysics, Cadence::PerJacobianBuild,
                nGeom + 1, physicsPerCell, physicsNodes);
        else
            add(Kind::FieldCoupling, Entry::Pointwise, Cadence::PerJacobianBuild, 1,
                physicsPerCell, physicsNodes);
    }

    // addBoundaryRows() on every residual, applyBoundaryRowJacobian() on every
    // build, and once a run each checkBoundaryRows() and explicitTimeDerivative():
    // one call per end whose rows are the case's, at that end's face. Linear
    // rows ask the case for nothing but their datum.
    {
        std::vector<Position> rowFaces;
        if (problem->boundaryRowsFromHook(BoundarySide::Lower))
            rowFaces.push_back(grid.lowerBoundary());
        if (problem->boundaryRowsFromHook(BoundarySide::Upper))
            rowFaces.push_back(grid.upperBoundary());
        if (!rowFaces.empty())
        {
            add(Kind::BoundaryRows, Entry::BoundaryRows, Cadence::PerResidual, 1, 0, rowFaces);
            add(Kind::BoundaryRows, Entry::BoundaryRows, Cadence::PerJacobianBuild, 1, 0, rowFaces);
            add(Kind::BoundaryRows, Entry::BoundaryRows, Cadence::OncePerRun, 2, 0, rowFaces);
        }
    }

    // faceStates(): both faces of every cell, one-sided, so each interior face
    // appears twice -- once as the upper face of the cell below it and once as
    // the lower face of the cell above.
    if (tauEvaluatesFaces())
    {
        std::vector<Position> faces;
        faces.reserve(2 * nCells);
        for (Index i = 0; i < nCells; ++i)
        {
            faces.push_back(grid[i].x_l);
            faces.push_back(grid[i].x_u);
        }

        if (tauFollowsResidual())
        {
            add(Kind::TauFaces, Entry::ComputePhysicsDerivatives, Cadence::PerResidual, 1, 2,
                faces);
            // faceKappaOverH once, then once per component of the face state for
            // faceTauJacobian's forward differences.
            add(Kind::TauFaces, Entry::ComputePhysicsDerivatives, Cadence::PerJacobianBuild,
                1 + 3 * nVars + nAux, 2, faces);
            // setInitialConditions(), for the initial du/dt solve, which a
            // steady solve skips.
            if (!plan.steady)
                add(Kind::TauFaces, Entry::ComputePhysicsDerivatives, Cadence::OncePerRun, 1, 2,
                    faces);
        }
        else
        {
            add(Kind::TauFaces, Entry::ComputePhysicsDerivatives, Cadence::PerContinuationStep, 1,
                2, faces);
            if (tauRefreshedPerJacobian())
                add(Kind::TauFaces, Entry::ComputePhysicsDerivatives, Cadence::PerJacobianBuild,
                    1, 2, faces);
        }
    }

    // fluxBalanceAt(): the case's flux on the same faces, and at the datum of an
    // end that anchors the balance by its gradient. At every residual of a
    // steady solve under the test, at the end of each one otherwise.
    if (fluxBalanceWanted())
    {
        const Cadence cadence = steadyTest == SteadyTest::FluxBalance ? Cadence::PerResidual
                                                                      : Cadence::PerSteadySolve;
        std::vector<Position> faces;
        faces.reserve(2 * nCells);
        for (Index i = 0; i < nCells; ++i)
        {
            faces.push_back(grid[i].x_l);
            faces.push_back(grid[i].x_u);
        }
        add(Kind::FluxBalance, Entry::ComputePhysics, cadence, 1, 2, faces);
        std::vector<Position> ends;
        for (BoundarySide side : gradientAnchorSides())
            ends.push_back(side == BoundarySide::Lower ? grid.lowerBoundary() : grid.upperBoundary());
        if (!ends.empty())
            add(Kind::FluxBalance, Entry::ComputePhysics, cadence, 1, 0, ends);
    }

    // nodalKappaOverH(): on the physics nodes, so a nodal tau adds sites but no
    // point set. Wherever a Jacobian build has just evaluated the derivatives
    // there, kappa is read off them and costs nothing.
    if (tauEvaluatesNodes())
    {
        if (tauFollowsResidual())
        {
            add(Kind::TauNodes, Entry::ComputePhysicsDerivatives, Cadence::PerResidual, 1,
                physicsPerCell, physicsNodes);
            // nodalTauJacobian's forward differences, once per component of the
            // nodal state.
            add(Kind::TauNodes, Entry::ComputePhysicsDerivatives, Cadence::PerJacobianBuild,
                3 * nVars + nAux, physicsPerCell, physicsNodes);
            // setInitialConditions(), for the initial du/dt solve, which a
            // steady solve skips.
            if (!plan.steady)
                add(Kind::TauNodes, Entry::ComputePhysicsDerivatives, Cadence::OncePerRun, 1,
                    physicsPerCell, physicsNodes);
        }
        else
            // freezeTauAt() before the run's first Jacobian build; every tau
            // after that comes off a build's own derivatives.
            add(Kind::TauNodes, Entry::ComputePhysicsDerivatives, Cadence::OncePerRun, 1,
                physicsPerCell, physicsNodes);
    }

    // setInitialConditions(): assignSigmaFromFlux's ComputePhysics, and the du/dt
    // solve's unless the run is a steady solve. Listed whether or not a restart
    // will skip the first -- a plan says nothing about the run, so that a restart
    // is not a change of plan -- which makes the count an upper bound. On the
    // physics nodes, like the residual: both sweeps solve rows the residual
    // defines, so they sample where it samples, and a superconvergent level
    // asks a case for the k+2 star nodes alone.
    add(Kind::InitialCondition, Entry::ComputePhysics, Cadence::OncePerRun,
        plan.steady ? 1 : 2, physicsPerCell, physicsNodes);

    // ...and, after the du/dt solve, each differential scalar's initial
    // derivative.
    Index differentialScalars = 0;
    for (Index s = 0; s < nScalars; ++s)
        if (problem->isScalarDifferential(s))
            ++differentialScalars;
    if (!plan.steady && differentialScalars > 0)
        add(Kind::ScalarConstraint, Entry::InitialScalarDerivative, Cadence::OncePerRun,
            differentialScalars, basisPerCell, basisNodes);

    // The end-of-run adjoint operator, at most once: every objective shares it,
    // and it is the last Jacobian build's -- no call at all -- when that build
    // was at the final state, as a steady solve that estimated its objective
    // leaves it. The objective estimate itself and an adjoint solved on demand
    // reuse a build and evaluate nothing.
    if (adjointProblem != nullptr)
        add(Kind::Adjoint, Entry::ComputePhysicsDerivatives, Cadence::PerAdjointSolve, 1,
            physicsPerCell, physicsNodes);

    // The discretisation estimate at the end of each steady solve: the physics
    // and its derivatives at the nodes of the enriched basis, two degrees beyond
    // the scheme's own physics interpolation. Listed whenever the solver is
    // configured to estimate, since whether a given solve estimates is decided
    // per slice; estimateDiscretisationError refuses any other solver, so the
    // listing is exact.
    if (estimateDiscretisation && adjointProblem != nullptr)
    {
        const Index ke = k + enrichmentIncrement();
        const NodalBasis rich = NodalBasis::getBasis(ke);
        Vector const &nodes = rich.getNodes();
        std::vector<Position> richNodes;
        richNodes.reserve(nCells * (ke + 1));
        for (Index i = 0; i < nCells; ++i)
            for (Index j = 0; j < ke + 1; ++j)
                richNodes.push_back(grid[i].fromRef(nodes(j)));
        add(Kind::DiscretisationEstimate, Entry::ComputePhysics, Cadence::PerObjectiveEstimate,
            1, ke + 1, richNodes);
        if (discretisationAdjoint == DiscretisationAdjoint::Enriched)
            add(Kind::DiscretisationEstimate, Entry::ComputePhysicsDerivatives,
                Cadence::PerObjectiveEstimate, 1, ke + 1, richNodes);
    }

    // The pointwise hooks the L2 projection and the mass matrix integrate, at the
    // Gauss points of NodalBasis's integrator -- in the order boost's gauss<>
    // visits them, and computed as it computes them, so these are the positions
    // the hooks see bit for bit.
    std::vector<Position> gauss;
    {
        auto const &abscissae = NodalBasis::abscissae();
        gauss.reserve(nCells * 2 * abscissae.size());
        for (Index i = 0; i < nCells; ++i)
        {
            const Position avg = (grid[i].x_l + grid[i].x_u) * 0.5;
            const Position scale = (grid[i].x_u - grid[i].x_l) * 0.5;
            for (double a : abscissae)
            {
                gauss.push_back(avg + scale * a);
                gauss.push_back(avg + scale * -a);
            }
        }
    }
    const Index gaussPerCell = 2 * static_cast<Index>(NodalBasis::abscissae().size());

    // InitialValue, InitialDerivative and InitialAuxValue, on a cold start; each
    // Gauss point is visited once per basis function it is tested against. A
    // restart makes none of these calls and is the same plan.
    //
    // **Dropped under initialStateReadsGeometry**, where the cold path forms
    // the state at the basis nodes instead and never projects. Left in, the
    // plan would announce 30 Gauss points a cell that nothing visits -- and a
    // case that compiles for what it is announced would compile for a point set
    // it is never handed.
    if (!problem->initialStateReadsGeometry())
        add(Kind::InitialProjection, Entry::Pointwise, Cadence::OncePerRun, k + 1, gaussPerCell,
            gauss);
    else
        // InitialProfilesAt and InitialState, on the k+1 basis nodes, on a cold
        // start. `calls` is 1 + the passes the run may take: pass 0 and then one
        // call per Picard pass, an upper bound for the plan's reason -- a run
        // that converges sooner makes fewer.
        add(Kind::InitialState, Entry::InitialState, Cadence::OncePerRun,
            1 + (solvesForSteadyState() ? 0 : initialGeometryIterations), k + 1, basisNodes);

    // aFn, into XMats: once per pair of basis functions, by the
    // initialiseMatrices() of a solver's first run and no other.
    add(Kind::MassMatrix, Entry::Pointwise, Cadence::OncePerSolver, (k + 1) * (k + 1),
        gaussPerCell, gauss);

    // The case's declared outputs, on the output grid, once per written slice.
    // Listed only when the case declares outputs *and* the run writes, so every
    // case that declares none has the plan it had before, site for site.
    //
    // `perCell` is 0: the output grid is not a per-cell set -- it is a uniform
    // grid of nOut points over the whole domain, which no cell count divides.
    // batchSize() reads the whole point set, which is what a case compiles for.
    if (problem->numOutputProfiles() > 0 && writeOutput && nOut > 1)
        add(Kind::Output, Entry::ComputeOutputs, Cadence::PerOutput, 1, 0,
            outputGridFor(grid));

    // The case's declared totals, on the k+1 basis nodes, once per written
    // slice. A separate site from the profiles above and not a second use of
    // one: the two hooks are handed different point sets, and a case that
    // compiles per batch shape compiles for both.
    //
    // Gated on writeOutput but *not* on nOut, which the profile site needs and
    // this one does not: a total is a time series on (t) alone, read off the
    // basis nodes, so a run whose output grid is empty still writes its totals.
    //
    // The basis nodes are already announced by other sites in most
    // configurations -- they are the physics nodes without the superconvergent
    // scheme, and a scalar constraint announces them with it -- but not in all,
    // and a site is a cadence as well as a point set: this one says the case is
    // asked at a write, which no other site says.
    if (problem->numOutputTotals() > 0 && writeOutput)
        add(Kind::OutputTotals, Entry::ComputeOutputTotals, Cadence::PerOutput, 1, k + 1,
            basisNodes);

    return plan;
}

// See the declaration. The geometry counterpart of evaluationPlanFor, built
// from the same discretisation: where the *source* is asked, not where the case
// is. Tight as well as complete -- a point set appears only under the
// configuration that actually asks for it, because a set a model freezes and is
// never asked for is a cost it pays on every Solve for nothing.
GeometryPlan SystemSolver::geometryPlanFor(Grid const &gridPlan, unsigned int kPlan) const
{
    GeometryPlan plan;
    plan.grid = gridPlan;
    plan.k = kPlan;
    plan.superconvergent = superconvergent;
    plan.nGeom = nGeom;

    // Nothing supplies geometry, so nothing is ever asked for it. An empty plan,
    // which initialize() has no one to deliver.
    if (!fieldModel && !equilibriumModel)
        return plan;

    const Index kk = kPlan;
    const Index cells = gridPlan.getNCells();

    auto add = [&plan](GeometryCadence cadence, std::string use, std::vector<Position> points)
    { plan.sites.push_back({cadence, std::move(use), std::move(points)}); };

    // The same points evaluationPlanFor announces to the case, from the same
    // function: a model may refuse a point it was not promised, so the two
    // plans have to agree bit for bit.
    const std::vector<Position> basisNodes = basisNodesOf(gridPlan, kPlan);
    const std::vector<Position> physicsNodes =
        superconvergent ? Postprocessor::starPointsOn(gridPlan, kk) : basisNodes;

    // physicsNodesAt(): the metric the physics is evaluated on, at every
    // residual, every Jacobian build and both initial-condition sweeps.
    add(GeometryCadence::EverySolve, "physicsNodesAt(): the metric the physics is evaluated on",
        physicsNodes);

    // scalarStatesAt(): the basis nodes, which a scalar constraint integrating
    // over the device reads (a mirror's V'). Two conditions, both of them
    // narrower than they look, and every_geometry_call_is_announced found the
    // second by announcing a set no run asked for:
    //
    //  * under the superconvergent scheme only -- without it the physics nodes
    //    *are* the basis nodes, and scalarStatesAt copies the geometry already
    //    evaluated rather than asking for it again;
    //  * with global scalars only -- scalarStatesAt is reached from ScalarGPrime
    //    and the two scalar-constraint sites, each of them behind nScalars > 0.
    //
    // geometryInputAt, which an equilibrium model is handed as its own input,
    // evaluates no geometry at all: it is evalOnNodes with the scalars dropped.
    //  * printOnNodes(): the same nodes again, unconditionally, when a
    //    PHYSICS_DEBUG build is asked for the .dydt.dat and .res.dat files.
    //    physics_debug is a compile-time constant and WriteDebugDatFiles is a
    //    key, so the plan stays a function of the configuration. (debugDat
    //    itself is not readable here: initialize() computes it after the plan
    //    is delivered.)
    if (superconvergent && (nScalars > 0 || (physics_debug && writeDebugDatFiles)))
        add(GeometryCadence::EverySolve,
            "scalarStatesAt() and, in a PHYSICS_DEBUG build, printOnNodes(): the basis nodes",
            basisNodes);

    // faceStates(): both faces of every cell, one-sided, so each interior face
    // is asked for twice -- once from the cell below and once from the cell
    // above. Only a tau scaling that evaluates faces and the flux balance reach
    // it.
    if (tauEvaluatesFaces() || fluxBalanceWanted())
    {
        std::vector<Position> faces;
        faces.reserve(2 * cells);
        for (Index i = 0; i < cells; ++i)
        {
            faces.push_back(gridPlan[i].x_l);
            faces.push_back(gridPlan[i].x_u);
        }
        add(GeometryCadence::EverySolve, "faceStates(): both faces of every cell", std::move(faces));
    }

    // The two boundary faces, for a case whose Dirichlet datum reads the
    // geometry there (SystemSpec::boundaryReadsGeometry). Asked for by
    // assembleBoundaryData on every residual and every Jacobian build, by
    // ApplyDirichletBCs before every report, and by faceStates and faceJumps
    // under a tau scaling that evaluates faces.
    //
    // Announced whether or not the faces are already covered by another site --
    // a mesh whose first and last basis nodes sit at the ends does not happen
    // here (the nodes are Chebyshev points of the first kind, strictly
    // interior), and tauEvaluatesFaces is a configuration away. A duplicate
    // point in a plan costs nothing; a missing one is a refusal.
    if (problem->boundaryReadsGeometry())
        add(GeometryCadence::EverySolve, "the boundary data: the two ends of the domain",
            {gridPlan.lowerBoundary(), gridPlan.upperBoundary()});

    // setInitialStateFromGeometry(): the basis nodes at t0, for a case that
    // forms its initial state from the geometry. The initial equilibrium is
    // asked for them once, and each Picard pass asks again.
    //
    // Its own cadence, and announced even under the superconvergent scheme
    // where the basis nodes may already be an EverySolve site: the cadence is
    // the information -- a model that keeps its EverySolve extraction need not
    // keep this one -- and a duplicate point in a plan costs nothing while a
    // missing one is a refusal.
    //
    // An upper bound: how many passes a run takes is a function of the run,
    // which a plan may not be, so a run that converges in one pass announces
    // points it asks for once. That direction is the safe one.
    if (problem->initialStateReadsGeometry())
        add(GeometryCadence::OncePerRun,
            "setInitialStateFromGeometry(): the basis nodes at t0", basisNodes);

    // updateReducedBlocks(): the points a tier-1 model's response is taken at.
    // couplingPoints is the physics points, and the model's own input points as
    // well when a scalar constraint reads geometry under the superconvergent
    // scheme -- which is a runtime fact (scalar.dGdGeometry), so the plan
    // announces the union whenever that configuration could reach it. Under the
    // superconvergent scheme the basis nodes are announced above in any case, so
    // this adds a use rather than a point set.
    if (reducedCoupling())
    {
        std::vector<Position> coupling = physicsNodes;
        if (superconvergent && nScalars > 0)
            coupling.insert(coupling.end(), basisNodes.begin(), basisNodes.end());
        add(GeometryCadence::EverySolve, "updateReducedBlocks(): the tier-1 coupling points",
            std::move(coupling));
    }

    // The output grid, which the slice file and the restart file build from nOut
    // with the same formula -- so one set, not two, and it has to be this
    // arithmetic in this order to agree with them bit for bit.
    //
    // Gated on WriteOutput and *not* on WriteGeometry, which is less obvious
    // than it looks and was found by a model that refuses what it was not
    // promised. WriteGeometry governs the model's own slots in the field group,
    // and with it off nothing asks the model for those. It does not govern a
    // *case's* diagnostics: AutodiffTransportSystem writes its AuxG by calling
    // fillGeometry at each output point in turn (AutodiffTransportSystem.cpp),
    // which reaches the geometry provider and so the model, one point at a
    // time, whenever a slice is written. So the output points can be asked for
    // with WriteGeometry off, and a plan that left them out would have the
    // model refuse a point MaNTA had undertaken never to ask at. Announced
    // under WriteOutput, they cover both.
    //
    // nOut == 1 makes no grid at all (the formula divides by nOut - 1), which is
    // a pre-existing edge the output path shares.
    if (writeOutput && nOut > 1)
        add(GeometryCadence::AtOutput, "the output grid: every slice, and the restart file",
            outputGridFor(gridPlan));

    // ComputeOutputTotals(): the basis nodes, asked for at every write.
    //
    // The widening a total needs. The basis nodes are an EverySolve site
    // already in most configurations -- without the superconvergent scheme
    // they *are* the physics nodes, and with it a scalar constraint announces
    // them -- but a case may declare a total with neither, and then this is the
    // only site that carries them. Announced whenever a total is declared and
    // the run writes, duplicate or not: a duplicate point in a plan costs
    // nothing, and a missing one is a refusal.
    //
    // The cadence is the other half of what this says. A model that keeps its
    // EverySolve extraction of the basis nodes need not keep an AtOutput one,
    // and the two are asked at different states -- the output geometry comes
    // off the output equilibrium, which is why geometryForOutput exists.
    if (problem->numOutputTotals() > 0 && writeOutput)
        add(GeometryCadence::AtOutput,
            "ComputeOutputTotals(): the basis nodes, every written slice", basisNodes);

    return plan;
}

// See the declaration. The geometry the initial state is formed on.
Matrix SystemSolver::initialGeometryAt(Equilibrium const *eq0,
                                       std::vector<Position> const &points) const
{
    const Index n = static_cast<Index>(points.size());
    if (nGeom == 0)
        return Matrix(0, n);

    Matrix g = Matrix::Zero(nGeom, n);
    if (equilibriumModel)
    {
        // No initial equilibrium: the case's hook sees no geometry, which is
        // today's behaviour and what the base class's null return means.
        if (!eq0)
            return Matrix(0, n);
        equilibriumModel->Geometry(g, *eq0, points);
        return g;
    }

    // Tier 2. psi0 is already in `y` -- the caller put it there -- and the
    // geometry follows from it without any transport state at all (section
    // 1.3). Exact for a differential psi; for an algebraic one it is as good as
    // psi0, since IDACalcIC re-solves psi while holding u fixed.
    const Vector psi = y.getField();
    Vector col(nGeom);
    for (Index j = 0; j < n; ++j)
    {
        col.setZero();
        fieldModel->Geometry(col, psi, points[static_cast<size_t>(j)], t0);
        g.col(j) = col;
    }
    return g;
}

// See the declaration. getErrorWeights' scaling, on the contents alone.
double SystemSolver::initialStateChange(Matrix const &next, Matrix const &previous) const
{
    const Index n = next.cols();
    if (n == 0 || nVars == 0)
        return 0.0;

    auto atolOf = [&](Index v) { return atol.size() == static_cast<size_t>(nVars) ? atol[v] : atol[0]; };

    double sum = 0.0;
    for (Index v = 0; v < nVars; ++v)
    {
        const double a = atolOf(v);
        for (Index j = 0; j < n; ++j)
        {
            const double w = 1.0 / (rtol * std::abs(previous(v, j)) + a);
            const double d = (next(v, j) - previous(v, j)) * w;
            sum += d * d;
        }
    }
    return std::sqrt(sum / static_cast<double>(nVars * n));
}

// See the declaration. The three stages, the opt-in Picard loop on top of
// them, and the measurement that says whether a pass was worth paying for.
void SystemSolver::setInitialStateFromGeometry()
{
    const std::vector<Position> points = basisNodesOf(grid, k);
    const Index n = static_cast<Index>(points.size());
    const Vector weights = integrator.integrationWeights(y.getBasis(), grid);

    // Stage 1. The case's physical profiles, which depend on no geometry --
    // that is what breaks the chicken-and-egg.
    InitialProfiles profiles = problem->InitialProfilesAt(points, t0);
    profiles.validate(n);

    // Stage 2. The source's initial equilibrium from them.
    std::shared_ptr<Equilibrium const> eq0;
    if (equilibriumModel)
        eq0 = equilibriumModel->InitialEquilibrium(profiles, points, weights, t0);
    else if (fieldModel)
    {
        // psi0 first: the geometry is a function of it, and every evaluation
        // below reads that geometry. The caller's own InitialFieldValue call is
        // skipped on this path -- this overload defaults to it.
        Vector psi0 = Vector::Zero(nField);
        fieldModel->InitialFieldFromProfiles(psi0, profiles, points, weights, t0);
        y.getField() = psi0;
    }

    Matrix geometry = initialGeometryAt(eq0.get(), points);

    // The warm start of the run's first Solve, under an **empty key**. It is
    // not the equilibrium of the state about to be formed, so it must never
    // satisfy a cache lookup -- equilibriumAt compares the key's size first, and
    // an empty one can never match.
    if (eq0)
    {
        equilibriumCache.input.clear();
        equilibriumCache.t = t0;
        equilibriumCache.eq = eq0;
    }

    // Stage 3, and then the passes.
    auto formState = [&](Matrix const &g)
    {
        GlobalState at(n, 0, nVars, nScalars, nAux, static_cast<Index>(g.rows()));
        if (g.rows() > 0)
            at.GeometryMatrix() = g;

        GlobalState out(n, 0, nVars, nScalars, nAux, static_cast<Index>(g.rows()));
        // The same geometry `at` carries. `out` is not only the case's
        // out-parameter: it is the state InitialScalarValueFromState is then
        // handed, and a controller whose initial value is an integral of the
        // state reads V' out of it. Left zero, that integral divides by zero
        // and the run dies in IDACalcIC with nothing naming the geometry.
        if (g.rows() > 0)
            out.GeometryMatrix() = g;
        // Empty, so that hasDerivative() says whether the case filled it. A
        // case that can give q0 exactly calls useDerivative(); one that cannot
        // leaves it alone and MaNTA differentiates the interpolated u0.
        out.clearDerivative();
        problem->InitialState(out, at, points, t0);
        return out;
    };

    auto writeState = [&](GlobalState const &out)
    {
        y.AssignUFromNodes(out.Variable());
        if (out.hasDerivative())
            y.AssignQFromNodes(out.Derivative());
        else
            y.AssignQFromU();
        if (nAux > 0)
            y.AssignAuxFromNodes(out.Aux());
    };

    GlobalState state = formState(geometry);
    writeState(state);

    // A steady solve takes no passes whatever the key says: it converges to the
    // consistent state regardless, so starting inconsistent costs Newton steps
    // and never correctness.
    const Index maxPasses = solvesForSteadyState() ? 0 : initialGeometryIterations;

    double previousChange = std::numeric_limits<double>::infinity();
    for (Index pass = 1; pass <= maxPasses && nGeom > 0 && (equilibriumModel || fieldModel); ++pass)
    {
        // The model's own geometry at the state just formed. Through
        // equilibriumAt, so it is the run's first Solve and is warm-started
        // from eq0 -- the loop iterates *from* the initial equilibrium, not
        // from
        // vacuum, which is the whole reason the loop is worth building.
        Matrix next(nGeom, n);
        if (equilibriumModel)
        {
            next.setZero();
            equilibriumModel->Geometry(next, equilibriumAt(y, t0), points);
        }
        else
        {
            // Tier 2's psi is a solver unknown and nothing above moved it, so
            // its geometry cannot change between passes: there is nothing to
            // iterate. Recorded rather than silently looping.
            logmsg<LOG_LEVEL::WARNING>(
                "InitialGeometryIterations has no effect at tier 2: psi is a solver unknown with "
                "its own initial value, so the geometry at t0 does not depend on the transport "
                "state. No passes taken.");
            break;
        }

        const Matrix previousVariable = state.Variable();
        geometry = next;
        state = formState(geometry);
        writeState(state);
        ++initialGeometryPasses;

        const double change = initialStateChange(state.Variable(), previousVariable);
        // std::println, not logmsg<INFO>: INFO is compiled out of a Release
        // build (Logging.hpp), and a measurement a user cannot see is not
        // evidence. Only a run that asked for passes prints these, so a run
        // that did not reads exactly as it did before.
        std::println("Initial geometry pass {}: contents moved {:.3g} in the run's error weights",
                     pass, change);

        // Converged: a change at or below a tenth of the run's own tolerance is
        // a state the first Newton step would have reached anyway.
        if (change <= initialGeometryTolerance)
            break;

        // Not contracting *usefully*. Each pass is a content-driven equilibrium
        // solve -- exactly the operation MEQ's stage-3 note records stalling --
        // so a loop whose increments are not shrinking is spending the most
        // expensive thing in the run to no purpose. Stop and say so.
        //
        // The test is against 0.9 of the previous pass rather than against the
        // previous pass itself, and the slack is load bearing. The measure is
        // relative -- 1/(rtol |u| + atol) -- so for a map that is diverging
        // geometrically the ratio of successive increments *saturates* at a
        // constant rather than growing, and a bare `>=` is then decided by
        // round-off. A loop contracting by less than a tenth a pass would in
        // any case exhaust its budget without reaching tolerance, which is the
        // waste this exists to catch.
        if (change >= 0.9 * previousChange)
        {
            logmsg<LOG_LEVEL::WARNING>(
                "The initial geometry iteration is not contracting: pass {} moved the contents "
                "{:.3g} against the previous pass's {:.3g}. Stopping after {} pass(es); the "
                "initial state is the last one formed, and the solver will reach the consistent "
                "state from it as it would from any other guess.",
                pass, change, previousChange, initialGeometryPasses);
            break;
        }
        previousChange = change;
    }

    // The measurement. How far Solve(u0) lands from the initial
    // equilibrium is the only evidence that can say whether a pass is worth
    // paying for, and only a fixture has a closed form for it -- so it is
    // logged on every run rather than asserted anywhere.
    //
    // The Solve this takes is the run's first, warm-started from eq0 and
    // cached: the next physics evaluation at this state reuses it, so the line
    // costs nothing that the run was not about to spend.
    if (equilibriumModel && eq0 && nGeom > 0)
    {
        Matrix solved = Matrix::Zero(nGeom, n);
        equilibriumModel->Geometry(solved, equilibriumAt(y, t0), points);

        double sum = 0.0;
        for (Index g = 0; g < nGeom; ++g)
        {
            // A geometry slot has units of its own and no atol to floor it, so
            // the weight is relative to the slot's own size on the grid -- the
            // scaling the coupled Jacobian's geometry rows already use.
            const double scale = geometry.row(g).cwiseAbs().maxCoeff() +
                                 solved.row(g).cwiseAbs().maxCoeff();
            const double w = 1.0 / (rtol * std::max(scale, 1e-300));
            for (Index j = 0; j < n; ++j)
            {
                const double d = (solved(g, j) - geometry(g, j)) * w;
                sum += d * d;
            }
        }
        const double gap = std::sqrt(sum / static_cast<double>(nGeom * n));
        std::println(
            "Initial geometry: Solve(u0) differs from the initial equilibrium by {:.3g} times the "
            "run's relative tolerance at the basis nodes, after {} Picard pass(es)",
            gap, initialGeometryPasses);
    }

    // The scalars, on the state just formed. A controller whose initial value
    // is an integral of the state reads V' too, and the three-argument overload
    // would form it on no geometry at all.
    for (Index sIdx = 0; sIdx < nScalars; ++sIdx)
        y.Scalar(sIdx) = problem->InitialScalarValueFromState(sIdx, state, points, weights, t0);
}

// See the declaration. The one spelling of the model's restart filename.
std::string SystemSolver::modelRestartPath(std::string const &restartFile) const
{
    std::string name = equilibriumModel ? equilibriumModel->getSpec().name
                     : fieldModel       ? fieldModel->getSpec().name
                                        : std::string{};
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    // The writer builds `<base>.restart.<name>.nc` from a base that already
    // ends in nothing; the reader has a whole filename, which is
    // `<base>.restart.nc` in the ordinary case but is whatever `RestartFile`
    // named in general. Dropping a trailing `.nc` and appending `.<name>.nc`
    // reproduces the writer's answer for the ordinary case and gives a
    // sensible one for every other.
    std::string base = restartFile;
    if (base.size() > 3 && base.compare(base.size() - 3, 3, ".nc") == 0)
        base.resize(base.size() - 3);
    return base + "." + name + ".nc";
}

// See the declaration. The reading half, which shipped two PRs after the
// writing one and without which a restarted coupled run was cold anyway.
void SystemSolver::readModelRestart()
{
    if (restartPath.empty() || (!equilibriumModel && !fieldModel))
        return;

    const std::string path = modelRestartPath(restartPath);
    const bool declared = equilibriumModel ? equilibriumModel->getSpec().writesRestart
                                           : fieldModel->getSpec().writesRestart;
    if (!std::filesystem::exists(path))
    {
        // Silent for a model that writes nothing, which is almost every one.
        // A model that *declared* it writes a restart and finds none is a
        // different matter: it is about to cold-start without being told.
        if (declared)
            logmsg<LOG_LEVEL::WARNING>(
                "The model '{}' declares that it writes restart data, but no file was found at "
                "'{}'. Its first solve will be cold.",
                equilibriumModel ? equilibriumModel->getSpec().name : fieldModel->getSpec().name,
                path);
        return;
    }

    // Not gated on writesRestart. Reading costs no equilibrium solve, and the
    // flag exists only to stop a model paying for one; a flag in front
    // of a free hook is a flag that gets forgotten, which is the experience
    // meq.manta's `writes_restart = True` is recorded for.
    try
    {
        if (fieldModel)
        {
            fieldModel->ReadRestart(Vector(y.getField()), path);
            return;
        }

        std::vector<Position> const points = basisNodesOf(grid, k);
        std::shared_ptr<Equilibrium const> eq = equilibriumModel->ReadRestart(
            path, geometryInputAt(y), points,
            integrator.integrationWeights(y.getBasis(), grid), t0);
        if (!eq)
            return;

        // The warm start of the run's first Solve, under an **empty key**, for
        // setInitialStateFromGeometry's reason: it came out of a file and is
        // not something this run computed from this state, so it must never
        // satisfy a lookup. equilibriumAt compares the key's size first.
        equilibriumCache.input.clear();
        equilibriumCache.t = t0;
        equilibriumCache.eq = std::move(eq);
    }
    catch (std::exception const &e)
    {
        // The transport state is restored and the run is sound; only the warm
        // start is lost. Taking the run down for it would make a model's
        // restart file more dangerous than no restart file at all, which is
        // the opposite of what it is for.
        logmsg<LOG_LEVEL::WARNING>(
            "The model could not read its restart data from '{}': {}. The run continues from the "
            "restored transport state, with a cold first solve.",
            path, e.what());
    }
}

void SystemSolver::setInitialConditions(N_Vector &Y, N_Vector &dYdt)
{
    logmsg<LOG_LEVEL::INFO>("Setting initial conditions");
    t = t0;
    y.Map(N_VGetArrayPointer(Y));
    dydt.Map(N_VGetArrayPointer(dYdt));

    resetCoeffs();
    if (!initialised)
        throw std::logic_error("setInitialConditions can only be called after initialising the matrices");

    // The initial dydt below is solved out of the residual equation, which reads
    // RF_cellwise and L_global -- the Dirichlet and Neumann boundary data. Both
    // are functions of time, and nothing else has evaluated them at t0 yet:
    // initialiseMatrices only sizes them, and on a *second* initialize() it is
    // skipped entirely, so they would otherwise still hold whatever the previous
    // run's last residual evaluation left behind -- its final-time boundary
    // values. That made the initial condition of every run after the first
    // subtly wrong, and was the difference that turned the once-broken
    // IDACalcIC (see Solver.cpp) into a hard failure on the second run only.
    //
    // A datum that reads the **geometry** cannot be assembled here, and this is
    // the one place in a run where that is true: psi is set a few lines below,
    // so the geometry at the faces would be a zero field's. This used to
    // assemble anyway and re-assemble at the bottom of the function, on the
    // theory that the first set of numbers is overwritten before anything reads
    // it. It is -- but a real equilibrium model does not *return* the geometry
    // of a zero field, it refuses it, and the call never comes back.
    // ThetaPinchEquilibrium raises "V' = 0 at x = 0", and so would any model
    // whose metric divides by something the field sets. No case in the tree
    // declared the flag, so nothing ran this until a Python case did.
    //
    // So this one waits: assembleInitialBoundaryData below runs it once psi is
    // final, on both the restart and the cold path, and before
    // ApplyDirichletBCs -- the only reader of a boundary datum in between.
    const bool datumReadsGeometry = problem->boundaryReadsGeometry();
    if (!datumReadsGeometry)
        updateBoundaryConditions(t0);

    // The same assembly for a geometry-reading datum, at the point on each path
    // where psi is whatever that path leaves it. A no-op for every other case,
    // which was assembled above.
    auto assembleInitialBoundaryData = [&]
    {
        if (datumReadsGeometry)
            updateBoundaryConditions(y, t0);
    };

    // The field unknowns first: geometry is a function of psi, so every physics
    // evaluation below -- starting with the initial flux -- needs them set.
    //
    // Not on a restart, where the block below copies psi out of the restart file
    // instead. Calling InitialFieldValue there would be harmless in the sense
    // that the copy overwrites it, and wrong in the sense that a model whose
    // starting guess is expensive or unavailable away from t = 0 would be asked
    // for one it does not have.
    if (fieldModel && !problem->isRestarting())
    {
        Vector psi0 = Vector::Zero(nField);
        fieldModel->InitialFieldValue(psi0);
        y.getField() = psi0;
    }

    if (problem->isRestarting())
    {
        DGSoln const &restart = problem->getRestartY();
        const bool sameGrid = restart.getGrid() == grid;
        const bool sameDiscretisation = restart.getBasis().Order() == k && sameGrid;

        // Recorded because initialize() decides whether to skip IDACalcIC from it.
        // A restart skips by default on the grounds that it resumes from a state
        // the previous run had already driven onto the constraint manifold -- and
        // that is only true on the copy path. The projection below transfers u, q,
        // aux and the scalars and then *rebuilds* sigma and the trace, so the state
        // it produces is a guess like any other. Measured on AuxVarTest resuming at
        // a lower degree: skipping there fails with IDA_ERR_FAIL, and running
        // IDACalcIC completes the run.
        restartWasProjected = !sameDiscretisation;

        if (sameDiscretisation)
        {
            // Copy restart values into y. Bit for bit, which is what the restart
            // round-trip regression cases compare, so this stays the path taken
            // whenever the discretisation matches.
            y.copy(problem->getRestartY());
        }
        else
        {
            // A restart whose polynomial degree differs from the run's. copy()
            // refuses it -- DGApproxImpl::copy throws on a different order and
            // DGSolnImpl::copy on a different grid -- so the state is projected
            // instead, by evaluating the stored element polynomials.
            //
            // AssignU's operator= is an L2 projection rather than an
            // interpolation, and that is the better of the two here: refining
            // puts the old polynomial inside the new space, where both are
            // exact, while coarsening makes the L2 projection the optimal
            // approximation and interpolation merely a choice of points.
            //
            // q is projected as its own field rather than differentiated from
            // the projected u. It is an unknown of the system in its own right,
            // and making it consistent with u is worth about 30% of the
            // subsequent solve; a fit-then-differentiate route was measured
            // 0.245 out pointwise on a field ranging to -1.0.
            y.AssignU([&restart](Index i, Position x) { return restart.u(i)(x); });
            y.AssignQ([&restart](Index i, Position x) { return restart.q(i)(x); });

            if (nAux > 0)
                y.AssignAux([&restart](Index i, Position x) { return restart.Aux(i)(x); });

            // Scalars carry no spatial discretisation, so they transfer as they
            // are whatever the degree.
            for (Index s = 0; s < nScalars; ++s)
                y.Scalar(s) = restart.Scalar(s);

            // Neither does the trace. lambda is one value per face per variable
            // -- DGSoln::Map gives it nCells + 1 entries and no basis at all --
            // so a change of *degree* leaves it transferable verbatim even though
            // copy() refuses the state as a whole. Only a change of mesh makes it
            // meaningless, and then there is nothing to do but rebuild it.
            if (sameGrid)
                for (Index v = 0; v < nVars; ++v)
                    y.lambda(v) = restart.lambda(v);

            // Nor do the field unknowns: they are the field model's own
            // representation, sized by the model rather than by the transport's
            // degree or mesh, and runManta refuses a file whose nField differs
            // from the model's. So they transfer verbatim, which is also the
            // only choice that leaves them set at all -- InitialFieldValue is
            // not called on a restart, and resetCoeffs left psi zero.
            if (nField > 0)
                y.getField() = restart.getField();
        }

        // The model's own state, now that `y` holds the restored transport
        // state and before anything evaluates physics at it: the first Solve
        // of the run is the one that gets the warm start, and on the
        // projection path below it is assignSigmaFromFlux that takes it.
        readModelRestart();

        // psi is restored -- by y.copy on the matching path, by the explicit
        // transfer on the projecting one -- so the geometry at the faces is the
        // field's now and not a zero field's.
        assembleInitialBoundaryData();

        ApplyDirichletBCs(y, t); // If dirichlet, overwrite with those boundary conditions

        // sigma is *loaded* on the copy path, not recomputed.
        //
        // y.copy() above already brought it across -- DGSoln::copy transfers sigma
        // along with u, q, lambda, the scalars and aux -- and nothing between here
        // and there disturbs the inputs it was built from: ApplyDirichletBCs
        // touches lambda only, and u and q are bit for bit the file's. So
        // assignSigmaFromFlux would rebuild sigma from exactly the state the
        // file's sigma was already built from, at the price of a full
        // ComputePhysics over every physics node.
        //
        // That price is the point. ComputePhysics evaluates SigmaFn *and* Sources
        // for every variable and AuxG for every auxiliary one, at every node, and
        // this block uses only the first of the three -- the sources and the aux
        // values are computed and dropped. On a case whose flux is expensive that
        // is a whole physics sweep bought for nothing, on the very path that
        // exists because the state is already right.
        //
        // The projection path still needs it: there sigma was never transferred,
        // since a degree change leaves the stored coefficients in the wrong space,
        // and rebuilding it from the projected u and q is what makes the sigma row
        // exact.
        if (!sameDiscretisation)
            assignSigmaFromFlux(y, t);

        // Keep the trace the file carries, on the path where it is meaningful.
        //
        // EvaluateLambda() sets lambda to {{u}}, the DG average of the two cell
        // traces (DGSoln.hpp). That is a reasonable *guess* and it is not the
        // equation lambda satisfies -- the HDG trace row is
        // Csigma sigma + Cq q + G_c u + H lambda = L(t) -- so applying it to a
        // restart throws away a converged trace and replaces it with something
        // that does not solve anything. Measured on a TestDiffusion round trip at
        // AbsoluteTolerance = 1e-8, that single call takes the weighted residual
        // of the stored state from 2.6e-3 to 556, and it is why a restart used to
        // need about ten times as many residual evaluations inside IDACalcIC as a
        // cold start (Tests/README.md).
        //
        // The projection path keeps it too, whenever the *mesh* matches. That used
        // to read "there is no stored trace to keep", which was wrong: lambda has
        // no polynomial degree -- DGSoln::Map gives it nCells + 1 entries and no
        // basis -- so a change of degree leaves it transferable verbatim even
        // though copy() refuses the state as a whole. Only a change of mesh makes
        // it meaningless, and {{u}} is then the right guess to build.
        //
        // It is worth more than it looks. The q row carries a <lambda, v n> term,
        // so discarding the trace breaks q as well as lambda: on a LinearDiffusion
        // restart coarsened from k = 4 to k = 3 at atol 1e-10, keeping it takes the
        // q block from 7.3e7 to 3.2e-7 -- machine zero, the same as the copy path.
        // That is the L2 projection commuting with the weak q equation, which it
        // does exactly, and only the trace was standing in the way.
        //
        // It does not make a projected restart consistent, and nothing can. A
        // change of degree changes the *equations*, not just the representation,
        // and each direction breaks the block whose equation moved:
        //
        //   coarsening   q transfers exactly (above), lambda does not -- u and q
        //                lost information, so the numerical flux at each face
        //                moved and the stored trace no longer balances it
        //   refinement   lambda transfers exactly (measured 4e-9, nothing at the
        //                faces changed) and q does not -- the degree-(k+1) test
        //                functions impose a q row the coarse state was never asked
        //                to satisfy
        //
        // sigma is never the problem, linear flux or not, because it is not
        // transferred at all on this path: assignSigmaFromFlux rebuilds it from
        // the projected u and q by solving its own row, so it satisfies that row
        // by construction. Measured at 1e-18 in every
        // direction on both LinearDiffusion and NonlinDiffTest.
        //
        // The nonlinearity does show up, but in lambda rather than sigma. On
        // refinement a linear flux gives sigma = -kappa q, which is embedded
        // exactly along with q, so the face flux does not move and lambda stays at
        // 4e-9. A nonlinear sigma_hat interpolated on the *new* node set is a
        // different polynomial from the old interpolant, so the face flux does
        // move: NonlinDiffTest refining 3 -> 4 leaves lambda at 4.7e8.
        //
        // q on its own can be repaired without any Jacobian. Its row is
        // A q = -B^T u + C^T lambda - RF with A the cell mass matrix, so given u
        // and lambda it is one (k+1)x(k+1) dense solve per cell per variable and
        // touches no physics; tried as an experiment it took q to 5e-15 in every
        // direction on both cases. It is not done here because it changes no
        // outcome -- every degree-transfer run tested returns exactly what it did
        // without it -- and the inconsistency simply migrates into lambda, whose
        // row then reads off a different q and sigma. lambda is the coupled one:
        // its row needs sigma, sigma needs q, q needs lambda, so closing the loop
        // is a nonlinear solve on the algebraic subsystem rather than a
        // substitution. That is exactly what IDACalcIC does, which is why
        // initialize() runs it on this path rather than skipping as it does for a
        // copied restart.
        //
        // ApplyDirichletBCs stays *above* this rather than below it, which looks
        // wrong and is not. EvaluateLambda overwrites every entry including the
        // boundary ones, so in that order the boundary data it writes is
        // discarded again on the projection path -- but moving it below breaks
        // the AuxVarTest restart round trip outright (IDA_CONV_FAIL at the first
        // step of the resumed run). The two differ only in what a Dirichlet end's
        // trace holds -- the boundary datum, or u's own trace there -- and that
        // node has an identically zero row and column, so it is not the residual
        // that notices: it is IDA's error test, which weights lambda like
        // everything else.
        //
        // The reason given for that used to be that the case sat close to the
        // edge -- rtol 1e-6 with nAux > 0, where restarting was documented as
        // marginal. That premise is gone: AuxVarTest's missing dSigma_dPhi block
        // is declared and all three round trips now survive 1e-6 / 1e-8 with the
        // CalcIC skip armed. So the ordering may no longer be load-bearing at
        // all. It has not been re-measured since, which is the only reason it is
        // still written this way; reordering is a behaviour change wanting its
        // own regression run, and is a separate question from keeping the trace.
        if (!sameDiscretisation && !sameGrid)
            y.EvaluateLambda();
    }
    else
    {
        if (problem->initialStateReadsGeometry())
        {
            // The case forms u0, q0, the aux variables and the scalars itself,
            // from the geometry of an initial equilibrium. Everything below
            // this -- the Dirichlet rows, sigma from the flux, the trace -- is
            // the same on both paths and is what makes the two one initial
            // condition rather than two that must agree.
            setInitialStateFromGeometry();
        }
        else
        {
            // Lambdas rather than std::bind_front. libstdc++ gives _Bind_front
            // two implementations of operator(), chosen by #if
            // __cpp_explicit_this_parameter -- four cv/ref-qualified overloads,
            // or one with an explicit object parameter. clang only defines that
            // macro from clang 20, and in libstdc++ before 14.4 the
            // deducing-this overload fails std::function's _Callable check when
            // the _Bind_front is converted as an lvalue. So (clang >= 20,
            // libstdc++ < 14.4) rejected these three calls, which is exactly
            // what ubuntu-24.04 gives CI's clang legs. Nothing here needed
            // bind_front, so the portable spelling is also the clearer one.
            y.AssignU([this](Index i, Position x) { return problem->InitialValue(i, x); });
            y.AssignQ([this](Index i, Position x) { return problem->InitialDerivative(i, x); });

            for (Index s = 0; s < nScalars; ++s)
            {
                y.Scalar(s) = problem->InitialScalarValue(s);
            }

            if (nAux > 0)
            {
                y.AssignAux([this](Index i, Position x) { return problem->InitialAuxValue(i, x); });
            }
        }

        // After setInitialStateFromGeometry, which runs its own Picard passes
        // and is the one thing on this path that moves psi.
        assembleInitialBoundaryData();

        ApplyDirichletBCs(y, t);

        // Zero most of dydt, we only have to set it to nonzero values for the differential parts of y

        assignSigmaFromFlux(y, t);

        y.EvaluateLambda();
    }

    // RF_cellwise and L_global, with the state this function ends on.
    //
    // assembleInitialBoundaryData above assembled them from a psi that nothing
    // since has moved, so on the cold path this repeats that evaluation. It is
    // kept for the path where the two differ: a restart at another degree
    // rebuilds sigma and the trace in between, and a datum that is not a pure
    // function of t sees the state its rows are actually solved at. Everything
    // that reads those two rows is below this line.
    //
    // Guarded, and not merely for the cost: unguarded it would be a second
    // evaluation of every case's boundary data at t0, which is a behaviour
    // change for a case whose hook is not a pure function of t. A case that
    // declares boundaryReadsGeometry has asked for exactly this.
    if (datumReadsGeometry)
        updateBoundaryConditions(y, t0);

    dydt.zeroCoeffs();

    // A steady solve is finished with the initial condition here, and the sweep
    // below is one it would throw away. What follows exists to solve the initial
    // du/dt out of the u row, and on this path that derivative reaches nobody:
    // solveSteadyState damps against its own zeroed ptcDYdt and never reads
    // dYdt, and on convergence it overwrites dYdt with zero anyway
    // (SteadyState.cpp) -- because the defining property of the answer is that
    // dy/dt vanishes, so the t0 guess is wrong for everything that reads it
    // afterwards. Returning with dydt left at the zero above is that same
    // value, reached without the sweep.
    //
    // The sweep is not incidental. ComputePhysics evaluates SigmaFn *and*
    // Sources at every node and this block keeps only the sources, so on a case
    // whose flux is expensive it is a full evaluation of the transport model
    // bought for nothing -- one of the seven a Newton steady solve of
    // python-examples/park-convergence used to spend. It is the same waste the
    // restart copy path above documents, in the other direction.
    //
    // TimeMarch is excluded by solvesForSteadyState(): it reaches a steady state
    // through IDA, which wants a consistent y' at t0 like any transient.
    if (solvesForSteadyState())
        return;

    // The dydt solve below reads D, E and RF_cellwise, so under a Diffusive
    // scaling it wants tau at the state just built rather than the constant
    // initialiseMatrices left there.
    if (tauFollowsResidual())
        applyResidualTau(faceTau(y, t0));
    else if (tauFrozenPerStep())
        freezeTauAt(y, t0);
    if (tauScaling != TauScaling::Constant)
        updateBoundaryConditions(t0);

    // A copied restart resumes the y' the file carries -- IDA's own derivative
    // at the time it was written -- for everything the solve below does not
    // set. That solve gives du/dt alone and leaves sigma, q, lambda, the
    // auxiliary variables and the field at zero: harmless on a cold start or a
    // projected restart, where IDACalcIC runs and IDA picks its own first step,
    // but this path skips IDACalcIC, and IDA_YA_YDP_INIT would hold the
    // algebraic y' where it found it anyway. A zero there tells the predictor
    // those components are standing still while they move, so the first step's
    // error estimate is h |y'|: measured on AuxVarTest, 4.1e4 at h = 0.05 and
    // falling only in proportion to h, eight error-test failures of the ten IDA
    // allows.
    //
    // du/dt is still solved, over the file's: the file's is an interpolant at
    // the output time and satisfies the u rows only to IDA's tolerance (a
    // weighted residual of 0.3 on a warm TestDiffusion restart), where the
    // solve satisfies them exactly.
    if (problem->isRestarting() && !restartWasProjected)
        dydt.copy(problem->getRestartdYdt());

    // On the residual's own nodes and projected as it projects them, so that the
    // du/dt solved here is the one the u row reads back at t0.
    const Index physicsDoF = superconvergent ? k + 2 : k + 1;
    PhysicsNodes sourceNodes = physicsNodesAt(y, t);
    auto Source_vals = problem->ComputePhysics(sourceNodes.states, sourceNodes.points, t)[1];
    for (Index var = 0; var < nVars; var++)
    {
        // Solver For dudt with dudt = X^-1( -B*Sig - D*U - E*Lam + F )
        Eigen::Vector2d lamCell;
        for (Index i = 0; i < nCells; i++)
        {
            Interval I = grid[i];

            // Evaluate Source Function
            Eigen::VectorXd S_cellwise(k + 1);

            auto ind = Eigen::seq(i * physicsDoF, (i + 1) * physicsDoF - 1);

            S_cellwise = projectOntoTestSpace(i, I, Source_vals[var](ind));

            lamCell[0] = y.lambda(var)[i];
            lamCell[1] = y.lambda(var)[i + 1];
            // dudt.coeffs[ var ][ i ].second.setZero();
            auto const &sigma_vec = y.sigma(var).getCoeff(i).second;
            auto const &u_vec = y.u(var).getCoeff(i).second;
            dydt.u(var).getCoeff(i).second =
                XMats[i].block(var * (k + 1), var * (k + 1), k + 1, k + 1).inverse() *
                (-B_cellwise[i].block(var * (k + 1), var * (k + 1), k + 1, k + 1) * sigma_vec - D_cellwise[i].block(var * (k + 1), var * (k + 1), k + 1, k + 1) * u_vec - E_cellwise[i].block(var * (k + 1), var * 2, k + 1, 2) * lamCell + RF_cellwise[i].block(nVars * (k + 1) + var * (k + 1), 0, k + 1, 1) + S_cellwise);
            // <cellwise derivative matrix> * dydt.u( var ).getCoeff( i ).second;
        }
    }
    for (Index s = 0; s < nScalars; ++s)
    {
        if (problem->isScalarDifferential(s))
        {
            dydt.Scalar(s) = problem->InitialScalarDerivative(s, y, dydt, t);
        }
    }
}

void SystemSolver::ApplyDirichletBCs(DGSoln &Y, Time tNow)
{
    // Its own, rather than whatever the last assembly left: this runs where no
    // assembly has -- at the end of the initial condition, and before every
    // report -- and the state it writes into is the one the datum belongs to.
    // A no-op for a case whose datum reads no geometry.
    fillBoundaryGeometry(Y, tNow);

    for (Index i = 0; i < nVars; ++i)
    {
        if (problem->isLowerBoundaryDirichlet(i))
        {
            Y.lambda(i)(0) = boundaryDatum(i, BoundarySide::Lower, tNow);
        }

        if (problem->isUpperBoundaryDirichlet(i))
        {
            Y.lambda(i)(grid.getNCells()) = boundaryDatum(i, BoundarySide::Upper, tNow);
        }
    }
}

void SystemSolver::initialiseMatrices()
{
    // The postprocessed u* is reported in every output, so the reconstruction is
    // built whether or not the superconvergent residual is switched on. k = 0 is
    // the exception: the degree-0 NodalBasis returns from its constructor before
    // building Vandermonde or BarycentricWeights (Basis.hpp), so it
    // cannot be evaluated off-node and there is nothing to reconstruct.
    //
    // Not on the discretisation estimate's enriched solver (massFromHook off),
    // which reports nothing and never reconstructs.
    if (k >= 1 && massFromHook)
        postprocessor = std::make_unique<Postprocessor>(grid, k, nVars, nScalars, nAux);
    else if (superconvergent)
        throw std::invalid_argument(
            "Superconvergent postprocessing requires PolynomialDegree >= 1");

    // These are temporary working space
    // Matrices we need per cell
    Eigen::MatrixXd A(nVars * (k + 1), nVars * (k + 1));
    Eigen::MatrixXd B(nVars * (k + 1), nVars * (k + 1));
    Eigen::MatrixXd D(nVars * (k + 1), nVars * (k + 1));
    // Two endpoints per cell
    Eigen::MatrixXd C(2 * nVars, nVars * (k + 1));
    Eigen::MatrixXd E(nVars * (k + 1), 2 * nVars);

    // Temporary per-variable matrices that will be assembled into the larger cell matrices as blocks
    Eigen::MatrixXd Avar(k + 1, k + 1);
    Eigen::MatrixXd Bvar(k + 1, k + 1);
    Eigen::MatrixXd Dvar(k + 1, k + 1);
    Eigen::MatrixXd Cvar(2, k + 1);
    Eigen::MatrixXd Evar(k + 1, 2);

    Eigen::MatrixXd HGlobalMat(nVars * (nCells + 1), nVars * (nCells + 1));
    HGlobalMat.setZero();
    // Banded, in trace-major order: (a - b) * nVars + (varI - varJ) with
    // a, b in {0, 1} for the two faces a cell owns, so 2 * nVars - 1 either side.
    // See K_banded's declaration for why the ordering is not the DOF layout's.
    const Index traceN = nVars * (nCells + 1);
    const Index traceBand = 2 * nVars - 1;
    K_banded.resize(traceN, traceBand, traceBand);
    adjoint_K_banded.resize(traceN, traceBand, traceBand);
    traceRhs.resize(traceN);
    L_global.resize(nVars * (nCells + 1));
    L_global.setZero();

    clearCellwiseVecs();
    for (unsigned int i = 0; i < nCells; i++)
    {
        A.setZero();
        B.setZero();
        C.setZero();
        D.setZero();
        E.setZero();
        Interval const &I(grid[i]);
        for (Index var = 0; var < nVars; var++)
        {
            Avar.setZero();
            Bvar.setZero();
            Dvar.setZero();
            // A_ij = ( phi_j, phi_i )
            y.getBasis().MassMatrix(I, Avar);
            // B_ij = ( phi_i, phi_j' )
            y.getBasis().DerivativeMatrix(I, Bvar);

            // D_ij = < tau phi_j, phi_i > on the two faces is left zero here;
            // applyResidualTau / applyJacobianTau write it, and every other tau
            // term, once the loop is done.

            A.block(var * (k + 1), var * (k + 1), k + 1, k + 1) = Avar;
            D.block(var * (k + 1), var * (k + 1), k + 1, k + 1) = Dvar;
            B.block(var * (k + 1), var * (k + 1), k + 1, k + 1) = Bvar;
        }

        A_cellwise.emplace_back(A);
        B_cellwise.emplace_back(B);
        D_cellwise.emplace_back(D);

        // M is the local DG Matrix
        Eigen::MatrixXd M(localDOF, localDOF);
        M.setZero();

        // row1
        M.block(0, 0, nVars * (k + 1), nVars * (k + 1)) = A;
        M.block(0, nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)).setZero();     // NLq added at Jac step
        M.block(0, 2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)).setZero(); // NLu added at Jac step

        // row2
        M.block(nVars * (k + 1), 0, nVars * (k + 1), nVars * (k + 1)).setZero();
        M.block(nVars * (k + 1), nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) = -A;
        M.block(nVars * (k + 1), 2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) = -B.transpose();

        // row3
        M.block(2 * nVars * (k + 1), 0, nVars * (k + 1), nVars * (k + 1)) = B;
        M.block(2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)).setZero();
        M.block(2 * nVars * (k + 1), 2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) = D; // tau terms by applyJacobianTau; X added at Jac step

        // TODO:  Consider factorization here (is M sparse nough to warrant a sparse implementation?)
        MBlocks.emplace_back(M);

        Eigen::MatrixXd CE_vec(localDOF, 2 * nVars);
        CE_vec.setZero();
        for (Index var = 0; var < nVars; var++)
        {
            Cvar.setZero();
            Evar.setZero();
            for (Index i = 0; i < k + 1; i++)
            {
                // C_ij = < psi_i, phi_j * n_x > , where psi_i are edge degrees of
                // freedom and n_x is the unit normal in the x direction
                // for a line, edge degrees of freedom are just 1 at each end
                Cvar(0, i) = -y.getBasis().Evaluate(I, i, I.x_l);
                Cvar(1, i) = y.getBasis().Evaluate(I, i, I.x_u);

                // E_ij = < phi_i, (- tau ) lambda > is written by the tau passes.

                if (I.x_l == grid.lowerBoundary() && problem->isLowerBoundaryDirichlet(var))
                    Cvar(0, i) = 0;
                // should this be is upper boundary dirichlet?
                if (I.x_u == grid.upperBoundary() && problem->isUpperBoundaryDirichlet(var))
                    Cvar(1, i) = 0;
            }

            // Construct per-cell Matrix solutions
            // ( A   NLu   NLq )^-1 [  0  ]
            // ( 0    A    B^T )    [ C^T ]
            // ( B    0     D  )    [  E  ]
            // These are the homogeneous solution, that depend on lambda
            C.block(var * 2, var * (k + 1), 2, k + 1) = Cvar;
            E.block(var * (k + 1), var * 2, k + 1, 2) = Evar;
        }

        CE_vec.block(0, 0, nVars * (k + 1), nVars * 2).setZero();
        CE_vec.block(nVars * (k + 1), 0, nVars * (k + 1), nVars * 2) = C.transpose();
        CE_vec.block(2 * nVars * (k + 1), 0, nVars * (k + 1), nVars * 2) = E;
        CE_vec.block(3 * nVars * (k + 1), 0, nAux * (k + 1), nVars * 2).setZero();
        CEBlocks.emplace_back(CE_vec);
        C_cellwise.emplace_back(C);
        E_cellwise.emplace_back(E);

        // To store the RHS. Sized and zeroed here; the boundary data that goes in
        // it is *time dependent*, so filling it is updateBoundaryConditions's job
        // and setInitialConditions calls that for t0 before reading it. This used
        // to carry a third copy of that loop, evaluated at a hardcoded t = 0.0 --
        // wrong for any run with t0 != 0, and stale on a second initialize(),
        // where initialiseMatrices is skipped and RF_cellwise still held the
        // previous run's final-time boundary values.
        RF_cellwise.emplace_back(nVars * 2 * (k + 1));

        // R is composed of parts of the values of
        // u on the total domain boundary
        // don't need to do RHS terms here, those are now in 'Sources'
        RF_cellwise[i].setZero();

        // For Neumann, need a structure more like
        // If (boundary cell)
        // C is multiplied by Q and not sigma, so we need to change the structure of CG cellwise, also need to zero the contribution of sigma at the boundary so it can float
        // if the flux is a complicated nonlinear function of the other variables, zero sigma does not necessarily mean zero q
        // So we set up a "double" C matrix that includes all of this information and set the sigma and q portions at once

        // Per-cell contributions to the global matrices K and F.
        // First fill G
        Eigen::MatrixXd G(2 * nVars, nVars * (k + 1));
        G.setZero();
        Eigen::MatrixXd Cq(2 * nVars, nVars * (k + 1));
        Eigen::MatrixXd Csigma(2 * nVars, nVars * (k + 1));
        Cq.setZero();
        Csigma.setZero();
        for (Index var = 0; var < nVars; var++)
        {
            Eigen::MatrixXd Gvar(2, k + 1);
            Eigen::MatrixXd Cq_var(2, k + 1);
            Eigen::MatrixXd Csigma_var(2, k + 1);
            Cq_var.setZero();
            Csigma_var.setZero();
            Gvar.setZero();
            for (Index i = 0; i < k + 1; i++)
            {
                // C_ij = < psi_i, phi_j * n_x > , where psi_i are edge degrees of
                // freedom and n_x is the unit normal in the x direction
                // for a line, edge degrees of freedom are just 1 at each end

                // Always set this for sigma
                Csigma_var(1, i) = y.getBasis().Evaluate(I, i, I.x_u);
                Csigma_var(0, i) = -y.getBasis().Evaluate(I, i, I.x_l);

                // Every non-Dirichlet end, Neumann and Mixed alike, is assembled
                // from the same two lines. The row this face contributes is
                //     (b q + d sigma).n + tau (u - lambda) + n a lambda = n c
                // so dividing by the outward normal leaves the case author's
                // `a u + b q + d sigma = c` with no normals in it -- the
                // convention today's Neumann already follows, the +-phi here and
                // the +-c in L_global cancelling to give `q = g` at both ends.
                //
                // Neumann arrives here as b = 1, or d = 1 under zeroFlux, through
                // effectiveLowerBoundary; that is the whole of what the flag
                // means, and it is now the only place the flag is read. The two
                // hand-written branches this replaces said the same thing in four
                // copies, one per (end, flag) pair, with the zeroFlux arms
                // restating an assignment made three lines above.
                if (I.x_l == grid.lowerBoundary() && !problem->isLowerBoundaryDirichlet(var))
                {
                    auto const bc = effectiveLowerBoundary(var);
                    Csigma_var(0, i) = -bc.d * y.getBasis().Evaluate(I, i, I.x_l);
                    Cq_var(0, i) = -bc.b * y.getBasis().Evaluate(I, i, I.x_l);
                }
                if (I.x_u == grid.upperBoundary() && !problem->isUpperBoundaryDirichlet(var))
                {
                    auto const bc = effectiveUpperBoundary(var);
                    Csigma_var(1, i) = bc.d * y.getBasis().Evaluate(I, i, I.x_u);
                    Cq_var(1, i) = bc.b * y.getBasis().Evaluate(I, i, I.x_u);
                }

                // G, tau u on each face, is written by the tau passes.

                // If Dirichlet, proceed as normal
                if (I.x_l == grid.lowerBoundary() && problem->isLowerBoundaryDirichlet(var))
                    Csigma_var(0, i) = 0.0;

                if (I.x_u == grid.upperBoundary() && problem->isUpperBoundaryDirichlet(var))
                    Csigma_var(1, i) = 0.0;
            }

            Csigma.block(2 * var, (k + 1) * var, 2,(k + 1)) = Csigma_var;
            Cq.block(2 * var, (k + 1) * var, 2, (k + 1)) = Cq_var;

            G.block(2 * var, (k + 1) * var, 2, (k + 1)) = Gvar;
        }

        //[ C 0 G 0 ] (4th index is aux vars)
        CG_cellwise.emplace_back(2 * nVars, localDOF);
        CG_cellwise[i].setZero();
      
        CG_cellwise[i].block(0, 2 * nVars * (k + 1), 2 * nVars, nVars * (k + 1)) = G; // this is the U block
        CG_cellwise[i].block(0, 0, 2 * nVars, nVars * (k + 1)) = Csigma; // This is the sigma block
        CG_cellwise[i].block(0, nVars * (k + 1), 2 * nVars, nVars * (k + 1)) = Cq; // This is the q block

        G_cellwise.emplace_back(G);
        Csigma_cellwise.emplace_back(Csigma);
        Cq_cellwise.emplace_back(Cq);

        // H, -tau on each face's lambda plus a Mixed end's `a`, is written by
        // the tau passes.
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(2 * nVars, 2 * nVars);
        H_cellwise.emplace_back(H);
        H_jac_cellwise.emplace_back(H);

        // L is the Neumann counterpart of RF_cellwise above, and equally time
        // dependent: updateBoundaryConditions fills it. It was zeroed before the
        // loop and stays zero until then.

        Eigen::MatrixXd X(nVars * (k + 1), nVars * (k + 1));
        X.setZero();
        // Left zero on the discretisation estimate's enriched solver: it only
        // ever assembles at alpha = 0, where X does not appear, and building it
        // would call aFn at points no evaluation plan announces.
        for (Index var = 0; var < nVars && massFromHook; var++)
        {
            Eigen::MatrixXd Xvar(k + 1, k + 1);
            y.getBasis().MassMatrix(I, Xvar, [this, var](double x)
                    { return problem->aFn(var, x); });
            X.block(var * (k + 1), var * (k + 1), k + 1, k + 1) = Xvar;
        }
        XMats.emplace_back(X);
    
        // The solver for this cell's MX block, pre-sized so that the compute() in
        // updateMatricesForJacSolve does not have to reallocate. This is the only
        // place MXSolvers is sized: the constructor used to size it to nCells as
        // well, so it ended up 2 * nCells long with the *default-constructed*
        // entries at the front -- which are the ones every index reaches, making
        // the pre-sizing here dead and the compute() reallocate after all.
        Eigen::Index nDof = nVars * SQU_DOF + nAux * AUX_DOF;
        MXSolvers.emplace_back( nDof, nDof );

        // This cell's block of A1. Sized and zeroed here and filled by
        // assembleFieldCoupling, which is the pattern RF_cellwise follows and
        // for the same reason: what goes in it depends on the state and the
        // time, so initialiseMatrices has no business computing it. Empty when
        // no field model is attached -- nField is zero, so the block has no
        // columns and scatterA1Column is never called.
        A1_cellwise.emplace_back(Matrix::Zero(nDof, nField));
    }
    // Every tau term, at the configured constant. A Diffusive scaling replaces
    // these with state-dependent values before any residual or Jacobian reads
    // them; faceTau at a Constant scaling is exactly this matrix.
    tauRes = Matrix::Constant(nVars, 2 * nCells, tauc);
    tauJac = tauRes;
    applyResidualTau(tauRes);
    applyJacobianTau(tauJac);

    for (unsigned int i = 0; i < nCells; i++)
        for (Index var = 0; var < nVars; var++)
            HGlobalMat.block(var * (nCells + 1) + i, var * (nCells + 1) + i, 2, 2) +=
                H_cellwise[i].block(2 * var, 2 * var, 2, 2);

    // Factorise the global H matrix
    H_global.compute(HGlobalMat);
    H_global_mat = HGlobalMat;

    // Just zero v & w
    for (Index i = 0; i < nScalars; ++i)
    {
        N_VConst(0.0, v[i]);
        N_VConst(0.0, w[i]);
    }

    // and zeros for N_global
    N_global = Matrix::Zero(nScalars, nScalars);

    initialised = true;
}

// Every per-cell container initialiseMatrices() appends to, so that calling it a
// second time rebuilds rather than grows. That has to be *all* of them: the list
// used to omit D_cellwise, CEBlocks and MXSolvers, so a second initialiseMatrices
// left those three holding 2 * nCells entries with the stale ones at the front --
// which is where every index into them lands. Only PrintDebugInfo() calls it
// unguarded today, so nothing had reached it, but the coupling is invisible from
// the append site. If you add a cellwise vector, add it here.
void SystemSolver::clearCellwiseVecs()
{
    XMats.clear();
    MBlocks.clear();
    CG_cellwise.clear();
    RF_cellwise.clear();
    A_cellwise.clear();
    B_cellwise.clear();
    D_cellwise.clear();
    E_cellwise.clear();
    C_cellwise.clear();
    G_cellwise.clear();
    H_cellwise.clear();
    H_jac_cellwise.clear();
    Csigma_cellwise.clear();
    Cq_cellwise.clear();
    CEBlocks.clear();
    MXSolvers.clear();
    A1_cellwise.clear();
    A1_trace = {Matrix(), Matrix()};
}

// The tau terms of one cell, in the full-width cell matrices: D (u, u), E (u,
// lambda), G (trace row, u) and H (trace row, lambda). `tau` is (nVars x
// 2 nCells), column 2i the lower face of cell i and 2i + 1 its upper face. The
// arithmetic is written exactly as initialiseMatrices wrote it before these were
// split out, so a Constant scaling assembles the same bits it always did.
void SystemSolver::assembleTauBlocks(Index i, Matrix const &tau, Matrix &D, Matrix &E,
                                     Matrix &G, Matrix &H) const
{
    Interval const &I(grid[i]);
    D.setZero(nVars * (k + 1), nVars * (k + 1));
    E.setZero(nVars * (k + 1), 2 * nVars);
    G.setZero(2 * nVars, nVars * (k + 1));
    H.setZero(2 * nVars, 2 * nVars);

    const bool lowerEnd = I.x_l == grid.lowerBoundary();
    const bool upperEnd = I.x_u == grid.upperBoundary();

    for (Index var = 0; var < nVars; var++)
    {
        const double tl = tau(var, 2 * i);
        const double tu = tau(var, 2 * i + 1);
        const bool lowerDirichlet = lowerEnd && problem->isLowerBoundaryDirichlet(var);
        const bool upperDirichlet = upperEnd && problem->isUpperBoundaryDirichlet(var);

        for (Eigen::Index ii = 0; ii < k + 1; ii++)
        {
            for (Eigen::Index jj = 0; jj < k + 1; jj++)
                D(var * (k + 1) + ii, var * (k + 1) + jj) =
                    tl * y.getBasis().Evaluate(I, jj, I.x_l) * y.getBasis().Evaluate(I, ii, I.x_l) +
                    tu * y.getBasis().Evaluate(I, jj, I.x_u) * y.getBasis().Evaluate(I, ii, I.x_u);

            // E_ij = < phi_i, (- tau ) lambda >, absent where lambda is the
            // Dirichlet datum: that term is tau g_D in RF_cellwise instead.
            E(var * (k + 1) + ii, 2 * var) =
                lowerDirichlet ? 0.0 : y.getBasis().Evaluate(I, ii, I.x_l) * (-tl);
            E(var * (k + 1) + ii, 2 * var + 1) =
                upperDirichlet ? 0.0 : y.getBasis().Evaluate(I, ii, I.x_u) * (-tu);

            G(2 * var, var * (k + 1) + ii) =
                lowerDirichlet ? 0.0 : tl * y.getBasis().Evaluate(I, ii, I.x_l);
            G(2 * var + 1, var * (k + 1) + ii) =
                upperDirichlet ? 0.0 : tu * y.getBasis().Evaluate(I, ii, I.x_u);
        }

        // A Mixed end's `a` coefficient lives here, on the lambda column,
        // rather than in G on the interior u. That is the form the HDG
        // literature uses -- the condition relates the *numerical flux* to
        // the *trace unknown*, not to the interior trace (Cui & Zhang,
        // refs/HDG-Helmholtz-Robin.pdf eq. 2.3 and its impedance condition)
        // -- and it is what keeps the row solvable for lambda when b = d = 0
        // is the only thing left. It carries the outward normal, so that
        // dividing the row through by n leaves a plain `a u` for the case
        // author: -a below, +a above.
        H(2 * var, 2 * var) = -tl;
        H(2 * var + 1, 2 * var + 1) = -tu;
        if (lowerDirichlet)
            H(2 * var, 2 * var) = 0.0;
        else if (lowerEnd)
            H(2 * var, 2 * var) = -tl - effectiveLowerBoundary(var).a;

        if (upperDirichlet)
            H(2 * var + 1, 2 * var + 1) = 0.0;
        else if (upperEnd)
            H(2 * var + 1, 2 * var + 1) = -tu + effectiveUpperBoundary(var).a;
    }
}

void SystemSolver::applyResidualTau(Matrix const &tau)
{
    tauRes = tau;
    Matrix D, E, G, H;
    for (Index i = 0; i < nCells; i++)
    {
        assembleTauBlocks(i, tau, D, E, G, H);
        D_cellwise[i] = D;
        E_cellwise[i] = E;
        G_cellwise[i] = G;
        H_cellwise[i] = H;
    }
}

void SystemSolver::applyJacobianTau(Matrix const &tau, TauJacobian const *dTau)
{
    tauJac = tau;
    const Index blk = nVars * (k + 1);
    const Index sigCol = 0, qCol = blk, uCol = 2 * blk, auxCol = 3 * blk, uRow = 2 * blk;
    Matrix D, E, G, H;
    for (Index i = 0; i < nCells; i++)
    {
        assembleTauBlocks(i, tau, D, E, G, H);
        MBlocks[i].block(uRow, uCol, blk, blk) = D;
        CEBlocks[i].block(uRow, 0, blk, 2 * nVars) = E;
        CG_cellwise[i].block(0, uCol, 2 * nVars, blk) = G;
        H_jac_cellwise[i] = H;

        // The blocks d tau / dy adds to, put back to what initialiseMatrices
        // made them, so that terms from a previous build do not accumulate.
        // Copies of exactly those values, so this costs a Constant run nothing.
        MBlocks[i].block(uRow, sigCol, blk, blk) = B_cellwise[i];
        MBlocks[i].block(uRow, qCol, blk, blk).setZero();
        CG_cellwise[i].block(0, sigCol, 2 * nVars, blk) = Csigma_cellwise[i];
        CG_cellwise[i].block(0, qCol, 2 * nVars, blk) = Cq_cellwise[i];
        if (nAux > 0)
        {
            MBlocks[i].block(uRow, auxCol, blk, nAux * (k + 1)).setZero();
            CG_cellwise[i].block(0, auxCol, 2 * nVars, nAux * (k + 1)).setZero();
        }

        if (dTau == nullptr)
            continue;

        Interval const &I(grid[i]);
        for (Index side = 0; side < 2; side++)
        {
            const Index p = 2 * i + side;
            const Position x = side == 0 ? I.x_l : I.x_u;
            Vector phi(k + 1);
            for (Index j = 0; j < k + 1; j++)
                phi(j) = y.getBasis().Evaluate(I, j, x);

            for (Index v = 0; v < nVars; v++)
            {
                const double jump = dTau->jump(v, p);
                if (jump == 0.0)
                    continue;
                // The trace row of a Dirichlet end is not solved; see
                // imposeDirichletTraceRows.
                const bool traceRow =
                    !((side == 0 && I.x_l == grid.lowerBoundary() && problem->isLowerBoundaryDirichlet(v)) ||
                      (side == 1 && I.x_u == grid.upperBoundary() && problem->isUpperBoundaryDirichlet(v)));
                const Index uRowV = uRow + v * (k + 1);
                const Index traceV = 2 * v + side;

                // Nodal kappa: tau on this face is a function of this cell's
                // coefficients alone, and dTauCell already holds its derivative
                // in MBlocks' column layout. The jump's own phi is the u row's
                // test function at the face, as for D.
                if (!dTau->dTauCell.empty())
                {
                    const Eigen::Matrix<double, 1, Eigen::Dynamic> g = jump * dTau->dTauCell[p].row(v);
                    MBlocks[i].middleRows(uRowV, k + 1) += phi * g;
                    if (traceRow)
                        CG_cellwise[i].row(traceV) += g;
                    continue;
                }

                // Component c: u of variable w, through lambda_w on this face.
                for (Index w = 0; w < nVars; w++)
                {
                    const double T = jump * dTau->dTau[w](v, p);
                    if (T == 0.0)
                        continue;
                    CEBlocks[i].block(uRowV, 2 * w + side, k + 1, 1) += T * phi;
                    if (traceRow)
                        H_jac_cellwise[i](traceV, 2 * w + side) += T;
                }

                // q, sigma and aux of this cell, through their face values.
                auto cellComponent = [&](Index c, Index col)
                {
                    const double T = jump * dTau->dTau[c](v, p);
                    if (T == 0.0)
                        return;
                    MBlocks[i].block(uRowV, col, k + 1, k + 1) += T * phi * phi.transpose();
                    if (traceRow)
                        CG_cellwise[i].block(traceV, col, 1, k + 1) += T * phi.transpose();
                };
                for (Index w = 0; w < nVars; w++)
                {
                    cellComponent(nVars + w, qCol + w * (k + 1));
                    cellComponent(2 * nVars + w, sigCol + w * (k + 1));
                }
                for (Index a = 0; a < nAux; a++)
                    cellComponent(3 * nVars + a, auxCol + a * (k + 1));
            }
        }
    }
}

SystemSolver::FaceStates SystemSolver::faceStates(DGSoln const &Y, Time tEval)
{
    // The state on each face as cell i sees it: u from the trace, which is
    // single valued (or the Dirichlet datum, where the trace row is not
    // solved), and q, sigma and the aux variables from the cell's own
    // polynomials. GlobalState's k is a per-cell point count minus one, so
    // k = 1 gives the two faces of every cell.
    FaceStates out{GlobalState(nCells, 1, nVars, nScalars, nAux), std::vector<Position>(2 * nCells)};
    // A Dirichlet face's u is its datum, which may read the geometry there, and
    // this runs *before* the residual's updateBoundaryConditions -- tau is
    // wanted at the trial state before the data are assembled from it. So the
    // geometry is filled here rather than taken from the last assembly, which
    // would be the previous residual's state.
    fillBoundaryGeometry(Y, tEval);
    Vector phiF(k + 1);
    for (Index i = 0; i < nCells; i++)
    {
        Interval const &I(grid[i]);
        for (Index side = 0; side < 2; side++)
        {
            const Position x = side == 0 ? I.x_l : I.x_u;
            const Index p = 2 * i + side;
            out.points[p] = x;
            for (Index j = 0; j < k + 1; j++)
                phiF(j) = y.getBasis().Evaluate(I, j, x);

            State st(nVars, nScalars, nAux);
            for (Index v = 0; v < nVars; v++)
            {
                const bool dirichlet =
                    (side == 0 && I.x_l == grid.lowerBoundary() && problem->isLowerBoundaryDirichlet(v)) ||
                    (side == 1 && I.x_u == grid.upperBoundary() && problem->isUpperBoundaryDirichlet(v));
                if (dirichlet)
                    st.u(v) = boundaryDatum(v, side == 0 ? BoundarySide::Lower : BoundarySide::Upper, tEval);
                else
                    st.u(v) = Y.lambda(v)[i + side];
                st.q(v) = phiF.dot(Y.q(v).getCoeff(i).second);
                st.sigma(v) = phiF.dot(Y.sigma(v).getCoeff(i).second);
            }
            for (Index a = 0; a < nAux; a++)
                st.phi(a) = phiF.dot(Y.Aux(a).getCoeff(i).second);
            for (Index sc = 0; sc < nScalars; sc++)
                st.scalar(sc) = Y.Scalar(sc);
            out.states.setWithState(p, st);
        }
    }
    evaluateGeometry(Y, out.points, out.states, tEval);
    return out;
}

Matrix SystemSolver::faceKappaOverH(FaceStates const &faces, Time tEval)
{
    // One batched call for all 2 nCells faces. It computes the source and aux
    // derivatives too, which are not wanted -- the price of reusing the one
    // derivative interface every case, C++ or Python, already implements.
    GlobalDerivativeArray dSigma_vals(nVars), dSource_vals(nVars), dAux_vals(nAux);
    for (Index v = 0; v < nVars; v++)
    {
        dSigma_vals.add(nCells, 1, nVars, nScalars, nAux);
        dSource_vals.add(nCells, 1, nVars, nScalars, nAux);
    }
    for (Index a = 0; a < nAux; a++)
        dAux_vals.add(nCells, 1, nVars, nScalars, nAux);
    problem->ComputePhysicsDerivatives({dSigma_vals, dSource_vals, dAux_vals}, faces.states,
                                       faces.points, tEval);

    Matrix kh(nVars, 2 * nCells);
    for (Index v = 0; v < nVars; v++)
        for (Index p = 0; p < 2 * nCells; p++)
        {
            Interval const &I(grid[p / 2]);
            kh(v, p) = std::abs(dSigma_vals[v].Derivative()(v, p)) / (I.x_u - I.x_l);
        }

    applyFluxBoundaryKappa(kh);
    return kh;
}

void SystemSolver::applyFluxBoundaryKappa(Matrix &kh, Matrix *dkh, Index perCell) const
{
    // A boundary face carrying a flux condition takes the larger of its own
    // kappa and its cell's other face. There tau has no Dirichlet mismatch to
    // weigh against the flux -- it is only what ties the trace to the cell --
    // and kappa at that face can vanish for reasons that are no layer at all: a
    // flux carrying a factor of x vanishes on the axis however diffusive the
    // cell is. Measured on a wall-layer case graded towards x = 1, where the
    // axis cell is the coarsest: the axis face's own kappa left that cell at
    // 3.4x a constant tau's error, and this halves the excess.
    //
    // Both faces of a cell read the same nodes, so under nodal kappa the face
    // that wins carries its derivative across with it.
    const Index last = 2 * nCells - 1;
    auto take = [&](Index v, Index to, Index from)
    {
        if (!(kh(v, to) < kh(v, from)))
            return;
        kh(v, to) = kh(v, from);
        if (dkh != nullptr)
            dkh->block(v, to * perCell, 1, perCell) = dkh->block(v, from * perCell, 1, perCell);
    };
    for (Index v = 0; v < nVars; v++)
    {
        if (!problem->isLowerBoundaryDirichlet(v))
            take(v, 0, 1);
        if (!problem->isUpperBoundaryDirichlet(v))
            take(v, last, last - 1);
    }
}

namespace
{
// d sigma_hat / d (everything) at `states`, through the one batched derivative
// entry point every case implements. The source and aux derivatives come with
// it and are not wanted.
GlobalDerivativeArray sigmaDerivativesAt(TransportSystem *problem, GlobalState const &states,
                                     std::vector<Position> const &points, Index nCells,
                                     Index nVars, Index nScalars, Index nAux, Time tEval)
{
    // GlobalState's second argument is a per-cell point count minus one.
    const Index perCellK = static_cast<Index>(points.size()) / nCells - 1;
    GlobalDerivativeArray dSigma_vals(nVars), dSource_vals(nVars), dAux_vals(nAux);
    for (Index v = 0; v < nVars; v++)
    {
        dSigma_vals.add(nCells, perCellK, nVars, nScalars, nAux);
        dSource_vals.add(nCells, perCellK, nVars, nScalars, nAux);
    }
    for (Index a = 0; a < nAux; a++)
        dAux_vals.add(nCells, perCellK, nVars, nScalars, nAux);
    problem->ComputePhysicsDerivatives({dSigma_vals, dSource_vals, dAux_vals}, states, points,
                                       tEval);
    return dSigma_vals;
}
} // namespace

Matrix SystemSolver::nodalKappaOverH(std::vector<Position> const &points,
                                     GlobalDerivativeArray &dSigma_vals, Matrix *dkh) const
{
    const Index perCell = static_cast<Index>(points.size()) / nCells;
    Matrix kh(nVars, 2 * nCells);
    if (dkh != nullptr)
        dkh->setZero(nVars, 2 * nCells * perCell);

    // The cell's interpolant through its nodes, at each face, in barycentric
    // form. The physics nodes are Chebyshev points of the first kind, strictly
    // inside the cell, so no face coincides with a node.
    Vector w(perCell), ell(perCell);
    for (Index i = 0; i < nCells; i++)
    {
        Interval const &I(grid[i]);
        const double h = I.x_u - I.x_l;
        const Position *x = &points[i * perCell];
        for (Index j = 0; j < perCell; j++)
        {
            w(j) = 1.0;
            for (Index m = 0; m < perCell; m++)
                if (m != j)
                    w(j) /= (x[j] - x[m]);
        }

        for (Index side = 0; side < 2; side++)
        {
            const Index p = 2 * i + side;
            const Position xf = side == 0 ? I.x_l : I.x_u;
            for (Index j = 0; j < perCell; j++)
                ell(j) = w(j) / (xf - x[j]);
            ell /= ell.sum();

            for (Index v = 0; v < nVars; v++)
            {
                // Diffusion has d sigma_hat / d q > 0, and tau has to stay
                // positive. The linear extrapolation is used where it stays
                // positive; where it does not and every node is positive, log
                // kappa is extrapolated instead, which cannot reach zero; where
                // some node is not positive, the face gets 0 and the floor in
                // tauFromKappa keeps its tau positive. Measured on a wall layer
                // and on Shestakov's degenerate flux, the log branch takes 2-9%
                // of faces and the last none.
                double lowest = std::numeric_limits<double>::infinity();
                double linear = 0.0, logarithmic = 0.0;
                for (Index j = 0; j < perCell; j++)
                {
                    const double d = dSigma_vals[v].Derivative()(v, i * perCell + j);
                    lowest = std::min(lowest, d);
                    linear += ell(j) * d;
                    if (d > 0.0)
                        logarithmic += ell(j) * std::log(d);
                }

                double kappa = 0.0;
                if (linear > 0.0)
                {
                    kappa = linear;
                    if (dkh != nullptr)
                        dkh->block(v, p * perCell, 1, perCell) = ell.transpose() / h;
                }
                else if (lowest > 0.0)
                {
                    kappa = std::exp(logarithmic);
                    if (dkh != nullptr)
                        for (Index j = 0; j < perCell; j++)
                            (*dkh)(v, p * perCell + j) =
                                kappa * ell(j) / dSigma_vals[v].Derivative()(v, i * perCell + j) / h;
                }
                kh(v, p) = kappa / h;
            }
        }
    }
    applyFluxBoundaryKappa(kh, dkh, perCell);
    return kh;
}

Matrix SystemSolver::nodalKappaOverHAt(DGSoln const &Y, Time tEval)
{
    const PhysicsNodes nodes = physicsNodesAt(Y, tEval);
    GlobalDerivativeArray dSigma_vals =
        sigmaDerivativesAt(problem, nodes.states, nodes.points, nCells, nVars, nScalars, nAux, tEval);
    return nodalKappaOverH(nodes.points, dSigma_vals);
}

Matrix SystemSolver::tauFromKappa(Matrix const &kh) const
{
    Matrix tau = Matrix::Constant(nVars, 2 * nCells, tauc);
    for (Index v = 0; v < nVars; v++)
    {
        const double scale = kh.row(v).maxCoeff();
        // No diffusion anywhere in this variable at this state: there is no
        // kappa / h to scale by, so it keeps the constant.
        if (!(scale > 0.0))
            continue;
        tau.row(v) = tauc * (kh.row(v).array() + tauFloorFraction * scale).matrix();
    }
    return tau;
}

Matrix SystemSolver::faceTau(DGSoln const &Y, Time tEval)
{
    if (tauScaling == TauScaling::Constant)
        return Matrix::Constant(nVars, 2 * nCells, tauc);
    if (tauKappa == TauKappa::Nodal)
        return tauFromKappa(nodalKappaOverHAt(Y, tEval));
    return tauFromKappa(faceKappaOverH(faceStates(Y, tEval), tEval));
}

Matrix SystemSolver::faceJumps(DGSoln const &Y, Time tEval)
{
    // As in faceStates: a Dirichlet face's trace is the datum, which may read
    // the geometry there, so this fills rather than trusting an ordering.
    fillBoundaryGeometry(Y, tEval);
    Matrix jump(nVars, 2 * nCells);
    for (Index i = 0; i < nCells; i++)
    {
        Interval const &I(grid[i]);
        for (Index side = 0; side < 2; side++)
        {
            const Index p = 2 * i + side;
            const Position x = side == 0 ? I.x_l : I.x_u;
            for (Index v = 0; v < nVars; v++)
            {
                double uFace = 0.0;
                auto const &coeffs = Y.u(v).getCoeff(i).second;
                for (Index j = 0; j < k + 1; j++)
                    uFace += coeffs(j) * y.getBasis().Evaluate(I, j, x);
                const bool dirichlet =
                    (side == 0 && I.x_l == grid.lowerBoundary() && problem->isLowerBoundaryDirichlet(v)) ||
                    (side == 1 && I.x_u == grid.upperBoundary() && problem->isUpperBoundaryDirichlet(v));
                const double trace =
                    !dirichlet ? Y.lambda(v)[i + side]
                               : boundaryDatum(v, side == 0 ? BoundarySide::Lower : BoundarySide::Upper,
                                               tEval);
                jump(v, p) = uFace - trace;
            }
        }
    }
    return jump;
}

SystemSolver::TauJacobian SystemSolver::faceTauJacobian(DGSoln const &Y, FaceStates const &faces,
                                                        Matrix const &kh, Time tEval)
{
    TauJacobian out;
    out.jump = faceJumps(Y, tEval);

    // A variable that fell back to the constant (no diffusion anywhere) has a
    // tau that does not move.
    std::vector<bool> scaled(nVars);
    for (Index v = 0; v < nVars; v++)
        scaled[v] = kh.row(v).maxCoeff() > 0.0;

    // d kh / d s_c by a forward difference in each component c of the face
    // state, all 2 nCells faces at once: kh at face p depends only on s_p, so
    // perturbing every face in the same component is one batched call and not
    // 2 nCells of them. The floor's dependence on the grid maximum is dropped.
    const Index nComponents = 3 * nVars + nAux;
    out.dTau.assign(nComponents, Matrix::Zero(nVars, 2 * nCells));
    for (Index c = 0; c < nComponents; c++)
    {
        FaceStates perturbed = faces;
        Matrix *field;
        Index row;
        if (c < nVars)
            field = &perturbed.states.Variable(), row = c;
        else if (c < 2 * nVars)
            field = &perturbed.states.Derivative(), row = c - nVars;
        else if (c < 3 * nVars)
            field = &perturbed.states.Flux(), row = c - 2 * nVars;
        else
            field = &perturbed.states.Aux(), row = c - 3 * nVars;

        Vector delta(2 * nCells);
        for (Index p = 0; p < 2 * nCells; p++)
        {
            delta(p) = 1e-7 * (1.0 + std::abs((*field)(row, p)));
            (*field)(row, p) += delta(p);
        }
        const Matrix khPerturbed = faceKappaOverH(perturbed, tEval);

        for (Index v = 0; v < nVars; v++)
        {
            if (!scaled[v])
                continue;
            for (Index p = 0; p < 2 * nCells; p++)
                out.dTau[c](v, p) = tauc * (khPerturbed(v, p) - kh(v, p)) / delta(p);
        }

        // u of variable w at a Dirichlet end is the datum, not lambda: there is
        // no unknown for it to be a derivative with respect to.
        if (c < nVars)
        {
            if (problem->isLowerBoundaryDirichlet(c))
                out.dTau[c].col(0).setZero();
            if (problem->isUpperBoundaryDirichlet(c))
                out.dTau[c].col(2 * nCells - 1).setZero();
        }
    }

    // A flux-condition boundary face can take its kappa from the other face of
    // its cell (faceKappaOverH), so its tau depends on that face's state too --
    // which perturbing every face at once attributes to the wrong face. Dropped
    // there rather than assembled against the wrong columns; it is two faces.
    for (Index v = 0; v < nVars; v++)
    {
        for (Index c = 0; c < nComponents; c++)
        {
            if (!problem->isLowerBoundaryDirichlet(v))
                out.dTau[c](v, 0) = 0.0;
            if (!problem->isUpperBoundaryDirichlet(v))
                out.dTau[c](v, 2 * nCells - 1) = 0.0;
        }
    }
    return out;
}

SystemSolver::TauJacobian SystemSolver::nodalTauJacobian(DGSoln const &Y, PhysicsNodes const &nodes,
                                                         GlobalDerivativeArray &dSigma_vals, Matrix &kh,
                                                         Time tEval)
{
    const Index perCell = static_cast<Index>(nodes.points.size()) / nCells;
    const Index nPoints = nCells * perCell;
    Matrix dkh;
    kh = nodalKappaOverH(nodes.points, dSigma_vals, &dkh);

    TauJacobian out;
    out.jump = faceJumps(Y, tEval);

    // A variable that fell back to the constant (no diffusion anywhere) has a
    // tau that does not move.
    std::vector<bool> scaled(nVars);
    for (Index v = 0; v < nVars; v++)
        scaled[v] = kh.row(v).maxCoeff() > 0.0;

    // d (d sigma_hat_v / d q_v) / d s_c at every node, by a forward difference
    // in each component c of the nodal state -- u, q and sigma of each variable,
    // then each aux -- with every node perturbed at once: the value at a node
    // depends only on that node's state, so one batched call per component
    // covers them all. The scalars and the field unknowns are left out, as is
    // the floor's dependence on the grid maximum.
    const Index nComponents = 3 * nVars + nAux;
    std::vector<Matrix> dd(nComponents, Matrix::Zero(nVars, nPoints));
    for (Index c = 0; c < nComponents; c++)
    {
        GlobalState perturbed = nodes.states;
        Matrix *field;
        Index row;
        if (c < nVars)
            field = &perturbed.Variable(), row = c;
        else if (c < 2 * nVars)
            field = &perturbed.Derivative(), row = c - nVars;
        else if (c < 3 * nVars)
            field = &perturbed.Flux(), row = c - 2 * nVars;
        else
            field = &perturbed.Aux(), row = c - 3 * nVars;

        Vector delta(nPoints);
        for (Index m = 0; m < nPoints; m++)
        {
            delta(m) = 1e-7 * (1.0 + std::abs((*field)(row, m)));
            (*field)(row, m) += delta(m);
        }
        GlobalDerivativeArray dPerturbed = sigmaDerivativesAt(problem, perturbed, nodes.points, nCells,
                                                          nVars, nScalars, nAux, tEval);
        for (Index v = 0; v < nVars; v++)
            for (Index m = 0; m < nPoints; m++)
                dd[c](v, m) = (dPerturbed[v].Derivative()(v, m) - dSigma_vals[v].Derivative()(v, m)) /
                              delta(m);
    }

    // Chained onto the cell's coefficients, in MBlocks' column layout. A nodal
    // value is the coefficient itself on the basis nodes; on the star nodes q,
    // sigma and aux are V times theirs, and u* is B12 u + B11 q.
    const Index blk = nVars * (k + 1);
    const Index sigCol = 0, qCol = blk, uCol = 2 * blk, auxCol = 3 * blk;
    const Index localCols = 3 * blk + nAux * (k + 1);
    out.dTauCell.assign(2 * nCells, Matrix::Zero(nVars, localCols));
    for (Index i = 0; i < nCells; i++)
    {
        for (Index side = 0; side < 2; side++)
        {
            const Index p = 2 * i + side;
            Matrix &g = out.dTauCell[p];
            for (Index v = 0; v < nVars; v++)
            {
                if (!scaled[v])
                    continue;
                for (Index m = 0; m < perCell; m++)
                {
                    const double dTau_dd = tauc * dkh(v, p * perCell + m);
                    if (dTau_dd == 0.0)
                        continue;
                    const Index node = i * perCell + m;
                    // T_c = d tau / d s_c at this node; then d s_c / d coefficients.
                    auto chain = [&](Index c, Index col, bool isU)
                    {
                        const double T = dTau_dd * dd[c](v, node);
                        if (T == 0.0)
                            return;
                        if (!superconvergent)
                        {
                            g(v, col + m) += T;
                            return;
                        }
                        Postprocessor const &pp = *postprocessor;
                        if (isU)
                        {
                            g.block(v, col, 1, k + 1) += T * pp.B12(i).row(m);
                            g.block(v, col - blk, 1, k + 1) += T * pp.B11(i).row(m);
                        }
                        else
                            g.block(v, col, 1, k + 1) += T * pp.V(i).row(m);
                    };
                    for (Index w = 0; w < nVars; w++)
                    {
                        chain(w, uCol + w * (k + 1), true); // u* reaches q at uCol - blk = qCol
                        chain(nVars + w, qCol + w * (k + 1), false);
                        chain(2 * nVars + w, sigCol + w * (k + 1), false);
                    }
                    for (Index a = 0; a < nAux; a++)
                        chain(3 * nVars + a, auxCol + a * (k + 1), false);
                }
            }
        }
    }
    return out;
}

void SystemSolver::freezeTauAt(DGSoln const &Y, Time tEval)
{
    // Under nodal kappa a held tau takes kappa from the last Jacobian build,
    // which has already evaluated the derivatives at the physics nodes. Before
    // a run's first build there is none, and it is evaluated at Y once.
    Matrix tau;
    if (tauEvaluatesNodes())
    {
        if (!haveJacobianKappa)
        {
            jacobianKappaOverH = nodalKappaOverHAt(Y, tEval);
            haveJacobianKappa = true;
        }
        tau = tauFromKappa(jacobianKappaOverH);
    }
    else
        tau = faceTau(Y, tEval);
    applyResidualTau(tau);
    applyJacobianTau(tau);
}

// Memory Layout for a sundials Y is, if i indexes the components of u / q / sigma
// Y = [ sigma[ cell0, i=0 ], ..., sigma[ cell0, i= nVars - 1], q[ cell0, i = 0 ], ..., q[ cell0, i = nVars-1 ], u[ cell0, i = 0 ], .. u[ cell0, i = nVars - 1], sigma[ cell1, i=0 ], .... , u[ cellN-1, i = nVars - 1 ], Lambda[ cell0, i=0 ],.. ]
//
// This API is now in DGSoln

void SystemSolver::updateBoundaryConditions(DGSoln const &Y, double t) { assembleBoundaryData(Y, t, false); }

// See the declaration: y is the right state only where y *is* the state.
void SystemSolver::updateBoundaryConditions(double t) { assembleBoundaryData(y, t, false); }

// The geometry a boundary datum reads, at the two faces, from the state it is
// to be right at.
//
// The equilibrium comes from equilibriumAt, the *solve* path's cache, and not
// from outputEquilibriumAt as geometryAt does: this runs inside a residual and
// inside a Jacobian build, where the transport input has already been solved
// for, so it is a cache hit. Asking the output path here would solve the
// equilibrium a second time at every residual evaluation.
void SystemSolver::fillBoundaryGeometry(DGSoln const &Y, Time t)
{
    if (!problem->boundaryReadsGeometry() || (!fieldModel && !equilibriumModel))
    {
        // Not merely zeroed: *empty*, so the hook is handed a view it can tell
        // apart from a geometry that happens to be zero.
        if (boundaryGeometry.rows() != 0)
            boundaryGeometry = Matrix::Zero(0, 2);
        return;
    }

    const std::vector<Position> faces = {grid.lowerBoundary(), grid.upperBoundary()};
    boundaryGeometry = Matrix::Zero(nGeom, 2);
    if (equilibriumModel)
    {
        equilibriumModel->Geometry(boundaryGeometry, equilibriumAt(Y, t), faces);
        return;
    }
    const Vector psi = Y.getField();
    Vector col(nGeom);
    for (Eigen::Index j = 0; j < 2; ++j)
    {
        col.setZero();
        fieldModel->Geometry(col, psi, faces[static_cast<size_t>(j)], t);
        boundaryGeometry.col(j) = col;
    }
}

// RF_cellwise and L_global are linear in the boundary data, so with
// timeDerivative they are assembled from its d/dt instead: what the residual's
// boundary terms contribute to dF/dt at fixed state.
void SystemSolver::assembleBoundaryData(DGSoln const &Y, double t, bool timeDerivative)
{
    // Before any datum is asked for: the hook is handed this.
    fillBoundaryGeometry(Y, t);

    // Each variable's boundary value once, not once per basis function and
    // term below: for a Python case every one is a call into the interpreter,
    // 2(k + 1) of them per Dirichlet variable and end on every residual.
    // Every variable reaches one of the two branches at each end, so this asks
    // for exactly the values the loops read.
    // A general end's rows are assembled from the state (addBoundaryRows), so
    // nothing here asks for their data: a row the hook supplies has none.
    Vector gLower = Vector::Zero(nVars), gUpper = Vector::Zero(nVars);
    for (Index var = 0; var < nVars; var++)
    {
        if (!problem->isLowerBoundaryGeneral(var))
            gLower(var) = boundaryDatum(var, BoundarySide::Lower, t, timeDerivative);
        if (!problem->isUpperBoundaryGeneral(var))
            gUpper(var) = boundaryDatum(var, BoundarySide::Upper, t, timeDerivative);
    }
    auto lower = [&](Index var) { return gLower(var); };
    auto upper = [&](Index var) { return gUpper(var); };

    L_global.setZero();
    for (unsigned int i = 0; i < nCells; i++)
    {
        Interval const &I(grid[i]);
        RF_cellwise[i].setZero();

        for (Index var = 0; var < nVars; var++)
        {
            if (I.x_l == grid.lowerBoundary() && problem->isLowerBoundaryDirichlet(var))
            {
                for (Eigen::Index j = 0; j < k + 1; j++)
                {
                    // < g_D , v . n > ~= g_D( x_0 ) * phi_j( x_0 ) * ( n_x = -1 )
                    RF_cellwise[i](j + var * (k + 1)) += -y.getBasis().Evaluate(I, j, I.x_l) * (-1) * lower(var);
                    // < ( tau ) g_D, w >
                    RF_cellwise[i](nVars * (k + 1) + j + var * (k + 1)) += y.getBasis().Evaluate(I, j, I.x_l) * tauRes(var, 2 * i) * lower(var);
                }
            }

            if (I.x_u == grid.upperBoundary() && problem->isUpperBoundaryDirichlet(var))
            {
                for (Eigen::Index j = 0; j < k + 1; j++)
                {
                    // < g_D , v . n > ~= g_D( x_1 ) * phi_j( x_1 ) * ( n_x = +1 )
                    RF_cellwise[i](j + var * (k + 1)) += -y.getBasis().Evaluate(I, j, I.x_u) * (+1) * upper(var);
                    RF_cellwise[i](nVars * (k + 1) + j + var * (k + 1)) += y.getBasis().Evaluate(I, j, I.x_u) * tauRes(var, 2 * i + 1) * upper(var);
                }
            }

            // Neumann and Mixed: the datum of `a u + b q + d sigma = c`.
            if (I.x_l == grid.lowerBoundary() && !problem->isLowerBoundaryDirichlet(var) &&
                !problem->isLowerBoundaryGeneral(var))
                L_global(var * (nCells + 1) + i) += -lower(var);
            if (I.x_u == grid.upperBoundary() && !problem->isUpperBoundaryDirichlet(var) &&
                !problem->isUpperBoundaryGeneral(var))
                L_global(var * (nCells + 1) + i + 1) += upper(var);
        }
    }
}

// See the declaration. The step rule is differencedGeometryResponse's: relative
// to the slot's size at the face, floored at its largest size over the two
// faces, so a slot that vanishes at one wall is still stepped on the scale it
// has at the other rather than by sqrt(eps) in units that mean nothing.
Matrix SystemSolver::boundaryDatumGeometryDerivative(BoundarySide side, Time t) const
{
    Matrix out = Matrix::Zero(nVars, nGeom);
    if (!problem->boundaryReadsGeometry() || nGeom == 0)
        return out;
    GeometryView g = boundaryGeometryAt(side);
    if (g.size() == 0)
        return out;

    if (problem->spec().geometryDerivatives == GeometryDerivatives::Differenced)
    {
        const double root = std::sqrt(std::numeric_limits<double>::epsilon());
        Vector base(nVars);
        for (Index var = 0; var < nVars; ++var)
            base(var) = problem->BoundaryValue(var, side, t, g);
        Vector shifted = g;
        for (Index slot = 0; slot < nGeom; ++slot)
        {
            const double floor = boundaryGeometry.row(slot).cwiseAbs().maxCoeff();
            const double scale = std::max(std::abs(g(slot)), floor);
            double h = root * (scale > 0.0 ? scale : 1.0);
            shifted(slot) = g(slot) + h;
            // The step actually taken, which rounding may have moved.
            h = shifted(slot) - g(slot);
            for (Index var = 0; var < nVars; ++var)
                out(var, slot) = (problem->BoundaryValue(var, side, t, shifted) - base(var)) / h;
            shifted(slot) = g(slot);
        }
        return out;
    }

    Vector row(nGeom);
    for (Index var = 0; var < nVars; ++var)
    {
        row.setZero();
        problem->dBoundaryValue_dGeometry(var, side, row, t, g);
        out.row(var) = row.transpose();
    }
    return out;
}

// See the declaration. The two terms assembleBoundaryData writes for a
// Dirichlet end are
//
//     RF_q(j) += -phi_j(x) n_x g_D        RF_u(j) += phi_j(x) tau g_D
//
// with n_x = -1 at the lower face and +1 at the upper, and the residual is
// (...) - RF in both blocks. So d(row)/d(g_D) is n_x phi_j in the q rows --
// -phi_j at the lower face, +phi_j at the upper -- and -phi_j tau in the u
// rows at either end.
Matrix SystemSolver::boundaryDatumRows(BoundarySide side, Time t) const
{
    Matrix rows = Matrix::Zero(localDOF, nGeom);
    if (!problem->boundaryReadsGeometry() || nGeom == 0)
        return rows;

    const Matrix dDatum = boundaryDatumGeometryDerivative(side, t);
    if (dDatum.isZero(0.0))
        return rows;

    const BoundaryFace f = boundaryFace(side);
    Interval const &I(grid[f.cell]);
    const Index qBlock = nVars * (k + 1);
    const Index uBlock = 2 * nVars * (k + 1);
    const Index tauFace = 2 * f.cell + (side == BoundarySide::Lower ? 0 : 1);

    for (Index var = 0; var < nVars; ++var)
    {
        if (!problem->isBoundaryDirichlet(side, var))
            continue;
        for (Index j = 0; j < k + 1; ++j)
        {
            const double phi = y.getBasis().Evaluate(I, j, f.x);
            rows.row(qBlock + var * (k + 1) + j) = f.normal * phi * dDatum.row(var);
            rows.row(uBlock + var * (k + 1) + j) = -phi * tauRes(var, tauFace) * dDatum.row(var);
        }
    }
    return rows;
}

// See the declaration. The one term assembleBoundaryData writes for a Neumann
// or Mixed end -- and boundaryRows for a linear general one -- is
//
//     L_global(var, face) += -c   at the lower face,   += +c   at the upper
//
// and the trace residual is (...) - L_global, so d(row)/dc is +1 below and -1
// above. boundaryFace's normal is -1 below and +1 above, so the pair is
// -normal, written once rather than as two branches that have to stay opposite.
Matrix SystemSolver::boundaryDatumTraceRows(BoundarySide side, Time t) const
{
    Matrix rows = Matrix::Zero(nVars, nGeom);
    if (!problem->boundaryReadsGeometry() || nGeom == 0)
        return rows;

    const Matrix dDatum = boundaryDatumGeometryDerivative(side, t);
    if (dDatum.isZero(0.0))
        return rows;

    const BoundaryFace f = boundaryFace(side);
    for (Index var = 0; var < nVars; ++var)
    {
        // A Dirichlet variable's datum reaches the cell rows, not this one;
        // boundaryDatumRows has it.
        if (problem->isBoundaryDirichlet(side, var))
            continue;
        auto const &bc = problem->boundaryCondition(side, var);
        // A general row the BoundaryRows hook supplies has no datum to
        // differentiate -- and cannot read the geometry either, because
        // boundaryFaceState builds its State with no geometry slots. A *linear*
        // general row does have one: boundaryRows takes it from the same
        // boundaryDatum a Mixed end's comes from, so it reads the geometry by
        // the same route and needs the same block.
        if (bc.isGeneral() && !bc.isLinearRow())
            continue;
        // The sign is boundaryRowDp's, for these same four kinds and derived
        // the same way -- a linear row's datum enters as -c, and the kind
        // supplies the rest:
        //
        //   Neumann, Mixed, FluxRow:  +1 at the lower face, -1 at the upper
        //   TraceRow:                 -1 at both
        rows.row(var) =
            (bc.kind == BoundaryKind::TraceRow ? -1.0 : -f.normal) * dDatum.row(var);
    }
    return rows;
}

// See the declaration. The three ways A1's trace blocks meet a full-length
// vector, written once because the forward scatter, the Gauss-Seidel sweep and
// every transposed solve each want one of them -- and because the trace offset
// is the sort of arithmetic CLAUDE.md has a rule about keeping in one place.
namespace
{
constexpr Index boundaryTraceFaces = 2;
}

void SystemSolver::addA1TraceTo(Vector const &dpsi, N_Vector out, double scale) const
{
    if (A1_trace[0].size() == 0)
        return;
    VectorWrapper w(N_VGetArrayPointer(out), N_VGetLength(out));
    const Index lambdaAt = static_cast<Index>(nCells) * static_cast<Index>(localDOF);
    for (Index e = 0; e < boundaryTraceFaces; ++e)
    {
        const Index face = e == 0 ? 0 : static_cast<Index>(nCells);
        const Vector contribution = A1_trace[e] * dpsi;
        for (Index var = 0; var < nVars; ++var)
            w(lambdaAt + var * (static_cast<Index>(nCells) + 1) + face) +=
                scale * contribution(var);
    }
}

void SystemSolver::scatterA1TraceColumn(Index m, N_Vector out) const
{
    if (A1_trace[0].size() == 0)
        return;
    VectorWrapper w(N_VGetArrayPointer(out), N_VGetLength(out));
    const Index lambdaAt = static_cast<Index>(nCells) * static_cast<Index>(localDOF);
    for (Index e = 0; e < boundaryTraceFaces; ++e)
    {
        const Index face = e == 0 ? 0 : static_cast<Index>(nCells);
        for (Index var = 0; var < nVars; ++var)
            w(lambdaAt + var * (static_cast<Index>(nCells) + 1) + face) = A1_trace[e](var, m);
    }
}

Vector SystemSolver::applyA1TraceTranspose(Vector const &lambda) const
{
    Vector out = Vector::Zero(nField);
    if (A1_trace_transpose[0].size() == 0)
        return out;
    for (Index e = 0; e < boundaryTraceFaces; ++e)
    {
        const Index face = e == 0 ? 0 : static_cast<Index>(nCells);
        Vector faceLambda(nVars);
        for (Index var = 0; var < nVars; ++var)
            faceLambda(var) = lambda(var * (static_cast<Index>(nCells) + 1) + face);
        out.noalias() += A1_trace_transpose[e] * faceLambda;
    }
    return out;
}

SystemSolver::BoundaryFace SystemSolver::boundaryFace(BoundarySide side) const
{
    if (side == BoundarySide::Lower)
        return {0, 0, 0, grid.lowerBoundary(), -1.0};
    return {static_cast<Index>(nCells) - 1, static_cast<Index>(nCells), 1, grid.upperBoundary(), +1.0};
}

State SystemSolver::boundaryFaceState(DGSoln const &Y, BoundarySide side, Time t) const
{
    const BoundaryFace f = boundaryFace(side);
    Interval const &I(grid[f.cell]);
    Vector phi(k + 1);
    for (Index j = 0; j < k + 1; j++)
        phi(j) = y.getBasis().Evaluate(I, j, f.x);

    State face(nVars, 0, nAux);
    for (Index v = 0; v < nVars; v++)
    {
        // A Dirichlet variable's trace is its datum, which the state need not
        // hold: a cold start's lambda is u_h's trace until ApplyDirichletBCs.
        // The geometry here is whatever the caller's own assembly left: every
        // caller -- residual()'s addBoundaryRows, explicitTimeDerivative's,
        // applyBoundaryRowJacobian from a Jacobian build -- runs after an
        // assembleBoundaryData at this same (Y, t). This one cannot fill for
        // itself: it is const, and at tiers 0 and 1 the fill may reach the
        // equilibrium.
        face.u(v) = problem->isBoundaryDirichlet(side, v) ? boundaryDatum(v, side, t)
                                                          : Y.lambda(v)[f.face];
        face.q(v) = phi.dot(Y.q(v).getCoeff(f.cell).second);
        face.sigma(v) = phi.dot(Y.sigma(v).getCoeff(f.cell).second);
    }
    for (Index a = 0; a < nAux; a++)
        face.phi(a) = phi.dot(Y.Aux(a).getCoeff(f.cell).second);
    return face;
}

Vector SystemSolver::boundaryRows(State const &face, BoundarySide side, Time t, bool timeDerivative) const
{
    Vector rows = Vector::Zero(nVars);
    if (problem->boundaryRowsFromHook(side))
    {
        if (timeDerivative)
            problem->dBoundaryRows_dt(side, face, t, rows);
        else
            problem->BoundaryRows(side, face, t, rows);
    }
    for (Index r = 0; r < nVars; r++)
    {
        auto const &bc = problem->boundaryCondition(side, r);
        if (!bc.isGeneral())
        {
            rows(r) = 0.0;
            continue;
        }
        if (!bc.isLinearRow())
            continue;
        const double c = boundaryDatum(r, side, t, timeDerivative);
        if (timeDerivative)
        {
            // The coefficients are constant: only the datum moves.
            rows(r) = -c;
            continue;
        }
        double row = -c;
        for (Index j = 0; j < nVars; j++)
        {
            row += bc.rowA[j] * face.u(j);
            if (bc.kind == BoundaryKind::FluxRow)
                row += bc.rowB[j] * face.q(j) + bc.rowD[j] * face.sigma(j);
        }
        rows(r) = row;
    }
    return rows;
}

BoundaryRowJacobian SystemSolver::boundaryRowJacobian(State const &face, BoundarySide side, Time t) const
{
    BoundaryRowJacobian J(nVars, nAux);
    if (problem->boundaryRowsFromHook(side))
        problem->dBoundaryRows(side, face, t, J);
    for (Index r = 0; r < nVars; r++)
    {
        auto const &bc = problem->boundaryCondition(side, r);
        if (bc.isGeneral() && !bc.isLinearRow())
            continue;
        J.lambda.row(r).setZero();
        J.q.row(r).setZero();
        J.sigma.row(r).setZero();
        J.aux.row(r).setZero();
        if (!bc.isGeneral())
            continue;
        for (Index j = 0; j < nVars; j++)
        {
            J.lambda(r, j) = bc.rowA[j];
            if (bc.kind == BoundaryKind::FluxRow)
            {
                J.q(r, j) = bc.rowB[j];
                J.sigma(r, j) = bc.rowD[j];
            }
        }
    }
    return J;
}

// The residual's share of a general end. The static product in
// assembleTransportResidual has already put tau (u - lambda) into each of the
// end's trace rows and nothing else, so a flux row adds n Phi and a trace row
// is overwritten with Psi. With timeDerivative, `res` holds the zero-state
// assembly explicitTimeDerivative makes, whose entries here are zero, and the
// rows' explicit time derivatives are added at Y.
void SystemSolver::addBoundaryRows(DGSoln const &Y, Time t, DGSoln &res, bool timeDerivative) const
{
    for (BoundarySide side : {BoundarySide::Lower, BoundarySide::Upper})
    {
        if (!problem->hasGeneralBoundary(side))
            continue;
        const BoundaryFace f = boundaryFace(side);
        const State face = boundaryFaceState(Y, side, t);
        const Vector rows = boundaryRows(face, side, t, timeDerivative);
        for (Index r = 0; r < nVars; r++)
        {
            auto const &bc = problem->boundaryCondition(side, r);
            if (bc.kind == BoundaryKind::FluxRow)
                res.lambda(r)[f.face] += f.normal * rows(r);
            else if (bc.kind == BoundaryKind::TraceRow)
                res.lambda(r)[f.face] = timeDerivative ? res.lambda(r)[f.face] + rows(r) : rows(r);
        }
    }
}

// The Jacobian's share, into the blocks applyJacobianTau has just put back to
// their tau-only values: a flux row's derivative is added, and a trace row's
// replaces the row, tau terms and their derivatives included. Columns of a
// Dirichlet variable's trace are left out: that trace is not an unknown.
void SystemSolver::applyBoundaryRowJacobian(DGSoln const &Y, Time t)
{
    for (BoundarySide side : {BoundarySide::Lower, BoundarySide::Upper})
    {
        if (!problem->hasGeneralBoundary(side))
            continue;
        const BoundaryFace f = boundaryFace(side);
        addBoundaryRowJacobian(Y, t, side, CG_cellwise[f.cell], H_jac_cellwise[f.cell]);
    }
}

// See the declaration. The rows of one general end, into trace blocks the
// caller owns.
void SystemSolver::addBoundaryRowJacobian(DGSoln const &Y, Time t, BoundarySide side,
                                          Matrix &CG, Matrix &H) const
{
    const Index blk = nVars * (k + 1);
    const Index sigCol = 0, qCol = blk, auxCol = 3 * blk;
    const BoundaryFace f = boundaryFace(side);
    Interval const &I(grid[f.cell]);
    Eigen::Matrix<double, 1, Eigen::Dynamic> phi(k + 1);
    for (Index j = 0; j < k + 1; j++)
        phi(j) = y.getBasis().Evaluate(I, j, f.x);

    const State face = boundaryFaceState(Y, side, t);
    const BoundaryRowJacobian J = boundaryRowJacobian(face, side, t);

    for (Index r = 0; r < nVars; r++)
    {
        auto const &bc = problem->boundaryCondition(side, r);
        if (!bc.isGeneral())
            continue;
        const Index row = 2 * r + f.side;
        const bool trace = bc.kind == BoundaryKind::TraceRow;
        const double scale = trace ? 1.0 : f.normal;
        if (trace)
        {
            CG.row(row).setZero();
            H.row(row).setZero();
        }
        for (Index j = 0; j < nVars; j++)
        {
            if (!problem->isBoundaryDirichlet(side, j))
                H(row, 2 * j + f.side) += scale * J.lambda(r, j);
            if (trace)
                continue;
            CG.block(row, qCol + j * (k + 1), 1, k + 1) += scale * J.q(r, j) * phi;
            CG.block(row, sigCol + j * (k + 1), 1, k + 1) += scale * J.sigma(r, j) * phi;
        }
        if (!trace)
            for (Index a = 0; a < nAux; a++)
                CG.block(row, auxCol + a * (k + 1), 1, k + 1) += scale * J.aux(r, a) * phi;
    }
}

// See the declaration. The sign each kind contributes, derived from where its
// datum reaches the residual:
//
//   Neumann, Mixed: updateBoundaryConditions puts -c in L_global at the lower
//     end and +c at the upper, and residual subtracts L_global, so dF/dc is
//     +1 below and -1 above.
//   TraceRow:  addBoundaryRows assigns the row, so dF/dc_r is d(row)/dc_r = -1.
//   FluxRow:   it adds n * row, so dF/dc_r is -n.
//
// A linear row's parameter is its datum, so d(row)/dp is -1 and the kind
// supplies the rest. A hook row's comes from the case.
double SystemSolver::boundaryRowDp(BoundarySide side, Index var, Index pIndex, Time t) const
{
    const bool lower = side == BoundarySide::Lower;
    auto const &bc = problem->boundaryCondition(side, var);
    if (!bc.isGeneral())
        return lower ? 1.0 : -1.0;

    double dRow_dp = -1.0; // a linear row's datum is the parameter
    if (!bc.isLinearRow())
    {
        Matrix out = Matrix::Zero(nVars, adjointProblem->getNp());
        adjointProblem->dBoundaryRows_dp(side, boundaryFaceState(yJac, side, t), t, out);
        if (out.rows() != nVars || out.cols() != adjointProblem->getNp())
            throw std::logic_error("dBoundaryRows_dp returned a " + std::to_string(out.rows()) + "x" +
                                   std::to_string(out.cols()) + " block; nVars x np is " +
                                   std::to_string(nVars) + "x" + std::to_string(adjointProblem->getNp()) + ".");
        dRow_dp = out(var, pIndex);
    }
    return bc.kind == BoundaryKind::TraceRow ? dRow_dp : (lower ? -1.0 : 1.0) * dRow_dp;
}

void SystemSolver::checkBoundaryRows(DGSoln const &Y, Time t) const
{
    for (BoundarySide side : {BoundarySide::Lower, BoundarySide::Upper})
    {
        if (!problem->hasGeneralBoundary(side))
            continue;
        const char *end = side == BoundarySide::Lower ? "lower" : "upper";
        const State face = boundaryFaceState(Y, side, t);
        const BoundaryRowJacobian J = boundaryRowJacobian(face, side, t);

        // The traces' system as tau grows without bound: a trace row's
        // dPsi/dlambda, and lambda_r = u_r for every other row. Singular, and
        // some combination of the traces is fixed by nothing.
        Matrix M = Matrix::Identity(nVars, nVars);
        for (Index r = 0; r < nVars; r++)
            if (problem->boundaryCondition(side, r).kind == BoundaryKind::TraceRow)
            {
                M.row(r) = J.lambda.row(r);
                for (Index j = 0; j < nVars; j++)
                    if (problem->isBoundaryDirichlet(side, j))
                        M(r, j) = 0.0;
            }
        Eigen::FullPivLU<Matrix> lu(M);
        if (lu.rank() < nVars)
        {
            std::string rows;
            for (Index r = 0; r < nVars; r++)
                if (problem->boundaryCondition(side, r).kind == BoundaryKind::TraceRow)
                    rows += (rows.empty() ? "" : ", ") + problem->spec().variables[r].name;
            throw std::invalid_argument(std::format(
                "The trace rows at the {} boundary (those of {}) leave a combination of the traces there fixed by "
                "nothing: with every other variable's trace, they are a singular system. Each trace row has to "
                "constrain a combination that no other row at that end does.",
                end, rows));
        }

        // Dissipativity, for an end whose every row is a linear flux row, a
        // Mixed or a Neumann one. With the unit diffusion the sign rule is
        // derived for, the stored sigma is -q, so a row reads
        // A lambda + (B - D) q = c, and the boundary term of the energy identity
        // is dissipative when sym(-(B - D)^-1 A) is positive semi-definite at
        // the lower end and negative semi-definite at the upper.
        bool linearFlux = true;
        Matrix A = Matrix::Zero(nVars, nVars), B = Matrix::Zero(nVars, nVars);
        for (Index r = 0; r < nVars && linearFlux; r++)
        {
            const BoundaryCondition bc = effectiveBoundaryCondition(problem->boundaryCondition(side, r));
            if (bc.kind == BoundaryKind::Mixed)
            {
                A(r, r) = bc.a;
                B(r, r) = bc.b - bc.d;
            }
            else if (bc.kind == BoundaryKind::FluxRow && bc.isLinearRow())
                for (Index j = 0; j < nVars; j++)
                {
                    A(r, j) = bc.rowA[j];
                    B(r, j) = bc.rowB[j] - bc.rowD[j];
                }
            else
                linearFlux = false;
        }
        if (!linearFlux)
            continue;
        Eigen::FullPivLU<Matrix> luB(B);
        if (!luB.isInvertible())
            continue;
        const Matrix R = -luB.solve(A);
        const Matrix S = 0.5 * (R + R.transpose());
        const Vector ev = Eigen::SelfAdjointEigenSolver<Matrix>(S).eigenvalues();
        const double scale = std::max(1.0, S.cwiseAbs().maxCoeff());
        const bool antiDissipative = side == BoundarySide::Lower ? ev.minCoeff() < -1e-12 * scale
                                                                 : ev.maxCoeff() > 1e-12 * scale;
        if (antiDissipative)
            logmsg<LOG_LEVEL::WARNING>(
                "The flux rows at the {} boundary are anti-dissipative for a unit diffusion: the symmetric part of "
                "-(B - D)^-1 A has eigenvalues of the wrong sign (it should be {} semi-definite). A run may diverge "
                "rather than lose accuracy; see docs/physics_interface.rst on the signs of boundary coefficients.",
                end, side == BoundarySide::Lower ? "positive" : "negative");
    }
}

void SystemSolver::resetCoeffs()
{
    y.zeroCoeffs();
    dydt.zeroCoeffs();
}

// See the declaration. Empty means "no variable asked", not "all zero": an
// empty matrix is what GlobalState::setVariableDot reads as leaving the rows
// off entirely, which is what keeps an ordinary run allocation-for-allocation
// what it was.
Matrix SystemSolver::variableTimeDerivatives(DGSoln const &Ydot) const
{
    if (!problem->anySourceReadsTimeDerivatives())
        return Matrix();

    if (superconvergent)
        return postprocessor->interpolateVariableOnStarNodes(Ydot);

    const GlobalState dotStates = Ydot.evalOnNodes();
    return dotStates.Variable();
}

// See the declaration. The same as Y.evalOnNodes() with no scalars, which is
// what keeps a run without them what it was.
GlobalState SystemSolver::geometryInputAt(DGSoln const &Y) const
{
    GlobalState states = Y.evalOnNodes();
    if (nScalars == 0)
        return states;

    GlobalState out(nCells, k, nVars, 0, nAux);
    out.Variable() = states.Variable();
    out.Derivative() = states.Derivative();
    out.Flux() = states.Flux();
    out.Aux() = states.Aux();
    return out;
}

// See the declaration.
GlobalState SystemSolver::scalarStatesAt(DGSoln const &Y, PhysicsNodes const &nodes, Time tEval)
{
    GlobalState states = Y.evalOnNodes();
    if (!fieldModel && !equilibriumModel)
        return states;

    // Without the superconvergent scheme the physics nodes *are* the basis
    // nodes (physicsNodesAt), so their geometry is this geometry, already
    // evaluated; with it they are the star nodes, and the basis nodes need a
    // geometry of their own -- from the same equilibrium, which equilibriumAt
    // has cached for this Y and t.
    if (superconvergent)
        evaluateGeometry(Y, Y.getPoints(), states, tEval);
    else
    {
        states.setGeometrySlots(nGeom);
        states.GeometryMatrix() = nodes.states.GeometryMatrix();
    }
    return states;
}

// See the declaration.
GlobalState SystemSolver::fieldStatesAt(DGSoln const &Y, DGSoln const &Ydot) const
{
    GlobalState states = geometryInputAt(Y);
    if (fieldModel && fieldModel->getSpec().readsTransportTimeDerivatives)
        states.setVariableDot(Ydot.evalOnNodes().Variable());
    return states;
}

SystemSolver::PhysicsNodes SystemSolver::physicsNodesAt(DGSoln const &Y, Time tEval, bool clamp)
{
    if (superconvergent)
        postprocessor->computeUStar(Y);

    PhysicsNodes nodes{superconvergent ? postprocessor->starPoints() : Y.getPoints(),
                       superconvergent ? postprocessor->evalOnStarNodes(Y) : Y.evalOnNodes(), {}};

    // A NonNegative variable reaches the physics as max(u, 0). A no-op for a
    // case that declares none.
    if (clamp)
        clampForPhysics(nodes);

    // The metric the physics is about to be evaluated on, from the field model
    // at this state's psi. A no-op with no model attached, which is what keeps
    // an uncoupled run bit-for-bit what it was.
    evaluateGeometry(Y, nodes.points, nodes.states, tEval);
    return nodes;
}

Vector SystemSolver::projectOntoTestSpace(Index cell, Interval const &I, Vector const &vals) const
{
    if (superconvergent)
        return postprocessor->A9(cell) * vals;
    return y.getBasis().InterpolateOntoBasis(I, vals);
}

void SystemSolver::assignSigmaFromFlux(DGSoln &Y, Time tEval)
{
    PhysicsNodes nodes = physicsNodesAt(Y, tEval);
    auto const physics = problem->ComputePhysics(nodes.states, nodes.points, tEval);
    std::vector<Values> const &sigmaHat = physics[0];

    // Without the superconvergent scheme the row is A sigma = -A sigma_hat on
    // the basis nodes -- InterpolateOntoBasis is the cell mass matrix applied to
    // nodal values -- so its solution is the nodal values themselves, and they
    // are assigned directly rather than through a solve that would only
    // reproduce them to round-off. Remember the minus sign: the stored sigma is
    // -sigma_hat (residual()).
    if (!superconvergent)
    {
        for (Index var = 0; var < nVars; var++)
            nodes.states.Flux().row(var) =
                -static_cast<Eigen::Matrix<double, 1, Eigen::Dynamic>>(sigmaHat[var]);
        Y.AssignSigma(nodes.states);
        return;
    }

    // With it, sigma_hat is sampled on the k+2 star nodes and projected by A9,
    // which no longer reproduces nodal values, so the row is solved: one
    // (k+1)x(k+1) mass-matrix solve per cell per variable. That is the same
    // sigma the converged state carries, and it costs no evaluation at the k+1
    // basis nodes, which nothing else at this level asks the case for.
    const Index nStar = k + 2;
    for (Index i = 0; i < nCells; i++)
    {
        Interval const &I = grid[i];
        for (Index var = 0; var < nVars; var++)
        {
            const Vector flux = projectOntoTestSpace(
                i, I, sigmaHat[var](Eigen::seq(i * nStar, (i + 1) * nStar - 1)));
            Y.sigma(var).getCoeff(i).second =
                -A_cellwise[i].block(var * (k + 1), var * (k + 1), k + 1, k + 1).llt().solve(flux);
        }
    }
}

// Where and at what state the physics derivatives are evaluated. Shared with the
// algebraic-derivative solve, which has to make exactly the same choice: a
// Jacobian consistent with a different residual is the one failure mode this
// solver cannot detect from its answers, only from its iteration counts.
SystemSolver::PhysicsNodes
SystemSolver::evaluatePhysicsDerivatives(DGSoln const &Y, DGSoln const &Ydot, Time tEval,
                                         GlobalDerivativeArray &dSigma_vals,
                                         GlobalDerivativeArray &dSource_vals,
                                         GlobalDerivativeArray &dAux_vals,
                                         GlobalDerivativeArray &dSourceDot_vals)
{
    // At the residual's nodes and state -- u* on the star nodes with the
    // superconvergent scheme -- and with the geometry filled, for the same reason
    // residual() fills it before ComputePhysics: a derivative hook reads
    // State::geom just as its value hook does, and the two have to see the same
    // metric.
    PhysicsNodes nodes = physicsNodesAt(Y, tEval);

    // And the same argument again for the time derivatives: dSources_du on a
    // source that reads udot is a function of udot, so differentiating at a
    // different one from the residual was evaluated at gives the Jacobian of a
    // different operator. A no-op unless a variable declared it.
    nodes.states.setVariableDot(variableTimeDerivatives(Ydot));

    // GlobalState's second argument is a per-cell dof count minus one; passing
    // k+1 is what makes cellwise*() hand back the k+2 star values.
    const Index derivK = superconvergent ? k + 1 : k;

    for (Index var = 0; var < nVars; var++)
    {
      dSigma_vals.add(nCells, derivK, nVars, nScalars, nAux);
      dSource_vals.add(nCells, derivK, nVars, nScalars, nAux);
    }
    for (Index aux = 0; aux < nAux; aux++)
    {
      dAux_vals.add(nCells, derivK, nVars, nScalars, nAux);
    }

    problem->ComputePhysicsDerivatives({dSigma_vals, dSource_vals, dAux_vals}, nodes.states,
                                       nodes.points, tEval);
    // The clamp's derivative, which is zero wherever it acted.
    zeroClampedDerivatives(nodes, dSigma_vals, dSource_vals, dAux_vals);

    // A separate pass, and only when asked. See
    // TransportSystem::ComputeSourceTimeDerivatives for why it is not a fourth
    // entry in the array above.
    if (problem->anySourceReadsTimeDerivatives())
    {
        for (Index var = 0; var < nVars; var++)
            dSourceDot_vals.add(nCells, derivK, nVars, nScalars, nAux);

        problem->ComputeSourceTimeDerivatives(dSourceDot_vals, nodes.states, nodes.points, tEval);
    }

    return nodes;
}

// One cell's Jacobian block. See the declaration for what alphaValue is; there is
// no other difference between the forward solve's block and the one the
// algebraic-derivative solve wants.
Matrix SystemSolver::assembleCellMatrix(Index i, DGSoln const &Y,
                                        GlobalDerivativeArray &dSigma_vals,
                                        GlobalDerivativeArray &dSource_vals,
                                        GlobalDerivativeArray &dAux_vals,
                                        GlobalDerivativeArray &dSourceDot_vals, double alphaValue)
{
    Eigen::MatrixXd NLq(nVars * (k + 1), nVars * (k + 1));
    Eigen::MatrixXd NLu(nVars * (k + 1), nVars * (k + 1));
    Eigen::MatrixXd Ssig(nVars * (k + 1), nVars * (k + 1));
    Eigen::MatrixXd Sq(nVars * (k + 1), nVars * (k + 1));
    Eigen::MatrixXd Su(nVars * (k + 1), nVars * (k + 1));
    Eigen::MatrixXd Sudot(nVars * (k + 1), nVars * (k + 1));

    // Zero width is how evaluatePhysicsDerivatives says "no variable declared
    // sourceReadsTimeDerivatives"; GlobalDerivativeArray::Variable would index an
    // empty m_data otherwise, since its nVars comes from the constructor rather
    // than from what was added.
    const bool haveSourceDot = dSourceDot_vals.size() > 0;


    Eigen::MatrixXd Sigma_phi(nVars * (k + 1), nAux * (k + 1));
    Eigen::MatrixXd Sphi(nVars * (k + 1), nAux * (k + 1));

    Interval const &I(grid[i]);
    Eigen::MatrixXd MX(nVars * SQU_DOF + nAux * AUX_DOF, nVars * SQU_DOF + nAux * AUX_DOF);
    MX = MBlocks[i];

    // The X matrix: alphaValue times the aFn-weighted mass matrix, which is
    // exactly what initialiseMatrices already put in XMats[i].
    //
    // This used to re-integrate it here, every Jacobian build, through
    // MassMatrix(I, ., alphaValue * aFn) -- a 30-point Gauss rule per entry per
    // variable per cell. MassMatrix is linear in its weight, so scaling the
    // stored matrix is the same quantity for none of the work, and aFn takes no
    // time argument so XMats cannot go stale within a run.
    //
    // **It also takes a physics hook out of a parallel region.** aFn is a
    // pointwise hook and PyTransportSystem overrides it via PYBIND11_OVERRIDE, so
    // while this loop recomputed the quadrature a Python case's aFn was being
    // called from OpenMP worker threads -- taking the GIL once per quadrature
    // point, and running user Python concurrently on one object, which is the
    // thing the batched wrappers were made serial to avoid. Reading XMats closes
    // that: nothing under updateMatricesForJacSolve's parallel loop calls into a
    // physics case any more, because evaluatePhysicsDerivatives has already done
    // all of it, serially, before the loop starts.
    MX.block(2 * nVars * (k + 1), 2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) +=
        alphaValue * XMats[i];

    if (superconvergent)
    {
        Postprocessor const &pp = *postprocessor;

        // sigma_hat's dependence on q is twofold: directly, and through u*,
        // which the reconstruction builds from q as well as u. B11 carries
        // the second path -- it is the only genuinely new coupling the
        // superconvergent scheme introduces.
        NLq.setZero();
        accumulateStarBlocks(NLq, dSigma_vals.Derivative(i), pp.V(i), nVars, nVars, i);
        accumulateStarBlocks(NLq, dSigma_vals.Variable(i), pp.B11(i), nVars, nVars, i);
        MX.block(0, nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) = NLq;

        NLu.setZero();
        accumulateStarBlocks(NLu, dSigma_vals.Variable(i), pp.B12(i), nVars, nVars, i);
        MX.block(0, 2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) = NLu;

        if (nAux > 0)
        {
            Sigma_phi.setZero();
            accumulateStarBlocks(Sigma_phi, dSigma_vals.Aux(i), pp.V(i), nVars, nAux, i);
            MX.block(0, 3 * nVars * (k + 1), nVars * (k + 1), nAux * (k + 1)) = Sigma_phi;
        }

        Ssig.setZero();
        accumulateStarBlocks(Ssig, dSource_vals.Flux(i), pp.V(i), nVars, nVars, i);
        MX.block(2 * nVars * (k + 1), 0, nVars * (k + 1), nVars * (k + 1)) -= Ssig;

        Sq.setZero();
        accumulateStarBlocks(Sq, dSource_vals.Derivative(i), pp.V(i), nVars, nVars, i);
        accumulateStarBlocks(Sq, dSource_vals.Variable(i), pp.B11(i), nVars, nVars, i);
        MX.block(2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) -= Sq;

        Su.setZero();
        accumulateStarBlocks(Su, dSource_vals.Variable(i), pp.B12(i), nVars, nVars, i);
        MX.block(2 * nVars * (k + 1), 2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) -= Su;

        // V, not B12. dS/du goes through the reconstruction because the source
        // was evaluated at u*; udot was *interpolated* onto the star nodes
        // rather than reconstructed (Postprocessor::interpolateVariableOnStarNodes
        // says why), so its chain to the degree-k coefficients is the plain one
        // that q and sigma use.
        if (haveSourceDot)
        {
            Sudot.setZero();
            accumulateStarBlocks(Sudot, dSourceDot_vals.Variable(i), pp.V(i), nVars, nVars, i);
            MX.block(2 * nVars * (k + 1), 2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) -=
                alphaValue * Sudot;
        }

        if (nAux > 0)
        {
            Sphi.setZero();
            accumulateStarBlocks(Sphi, dSource_vals.Aux(i), pp.V(i), nVars, nAux, i);
            MX.block(2 * nVars * (k + 1), 3 * nVars * (k + 1), nVars * (k + 1), nAux * (k + 1)) -= Sphi;

            // The aux constraint rows, in MX's [ sigma | q | u | phi ] column
            // order. Same four chains as above.
            auto auxRows = MX.block(3 * nVars * (k + 1), 0, nAux * (k + 1),
                                    (3 * nVars + nAux) * (k + 1));
            auxRows.setZero();
            const Index sigmaBlock = 0;
            const Index qBlock = nVars * (k + 1);
            const Index uBlock = 2 * nVars * (k + 1);
            const Index phiBlock = 3 * nVars * (k + 1);

            accumulateStarBlocks(auxRows.middleCols(sigmaBlock, nVars * (k + 1)),
                                 dAux_vals.Flux(i), pp.V(i), nAux, nVars, i);
            accumulateStarBlocks(auxRows.middleCols(qBlock, nVars * (k + 1)),
                                 dAux_vals.Derivative(i), pp.V(i), nAux, nVars, i);
            accumulateStarBlocks(auxRows.middleCols(qBlock, nVars * (k + 1)),
                                 dAux_vals.Variable(i), pp.B11(i), nAux, nVars, i);
            accumulateStarBlocks(auxRows.middleCols(uBlock, nVars * (k + 1)),
                                 dAux_vals.Variable(i), pp.B12(i), nAux, nVars, i);
            accumulateStarBlocks(auxRows.middleCols(phiBlock, nAux * (k + 1)),
                                 dAux_vals.Aux(i), pp.V(i), nAux, nAux, i);
        }
    }
    else
    {
        // NLq Matrix
        DerivativeSubMatrix(NLq, dSigma_vals.Derivative(i), Y, i);
        MX.block(0, nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) = NLq;

        // NLu Matrix
        DerivativeSubMatrix(NLu, dSigma_vals.Variable(i), Y, i);
        MX.block(0, 2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) = NLu;

        dPhi_Mat(Sigma_phi, dSigma_vals.Aux(i), Y, i);
        MX.block(0, 3 * nVars * (k + 1), nVars * (k + 1), nAux * (k + 1)) = Sigma_phi;

        // S_sig Matrix
        DerivativeSubMatrix(Ssig, dSource_vals.Flux(i), Y, i);
        MX.block(2 * nVars * (k + 1), 0, nVars * (k + 1), nVars * (k + 1)) -= Ssig;

        // S_q Matrix
        DerivativeSubMatrix(Sq, dSource_vals.Derivative(i), Y, i);
        MX.block(2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) -= Sq;

        // S_u Matrix
        DerivativeSubMatrix(Su, dSource_vals.Variable(i), Y, i);
        MX.block(2 * nVars * (k + 1), 2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) -= Su;

        // S_udot: the same block, one factor of alphaValue apart from S_u,
        // because it multiplies dY/dt rather than Y. Together with the
        // `+= alphaValue * XMats[i]` above this makes the u block's time-
        // derivative operator X - S_udot rather than X -- which is why
        // checkEffectiveMassMatrix exists.
        if (haveSourceDot)
        {
            DerivativeSubMatrix(Sudot, dSourceDot_vals.Variable(i), Y, i);
            MX.block(2 * nVars * (k + 1), 2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) -=
                alphaValue * Sudot;
        }

        dPhi_Mat(Sphi, dSource_vals.Aux(i), Y, i);
        MX.block(2 * nVars * (k + 1), 3 * nVars * (k + 1), nVars * (k + 1), nAux * (k + 1)) -= Sphi;

        // Set Parts of Matrix due to aux variables
        dAux_Mat(MX.block(3 * nVars * (k + 1), 0, nAux * (k + 1), (3 * nVars + nAux) * (k + 1)), dAux_vals, Y, i);
    }

    return MX;
}

// Refuse a run whose u rows have had their time derivative cancelled.
//
// The u block's time-derivative operator is X - S_udot, not X. A case is free to
// write a source containing a_i du_i/dt, and the two then annihilate: the row
// stops being differential, the index of the system rises, and nothing in
// SUNDIALS is in a position to say so. What it does instead is fail -- in
// IDACalcIC, or as a Newton that will not converge -- a long way from the
// declaration at fault.
//
// So this is the same shape of check as the field-DOF one in Solver.cpp, and for
// the same reason: asked once, at initialise, where the message can name the
// variable. The quantity tested is I - X^-1 S_udot rather than X - S_udot
// itself, because a mass matrix carries its own conditioning -- at k = 8 or 10
// it is not especially well conditioned even untouched -- and what matters here
// is how far the *modification* is from cancelling, not how well conditioned the
// result is in absolute terms.
void SystemSolver::checkEffectiveMassMatrix(DGSoln const &Y, DGSoln const &Ydot, Time tEval)
{
    if (!problem->anySourceReadsTimeDerivatives())
        return;

    GlobalDerivativeArray dSigma_vals(nVars);
    GlobalDerivativeArray dSource_vals(nVars);
    GlobalDerivativeArray dAux_vals(nAux);
    GlobalDerivativeArray dSourceDot_vals(nVars);

    evaluatePhysicsDerivatives(Y, Ydot, tEval, dSigma_vals, dSource_vals, dAux_vals,
                               dSourceDot_vals);

    const Index n = nVars * (k + 1);
    const Matrix I = Matrix::Identity(n, n);

    // Loud enough to act on, quiet enough not to stop a legitimately stiff
    // problem. A mass matrix modified to within 1e-12 of singular is a
    // declaration error in every case anyone has written; 1e-6 is the band where
    // it may be deliberate and the caller should know.
    constexpr double singularTol = 1.0e-12;
    constexpr double warnTol = 1.0e-6;

    bool declaredButZero = true;

    for (Index i = 0; i < nCells; ++i)
    {
        Matrix Sudot(n, n);
        if (superconvergent)
        {
            Sudot.setZero();
            accumulateStarBlocks(Sudot, dSourceDot_vals.Variable(i), postprocessor->V(i),
                                 nVars, nVars, i);
        }
        else
        {
            DerivativeSubMatrix(Sudot, dSourceDot_vals.Variable(i), Y, i);
        }

        if (!Sudot.isZero(0.0))
            declaredButZero = false;

        const Matrix E = I - XMats[i].partialPivLu().solve(Sudot);

        // X singular is a pre-existing condition -- an identically zero aFn, say
        // -- and not this check's business to newly refuse. Say so and move on
        // rather than reporting it as a time-derivative fault.
        if (!E.allFinite())
        {
            logmsg<LOG_LEVEL::WARNING>(
                "Cell {}: the mass matrix is not invertible, so the effective mass "
                "matrix could not be checked. Look at aFn before looking at "
                "dSources_dudot.",
                i);
            continue;
        }

        Eigen::JacobiSVD<Matrix> svd(E, Eigen::ComputeThinV);
        const Vector sv = svd.singularValues();
        const double rcond = sv(sv.size() - 1) / sv(0);

        if (rcond > warnTol)
            continue;

        // Which variable the near-null direction lives in. The DOF layout inside
        // a cell is variable-major, so the block index is the variable.
        Index worstDoF = 0;
        svd.matrixV().col(sv.size() - 1).cwiseAbs().maxCoeff(&worstDoF);
        const Index var = worstDoF / (k + 1);
        const std::string name = problem->spec().variables.at(var).name;

        if (rcond < singularTol)
            throw std::invalid_argument(std::format(
                "Variable '{}' has had its time derivative cancelled by its own source: "
                "the effective mass matrix X - dS/d(udot) is singular in cell {} "
                "(reciprocal condition number {:g}). That makes the row algebraic "
                "rather than differential and raises the index of the system, which "
                "IDA would report as an initial-condition or convergence failure with "
                "nothing to say where it came from. Check dSources_dudot against the "
                "aFn of this variable.",
                name, i, rcond));

        logmsg<LOG_LEVEL::WARNING>(
            "Variable '{}': the effective mass matrix X - dS/d(udot) is close to "
            "singular in cell {} (reciprocal condition number {:g}). The run will "
            "proceed, but pseudo-transient continuation damps with this operator "
            "rather than with X, so its step schedule may behave unlike it does "
            "elsewhere.",
            name, i, rcond);
    }

    if (declaredButZero)
        logmsg<LOG_LEVEL::WARNING>(
            "Some variable declares sourceReadsTimeDerivatives, but dSources_dudot "
            "is identically zero at the initial state. If a source really does read "
            "State::udot, its Jacobian is one term short -- which costs Newton "
            "iterations and nothing else, so nothing further will report it.");
}

// The scalar coupling, as the case reports it. See the declaration.
SystemSolver::ScalarCouplingDerivatives
SystemSolver::evaluateScalarCoupling(DGSoln const &Y, DGSoln const &Ydot,
                                     PhysicsNodes const &nodes, Time tEval,
                                     GlobalDerivativeArray const *dSource)
{
    ScalarCouplingDerivatives out;

    // The N_HDG_DOF x N_Scalar matrix v, which contains the effect of the scalars
    // on the main variables (through the sources. nothing else is allowed to
    // depend on scalars), one block of rows per cell.
    out.v.reserve(nCells);
    for (Index i = 0; i < nCells; ++i)
    {
        Matrix v_tmp(nVars * U_DOF, nScalars);
        dSources_dScalars_Mat(v_tmp, nodes, dSource, i, tEval);
        out.v.push_back(std::move(v_tmp));
    }

    // dG_s/d(state) and dG_s/d(state_dot), from which w -- the Jacobian of the
    // scalars with respect to the other variables -- and the scalar-scalar
    // coupling matrix N are built. With a source of geometry attached the state
    // carries geometry, and dG_s/d(state) has geometry rows for the case to
    // report dG_s/d(geometry) in; dG_s/d(state_dot) has none, since nothing
    // reads a geometry's time derivative.
    out.dG = FunctionalDerivativeArray(nScalars);
    out.dGdot = FunctionalDerivativeArray(nScalars);
    for (Index s = 0; s < nScalars; s++)
    {
      out.dG.add(nCells, k, nVars, nScalars, nAux, nGeom);
      out.dGdot.add(nCells, k, nVars, nScalars, nAux);
    }

    problem->ScalarGPrime(out.dG, out.dGdot, scalarStatesAt(Y, nodes, tEval), Ydot.evalOnNodes(),
                          Y.getPoints(),
                          integrator.integrationWeights(Y.getBasis(), grid),
                          integrator.phiBoundary(Y.getBasis(), grid), tEval);

    // The scalar rows' coupling through the geometry, (nScalars, nGeom N(k+1)),
    // column p nGeom + slot for basis node p -- the order the geometry increment
    // takes at tier 1. Only where the Jacobian carries a coupling: at tier 0 the
    // geometry is held fixed across a Newton step, for these rows as for the
    // transport rows.
    if (fieldModel || reducedCoupling())
    {
        const Index nPoints = nCells * (k + 1);
        out.dGdGeometry = Matrix::Zero(nScalars, nGeom * nPoints);
        for (Index s = 0; s < nScalars; ++s)
        {
            Matrix const &g = out.dG[s].GeometryMatrix();
            // A hook that replaced the GlobalState it was handed with one of
            // another shape has said nothing this can read; refused rather than
            // read as zero, which would be a missing block nothing reports.
            if (g.rows() != nGeom || g.cols() != nPoints)
                throw std::logic_error(std::format(
                    "ScalarGPrime returned dG for scalar {} with a ({}, {}) geometry block where ({}, {}) "
                    "was handed to it: dG_s/d(geometry) is reported in the geometry rows of the dG "
                    "it is given, one per slot, one column per basis node.",
                    s, g.rows(), g.cols(), nGeom, nPoints));
            out.dGdGeometry.row(s) = Eigen::Map<const Vector>(g.data(), g.size()).transpose();
        }
    }
    return out;
}

// The blocks at alphaValue. See the declaration for why they are written through
// the caller's storage rather than straight into v, w and N_global.
void SystemSolver::applyScalarCoupling(ScalarCouplingDerivatives const &d, double alphaValue,
                                       std::vector<DGSoln> &v_map, std::vector<DGSoln> &w_map,
                                       Matrix &N_out)
{
    for (Index i = 0; i < nCells; ++i)
        for (Index j = 0; j < nScalars; ++j)
            for (Index v = 0; v < nVars; ++v)
                v_map[j].u(v).getCoeff(i).second = d.v[i].block(v * U_DOF, j, U_DOF, 1);

    for (Index j = 0; j < nScalars; ++j)
        w_map[j].zeroCoeffs();

    for ( Index j = 0; j < nScalars; ++j ) {
        const auto& s = d.dG[j];
        const auto& s_dt = d.dGdot[j];
        for (Index i = 0; i < nCells; ++i)
        {
            for ( Index l = 0; l < k + 1; ++l ) {
                for ( Index v = 0; v < nVars; ++v ) {
                    w_map[ j ].sigma( v ).getCoeff( i ).second( l ) = s[i * (k + 1) + l].sigma(v)       + alphaValue * s_dt[i * (k + 1) + l].sigma(v);
                    w_map[ j ].q( v ).getCoeff( i ).second( l )     = s[i * (k + 1) + l].q(v) + alphaValue * s_dt[i * (k + 1) + l].q(v);
                    w_map[ j ].u( v ).getCoeff( i ).second( l )     = s[i * (k + 1) + l].u(v)   + alphaValue * s_dt[i * (k + 1) + l].u(v);
                }
                for (Index a = 0; a < nAux; ++a)
                    w_map[j].Aux(a).getCoeff(i).second(l) = s[i * (k + 1) + l].phi(a) + alphaValue * s_dt[i * (k + 1) + l].phi(a);
            }
            for (Index m = 0; m < nScalars; ++m)
                N_out(j, m) = s.Scalars()[m] + alphaValue * s_dt.Scalars()[m];
        }
    }
}

namespace
{
// The name of what row `row` of a derivative's `block` is the derivative in:
// d(...)/d(u of Density), d(...)/d(aux AmbipolarPhi). A block that is not one
// of the spec's (geometry, a field) is named by index.
std::string columnName(SystemSpec const &spec, char const *block, Index row)
{
    const std::string_view b = block;
    auto named = [&](auto const &list) -> std::string
    { return row >= 0 && row < static_cast<Index>(list.size()) ? list[row].name : std::to_string(row); };
    if (b == "u" || b == "q" || b == "sigma" || b == "udot")
        return std::format("{} of {}", b, named(spec.variables));
    if (b == "aux")
        return std::format("aux {}", named(spec.aux));
    if (b == "scalars")
        return std::format("scalar {}", named(spec.scalars));
    return std::format("{} {}", b, row);
}

// Throws NonFiniteJacobian when `d` -- one derivative array the case returned,
// element i the derivative of `rowOf(i)` -- holds an entry that is not finite.
// One allFinite pass per array on the route that works; the search for where
// only on the one that does not.
template <class Array, class RowName>
void requireFinite(Array const &d, SystemSpec const &spec, RowName rowOf,
                   std::vector<Position> const &points)
{
    const auto bad = d.firstNonFinite();
    if (!bad)
        return;
    auto const &[i, where] = *bad;
    const std::string at = where.point >= 0 && where.point < static_cast<Index>(points.size())
                               ? std::format(" at x = {:g} (node {})", points[where.point], where.point)
                               : std::string{};
    throw NonFiniteJacobian(std::format(
        "The case returned a derivative that is not finite: d({})/d({}){}. The state is "
        "outside the case's domain there, though its residual may still be finite.",
        rowOf(i), columnName(spec, where.block, where.row), at));
}
} // namespace

void SystemSolver::updateMatricesForJacSolve()
{
    ++nJacBuilds;
    // We know where the jacobian is to be evaluated -- yJac -- and the boundary
    // data belong at that state, not at y.
    updateBoundaryConditions(yJac, jt);
    // std::cerr << "Updating Jacobian at t=" << jt << std::endl;
    GlobalDerivativeArray dSigma_vals(nVars);
    GlobalDerivativeArray dSource_vals(nVars);
    GlobalDerivativeArray dAux_vals(nAux);
    // Zero-width unless some variable asked, which is what assembleCellMatrix
    // reads as "there is no dS/d(udot) block": GlobalDerivativeArray takes its width
    // from the constructor rather than from what was added to it.
    GlobalDerivativeArray dSourceDot_vals(problem->anySourceReadsTimeDerivatives() ? nVars : 0);

    const PhysicsNodes nodes =
        evaluatePhysicsDerivatives(yJac, dydtJac, jt, dSigma_vals, dSource_vals, dAux_vals,
                                   dSourceDot_vals);

    // A derivative that is not finite is refused here, before tau or a
    // factorisation reads it. Downstream it need not even show: the reference
    // BLAS skips a column whose multiplier is zero, so a NaN can vanish from
    // the correction, and a Newton solve then converges, on its correction, at
    // a state whose residual is not small. Checked once per build on what the
    // case returned -- each check is one pass over an array the case has just
    // spent a whole evaluation filling -- and not on anything the solver
    // computes from it, which cannot be non-finite from finite inputs except
    // by overflow.
    {
        auto const &spec = problem->spec();
        auto variable = [&](std::string_view what)
        {
            return [&spec, what](Index i) { return std::format("{} of {}", what, spec.variables[i].name); };
        };
        requireFinite(dSigma_vals, spec, variable("flux"), nodes.points);
        requireFinite(dSource_vals, spec, variable("source"), nodes.points);
        requireFinite(dSourceDot_vals, spec, variable("source"), nodes.points);
        requireFinite(dAux_vals, spec,
                      [&spec](Index a) { return std::format("aux constraint {}", spec.aux[a].name); },
                      nodes.points);
    }

    // tau at the state the Jacobian is built from, and d tau / dy, into MBlocks
    // and the trace blocks before either is read. Under a frozen tau the blocks
    // already hold the step's tau and there is no derivative to add.
    if (tauFollowsResidual() && tauEvaluatesNodes())
    {
        Matrix kh;
        const TauJacobian dTau = nodalTauJacobian(yJac, nodes, dSigma_vals, kh, jt);
        applyJacobianTau(tauFromKappa(kh), &dTau);
    }
    else if (tauFollowsResidual())
    {
        const FaceStates faces = faceStates(yJac, jt);
        const Matrix kh = faceKappaOverH(faces, jt);
        const TauJacobian dTau = faceTauJacobian(yJac, faces, kh, jt);
        applyJacobianTau(tauFromKappa(kh), &dTau);
    }
    else
    {
        // A held tau under nodal kappa reads it off the derivatives just taken,
        // for this build if it refreshes tau and for the next continuation step
        // either way.
        if (tauEvaluatesNodes())
        {
            jacobianKappaOverH = nodalKappaOverH(nodes.points, dSigma_vals);
            haveJacobianKappa = true;
        }
        if (tauRefreshedPerJacobian())
            freezeTauAt(yJac, jt);
        // A general end adds its rows' derivatives to the trace blocks below,
        // so they are put back to their tau-only values first, as the two
        // branches above do: applying the held tau again, with no derivative,
        // is exactly what they hold already.
        if (problem->hasGeneralBoundary())
            applyJacobianTau(tauJac);
    }
    applyBoundaryRowJacobian(yJac, jt);

    // Cell-independent: iteration i reads MBlocks[i] and grid[i] and writes only
    // MXSolvers[i]. The quadrature `assembleCellMatrix` reaches through
    // Basis::MassMatrix is a boost::math::quadrature::gauss<double, 30>, whose
    // integrate() is const over static tables, so the shared static integrator is
    // not a race either.
    manta::parallel_for(
        nCells,
        [&](Index i)
        {
            MXSolvers[i].compute(
                assembleCellMatrix(i, yJac, dSigma_vals, dSource_vals, dAux_vals,
                                   dSourceDot_vals, alpha));
        },
        cellGrain);

    ScalarCouplingDerivatives scalarCoupling;
    if (nScalars > 0)
    {
      std::vector<DGSoln> v_map, w_map;
      for (Index i = 0; i < nScalars; ++i)
      {
          v_map.emplace_back(nVars, grid, k, N_VGetArrayPointer(v[i]), nScalars, nAux, nField);
          w_map.emplace_back(nVars, grid, k, N_VGetArrayPointer(w[i]), nScalars, nAux, nField);
      }

      scalarCoupling = evaluateScalarCoupling(yJac, dydtJac, nodes, jt, &dSource_vals);
      {
          auto const &spec = problem->spec();
          const std::vector<Position> basisNodes = yJac.getPoints();
          requireFinite(scalarCoupling.dG, spec,
                        [&spec](Index s) { return std::format("scalar constraint {}", spec.scalars[s].name); },
                        basisNodes);
          requireFinite(scalarCoupling.dGdot, spec,
                        [&spec](Index s) { return std::format("scalar constraint {}, by rates,", spec.scalars[s].name); },
                        basisNodes);
      }
      applyScalarCoupling(scalarCoupling, alpha, v_map, w_map, N_global);
    }

    // Kept, so that an adjoint solve can assemble the same blocks again --
    // transposed, at alpha = 0 -- without asking the case for any of them.
    // Moved rather than copied: nothing above reads them again.
    // Invalid until the last block is in: a build that throws part of the way
    // (NonFiniteJacobian from the field rows) must not leave a record whose
    // state says it is this one.
    PhysicsDerivatives &rec = jacobianDerivatives;
    rec.valid = false;
    rec.state.assign(yJac.data(), yJac.data() + yJac.getDoF());
    rec.t = jt;
    rec.alpha = alpha;
    rec.dSigma = std::move(dSigma_vals);
    rec.dSource = std::move(dSource_vals);
    rec.dAux = std::move(dAux_vals);
    rec.scalar = std::move(scalarCoupling);
    if (nScalars > 0)
        rec.stateDot.assign(dydtJac.data(), dydtJac.data() + dydtJac.getDoF());

    if (fieldModel)
    {
        rec.stateDot.assign(dydtJac.data(), dydtJac.data() + dydtJac.getDoF());
        rec.field = evaluateFieldCoupling(yJac, dydtJac, nodes, jt, rec.scalar);
        {
            auto const &spec = problem->spec();
            const std::vector<Position> basisNodes = yJac.getPoints();
            auto row = [](Index m) { return std::format("field row {}", m); };
            requireFinite(rec.field.dR, spec, row, basisNodes);
            requireFinite(rec.field.dRdot, spec, row, basisNodes);
            if (!rec.field.dRdpsi.allFinite() || !rec.field.dRddpsidt.allFinite())
                throw NonFiniteJacobian("The field model returned a derivative in its own unknowns "
                                        "(dR/dpsi or dR/d(psi')) that is not finite.");
        }
        applyFieldCoupling(rec.field, alpha);
        fieldBlocksHoldAdjoint = false;
    }
    if (reducedCoupling())
    {
        // Tier 1: the forward solve's blocks, and the record's copy of them for
        // an adjoint to transpose without asking the case again.
        reducedBlocks = buildReducedBlocks(yJac, nodes, jt, rec.scalar);
        rec.reduced = reducedBlocks;
    }
    rec.valid = true;
}

// See the declaration. The equilibrium at Y is already solved -- filling the
// nodes' geometry asked for it -- and A_g comes from the same response A1 is
// built from, with no chain through dGeometry/dpsi.
SystemSolver::ReducedBlocks SystemSolver::buildReducedBlocks(DGSoln const &Y, PhysicsNodes const &nodes, Time tEval,
                                                             ScalarCouplingDerivatives const &scalar)
{
    ReducedBlocks b;
    equilibriumAt(Y, tEval);
    b.eq = equilibriumCache.eq;
    b.states = std::make_shared<GlobalState const>(geometryInputAt(Y));
    b.inputPoints = Y.getPoints();
    b.weights = integrator.integrationWeights(Y.getBasis(), grid);
    b.physicsPoints = nodes.points;
    b.t = tEval;
    const GeometryResponse response = geometryResponse(nodes, tEval);
    const Index nPhys = static_cast<Index>(nodes.points.size()) / nCells;
    b.Ag.assign(nCells, Matrix(localDOF, nGeom * nPhys));
    for (Index i = 0; i < nCells; ++i)
        dPhysics_dGeometry_Mat(b.Ag[i], Y, response, i);

    // The scalar rows' A_g, and where the coupling variable has to carry the
    // geometry for them: the scalar constraints read it at the basis nodes,
    // which are the physics nodes unless the scheme is superconvergent. Only
    // when some constraint reads the geometry at all -- otherwise the coupling
    // variable is exactly the transport rows'.
    b.couplingPoints = b.physicsPoints;

    // The Dirichlet data's A_g, and the two faces the coupling variable has to
    // carry for it. Appended *before* the scalar block below, which stays the
    // tail of the coupling variable because reducedCouplingOperator reads it
    // with c.tail(scalarAg.cols()).
    if (problem->boundaryReadsGeometry() && nGeom > 0)
    {
        const Matrix lower = boundaryDatumRows(BoundarySide::Lower, tEval);
        const Matrix upper = boundaryDatumRows(BoundarySide::Upper, tEval);
        // The trace half, for a Neumann or Mixed datum. The two faces go into
        // the coupling variable once for both halves: it is one geometry per
        // face, and a case with a Dirichlet lower end and a Neumann upper one
        // reads each face in one of the two blocks.
        const Matrix lowerTrace = boundaryDatumTraceRows(BoundarySide::Lower, tEval);
        const Matrix upperTrace = boundaryDatumTraceRows(BoundarySide::Upper, tEval);
        const bool cells = !lower.isZero(0.0) || !upper.isZero(0.0);
        const bool traces = !lowerTrace.isZero(0.0) || !upperTrace.isZero(0.0);
        if (cells || traces)
        {
            if (cells)
                b.boundaryAg = {lower, upper};
            if (traces)
                b.boundaryTraceAg = {lowerTrace, upperTrace};
            b.couplingPoints.push_back(grid.lowerBoundary());
            b.couplingPoints.push_back(grid.upperBoundary());
        }
    }

    if (scalar.dGdGeometry.size() > 0 && !scalar.dGdGeometry.isZero(0.0))
    {
        b.scalarAg = scalar.dGdGeometry;
        if (superconvergent)
            b.couplingPoints.insert(b.couplingPoints.end(), b.inputPoints.begin(), b.inputPoints.end());
    }

    const Eigen::Index nPoints = static_cast<Eigen::Index>(b.couplingPoints.size());
    Matrix g = Matrix::Zero(nGeom, nPoints);
    equilibriumModel->Geometry(g, *b.eq, b.couplingPoints);
    b.geometryWeights.resize(nGeom * nPoints);
    for (Index slot = 0; slot < nGeom; ++slot)
    {
        const double largest = g.row(slot).cwiseAbs().maxCoeff();
        const double floor = largest > 0.0 ? largest : 1.0;
        for (Eigen::Index j = 0; j < nPoints; ++j)
            b.geometryWeights(j * nGeom + slot) = 1.0 / (rtol * (std::abs(g(slot, j)) + floor));
    }
    b.valid = true;
    return b;
}

void SystemSolver::mapDGtoSundials(std::vector<VectorWrapper> &SQU_cell, VectorWrapper &lam, sunrealtype *const &Y) const
{
    SQU_cell.clear();
    for (Index i = 0; i < nCells; i++)
    {
        SQU_cell.emplace_back(VectorWrapper(Y + i * localDOF, localDOF));
    }

    new (&lam) VectorWrapper(Y + nCells * localDOF, nVars * (nCells + 1));
}

void SystemSolver::setJacEvalY(N_Vector yy, N_Vector yp)
{
    DGSoln yyMap(nVars, grid, k, nScalars, nAux, nField);
    assert(static_cast<size_t>(N_VGetLength(yy)) == yyMap.getDoF());
    yyMap.Map(N_VGetArrayPointer(yy));
    yJac.copy(yyMap); // Deep copy -- yyMap only aliases the N_Vector, this copies the data

    DGSoln ypMap(nVars, grid, k, nScalars, nAux, nField);
    assert(static_cast<size_t>(N_VGetLength(yp)) == ypMap.getDoF());
    ypMap.Map(N_VGetArrayPointer(yp));
    dydtJac.copy(ypMap); // Deep copy
}

// The Jacobian solve IDA asks for. Without a field model this is exactly the
// transport operator, which is what keeps every existing run bit-for-bit what it
// was; with one, the coupling is folded in here and nowhere below.
void SystemSolver::solveJacEq(N_Vector res_g, N_Vector delY)
{
    // Counted here, in the entry point IDA and KINSOL actually call, rather
    // than in solveTransportJac: solveCoupledJacExact calls that nField + 1
    // times as its inner solve, so counting there would report the inner
    // condensations rather than the solves that were asked for. Without a field
    // model the two are the same call and the count is unchanged.
    ++nJacSolves;

    if (!fieldModel)
    {
        if (reducedCoupling())
            solveReducedJac(res_g, delY);
        else
            solveTransportJac(res_g, delY);
        return;
    }

    // An adjoint solve since the last build left its alpha = 0 field blocks in
    // place of this Jacobian's. Put the build's back: the same evaluation at the
    // build's alpha, so the forward solve is what it would have been without the
    // adjoint solve in between. No physics call.
    if (fieldBlocksHoldAdjoint && jacobianDerivatives.valid)
    {
        applyFieldCoupling(jacobianDerivatives.field, jacobianDerivatives.alpha);
        fieldBlocksHoldAdjoint = false;
    }

    switch (fieldSolveMode)
    {
    case FieldSolveMode::Exact:
        solveCoupledJacExact(res_g, delY);
        return;
    case FieldSolveMode::Iterative:
        solveCoupledJacIterative(res_g, delY);
        return;
    case FieldSolveMode::Krylov:
        solveCoupledJacKrylov(res_g, delY);
        return;
    }
}

// The uncoupled transport operator: static condensation onto lambda, wrapped in
// a bordered elimination (a Schur complement on the scalars) when there are
// global scalars.
//
// This is the whole of what solveJacEq used to be, minus the field block that
// used to sit at its foot. That block wrote dpsi from B alone -- the block-Jacobi
// approximation that was the only thing giving Newton a direction for psi before
// A1 and A2 existed -- and it cannot survive here, because solveCoupledJacExact
// calls this function nField + 1 times as its inner solve and a field write in
// any of them would corrupt the Schur complement being built from them.
void SystemSolver::solveTransportJac(N_Vector res_g, N_Vector delY)
{
    if (nScalars > 0)
    {
        // The working space for the Gaussian elimination of the scalar rows.
        // Owned by the solver and allocated once -- these were N_VClone'd and
        // destroyed on every call, which is once per Newton iteration and
        // nField + 1 times that under solveCoupledJacExact. Nothing in them
        // survives a call, so there is nothing to reset: every one is fully
        // written before it is read (d and e[] by solveHDGJac, g by
        // N_VLinearCombination, which assigns rather than accumulates).
        N_Vector d = solveScalarD;
        N_Vector *e = solveScalarE;
        N_Vector g = solveScalarG;

        DGSoln res_g_map(nVars, grid, k, N_VGetArrayPointer(res_g), nScalars, nAux, nField);

        DGSoln del_y(nVars, grid, k, N_VGetArrayPointer(delY), nScalars, nAux, nField);

        // Let A be the HDG linear operator solved in solveHDGJac

        // First solve A d = res_g ;
        solveHDGJac(res_g, d);

        // Now A e = v ; Do as a loop over nScalars
        for (Index i = 0; i < nScalars; ++i)
        {
            solveHDGJac(v[i], e[i]);
        }

        // The system is [[A, -V], [W^T, N]] [x; mu] = [r; s]. The first row
        // gives x = d + e mu, and the second row then becomes the Schur
        // complement on the scalars:
        //
        //     (N + W^T e) mu = s - W^T d.
        //
        // N is never inverted on its own, because it can be singular. A
        // differential scalar whose row reads itself only through its own time
        // derivative (an integral controller's dH/dt - E) has alpha on its
        // diagonal and nothing else, so an undamped steady step (alpha = 0)
        // makes N exactly singular. N + W^T e is not: the scalar reaches its
        // row through the transport, by way of v and w. A Woodbury form, which
        // inverts N, would return NaN at alpha = 0, and lose every digit at
        // large finite pseudo-time steps, where N is nearly singular. This form
        // costs the same nScalars + 1 transport solves as one would.
        //
        // d and e[] have zero scalar entries, because solveHDGJac zeroes its
        // output before writing the transport DOFs. So the dot products below
        // see only the transport block of w, and x is the transport part of
        // delY.
        Matrix S(nScalars, nScalars);
        Vector rhs(nScalars);
        for (Index i = 0; i < nScalars; ++i)
        {
            rhs(i) = res_g_map.Scalar(i) - N_VDotProd(w[i], d);
            for (Index j = 0; j < nScalars; ++j)
                S(i, j) = N_global(i, j) + N_VDotProd(w[i], e[j]);
        }
        Vector mu = S.partialPivLu().solve(rhs);

        N_VLinearCombination(nScalars, mu.data(), e, g); // g = e mu
        N_VLinearSum(1.0, d, 1.0, g, delY);              // delY = d + e mu
        del_y.Scalars() = mu;
    }
    else
    {
        solveHDGJac(res_g, delY);
    }
}

// The exact Schur complement onto psi:
//
//     ( B - A2 A^-1 A1 ) dpsi = r2 - A2 A^-1 r1
//     A dx                    = r1 - A1 dpsi
//
// with A the uncoupled transport operator above -- HDG condensation plus the
// scalar bordering.
//
// It costs nField + 1 applications of A^-1, so it is affordable only for a small
// field block, and that is the point of it rather than a defect: SolveJacTests'
// method -- finite-difference the residual, require J dy = g -- extends to the
// coupled system only if an *exact* coupled solve exists. The Jacobian is never
// assembled anywhere in this solver, so a wrong coupling block produces a
// correct answer and a slower Newton, and nothing but this test would ever
// report it. It is also the oracle the iterative path is checked against.
void SystemSolver::solveCoupledJacExact(N_Vector res_g, N_Vector delY)
{
    DGSoln rhs(nVars, grid, k, N_VGetArrayPointer(res_g), nScalars, nAux, nField);
    DGSoln out(nVars, grid, k, N_VGetArrayPointer(delY), nScalars, nAux, nField);

    // A^-1 A1, one transport solve per field DOF, kept because the
    // back-substitution needs the same vectors the Schur complement was built
    // from.
    N_Vector col = workVector(couplingWork.exactCol, delY);
    Matrix S = Matrix::Zero(nField, nField);
    std::vector<N_Vector> &AinvA1 = couplingWork.exactAinvA1;
    AinvA1.resize(nField, nullptr);

    for (Index m = 0; m < nField; ++m)
    {
        workVector(AinvA1[m], delY);
        scatterA1Column(m, col);
        solveTransportJac(col, AinvA1[m]);
        for (Index f = 0; f < nField; ++f)
            S(f, m) = N_VDotProd(a2[f], AinvA1[m]);
    }

    // B densely, through the model's own apply. A model with a structured block
    // overrides applyB rather than exposing the matrix, so this is the only way
    // to ask for its columns -- and nField is small wherever this mode is used.
    Matrix Bdense = Matrix::Zero(nField, nField);
    for (Index m = 0; m < nField; ++m)
    {
        Vector e = Vector::Unit(nField, m), Be = Vector::Zero(nField);
        fieldModel->applyB(Be, e);
        Bdense.col(m) = Be;
    }
    const Matrix Schur = Bdense - S;

    N_Vector Ainv_r1 = workVector(couplingWork.exactAinvR1, delY);
    solveTransportJac(res_g, Ainv_r1);

    Vector r2 = rhs.getField();
    for (Index f = 0; f < nField; ++f)
        r2(f) -= N_VDotProd(a2[f], Ainv_r1);

    // Assign to a Vector before touching it. lu.solve() returns a lazy Solve<>
    // expression with no coefficient accessor, and slicing one compiles and then
    // corrupts the heap -- the afternoon Postprocessing.cpp cost.
    const Vector dpsi = Schur.partialPivLu().solve(r2);

    // dx = A^-1 r1 - sum_m dpsi_m (A^-1 A1)(:, m). solveTransportJac zeroes the
    // whole increment and writes nothing past lambda, so the field entries of
    // every vector in this sum are zero and the assignment below is the only
    // thing that writes them.
    N_VScale(1.0, Ainv_r1, delY);
    for (Index m = 0; m < nField; ++m)
        N_VLinearSum(1.0, delY, -dpsi(m), AinvA1[m], delY);
    out.getField() = dpsi;
}

// See the declaration for the algebra and for why this rather than SOR.
Vector SystemSolver::ironsTuck(const Vector &g, const Vector &delta, const Vector &deltaPrev)
{
    const Vector secant = delta - deltaPrev;

    // Relative, not absolute. The secant is compared against the increments it
    // was differenced from, so this fires when the two increments agree to
    // rounding -- for an affine map, m == 1, a pure translation with no fixed
    // point -- and not merely when both are small, which is the regime the
    // sweep spends its last iterations in. An absolute floor here would
    // reintroduce exactly the scale-dependence that the stopping criterion in
    // solveCoupledJacIterative is written to avoid -- see the note there on
    // `tol * max(1, |g|)`. Written as !(x > y) so a NaN secant takes this branch.
    const double scale = std::max(delta.norm(), deltaPrev.norm());
    if (!(secant.norm() > 1e-12 * scale))
        return g;

    // Only along a direction the two increments agree on. The step is exact
    // when delta = lambda deltaPrev -- the sweep settled into its dominant
    // eigendirection -- and is an extrapolation with no evidence behind it
    // otherwise. A strongly non-normal iteration matrix amplifies and turns an
    // increment before that regime is reached: the theta pinch's adjoint sweep
    // at cj = 0 grows its first increment tenfold at cos = -0.27, while its
    // spectral radius is 0.14. Extrapolating from that pair is what drove that
    // sweep to a backward error of 1e68, where the plain iteration converges in
    // ten sweeps. The divergent couplings this acceleration exists for give
    // pairs with |cos| above 0.99, so they are untouched.
    const double alignment = delta.dot(deltaPrev) / (delta.norm() * deltaPrev.norm());
    if (!(std::abs(alignment) >= 0.9))
        return g;

    const Vector accelerated = g - (delta.dot(secant) / secant.squaredNorm()) * delta;

    // The guard above bounds the denominator relative to the numerator, so this
    // is the residual case -- an overflow in the dot product, or a non-finite g
    // handed in. Returning g is the plain sweep, which the caller may take.
    return accelerated.allFinite() ? accelerated : g;
}

// Block Gauss-Seidel on the coupled Jacobian, Irons-Tuck accelerated:
//
//     A dx^{k+1}   = r1 - A1 dpsi^k
//     B dpsi^{k+1} = r2 - A2 dx^{k+1}
//
// One transport solve and one field solve per sweep, against the exact path's
// nField + 1 transport solves per Jacobian solve.
//
// This is safe in a way a lagged *residual* would not be. The Jacobian is never
// assembled and IDA tolerates an inexact linear solve, so an error here costs
// Newton speed rather than correctness -- which is why Serino et al.'s
// block-triangular preconditioners can drop the Schur complement outright and
// still converge (15-176 FGMRES iterations, in their numbers). Accuracy comes
// from the residual, which is exact.
//
// The plain sweep is nonetheless *divergent* for a realistic coupling --
// rho(M) = 1.611 on RichGeometricDiffusion, and rho is a property of the
// coupling rather than of the time step -- so the accelerator is not a speedup,
// it is what makes the mode usable at all. Where even that is not enough the
// tail escalates to the exact solve.
bool SystemSolver::couplingSweep(N_Vector res_g, N_Vector delY, CouplingOperator const &op)
{
    N_Vector work = workVector(couplingWork.sweepWork, delY);
    Vector dpsi = Vector::Zero(op.n);
    Vector delta = Vector::Zero(op.n), deltaPrev = Vector::Zero(op.n);
    bool haveDeltaPrev = false, converged = false;
    // The run's error weights at the state the Jacobian was built at: the
    // weights IDA's error and Newton tests use (it takes them from
    // getErrorWeights), and those NewtonStep's tests use. See the acceptance
    // test below for why the sweep has to be measured in them.
    N_Vector ewt = workVector(couplingWork.sweepEwt, delY), prevDelY = workVector(couplingWork.sweepPrev, delY),
             change = workVector(couplingWork.sweepChange, delY);
    jacobianErrorWeights(ewt);
    N_VConst(0.0, prevDelY);

    ++fieldSweepSolves;

    for (Index sweep = 0; sweep < fieldSolveMaxSweeps; ++sweep)
    {
        ++fieldSweepIterations;

        // work <- r1 - A1 dpsi, then dx <- A^-1 work. The pair (dx, dpsi) is
        // consistent here and stays so: everything below changes only what the
        // *next* sweep starts from. solveTransportJac zeroes the whole
        // increment (see solveHDGJac), so delY's field entries come back zero
        // regardless of what work's field segment held.
        N_VScale(1.0, res_g, work);
        op.subtractRows(dpsi, work);
        solveTransportJac(work, delY);

        // g <- c0 + L dx, one application of the fixed-point map: at tier 2
        // B^-1 ( r2 - A2 dx ), at tier 1 G' P dx.
        const Vector g = op.affine(delY);

        deltaPrev = delta;
        delta = g - dpsi;

        // The acceptance test is on the UNACCELERATED iterate, and on how far
        // this sweep moved the *whole* increment, transport and field together,
        // in the run's error-weighted RMS norm -- the norm IDA's Newton test is
        // in. Accepting only g keeps the returned pair consistent: dx was solved
        // against the dpsi that produced this g, so row one of the coupled system
        // is off by A1 . delta, which A^-1 carries into the transport block as
        // the size of the next sweep's change. This sweep's change estimates
        // that to within the sweep's contraction factor, 0.1-0.2 on the theta
        // pinch. An extrapolated dpsi would be off by the length of the
        // extrapolation instead, and nothing downstream would report it.
        //
        // **What the test is measured in, and against what, were both settled
        // by what each costs IDA**, on the manufactured theta pinch
        // (ThetaPinchMMSTests.cpp) at 1e-9 / 1e-11 and on ThetaPinchRunTests.cpp's
        // run at 1e-6 / 1e-8:
        //
        // * *In the run's weights, over the whole increment.* A relative 2-norm
        //   test on psi alone leaves an error in the transport block, through
        //   A^-1 A1 delta, that is negligible in the 2-norm and not in IDA's:
        //   sigma and q near the axis sit near zero, so their weights are
        //   ~1/atol. At k = 3 on 8 cells IDA then held order one for more than
        //   20000 steps against the exact solve's 213, and tightening that test
        //   to 1e-11 did not cure it.
        // * *Absolute, and well inside Newton's own tolerance.* IDA estimates
        //   Newton's rate as ||del_m|| / ||del_0|| in this norm and fails a step
        //   above 0.9 (idaNlsConvTest, ida_nls.c), and it accepts a corrector
        //   after one iteration on the strength of the last rate; an error that
        //   is small against a late update, or against the first, is what keeps
        //   both readings honest. At 1e-2 the run test took 658 steps against
        //   the exact solve's 166. A test relative to the increment does not
        //   fix that: at 1e-3 of the increment it lets a first update of size ~2
        //   carry an error of 2e-3, and k = 4 on 8 cells held order one for
        //   29000 steps against 214. At 1e-4 absolute every case measured takes
        //   steps comparable to the exact solve's, and the answers agree.
        // * *...or a millionth of the increment, whichever is larger.* The first
        //   solve of a run is IDACalcIC's first Newton step, at cj ~ 1e9, and
        //   its increment is ~4e8 error-weight units: 1e-4 there is 1e-13 of
        //   it, which twenty sweeps cannot reach, and every such run fell back
        //   to the exact solve exactly once. A relative error of 1e-6 in a
        //   Newton update moves IDA's rate estimate by nothing it can see, and
        //   for any increment below 100 units the absolute bound is the one in
        //   force.
        //
        // isZero(0.0), not the default: Eigen's dummy_precision is ~1e-12, so
        // the bare call would be an absolute magnitude test wearing a degenerate
        // case's clothing. This fires only when the increment is exactly zero.
        constexpr double relativeFloor = 1e-6;
        N_VLinearSum(1.0, delY, -1.0, prevDelY, change);
        op.writeField(delta, change);
        N_VScale(1.0, delY, prevDelY);
        op.writeField(g, delY);
        const double incrementNorm = N_VWrmsNorm(delY, ewt);
        op.writeField(Vector::Zero(op.n), delY); // solveTransportJac leaves it zero; written on acceptance
        const bool accept = delta.isZero(0.0) || N_VWrmsNorm(change, ewt) <=
                                                     std::max(fieldSolveTolerance, relativeFloor * incrementNorm);
        if (accept)
        {
            dpsi = g;
            converged = true;
            break;
        }

        dpsi = haveDeltaPrev ? ironsTuck(g, delta, deltaPrev) : g;
        haveDeltaPrev = true;
    }

    if (converged)
    {
        // At tier 1 the transport increment is the *whole* Newton update -- the
        // field follows it through the next residual's equilibrium solve -- so
        // it is solved once more, against the accepted c, rather than handed
        // back against the c before it. One transport solve. Tier 2 hands IDA
        // the accepted dpsi itself, and does not need it. Without it the
        // theta pinch took 199 steps against the exact solve's 163; with it,
        // 163, in a third fewer sweeps.
        if (!op.inIncrement)
        {
            N_VScale(1.0, res_g, work);
            op.subtractRows(dpsi, work);
            solveTransportJac(work, delY);
        }
        op.writeField(dpsi, delY);
    }
    return converged;
}

// The tier-2 sweep: couplingSweep over dpsi, escalating to the exact Schur
// solve at its cap.
void SystemSolver::solveCoupledJacIterative(N_Vector res_g, N_Vector delY)
{
    if (couplingSweep(res_g, delY, fieldCouplingOperator(res_g)))
        return;

    // Escalate rather than return the last iterate. This sweep used to return
    // it, on the argument that an under-converged Jacobian solve is merely a
    // worse search direction -- true, and still true. What changed is the price of being
    // right: with the escalation in place the iterative mode can no longer be
    // wrong at all, only slower, and that is what makes it a safe default. So
    // there is no longer a reason to hand back a direction we know is bad.
    //
    // **Say the cost arithmetic in full, because the flattering half of it is
    // misleading on its own.** One sweep is one transport solve; the exact Schur
    // complement is nField + 1 of them plus a dense nField^3 factorisation. So
    // the break-even is
    //
    //     #sweeps  <  nField + 1
    //
    // and which side of it a run is on is a property of the coupling. The
    // manufactured fixtures lose: over whole integrations they take 2.0-2.8
    // sweeps a solve against an nField + 1 of 2 to 6. The theta pinch wins: its
    // sweep contracts at 0.10-0.19 and takes ~3.7 a solve whatever nField is, so
    // iterative is 1.5x faster at nField == 12 and 12x at nField == 132. An
    // escalation, though, pays fieldSolveMaxSweeps
    // *plus* the exact solve on top -- which is why the mode is a cost choice,
    // stated here, in the initialize() message and in docs/field_coupling.rst.
    //
    // Counted, not warned: a warning here would fire once per Jacobian solve.
    // The count is reported once per run, in Solver.cpp.
    //
    // solveCoupledJacExact overwrites the whole of delY including the field
    // block, so nothing written above needs undoing.
    ++fieldSweepFallbacks;
    solveCoupledJacExact(res_g, delY);
}

void SystemSolver::jacobianErrorWeights(N_Vector ewt)
{
    N_Vector yAt = N_VMake_Serial(N_VGetLength(ewt), yJacMem, ctx);
    getErrorWeights(yAt, ewt);
    N_VDestroy(yAt);
}

// Tier 2's coupling variable is dpsi: C = A1, c0 = B^-1 r2, L dx = -B^-1 A2 dx.
// `affine` is the arithmetic the sweep has always done, operation for
// operation, which is what keeps a tier-2 run byte identical across the split.
SystemSolver::CouplingOperator SystemSolver::fieldCouplingOperator(N_Vector res_g)
{
    CouplingOperator op;
    op.n = nField;
    const Vector r2 = DGSoln(nVars, grid, k, N_VGetArrayPointer(res_g), nScalars, nAux, nField).getField();
    // B^-1 ( rhs - A2 dx )
    auto map = [this](N_Vector dx, Vector rhs)
    {
        for (Index f = 0; f < nField; ++f)
            rhs(f) -= N_VDotProd(a2[f], dx);
        Vector g(nField);
        fieldModel->solveB(g, rhs);
        return g;
    };
    op.subtractRows = [this](Vector const &c, N_Vector work) { subtractA1Times(c, work); };
    op.affine = [map, r2](N_Vector dx) { return map(dx, r2); };
    op.linear = [map, this](N_Vector dx) { return map(dx, Vector::Zero(nField)); };
    op.constant = [this, r2]()
    {
        Vector g(nField);
        fieldModel->solveB(g, r2);
        return g;
    };
    op.writeField = [this](Vector const &c, N_Vector inc)
    { DGSoln(nVars, grid, k, N_VGetArrayPointer(inc), nScalars, nAux, nField).getField() = c; };
    op.weights = [this](N_Vector ewt)
    { return Vector(DGSoln(nVars, grid, k, N_VGetArrayPointer(ewt), nScalars, nAux, nField).getField()); };
    op.inIncrement = true;
    return op;
}

// Tier 1's is the geometry increment at every physics node: C = A_g, c0 = 0,
// L = G' P. There is no field block to write. With global scalars whose
// constraints read the geometry the scalar rows are coupled too, C's scalar rows
// being their A_g at the basis nodes: there c is the geometry at the physics
// nodes, followed -- under the superconvergent scheme, where those are the star
// nodes -- by the geometry at the basis nodes (ReducedBlocks::couplingPoints).
SystemSolver::CouplingOperator SystemSolver::reducedCouplingOperator()
{
    if (!reducedBlocks.valid)
        throw std::logic_error("A reduced coupled solve was asked for before any Jacobian build at tier 1.");
    CouplingOperator op;
    const Index m = reducedBlocks.nPerCell();
    op.n = nGeom * static_cast<Index>(reducedBlocks.couplingPoints.size());
    const Index nScalarValues = static_cast<Index>(reducedBlocks.scalarAg.cols());
    op.subtractRows = [this, m, nScalarValues](Vector const &c, N_Vector work)
    {
        VectorWrapper w(N_VGetArrayPointer(work), N_VGetLength(work));
        for (Index i = 0; i < nCells; ++i)
            w.segment(i * localDOF, localDOF) -= reducedBlocks.Ag[i] * c.segment(i * m, m);

        // The Dirichlet data, at the two faces that follow the physics points
        // in the coupling variable. Each lands in the cell that owns its face.
        const Index faceAt = nCells * m;
        if (reducedBlocks.boundaryAg[0].size() > 0)
        {
            for (Index e = 0; e < 2; ++e)
            {
                const Index cell = e == 0 ? 0 : nCells - 1;
                w.segment(cell * localDOF, localDOF) -=
                    reducedBlocks.boundaryAg[e] * c.segment(faceAt + e * nGeom, nGeom);
            }
        }

        // And the Neumann and Mixed data, off the same two faces, into the
        // trace rows those ends' rows live in.
        if (reducedBlocks.boundaryTraceAg[0].size() > 0)
        {
            const Index lambdaAt = nCells * localDOF;
            for (Index e = 0; e < 2; ++e)
            {
                const Index face = e == 0 ? 0 : nCells;
                const Vector contribution =
                    reducedBlocks.boundaryTraceAg[e] * c.segment(faceAt + e * nGeom, nGeom);
                for (Index var = 0; var < nVars; ++var)
                    w(lambdaAt + var * (nCells + 1) + face) -= contribution(var);
            }
        }

        if (nScalarValues > 0)
            DGSoln(nVars, grid, k, N_VGetArrayPointer(work), nScalars, nAux, nField).Scalars() -=
                reducedBlocks.scalarAg * c.tail(nScalarValues);
    };
    op.linear = [this](N_Vector dx) { return reducedResponseAt(dx, reducedBlocks.couplingPoints); };
    op.affine = op.linear;
    op.constant = [n = op.n]() { return Vector(Vector::Zero(n)); };
    op.writeField = [](Vector const &, N_Vector) {};
    op.weights = [this](N_Vector) { return reducedBlocks.geometryWeights; };
    op.inIncrement = false;
    return op;
}

Vector SystemSolver::reducedResponse(N_Vector dx)
{
    return reducedResponseAt(dx, reducedBlocks.physicsPoints);
}

// See the declaration. The increment at the basis nodes is exactly the input
// space Solve reads -- the nodal basis makes P a reshaping -- so dp is the
// increment's own coefficients, every component but the scalars, which are no
// part of the input (geometryInputAt).
Vector SystemSolver::reducedResponseAt(N_Vector dx, std::vector<Position> const &points)
{
    const DGSoln view(nVars, grid, k, N_VGetArrayPointer(dx), nScalars, nAux, nField);
    const GlobalState dp = geometryInputAt(view);
    const Eigen::Index nPoints = static_cast<Eigen::Index>(points.size());
    Matrix dg = Matrix::Zero(nGeom, nPoints);
    equilibriumModel->applyResponse(dg, *reducedBlocks.eq, *reducedBlocks.states, dp, reducedBlocks.inputPoints,
                                    reducedBlocks.weights, reducedBlocks.t, points);
    ++reducedResponses;
    return Eigen::Map<const Vector>(dg.data(), dg.size());
}

// GMRES on the coupling variable,
//
//     (I + L A^-1 C) c = c0 + L A^-1 r,     dx = A^-1 (r - C c),
//
// the system the sweep is a fixed-point iteration on, so its residual is
// exactly the change one more sweep would make to c. SPGMR minimises
// ||s1 (b - M x)||_2 and stops below delta; with s1 c's error weights that is
// sqrt(n) times the WRMS norm, and delta is the sweep's test on that part --
// FieldSolveTolerance, or a millionth of the uncoupled c0 + L A^-1 r when that
// is larger. It is the binding part: dx follows from c exactly, its error is
// A^-1 C applied to c's, and the field's weights are the larger (at tier 2
// they are what kept the sweep converging far below its tolerance). No product
// with A, which is never assembled; one transport solve and one application of
// L per iteration, and two transport solves and one L besides. The Krylov
// dimension is FieldSolveMaxSweeps, with up to krylovRestarts restarts.
bool SystemSolver::couplingKrylov(N_Vector res_g, N_Vector delY, CouplingOperator const &op)
{
    constexpr double relativeFloor = 1e-6;
    ++krylovSolves;

    N_Vector ewt = workVector(couplingWork.krylovEwt, delY), work = workVector(couplingWork.krylovWork, delY),
             z = workVector(couplingWork.krylovZ, delY);
    jacobianErrorWeights(ewt);
    const Vector w = op.weights(ewt);

    // b = c0 + L A^-1 r
    solveTransportJac(res_g, z);
    const Vector rhs = op.constant() + op.linear(z);

    N_Vector b = N_VNew_Serial(op.n, ctx), x = N_VClone(b), s = N_VClone(b);
    std::copy(rhs.data(), rhs.data() + op.n, N_VGetArrayPointer(b));
    std::copy(w.data(), w.data() + op.n, N_VGetArrayPointer(s));

    struct Data
    {
        SystemSolver *self;
        CouplingOperator const *op;
        N_Vector work, z;
        std::exception_ptr error;
    } data{this, &op, work, z, nullptr};

    // out = v + L A^-1 C v. A C callback: nothing may unwind through SPGMR, so
    // an exception -- a failed equilibrium solve under the differenced response
    // -- is held and rethrown once SPGMR has returned.
    SUNATimesFn atimes = [](void *p, N_Vector v, N_Vector out) -> int
    {
        auto *d = static_cast<Data *>(p);
        try
        {
            const Index n = static_cast<Index>(N_VGetLength(v));
            const Vector vc = Eigen::Map<const Vector>(N_VGetArrayPointer(v), n);
            N_VConst(0.0, d->work);
            d->op->subtractRows(vc, d->work); // -C v
            d->self->solveTransportJac(d->work, d->z);
            const Vector Lz = d->op->linear(d->z); // -L A^-1 C v
            Eigen::Map<Vector>(N_VGetArrayPointer(out), n) = vc - Lz;
            return 0;
        }
        catch (...)
        {
            d->error = std::current_exception();
            return -1;
        }
    };

    SUNLinearSolver S = SUNLinSol_SPGMR(x, SUN_PREC_NONE, fieldSolveMaxSweeps, ctx);
    SUNLinSol_SPGMRSetMaxRestarts(S, krylovRestarts);
    SUNLinSolSetATimes(S, &data, atimes);
    SUNLinSolSetScalingVectors(S, s, s);
    SUNLinSolInitialize(S);
    SUNLinSolSetZeroGuess(S, SUNTRUE);

    const double target = std::max(fieldSolveTolerance, relativeFloor * N_VWrmsNorm(b, s));
    const double delta = std::sqrt(static_cast<double>(op.n)) * target;
    N_VConst(0.0, x);
    const int flag = op.n > 0 ? SUNLinSolSolve(S, nullptr, x, b, delta) : SUN_SUCCESS;
    krylovIterations += SUNLinSolNumIters(S);
    SUNLinSolFree(S);

    const Vector c = Eigen::Map<const Vector>(N_VGetArrayPointer(x), op.n);
    for (N_Vector v : {b, x, s})
        N_VDestroy(v);

    bool converged = false;
    if (!data.error && flag == SUN_SUCCESS)
    {
        // The pair handed back the way the sweep hands back its own: dx solved
        // against c, and the field from that dx, so the field row holds
        // exactly and row one is off by C times one sweep's change -- the
        // quantity just bounded. At tier 1 there is no field row to write.
        N_VScale(1.0, res_g, work);
        op.subtractRows(c, work);
        solveTransportJac(work, delY);
        if (op.inIncrement)
            op.writeField(op.affine(delY), delY);
        converged = true;
    }

    if (data.error)
        std::rethrow_exception(data.error);
    return converged;
}

// See the declaration. Column j of (I + L A^-1 C) is e_j - L z with
// z = A^-1 (-C e_j); the right-hand side is c0 + L A^-1 r.
void SystemSolver::couplingExact(N_Vector res_g, N_Vector delY, CouplingOperator const &op)
{
    N_Vector work = workVector(couplingWork.genericWork, delY), z = workVector(couplingWork.genericZ, delY);

    Matrix system = Matrix::Identity(op.n, op.n);
    for (Index j = 0; j < op.n; ++j)
    {
        N_VConst(0.0, work);
        op.subtractRows(Vector::Unit(op.n, j), work);
        solveTransportJac(work, z);
        system.col(j) -= op.linear(z);
    }

    solveTransportJac(res_g, z);
    const Vector rhs = op.constant() + op.linear(z);
    // Assigned before use: never slice an Eigen solve() expression.
    const Vector c = system.partialPivLu().solve(rhs);

    N_VScale(1.0, res_g, work);
    op.subtractRows(c, work);
    solveTransportJac(work, delY);
    op.writeField(c, delY);
}

// Tier 2 under FieldSolve = krylov: GMRES over dx with psi eliminated, and the
// exact Schur solve if it does not converge -- the sweep's escalation, so that
// this mode too can only be slower than exact, never less accurate.
void SystemSolver::solveCoupledJacKrylov(N_Vector res_g, N_Vector delY)
{
    if (couplingKrylov(res_g, delY, fieldCouplingOperator(res_g)))
        return;
    ++fieldSweepFallbacks;
    solveCoupledJacExact(res_g, delY);
}

// See the declaration. Tier 1 has no affordable exact solve to escalate to --
// couplingExact costs a transport solve and a response per geometry value at
// every physics node -- so the sweep escalates to GMRES, and GMRES that fails
// is a failed linear solve: IDA cuts its step, KINSOL and the Newton-step loop
// report it. Never an iterate known to be unconverged.
void SystemSolver::solveReducedJac(N_Vector res_g, N_Vector delY)
{
    const CouplingOperator op = reducedCouplingOperator();
    switch (fieldSolveMode)
    {
    case FieldSolveMode::Exact:
        couplingExact(res_g, delY, op);
        return;
    case FieldSolveMode::Iterative:
        if (couplingSweep(res_g, delY, op))
            return;
        ++fieldSweepFallbacks;
        [[fallthrough]];
    case FieldSolveMode::Krylov:
        if (couplingKrylov(res_g, delY, op))
            return;
        throw std::runtime_error(std::format(
            "The reduced coupled Jacobian solve did not converge: GMRES ran {} restarts of {} "
            "iterations without bringing the change below FieldSolveTolerance = {}.",
            krylovRestarts, fieldSolveMaxSweeps, fieldSolveTolerance));
    }
}

// Solve the HDG part of the Jacobian
// NB: This is called repeatedly, *possibly with the same jacobian*
// don't do any matrix re-assembly here
// See the declarations. The loops are written out rather than expressed as an
// Eigen permutation because the band form is not an Eigen matrix and never
// materialises the permutation: this is a gather and a scatter over
// nVars * (nCells + 1) doubles, against a solve that is now O(n * band^2).
void SystemSolver::scatterTraceBlock(manta::BandedMatrix &K, Index cell,
                                     Matrix const &block) const
{
    for (Index varI = 0; varI < nVars; ++varI)
        for (Index varJ = 0; varJ < nVars; ++varJ)
            for (Index a = 0; a < 2; ++a)
                for (Index b = 0; b < 2; ++b)
                    K(traceDoF(cell + a, varI), traceDoF(cell + b, varJ)) +=
                        block(varI * 2 + a, varJ * 2 + b);
}

void SystemSolver::toTraceMajor(Eigen::Ref<const Vector> varMajor,
                                Eigen::Ref<Vector> traceMajor) const
{
    for (Index var = 0; var < nVars; ++var)
        for (Index node = 0; node <= static_cast<Index>(nCells); ++node)
            traceMajor(traceDoF(node, var)) = varMajor(var * (nCells + 1) + node);
}

void SystemSolver::fromTraceMajor(Eigen::Ref<const Vector> traceMajor,
                                  Eigen::Ref<Vector> varMajor) const
{
    for (Index var = 0; var < nVars; ++var)
        for (Index node = 0; node <= static_cast<Index>(nCells); ++node)
            varMajor(var * (nCells + 1) + node) = traceMajor(traceDoF(node, var));
}

// A Dirichlet end contributes an identically zero trace row *and* column to the
// condensed operator -- Hvar's diagonal is set to zero in initialiseMatrices and
// nothing else writes that DOF -- so K is singular by exactly the number of
// Dirichlet boundaries. See CLAUDE.md, which records the same rank deficiency in
// the finite-differenced Jacobian.
//
// The dense FullPivLU absorbed that silently: for a consistent rank-deficient
// system it returns the particular solution with the free components set to
// zero. A banded LU cannot, and should not -- so the constraint that was implicit
// in the decomposition's behaviour is written down instead. `delta lambda = 0` at
// a Dirichlet face is the correct increment: lambda is already at g_D(t) there.
void SystemSolver::imposeDirichletTraceRows(manta::BandedMatrix &K) const
{
    for (Index var = 0; var < nVars; ++var)
    {
        if (problem->isLowerBoundaryDirichlet(var))
            K(traceDoF(0, var), traceDoF(0, var)) = 1.0;
        if (problem->isUpperBoundaryDirichlet(var))
            K(traceDoF(nCells, var), traceDoF(nCells, var)) = 1.0;
    }
}

void SystemSolver::zeroDirichletTraceRows(Eigen::Ref<Vector> traceMajor) const
{
    for (Index var = 0; var < nVars; ++var)
    {
        if (problem->isLowerBoundaryDirichlet(var))
            traceMajor(traceDoF(0, var)) = 0.0;
        if (problem->isUpperBoundaryDirichlet(var))
            traceMajor(traceDoF(nCells, var)) = 0.0;
    }
}

void SystemSolver::solveHDGJac(N_Vector g, N_Vector delY)
{
    // DGsoln object that will map the data from delY
    DGSoln del_y(nVars, grid, k, nScalars, nAux, nField);
#ifdef DEBUG
    // Provide view on g for debugging
    DGSoln gMap(nVars, grid, k, nScalars, nAux, nField);
    assert(static_cast<size_t>(N_VGetLength(g)) == gMap.getDoF());
    gMap.Map(N_VGetArrayPointer(g));
#endif

    assert(static_cast<size_t>(N_VGetLength(delY)) == del_y.getDoF());
    del_y.Map(N_VGetArrayPointer(delY));

    std::vector<VectorWrapper> g1g2g3_cellwise;
    VectorWrapper g4(nullptr, 0);

    // Eigen::Vector wrapper
    VectorWrapper delYVec(N_VGetArrayPointer(delY), N_VGetLength(delY));
    delYVec.setZero();

    K_banded.setZero();

    // Assemble RHS g into cellwise form and solve for SQU blocks
    mapDGtoSundials(g1g2g3_cellwise, g4, N_VGetArrayPointer(g));

    std::vector<Eigen::VectorXd> SQU_f(nCells);
    std::vector<Eigen::MatrixXd> SQU_0(nCells);
    std::vector<Eigen::MatrixXd> K_cell(nCells);
    std::vector<Eigen::VectorXd> CGf(nCells);

    // The two back-substitutions are the expensive part and are cell-independent,
    // so they parallelise; the assembly into K_global below does not, and the two
    // are separate loops for that reason. See the comment there.
    //
    // CGf[i] is computed here rather than in the serial F loop below for the same
    // reason: it is a matrix-vector product per cell, it depends on nothing but
    // this cell, and the loop that consumes it cannot be parallel.
    manta::parallel_for(
        nCells,
        [&](Index i)
        {
            // Interval const& I( grid[ i ] );

            // SQU_f
            Eigen::VectorXd const &g1g2g3 = g1g2g3_cellwise[i];

            SQU_f[i] = MXSolvers[i].solve(g1g2g3);

            // SQU_0
            Eigen::MatrixXd const &CE = CEBlocks[i];
            SQU_0[i] = MXSolvers[i].solve(CE);

            K_cell[i] = H_jac_cellwise[i] - CG_cellwise[i] * SQU_0[i];
            CGf[i] = CG_cellwise[i] * SQU_f[i];
        },
        cellGrain);

    // Serial, and it has to be: lambda lives on cell *faces*, so cell i's 2x2
    // block starts at trace index i and cell i+1's at i+1 -- they overlap in the
    // face they share, and two threads would `+=` into it at once. The work here
    // is 4 * nVars^2 adds per cell against two dense solves above, so nothing is
    // lost by leaving it out of the parallel region.
    // K
    for (Index i = 0; i < nCells; i++)
        scatterTraceBlock(K_banded, i, K_cell[i]);

    imposeDirichletTraceRows(K_banded);

    // Construct the RHS of K Lambda = F
    Eigen::VectorXd F(nVars * (nCells + 1));
    F = g4;
    // Serial for the same reason the K_global assembly above is: cell i writes
    // trace rows i and i+1, so neighbours overlap in the face they share. The
    // product itself was hoisted into the parallel loop; what is left is 2*nVars
    // subtractions per cell.
    for (Index i = 0; i < nCells; i++)
    {
        for (Index var = 0; var < nVars; var++)
        {
            F.block<2, 1>(var * (nCells + 1) + i, 0) -= CGf[i].block(var * 2, 0, 2, 1);
        }
    }

    // Factorise the global matrix and solve for the lambdas of all variables at
    // once, dropping the answer in the memory SUNDIALS reserved for it.
    //
    // Banded rather than dense: see K_banded. The permutation either side is what
    // lets the band form use its own ordering without the solution vector's
    // changing -- F is built above in the DOF layout's var-major order, so it is
    // gathered into trace-major, solved in place, and scattered back.
    Index LambdaOffset = nCells * localDOF;

    toTraceMajor(F, traceRhs);
    zeroDirichletTraceRows(traceRhs);

    if (!K_banded.factorize())
        throw std::runtime_error(
            "solveHDGJac: the condensed trace matrix is singular. The dense "
            "FullPivLU this replaced would have returned something for it.");
    K_banded.solveInPlace(traceRhs);

    auto lambdaOut = delYVec.segment(LambdaOffset, nVars * (nCells + 1));
    fromTraceMajor(traceRhs, lambdaOut);

    /*
     * We really should do something here.
    // If the BCs are Dirichlet, enforce that (Y + delY).lambda( v )[0,N] are the right values
    for ( Index i=0; i < nVars; i++ ) {
    if ( problem->isLowerBoundaryDirichlet( i ) )
    del_y.lambda( i )[ 0 ] = problem->LowerBoundary( i, t ) - y.lambda( i )[ 0 ];
    if ( problem->isUpperBoundaryDirichlet( i ) )
    del_y.lambda( i )[ nCells ] = problem->UpperBoundary( i, t ) - y.lambda( i )[ nCells ];
    }
    */

    // Now find del sigma, del q and del u to eventually find del Y. Cell-
    // independent: iteration i reads lambda and writes only cell i's own
    // sigma/q/u/aux coefficients, which are disjoint blocks of the same vector.
    manta::parallel_for(
        nCells,
        [&](Index i)
    {
        Vector delSQU(nVars * SQU_DOF);

        // Reorganise the data from variable-major to cell-major
        Vector delLambdaCell(2 * nVars);

        for (Index var = 0; var < nVars; var++)
        {
            delLambdaCell.block<2, 1>(2 * var, 0) = delYVec.segment(LambdaOffset + var * (nCells + 1) + i, 2);
        }

        /*
        // Try mapping the memory by using the magic runes (future update)
        Eigen::Map< Vector, 0, Eigen::InnerStride<nCells + 1> >
        delLambdaCell( delYVec.data() + LambdaOffset + i, 2 * nVars, Eigen::InnerStride<nCells + 1> );
        */

        delSQU = SQU_f[i] - SQU_0[i] * delLambdaCell;
        for (Index var = 0; var < nVars; var++)
        {
            del_y.sigma(var).getCoeff(i).second = delSQU.segment(var * S_DOF, S_DOF);
            del_y.q(var).getCoeff(i).second = delSQU.segment(nVars * S_DOF + var * Q_DOF, Q_DOF);
            del_y.u(var).getCoeff(i).second = delSQU.segment(nVars * (S_DOF + Q_DOF) + var * U_DOF, U_DOF);
        }
        for (Index aux = 0; aux < nAux; aux++)
            del_y.Aux(aux).getCoeff(i).second = delSQU.segment(nVars * SQU_DOF + aux * AUX_DOF, AUX_DOF);
    },
        cellGrain);
}

int static_residual(sunrealtype tres, N_Vector Y, N_Vector dYdt, N_Vector resval, void *user_data)
{
    auto system = static_cast<SystemSolver *>(user_data);
    try
    {
        // A state breaching a bound is not evaluated: the physics may not be
        // defined there, and IDA answers a recoverable failure by cutting the
        // step. A no-op for a case that bounds nothing.
        if (system->refuseBreach(Y))
            return 1;
        return system->residual(tres, Y, dYdt, resval);
    }
    catch (std::exception &e)
    {
        std::println("Caught exception : {} ; Retrying. ", e.what());
        return 1;
    }
}

int SystemSolver::residual(sunrealtype tres, N_Vector Y, N_Vector dYdt, N_Vector resval)
{
    ++nResidualEvals;

    DGSoln Y_h(nVars, grid, k, N_VGetArrayPointer(Y), nScalars, nAux, nField);

    // tau at this state, before updateBoundaryConditions reads it into the
    // Dirichlet data. Nothing to do under a Constant scaling, or when the
    // continuation loop is holding tau fixed for the step.
    if (tauFollowsResidual())
        applyResidualTau(faceTau(Y_h, tres));
    // Y_h, not y: y is IDA's accepted solution and this is a trial state, so a
    // datum reading the geometry would be evaluated a Newton step away from
    // where the rest of the row is.
    updateBoundaryConditions(Y_h, tres);

    DGSoln dYdt_h(nVars, grid, k, N_VGetArrayPointer(dYdt), nScalars, nAux, nField);
    DGSoln res(nVars, grid, k, N_VGetArrayPointer(resval), nScalars, nAux, nField);

    VectorWrapper resVec(N_VGetArrayPointer(resval), N_VGetLength(resval));

    resVec.setZero();

    // With the superconvergent scheme the physics is evaluated at the k+2 nodes
    // of the degree-(k+1) basis, with the postprocessed u* standing in for u_h,
    // and the resulting P_{k+1} interpolant is projected onto the P_k test space
    // by A9 instead of by the mass matrix InterpolateOntoBasis applies. Both
    // halves matter: interpolating a non-polynomial into P_k contributes an
    // O(h^(k+1)) consistency error with no orthogonality against the test space,
    // and that alone caps the rate at k+1. See Postprocessing.hpp.
    // physicsNodesAt makes that choice of nodes and fills the geometry.
    PhysicsNodes nodes = physicsNodesAt(Y_h, tres);
    std::vector<Position> const &points = nodes.points;
    GlobalState &states = nodes.states;

    // And the variables' time derivatives, for a source that reads them. Also a
    // no-op -- an empty matrix, costing no allocation and no copy -- unless some
    // variable declares sourceReadsTimeDerivatives. The u row below goes on
    // carrying its own `+ XMats[i] * dYdt` mass term either way; this is the
    // *source's* view of the same vector.
    states.setVariableDot(variableTimeDerivatives(dYdt_h));

    auto values = problem->ComputePhysics(states, points, tres);
    if (fluxBalanceWanted())
        keepFluxSources(Y, dYdt, values[1]);

    assembleTransportResidual(Y_h, dYdt_h, values, res);
    addBoundaryRows(Y_h, tres, res);

    if (nScalars > 0)
    {
        // Sampled once for all the scalars, not once each: evalOnNodes walks
        // every cell and node, and the scalars all see the same state -- with
        // the geometry at the basis nodes, which a constraint integrating over
        // the device reads (a mirror's V').
        const GlobalState scalarStates = scalarStatesAt(Y_h, nodes, tres);
        const GlobalState scalarStates_dt = dYdt_h.evalOnNodes();
        const Vector &weights = integrator.integrationWeights(Y_h.getBasis(), grid);
        const Matrix &phiBoundary = integrator.phiBoundary(Y_h.getBasis(), grid);

        for (Index j = 0; j < nScalars; j++)
            res.Scalar(j) = problem->ScalarG(j, scalarStates, scalarStates_dt, Y_h.getPoints(),
                                             weights, phiBoundary, tres);
    }

    if (fieldModel)
    {
        // Sampled once, like the scalars: every field row sees the same state.
        //
        // On the k+1 basis nodes even under the superconvergent scheme, because
        // `weights` is the interpolatory quadrature of *that* basis and a field
        // row's integrals are taken against it. The star nodes are a device for
        // the transport residual's projection, not a different set of unknowns.
        const GlobalState fieldStates = fieldStatesAt(Y_h, dYdt_h);
        const Vector &weights = integrator.integrationWeights(Y_h.getBasis(), grid);

        Vector fieldRes = Vector::Zero(nField);
        fieldModel->FieldResidual(fieldRes, Vector(Y_h.getField()), Vector(dYdt_h.getField()),
                                  fieldStates, Y_h.getPoints(), weights, tres);
        res.getField() = fieldRes;
    }

    if (resScale != nullptr && fluxSourcesAt(Y))
        fluxSourceNorm = N_VWL2Norm(resval, resScale);

    return 0;
}

// The transport rows of the residual -- the trace rows and every cell's sigma, q,
// u and aux rows -- from physics values already evaluated at the physics nodes.
// Split out of residual() so the discretisation estimate can assemble the same
// rows at a higher degree from values it evaluated itself; residual() is this
// plus the physics call, the scalar rows and the field rows.
void SystemSolver::assembleTransportResidual(DGSoln const &Y_h, DGSoln const &dYdt_h,
                                             PhysicsOutput const &values, DGSoln &res)
{
    const Index physicsDoF = superconvergent ? k + 2 : k + 1;

    std::vector<Values> const &Sigma_vals = values[0];
    std::vector<Values> const &Source_vals = values[1];
    std::vector<Values> const &Aux_vals = values[2];

    // residual.lambda = C*sigma + G*u + H*lambda - L
    for (Index i = 0; i < nCells; i++)
    {
        // C_cellwise * sigma_cellwise
        for (Index var = 0; var < nVars; var++)
        {
            res.lambda(var).segment<2>(i) += Csigma_cellwise[i].block(var * 2, var * (k + 1), 2, k + 1) * Y_h.sigma(var).getCoeff(i).second + Cq_cellwise[i].block(var * 2, var * (k + 1), 2, k + 1) * Y_h.q(var).getCoeff(i).second + G_cellwise[i].block(var * 2, var * (k + 1), 2, k + 1) * Y_h.u(var).getCoeff(i).second + H_cellwise[i].block(2 * var, 2 * var, 2, 2) * Y_h.lambda(var).segment<2>(i) - L_global.segment<2>(var * (nCells + 1) + i);
        }
    }

    for (Index i = 0; i < nCells; i++)
    {
        Eigen::MatrixXd Mass( k + 1, k + 1 );
        Interval I = grid[i];
        y.getBasis().MassMatrix( I, Mass );
        Eigen::VectorXd lamCell(2 * nVars);

        for (Index var = 0; var < nVars; var++)
        {
            auto const &lCell = Y_h.lambda(var);
            lamCell[2 * var] = lCell[i];
            lamCell[2 * var + 1] = lCell[i + 1];
        }

        // length = nVars*(k+1)
        for (Index var = 0; var < nVars; var++)
        {
            // std::function<double(double)> kappaFunc = [=, this, &Y_h](double x)
            // {
            //     State s = Y_h.eval(x);
            //     return problem->SigmaFn(var, s, x, tres);
            // };

            // std::function<double(double)> sourceFunc = [=, this, &Y_h](double x)
            // {
            //     State s = Y_h.eval(x);
            //     return problem->Sources(var, s, x, tres);
            // };
            auto ind = Eigen::seq(i * physicsDoF, (i + 1) * physicsDoF - 1);
            // Evaluate Diffusion Function
            Eigen::VectorXd kappa_cellwise = projectOntoTestSpace(i, I, Sigma_vals[var](ind));

            // Evaluate Source Function
            Eigen::VectorXd S_cellwise = projectOntoTestSpace(i, I, Source_vals[var](ind));

            auto const &lambda = lamCell.segment<2>(2 * var);

            // We should normalise the components of the residual such that the `sigma' component of res
            // has tolerances that are the same as `sigma' itself.
            //
            // For sigma and q, just make the 'sigma-determinitive' equation the sigma component and the same for q.
            // as these equations are proportional to the variables themselves, we are done

            res.sigma(var).getCoeff(i).second = A_cellwise[i].block(var * (k + 1), var * (k + 1), k + 1, k + 1) * Y_h.sigma(var).getCoeff(i).second + kappa_cellwise;

            res.q(var).getCoeff(i).second =
                -A_cellwise[i].block(var * (k + 1), var * (k + 1), k + 1, k + 1) * Y_h.q(var).getCoeff(i).second - B_cellwise[i].transpose().block(var * (k + 1), var * (k + 1), k + 1, k + 1) * Y_h.u(var).getCoeff(i).second + C_cellwise[i].transpose().block(var * (k + 1), var * 2, k + 1, 2) * lambda - RF_cellwise[i].block(var * (k + 1), 0, k + 1, 1);

            // For the 'u' component of the residual, we also have a factor of d/dt. Thus we should multiply this equation by some frequency estimate.
            // For the moment we leave it as it is.
            res.u(var).getCoeff(i).second =
                B_cellwise[i].block(var * (k + 1), var * (k + 1), k + 1, k + 1) * Y_h.sigma(var).getCoeff(i).second + D_cellwise[i].block(var * (k + 1), var * (k + 1), k + 1, k + 1) * Y_h.u(var).getCoeff(i).second + E_cellwise[i].block(var * (k + 1), var * 2, k + 1, 2) * lambda - RF_cellwise[i].block(nVars * (k + 1) + var * (k + 1), 0, k + 1, 1) - S_cellwise + XMats[i].block(var * (k + 1), var * (k + 1), k + 1, k + 1) * dYdt_h.u(var).getCoeff(i).second;
        }
        for (Index aux = 0; aux < nAux; aux++)
        {
            // For the auxiliary variable bits
            // Set (res_aux_i)_j = < G_i, phi_j >
            // so we enforce G = 0 by projection
            auto ind = Eigen::seq(i * physicsDoF, (i + 1) * physicsDoF - 1);
            res.Aux(aux).getCoeff(i).second = projectOntoTestSpace(i, I, Aux_vals[aux](ind));
        }
    }

}

void SystemSolver::explicitTimeDerivative(DGSoln const &Y_h, DGSoln const &dYdt_h, Time tEval, DGSoln &out)
{
    // The residual is a state-linear operator, plus the projected physics
    // outputs, plus boundary terms linear in the boundary data. So its d/dt at
    // fixed state is the same assembly on a zero state, with the physics
    // replaced by its explicit time derivative and the boundary data by its
    // d/dt -- which also keeps the projection, and the superconvergent star
    // nodes, exactly the residual's.
    assembleBoundaryData(Y_h, tEval, true);
    PhysicsNodes nodes = physicsNodesAt(Y_h, tEval);
    nodes.states.setVariableDot(variableTimeDerivatives(dYdt_h));
    auto values = problem->ComputePhysicsTimeDerivatives(nodes.states, nodes.points, tEval);

    std::vector<double> zeroMem(Y_h.getDoF(), 0.0);
    DGSoln zero(nVars, grid, k, zeroMem.data(), nScalars, nAux, nField);
    // `out` arrives zeroed, as residual()'s does: the trace rows accumulate.
    assembleTransportResidual(zero, zero, values, out);
    assembleBoundaryData(Y_h, tEval, false);
    // A general end's rows are not linear in the state, so their d/dt is taken
    // at the state itself rather than read off the zero-state assembly.
    addBoundaryRows(Y_h, tEval, out, true);

    if (nScalars > 0)
    {
        // At fixed state, geometry included: the residual's own scalar states.
        const GlobalState scalarStates = scalarStatesAt(Y_h, nodes, tEval);
        const GlobalState scalarStates_dt = dYdt_h.evalOnNodes();
        const Vector &weights = integrator.integrationWeights(Y_h.getBasis(), grid);
        const Matrix &phiBoundary = integrator.phiBoundary(Y_h.getBasis(), grid);
        for (Index j = 0; j < nScalars; j++)
            out.Scalar(j) = problem->dScalarG_dt(j, scalarStates, scalarStates_dt, Y_h.getPoints(), weights,
                                                 phiBoundary, tEval);
    }

    if (fieldModel)
    {
        const GlobalState fieldStates = fieldStatesAt(Y_h, dYdt_h);
        const Vector &weights = integrator.integrationWeights(Y_h.getBasis(), grid);
        Vector dRdt = Vector::Zero(nField);
        fieldModel->dFieldResidual_dt(dRdt, Vector(Y_h.getField()), Vector(dYdt_h.getField()), fieldStates,
                                      Y_h.getPoints(), weights, tEval);
        out.getField() = dRdt;
    }
}

bool SystemSolver::PhysicsDerivatives::isAt(DGSoln const &Y, Time tEval) const
{
    return valid && t == tEval && state.size() == Y.getDoF() &&
           std::memcmp(state.data(), Y.data(), state.size() * sizeof(double)) == 0;
}

// See the declaration. The reuse is what makes the end-of-run adjoint of a
// steady solve that estimated its objective free of physics calls: the estimate
// built the Jacobian at the converged state, and that is the state this is asked
// about. Anything else -- a time march, whose last build was at one of IDA's
// iterates, or a steady solve that did not estimate -- is evaluated once here, at
// the state and time the adjoint is defined at, exactly as it always has been.
SystemSolver::PhysicsDerivatives &
SystemSolver::adjointDerivativesAt(DGSoln const &Y, DGSoln const &Ydot, Time tEval)
{
    // With a field model the coupling was also differentiated at the build's
    // psi', and with global scalars ScalarGPrime at its state_dot, neither of
    // which the state alone pins.
    const bool sameYdot =
        (!fieldModel && nScalars == 0) ||
        (jacobianDerivatives.stateDot.size() == Ydot.getDoF() &&
                        std::memcmp(jacobianDerivatives.stateDot.data(), Ydot.data(),
                                    jacobianDerivatives.stateDot.size() * sizeof(double)) == 0);
    if (!problem->anySourceReadsTimeDerivatives() && sameYdot &&
        jacobianDerivatives.isAt(Y, tEval))
        return jacobianDerivatives;

    // The nodes, and the geometry on them: with a field model attached a
    // derivative hook reads State::geom just as it does in the forward Jacobian,
    // which is why this is evaluatePhysicsDerivatives' first act too. Without it
    // dSigmaFn_dq on a geometry-dependent case indexes slot 0 of a zero-length
    // vector.
    PhysicsNodes nodes = physicsNodesAt(Y, tEval);

    PhysicsDerivatives &rec = adjointDerivatives;
    const Index derivK = superconvergent ? k + 1 : k;
    rec.dSigma = GlobalDerivativeArray(nVars);
    rec.dSource = GlobalDerivativeArray(nVars);
    rec.dAux = GlobalDerivativeArray(nAux);
    for (Index var = 0; var < nVars; var++)
    {
        rec.dSigma.add(nCells, derivK, nVars, nScalars, nAux);
        rec.dSource.add(nCells, derivK, nVars, nScalars, nAux);
    }
    for (Index aux = 0; aux < nAux; aux++)
        rec.dAux.add(nCells, derivK, nVars, nScalars, nAux);

    problem->ComputePhysicsDerivatives({rec.dSigma, rec.dSource, rec.dAux}, nodes.states,
                                       nodes.points, tEval);
    zeroClampedDerivatives(nodes, rec.dSigma, rec.dSource, rec.dAux);

    // The scalars' first: the field's and tier 1's blocks carry the scalar
    // rows' coupling through the geometry, which is read out of them.
    rec.scalar = {};
    if (nScalars > 0)
    {
        rec.stateDot.assign(Ydot.data(), Ydot.data() + Ydot.getDoF());
        rec.scalar = evaluateScalarCoupling(Y, Ydot, nodes, tEval, &rec.dSource);
    }
    if (fieldModel)
    {
        rec.stateDot.assign(Ydot.data(), Ydot.data() + Ydot.getDoF());
        rec.field = evaluateFieldCoupling(Y, Ydot, nodes, tEval, rec.scalar);
    }
    if (reducedCoupling())
        rec.reduced = buildReducedBlocks(Y, nodes, tEval, rec.scalar);

    rec.state.assign(Y.data(), Y.data() + Y.getDoF());
    rec.t = tEval;
    rec.alpha = 0.0;
    rec.valid = true;
    return rec;
}

// See the declaration.
Vector SystemSolver::objectiveWeights(DGSoln const &state) const
{
    const Index nPer = physicsNodesPerCell();
    Vector w(nCells * nPer);
    for (Index i = 0; i < nCells; ++i)
        w.segment(i * nPer, nPer) = superconvergent ? Vector(postprocessor->starWeights(i))
                                                    : Vector(state.getBasis().getIntegrationWeights(grid[i]));
    return w;
}

double SystemSolver::objectiveValue(AdjointProblem &objective, Index gIndex, DGSoln &state, Time tEval)
{
    if (fieldModel || reducedCoupling())
    {
        PhysicsNodes nodes = physicsNodesAt(state, tEval, false);
        return objective.GFnAtNodes(gIndex, nodes.states, nodes.points, objectiveWeights(state),
                                    physicsNodesPerCell());
    }
    if (superconvergent)
    {
        postprocessor->computeUStar(state);
        return objective.GFn(gIndex, state, *postprocessor);
    }
    return objective.GFn(gIndex, state);
}

std::vector<Vector> SystemSolver::assembleObjectiveGradient(AdjointProblem &objective,
                                                            Index gIndex, DGSoln const &state,
                                                            Time tEval, Vector *dGdmu, Vector *dGdpsi,
                                                            Vector *dGdgeom)
{
    // With the superconvergent scheme the objective is a functional of u*, so
    // dG/dy runs through the reconstruction just as the residual's Jacobian does.
    // physicsNodesAt builds u*, and fills the geometry an objective's dg may read.
    const Index derivK = superconvergent ? k + 1 : k;

    GlobalState dGdvars(grid.getNCells(), derivK, nVars, nScalars, nAux, nGeom);
    PhysicsNodes nodes = physicsNodesAt(state, tEval, false);
    objective.dg(gIndex, dGdvars, nodes.states, nodes.points);
    if (dGdmu != nullptr)
    {
        if (nScalars > 0)
            *dGdmu = dGdvars.Scalars();
        else
            dGdmu->resize(0);
    }

    // dG/dpsi. psi reaches nothing outside the field rows except through the
    // geometry slots, so its explicit share of G = sum_j w_j g(geom(psi, x_j))
    // is sum_j w_j (dg/dgeom)_j . dgeom/dpsi(x_j) -- diag(w), the weights G
    // itself is summed with, at the nodes dg was evaluated on.
    if (dGdgeom != nullptr)
    {
        if (reducedCoupling())
        {
            const Vector w = objectiveWeights(state);
            Matrix const &dgdgeom = dGdvars.GeometryMatrix();
            dGdgeom->resize(dgdgeom.size());
            for (Eigen::Index j = 0; j < dgdgeom.cols(); ++j)
                dGdgeom->segment(j * nGeom, nGeom) = w(j) * dgdgeom.col(j);
        }
        else
            dGdgeom->resize(0);
    }
    if (dGdpsi != nullptr)
    {
        if (fieldModel)
        {
            const Vector psi = state.getField();
            const Vector w = objectiveWeights(state);
            Matrix const &dgdgeom = dGdvars.GeometryMatrix();
            Matrix dgeom = Matrix::Zero(nGeom, nField);
            *dGdpsi = Vector::Zero(nField);
            for (size_t j = 0; j < nodes.points.size(); ++j)
            {
                const Vector slope = dgdgeom.col(static_cast<Index>(j));
                if (slope.squaredNorm() == 0.0)
                    continue;
                dgeom.setZero();
                fieldModel->dGeometry_dpsi(dgeom, psi, nodes.points[j], tEval);
                *dGdpsi += w(static_cast<Index>(j)) * dgeom.transpose() * slope;
            }
        }
        else
            dGdpsi->resize(0);
    }

    Vector dGdu(nVars * (k + 1));
    Vector dGdq(nVars * (k + 1));
    Vector dGdsigma(nVars * (k + 1));
    Vector dGdaux(nAux * (k + 1));

    std::vector<Vector> out;
    out.reserve(nCells);
    for (Index i = 0; i < nCells; ++i)
    {
        out.emplace_back(3 * nVars * (k + 1) + nAux * (k + 1));

        if (superconvergent)
        {
            // The exact derivative of the objective AdjointProblem::GFn's
            // superconvergent form computes, G = b1 . g over the star nodes:
            //
            //     dG/dZ = chain^T diag( dg/dW ) b1
            //
            // with the same chain matrices the residual's Jacobian uses -- V where
            // the field is simply sampled at the star nodes, B12 for the u
            // coefficients, and B11 for the q coefficients' path through u*.
            // Because this is the exact derivative of the reported objective and
            // not merely a consistent discretisation of it, the finite-difference
            // gradient check has nothing to absorb.
            Postprocessor const &pp = *postprocessor;
            const Vector &b1 = pp.starWeights(i);

            out[i].setZero();

            auto dFlux = dGdvars.cellwiseFlux(i);
            auto dDeriv = dGdvars.cellwiseDerivative(i);
            auto dVar = dGdvars.cellwiseVariable(i);

            for (Index var = 0; var < nVars; ++var)
            {
                const Vector w_sigma = dFlux.row(var).transpose().cwiseProduct(b1);
                const Vector w_q = dDeriv.row(var).transpose().cwiseProduct(b1);
                const Vector w_u = dVar.row(var).transpose().cwiseProduct(b1);

                out[i].segment(var * (k + 1), k + 1) = pp.V(i).transpose() * w_sigma;
                out[i].segment(nVars * (k + 1) + var * (k + 1), k + 1) =
                    pp.V(i).transpose() * w_q + pp.B11(i).transpose() * w_u;
                out[i].segment(2 * nVars * (k + 1) + var * (k + 1), k + 1) =
                    pp.B12(i).transpose() * w_u;
            }

            if (nAux > 0)
            {
                auto dAux = dGdvars.cellwiseAux(i);
                for (Index a = 0; a < nAux; ++a)
                    out[i].segment(3 * nVars * (k + 1) + a * (k + 1), k + 1) =
                        pp.V(i).transpose() *
                        Vector(dAux.row(a).transpose().cwiseProduct(b1));
            }
        }
        else
        {
        DerivativeSubVector(0, dGdsigma, dGdvars.cellwiseFlux(i), state, i);
        out[i].block(0, 0, nVars * (k + 1), 1) = dGdsigma;

        DerivativeSubVector(0, dGdq, dGdvars.cellwiseDerivative(i), state, i);
        out[i].block(nVars * (k + 1), 0, nVars * (k + 1), 1) = dGdq;

        DerivativeSubVector(0, dGdu, dGdvars.cellwiseVariable(i), state, i);
        out[i].block(2 * nVars * (k + 1), 0, nVars * (k + 1), 1) = dGdu;


         if (nAux > 0)
         {
             dGdaux_Vec(0, dGdaux, dGdvars.cellwiseAux(i), state, i);
             out[i].block(3 * nVars * (k + 1), 0, nAux * (k + 1), 1) = dGdaux;
         }
        }
    }


    return out;
}

// See the declaration. The transposed twin of assembleCellMatrix, from derivative
// blocks some earlier evaluation left in src.
void SystemSolver::assembleAdjointOperator(PhysicsDerivatives &src)
{
    // Every adjoint path comes through here, the on-demand ones included, so
    // this is the one guard that cannot be routed around. initialize() refuses
    // the configured cases earlier and with more to say.
    if (equilibriumModel && !reducedCoupling())
        throw std::logic_error("No adjoint can be solved with an equilibrium coupled as a black box "
                               "(FieldCoupling = \"consistent\"): it supplies no derivatives through the "
                               "field. Couple it (\"reduced\") or the field model (\"coupled\").");
    if (nScalars > 0 && (fieldModel || equilibriumModel))
        throw std::logic_error(scalarGeometryAdjointRefusal());
    if (problem->boundaryReadsGeometry() && reducedCoupling())
        throw std::logic_error(boundaryGeometryAdjointRefusal());
    if (reducedCoupling() && !src.reduced.valid)
        throw std::logic_error("The derivatives the adjoint operator is assembled from carry no tier-1 "
                               "blocks: whatever recorded them has to build them beside the transport "
                               "derivatives (buildReducedBlocks).");

    // Rebuild rather than grow. Every container filled below is appended to, so
    // a second adjoint solve on one solver used to leave them holding 2 * nCells
    // entries with the stale ones at the front -- which is where every index
    // into them lands. clearCellwiseVecs() carries the same note for the forward
    // containers; these four are its adjoint counterpart.
    adjoint_CEBlocks.clear();
    adjoint_CGBlocks.clear();
    A1_transpose_cellwise.clear();
    A2_transpose_cellwise.clear();
    Ag_transpose_cellwise.clear();
    adjointMXSolvers.resize(nCells);

    // A general end's rows live in neither the static trace blocks nor,
    // reliably, in the forward Jacobian's copies: this function is reached from
    // a fresh adjointDerivativesAt, with no updateMatricesForJacSolve in
    // between, so CG_cellwise and H_jac_cellwise may hold the derivatives of
    // whatever state the last Newton step saw. The rows are therefore applied
    // here, at yJac and jt, the state the rest of this operator is built at.
    // H_cellwise is copied rather than written through: it is the residual's,
    // and the forward path reads it.
    adjoint_H_cellwise.clear();
    if (problem->hasGeneralBoundary())
        adjoint_H_cellwise = H_cellwise;

    GlobalDerivativeArray &dSigma_vals = src.dSigma;
    GlobalDerivativeArray &dSource_vals = src.dSource;
    GlobalDerivativeArray &dAux_vals = src.dAux;

    // M is remade from the derivative blocks rather than read back out of the
    // forward factorisation: that one is of MX at the build's alpha, and the
    // adjoint wants dF/dy at alpha = 0.

    // Serial, unlike its forward twin in updateMatricesForJacSolve, and for a
    // reason that is about this loop rather than about the mathematics: it grows
    // adjoint_CEBlocks and adjoint_CGBlocks with emplace_back, so both the
    // container and the resulting order are shared state. Pre-sizing them and
    // indexing by i would make it parallelisable -- but this runs once per
    // adjoint solve, at the end of a run or when one is asked for, against
    // updateMatricesForJacSolve's once per Newton iteration, so it has never
    // been where the time is.
    for (unsigned int i = 0; i < nCells; i++)
    {
        Eigen::MatrixXd NLq(nVars * (k + 1), nVars * (k + 1));
        Eigen::MatrixXd NLu(nVars * (k + 1), nVars * (k + 1));
        Eigen::MatrixXd Ssig(nVars * (k + 1), nVars * (k + 1));
        Eigen::MatrixXd Sq(nVars * (k + 1), nVars * (k + 1));
        Eigen::MatrixXd Su(nVars * (k + 1), nVars * (k + 1));

        Eigen::MatrixXd Sigma_phi(nVars * (k + 1), nAux * (k + 1));
        Eigen::MatrixXd Sphi(nVars * (k + 1), nAux * (k + 1));

        if (superconvergent)
        {
            // The same blocks updateMatricesForJacSolve builds; M below is their
            // transpose, so keeping the two in step is what keeps the adjoint the
            // adjoint of the residual actually being solved.
            Postprocessor const &pp = *postprocessor;

            NLq.setZero();
            accumulateStarBlocks(NLq, dSigma_vals.Derivative(i), pp.V(i), nVars, nVars, i);
            accumulateStarBlocks(NLq, dSigma_vals.Variable(i), pp.B11(i), nVars, nVars, i);

            NLu.setZero();
            accumulateStarBlocks(NLu, dSigma_vals.Variable(i), pp.B12(i), nVars, nVars, i);

            Ssig.setZero();
            accumulateStarBlocks(Ssig, dSource_vals.Flux(i), pp.V(i), nVars, nVars, i);

            Sq.setZero();
            accumulateStarBlocks(Sq, dSource_vals.Derivative(i), pp.V(i), nVars, nVars, i);
            accumulateStarBlocks(Sq, dSource_vals.Variable(i), pp.B11(i), nVars, nVars, i);

            Su.setZero();
            accumulateStarBlocks(Su, dSource_vals.Variable(i), pp.B12(i), nVars, nVars, i);

            // phi is not reconstructed -- u* stands in for u only -- so both
            // auxiliary columns take the plain evaluation chain A9 diag(dX/dphi) V.
            Sigma_phi.setZero();
            Sphi.setZero();
            if (nAux > 0)
            {
                accumulateStarBlocks(Sigma_phi, dSigma_vals.Aux(i), pp.V(i), nVars, nAux, i);
                accumulateStarBlocks(Sphi, dSource_vals.Aux(i), pp.V(i), nVars, nAux, i);
            }
        }
        else
        {
        // NLq Matrix
        DerivativeSubMatrix(NLq, dSigma_vals.Derivative(i), yJac, i);

        // NLu Matrix
        DerivativeSubMatrix(NLu, dSigma_vals.Variable(i), yJac, i);

        // S_sig Matrix
        DerivativeSubMatrix(Ssig, dSource_vals.Flux(i), yJac, i);

        // S_q Matrix
        DerivativeSubMatrix(Sq, dSource_vals.Derivative(i), yJac, i);

        // S_u Matrix
        DerivativeSubMatrix(Su, dSource_vals.Variable(i), yJac, i);
        }

        // M is the local DG Matrix
        Eigen::MatrixXd M(localDOF, localDOF);
        M.setZero();
        auto A = A_cellwise[i];
        auto B = B_cellwise[i];
        auto D = D_cellwise[i];
        // row1
        M.block(0, 0, nVars * (k + 1), nVars * (k + 1)) = A;
        M.block(0, nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)).setZero() = NLq;
        M.block(0, 2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) = NLu; // NLu added at Jac step

        // row2
        M.block(nVars * (k + 1), 0, nVars * (k + 1), nVars * (k + 1)).setZero();
        M.block(nVars * (k + 1), nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) = -A;
        M.block(nVars * (k + 1), 2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) = -B.transpose();

        // row3
        //
        // -Sq, not +Sq. The u row of the residual is `... - Pi(S)`, so every
        // source derivative enters it negated: assembleCellMatrix writes
        // `MX.block(u, sigma) -= Ssig`, `-= Sq` and `-= Su` in turn, onto a
        // MBlocks whose (u, q) block is identically zero. The two neighbours
        // here carry that minus (`B - Ssig`, `D - Su`) because their MBlocks
        // entries are nonzero and had to be written out; the middle one did not,
        // and lost it.
        //
        // Unreachable by anything in the tree until now, which is why it
        // survived: every adjoint fixture that exists -- AdjointTestProblem, the
        // Python ParametricDiffusion, test_adjoint_aux's case -- has
        // dSources_dq identically zero, so Sq is the zero matrix and its sign
        // does not matter. A case whose source reads q got a silently wrong
        // gradient beside a perfectly good G, exactly the failure mode this
        // function's dSigma/dPhi comment below records. Caught by
        // the_transpose_check_reaches_every_coupled_block, whose fixture has
        // dSources_dq = 0.2.
        M.block(2 * nVars * (k + 1), 0, nVars * (k + 1), nVars * (k + 1)) = B - Ssig;
        M.block(2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) = -Sq;
        M.block(2 * nVars * (k + 1), 2 * nVars * (k + 1), nVars * (k + 1), nVars * (k + 1)) = (D - Su);

        if (nAux > 0)
        {
            // Both auxiliary column blocks, in either discretisation. The
            // dSigma/dPhi one at row 1 was missing entirely: M is zeroed and
            // nothing ever wrote column block 3 of row 1, so whenever the flux
            // depended on an auxiliary variable the matrix stored here was not
            // the transpose of the forward Jacobian that
            // updateMatricesForJacSolve builds (which does write it, above).
            //
            // On the forward side an inconsistent Jacobian only costs Newton
            // iterations. Here it costs correctness: M.transpose() *is* the
            // adjoint operator, so a missing block gives a silently wrong
            // gradient. Nothing caught it because no adjoint test had nAux > 0;
            // python/Tests/test_adjoint_aux.py now does.

            if (superconvergent)
            {
                // Sigma_phi and Sphi already hold their star forms from above;
                // recomputing them here would discard the chain rule.
                Postprocessor const &pp = *postprocessor;
                M.block(0, 3 * nVars * (k + 1), nVars * (k + 1), nAux * (k + 1)) = Sigma_phi;
                M.block(2 * nVars * (k + 1), 3 * nVars * (k + 1), nVars * (k + 1), nAux * (k + 1)) -= Sphi;

                auto auxRows = M.block(3 * nVars * (k + 1), 0, nAux * (k + 1),
                                       (3 * nVars + nAux) * (k + 1));
                auxRows.setZero();
                const Index qBlock = nVars * (k + 1);
                const Index uBlock = 2 * nVars * (k + 1);
                const Index phiBlock = 3 * nVars * (k + 1);

                accumulateStarBlocks(auxRows.middleCols(0, nVars * (k + 1)),
                                     dAux_vals.Flux(i), pp.V(i), nAux, nVars, i);
                accumulateStarBlocks(auxRows.middleCols(qBlock, nVars * (k + 1)),
                                     dAux_vals.Derivative(i), pp.V(i), nAux, nVars, i);
                accumulateStarBlocks(auxRows.middleCols(qBlock, nVars * (k + 1)),
                                     dAux_vals.Variable(i), pp.B11(i), nAux, nVars, i);
                accumulateStarBlocks(auxRows.middleCols(uBlock, nVars * (k + 1)),
                                     dAux_vals.Variable(i), pp.B12(i), nAux, nVars, i);
                accumulateStarBlocks(auxRows.middleCols(phiBlock, nAux * (k + 1)),
                                     dAux_vals.Aux(i), pp.V(i), nAux, nAux, i);
            }
            else
            {
            // dPhi_Mat, not dSourcedPhi_Mat: the residual interpolates the
            // sources onto the basis, so the consistent block is the
            // interpolatory Mass * diag(dX/dphi at the nodes), which is what the
            // forward Jacobian uses. dSourcedPhi_Mat integrates by quadrature
            // and also re-evaluates the physics hooks that
            // ComputePhysicsDerivatives has already batched into dSource_vals.
            dPhi_Mat(Sigma_phi, dSigma_vals.Aux(i), yJac, i);
            M.block(0, 3 * nVars * (k + 1), nVars * (k + 1), nAux * (k + 1)) = Sigma_phi;

            dPhi_Mat(Sphi, dSource_vals.Aux(i), yJac, i);
            M.block(2 * nVars * (k + 1), 3 * nVars * (k + 1), nVars * (k + 1), nAux * (k + 1)) -= Sphi;

            // Set Parts of Matrix due to aux variables

            dAux_Mat(M.block(3 * nVars * (k + 1), 0, nAux * (k + 1), (3 * nVars + nAux) * (k + 1)), dAux_vals, yJac, i);

            // TODO: Consider factorization here (is M sparse enough to warrant a sparse implementation?)
            }
        }

        // Note we save the transpose for adjoints

        Eigen::MatrixXd CE_vec(localDOF, 2 * nVars);
        CE_vec.setZero();
        auto C = C_cellwise[i];
        auto E = E_cellwise[i];
        CE_vec.block(0, 0, nVars * (k + 1), nVars * 2).setZero();
        CE_vec.block(nVars * (k + 1), 0, nVars * (k + 1), nVars * 2) = C.transpose();
        CE_vec.block(2 * nVars * (k + 1), 0, nVars * (k + 1), nVars * 2) = E;
        CE_vec.block(3 * nVars * (k + 1), 0, nAux * (k + 1), nVars * 2).setZero();
        adjoint_CEBlocks.emplace_back(CE_vec.transpose());

        // //[ C 0 G 0 ] (4th index is aux vars)
        auto G = G_cellwise[i];
        Eigen::MatrixXd CG_vec(2 * nVars, localDOF);

        CG_vec.setZero();
        CG_vec.block(0, 0, 2 * nVars, nVars * (k + 1)) = Csigma_cellwise[i];
        CG_vec.block(0, nVars * (k + 1), 2 * nVars, nVars * (k + 1)) = Cq_cellwise[i];
        CG_vec.block(0, 2 * nVars * (k + 1), 2 * nVars, nVars * (k + 1)) = G;

        // The transposed twin of applyBoundaryRowJacobian: a general end whose
        // boundary cell is this one adds its rows' derivatives to CG and to the
        // adjoint's own H before either is transposed. With one cell both ends
        // land here, which is why this is a loop and not an if.
        for (BoundarySide side : {BoundarySide::Lower, BoundarySide::Upper})
            if (problem->hasGeneralBoundary(side) &&
                boundaryFace(side).cell == static_cast<Index>(i))
                addBoundaryRowJacobian(yJac, jt, side, CG_vec, adjoint_H_cellwise[i]);

        adjoint_CGBlocks.emplace_back(CG_vec.transpose());

        adjointMXSolvers[i].compute(M.transpose());
    }

    // no computation of scalars

    // The right-hand-side-independent half of the transposed HDG solve, built
    // once here because the coupled adjoint paths apply A^-T nField + 1 times
    // (exact) or once per sweep (iterative), and every objective shares it.
    factoriseAdjointTrace();

    // ---- the field coupling, transposed.
    //
    // At alpha = 0, because that is what M above is: the block loop builds its
    // rows from A_cellwise / B_cellwise / D_cellwise directly and never adds
    // assembleCellMatrix's alpha-weighted mass term X. So this is dF/dy at
    // alpha = 0 -- the steady adjoint -- and the field blocks have to be the
    // same operator's. B = dRdpsi + alpha dRddpsidt would otherwise carry
    // whichever cj IDA last handed the forward Jacobian, which for a
    // *differential* field DOF is a different matrix entirely, and A2 carries
    // alpha * dRdot for the same reason. Keeping the two in step block for block
    // is the whole discipline of this function; alpha is one of those blocks.
    //
    // From the same evaluation as the transport blocks, applied at alpha = 0
    // through the forward solve's own A1_cellwise, a2 and the model's B. That
    // overwrites the forward Jacobian's, so fieldBlocksHoldAdjoint tells
    // solveJacEq to put them back before the next forward solve uses them.
    if (fieldModel)
    {
        adjoint_field = Vector::Zero(nField);
        applyFieldCoupling(src.field, 0.0);
        fieldBlocksHoldAdjoint = true;
        transposeFieldCoupling();
    }
    else
        adjoint_field.resize(0);

    // ---- tier 1's coupling, transposed: A_g^T materialised beside A1^T and
    // A2^T, and the blocks G'^T is applied at copied out of the record. A_g
    // does not depend on alpha, and the forward solve's blocks are not touched.
    if (reducedCoupling())
    {
        adjointReducedBlocks = src.reduced;
        Ag_transpose_cellwise.reserve(nCells);
        for (Index i = 0; i < nCells; ++i)
            Ag_transpose_cellwise.emplace_back(src.reduced.Ag[i].transpose());
    }
    else
        adjointReducedBlocks = {};

    // ---- the scalar border, at alpha = 0 for the same reason, from the same
    // evaluation, into storage of the adjoint's own: unlike the field blocks the
    // forward solve's v, w and N_global are left alone, so nothing has to put
    // them back.
    if (nScalars > 0)
    {
        if (static_cast<Index>(src.scalar.v.size()) != static_cast<Index>(nCells))
            throw std::logic_error(
                "The derivatives the adjoint operator is assembled from carry no scalar "
                "coupling, so its border would be empty: whatever recorded them has to "
                "evaluate evaluateScalarCoupling beside the transport derivatives.");
        const Index nDoF = y.getDoF();
        adjoint_scalarV.assign(nScalars, Vector::Zero(nDoF));
        adjoint_scalarW.assign(nScalars, Vector::Zero(nDoF));
        adjoint_scalarN = Matrix::Zero(nScalars, nScalars);

        std::vector<DGSoln> v_map, w_map;
        for (Index s = 0; s < nScalars; ++s)
        {
            v_map.emplace_back(nVars, grid, k, adjoint_scalarV[s].data(), nScalars, nAux, nField);
            w_map.emplace_back(nVars, grid, k, adjoint_scalarW[s].data(), nScalars, nAux, nField);
        }
        applyScalarCoupling(src.scalar, 0.0, v_map, w_map, adjoint_scalarN);
    }
    else
    {
        adjoint_scalarV.clear();
        adjoint_scalarW.clear();
        adjoint_scalarN.resize(0, 0);
    }
}

void SystemSolver::initializeMatricesForAdjointSolve(Index gIndex)
{
    assembleAdjointOperator(adjointDerivativesAt(y, dydt, jt));
    G_y = assembleObjectiveGradient(*adjointProblem, gIndex, y, jt, &G_mu, &G_field, &G_geometry);

    initialised = true;
}

void SystemSolver::storeAdjointSolution(Index gIndex, DGSoln const &state, bool operatorAtState)
{
    const bool sameState =
        adjointSolutionState.size() == state.getDoF() &&
        std::memcmp(adjointSolutionState.data(), state.data(),
                    adjointSolutionState.size() * sizeof(double)) == 0;
    if (!sameState)
    {
        adjointSolutions.clear();
        adjointSolutionState.assign(state.data(), state.data() + state.getDoF());
    }
    if (static_cast<Index>(adjointSolutions.size()) <= gIndex)
        adjointSolutions.resize(gIndex + 1);
    adjointSolutions[gIndex] =
        AdjointSolution{adjoint_squ, adjoint_lambdas, adjoint_field, G_y,
                        G_field,     adjoint_mu,      G_mu,          operatorAtState};
}

SystemSolver::AdjointSolution const *SystemSolver::adjointSolution(Index g,
                                                                     DGSoln const &state) const
{
    if (g < 0 || g >= static_cast<Index>(adjointSolutions.size()) || !adjointSolutions[g])
        return nullptr;
    if (adjointSolutionState.size() != state.getDoF() ||
        std::memcmp(adjointSolutionState.data(), state.data(),
                    adjointSolutionState.size() * sizeof(double)) != 0)
        return nullptr;
    return &*adjointSolutions[g];
}

// See the declaration.
void SystemSolver::solveAdjointAt(AdjointProblem &objective, std::vector<Index> const &objectives,
                                  DGSoln const &state)
{
    if (tauScaling != TauScaling::Constant)
        throw std::invalid_argument(
            "The adjoint cannot be solved under tauScaling = \"Diffusive\": tau depends on "
            "the state there, and the adjoint operator carries no d tau / dy.");
    if (!jacobianDerivatives.valid && !adjointDerivatives.valid)
        throw std::logic_error(
            "No Jacobian has been built on this solver, so there is no operator to transpose. "
            "The adjoint is solved from the last build without evaluating the physics; run "
            "the solver first.");

    // The end-of-run adjoint's derivatives when they were taken at this state --
    // which is the state a finished run leaves -- and otherwise the last build's.
    auto sameState = [&state](PhysicsDerivatives const &d)
    {
        return d.valid && d.state.size() == state.getDoF() &&
               std::memcmp(d.state.data(), state.data(), d.state.size() * sizeof(double)) == 0;
    };
    PhysicsDerivatives &src = sameState(adjointDerivatives) || !jacobianDerivatives.valid
                                  ? adjointDerivatives
                                  : jacobianDerivatives;
    const bool operatorAtState = sameState(src);

    for (Index g : objectives)
        if (g < 0 || g >= objective.getNg())
            throw std::out_of_range(std::format(
                "Objective {} requested, but the adjoint problem defines {}.", g,
                objective.getNg()));

    assembleAdjointOperator(src);
    for (Index g : objectives)
    {
        G_y = assembleObjectiveGradient(objective, g, state, src.t, &G_mu, &G_field, &G_geometry);
        solveAdjointState();
        storeAdjointSolution(g, state, operatorAtState);
    }
}

// See the declaration for the signs.
SystemSolver::ObjectiveSensitivity
SystemSolver::objectiveSensitivity(AdjointSolution const &z) const
{
    const Index perCell = superconvergent ? k + 2 : k + 1;
    ObjectiveSensitivity out;
    out.points = superconvergent ? postprocessor->starPoints() : yJac.getPoints();
    out.flux = Matrix::Zero(nVars, nCells * perCell);
    out.sources = Matrix::Zero(nVars, nCells * perCell);

    for (Index i = 0; i < nCells; ++i)
    {
        // The projection projectOntoTestSpace applies to a physics value.
        const Matrix P = superconvergent ? postprocessor->A9(i)
                                         : yJac.getBasis().MassMatrix(grid[i]);
        for (Index var = 0; var < nVars; ++var)
        {
            const Vector zSigma = z.squ[i].segment(var * (k + 1), k + 1);
            const Vector zU = z.squ[i].segment(2 * nVars * (k + 1) + var * (k + 1), k + 1);
            out.flux.block(var, i * perCell, 1, perCell) = -(P.transpose() * zSigma).transpose();
            out.sources.block(var, i * perCell, 1, perCell) = (P.transpose() * zU).transpose();
        }
    }
    return out;
}

// See the declaration. Split out of solveAdjointState so the repeated A^-T
// applications the coupled paths need do not refactorise the trace operator
// once per right-hand side.
void SystemSolver::factoriseAdjointTrace()
{
    adjoint_K_banded.setZero();
    adjoint_SQU_0.assign(nCells, Matrix());

    // Serial: the solve is cell-independent but the K_global accumulation below
    // it is not -- lambda lives on faces, so cell i and cell i+1 both write the
    // trace block they share. Splitting it into a parallel solve and a serial
    // accumulation, the way solveHDGJac does, would work; it has not been done
    // because this runs once per adjoint solve rather than once per Newton
    // iteration.
    for (Index i = 0; i < nCells; i++)
    {
        adjoint_SQU_0[i] = adjointMXSolvers[i].solve(adjoint_CGBlocks[i]);

        // assembleAdjointOperator fills adjoint_H_cellwise only where some end
        // is general; without one this is H_cellwise, as it has always been.
        Matrix const &H = adjoint_H_cellwise.empty() ? H_cellwise[i] : adjoint_H_cellwise[i];
        const Matrix K_cell = H.transpose() - adjoint_CEBlocks[i] * adjoint_SQU_0[i];

        scatterTraceBlock(adjoint_K_banded, i, K_cell);
    }

    // Same rank deficiency as the forward operator, and for the same reason:
    // H_cellwise.transpose() carries the same zeroed Dirichlet diagonal.
    imposeDirichletTraceRows(adjoint_K_banded);

    if (!adjoint_K_banded.factorize())
        throw std::runtime_error(
            "factoriseAdjointTrace: the transposed trace matrix is singular.");
}

// See the declaration: A^-T applied to a cellwise right-hand side.
void SystemSolver::solveTransportAdjoint(std::vector<Vector> const &rhs,
                                         std::vector<Vector> &squOut, Vector &lambdaOut)
{
    std::vector<Vector> SQU_f(nCells);

    // Construct the RHS of K Lambda = F
    Vector F = Vector::Zero(nVars * (nCells + 1));
    for (Index i = 0; i < nCells; i++)
    {
        SQU_f[i] = adjointMXSolvers[i].solve(rhs[i]);

        const Vector CEf = adjoint_CEBlocks[i] * SQU_f[i];
        for (Index var = 0; var < nVars; var++)
            F.segment(var * (nCells + 1) + i, 2) -= CEf.segment(var * 2, 2);
    }

    /*
     * We really should do something here.
    // If the BCs are Dirichlet, enforce that (Y + delY).lambda( v )[0,N] are the right values
    for ( Index i=0; i < nVars; i++ ) {
    if ( problem->isLowerBoundaryDirichlet( i ) )
    del_y.lambda( i )[ 0 ] = problem->LowerBoundary( i, t ) - y.lambda( i )[ 0 ];
    if ( problem->isUpperBoundaryDirichlet( i ) )
    del_y.lambda( i )[ nCells ] = problem->UpperBoundary( i, t ) - y.lambda( i )[ nCells ];
    }
    */

    // Same permutation as the forward solve; see K_banded.
    lambdaOut.resize(nVars * (nCells + 1));
    toTraceMajor(F, traceRhs);
    zeroDirichletTraceRows(traceRhs);
    adjoint_K_banded.solveInPlace(traceRhs);
    fromTraceMajor(traceRhs, lambdaOut);

    // The cellwise part, cell-independent exactly as solveHDGJac's is: iteration
    // i reads lambdaOut and writes only squOut[i], which is pre-sized here rather
    // than grown.
    squOut.assign(nCells, Vector());
    manta::parallel_for(
        nCells,
        [&](Index i)
        {
            // Reorganise the data from variable-major to cell-major
            Vector LambdaCell(2 * nVars);
            for (Index var = 0; var < nVars; var++)
                LambdaCell.segment(2 * var, 2) = lambdaOut.segment(var * (nCells + 1) + i, 2);

            squOut[i] = SQU_f[i] - adjoint_SQU_0[i] * LambdaCell;
        },
        cellGrain);
}

// See the declaration. Materialising both transposes is what lets a test zero
// one of them and require the gradient check to fail; see
// dropping_a_transposed_coupling_block_makes_the_gradient_wrong.
void SystemSolver::transposeFieldCoupling()
{
    const Index cellDOF = static_cast<Index>(localDOF);
    const Index nTransport = static_cast<Index>(nCells) * cellDOF;

    A1_transpose_cellwise.clear();
    A2_transpose_cellwise.clear();
    A1_transpose_cellwise.reserve(nCells);
    A2_transpose_cellwise.reserve(nCells);

    // A1's trace rows, transposed where its cell rows are: a geometry-reading
    // Neumann or Mixed datum's block. Materialised beside the cellwise one, and
    // for the same reason -- a test zeroes it and requires the gradient to go
    // wrong, which is the only thing that can tell a transposed block from a
    // missing one.
    for (Index e = 0; e < 2; ++e)
        A1_trace_transpose[static_cast<size_t>(e)] =
            A1_trace[static_cast<size_t>(e)].size() > 0
                ? Matrix(A1_trace[static_cast<size_t>(e)].transpose())
                : Matrix();

    for (Index f = 0; f < nField; ++f)
    {
        // A2 is stored as a full-length solution vector so that contracting it
        // forwards is one N_VDotProd, but the transposed solve reads it cell by
        // cell and so cannot see anything past the cellwise blocks. Nothing can
        // put something there today -- FieldResidualPrime is handed a
        // GlobalState, which has no trace slot and no scalars
        // (geometryInputAt), and its field entries are B's -- but "nothing can" is
        // exactly the assumption that goes stale silently, and the cost of
        // being wrong is a dropped term in the gradient with a good G. So check.
        const VectorWrapper row(N_VGetArrayPointer(a2[f]), N_VGetLength(a2[f]));
        if (row.size() > nTransport &&
            row.tail(row.size() - nTransport).cwiseAbs().maxCoeff() != 0.0)
            throw std::logic_error(
                "Field residual row " + std::to_string(f) +
                " depends on a trace, scalar or field unknown through A2. The transposed "
                "adjoint solve reads A2 cell by cell and would drop that term silently, "
                "so it is an error rather than an approximation.");
    }

    for (Index i = 0; i < nCells; ++i)
    {
        A1_transpose_cellwise.emplace_back(A1_cellwise[i].transpose());

        Matrix a2Cell(cellDOF, nField);
        for (Index f = 0; f < nField; ++f)
        {
            const VectorWrapper row(N_VGetArrayPointer(a2[f]), N_VGetLength(a2[f]));
            a2Cell.col(f) = row.segment(i * cellDOF, cellDOF);
        }
        A2_transpose_cellwise.emplace_back(std::move(a2Cell));
    }
}

// See the declaration.
std::string SystemSolver::scalarGeometryAdjointRefusal()
{
    return "No adjoint can be solved for a system with global scalars and a field or equilibrium "
           "model: the coupled adjoint solves do not border the scalars, and the bordered one does not "
           "couple the field, so either would drop the share of the gradient that crosses between them "
           "with G itself correct. Run the forward problem, or the adjoint without the scalars or "
           "without the field.";
}

// See the declaration.
std::string SystemSolver::boundaryGeometryAdjointRefusal()
{
    return "No adjoint can be solved for a geometry-reading boundary datum with an equilibrium "
           "coupled through its response (FieldCoupling = \"reduced\"): tier 1's adjoint coupling "
           "variable is the geometry at the physics nodes, cell by cell, and the datum's two faces "
           "are not among them -- the forward solve carries them in a block of their own "
           "(ReducedBlocks::boundaryAg) that the transposed operator has no place for. The "
           "gradient would drop the boundary's share with G itself correct. Couple the field model "
           "instead (FieldCoupling = \"coupled\"), whose adjoint carries it, or run the forward "
           "problem.";
}

// J^T z = dG/dy. Without a field model this is the transposed transport solve
// and nothing else, which is what keeps every existing adjoint run what it was.
void SystemSolver::solveAdjointState()
{
    ++nAdjointSolves;

    // A source of geometry alongside global scalars is refused for the adjoint
    // (initialize, assembleAdjointOperator), so the two borders never meet.
    if (nScalars > 0)
    {
        solveBorderedAdjoint();
        return;
    }

    if (reducedCoupling())
    {
        solveReducedAdjoint();
        return;
    }

    if (!fieldModel)
    {
        solveTransportAdjoint(G_y, adjoint_squ, adjoint_lambdas);
        return;
    }

    switch (fieldSolveMode)
    {
    case FieldSolveMode::Exact:
        solveCoupledAdjointExact();
        return;
    case FieldSolveMode::Iterative:
        solveCoupledAdjointIterative();
        return;
    // Transposed GMRES, escalating to the exact transposed Schur solve as the
    // sweep does.
    case FieldSolveMode::Krylov:
        if (adjointCouplingKrylov(fieldAdjointCouplingOperator()))
            return;
        fieldAdjointFellBack = true;
        logmsg<LOG_LEVEL::WARNING>(
            "The coupled adjoint GMRES did not converge to FieldSolveAdjointTolerance = {:g}; falling "
            "back to the exact transposed Schur solve. The gradient is correct either way.",
            fieldSolveAdjointTolerance);
        solveCoupledAdjointExact();
        return;
    }
}

// See the declaration for the algebra.
void SystemSolver::solveBorderedAdjoint()
{
    // The cell blocks of a full-length vector, as solveTransportAdjoint takes
    // its right-hand side: [sigma | q | u | aux] per cell, localDOF long.
    auto cellBlocks = [&](Vector const &full)
    {
        std::vector<Vector> out(nCells);
        for (Index i = 0; i < nCells; ++i)
            out[i] = full.segment(i * localDOF, localDOF);
        return out;
    };

    // V^T applied to an adjoint state. V is a source coupling, so it lives in
    // the cells' u rows and the trace part of the state never meets it.
    auto applyVT = [&](Index s, std::vector<Vector> const &squ)
    {
        double out = 0.0;
        for (Index i = 0; i < nCells; ++i)
            out += adjoint_scalarV[s].segment(i * localDOF, localDOF).dot(squ[i]);
        return out;
    };

    std::vector<Vector> squ0;
    Vector lam0;
    solveTransportAdjoint(G_y, squ0, lam0);

    std::vector<std::vector<Vector>> squW(nScalars);
    std::vector<Vector> lamW(nScalars);
    for (Index j = 0; j < nScalars; ++j)
        solveTransportAdjoint(cellBlocks(adjoint_scalarW[j]), squW[j], lamW[j]);

    Matrix S = adjoint_scalarN.transpose();
    Vector rhs = G_mu;
    for (Index s = 0; s < nScalars; ++s)
    {
        rhs(s) += applyVT(s, squ0);
        for (Index j = 0; j < nScalars; ++j)
            S(s, j) += applyVT(s, squW[j]);
    }
    adjoint_mu = S.partialPivLu().solve(rhs);

    adjoint_squ = std::move(squ0);
    adjoint_lambdas = std::move(lam0);
    for (Index j = 0; j < nScalars; ++j)
    {
        for (Index i = 0; i < nCells; ++i)
            adjoint_squ[i] -= adjoint_mu(j) * squW[j][i];
        adjoint_lambdas -= adjoint_mu(j) * lamW[j];
    }
}

// The exact transposed Schur complement. See the declaration for the algebra.
void SystemSolver::solveCoupledAdjointExact()
{
    // A^-T G_y, kept because the back-substitution needs it.
    std::vector<Vector> squ0;
    Vector lam0;
    solveTransportAdjoint(G_y, squ0, lam0);

    // A^-T applied to each column of A2^T, one transposed transport solve per
    // field DOF.
    std::vector<std::vector<Vector>> squCol(nField);
    std::vector<Vector> lamCol(nField);
    Matrix S = Matrix::Zero(nField, nField);

    std::vector<Vector> col(nCells);
    for (Index m = 0; m < nField; ++m)
    {
        for (Index i = 0; i < nCells; ++i)
            col[i] = A2_transpose_cellwise[i].col(m);

        solveTransportAdjoint(col, squCol[m], lamCol[m]);

        for (Index i = 0; i < nCells; ++i)
            S.col(m) += A1_transpose_cellwise[i] * squCol[m][i];
        // A1's trace rows pair with the adjoint lambdas this solve returned.
        // See solveTransportAdjoint's declaration: the lambdas leave the solve,
        // they do not enter it, so its right-hand-side contract is untouched.
        S.col(m) += applyA1TraceTranspose(lamCol[m]);
    }

    // B^T densely, through the model's own transposed apply. A model with a
    // structured block overrides applyBTranspose rather than exposing the
    // matrix, so this is the only way to ask for its columns -- and nField is
    // small wherever this mode is used.
    Matrix BT = Matrix::Zero(nField, nField);
    for (Index m = 0; m < nField; ++m)
    {
        Vector e = Vector::Unit(nField, m), BTe = Vector::Zero(nField);
        fieldModel->applyBTranspose(BTe, e);
        BT.col(m) = BTe;
    }
    const Matrix Schur = BT - S;

    Vector r = G_field;
    for (Index i = 0; i < nCells; ++i)
        r -= A1_transpose_cellwise[i] * squ0[i];
    r -= applyA1TraceTranspose(lam0);

    // Assign to a Vector before touching it: lu.solve() returns a lazy Solve<>
    // expression with no coefficient accessor.
    const Vector zpsi = Schur.partialPivLu().solve(r);

    adjoint_squ = squ0;
    adjoint_lambdas = lam0;
    for (Index m = 0; m < nField; ++m)
    {
        for (Index i = 0; i < nCells; ++i)
            adjoint_squ[i] -= zpsi(m) * squCol[m][i];
        adjoint_lambdas -= zpsi(m) * lamCol[m];
    }
    adjoint_field = zpsi;
}

// The transposed block Gauss-Seidel sweep:
//
//     A^T z_x^{n+1}   = G_y    - A2^T z_psi^n
//     B^T z_psi^{n+1} = G_psi  - A1^T z_x^{n+1}
//
// one transposed transport solve and one B^T solve per sweep, against the exact
// path's nField + 1.
//
// Irons-Tuck accelerated, like its forward twin, and for the same reason: the
// transposed iteration has the *same* spectrum -- transposition preserves
// eigenvalues -- but always runs at cj = 0, where rho is largest. It is
// therefore the strictly harder of the two directions, which is also why it has
// its own, larger cap in FieldSolveMaxAdjointSweeps.
//
// The stopping test is a relative *backward error*, not the increment test the
// forward sweep uses. It can be, because the residual of the coupled adjoint
// system at the end of a sweep is available in closed form: row two is zero by
// construction, and row one is
//
//     A^T z_x + A2^T z_psi - G_y = A2^T ( z_psi^{n+1} - z_psi^n )
//
// since z_x was solved against z_psi^n. So ||A2^T dz_psi|| is the exact
// residual of the pair actually returned, and comparing it to ||g|| is the
// standard backward-error test rather than a proxy for one. The degenerate
// g = 0 case needs no clamp: every iterate is zero, the residual is exactly
// zero, and 0 <= tol * 0 holds.
//
// **That derivation is why the accepted iterate is the unaccelerated one.** Row
// two holds exactly only because z_psi^{n+1} came from solveBTranspose against
// this sweep's z_x; returning an extrapolated value instead would leave the pair
// inconsistent by the length of the extrapolation and silently turn an exact
// backward error into a proxy. So the acceleration changes only what the *next*
// sweep starts from, at a cost of one extra sweep to certify -- which is what
// certification always costs.
void SystemSolver::solveCoupledAdjointIterative()
{
    double rhsNorm2 = G_field.squaredNorm();
    for (Index i = 0; i < nCells; ++i)
        rhsNorm2 += G_y[i].squaredNorm();
    const double rhsNorm = std::sqrt(rhsNorm2);

    Vector zpsi = Vector::Zero(nField);
    Vector delta = Vector::Zero(nField), deltaPrev = Vector::Zero(nField);
    bool haveDeltaPrev = false, converged = false;
    std::vector<Vector> rhs(nCells);

    double residualNorm = std::numeric_limits<double>::infinity();

    for (int sweep = 0; sweep < fieldSolveMaxAdjointSweeps; ++sweep)
    {
        ++fieldAdjointSweeps;

        for (Index i = 0; i < nCells; ++i)
            rhs[i] = G_y[i] - A2_transpose_cellwise[i] * zpsi;

        solveTransportAdjoint(rhs, adjoint_squ, adjoint_lambdas);

        Vector r = G_field;
        for (Index i = 0; i < nCells; ++i)
            r -= A1_transpose_cellwise[i] * adjoint_squ[i];
        r -= applyA1TraceTranspose(adjoint_lambdas);

        Vector g(nField);
        fieldModel->solveBTranspose(g, r);

        deltaPrev = delta;
        delta = g - zpsi;

        double residual2 = 0.0;
        for (Index i = 0; i < nCells; ++i)
            residual2 += (A2_transpose_cellwise[i] * delta).squaredNorm();
        residualNorm = std::sqrt(residual2);

        if (residualNorm <= fieldSolveAdjointTolerance * rhsNorm)
        {
            zpsi = g;
            converged = true;
            break;
        }

        zpsi = haveDeltaPrev ? ironsTuck(g, delta, deltaPrev) : g;
        haveDeltaPrev = true;
    }

    if (converged)
    {
        adjoint_field = zpsi;
        return;
    }

    // This used to throw, on the argument that an under-converged adjoint is a
    // wrong gradient beside a correct objective and there is no "close enough"
    // to fall back on. The argument was right and the remedy is now better: the
    // exact transposed Schur solve gives the same guarantee without failing the
    // run. Escalating is strictly stronger than throwing -- the caller gets a
    // correct gradient instead of an exception -- so the exception_ptr guard in
    // Solver.cpp that stops a refusal from eating the forward run's output is
    // now unreachable from this path. Leave it: solveCoupledAdjointExact can
    // still throw out of the field model, and the guard is what keeps a netCDF
    // file from dying with it.
    //
    // solveCoupledAdjointExact overwrites adjoint_squ, adjoint_lambdas *and*
    // adjoint_field, so the sweep's last iterate is discarded rather than blended
    // into the answer.
    //
    // Warned, not counted: unlike the forward Jacobian this runs once per run,
    // so once per occurrence *is* once per run, and the cost of the escalation
    // is worth a line.
    //
    // std::format, not std::to_string: the latter is fixed to six decimals, so a
    // tolerance of 1e-8 prints as "0.000000" and a residual of 3.7e-5 as
    // "0.000037" -- a message about convergence that cannot show the numbers it
    // is about.
    fieldAdjointFellBack = true;
    logmsg<LOG_LEVEL::WARNING>(
        "The coupled adjoint sweep did not converge in {} sweeps (backward error {:g} "
        "against a tolerance of {:g} times a right-hand side of norm {:g}); falling back "
        "to the exact transposed Schur solve, which costs {} transposed transport solves. "
        "The gradient is correct either way. Raise FieldSolveMaxAdjointSweeps to try "
        "longer, or set FieldSolve = exact to skip the sweep.",
        fieldSolveMaxAdjointSweeps, residualNorm, fieldSolveAdjointTolerance, rhsNorm, nField + 1);
    solveCoupledAdjointExact();
}

// ---- the transposed coupled solves; see the declaration for the algebra.

// Tier 2: zeta = B^T z_psi. L^T zeta = -A2^T B^-T zeta, C^T z = A1^T z.
SystemSolver::AdjointCouplingOperator SystemSolver::fieldAdjointCouplingOperator()
{
    AdjointCouplingOperator op;
    op.n = nField;
    op.gc = G_field;
    op.applyLT = [this](Vector const &zeta)
    {
        Vector zpsi(nField);
        fieldModel->solveBTranspose(zpsi, zeta);
        std::vector<Vector> out(nCells);
        for (Index i = 0; i < nCells; ++i)
            out[i] = -(A2_transpose_cellwise[i] * zpsi);
        return out;
    };
    op.applyCT = [this](std::vector<Vector> const &z, Vector const &lambda)
    {
        Vector out = Vector::Zero(nField);
        for (Index i = 0; i < nCells; ++i)
            out += A1_transpose_cellwise[i] * z[i];
        out += applyA1TraceTranspose(lambda);
        return out;
    };
    op.finish = [this](Vector const &zeta)
    {
        adjoint_field.resize(nField);
        fieldModel->solveBTranspose(adjoint_field, zeta);
    };
    return op;
}

// Tier 1: zeta lives on the geometry at the physics nodes. C^T z = A_g^T z,
// cell by cell into that cell's nodes; L^T zeta = P^T G'^T zeta, P^T being the
// nodal input put back into the cells' coefficients -- the nodal basis makes it
// a reshaping, as P is in reducedResponse.
SystemSolver::AdjointCouplingOperator SystemSolver::reducedAdjointCouplingOperator()
{
    ReducedBlocks const &b = adjointReducedBlocks;
    if (!b.valid)
        throw std::logic_error("A reduced adjoint solve was asked for before its operator was assembled.");
    const Index m = b.nPerCell();
    AdjointCouplingOperator op;
    op.n = nCells * m;
    op.gc = G_geometry.size() == op.n ? G_geometry : Vector::Zero(op.n);
    // The lambdas go unread here, and that is the tier-1 adjoint refusal rather
    // than an oversight: this coupling variable is the geometry at the physics
    // nodes, cell by cell, and the two faces the boundary data read are not
    // among them. assembleAdjointOperator refuses boundaryReadsGeometry at this
    // tier for exactly that reason, so nothing reaches here with a face block
    // to transpose. See boundaryGeometryAdjointRefusal.
    op.applyCT = [this, m](std::vector<Vector> const &z, Vector const &)
    {
        Vector out(nCells * m);
        for (Index i = 0; i < nCells; ++i)
            out.segment(i * m, m) = Ag_transpose_cellwise[i] * z[i];
        return out;
    };
    op.applyLT = [this](Vector const &zeta)
    {
        ReducedBlocks const &b = adjointReducedBlocks;
        const Eigen::Index nPoints = static_cast<Eigen::Index>(b.physicsPoints.size());
        const Matrix dg = Eigen::Map<const Matrix>(zeta.data(), nGeom, nPoints);
        GlobalState dp = b.states->zeroedLike();
        equilibriumModel->applyResponseTranspose(dp, *b.eq, *b.states, dg, b.inputPoints, b.weights, b.t,
                                                 b.physicsPoints);
        ++adjointResponses;

        const Index kp = k + 1;
        std::vector<Vector> out(nCells, Vector::Zero(localDOF));
        for (Index i = 0; i < nCells; ++i)
        {
            for (Index v = 0; v < nVars; ++v)
            {
                out[i].segment(v * kp, kp) = dp.Flux().row(v).segment(i * kp, kp).transpose();
                out[i].segment(nVars * kp + v * kp, kp) = dp.Derivative().row(v).segment(i * kp, kp).transpose();
                out[i].segment(2 * nVars * kp + v * kp, kp) = dp.Variable().row(v).segment(i * kp, kp).transpose();
            }
            for (Index a = 0; a < nAux; ++a)
                out[i].segment(3 * nVars * kp + a * kp, kp) = dp.Aux().row(a).segment(i * kp, kp).transpose();
        }
        return out;
    };
    op.finish = [](Vector const &) {};
    return op;
}

namespace
{
double cellwiseNorm2(std::vector<Vector> const &v)
{
    double out = 0.0;
    for (Vector const &c : v)
        out += c.squaredNorm();
    return out;
}

std::vector<Vector> cellwiseSum(std::vector<Vector> const &a, std::vector<Vector> const &b)
{
    std::vector<Vector> out(a.size());
    for (size_t i = 0; i < a.size(); ++i)
        out[i] = a[i] + b[i];
    return out;
}
} // namespace

// solveCoupledAdjointIterative's sweep on zeta, with the same backward-error
// test, and for the same reason the accepted zeta is the unaccelerated one:
// row two then holds exactly, and row one's residual is L^T (zeta_prev - zeta),
// which is what is measured.
bool SystemSolver::adjointCouplingSweep(AdjointCouplingOperator const &op)
{
    const double rhsNorm = std::sqrt(cellwiseNorm2(G_y) + op.gc.squaredNorm());
    Vector zeta = Vector::Zero(op.n);
    Vector delta = Vector::Zero(op.n), deltaPrev = Vector::Zero(op.n);
    bool haveDeltaPrev = false;

    for (int sweep = 0; sweep < fieldSolveMaxAdjointSweeps; ++sweep)
    {
        ++fieldAdjointSweeps;

        solveTransportAdjoint(sweep == 0 ? G_y : cellwiseSum(G_y, op.applyLT(zeta)), adjoint_squ,
                              adjoint_lambdas);
        const Vector g = op.gc - op.applyCT(adjoint_squ, adjoint_lambdas);

        deltaPrev = delta;
        delta = g - zeta;
        const double residualNorm = std::sqrt(cellwiseNorm2(op.applyLT(delta)));
        if (residualNorm <= fieldSolveAdjointTolerance * rhsNorm)
        {
            op.finish(g);
            return true;
        }

        zeta = haveDeltaPrev ? ironsTuck(g, delta, deltaPrev) : g;
        haveDeltaPrev = true;
    }
    return false;
}

// GMRES (SPGMR) on zeta, unscaled: its residual is row two's residual of the
// pair (z, zeta) with z = A^-T (g_x + L^T zeta), and row one's is exactly zero,
// so stopping it at FieldSolveAdjointTolerance times the whole right-hand
// side's norm is the sweep's backward-error test.
bool SystemSolver::adjointCouplingKrylov(AdjointCouplingOperator const &op)
{
    const double rhsNorm = std::sqrt(cellwiseNorm2(G_y) + op.gc.squaredNorm());

    std::vector<Vector> squ0;
    Vector lam0;
    solveTransportAdjoint(G_y, squ0, lam0);
    const Vector rhs = op.gc - op.applyCT(squ0, lam0);

    N_Vector b = N_VNew_Serial(op.n, ctx), x = N_VClone(b);
    std::copy(rhs.data(), rhs.data() + op.n, N_VGetArrayPointer(b));

    struct Data
    {
        SystemSolver *self;
        AdjointCouplingOperator const *op;
        std::exception_ptr error;
    } data{this, &op, nullptr};

    // out = v + C^T A^-T L^T v. As in couplingKrylov, nothing may unwind
    // through SPGMR.
    SUNATimesFn atimes = [](void *p, N_Vector v, N_Vector out) -> int
    {
        auto *d = static_cast<Data *>(p);
        try
        {
            const Index n = static_cast<Index>(N_VGetLength(v));
            const Vector vc = Eigen::Map<const Vector>(N_VGetArrayPointer(v), n);
            std::vector<Vector> squ;
            Vector lam;
            d->self->solveTransportAdjoint(d->op->applyLT(vc), squ, lam);
            Eigen::Map<Vector>(N_VGetArrayPointer(out), n) = vc + d->op->applyCT(squ, lam);
            return 0;
        }
        catch (...)
        {
            d->error = std::current_exception();
            return -1;
        }
    };

    SUNLinearSolver S = SUNLinSol_SPGMR(x, SUN_PREC_NONE, fieldSolveMaxAdjointSweeps, ctx);
    SUNLinSol_SPGMRSetMaxRestarts(S, krylovRestarts);
    SUNLinSolSetATimes(S, &data, atimes);
    SUNLinSolInitialize(S);
    SUNLinSolSetZeroGuess(S, SUNTRUE);
    N_VConst(0.0, x);
    const int flag =
        op.n > 0 ? SUNLinSolSolve(S, nullptr, x, b, fieldSolveAdjointTolerance * rhsNorm) : SUN_SUCCESS;
    adjointKrylovIterations += SUNLinSolNumIters(S);
    SUNLinSolFree(S);

    const Vector zeta = Eigen::Map<const Vector>(N_VGetArrayPointer(x), op.n);
    N_VDestroy(b);
    N_VDestroy(x);
    if (data.error)
        std::rethrow_exception(data.error);
    if (flag != SUN_SUCCESS)
        return false;

    solveTransportAdjoint(op.n > 0 ? cellwiseSum(G_y, op.applyLT(zeta)) : G_y, adjoint_squ, adjoint_lambdas);
    op.finish(zeta);
    return true;
}

// See the declaration. Column j of (I + C^T A^-T L^T) is e_j + C^T A^-T L^T e_j.
void SystemSolver::adjointCouplingExact(AdjointCouplingOperator const &op)
{
    std::vector<Vector> squ;
    Vector lam;
    Matrix S = Matrix::Identity(op.n, op.n);
    for (Index j = 0; j < op.n; ++j)
    {
        solveTransportAdjoint(op.applyLT(Vector::Unit(op.n, j)), squ, lam);
        S.col(j) += op.applyCT(squ, lam);
    }
    solveTransportAdjoint(G_y, squ, lam);
    const Vector rhs = op.gc - op.applyCT(squ, lam);
    // Assigned before use: never slice an Eigen solve() expression.
    const Vector zeta = S.partialPivLu().solve(rhs);

    solveTransportAdjoint(op.n > 0 ? cellwiseSum(G_y, op.applyLT(zeta)) : G_y, adjoint_squ, adjoint_lambdas);
    op.finish(zeta);
}

// See the declaration. The escalations are the forward solve's, with one more
// at the end: an adjoint runs once per objective, where a failed solve would be
// a wrong gradient beside a good G, so the exact solve stands behind GMRES here
// where the forward solve throws instead.
void SystemSolver::solveReducedAdjoint()
{
    const AdjointCouplingOperator op = reducedAdjointCouplingOperator();
    switch (fieldSolveMode)
    {
    case FieldSolveMode::Exact:
        adjointCouplingExact(op);
        return;
    case FieldSolveMode::Iterative:
        if (adjointCouplingSweep(op))
            return;
        [[fallthrough]];
    case FieldSolveMode::Krylov:
        if (adjointCouplingKrylov(op))
            return;
        fieldAdjointFellBack = true;
        logmsg<LOG_LEVEL::WARNING>(
            "The reduced adjoint did not converge to FieldSolveAdjointTolerance = {:g}; falling back to "
            "the exact transposed solve, at {} transposed transport solves. The gradient is correct "
            "either way.",
            fieldSolveAdjointTolerance, op.n + 2);
        adjointCouplingExact(op);
        return;
    }
}

SystemSolver::ObjectiveEstimate SystemSolver::estimateObjective()
{
    return estimateObjective(t0);
}

SystemSolver::ObjectiveEstimate SystemSolver::estimateObjective(Time tEst)
{
    ObjectiveEstimate out;
    if (adjointProblem == nullptr)
        return out;   // valid stays false: there is no objective to estimate

    const Index ng = adjointProblem->getNg();
    out.value.setZero(ng);
    out.corrected.setZero(ng);
    out.uncertainty.setZero(ng);

    // Restored on the way out. alpha and the factorised MX blocks belong to
    // whatever is driving the solver -- a continuation step, or IDA -- and this
    // is meant to be callable from inside that without disturbing it.
    const double alphaOnEntry = alpha;

    N_Vector zeroDeriv = N_VClone(Y);
    N_Vector F = N_VClone(Y);
    N_Vector delta = N_VClone(Y);
    N_VConst(0.0, zeroDeriv);

    // alpha = 0 is the steady operator dF/dy, with no mass term. That is the
    // right one whatever the solve was damped with: the fixed point being
    // extrapolated to is a steady state, not the end of a pseudo-time step.
    setAlpha(0.0);
    setJacTime(tEst);
    setJacEvalY(Y, zeroDeriv);
    updateMatricesForJacSolve();
    residual(tEst, Y, zeroDeriv, F);
    allocateSteadyScratch(); // resScale: a time march has not filled it
    out.residualNorm = N_VWL2Norm(F, resScale);
    solveJacEq(F, delta);

    double const *deltaData = N_VGetArrayPointer(delta);
    // The scalars' part of the correction, which an objective reading them sees
    // through G_mu just as it sees the cells' part through G_y.
    DGSoln deltaMap(nVars, grid, k, N_VGetArrayPointer(delta), nScalars, nAux, nField);
    const Vector deltaMu = nScalars > 0 ? Vector(deltaMap.Scalars()) : Vector();
    // ...and the field's, which an objective reading geometry sees through G_field.
    const Vector deltaPsi = nField > 0 ? Vector(deltaMap.getField()) : Vector();
    // ...and at tier 1 the geometry's, G' P delta from the build just made,
    // which such an objective sees through G_geometry. One applyResponse.
    const Vector deltaGeom = reducedCoupling() ? reducedResponse(delta) : Vector();
    double deltaNorm = deltaMu.squaredNorm() + deltaPsi.squaredNorm() + deltaGeom.squaredNorm();
    for (Index i = 0; i < static_cast<Index>(nCells); ++i)
        for (Index j = 0; j < static_cast<Index>(localDOF); ++j)
        {
            const double d = deltaData[i * localDOF + j];
            deltaNorm += d * d;
        }
    deltaNorm = std::sqrt(deltaNorm);

    for (Index g = 0; g < ng; ++g)
    {
        // y, not yJac: y maps Y, the state the solve is actually in. yJac does not
        // catch up until the end of integrate(), so reading it here would report
        // the objective at the initial condition.
        out.value(g) = objectiveValue(*adjointProblem, g, y, jt);

        // dG/dy for this objective, from its dg alone: the Jacobian built above
        // is the only one this needs, and it is not transposed.
        Vector Gmu, Gpsi, Ggeom;
        const std::vector<Vector> Gy =
            assembleObjectiveGradient(*adjointProblem, g, y, jt, &Gmu, &Gpsi, &Ggeom);

        double dot = nScalars > 0 ? Gmu.dot(deltaMu) : 0.0;
        double dGdyNorm = nScalars > 0 ? Gmu.squaredNorm() : 0.0;
        if (nField > 0)
        {
            dot += Gpsi.dot(deltaPsi);
            dGdyNorm += Gpsi.squaredNorm();
        }
        if (reducedCoupling())
        {
            dot += Ggeom.dot(deltaGeom);
            dGdyNorm += Ggeom.squaredNorm();
        }
        for (Index i = 0; i < static_cast<Index>(nCells); ++i)
            for (Index j = 0; j < static_cast<Index>(localDOF); ++j)
            {
                const double gy = Gy[i](j);
                const double d = deltaData[i * localDOF + j];
                dot += gy * d;
                dGdyNorm += gy * gy;
            }
        dGdyNorm = std::sqrt(dGdyNorm);

        // Newton takes y to y - J^-1 F, so the change in G is -(dG/dy).delta.
        out.corrected(g) = out.value(g) - dot;
        out.uncertainty(g) = dGdyNorm * deltaNorm;
    }

    out.valid = true;

    // Its algebraic part is the correction just solved for, the number
    // `corrected` subtracts, so the two estimates add.
    if (estimateDiscretisation)
    {
        DGSoln deltaH(nVars, grid, k, N_VGetArrayPointer(delta), nScalars, nAux, nField);
        out.discretisation = estimateDiscretisationError(*adjointProblem, y, deltaH, tEst);
    }

    N_VDestroy(zeroDeriv);
    N_VDestroy(F);
    N_VDestroy(delta);
    setAlpha(alphaOnEntry);
    return out;
}

void SystemSolver::computeAdjointGradients()
{
    // A spatial parameter takes its own value at every physics node -- the k+2
    // star nodes per cell with the superconvergent scheme, the k+1 basis nodes
    // otherwise -- so each objective owns one row per node, and each column is
    // one parameter field.
    if (adjointProblem->areParametersSpatial())
        G_p.resize(adjointProblem->getNg() * nCells * physicsNodesPerCell(),
                   adjointProblem->getNp());
    else 
        G_p.resize(adjointProblem->getNg(), adjointProblem->getNp());

    G_p.setZero();
    
    // The gradient is dG/dp = dG/dp|explicit - z^T dF/dp, and with a field model
    // attached both halves of z exist: dF/dp splits as ( F_p ; dR/dp ), the
    // second being AdjointProblem::dFieldResidual_dp, contracted with z_psi at
    // the end of accumulateAdjointGradients. A parameter the field rows do not
    // read still reaches the gradient through the coupling, by way of z_x, which
    // solveAdjointState has already solved coupled.
    //
    //Index np = adjointProblem->areParametersSpatial() ? np_internal * nCells * (k + 1) + adjointProblem->getNpBoundary() : adjointProblem->getNp();
    // One adjoint state per objective, and the loop has to be outside pIndex for
    // that reason: adjoint_squ is what solveAdjointState leaves behind, and it is
    // the adjoint of *one* objective. Solving once and reusing it across the gIndex
    // loop below gave every objective the first one's gradient -- on a case whose
    // second objective is four times its first, both rows of G_p came back
    // identical, and a finite difference put the second out by exactly that factor
    // of four.
    //
    // dF/dp does not depend on the objective either, so the adjoint problem is
    // asked for it once, here, and every objective's accumulation reads the
    // same set. It used to be evaluated inside the loop, once per objective, on
    // the reasoning that caching F_p would cost np * nCells * localDOF. But what
    // is cached is the raw nodal derivatives, which one iteration allocated in
    // full anyway -- holding them across the loop costs no more memory than a
    // single pass -- while F_p itself is still built a cell at a time below.
    // The factor of ng it saved nothing on was real: a case whose dF/dp is a
    // reverse-mode Jacobian through a drift-kinetic solve, with 91 objectives
    // (an objective plus a pressure and a bootstrap current at each of 45
    // nodes), made 91 identical evaluations of it per gradient, which on
    // production resolution did not finish in four hours.
    //
    // The operator is the same for every objective, so it is assembled once:
    // from the last Jacobian build when that was taken at this state, which a
    // steady solve that estimated its objective leaves behind, and from one
    // evaluation here otherwise.
    assembleAdjointOperator(adjointDerivativesAt(y, dydt, jt));
    initialised = true;
    AdjointParameterDerivatives dFdp = adjointParameterDerivatives();
    for (Index gIndex = 0; gIndex < adjointProblem->getNg(); ++gIndex)
    {
        G_y = assembleObjectiveGradient(*adjointProblem, gIndex, y, jt, &G_mu, &G_field, &G_geometry);
        solveAdjointState();
        storeAdjointSolution(gIndex, y, true);
        accumulateAdjointGradients(gIndex, dFdp);
    }
}

SystemSolver::AdjointParameterDerivatives SystemSolver::adjointParameterDerivatives()
{
    // dF/dp is evaluated at the same state, and with the same geometry, as the
    // residual it differentiates: dSigmaFn_dp on a geometry-dependent case reads
    // State::geom exactly as SigmaFn does. Without the geometry the adjoint's F_p
    // is the derivative of a different function from the one the solver
    // converged, and the symptom is a plausible wrong gradient beside a correct G.
    AdjointParameterDerivatives dFdp{physicsNodesAt(y, jt), GlobalDerivativeArray(nVars),
                                     GlobalDerivativeArray(nVars), GlobalDerivativeArray(nAux), {}, {}};
    std::vector<Position> const &points = dFdp.nodes.points;
    GlobalState const &states = dFdp.nodes.states;

    const Index derivK = superconvergent ? k + 1 : k;

    const Index np_internal = adjointProblem->getNpInternal();
    logmsg<LOG_LEVEL::INFO>("Computing adjoints for {} parameters.", adjointProblem->getNp());
    for (Index var = 0; var < nVars; var++)
    {
        dFdp.dSigmadp.add(nCells, derivK, np_internal, nScalars, np_internal);
        dFdp.dSourcedp.add(nCells, derivK, np_internal, nScalars, np_internal);
    }
    for (Index aux = 0; aux < nAux; aux++)
    {
        dFdp.dAuxdp.add(nCells, derivK, np_internal, nScalars, np_internal);
    }
    adjointProblem->ComputePhysicsDerivatives({dFdp.dSigmadp, dFdp.dSourcedp, dFdp.dAuxdp},
                                              states, points);

    const bool spatial = adjointProblem->areParametersSpatial();
    const Index np = adjointProblem->getNp();
    const Index cols = spatial ? nCells * physicsNodesPerCell() : 1;

    // The scalar rows' dG_s/dp. Those rows are ScalarG itself, evaluated as the
    // residual evaluates it, so dG_s/dp takes the same arguments.
    if (nScalars > 0)
    {
        const GlobalState scalarStates = y.evalOnNodes();
        const GlobalState scalarStates_dt = dydt.evalOnNodes();
        const Vector &weights = integrator.integrationWeights(y.getBasis(), grid);
        const Matrix &phiBoundary = integrator.phiBoundary(y.getBasis(), grid);

        for (Index s = 0; s < nScalars; ++s)
        {
            Matrix dGsdp = adjointProblem->dScalarG_dp(s, scalarStates, scalarStates_dt, y.getPoints(),
                                                       weights, phiBoundary, jt);
            if (dGsdp.rows() != np || dGsdp.cols() != cols)
                throw std::runtime_error(
                    "Adjoint hook \"dScalarG_dp\" returned a (" + std::to_string(dGsdp.rows()) +
                    ", " + std::to_string(dGsdp.cols()) + ") array for scalar " +
                    std::to_string(s) + "; it must be (np, " +
                    (spatial ? "nPoints" : "1") + ") = (" + std::to_string(np) + ", " +
                    std::to_string(cols) + ")" +
                    (spatial ? ", one column per physics node" : ", or a length-np vector") + ".");
            dFdp.dScalarGdp.push_back(std::move(dGsdp));
        }
    }

    // The field rows' dR/dp, the same way. An empty matrix is the default and
    // means the row does not read the parameters. Only with the field's unknowns
    // in the state: an equilibrium model's own parameters are its response's
    // business.
    if (fieldModel)
    {
        const GlobalState fieldStates = fieldStatesAt(y, dydt);
        const Vector &weights = integrator.integrationWeights(y.getBasis(), grid);
        const Vector psi = y.getField(), dpsidt = dydt.getField();

        for (Index f = 0; f < nField; ++f)
        {
            Matrix dRdp =
                adjointProblem->dFieldResidual_dp(f, psi, dpsidt, fieldStates, y.getPoints(), weights, jt);
            if (dRdp.size() != 0 && (dRdp.rows() != np || dRdp.cols() != cols))
                throw std::runtime_error(
                    "Adjoint hook \"dFieldResidual_dp\" returned a (" + std::to_string(dRdp.rows()) + ", " +
                    std::to_string(dRdp.cols()) + ") array for field row " + std::to_string(f) +
                    "; it must be (np, " + (spatial ? "nPoints" : "1") + ") = (" + std::to_string(np) + ", " +
                    std::to_string(cols) + "), or empty if the row does not read the parameters.");
            dFdp.dFieldRdp.push_back(std::move(dRdp));
        }
    }
    return dFdp;
}

void SystemSolver::accumulateAdjointGradients(Index gIndex)
{
    AdjointParameterDerivatives dFdp = adjointParameterDerivatives();
    accumulateAdjointGradients(gIndex, dFdp);
}

// One objective's contribution to G_p, at the adjoint state solveAdjointState
// has already left in adjoint_squ.
//
// Split out of the loop above rather than inlined into it because the two halves
// have different preconditions: this one requires the adjoint *matrices* to be
// the ones its caller wants, and initializeMatricesForAdjointSolve rebuilds them
// from scratch. A test that zeroes a transposed coupling block to check the
// block is read at all -- which is the only thing standing between a wrong
// gradient and a silently plausible one, see
// field_adjoint_tests/dropping_a_transposed_coupling_block_makes_the_gradient_wrong
// -- cannot do that through computeAdjointGradients(), because the rebuild
// happens after the zeroing and undoes it. With the accumulation callable on its
// own the sequence is init, zero, solve, accumulate, and the block stays zeroed.
void SystemSolver::accumulateAdjointGradients(Index gIndex, AdjointParameterDerivatives &dFdp)
{
    GlobalDerivativeArray &dSigmadp = dFdp.dSigmadp;
    GlobalDerivativeArray &dSourcedp = dFdp.dSourcedp;
    GlobalDerivativeArray &dAuxdp = dFdp.dAuxdp;

    // The explicit half, dG/dp|explicit, seeded here rather than for every
    // objective before the loop. An objective owns its own rows of G_p and
    // nothing else writes them, so seeding and subtracting in one place makes
    // this idempotent -- call it twice and row gIndex is the same both times --
    // which is what lets it be called on its own at all. It reads y and the
    // objective, neither of which initializeMatricesForAdjointSolve touches.
    //
    // With the superconvergent scheme it is the derivative of the u*-based
    // objective, on the star nodes physicsNodesAt has just reconstructed u* for.
    const bool spatial = adjointProblem->areParametersSpatial();
    const Index nPhys = physicsNodesPerCell();
    const Index nPoints = nCells * nPhys;
    // With a field model, on the solver's own geometry-filled states: the
    // y-based forms evaluate the objective on states with no geometry rows, and
    // one that reads geometry would read past them.
    Matrix dGdp;
    if (fieldModel || reducedCoupling())
    {
        PhysicsNodes const &nodes = dFdp.nodes;
        dGdp = adjointProblem->dGFndpAtNodes(gIndex, nodes.states, nodes.points, objectiveWeights(y), nPhys, y,
                                             superconvergent ? postprocessor.get() : nullptr);
    }
    else
        dGdp = superconvergent ? adjointProblem->dGFndp(gIndex, y, *postprocessor)
                               : adjointProblem->dGFndp(gIndex, y);
    if (spatial)
        checkShapeAndSet(G_p.block(gIndex * nPoints, 0, nPoints, adjointProblem->getNp()), dGdp,
                         "dGdp in SystemSolver");
    else
        G_p.row(gIndex) = dGdp;

    for (Index pIndex = 0; pIndex < adjointProblem->getNp(); ++pIndex)
    {
        const bool internal = adjointProblem->isAdjointIndexInternal(pIndex);

        for (Index i = 0; i < nCells; ++i)
        {
            Interval I = grid[i];

            // dF/dp of one nodal quantity, projected onto the test space exactly
            // as the residual projects it (projectOntoTestSpace: A9 over the star
            // nodes with the superconvergent scheme, the interpolatory mass-matrix
            // form otherwise). A parameter that is one number moves every node at
            // once, so it is the projection of the whole vector; a spatial one
            // moves a single node, so column m is the projection of node m's value
            // alone. The parameters do not enter u*, so there is no chain matrix.
            auto project = [&](Vector const &dXdp) -> Matrix
            {
                if (!spatial)
                    return projectOntoTestSpace(i, I, dXdp);
                Matrix out(k + 1, nPhys);
                for (Index m = 0; m < nPhys; ++m)
                {
                    Vector single = Vector::Zero(nPhys);
                    single(m) = dXdp(m);
                    out.col(m) = projectOntoTestSpace(i, I, single);
                }
                return out;
            };

            Matrix F_p = Matrix::Zero(3 * nVars * (k + 1) + nAux * (k + 1), spatial ? nPhys : 1);

            for (Index var = 0; var < nVars; ++var)
            {
                if (internal)
                {
                    F_p.middleRows(var * (k + 1), k + 1) =
                        project(dSigmadp.Variable(i)[var].row(pIndex).transpose());
                    F_p.middleRows(2 * nVars * (k + 1) + var * (k + 1), k + 1) =
                        -project(dSourcedp.Variable(i)[var].row(pIndex).transpose());
                }

                // Boundary conditions
                // p = g_D in this case, so the derivatives are just the basis functions
                //
                // "in this case" is load bearing. This term is the derivative of a
                // *Dirichlet* datum, which reaches the residual through RF_cellwise
                // in the cell rows. A Neumann or Mixed datum, and a general end's,
                // reaches it in the lambda row instead, and F_p has no lambda rows
                // at all -- it is 3*nVars*(k+1) + nAux*(k+1) tall. Handed this
                // Dirichlet-shaped derivative, such an end would return a plausible
                // wrong gradient with a perfectly good G; its term is boundaryRowDp's,
                // paired with adjoint_lambdas below.
                //
                // A boundary parameter is one number whatever spatialParameters
                // says, so it fills column 0: with spatial parameters its gradient
                // is the row of the boundary cell's first physics node, and the
                // column summed over nodes.
                if (I.x_l == grid.lowerBoundary() && adjointProblem->computeLowerBoundarySensitivity(var, pIndex))
                {
                    // A datum that does not reach the residual through RF_cellwise has
                    // nothing to put in F_p, which spans the cell block alone. It
                    // reaches the trace row instead, so its term pairs with z_lambda
                    // and is accumulated below rather than here. updateBoundaryConditions
                    // puts -c in L_global at this end (SystemSolver.cpp, "Neumann and
                    // Mixed: the datum") and residual subtracts L_global, so dF/dc is +1.
                    if (!problem->isLowerBoundaryDirichlet(var))
                    {
                        if (spatial)
                            throw std::logic_error(
                                "Adjoint parameter " + std::to_string(pIndex) + " is both spatial and a "
                                "lower boundary sensitivity for variable '" + problem->getVariableName(var) +
                                "'. A boundary datum is one number, not a field.");
                        G_p(gIndex, pIndex) -=
                            adjoint_lambdas(var * (nCells + 1)) * boundaryRowDp(BoundarySide::Lower, var, pIndex, jt);
                    }
                    else
                    {
                        for (Eigen::Index j = 0; j < k + 1; j++)
                        {
                            // The two terms updateBoundaryConditions puts in RF_cellwise,
                            // which residual subtracts: < g_D , v . n > with n = -1 in the
                            // q rows, and < tau g_D, w > in the u rows. This used to be
                            // +phi_j alone -- the q term with the sign of the upper end and
                            // no tau term -- which python/Tests/test_boundary_sensitivity.py
                            // measured as dG/dg_L = -1.800151 against 1.8.
                            F_p(nVars * (k + 1) + j + var * (k + 1), 0) -= y.getBasis().Evaluate(I, j, I.x_l);
                            F_p(2 * nVars * (k + 1) + j + var * (k + 1), 0) -= y.getBasis().Evaluate(I, j, I.x_l) * tauRes(var, 2 * i);
                        }
                    }
                }

                if (I.x_u == grid.upperBoundary() && adjointProblem->computeUpperBoundarySensitivity(var, pIndex))
                {
                    // As at the lower end, but L_global carries +c here, so dF/dc is -1.
                    if (!problem->isUpperBoundaryDirichlet(var))
                    {
                        if (spatial)
                            throw std::logic_error(
                                "Adjoint parameter " + std::to_string(pIndex) + " is both spatial and an "
                                "upper boundary sensitivity for variable '" + problem->getVariableName(var) +
                                "'. A boundary datum is one number, not a field.");
                        G_p(gIndex, pIndex) -=
                            adjoint_lambdas(var * (nCells + 1) + nCells) * boundaryRowDp(BoundarySide::Upper, var, pIndex, jt);
                        continue; // nothing follows in this loop body; kept explicit
                    }
                    for (Eigen::Index j = 0; j < k + 1; j++)
                    {
                        // < g_D , v . n > ~= g_D( x_1 ) * phi_j( x_1 ) * ( n_x = +1 )
                        F_p(nVars * (k + 1) + j + var * (k + 1), 0) += y.getBasis().Evaluate(I, j, I.x_u);
                        // < tau g_D, w >, which updateBoundaryConditions puts in the
                        // u rows of RF_cellwise and residual subtracts. Without it
                        // the gradient was out by ~1.4e-3 relative at tau = 0.5;
                        // python/Tests/test_boundary_sensitivity.py pins both ends.
                        F_p(2 * nVars * (k + 1) + j + var * (k + 1), 0) -= y.getBasis().Evaluate(I, j, I.x_u) * tauRes(var, 2 * i + 1);
                    }
                }
            }

            if (internal)
                for (Index aux = 0; aux < nAux; ++aux)
                    F_p.middleRows(3 * nVars * (k + 1) + aux * (k + 1), k + 1) =
                        project(dAuxdp.Variable(i)[aux].row(pIndex).transpose());

            // SQU portion
            if (spatial)
            {
                for (Index m = 0; m < nPhys; ++m)
                    G_p(gIndex * nPoints + i * nPhys + m, pIndex) -=
                        adjoint_squ[i].transpose() * F_p.col(m);
            }
            else
                G_p(gIndex, pIndex) -= adjoint_squ[i].transpose() * static_cast<Vector>(F_p);
        }
    }

    // The scalar rows' share, -z_mu^T dG_s/dp, and the field rows', -z_psi^T
    // dR/dp, an empty dR/dp being a row that reads no parameter.
    const Index np = adjointProblem->getNp();
    for (Index s = 0; s < static_cast<Index>(dFdp.dScalarGdp.size()); ++s)
    {
        if (spatial)
            G_p.block(gIndex * nPoints, 0, nPoints, np) -= adjoint_mu(s) * dFdp.dScalarGdp[s].transpose();
        else
            G_p.row(gIndex) -= adjoint_mu(s) * dFdp.dScalarGdp[s].transpose();
    }
    for (Index f = 0; f < static_cast<Index>(dFdp.dFieldRdp.size()); ++f)
    {
        Matrix const &dRdp = dFdp.dFieldRdp[f];
        if (dRdp.size() == 0)
            continue;
        if (spatial)
            G_p.block(gIndex * nPoints, 0, nPoints, np) -= adjoint_field(f) * dRdp.transpose();
        else
            G_p.row(gIndex) -= adjoint_field(f) * dRdp.transpose();
    }
}

void SystemSolver::print(std::ostream &out, double t, int nOut, N_Vector const &tempY, bool printSources)
{
    DGSoln tmp_y(nVars, grid, k, N_VGetArrayPointer(tempY), nScalars, nAux, nField);

    std::println(out, "# t = {:g}", t);
    for (Index v = 0; v < nVars; ++v)
    {
        std::print(out, "# Lambda ({}) = ", v);
        for (Index i = 0; i < nCells; ++i)
            std::print(out, "{:g}, ", tmp_y.lambda(v)[i]);
        std::println(out, "{:g}", tmp_y.lambda(v)[nCells]);
    }

    if (nScalars > 0)
    {
        std::print(out, "# Scalars : ");
        for (Index i = 0; i < nScalars - 1; ++i)
            std::print(out, "{:g}, ", tmp_y.Scalar(i));
        std::println(out, "{:g}", tmp_y.Scalar(nScalars - 1));
    }

    double delta_x = (grid.upperBoundary() - grid.lowerBoundary()) * (1.0 / (nOut - 1.0));

    // Sources are vectorized so we interpolate to the output grid.
    //
    // The cache holds one value per node of whichever basis the residual last
    // evaluated the physics on: k+1 per cell normally, k+2 with the
    // superconvergent scheme. Wrapping it in a view of the wrong order reads
    // across cell boundaries, so the order and stride follow the scheme.
    const NodalBasis &sourceBasis =
        superconvergent ? postprocessor->getStarBasis() : y.getBasis();
    const size_t sourceStride = superconvergent ? k + 2 : k + 1;

    std::vector<DGApproxImpl<NodalBasis>> source_interp;
    Values zeros = Eigen::VectorXd::Zero(grid.getNCells() * (k + 1));  
    if (printSources)
    {
        for (Index v = 0; v < nVars; ++v)
       {
          Values Source_vals = problem->getSourceCache(v).value_or(zeros);
          source_interp.emplace_back(grid, sourceBasis, Source_vals.data(), sourceStride);
       }
    }

    if (postprocessor)
        postprocessor->computeUStar(tmp_y);

    for (int i = 0; i < nOut; ++i)
    {
        double x = static_cast<double>(i) * delta_x + grid.lowerBoundary();
        std::print(out, "{:g}", x);
        State s = tmp_y.eval(x);
        for (Index v = 0; v < nVars; ++v)
        {
            std::print(out, "\t{:g}\t{:g}\t{:g}", s.u(v), s.q(v), s.sigma(v));
            std::print(out, "\t{:g}", postprocessor ? postprocessor->uStar(v)(x) : s.u(v));
            if (printSources)
                std::print(out, "\t{:g}", source_interp[v](x));
        }

        for (Index a = 0; a < nAux; ++a)
            std::print(out, "\t{:g}", s.phi(a));

        std::println(out, "");
    }
    std::println(out, "");
    std::println(out, "");
}

void SystemSolver::print(std::ostream &out, double t, int nOut, bool printSources)
{

    std::println(out, "# t = {:g}", t);
    for (Index v = 0; v < nVars; ++v)
    {
        std::print(out, "# Lambda ({}) = ", v);
        for (Index i = 0; i < nCells; ++i)
            std::print(out, "{:g}, ", y.lambda(v)[i]);
        std::println(out, "{:g}", y.lambda(v)[nCells]);
    }

    if (nScalars > 0)
    {
        std::print(out, "# Scalars : ");
        for (Index i = 0; i < nScalars - 1; ++i)
            std::print(out, "{:g}, ", y.Scalar(i));
        std::println(out, "{:g}", y.Scalar(nScalars - 1));
    }

    double delta_x = (grid.upperBoundary() - grid.lowerBoundary()) * (1.0 / (nOut - 1.0));


    // See the sibling overload above for why the basis and stride follow the
    // scheme rather than being fixed at k+1.
    const NodalBasis &sourceBasis =
        superconvergent ? postprocessor->getStarBasis() : y.getBasis();
    const size_t sourceStride = superconvergent ? k + 2 : k + 1;

    std::vector<DGApproxImpl<NodalBasis>> source_interp;
    Values zeros = Eigen::VectorXd::Zero(grid.getNCells() * (k + 1));  
    if (printSources)
    {
        for (Index v = 0; v < nVars; ++v)
       {
          Values Source_vals = problem->getSourceCache(v).value_or(zeros);
          source_interp.emplace_back(grid, sourceBasis, Source_vals.data(), sourceStride);
       }
    }

    if (postprocessor)
        postprocessor->computeUStar(y);

    for (int i = 0; i < nOut; ++i)
    {
        double x = static_cast<double>(i) * delta_x + grid.lowerBoundary();
        std::print(out, "{:g}", x);
        State s = y.eval(x);
        for (Index v = 0; v < nVars; ++v)
        {
            std::print(out, "\t{:g}\t{:g}\t{:g}", s.u(v), s.q(v), s.sigma(v));
            std::print(out, "\t{:g}", postprocessor ? postprocessor->uStar(v)(x) : s.u(v));
            if (printSources)
                std::print(out, "\t{:g}", source_interp[v](x));
        }

        for (Index a = 0; a < nAux; ++a)
            std::print(out, "\t{:g}", s.phi(a));

        std::println(out, "");
    }
    std::println(out, "");
    std::println(out, ""); // Two blank lines needed to make gnuplot happy
}

void SystemSolver::printOnNodes(std::ostream &out, double t, N_Vector const& tempY, bool printSources)
{

    DGSoln tmp_y(nVars, grid, k, N_VGetArrayPointer(tempY), nScalars, nAux, nField);
    std::println(out, "# t = {:g}", t);
    for (Index v = 0; v < nVars; ++v)
    {
        std::print(out, "# Lambda ({}) = ", v);
        for (Index i = 0; i < nCells; ++i)
            std::print(out, "{:g}, ", tmp_y.lambda(v)[i]);
        std::println(out, "{:g}", tmp_y.lambda(v)[nCells]);
    }

    if (nScalars > 0)
    {
        std::print(out, "# Scalars : ");
        for (Index i = 0; i < nScalars - 1; ++i)
            std::print(out, "{:g}, ", tmp_y.Scalar(i));
        std::println(out, "{:g}", tmp_y.Scalar(nScalars - 1));
    }

    // Built before the sources rather than after: Sources reads State::geom, so
    // it has to be handed a state the field model has filled in, not a fresh
    // temporary with no geometry rows at all.
    auto states = tmp_y.evalOnNodes();
    const auto points = tmp_y.getPoints();
    evaluateGeometry(tmp_y, points, states, t);

    std::vector<Values> sources(nVars);
    if (printSources)
    {
        for (Index v = 0; v < nVars; ++v)
        {
            sources[v] = problem->Sources(v, states, points, t);
        }
    }

    if (postprocessor)
        postprocessor->computeUStar(tmp_y);

    for (size_t i = 0; i < points.size(); ++i)
    {
        const auto& x = points[i];
        const State s = states[i];

        std::print(out, "{:g}", x);
        for (Index v = 0; v < nVars; ++v)
        {
            std::print(out, "\t{:g}\t{:g}\t{:g}", s.u(v), s.q(v), s.sigma(v));
            std::print(out, "\t{:g}", postprocessor ? postprocessor->uStar(v)(x) : s.u(v));
            if (printSources)
                std::print(out, "\t{:g}", sources[v](i));
        }
        for (Index a = 0; a < nAux; ++a)
            std::print(out, "\t{:g}", s.phi(a));

        std::println(out, "");
       
    }
    std::println(out, "");
    std::println(out, ""); // Two blank lines needed to make gnuplot happy
}

// See the ErrorWeights declaration for what each scheme is, and
// docs/running.rst ("Error weights") for the measurements that chose the
// default. The relative part, rtol |y_i|, is pointwise in every scheme; what
// differs is the absolute part each class of unknown is held to.
int SystemSolver::getErrorWeights(N_Vector y_sundials, N_Vector ewt_sundials)
{
    DGSoln y(nVars, grid, k, N_VGetArrayPointer(y_sundials), nScalars, nAux, nField);
    DGSoln ewt(nVars, grid, k, N_VGetArrayPointer(ewt_sundials), nScalars, nAux, nField);

    using W = ErrorWeights;
    const W scheme = errorWeights;
    const bool derived = scheme == W::Derivative || scheme == W::DerivativeLocal || scheme == W::Hybrid ||
                         scheme == W::HybridLocal;
    const bool hybrid = scheme == W::Hybrid || scheme == W::HybridLocal;
    // sigma, q and aux floored at rtol times their largest magnitude on the
    // grid; AllMax floors u and lambda the same way.
    const bool floorAlgebraic = scheme == W::AlgebraicMax || scheme == W::AllMax || derived;
    const bool floorAll = scheme == W::AllMax;
    // The local kappa is the last Jacobian build's dsigma/dq and dsigma/du at
    // the physics nodes, so it costs no physics call. Before the first build
    // there is none, and DerivativeLocal falls back to Derivative's ratio.
    const bool localKappa = (scheme == W::DerivativeLocal || scheme == W::HybridLocal) &&
                            jacobianDerivatives.valid && jacobianDerivatives.dSigma.size() == nVars;
    const Index nPhys = physicsNodesPerCell();

    auto atolOf = [&](Index v) { return atol.size() == static_cast<size_t>(nVars) ? atol[v] : atol[0]; };

    std::vector<double> maxU(nVars, 0.0), maxQ(nVars, 0.0), maxS(nVars, 0.0), maxL(nVars, 0.0), maxA(nAux, 0.0);
    if (floorAlgebraic)
    {
        for (Index i = 0; i < nCells; ++i)
        {
            for (Index v = 0; v < nVars; ++v)
            {
                maxU[v] = std::max(maxU[v], y.u(v).getCoeff(i).second.cwiseAbs().maxCoeff());
                maxQ[v] = std::max(maxQ[v], y.q(v).getCoeff(i).second.cwiseAbs().maxCoeff());
                maxS[v] = std::max(maxS[v], y.sigma(v).getCoeff(i).second.cwiseAbs().maxCoeff());
            }
            for (Index a = 0; a < nAux; ++a)
                maxA[a] = std::max(maxA[a], y.Aux(a).getCoeff(i).second.cwiseAbs().maxCoeff());
        }
        for (Index v = 0; v < nVars; ++v)
            maxL[v] = y.lambda(v).cwiseAbs().maxCoeff();
    }
    auto floored = [&](double absTol, double scale, bool on) { return on ? std::max(absTol, rtol * scale) : absTol; };

    for (Index i = 0; i < nCells; ++i)
    {
        // The aux rows take the last variable's absolute tolerance, as they
        // always have; with one atol, which is every config in the tree, that
        // is atol[0].
        double absTol = atolOf(nVars - 1);
        for (Index v = 0; v < nVars; ++v)
        {
            absTol = atolOf(v);
            double tolU = floored(absTol, maxU[v], floorAll);
            double tolQ = floored(absTol, maxQ[v], floorAlgebraic);
            double tolS = floored(absTol, maxS[v], floorAlgebraic);

            if (derived)
            {
                // q held to what u's tolerance implies across this cell, and
                // sigma to q's times kappa: the run's sigma/q scale, or locally
                // the propagation of u's and q's tolerances through the last
                // build's dsigma/du and dsigma/dq, at the worst node of the cell.
                const double h = grid[i].h();
                const double scaleU = rtol * maxU[v] + absTol;
                double dQ = scaleU / h;
                double dS = maxQ[v] > 0.0 ? dQ * maxS[v] / maxQ[v] : dQ;
                if (localKappa)
                {
                    GlobalStateDerivative const &dSigma = jacobianDerivatives.dSigma[v];
                    double worst = 0.0;
                    for (Index j = 0; j < nPhys; ++j)
                    {
                        const Index node = i * nPhys + j;
                        double t = 0.0;
                        for (Index w = 0; w < nVars; ++w)
                        {
                            const double scaleUw = rtol * maxU[w] + atolOf(w);
                            t += std::abs(dSigma.Derivative()(w, node)) * (scaleUw / h) +
                                 std::abs(dSigma.Variable()(w, node)) * scaleUw;
                        }
                        worst = std::max(worst, t);
                    }
                    dS = std::max(worst, absTol);
                }
                // The hybrids take the stricter of this and AlgebraicMax's floor.
                tolQ = hybrid ? std::min(dQ, tolQ) : dQ;
                tolS = hybrid ? std::min(dS, tolS) : dS;
            }

            ewt.u(v).getCoeff(i).second = 1.0 / (rtol * abs(y.u(v).getCoeff(i).second.array()) + tolU);
            ewt.q(v).getCoeff(i).second = 1.0 / (rtol * abs(y.q(v).getCoeff(i).second.array()) + tolQ);
            ewt.sigma(v).getCoeff(i).second = 1.0 / (rtol * abs(y.sigma(v).getCoeff(i).second.array()) + tolS);
        }

        for (Index a = 0; a < nAux; ++a)
            ewt.Aux(a).getCoeff(i).second =
                1.0 / (rtol * abs(y.Aux(a).getCoeff(i).second.array()) + floored(absTol, maxA[a], floorAlgebraic));
    }

    for (Index v = 0; v < nVars; ++v)
        ewt.lambda(v) = 1.0 / (rtol * abs(y.lambda(v).array()) + floored(atolOf(v), maxL[v], floorAll));

    for (Index i = 0; i < nScalars; ++i)
    {
        double absTol = atol[0];
        ewt.Scalar(i) = ::sqrt(localDOF * nCells) / (rtol * abs(y.Scalar(i)) + absTol);
    }

    // The field unknowns, weighted like the scalars and for the same reason:
    // there is one of each against localDOF * nCells spatial coefficients, so
    // without the sqrt(N) they would contribute essentially nothing to the WRMS
    // norm IDA tests against. A zero weight here is worse than a badly chosen
    // one -- N_VWrmsNorm divides by it.
    for (Index i = 0; i < nField; ++i)
    {
        double absTol = atol[0];
        ewt.Field(i) = ::sqrt(localDOF * nCells) / (rtol * abs(y.Field(i)) + absTol);
    }

    return 0;
}

int SystemSolver::getErrorWeights_static(N_Vector y, N_Vector ewt, void *sys)
{
    return static_cast<SystemSolver *>(sys)->getErrorWeights(y, ewt);
}

void SystemSolver::PrintDebugInfo()
{
    initialiseMatrices();
    for (Index i = 0; i < nCells; i++)
    {
        std::println("Cell {} M Matrix: ", i);
        // Eigen has no std::formatter, so write the block out row by row.
        for (Index r = 0; r < MBlocks[i].rows(); ++r)
        {
            for (Index c = 0; c < MBlocks[i].cols(); ++c)
                std::print("{:g} ", MBlocks[i](r, c));
            std::println("");
        }
        std::println("");
    }
}

AccuracyEstimate SystemSolver::accuracyEstimate(Index var)
{
    if (postprocessor == nullptr)
        throw std::runtime_error(
            "No postprocessed solution to estimate an error from: u* is not "
            "built at k = 0.");

    if (yJacMem == nullptr)
        throw std::runtime_error(
            "accuracyEstimate called before initialize(), so there is no "
            "solution to estimate the error of.");

    postprocessor->computeUStar(yJac);
    return postprocessor->accuracyIndicator(yJac, var);
}

std::vector<double> SystemSolver::stateVector() const
{
    if (yJacMem == nullptr)
        throw std::runtime_error("stateVector called before initialize().");
    return std::vector<double>(yJacMem, yJacMem + yJac.getDoF());
}

std::vector<double> SystemSolver::derivativeVector() const
{
    if (dydtJacMem == nullptr)
        throw std::runtime_error("derivativeVector called before initialize().");
    return std::vector<double>(dydtJacMem, dydtJacMem + dydtJac.getDoF());
}

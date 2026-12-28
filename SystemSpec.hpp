#ifndef SYSTEMSPEC_HPP
#define SYSTEMSPEC_HPP

#include "Types.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/*
    What a physics case *is*, as data.

    Everything here used to be a virtual function on TransportSystem: nine of
    them returned names, descriptions and units; two more reported the boundary
    condition kind, backed by a pair of uninitialised bools; one more reported
    whether a scalar was differential. A case declared itself by assigning
    protected members in its constructor body, so there was no point at which
    the description could be checked, and no way to ask a half-built case what
    it was.

    A SystemSpec is built once, validated once, and handed to the
    TransportSystem constructor. After that it is immutable, and nVars /
    nScalars / nAux are derived from it rather than assigned.
 */

enum class BoundaryKind
{
    Dirichlet, // fixes u
    Neumann,   // fixes q, the gradient -- *not* the flux; see docs/physics_interface.rst
    Mixed,     // a u + b q + d sigma = c, with the coefficients below
    TraceRow,  // a row on the traces alone, Psi(lambda, t) = 0, imposed strongly
    FluxRow,   // a row on the flux, n Phi(lambda, q, sigma, aux, t) + tau (u - lambda) = 0
};

/// Which end of the domain.
enum class BoundarySide
{
    Lower,
    Upper,
};

/*
    A boundary condition: the kind, plus the three coefficients a Mixed one needs.

    The row a Mixed end imposes is

        a u + b q + d sigma = c

    where c is what LowerBoundary/UpperBoundary returns -- so the coefficients are
    spec data and only the datum varies with t, which is the split
    docs/physics_interface.rst already describes. `sigma` is the *stored* flux,
    which is -sigma_hat (docs/formulation.rst); `d` multiplies that, because that
    is what the assembly multiplies.

    Neumann is the b = 1 case and Dirichlet is *not* the a = 1 case: a Dirichlet
    end is imposed by a different mechanism -- an identically zero trace row and
    column, with the datum substituted into the cell rows -- where a = 1 gives a
    weakly imposed (penalised) Dirichlet. Same solution, same order, different
    discretisation. Do not treat them as interchangeable.

    The converting constructor is load bearing rather than a convenience: it is
    what keeps every existing `{"n", "density", "m^-3", BoundaryKind::Neumann,
    BoundaryKind::Dirichlet}` spec, and the four `v.lower = someBoundaryKind`
    assignments in PhysicsCases/, compiling unchanged. Its cost is that
    BoundaryCondition is not an aggregate, so designated initialisers do not work
    on it -- hence `mixed()`.

    **General rows.** TraceRow and FluxRow make variable i's condition at an end
    one row of a system that may couple every variable there. A trace row is

        Psi_i(lambda, t) = 0,

    a constraint on the traces alone, imposed strongly: it replaces the trace
    row outright and carries no tau. A flux row is

        n Phi_i(lambda, q, sigma, aux, t) + tau_i (u_i - lambda_i) = 0,

    with n the outward normal, so that Phi_i = a lambda_i + b q_i + d sigma_i - c
    is the Mixed row exactly. Both read the traces of every variable, and a flux
    row the face values of every variable's q, sigma and aux; neither reads u_h,
    which enters a flux row through tau alone.

    A row is either linear, given here as coefficient vectors over the
    variables, or supplied by the case's TransportSystem::BoundaryRows hook,
    when the vectors are empty. A linear trace row is

        sum_j rowA[j] lambda_j = c_i(t),

    and a linear flux row has Phi_i = sum_j (rowA[j] lambda_j + rowB[j] q_j +
    rowD[j] sigma_j) - c_i(t), the datum c_i coming from LowerBoundary /
    UpperBoundary as a Mixed one does. rowD multiplies the stored sigma, as `d`
    does, so a diagonal linear flux row is a Mixed condition.
 */
struct BoundaryCondition
{
    BoundaryKind kind = BoundaryKind::Dirichlet;
    double a = 0.0, b = 0.0, d = 0.0; // read only when kind == Mixed
    // Read only when kind is TraceRow or FluxRow: a linear row's coefficients,
    // one per variable, or all empty for a row the BoundaryRows hook supplies.
    // A trace row has only rowA.
    std::vector<double> rowA, rowB, rowD;

    constexpr BoundaryCondition() = default;
    constexpr BoundaryCondition(BoundaryKind k) : kind(k) {} // implicit, deliberately

    static constexpr BoundaryCondition mixed(double a, double b, double d)
    {
        BoundaryCondition bc;
        bc.kind = BoundaryKind::Mixed;
        bc.a = a;
        bc.b = b;
        bc.d = d;
        return bc;
    }

    /// A linear trace row, sum_j a[j] lambda_j = c.
    static BoundaryCondition traceRow(std::vector<double> a)
    {
        BoundaryCondition bc(BoundaryKind::TraceRow);
        bc.rowA = std::move(a);
        return bc;
    }

    /// A linear flux row, sum_j (a[j] lambda_j + b[j] q_j + d[j] sigma_j) = c.
    static BoundaryCondition fluxRow(std::vector<double> a, std::vector<double> b, std::vector<double> d)
    {
        BoundaryCondition bc(BoundaryKind::FluxRow);
        bc.rowA = std::move(a);
        bc.rowB = std::move(b);
        bc.rowD = std::move(d);
        return bc;
    }

    /// A row of either kind that the case's BoundaryRows hook supplies.
    static BoundaryCondition traceRow() { return BoundaryCondition(BoundaryKind::TraceRow); }
    static BoundaryCondition fluxRow() { return BoundaryCondition(BoundaryKind::FluxRow); }

    /// TraceRow or FluxRow: one row of an end's general system.
    constexpr bool isGeneral() const { return kind == BoundaryKind::TraceRow || kind == BoundaryKind::FluxRow; }
    /// A general row given by coefficients rather than by the hook.
    bool isLinearRow() const { return isGeneral() && !rowA.empty(); }
};

/// Compare an end against a kind, ignoring the coefficients.
///
/// C++20 synthesises the reversed form, so `BoundaryKind::Mixed == bc` works too.
/// There is deliberately no BoundaryCondition == BoundaryCondition: a defaulted
/// one would compare coefficients, and "is this end Neumann" is the only question
/// anything in the tree asks.
constexpr bool operator==(BoundaryCondition const &bc, BoundaryKind k) { return bc.kind == k; }

/*
    Whether a case can follow a change of evaluation plan.

    A case is told where it will be evaluated through
    TransportSystem::prepareEvaluation, and may have built things on those
    points -- a profile tabulated on them, a function compiled for their batch
    shape. Once it has been handed a plan, a *different* plan is a regrid: a new
    mesh, or a new degree, which adds nodes and moves the old ones.

      Fixed    the case says nothing, and may be evaluated by its first plan only.
               A solver that would evaluate it elsewhere is refused, and so is an
               adaptation driver that would need to, before its first solve --
               unless the configuration sets RebuildPhysicsOnRegrid, under which
               a driver destroys the case and builds a new instance from the
               registry for each new discretisation.
      InPlace  the case takes a new plan through prepareEvaluation and rebuilds
               whatever depended on the old one -- or depends on nothing.

    Fixed rather than None, because a Python attribute cannot be called None.
 */
enum class RegridPolicy
{
    Fixed,
    InPlace,
};

/*
    Where the coupled Jacobian gets d(flux, sources, aux)/d(geometry) from, at the
    physics nodes -- the transport factor of A1, the block that carries a field
    model's influence on the transport rows.

    None        the case supplies none. A coupled field would be given a Jacobian
                built on zero blocks, so SystemSolver::setFieldModel refuses the
                case and FieldCoupling = "auto" runs the field as a black box
                (FieldCoupling = "consistent") instead.
    Analytic    the case's dSigmaFn_dGeometry, dSources_dGeometry and
                dAuxG_dGeometry, pointwise. An AutodiffTransportSystem derives
                all three, so a case built on it can always declare this.
    Differenced the solver differences the case's values in each geometry slot:
                nGeometry + 1 batched ComputePhysics calls per Jacobian build,
                and the three hooks are never called. For a case whose flux has
                no derivative in the geometry to give -- a black-box flux code.

    Declared rather than detected, like sourceReadsTimeDerivatives: the hooks
    default to no-ops meaning "no coupling", so nothing could tell a case that
    supplies zero because its flux ignores geometry from one that supplies zero
    because it was never written.
*/
enum class GeometryDerivatives
{
    None,
    Analytic,
    Differenced,
};

/*
    A bound on a transport variable's value u -- never on q or sigma, which are
    signed by nature.

    Uncontrolled  the default: u may take any value, and the solver never looks.
    Positive      u > eps. For a variable the case divides by, or takes the log
                  of. eps defaults to 0, i.e. strictly positive.
    NonNegative   u >= -eps, and the physics is handed max(u, 0) in place of u.
                  For a variable that may legitimately reach zero -- a density
                  burnt out in a layer -- where an undershoot the solver cannot
                  resolve must not reach the case. eps defaults to the
                  variable's absolute tolerance, the size below which the solver
                  cannot tell a value from zero.

    The bound is checked where the physics reads u: at the k+1 basis nodes, or
    at the k+2 star nodes on u* under Superconvergent = true -- and, with
    BoundCheck = "WholeCell", over the whole of each cell's interpolant of those
    values. A state that breaches it is never accepted, and the physics is never
    evaluated at one; docs/physics_interface.rst says what each solve does about
    it.
 */
enum class VariableBound
{
    Uncontrolled,
    Positive,
    NonNegative,
};

/*
    Newton step limits.

    maxNewtonStep on a variable, a scalar or an auxiliary variable caps the
    change any one Newton correction makes to it: a correction component beyond
    the limit is clipped to it, at each node on its own (each DOF of u and of
    u's trace, of phi, or the scalar), and the rest of the correction is left as
    it is. It is the limiting circuit simulators apply to a junction voltage,
    and for the same reason: an unknown that enters through an exponential --
    a potential in a Boltzmann factor -- has a Newton step that is wildly too
    long wherever the exponential is flat, and a single such step can carry it
    somewhere the physics overflows. A clipped step is not the Newton step, but
    the next one is taken from where it landed, and near a solution no
    correction is that large, so the converged answer is unchanged.

    It applies to every Newton correction the solver takes: IDA's corrector and
    its initial-condition solve, KINSOL's steps and the NewtonStep loop's. Not
    to q, sigma or lambda of an unlimited variable, which are found from the
    rest. A run in which no limit is set is bit for bit what it was.
 */
struct FieldSpec
{
    std::string name;
    std::string description;
    std::string units;
    BoundaryCondition lower = BoundaryKind::Dirichlet;
    BoundaryCondition upper = BoundaryKind::Dirichlet;
    // Set when S_i may depend on du/dt -- on the time derivative of *any*
    // evolved variable, not only this one's. It is what makes State::udot be
    // filled at all, what makes dSources_dudot be asked for, and what arms the
    // effective-mass-matrix check in SystemSolver::checkEffectiveMassMatrix.
    // Declared rather than detected because it is a property of the equations:
    // see docs/superpowers/specs/2026-09-21-time-derivative-sources-design.md.
    //
    // Trailing, and defaulted, so that every existing aggregate initialiser --
    // `{"n", "density", "m^-3", BoundaryKind::Neumann, BoundaryKind::Dirichlet}`
    // -- keeps compiling and keeps meaning what it did.
    bool sourceReadsTimeDerivatives = false;

    // The bound on u (see VariableBound), and its margin eps. An absent eps
    // takes the kind's default -- 0 for Positive, the variable's absolute
    // tolerance for NonNegative -- which the solver resolves, since only it
    // knows the tolerance. Trailing and defaulted, for the reason above.
    VariableBound bound = VariableBound::Uncontrolled;
    std::optional<double> boundEpsilon = std::nullopt;

    // The largest change one Newton correction may make to u (and to its
    // trace) at any node, in the variable's own units; see "Newton step
    // limits" below. Absent, the default, limits nothing. Trailing and
    // defaulted, for the reason above.
    std::optional<double> maxNewtonStep = std::nullopt;
};

struct ScalarSpec
{
    std::string name;
    std::string description;
    std::string units;
    // Algebraic by default: G_s constrains y alone. Set this when G_s depends
    // explicitly on dy/dt, which is also what makes InitialScalarDerivative be
    // consulted for this scalar.
    bool differential = false;
    // The largest change one Newton correction may make to the scalar; see
    // "Newton step limits" below. Absent, the default, limits nothing.
    std::optional<double> maxNewtonStep = std::nullopt;
};

struct AuxSpec
{
    std::string name;
    std::string description;
    std::string units;
    // The largest change one Newton correction may make to phi at any node;
    // see "Newton step limits" below. Absent, the default, limits nothing.
    std::optional<double> maxNewtonStep = std::nullopt;
};

/// One derived quantity a case declares and the solver writes.
///
/// The case says what it wants written and returns the values; MaNTA owns the
/// file. See GEOMETRY-IO-PLAN.md D4. The alternative -- binding the netCDF
/// handle into the case's hands -- was rejected there: it makes a JAX case
/// write files from inside what should be a pure function, and it is why the
/// existing diagnostics hooks cannot be given to Python at all.
///
/// A `Profile` is a value at each output point, written on (t, x). Its value
/// comes from ComputeOutputs, which is handed the state at those points with
/// its geometry rows filled -- the state the physics would see there.
///
/// A `Total` is one number per written slice, a time series on (t) alone. Its
/// value comes from ComputeOutputTotals, on the k+1 basis nodes with their
/// geometry, and with the run's own quadrature weights -- which is a
/// correctness matter and not a convenience: a constraint that integrated with
/// a rule of its own was 8% off its own Jacobian (ScalarTestLD3, and the
/// reasoning beside TransportSystem::ScalarG).
enum class OutputKind
{
    Profile,
    Total,
};

struct OutputSpec
{
    std::string name;
    std::string description;
    std::string units;

    // Trailing and defaulted, so every `{"n", "density", "m^-3"}` initialiser
    // written before totals existed still declares a profile.
    OutputKind kind = OutputKind::Profile;
};

struct SystemSpec
{
    std::vector<FieldSpec> variables;
    std::vector<ScalarSpec> scalars;
    std::vector<AuxSpec> aux;

    // What may happen to the case when a solver would evaluate it according to a
    // different plan from the one it was first given -- a new mesh, or a new
    // degree, which adds nodes and moves the old ones. See RegridPolicy.
    //
    // Trailing and defaulted, like FieldSpec::sourceReadsTimeDerivatives, so
    // every existing `{.variables = ...}` initialiser keeps its meaning.
    RegridPolicy regrid = RegridPolicy::Fixed;

    // Whether the flux, sources, aux rows or scalar constraints may read the
    // geometry (State::geom, GlobalState::GeometryMatrix) -- the only
    // channel by which a field model reaches the transport physics. A field
    // model can be attached only to a case that sets it (SystemSolver::
    // setFieldModel refuses any other), since its field could not reach the
    // solution and the run would pay for it to change nothing. Without a model
    // it changes nothing at all: a case setting it then supplies its own fixed
    // geometry, as ThetaPinchDiffusion's VacuumGeometry does, and the solver
    // still allocates no geometry rows and evaluates nothing.
    //
    // A permission, not an obligation: a case may set it and read nothing.
    // Trailing and defaulted for the same reason as `regrid`.
    bool readsGeometry = false;

    // How the coupled Jacobian differentiates the physics in the geometry; see
    // GeometryDerivatives. Anything but None needs readsGeometry. Trailing and
    // defaulted for the same reason as `regrid`.
    GeometryDerivatives geometryDerivatives = GeometryDerivatives::None;

    // Whether a *boundary datum* reads the geometry at its own face --
    // TransportSystem::BoundaryValue and its two derivatives, rather than the
    // LowerBoundary/UpperBoundary pair they default to. Separate from
    // readsGeometry, which governs the physics, because it is a separate cost:
    // it puts the two boundary faces into the geometry plan, extends tier 1's
    // coupling points to cover them, and gives the Dirichlet rows of the first
    // and last cells a dependence on the field they did not have.
    //
    // It requires readsGeometry (validate() below). Not because the boundary
    // reads what the physics reads -- it need not -- but because readsGeometry
    // is the one permission setFieldModel consults before it attaches a model
    // at all, so a case that declared only this one could not be given the
    // geometry it asked for, and would be refused with a message about a flag
    // it had set.
    //
    // Trailing and defaulted for the same reason as `regrid`.
    bool boundaryReadsGeometry = false;

    // Whether the case forms its whole initial state from the geometry at the
    // basis nodes, through InitialProfilesAt and InitialState, instead of the
    // pointwise InitialValue / InitialDerivative / InitialAuxValue at the Gauss
    // points (GEOMETRY-IO-PLAN.md D5).
    //
    // Per case rather than per variable, deliberately. A case that needs the
    // geometry for one initial profile is unlikely to ignore it for the rest,
    // and under the Picard loop a profile that does not change costs little to
    // carry; a case wanting it for one variable writes all of them through the
    // hook and ignores the argument in the others, at no cost.
    //
    // It does *not* require readsGeometry, and that is the deliberate
    // difference from boundaryReadsGeometry above. With it set and no geometry
    // source attached, InitialState is still called, with empty geometry rows,
    // so a case has one initial-condition path whatever it is coupled to.
    //
    // The contract this sits beside: **every case must give an initial guess
    // before it has a geometry** (8 Q4). The pointwise hooks are that guess,
    // and a case that sets this flag still supplies them -- they seed pass 0.
    bool initialStateReadsGeometry = false;

    // Derived quantities the case asks the solver to write, as profiles on the
    // output grid. Empty in every case that declares none, and then nothing
    // about the run changes: no plan site is announced, no states are built at
    // the output points, and no group appears in the file.
    //
    // Trailing and defaulted for the same reason as `regrid`.
    std::vector<OutputSpec> outputs;

    // The netCDF group the outputs go in. A group at the file's root, so it
    // shares a namespace with the variables' and the field's groups, which
    // validate() checks. Renamable because "Outputs" is a plausible name for a
    // case's own variable.
    std::string outputGroup = "Outputs";

    /// Does any variable's source read du/dt?
    ///
    /// Asked once per run rather than per node: it gates a whole evaluation
    /// pass, so a case that does not declare it pays nothing at all -- no extra
    /// hook call, no extra storage, and an identical Jacobian.
    bool anySourceReadsTimeDerivatives() const
    {
        return std::any_of(variables.begin(), variables.end(),
                           [](FieldSpec const &v) { return v.sourceReadsTimeDerivatives; });
    }

    /// Does any unknown declare a Newton step limit? Gates the clipping, so a
    /// case that declares none pays nothing.
    bool anyNewtonStepLimit() const
    {
        auto has = [](auto const &list)
        { return std::any_of(list.begin(), list.end(), [](auto const &e) { return e.maxNewtonStep.has_value(); }); };
        return has(variables) || has(scalars) || has(aux);
    }

    Index numVars() const { return static_cast<Index>(variables.size()); }
    Index numScalars() const { return static_cast<Index>(scalars.size()); }
    Index numAux() const { return static_cast<Index>(aux.size()); }

    /// Throw unless this describes a system the solver can actually build.
    ///
    /// Called from the TransportSystem constructor, so a case that fails this
    /// never becomes an object -- which is what every case constructor's
    /// "NEVER leave a part-constructed object around" comment has been asking
    /// for by hand.
    void validate() const
    {
        if (variables.empty())
            throw std::invalid_argument("A transport system must declare at least one variable");

        // Names are how the netCDF groups, the .dat columns and the by-name
        // State accessors are keyed, so they have to be unique across all three
        // groups, not just within one.
        std::vector<std::string> seen;
        seen.reserve(variables.size() + scalars.size() + aux.size());

        auto check = [&seen](std::string const &name, char const *what)
        {
            if (name.empty())
                throw std::invalid_argument(std::string("A ") + what + " was declared with an empty name");
            if (std::find(seen.begin(), seen.end(), name) != seen.end())
                throw std::invalid_argument("Duplicate name '" + name + "' declared for a " + what +
                                            "; variable, scalar and auxiliary names share one namespace");
            seen.push_back(name);
        };

        // The outputs live in a group of their own, so their names share a
        // namespace with each other rather than with the unknowns -- a case
        // may well want to write an output called after the variable it is
        // derived from. The group's own name is checked below, against the
        // groups the variables take.
        std::vector<std::string> seenOutputs;
        for (auto const &o : outputs)
        {
            if (o.name.empty())
                throw std::invalid_argument("An output was declared with an empty name");
            if (std::find(seenOutputs.begin(), seenOutputs.end(), o.name) != seenOutputs.end())
                throw std::invalid_argument("Duplicate output name '" + o.name + "'");
            seenOutputs.push_back(o.name);
        }
        if (!outputs.empty() && outputGroup.empty())
            throw std::invalid_argument("Outputs are declared but outputGroup is empty: they need a group to go in");

        for (auto const &v : variables)
            check(v.name, "variable");
        for (auto const &s : scalars)
            check(s.name, "scalar");
        for (auto const &a : aux)
            check(a.name, "auxiliary variable");

        // The output group is a group at the file's root, where the variables
        // and the aux variables already have theirs. netCDF would refuse the
        // duplicate at the first write -- a run that has already solved -- so
        // it is refused at construction instead.
        if (!outputs.empty() && std::find(seen.begin(), seen.end(), outputGroup) != seen.end())
            throw std::invalid_argument("The output group '" + outputGroup +
                                        "' has the name of a variable or auxiliary variable, which has a "
                                        "netCDF group of its own; rename one of them");

        // A Mixed end has to constrain a derivative quantity. Rejecting b = d = 0
        // keeps there from being two inequivalent spellings of a Dirichlet
        // boundary reached by accident: `mixed(1, 0, 0)` is a *weakly* imposed
        // Dirichlet, which converges to the same answer by a different
        // discretisation, and a case that wanted the real thing and wrote this
        // would get no complaint and a different set of numbers.
        auto checkMixed = [](BoundaryCondition const &bc, std::string const &name, char const *end)
        {
            if (bc.kind != BoundaryKind::Mixed)
                return;
            if (bc.a == 0.0 && bc.b == 0.0 && bc.d == 0.0)
                throw std::invalid_argument("Variable '" + name + "' declares a Mixed " + end +
                                            " boundary with a = b = d = 0, which constrains nothing");
            if (bc.b == 0.0 && bc.d == 0.0)
                throw std::invalid_argument("Variable '" + name + "' declares a Mixed " + end +
                                            " boundary with b = d = 0, so it constrains only u. That is a"
                                            " weakly imposed Dirichlet condition rather than the Dirichlet"
                                            " kind; use BoundaryKind::Dirichlet if that is what you meant,"
                                            " or give b or d a nonzero coefficient");
        };

        // A linear row has one coefficient per variable, and must constrain
        // something of the kind it declares: a trace row a trace, a flux row a
        // derivative quantity. A flux row with b = d = 0 everywhere is a trace
        // row penalised through tau, the weakly imposed Dirichlet checkMixed
        // refuses, spelt across variables. Whether the rows of an end determine
        // its traces between them is a property of the whole end, and of the
        // hook's rows at a state; the solver checks it at initialisation.
        const std::size_t nv = variables.size();
        auto checkRow = [nv](BoundaryCondition const &bc, std::string const &name, char const *end)
        {
            if (!bc.isGeneral())
            {
                if (!bc.rowA.empty() || !bc.rowB.empty() || !bc.rowD.empty())
                    throw std::invalid_argument("Variable '" + name + "' gives row coefficients on its " + end +
                                                " boundary, which is not a TraceRow or FluxRow");
                return;
            }
            auto allZero = [](std::vector<double> const &c)
            {
                for (double x : c)
                    if (x != 0.0)
                        return false;
                return true;
            };
            const char *kind = bc.kind == BoundaryKind::TraceRow ? "trace row" : "flux row";
            if (bc.rowA.empty() && bc.rowB.empty() && bc.rowD.empty())
                return; // the hook's
            if (bc.kind == BoundaryKind::TraceRow && (!bc.rowB.empty() || !bc.rowD.empty()))
                throw std::invalid_argument("Variable '" + name + "' declares a " + end +
                                            " trace row with q or sigma coefficients; a trace row reads only the traces");
            auto checkLength = [&](std::vector<double> const &c, char const *which)
            {
                if (c.size() != nv)
                    throw std::invalid_argument("Variable '" + name + "' declares a " + end + " " + kind +
                                                " whose " + which + " coefficients number " +
                                                std::to_string(c.size()) + ", not one per variable (" +
                                                std::to_string(nv) + ")");
            };
            checkLength(bc.rowA, "a");
            if (bc.kind == BoundaryKind::FluxRow)
            {
                checkLength(bc.rowB, "b");
                checkLength(bc.rowD, "d");
                if (allZero(bc.rowB) && allZero(bc.rowD))
                    throw std::invalid_argument("Variable '" + name + "' declares a " + end +
                                                " flux row with every b and d zero, so it constrains only traces."
                                                " That is a weakly imposed trace condition; declare a trace row"
                                                " if that is what you meant");
            }
            else if (allZero(bc.rowA))
                throw std::invalid_argument("Variable '" + name + "' declares a " + end +
                                            " trace row with every coefficient zero, which constrains nothing");
        };

        for (auto const &v : variables)
        {
            checkMixed(v.lower, v.name, "lower");
            checkMixed(v.upper, v.name, "upper");
            checkRow(v.lower, v.name, "lower");
            checkRow(v.upper, v.name, "upper");

            // A margin is a distance, and a margin on an unbounded variable
            // bounds nothing: both are refused rather than read some other way.
            if (v.boundEpsilon)
            {
                if (v.bound == VariableBound::Uncontrolled)
                    throw std::invalid_argument("Variable '" + v.name +
                                                "' sets a bound margin but no bound; set bound to "
                                                "Positive or NonNegative, or drop the margin");
                if (!std::isfinite(*v.boundEpsilon) || *v.boundEpsilon < 0.0)
                    throw std::invalid_argument("Variable '" + v.name +
                                                "' sets a bound margin of " + std::to_string(*v.boundEpsilon) +
                                                "; it must be finite and non-negative");
            }
        }

        // A limit is a positive size: zero would freeze the unknown, and a
        // negative or NaN one means nothing. Infinity is accepted, as "none".
        auto checkLimit = [](std::optional<double> const &limit, std::string const &name, char const *what)
        {
            if (limit && !(*limit > 0.0))
                throw std::invalid_argument(std::string("The ") + what + " '" + name +
                                            "' sets maxNewtonStep = " + std::to_string(*limit) +
                                            "; it must be positive");
        };
        for (auto const &v : variables)
            checkLimit(v.maxNewtonStep, v.name, "variable");
        for (auto const &s : scalars)
            checkLimit(s.maxNewtonStep, s.name, "scalar");
        for (auto const &a : aux)
            checkLimit(a.maxNewtonStep, a.name, "auxiliary variable");

        // Derivatives in a geometry the case says it does not read are a
        // contradiction, and would buy a coupled Jacobian for a field that
        // setFieldModel then refuses to attach.
        if (geometryDerivatives != GeometryDerivatives::None && !readsGeometry)
            throw std::invalid_argument(
                "geometryDerivatives is set but readsGeometry is not: a case that reads no "
                "geometry has no derivative in it to declare");

        // See boundaryReadsGeometry above: readsGeometry is the permission
        // setFieldModel checks, so without it the geometry the boundary asked
        // for could never be supplied.
        if (boundaryReadsGeometry && !readsGeometry)
            throw std::invalid_argument(
                "boundaryReadsGeometry is set but readsGeometry is not: a boundary datum "
                "reading the geometry needs the case to declare that it reads geometry, "
                "which is what lets a field or equilibrium model be attached at all");
    }

    /// Index of a variable / scalar / auxiliary variable by name, or -1.
    Index variableIndex(std::string_view name) const { return indexOf(variables, name); }
    Index scalarIndex(std::string_view name) const { return indexOf(scalars, name); }
    Index auxIndex(std::string_view name) const { return indexOf(aux, name); }

private:
    template <typename Specs>
    static Index indexOf(Specs const &specs, std::string_view name)
    {
        for (size_t i = 0; i < specs.size(); ++i)
            if (specs[i].name == name)
                return static_cast<Index>(i);
        return -1;
    }
};

/*
    Placeholder names.

    Before the spec existed, a case that did not override getVariableName got
    "Var0", "Var1", ... and these are the names baked into every checked-in
    .ref.nc, so a case ported to a SystemSpec has to keep them to stay
    comparable against its reference output.

    They are here rather than spelled out in each case so that giving a case
    real names later is a matter of finding the calls below, and so that no one
    reads `{"Var0", "Variable 0", ""}` in a physics case and takes it for the
    house style. A case written from scratch should name its variables.
 */
// BoundaryCondition rather than BoundaryKind, so a Mixed end is expressible here
// too; BoundaryKind converts, so every existing call is unchanged.
inline std::vector<FieldSpec> numberedFields(Index n,
                                             BoundaryCondition lower = BoundaryKind::Dirichlet,
                                             BoundaryCondition upper = BoundaryKind::Dirichlet)
{
    std::vector<FieldSpec> out;
    out.reserve(static_cast<size_t>(n));
    for (Index i = 0; i < n; ++i)
        out.push_back({"Var" + std::to_string(i), "Variable " + std::to_string(i), "", lower, upper});
    return out;
}

inline std::vector<ScalarSpec> numberedScalars(Index n, bool differential = false)
{
    std::vector<ScalarSpec> out;
    out.reserve(static_cast<size_t>(n));
    for (Index i = 0; i < n; ++i)
        out.push_back({"Scalar" + std::to_string(i), "Scalar " + std::to_string(i), "", differential});
    return out;
}

inline std::vector<AuxSpec> numberedAux(Index n)
{
    std::vector<AuxSpec> out;
    out.reserve(static_cast<size_t>(n));
    for (Index i = 0; i < n; ++i)
        out.push_back({"AuxVariable" + std::to_string(i), "Auxiliary Variable " + std::to_string(i), ""});
    return out;
}

#endif // SYSTEMSPEC_HPP

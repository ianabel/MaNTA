#ifndef TRANSPORTSYSTEM_HPP
#define TRANSPORTSYSTEM_HPP

#include <algorithm>
#include <functional>

#include "State.hpp"
#include "Types.hpp"
#include "SystemSpec.hpp"
#include "EvaluationPlan.hpp"
#include "DGSoln.hpp"
#include "NetCDFIO.hpp"
#include "AdjointProblem.hpp"

/*
    Pure interface class
    defines a problem in the form
        a_i d_t u_i + d_x ( sigma_i ) = S_i( u(x), q(x), x, t ) ; S_i can depend on the entire u & q vector, but only locally.
        sigma_i = sigma_hat_i( u( x ), q( x ), x, t ) ; so can sigma_hat_i

    The second line is a sign convention, not an identity. SigmaFn returns
    sigma_hat, but the solver stores sigma_i = -sigma_hat_i: residual() forms the
    flux row as ( sigma_h + I_h sigma_hat, phi ) = 0. So the equation actually
    integrated is

        a_i d_t u_i - d_x[ sigma_hat_i( u, q, x, t ) ] = S_i

    Two things follow for anyone writing a case here. A manufactured source must
    carry that minus sign -- get it backwards and the case converges at the right
    rate to the wrong function, which no order study can detect. And State::Flux[i],
    which the hooks below receive, holds the negated sigma_h rather than the
    sigma_hat that SigmaFn returned.

    See CLAUDE.md, "The equation being solved".
 */

/// The derivatives of a general end's rows (TransportSystem::dBoundaryRows):
/// row i of each block is variable i's row, by the traces, q, the stored sigma
/// and the aux variables at the face. Sized and zeroed before the hook sees it.
struct BoundaryRowJacobian
{
  Matrix lambda; // nVars x nVars
  Matrix q;      // nVars x nVars
  Matrix sigma;  // nVars x nVars, by the stored sigma
  Matrix aux;    // nVars x nAux

  BoundaryRowJacobian() = default;
  BoundaryRowJacobian(Index nVars, Index nAux)
      : lambda(Matrix::Zero(nVars, nVars)), q(Matrix::Zero(nVars, nVars)), sigma(Matrix::Zero(nVars, nVars)),
        aux(Matrix::Zero(nVars, nAux))
  {
  }
};

class TransportSystem : public std::enable_shared_from_this<TransportSystem>
{

protected:
  /// A case describes itself once, as data, and cannot be built without one.
  ///
  /// There is deliberately no default constructor. A case whose shape depends
  /// on its configuration builds the spec in a static helper and passes it up:
  ///
  ///     MyCase::MyCase(toml::value const &config, Grid const &grid)
  ///         : TransportSystem(buildSpec(config)) { ... }
  ///
  /// which is what forces the description to be complete before any hook can
  /// be called, rather than assembled by assignment part-way through a
  /// constructor body.
  explicit TransportSystem(SystemSpec spec)
      : m_spec(validated(std::move(spec))),
        nVars(m_spec.numVars()), nScalars(m_spec.numScalars()), nAux(m_spec.numAux())
  {
  }

  static SystemSpec validated(SystemSpec spec)
  {
    spec.validate();
    return spec;
  }

  const SystemSpec m_spec;

  // Derived from the spec, never assigned. They are const so that the old
  // `nVars = 2;` in a constructor body is a compile error rather than a second
  // source of truth.
  const Index nVars;
  const Index nScalars;
  const Index nAux;

public:
  virtual ~TransportSystem() = default;

  SystemSpec const &spec() const { return m_spec; }

  Index getNumVars() const { return nVars; };
  Index getNumScalars() const { return nScalars; };
  Index getNumAux() const { return nAux; };

  /*
      Where the solver is about to evaluate this case, and how often.

      Called before a run's first physics call -- before even aFn, which the
      first initialize() of a solver integrates into the mass matrix -- with the
      plan that solver will follow: every point set it will hand
      ComputePhysics, ComputePhysicsDerivatives and the pointwise hooks, the
      batch shape of each, and its cadence. See EvaluationPlan.hpp. The plan
      carries the grid and the degree, so it is all a case is told about where
      it is.

      Called only when the plan *changes*: on the first run an instance takes
      part in, and afterwards only when a run would evaluate it differently from
      the last plan it was handed. A rerun on the same mesh, degree and
      configuration makes no call. A change of the points it is evaluated at
      after the first is a **regrid** -- a new mesh, or a new degree, which adds
      nodes and moves the old ones -- and reaches this hook only for a case
      whose spec's RegridPolicy is InPlace. Any other case is evaluated at one
      set of points in its life: the change is refused, or, where the
      configuration sets RebuildPhysicsOnRegrid, a driver replaces the case
      with a new instance built from the registry (PhysicsInstance.hpp). A plan
      that changes only how often those points are visited -- a steady solve
      after a time march on the same mesh -- is no regrid, and reaches this hook
      whatever the policy (EvaluationPlan::evaluatesAtTheSamePointsAs).

      Here rather than at construction, because a case is built from (config,
      grid) before any solver exists, and the degree, Superconvergent and the tau
      scaling are the solver's configuration rather than the case's. The default
      does nothing.
  */
  virtual void prepareEvaluation(EvaluationPlan const &) {}

  /// The plan prepareEvaluation was last handed, or null before any solver has
  /// initialised with this case.
  EvaluationPlan const *evaluationPlan() const { return m_evaluationPlan.get(); }

  /// Spec data. See RegridPolicy.
  RegridPolicy regridPolicy() const { return m_spec.regrid; }

  /// May this instance be evaluated according to `plan`? Always before its first
  /// plan, and afterwards if the plan evaluates it at the points its last one
  /// did, or the case takes new ones in place.
  bool acceptsPlan(EvaluationPlan const &plan) const
  {
    return !m_evaluationPlan || m_evaluationPlan->evaluatesAtTheSamePointsAs(plan) ||
           regridPolicy() == RegridPolicy::InPlace;
  }

  /// Why a changed plan was refused, for every surface that refuses one.
  static std::string regridRefusal()
  {
    return "This physics case has already been evaluated on another mesh or degree, and "
           "its RegridPolicy is Fixed, so it may not be evaluated anywhere else: "
           "whatever it derived from where it was evaluated would be stale. Either "
           "declare RegridPolicy InPlace in its spec (regrid = manta.Regrid.InPlace in "
           "Python), if prepareEvaluation rebuilds that state from a new plan or "
           "nothing depends on it; or set RebuildPhysicsOnRegrid = true, under which an "
           "adaptation driver builds a new instance from the registry for each new "
           "discretisation -- which needs a registered case, named rather than handed "
           "over as an object.";
  }

  /// What SystemSolver::initialize calls: tell the case about `plan` if it is new
  /// to it, and refuse a plan the case cannot accept.
  void deliverEvaluationPlan(std::shared_ptr<const EvaluationPlan> plan)
  {
    if (m_evaluationPlan && *m_evaluationPlan == *plan)
      return;
    if (!acceptsPlan(*plan))
      throw std::invalid_argument(regridRefusal());
    m_evaluationPlan = std::move(plan);
    prepareEvaluation(*m_evaluationPlan);
  }

  // `nField` is how many of the trailing entries of `y` are the field model's
  // psi. It defaults to zero, which is every caller that has no field model --
  // PyRunner, and the tests that build a restart vector by hand. It is not
  // optional for one that does: the field block is last in the layout, so a
  // DGSoln built without it maps a *shorter* vector, and DGSoln::copy would then
  // be asked to assign a length-zero psi onto a length-nField one.
  virtual void setRestartValues(const std::vector<double> &y, const std::vector<double> &dydt, const Grid &grid, Index k, Index nField = 0)
  {
    // Drop any previous restart before the buffers under it move: reassigning
    // restart_Y_data below can reallocate, and the old DGSolns are mapped over
    // it.
    restart_Y.reset();
    restart_dYdt.reset();

    // Copy into vectors owned by TransportSystem. (These were written as
    // std::move(y), but y is a const lvalue reference -- std::move on it yields
    // a const rvalue, which binds to copy-assignment, not move-assignment. So
    // it was always a copy; the std::move only misled the reader. A copy is
    // what we want here, since the caller keeps ownership of its vectors.)
    restart_Y_data = y;
    restart_dYdt_data = dydt;

    // Take our own copy of the grid. DGSolnImpl stores it as `const Grid &`
    // (DGSoln.hpp), so binding the caller's costs a use-after-free the moment
    // that caller moves on: PyRunner hands us the referent of its own
    // unique_ptr and nulls it at the top of the very next configure(), leaving
    // restart_Y pointing at freed memory. DGSolnImpl::copy then compares
    // `grid != other.grid` against whatever now occupies it -- which is not a
    // crash but a wrong answer, and was observed reporting two identical
    // eight-cell grids as different.
    restart_grid = std::make_unique<Grid>(grid);

    // Create DGSolns to wrap restart data
    restart_Y = std::make_shared<DGSoln>(nVars, *restart_grid, k, restart_Y_data.data(), nScalars, nAux, nField);
    restart_dYdt = std::make_shared<DGSoln>(nVars, *restart_grid, k, restart_dYdt_data.data(), nScalars, nAux, nField);
    restarting = true;

    // Recover boundary data from the restarted profile -- but only for a case
    // that has none of its own. The defaults below read uL/uR, and a case may
    // fill them itself: AutodiffTransportSystem from its [AutodiffTransportSystem]
    // uL/uR keys, AdjointPlasma from its edge values. Overwriting those with
    // values sampled from the solution changed the problem being solved. HDG
    // imposes a Neumann value weakly, so q_h at the face is not the datum: on
    // ADTest, whose zero-flux axis resumed as q_h(0), the restarted run carried a
    // spurious flux through the axis, landed 8.3e-4 off the uninterrupted run in
    // q at rtol 1e-4, and at rtol 1e-6 failed its first step ten times with a
    // dsm of 1.17 that no step size moved. So data the case owns is kept, and
    // data an earlier restart recovered is recovered again, since it belongs to
    // that restart rather than to the case.
    const bool recoverLower = uL.size() != static_cast<size_t>(nVars) || lowerFromRestart;
    const bool recoverUpper = uR.size() != static_cast<size_t>(nVars) || upperFromRestart;
    if (!recoverLower && !recoverUpper)
      return;

    uL.resize(nVars);
    uR.resize(nVars);
    const Index lastFace = restart_grid->getNCells();

    for (Index i = 0; i < nVars; ++i)
    {
      // A Dirichlet end's datum is the trace entry: the solver writes g_D(t)
      // into it before every report, the restart file included, so it is the
      // datum itself rather than u_h at the face, which misses it by the
      // discretisation error there.
      //
      // q, not sigma, at a Neumann end. A Neumann boundary value is applied to
      // q -- see SystemSolver.cpp's L_global assembly and
      // docs/physics_interface.rst -- so seeding it from sigma handed the
      // resumed run the wrong quantity, and with the wrong sign into the
      // bargain, since the stored sigma is -sigma_hat. For sigma_hat = kappa q
      // that made the resumed boundary -kappa q rather than q: a sign flip even
      // at kappa = 1. It stayed hidden because it needs three things at once --
      // a Neumann boundary, a *nonzero* value on it, and a case that does not
      // override LowerBoundary, since an overriding case never reads these at
      // all.
      // A Mixed end has one datum to recover and it is c, so evaluate the row's
      // own left-hand side on the restarted profile, reading what the assembly
      // reads. `a` multiplies the trace lambda, not u_h at the face: the row is
      // imposed on the trace unknown (assembleTauBlocks), and the two differ by
      // the jump at the face. `d` multiplies the *stored* sigma, which is
      // -sigma_hat -- reading the other one here is exactly the defect above,
      // one level up.
      auto recover = [&](BoundaryCondition const &bc, Position x, Index face)
      {
        switch (bc.kind)
        {
        case BoundaryKind::Dirichlet:
          return restart_Y->lambda(i)[face];
        case BoundaryKind::Neumann:
          return restart_Y->q(i)(x);
        case BoundaryKind::Mixed:
          return bc.a * restart_Y->lambda(i)[face] + bc.b * restart_Y->q(i)(x) +
                 bc.d * restart_Y->sigma(i)(x);
        case BoundaryKind::TraceRow:
        case BoundaryKind::FluxRow:
        {
          // A linear row's datum is its left-hand side, as a Mixed one's is. A
          // row the hook supplies has no datum: nothing reads this entry.
          if (!bc.isLinearRow())
            return 0.0;
          double c = 0.0;
          for (Index j = 0; j < nVars; ++j)
          {
            c += bc.rowA[j] * restart_Y->lambda(j)[face];
            if (bc.kind == BoundaryKind::FluxRow)
              c += bc.rowB[j] * restart_Y->q(j)(x) + bc.rowD[j] * restart_Y->sigma(j)(x);
          }
          return c;
        }
        }
        return restart_Y->q(i)(x);
      };

      if (recoverLower)
        uL[i] = recover(lowerBoundaryCondition(i), restart_grid->lowerBoundary(), 0);
      if (recoverUpper)
        uR[i] = recover(upperBoundaryCondition(i), restart_grid->upperBoundary(), lastFace);
    }
    lowerFromRestart = lowerFromRestart || recoverLower;
    upperFromRestart = upperFromRestart || recoverUpper;
  }

  bool isRestarting() const { return restarting; };
  DGSoln &getRestartY() { return *restart_Y; };
  DGSoln &getRestartdYdt() { return *restart_dYdt; };

  // Forget any restart state. A restart belongs to one *configuration*, but a
  // TransportSystem outlives configurations -- PyRunner keeps one across every
  // configure() call, rebuilding only the solver and the grid -- so without
  // this `restarting` is sticky and the run after a restart resumes from the
  // previous file instead of from InitialValue. Nothing cleared it until
  // test_reconfiguring_without_restart_clears_the_restart_state was written,
  // because every other restart test builds a fresh Runner.
  void clearRestart()
  {
    restarting = false;
    restart_Y.reset();
    restart_dYdt.reset();
    restart_grid.reset();
    restart_Y_data.clear();
    restart_dYdt_data.clear();
  }

  // Take over another instance's restart state, or its absence. For a driver
  // that replaces a case with a freshly built one between two solves, so the
  // next solve warm-starts from the last as it would have on the old instance.
  void copyRestartFrom(TransportSystem const &other)
  {
    if (!other.restarting)
    {
      clearRestart();
      return;
    }
    setRestartValues(other.restart_Y_data, other.restart_dYdt_data, *other.restart_grid,
                     other.restart_Y->getBasis().Order(), other.restart_Y->getFieldDOF());
  }

  // Function for passing boundary conditions to the solver.
  //
  // The defaults read uL/uR, which nothing fills unless the case is restarting
  // (setRestartValues above) or is an AutodiffTransportSystem, which loads them
  // from its own [AutodiffTransportSystem] uL/uR keys. A case that is neither
  // and overrides neither used to index an empty vector -- undefined behaviour,
  // and in practice a core dump inside the first residual evaluation, with
  // nothing pointing at the boundary conditions. It says so now.
  virtual Value LowerBoundary(Index i, Time t) const { return boundaryFallback(uL, i, "LowerBoundary", "uL"); };
  virtual Value UpperBoundary(Index i, Time t) const { return boundaryFallback(uR, i, "UpperBoundary", "uR"); };

  // d/dt of the two above. Zero by default, which is right for boundary data
  // that does not depend on time; a case whose data does reports the
  // derivative here, as it reports every other derivative. See the explicit
  // time derivatives of the physics below for what reads it.
  virtual Value dLowerBoundary_dt(Index, Time) const { return 0.0; }
  virtual Value dUpperBoundary_dt(Index, Time) const { return 0.0; }

  /*
      The same boundary datum, handed the geometry at its own face.

      `g` is the geometry slots a field or equilibrium model supplies at the
      wall -- a mirror's `g_D = V'(x_wall) n_wall` is the case this exists for.
      It is **empty** unless the case declares SystemSpec::boundaryReadsGeometry
      and a model is attached, so an override must check `g.size()` before it
      indexes, exactly as a physics hook checks State::geom().

      One hook with a side rather than a Lower/Upper pair: it halves what the
      Python trampolines and the stubs carry, and a Python override cannot be
      told from the old pair by arity without `inspect`, which manta.jax's
      decorated, jitted methods defeat.

      The defaults forward to LowerBoundary / UpperBoundary and their time
      derivatives, so a case that knows nothing about geometry is untouched and
      the solver may call these everywhere it used to call that pair.

      The datum gets the geometry, not a State at the face. At a Dirichlet face
      `u` *is* the datum, so a datum reading it would be circular, and a datum
      reading `q` or `sigma` is a nonlinear Robin condition, which the trace
      machinery -- `a u + b q + d sigma = c` with constant coefficients -- does
      not carry. Global scalars are out for the same reason: a controller-set
      wall value would need its own Jacobian column.
  */
  virtual Value BoundaryValue(Index i, BoundarySide side, Time t, GeometryView) const
  {
    return side == BoundarySide::Lower ? LowerBoundary(i, t) : UpperBoundary(i, t);
  }

  // d/dt of the above at *fixed geometry*, which is what explicitTimeDerivative
  // means by dF/dt at fixed state. Exact at tier 2, where the geometry is a
  // function of psi and psi is state. At tiers 0 and 1 a model whose Solve
  // depends explicitly on t moves the geometry at fixed state and no hook says
  // by how much -- the same gap every physics hook has with geometry, which the
  // consistency check in Solver.cpp catches and warns about.
  virtual Value dBoundaryValue_dt(Index i, BoundarySide side, Time t, GeometryView) const
  {
    return side == BoundarySide::Lower ? dLowerBoundary_dt(i, t) : dUpperBoundary_dt(i, t);
  }

  // d(datum)/d(geometry slot) at that face: `out` is length nGeometry and
  // arrives zeroed, so a case that leaves it alone contributes an identically
  // zero coupling, which is right for a datum that does not read the geometry.
  // This is the boundary's factor of A1; the other, dGeometry/dpsi, is the
  // field model's, exactly as for dSigmaFn_dGeometry.
  virtual void dBoundaryValue_dGeometry(Index, BoundarySide, VectorRef, Time, GeometryView) const {}

  // Spec data: does any boundary datum read the geometry at its face? Gates the
  // whole mechanism, so a case that does not declare it pays nothing -- no
  // geometry evaluated at the faces, no plan site, no coupling block.
  bool boundaryReadsGeometry() const { return m_spec.boundaryReadsGeometry; }

  // Not virtual: the boundary *kind* is part of what a case is, and lives in the
  // spec. Only the boundary *values* above depend on t and stay overridable.
  // This is also what retired the pair of uninitialised bools these used to
  // read, which a case that overrode neither function would silently consult.
  //
  // .at(), here and in the lookups below, deliberately. The old versions
  // answered for any index -- getScalarName(1) on a case with no scalars
  // returned "Scalar1", and isScalarDifferential(0) returned false -- so a
  // caller that had confused nAux with nVars, or looped to the wrong bound, got
  // a plausible answer instead of a complaint. That confusion is a documented
  // source of bugs here (dGdaux_Vec carried two of them). These are integer
  // lookups next to matrix solves; the bounds check is not measurable.
  bool isLowerBoundaryDirichlet(Index i) const { return m_spec.variables.at(i).lower.kind == BoundaryKind::Dirichlet; };
  bool isUpperBoundaryDirichlet(Index i) const { return m_spec.variables.at(i).upper.kind == BoundaryKind::Dirichlet; };

  // The kind itself, and the whole condition including a Mixed end's
  // coefficients. These exist because the two predicates above are *booleans*:
  // every `!isLowerBoundaryDirichlet(var)` in the solver has meant "Neumann"
  // since there were only two kinds, and now silently means "Neumann or Mixed".
  // Anything that has to tell those apart must ask here rather than negate a
  // predicate. The predicates stay because they are bound into Python and
  // asserted in python/Tests/test_package_api.py.
  BoundaryKind lowerBoundaryKind(Index i) const { return m_spec.variables.at(i).lower.kind; };
  BoundaryKind upperBoundaryKind(Index i) const { return m_spec.variables.at(i).upper.kind; };

  bool isLowerBoundaryMixed(Index i) const { return lowerBoundaryKind(i) == BoundaryKind::Mixed; };
  bool isUpperBoundaryMixed(Index i) const { return upperBoundaryKind(i) == BoundaryKind::Mixed; };

  BoundaryCondition const &lowerBoundaryCondition(Index i) const { return m_spec.variables.at(i).lower; };
  BoundaryCondition const &upperBoundaryCondition(Index i) const { return m_spec.variables.at(i).upper; };
  BoundaryCondition const &boundaryCondition(BoundarySide side, Index i) const
  {
    return side == BoundarySide::Lower ? lowerBoundaryCondition(i) : upperBoundaryCondition(i);
  }

  // Variable i's condition at that end is one row of a general system
  // (TraceRow or FluxRow). An end is general if any variable's is.
  bool isLowerBoundaryGeneral(Index i) const { return lowerBoundaryCondition(i).isGeneral(); };
  bool isUpperBoundaryGeneral(Index i) const { return upperBoundaryCondition(i).isGeneral(); };
  bool isBoundaryGeneral(BoundarySide side, Index i) const { return boundaryCondition(side, i).isGeneral(); }
  bool isBoundaryDirichlet(BoundarySide side, Index i) const
  {
    return side == BoundarySide::Lower ? isLowerBoundaryDirichlet(i) : isUpperBoundaryDirichlet(i);
  }
  bool hasGeneralBoundary(BoundarySide side) const
  {
    for (Index i = 0; i < nVars; ++i)
      if (isBoundaryGeneral(side, i))
        return true;
    return false;
  }
  bool hasGeneralBoundary() const { return hasGeneralBoundary(BoundarySide::Lower) || hasGeneralBoundary(BoundarySide::Upper); }
  // Some row at that end is the hook's rather than linear.
  bool boundaryRowsFromHook(BoundarySide side) const
  {
    for (Index i = 0; i < nVars; ++i)
    {
      auto const &bc = boundaryCondition(side, i);
      if (bc.isGeneral() && !bc.isLinearRow())
        return true;
    }
    return false;
  }

  /*
      The rows of a general end (SystemSpec.hpp, BoundaryCondition) that the
      case supplies rather than declares as coefficients.

      One call returns every row at the end: out[i] is variable i's row, and is
      read only where variable i declares a TraceRow or FluxRow with no
      coefficients. For a trace row it is Psi_i(lambda, t); for a flux row it
      is Phi_i, which the solver multiplies by the outward normal and adds to
      tau_i (u_i - lambda_i) -- so Phi_i = a lambda_i + b q_i + d sigma_i - c is
      a Mixed row, with no normals for the case to write.

      `face` is a State at the face:
        * face.u(j) is the trace lambda_j, or the datum at a Dirichlet end;
        * face.q(j), face.sigma(j) and face.phi(a) are the boundary cell's
          polynomials evaluated at the face;
      and nothing else (no scalars, no geometry, no du/dt). face.sigma(j) is
      the *stored* flux and face.sigmaHat(j) the physical one, as in every
      other State.

      dBoundaryRows gives the derivatives of the same rows, each block nVars
      rows deep and arriving zeroed: by lambda (in face.u), q, the stored sigma
      (face.sigma, so a row written in sigmaHat negates its column, as
      dSources_dsigma does) and aux. Rows that are not the hook's are not read.
      An error in it is slow Newton convergence, never a wrong answer -- except
      in an adjoint, which transposes it. dBoundaryRows_dt is the explicit time
      derivative at fixed face state, for the consistent initial condition.

      Not overridden while some variable needs it, these throw: a hook row has
      no default.
   */
  virtual void BoundaryRows(BoundarySide side, State const &face, Time t, VectorRef out)
  {
    (void)face, (void)t, (void)out;
    throw std::runtime_error(boundaryRowsMissing("BoundaryRows", side));
  }
  virtual void dBoundaryRows(BoundarySide side, State const &face, Time t, BoundaryRowJacobian &out)
  {
    (void)face, (void)t, (void)out;
    throw std::runtime_error(boundaryRowsMissing("dBoundaryRows", side));
  }
  virtual void dBoundaryRows_dt(BoundarySide side, State const &face, Time t, VectorRef out)
  {
    (void)face, (void)t, (void)out;
    throw std::runtime_error(boundaryRowsMissing("dBoundaryRows_dt", side));
  }

  // The same for the flux and source functions -- the vectors have length nVars
  virtual Value SigmaFn(Index i, const State &s, Position x, Time t) = 0;
  virtual Value Sources(Index i, const State &s, Position x, Time t) = 0;

  // This determines the a_i functions. Only one with a default option, but can be overridden
  virtual Value aFn(Index i, Position x) { return 1.0; };

  // We need derivatives of the flux functions
  virtual void dSigmaFn_du(Index i, VectorRef, const State &s, Position x, Time t) = 0;
  virtual void dSigmaFn_dq(Index i, VectorRef, const State &s, Position x, Time t) = 0;

  // and for the sources
  virtual void dSources_du(Index i, VectorRef, const State &, Position x, Time t) = 0;
  virtual void dSources_dq(Index i, VectorRef, const State &, Position x, Time t) = 0;
  virtual void dSources_dsigma(Index i, VectorRef, const State &, Position x, Time t) = 0;

  /*
      d(S_i)/d(du_j/dt), the derivative of a source with respect to the time
      derivatives State::udot carries.

      Defaults to leaving the vector at the zero it arrives as, which is the same
      "an unread hook means no coupling" convention as dSigmaFn_dGeometry: a case
      that does not read udot needs no override and gets an identical Jacobian.

      It is only ever called for a variable whose spec sets
      `sourceReadsTimeDerivatives`, so declaring that flag and not overriding
      this is a wrong Jacobian rather than a wrong answer -- the solver warns
      about it at startup for exactly that reason. The converse, overriding this
      without declaring the flag, is the silent one: nothing calls it, and the
      term in the value hook is differentiated as though it were not there.

      This block enters the Jacobian weighted by alpha, beside the mass term, so
      it is **invisible in the steady Jacobian** (alpha = 0) and therefore in the
      adjoint. A finite-difference check of it has to be run at alpha != 0.
  */
  virtual void dSources_dudot(Index, VectorRef, const State &, Position, Time) {}

  /// Spec data. See FieldSpec::sourceReadsTimeDerivatives.
  bool sourceReadsTimeDerivatives(Index i) const
  {
    return m_spec.variables.at(i).sourceReadsTimeDerivatives;
  }
  bool anySourceReadsTimeDerivatives() const
  {
    return m_spec.anySourceReadsTimeDerivatives();
  }


  /*
      The explicit time dependence of the flux, the sources and the auxiliary
      functions: their d/dt with every argument but t held fixed. Zero by
      default, which is right for a case whose formulas do not depend on time
      explicitly -- most of them. A case whose do reports the derivative here,
      as it reports d/du, d/dq and the rest.

      What reads them is the solver's dF/dt at fixed state
      (SystemSolver::explicitTimeDerivative), whose algebraic rows are the G_t
      in G_z z' = -G_t - G_u u': the equation for the algebraic components of
      y' at a consistent state, solved on a projected restart. Leaving one zero
      that is not makes those derivatives inexact, which costs the first step
      error-test failures and nothing else.
  */
  virtual Value dSigmaFn_dt(Index, const State &, Position, Time) { return 0.0; }
  virtual Value dSources_dt(Index, const State &, Position, Time) { return 0.0; }
  virtual Value dAuxG_dt(Index, const State &, Position, Time) { return 0.0; }

  // The batched form, in ComputePhysics' layout. Serial over the pointwise
  // hooks above, for the reason the batched wrappers below are.
  virtual PhysicsOutput ComputePhysicsTimeDerivatives(GlobalState const &states,
                                                      std::vector<Position> const &abscissae, Time time)
  {
    PhysicsOutput out;
    out[0].resize(nVars);
    out[1].resize(nVars);
    out[2].resize(nAux);
    for (auto &p : out)
      for (auto &v : p)
        v.setZero(states.size());
    for (size_t j = 0; j < states.size(); ++j)
    {
      const State s = states[j];
      for (Index i = 0; i < nVars; ++i)
      {
        out[0][i](j) = dSigmaFn_dt(i, s, abscissae[j], time);
        out[1][i](j) = dSources_dt(i, s, abscissae[j], time);
      }
      for (Index i = 0; i < nAux; ++i)
        out[2][i](j) = dAuxG_dt(i, s, abscissae[j], time);
    }
    return out;
  }

 /*
 * Compute all fluxes and sources 
 */
  virtual PhysicsOutput ComputePhysics(GlobalState const &states, std::vector<Position> const & abscissae, Time time)
{
    m_sourceCache.resize(nVars); // make sure we have enough elements in cache
    PhysicsOutput out;
    out[0].resize(nVars);
    out[1].resize(nVars);
    out[2].resize(nAux);
    for (auto& p: out)
    {
      for (auto &v : p)
           v.resize(states.size());
    }
    for (Index i = 0; i < nVars; ++i) 
    {
        out[0][i] = SigmaFn(i, states, abscissae, time);
        out[1][i] = Sources(i, states, abscissae, time);
        m_sourceCache[i] = out[1][i];
    }
    for (Index i = 0; i < nAux; ++i)
      out[2][i] = AuxG(i, states, abscissae, time);
    return out;
  }
  // Wrapper functions which serialise batched evaluations
  //
  // **Serial, deliberately, and not an oversight to be fixed.** These are the
  // fallback for a case that supplies only pointwise hooks, and a case that has
  // not provided a batched implementation is assumed to have a reason. Threading
  // them would call an arbitrary case's hooks concurrently on one instance --
  // which nothing here can check and the case never agreed to.
  //
  // For a Python case it is not merely unsafe but ruinous. Every pointwise
  // trampoline in PyTransportSystem takes the GIL, so N threads serialise on it
  // and pay a lock handoff *per point*: measured, MANTA_OPENMP=ON with four
  // threads took the Python suite from ~110 s to over 1500 s, where it hit
  // ctest's timeout without finishing. That is a floor of 13.6x slower, not a
  // failure to speed up.
  //
  // A case that wants its physics parallel overrides the batched level, which is
  // the whole point of these being virtual -- and where it can cross into Python
  // once for the entire grid rather than once per point, as
  // PyTransportSystem::ComputePhysics and manta.jax already do. The solver's own
  // cell loops are still threaded (see util/ParallelFor.hpp), so a case that
  // takes this path still gets the assembly and solve parallelism, which is
  // where the time is.
  virtual Values SigmaFn(Index i, GlobalState const &states, std::vector<Position> const &abscissae, Time time)
  {
    Values out(states.size());
    for (Index j = 0; j < static_cast<Index>(states.size()); ++j)
      out(j) = SigmaFn(i, states[j], abscissae[j], time);
    return out;
  };

  virtual Values Sources(Index i, GlobalState const &states, std::vector<Position> const &abscissae, Time time)
  {
    Values out(states.size());
    for (Index j = 0; j < static_cast<Index>(states.size()); ++j)
      out(j) = Sources(i, states[j], abscissae[j], time);
    return out;
  };

  virtual void ComputePhysicsDerivatives(std::array<std::reference_wrapper<GlobalDerivativeArray>, NPHYSICS_FUNCTIONS>&&  out, GlobalState const &states, std::vector<Position> const &abscissae, Time time)
  {
    GlobalDerivativeArray& dSigma_vals = out[0];
    GlobalDerivativeArray& dSource_vals = out[1];
    GlobalDerivativeArray& dAux_vals = out[2];
    for (Index i = 0; i < nVars; i++)
    {
        dSigma(i, dSigma_vals[i], states, abscissae, time);
        dSources(i, dSource_vals[i], states, abscissae, time);
    }
    for (Index i = 0; i < nAux; i++)
    {
        AuxGPrime(i, dAux_vals[i], states, abscissae,  time);
    }
  }

  virtual void dSigma(Index i, GlobalStateDerivative &out, GlobalState const &states, std::vector<Position> const &abscissae, Time time)
  {
    for (Index j = 0; j < static_cast<Index>(states.size()); ++j)
    {
      dSigmaFn_du(i, out.Variable(j), states[j], abscissae[j], time);
      dSigmaFn_dq(i, out.Derivative(j), states[j], abscissae[j], time);
      if (nAux > 0)
        dSigma_dPhi(i, out.Aux(j), states[j], abscissae[j], time);
    }
  }

  // Geometry does not join this batched wrapper, or dSigma's above: both loop
  // over GlobalDerivativeArray's Variable/Derivative/Flux/Aux slices, and there is
  // deliberately no Geometry slice yet -- see the comment on
  // GlobalState::Geometry in State.hpp. dSigmaFn_dGeometry/dSources_dGeometry
  // are pointwise-only for now; whatever assembles the A1 coupling block calls
  // them directly rather than through here.
  //
  // With global scalars it also fills out's per-point scalar block from the
  // pointwise dSources_dScalars, so the scalar coupling reaches the solver the
  // same way for every case: through this record. A batched override that
  // leaves the block empty is asked for dSources_dScalars point by point
  // instead (SystemSolver::evaluateScalarCoupling).
  virtual void dSources(Index i, GlobalStateDerivative &out, GlobalState const &states, std::vector<Position> const &abscissae, Time time)
  {
    if (nScalars > 0)
      out.zeroScalarDerivatives();
    for (Index j = 0; j < static_cast<Index>(states.size()); ++j)
    {
      dSources_du(i, out.Variable(j), states[j], abscissae[j], time);
      dSources_dq(i, out.Derivative(j), states[j], abscissae[j], time);
      dSources_dsigma(i, out.Flux(j), states[j], abscissae[j], time);
      if (nAux > 0)
        dSources_dPhi(i, out.Aux(j), states[j], abscissae[j], time);
      if (nScalars > 0)
        dSources_dScalars(i, out.Scalars().col(j), states[j], abscissae[j], time);
    }
  }

  /*
      d(S)/d(udot) for every variable at once, into the *Variable* slice of its
      own GlobalDerivativeArray.

      A separate pass rather than a fourth entry in ComputePhysicsDerivatives,
      and deliberately: that array's width is part of the interface a Python or
      JAX case overrides, and widening it would break every vectorised case in
      existence to add a block that almost all of them would leave zero. This
      one is called only when the spec asks for it, so a case that does not
      declare `sourceReadsTimeDerivatives` never sees it at all.

      The Variable slice, not a new one, because dS_i/d(udot_j) has exactly the
      shape dS_i/du_j has and lands in the same block of the cell matrix -- one
      factor of alpha apart. See SystemSolver::assembleCellMatrix.
  */
  virtual void ComputeSourceTimeDerivatives(GlobalDerivativeArray &out, GlobalState const &states,
                                            std::vector<Position> const &abscissae, Time time)
  {
    for (Index i = 0; i < nVars; ++i)
      dSourcesDot(i, out[i], states, abscissae, time);
  }

  virtual void dSourcesDot(Index i, GlobalStateDerivative &out, GlobalState const &states,
                           std::vector<Position> const &abscissae, Time time)
  {
    if (!sourceReadsTimeDerivatives(i))
      return;
    for (Index j = 0; j < static_cast<Index>(states.size()); ++j)
      dSources_dudot(i, out.Variable(j), states[j], abscissae[j], time);
  }

  // and initial conditions for u & q
  //
  // **Every case must give an initial guess before it has a geometry**
  // (GEOMETRY-IO-PLAN.md 8 Q4). These are that guess, and they stay required
  // whatever else a case declares: a case that means to fix a physical profile
  // computes its guess with a fallback geometry it owns -- a mirror's vacuum
  // field -- and the three hooks below replace that fallback with the model's.
  virtual Value InitialValue(Index i, Position x) const = 0;
  virtual Value InitialDerivative(Index i, Position x) const = 0;

  /*
      The initial state formed from the geometry, in three stages (D5).

      Called only when the case declares SystemSpec::initialStateReadsGeometry,
      and then *instead* of the pointwise hooks above at the Gauss points:

        1. InitialProfilesAt gives the case's physical profiles at the basis
           nodes, by name. They do not depend on the geometry, which is what
           breaks the chicken-and-egg at t0 (section 1.3).
        2. The geometry source solves its initial equilibrium from them
           (EquilibriumModel::InitialEquilibrium, or FieldModel's profiles
           overload of InitialFieldValue).
        3. InitialState forms the transport state from the geometry there.

      `at` carries the geometry at `points` and nothing else: its Variable,
      Derivative, Flux and Aux rows are zero, because none of them exists yet.
      With no source attached, or a source with no initial equilibrium, the
      geometry rows are empty -- so a case has one initial-condition path
      whatever it is coupled to, rather than two that must agree.

      `out` arrives zeroed and shaped like `at`. Fill Variable and, if the case
      has them, Aux. Derivative is optional: left zero, MaNTA takes q0 from the
      derivative of the interpolated u0, cell by cell. That has to be the
      default -- manta.jax's jax.grad(InitialValue, x) cannot differentiate
      through geometry handed in as slot data, so a content V' n would lose its
      n dV'/dx term silently -- and a case with dV'/dx as a slot fills it
      exactly instead.

      MaNTA sets the nodal coefficients from `out`. The basis is nodal, so that
      is interpolation at the nodes, not the L2 projection at Gauss points that
      the pointwise path takes; it is exact at the nodes, and it is opt-in
      precisely because it is a different answer.
  */
  virtual InitialProfiles InitialProfilesAt(std::vector<Position> const & /*points*/,
                                            Time /*t0*/) const
  {
    return {};
  }

  virtual void InitialState(GlobalState &out, GlobalState const &at,
                            std::vector<Position> const &points, Time t0) const
  {
    // The default is the pointwise guess evaluated at these points, so a case
    // that declares the flag and overrides nothing gets its own initial
    // condition interpolated rather than an empty state. Deliberately not a
    // throw: the flag's other half is the Picard loop, whose pass 0 is exactly
    // this.
    for (Index v = 0; v < nVars; ++v)
      for (Index j = 0; j < static_cast<Index>(points.size()); ++j)
      {
        out.Variable()(v, j) = InitialValue(v, points[static_cast<size_t>(j)]);
        out.useDerivative()(v, j) = InitialDerivative(v, points[static_cast<size_t>(j)]);
      }
    for (Index a = 0; a < nAux; ++a)
      for (Index j = 0; j < static_cast<Index>(points.size()); ++j)
        out.Aux()(a, j) = InitialAuxValue(a, points[static_cast<size_t>(j)]);
    (void)at;
    (void)t0;
  }

  // Spec data: does the case form its initial state from the geometry? Gates
  // the whole mechanism, so a case that does not declare it pays nothing -- no
  // profiles asked for, no initial equilibrium, no plan site.
  bool initialStateReadsGeometry() const { return m_spec.initialStateReadsGeometry; }

  virtual Value InitialScalarValue(Index s) const
  {
    if (nScalars != 0)
      throw std::logic_error("nScalars > 0 but no initial value provided");
    return 0.0;
  }

  // The overload the solver calls on the initialStateReadsGeometry path: the
  // nodal states with the initial geometry filled, as ScalarG is handed them,
  // with the quadrature weights that integrate a nodal function over the
  // domain. A controller whose initial value is an integral of the state reads
  // V' too, and without this it would form it on no geometry at all.
  //
  // The default forwards, so a case with a geometry-free scalar is untouched.
  ///
  /// **Not an overload of InitialScalarValue**, deliberately: a case that
  /// overrode only the hook above would then hide this one, which
  /// -Woverloaded-virtual makes a hard error in this build -- and that is
  /// every case with a scalar.
  virtual Value InitialScalarValueFromState(Index s, GlobalState const & /*at*/,
                                            std::vector<Position> const & /*points*/,
                                            Vector const & /*weights*/, Time /*t0*/) const
  {
    return InitialScalarValue(s);
  }

  // Only called if you set a scalar to be differential (rather than algebraic)
  virtual Value InitialScalarDerivative(Index s, const DGSoln &y, const DGSoln &dydt) const
  {
    return 0.0;
  }

  // The overload the solver calls, at the initial time t: the three-argument
  // form above unless a case overrides this one, which it does to read the
  // geometry -- nodalStates(y, t) is the state on the basis nodes with it
  // filled, as ScalarG is handed it -- or the time itself.
  virtual Value InitialScalarDerivative(Index s, const DGSoln &y, const DGSoln &dydt, Time) const
  {
    return InitialScalarDerivative(s, y, dydt);
  }

  /*
      The global (non-spatial) scalar constraints, G_s( mu, y, dy/dt, t ) = 0.

      There were four names and five signatures here: ScalarG, ScalarGExtended,
      ScalarGPrime and two ScalarGPrimeExtended overloads, one of which handed
      the case a std::function test function and an Interval and asked it to
      integrate against them with a quadrature rule of its own choosing. Two
      pieces:

        * `y` and `ydot` are the solution and its time derivative sampled on the
          element nodes -- the same GlobalState the flux and source hooks see.
          The basis is interpolatory, so a nodal value *is* the coefficient it
          multiplies.

        * `abscissae` gives the position of each node, for a constraint whose
          integrand depends on x itself.

        * With a field or equilibrium model attached, `y` carries the geometry
          at those nodes (y.GeometryMatrix(), State::geom of y[j]) -- a mirror
          plasma's constraints integrate over V' -- the geometry the physics
          hooks see at the same points. ScalarGPrime is then handed a dG with
          geometry rows, and reports dG_s/d(geometry) there: that is the scalar
          rows' coupling through the field, which a coupled Jacobian (tiers 1
          and 2) needs whatever the case's geometryDerivatives says, since
          ScalarG is the case's own function. A case whose constraints read no
          geometry leaves the rows zero.

        * `weights` holds one quadrature weight per node, so an integral over
          the whole domain is `weights.dot(y.Variable().row(i))`. Using the
          framework's weights rather than a rule of your own is not a
          convenience: ScalarTestLD3 integrated its own mass with a global
          adaptive Kronrod rule over a piecewise polynomial, which is not a
          smooth function of the coefficients, and its finite-difference
          reference disagreed with the exact answer by 8% at k = 4 on 16 cells.

      This is the shape the Python trampoline already flattened these into, and
      it is now the one contract rather than a translation of another one.

        * `phiBoundary` is (k+1) x 2: the basis functions of the first and last
          cells evaluated at the two ends of the domain. It is what makes a
          constraint on a boundary *point* expressible at all -- MaNTA's nodes
          are Chebyshev points of the first kind, which are strictly interior,
          so sigma(x_R) cannot be read off the nodal values. boundaryValue() in
          State.hpp does that contraction. (The Python trampoline passed
          phiBoundary only to the derivative, so a Python case could not write
          such a constraint at all; both hooks take it now.)
  */
  virtual Value ScalarG(Index s, GlobalState const &y, GlobalState const &ydot,
                        std::vector<Position> const &abscissae, Values const &weights,
                        Matrix const &phiBoundary, Time t)
  {
    if (nScalars != 0)
      throw std::logic_error("nScalars > 0 but no scalar G provided");
    return 0.0;
  }

  // d/dt of ScalarG with every other argument held fixed: its explicit time
  // dependence, zero by default. See dSigmaFn_dt.
  virtual Value dScalarG_dt(Index, GlobalState const &, GlobalState const &, std::vector<Position> const &,
                            Values const &, Matrix const &, Time)
  {
    return 0.0;
  }

  /*
      dG_s/d(state) and dG_s/d(state_dot), for every s at once.

      Each is written as the derivative with respect to the *degrees of
      freedom*, not as a function of x: for G = mu - Int u dx the u entry at
      node j is -weights(j), because that is d/du_j of the integral. That is
      why `weights` is passed to the derivative as well as to G itself.

      `phiBoundary` is (k+1) x 2: the basis functions of the first and last
      cells evaluated at the two ends of the domain. It is what makes point
      functionals expressible -- a constraint involving sigma(x_R) has
      d/d(sigma DOF j of the last cell) = phiBoundary(j, 1) -- since the nodes
      need not include the endpoints.
  */
  virtual void ScalarGPrime(FunctionalDerivativeArray &dG, FunctionalDerivativeArray &dGdot,
                            GlobalState const &y, GlobalState const &ydot,
                            std::vector<Position> const &abscissae, Values const &weights,
                            Matrix const &phiBoundary, Time t)
  {
    if (nScalars != 0)
      throw std::logic_error("nScalars > 0 but no scalar G derivative provided");
  }

  // Also spec data. Consulted to decide whether InitialScalarDerivative is
  // asked for this scalar, and whether G_s carries an alpha * dG/dmu' term.
  bool isScalarDifferential(Index i) const { return m_spec.scalars.at(i).differential; }

  virtual void dSources_dScalars(Index, VectorRef, const State &, Position, Time)
  {
    if (nScalars != 0)
      throw std::logic_error("nScalars > 0 but no coupling function provided");
  }

  /*
      Derivatives with respect to the geometry slots a field model supplies.

      Each `out` is length nGeometry and arrives zeroed, so a case that does not
      read geometry may leave all three unimplemented and contributes an
      identically zero coupling block -- which is exactly right, because it does
      not couple.

      These are the first factor of A1; the second, dGeometry/dpsi, is the field
      model's. Note that q has no geometry dependence (q = d_x u is a definition,
      not a physical relation), so there is no hook for it.

      The trace rows have none either, and that is now a statement about
      Neumann and Mixed ends rather than about boundaries in general: a
      *Dirichlet* datum may read the geometry at its face
      (boundaryReadsGeometry, BoundaryValue above), and its derivative is
      dBoundaryValue_dGeometry, which enters the same A1 through the first and
      last cells' Dirichlet rows. A Neumann or Mixed datum reading geometry
      would need a trace-row block A1 does not have, and is refused.
  */
  virtual void dSigmaFn_dGeometry(Index, VectorRef, const State &, Position, Time) {}
  virtual void dSources_dGeometry(Index, VectorRef, const State &, Position, Time) {}
  virtual void dAuxG_dGeometry(Index, VectorRef, const State &, Position, Time) {}

  // Auxiliary variable functions

  virtual Value InitialAuxValue(Index i, Position x) const
  {
    if (nAux != 0)
      throw std::logic_error("nAux > 0 but no initial auxiliary value provided");
    return 0.0;
  }

  // G_i( a(x), {u_j(x), q_j(x), sigma_j(x)} , x ) = 0 is the equation
  // that defines the auxiliary variable a
  virtual Value AuxG(Index i, const State &, Position, Time)
  {
    if (nAux != 0)
      throw std::logic_error("nAux > 0 but no auxiliary G provided");
    return 0.0;
  }

  virtual Values AuxG(Index i, GlobalState const &states, std::vector<Position> const &abscissae, Time time)
  {
    Values out(states.size());
    for (Index j = 0; j < static_cast<Index>(states.size()); ++j)
      out(j) = AuxG(i, states[j], abscissae[j], time);
    return out;
  }

  // AuxGPrime returns dG_i in out
  virtual void AuxGPrime(Index i, State &out, const State &, Position, Time)
  {
    throw std::logic_error("nAux > 0 but no G derivative provided");
  }

  virtual void AuxGPrime(Index i, GlobalStateDerivative &out, GlobalState const &states, std::vector<Position> const &abscissae, Time time)
  {
    for (Index j = 0; j < static_cast<Index>(states.size()); ++j)
    {
      // Declared inside the loop body, not outside it. Even serially this
      // matters: a shared State carried one point's values into the next when a
      // hook wrote only its nonzero entries. Per-iteration, it starts zeroed.
      State temp(nVars, nScalars, nAux);
      AuxGPrime(i, temp, states[j], abscissae[j], time);
      out.setWithState(j, temp);
    }
  }

  virtual void dSources_dPhi(Index, VectorRef, const State &, Position, Time)
  {
    if (nAux != 0)
      throw std::logic_error("nAux > 0 but no coupling to the main sources provided");
  }

  virtual void dSigma_dPhi(Index, VectorRef, const State &, Position, Time)
  {
    if (nAux != 0)
      throw std::logic_error("nAux > 0 but no coupling to fluxes provided");
  }

  virtual std::unique_ptr<AdjointProblem> createAdjointProblem()
  {
    throw std::logic_error("Adjoint problem not implemented for this physics case");
  }

  // Nine virtuals' worth of naming, now one lookup each. These are what key the
  // netCDF groups and time series, so they are the case's own names for things
  // rather than Var0/Scalar1/AuxVariable2.
  std::string const &getVariableName(Index i) const { return m_spec.variables.at(i).name; }
  std::string const &getScalarName(Index i) const { return m_spec.scalars.at(i).name; }
  std::string const &getAuxVarName(Index i) const { return m_spec.aux.at(i).name; }

  std::string const &getVariableDescription(Index i) const { return m_spec.variables.at(i).description; }
  std::string const &getScalarDescription(Index i) const { return m_spec.scalars.at(i).description; }
  std::string const &getAuxDescription(Index i) const { return m_spec.aux.at(i).description; }

  std::string const &getVariableUnits(Index i) const { return m_spec.variables.at(i).units; }
  std::string const &getScalarUnits(Index i) const { return m_spec.scalars.at(i).units; }
  std::string const &getAuxUnits(Index i) const { return m_spec.aux.at(i).units; }

  // Hooks for adding extra NetCDF outputs
  virtual void initialiseDiagnostics(NetCDFIO &)
  {
    return;
  }

  // What the solver calls: initialiseDiagnostics with the state the run starts
  // from available, through initialDiagnosticState(), for a diagnostic whose t0
  // slice is a function of it as every later slice writeDiagnostics writes is.
  // Not a second virtual: a case overriding the one above keeps being called.
  void initialiseDiagnosticsAt(DGSoln const &y, DGSoln const &dydt, double t, NetCDFIO &nc)
  {
    m_initialDiagnosticState = {&y, &dydt, t};
    initialiseDiagnostics(nc);
    m_initialDiagnosticState = {};
  }

  virtual void writeDiagnostics(DGSoln const &y, DGSoln const &dydt, double t, NetCDFIO &nc, size_t tIndex)
  {
    writeDiagnostics(y, t, nc, tIndex);
  }

  // Parameters are ( solution, time, netcdf output object, time index )
  virtual void writeDiagnostics(DGSoln const &, double, NetCDFIO &, size_t)
  {
    return;
  }

  virtual void finaliseDiagnostics(NetCDFIO &)
  {
    return;
  }

  /// The declared outputs, at the output points, for one written slice.
  ///
  /// `out` is (numOutputProfiles(), points.size()) and arrives zeroed; row o
  /// is the o'th `Profile` entry of SystemSpec::outputs -- in declaration
  /// order, counting the profiles alone -- and column j the value at
  /// points[j]. A `Total` entry has no row here; it is ComputeOutputTotals's.
  /// `states` is the solution there with its geometry rows filled -- the state
  /// the physics would see at that point: u* under Superconvergent, since that
  /// is what the flux reads, and the NonNegative clamp applied, as at the
  /// physics nodes.
  ///
  /// Batched, one call per written slice, because a JAX case compiles for the
  /// shape it is given and the output grid is a shape of its own. The solver
  /// announces it in the evaluation plan (EvaluationKind::Output) for the same
  /// reason, so nothing meets an unannounced batch at the first write.
  ///
  /// Not pure virtual: a case declaring no outputs is never called, and the
  /// default is what says so.
  virtual void ComputeOutputs(MatrixRef, GlobalState const &, std::vector<Position> const &, Time) const
  {
    return;
  }

  /// The declared totals, one number a written slice.
  ///
  /// `out` is numOutputTotals() long and arrives zeroed; entry o is the o'th
  /// `Total` entry of SystemSpec::outputs, in declaration order, counting the
  /// totals alone.
  ///
  /// `states` is the solution on the k+1 basis nodes with its geometry rows
  /// filled, `points` their positions, and `weights` one quadrature weight per
  /// node -- so an integral over the domain is
  /// `weights.dot(states.Variable().row(i))`. This is ScalarG's shape, and for
  /// ScalarG's reason: an integral taken with the framework's own weights is a
  /// smooth function of the coefficients, and one taken with a private rule is
  /// not. `phiBoundary` is (k+1) x 2, the first and last cells' basis
  /// functions at the two ends, which is what makes a total that reads a
  /// boundary value expressible at all (State::boundaryValue).
  ///
  /// Batched like ComputeOutputs, once per written slice, and announced in the
  /// evaluation plan as EvaluationKind::OutputTotals.
  ///
  /// Not pure virtual: a case declaring no totals is never called, and the
  /// default is what says so.
  virtual void ComputeOutputTotals(VectorRef, GlobalState const &, std::vector<Position> const &,
                                   Values const &, Matrix const &, Time) const
  {
    return;
  }

  std::vector<OutputSpec> const &outputs() const { return m_spec.outputs; }
  Index numOutputs() const { return static_cast<Index>(m_spec.outputs.size()); }

  /// The two kinds, counted apart: each hook's `out` is sized by its own kind
  /// and indexed in declaration order within it, so a case that interleaves
  /// them in the spec still reads row 0 as its first profile and entry 0 as
  /// its first total.
  Index numOutputProfiles() const { return countOutputs(OutputKind::Profile); }
  Index numOutputTotals() const { return countOutputs(OutputKind::Total); }
  std::string const &outputGroupName() const { return m_spec.outputGroup; }

  std::map<int, std::string> subVars = {{0, "u"}, {1, "q"}, {2, "sigma"}, {3, "S"}};

  /// The geometry at x for the state y. Set by the solver that runs this case --
  /// in initialize(), to its own geometryAt when a field or equilibrium model is
  /// attached, or cleared when there is none -- so a case can fill State::geom
  /// outside the residual path, where the solver fills it. Diagnostics are the
  /// one such place.
  ///
  /// `slots` names the geometry the source supplies, in State::geom's order --
  /// the field or equilibrium model's spec, which is the only thing that knows
  /// them. A Python case's state view indexes geom by these names.
  /// Batched: one call carries every point wanted, and `out` is
  /// (slots, points.size()). An equilibrium serves a whole point set from one
  /// snapshot, so a per-point provider made a model that solves once a call
  /// solve once a point for an answer it already had.
  using GeometryProvider =
      std::function<void(MatrixRef out, DGSoln const &y, std::vector<Position> const &points, Time t)>;
  void setGeometryProvider(std::vector<std::string> slots, GeometryProvider provider)
  {
    geometryNames = provider ? std::move(slots) : std::vector<std::string>{};
    nGeometryProvided = static_cast<Index>(geometryNames.size());
    geometryProvider = std::move(provider);
  }

  /// The names of the geometry slots this case is being handed, or none when
  /// no field or equilibrium model is attached.
  std::vector<std::string> const &geometrySlotNames() const { return geometryNames; }

  /// The output points of the slice being written, for the C++ diagnostics
  /// hooks. A case's writeDiagnostics asks fillGeometry at every output point,
  /// once a variable, and each ask was a single-point provider call: nAux x
  /// nOutputPoints of them a write, for a table the source could serve in one.
  ///
  /// The geometry is filled on first use rather than when the slice is
  /// installed, so a case that reads no geometry in its diagnostics pays
  /// nothing at all. It carries *every* slot, in spec order, because that is
  /// what State::geom(i) indexes -- the written slots are a subset chosen by
  /// configuration, and serving from those would renumber them.
  struct OutputSlice
  {
    std::vector<Position> points;
    Time t = 0.0;
    mutable Matrix geometry; ///< (slots, points.size()), filled on first use
    mutable bool filled = false;
  };

  /// Installed by the solver around a write and cleared after it. Null at every
  /// other time, so fillGeometry falls back to asking for the one point.
  void setOutputSlice(OutputSlice const *slice) { m_outputSlice = slice; }
  OutputSlice const *outputSlice() const { return m_outputSlice; }

protected:
  /// Fill s.geom() at x for the state y, as the residual would. Leaves it empty
  /// when no field or equilibrium model is attached, which is what the residual
  /// does too.
  void fillGeometry(State &s, DGSoln const &y, Position x, Time t) const
  {
    if (!geometryProvider)
      return;

    // Served from the slice when this is one of its points: a write asks at
    // every output point in turn, and the source can give the whole table in
    // one call. The time has to match -- the restart file is written at the
    // last slice's state and time, and a stale slice would answer for the
    // wrong one.
    if (m_outputSlice && m_outputSlice->t == t)
    {
      std::vector<Position> const &pts = m_outputSlice->points;
      auto const it = std::find(pts.begin(), pts.end(), x);
      if (it != pts.end())
      {
        if (!m_outputSlice->filled)
        {
          m_outputSlice->geometry =
              Matrix::Zero(nGeometryProvided, static_cast<Eigen::Index>(pts.size()));
          geometryProvider(m_outputSlice->geometry, y, pts, t);
          m_outputSlice->filled = true;
        }
        s.geom() = m_outputSlice->geometry.col(static_cast<Eigen::Index>(it - pts.begin()));
        return;
      }
    }

    Matrix g = Matrix::Zero(nGeometryProvided, 1);
    geometryProvider(g, y, std::vector<Position>{x}, t);
    s.geom() = g.col(0);
  }

  /// y on its k+1 basis nodes with the geometry there filled at time t: the
  /// state the scalar constraints are handed, for InitialScalarDerivative to
  /// read the same. No geometry rows with no model attached.
  GlobalState nodalStates(DGSoln const &y, Time t) const
  {
    GlobalState states = y.evalOnNodes();
    if (!geometryProvider)
      return states;
    states.setGeometrySlots(nGeometryProvided);
    std::vector<Position> const points = y.getPoints();
    Matrix g = Matrix::Zero(nGeometryProvided, static_cast<Eigen::Index>(points.size()));
    geometryProvider(g, y, points, t);
    states.GeometryMatrix() = g;
    return states;
  }

public:

  virtual std::string getAdjointNames(Index pIndex) const { return "p" + std::to_string(pIndex); }

  std::optional<std::reference_wrapper<Values>> getSourceCache(Index var) { 
    if (m_sourceCache.size() > 0)
    {
      return m_sourceCache[var]; 
    } else {
      return std::nullopt;
    }
  }

private:
  GeometryProvider geometryProvider;
  OutputSlice const *m_outputSlice = nullptr;
  std::vector<std::string> geometryNames;
  Index nGeometryProvided = 0;

  std::string boundaryRowsMissing(char const *hook, BoundarySide side) const
  {
    return std::string("This physics case declares a TraceRow or FluxRow with no coefficients at its ") +
           (side == BoundarySide::Lower ? "lower" : "upper") + " boundary, which asks the case for the row, but it "
           "does not override " + hook + "(). Override BoundaryRows, dBoundaryRows and dBoundaryRows_dt, or give "
           "the row's coefficients in the spec.";
  }

  // Shared by the two boundary defaults above. Not .at(): out_of_range names a
  // vector, not the thing the case has to do about it.
  Value boundaryFallback(std::vector<Value> const &values, Index i,
                         char const *hook, char const *key) const
  {
    if (i < 0 || static_cast<std::size_t>(i) >= values.size())
      throw std::runtime_error(
          std::string("This physics case does not override ") + hook +
          "(), and has no fallback boundary values for variable " +
          std::to_string(i) + ". The default reads a table that only a restart "
          "fills, or that AutodiffTransportSystem loads from its "
          "[AutodiffTransportSystem] '" + key + "' key. Override " + hook +
          "(), or supply '" + key + "' with one entry per variable.");
    return values[i];
  }

protected:
  struct InitialDiagnosticState
  {
    DGSoln const *y = nullptr;
    DGSoln const *dydt = nullptr;
    double t = 0.0;
  };
  /// The state initialiseDiagnosticsAt was called with, while it runs; empty
  /// otherwise (a direct initialiseDiagnostics call has no state to offer).
  InitialDiagnosticState const &initialDiagnosticState() const { return m_initialDiagnosticState; }

private:
  InitialDiagnosticState m_initialDiagnosticState;

  Index countOutputs(OutputKind kind) const
  {
    return static_cast<Index>(std::count_if(m_spec.outputs.begin(), m_spec.outputs.end(),
                                            [kind](OutputSpec const &o) { return o.kind == kind; }));
  }

protected:

  bool restarting = false;
  std::vector<double> restart_Y_data;
  std::vector<double> restart_dYdt_data;
  // Declared *before* restart_Y/restart_dYdt, and that ordering is load-bearing:
  // members are destroyed in reverse declaration order, so the two DGSolns --
  // which hold this grid by reference -- die before it does.
  std::unique_ptr<Grid> restart_grid = nullptr;
  std::shared_ptr<DGSoln> restart_Y = nullptr;
  std::shared_ptr<DGSoln> restart_dYdt = nullptr;

  std::vector<Values> m_sourceCache; // since sources might be expensive to calculate, cache them for use in outputs

  std::vector<Value> uL, uR;
  // Whether uL and uR were recovered by setRestartValues rather than set by
  // the case, so that a later restart recovers them again and never overwrites
  // a case's own.
  bool lowerFromRestart = false, upperFromRestart = false;

  // Shared rather than copied: the solver keeps no copy of its own, and a case
  // that ignores the plan should not pay for one.
  std::shared_ptr<const EvaluationPlan> m_evaluationPlan;
};

#endif // TRANSPORTSYSTEM_HPP

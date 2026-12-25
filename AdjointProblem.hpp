#ifndef ADJOINTPROBLEM_HPP
#define ADJOINTPROBLEM_HPP

#include "DGSoln.hpp"
#include "Postprocessing.hpp"
#include "SystemSpec.hpp" // BoundarySide, for dBoundaryRows_dp
#include "Types.hpp"
#include <Eigen/Core>
#include <stdexcept>

class AdjointProblem {
public:
  virtual ~AdjointProblem() = default;

  // G = int I_h[g] dx: g evaluated at the k+1 basis nodes and its P_k
  // interpolant integrated exactly, i.e. the interpolatory weights w of each
  // cell dotted with g there. That is the functional dg differentiates --
  // assembleObjectiveGradient weights the nodal dg/dZ by diag(w) -- so this
  // and G_y are exactly a function and its derivative. An override that
  // integrates g some other way, such as the exact integral of g(u_h), reports
  // a different objective from the one the adjoint differentiates.
  //
  // Uses the batched gFn hook, whose default calls the pointwise one.
  virtual Value GFn(Index gIndex, DGSoln &y) const {
    const auto states = y.evalOnNodes();
    const auto points = y.getPoints();
    const Values g = gFn(gIndex, states, points);
    const Index nNodes = y.getBasis().Order() + 1;

    Value total = 0.0;
    for (size_t i = 0; i < y.getGrid().getNCells(); ++i) {
      const Vector weights = y.getBasis().getIntegrationWeights(y.getGrid()[i]);
      total += g.segment(i * nNodes, nNodes).dot(weights);
    }
    return total;
  }

  // The objective with the superconvergent scheme, where u* is the solution the
  // method actually delivers, so G is a functional of u* rather than of u_h.
  //
  // G = int I_h[g] dx, with g evaluated at the k+2 star nodes (u -> u*) and its
  // P_{k+1} interpolant integrated exactly: that is b1 . g, where b1 holds the
  // star basis's integration weights. The same quadrature is what
  // SystemSolver::assembleObjectiveGradient differentiates to build G_y,
  // so the reported objective and the reported gradient are exactly a function and
  // its derivative -- which is what makes the finite-difference check in
  // python/Tests/test_adjoint.py meaningful rather than merely close.
  //
  // Uses the batched gFn hook; the pointwise one is deprecated in the Python
  // trampoline. Cases wanting a different objective can override.
  virtual Value GFn(Index gIndex, DGSoln &y, Postprocessor const &pp) const {
    const GlobalState states = pp.evalOnStarNodes(y);
    const Values g = gFn(gIndex, states, pp.starPoints());

    const Index nStar = pp.starDoF();
    Value total = 0.0;
    for (size_t cell = 0; cell < y.getGrid().getNCells(); ++cell)
      total += pp.starWeights(cell).dot(g.segment(cell * nStar, nStar));
    return total;
  }
  // G = sum_j w_j g(states_j) over states the solver has built, nPerCell
  // nodes per cell and summed cell by cell. This is what a run reports when a
  // field model is attached, because only the solver can fill the states'
  // geometry rows; it is the same quadrature the two forms above use, on the
  // same nodes, so it is the functional dg differentiates.
  virtual Value GFnAtNodes(Index gIndex, GlobalState const &states,
                           std::vector<Position> const &points, Vector const &weights,
                           Index nPerCell) const {
    const Values g = gFn(gIndex, states, points);
    const Index nCells = static_cast<Index>(points.size()) / nPerCell;
    Value total = 0.0;
    for (Index cell = 0; cell < nCells; ++cell)
      total += weights.segment(cell * nPerCell, nPerCell)
                   .dot(g.segment(cell * nPerCell, nPerCell));
    return total;
  }

  // dG/dp|explicit on states the solver has built, the derivative of
  // GFnAtNodes: what a coupled run asks for, since only the solver can fill
  // the states' geometry rows. The default ignores the states and takes the
  // y-based form below -- right for a problem whose objective reads no
  // geometry. One that may read it differentiates sum_j w_j g(states_j) here.
  virtual Matrix dGFndpAtNodes(Index gIndex, GlobalState const &, std::vector<Position> const &,
                               Vector const &, Index, DGSoln &y, Postprocessor const *pp) const {
    return pp ? dGFndp(gIndex, y, *pp) : dGFndp(gIndex, y);
  }

  virtual Value dGFndp(Index gIndex, Index pIndex, DGSoln &y) const = 0;
  virtual Matrix dGFndp(Index gIndex, DGSoln &y) const {
    Values out(np);
    out.setZero();
    for (Index i = 0; i < getNpInternal(); i++) {
      out(i) = dGFndp(gIndex, i, y);
    }
    // cast to a row vector
    return static_cast<Eigen::Matrix<double, 1, Eigen::Dynamic>>(out);
  }

  // dG/dp|explicit with the superconvergent scheme: the derivative of the
  // objective GFn(gIndex, y, pp) reports, b1 . g over the star nodes with u*.
  //
  // The default is the form above, because a C++ case reports dG/dp through
  // dGFndp(gIndex, pIndex, y), which integrates for itself and leaves the
  // solver no nodal values to weight: such a case differentiates the u*-based
  // objective by overriding this. PyAdjointProblem has the batched dgFndp and
  // overrides it with the exact derivative.
  virtual Matrix dGFndp(Index gIndex, DGSoln &y, Postprocessor const &) const {
    return dGFndp(gIndex, y);
  }

  virtual void ComputePhysicsDerivatives(
      std::array<std::reference_wrapper<GlobalDerivativeArray>, NPHYSICS_FUNCTIONS>
          &&out,
      GlobalState const &states, std::vector<Position> const &abscissae) {
    GlobalDerivativeArray &dSigma_vals = out[0];
    GlobalDerivativeArray &dSource_vals = out[1];
    GlobalDerivativeArray &dAux_vals = out[2];
    for (Index i = 0; i < dSigma_vals.size(); i++) {
      dSigma(i, dSigma_vals[i], states, abscissae);
      dSources(i, dSource_vals[i], states, abscissae);
    }
    for (Index i = 0; i < dAux_vals.size(); i++) {
      dAux(i, dAux_vals[i], states, abscissae);
    }
  }

  // We're assuming Gfn = Int gFn dx for now
  virtual Value gFn(Index gIndex, const State &s, Position x) const = 0;
  virtual Values gFn(Index gIndex, const GlobalState &s,
                     std::vector<Position> const &abscissae) const {
    Values out(abscissae.size());
    for (size_t i = 0; i < abscissae.size(); ++i) {
      out(i) = gFn(gIndex, s[i], abscissae[i]);
    }
    return out;
  }
  virtual Matrix dgFndp(Index gIndex, const GlobalState &s,
                        std::vector<Position> const &abscissae) const {
    throw std::runtime_error(
        "Virtual function dgFndp only for use within python class.");
  }
  // For compute g_y
  virtual void dgFn_du(Index gIndex, VectorRef, const State &s, Position x) = 0;
  virtual void dgFn_dq(Index gIndex, VectorRef, const State &s, Position x) = 0;
  virtual void dgFn_dsigma(Index gIndex, VectorRef, const State &s,
                           Position x) = 0;
  virtual void dgFn_dphi(Index gIndex, VectorRef, const State &s,
                         Position x) = 0;

  // dg/d(state) at every node, for G_y. The one entry that is not pointwise is
  // out.Scalars(): it is dG/dmu, the derivative of the objective itself with
  // respect to each global scalar, already integrated -- for g = mu u that is
  // int u dx, taken with the quadrature G is. It arrives zeroed, which is right
  // for an objective that does not read the scalars.
  //
  // With a field model attached, out also carries one row per geometry slot:
  // dg/d(geometry) at each node, pointwise like the u, q, sigma and phi rows.
  // The solver contracts it with the quadrature weights and the field model's
  // dGeometry_dpsi into dG/dpsi, so a case reports a derivative of g and never
  // of G. It arrives zeroed, which is right for an objective that reads no
  // geometry.
  virtual void dg(Index gIndex, GlobalState &out, GlobalState const &states,
                  std::vector<Position> const &abscissae) {
    const bool geometry = out.GeometryMatrix().rows() > 0;
    for (size_t j = 0; j < states.size(); ++j) {
      dgFn_du(gIndex, out.Variable(j), states[j], abscissae[j]);
      dgFn_dq(gIndex, out.Derivative(j), states[j], abscissae[j]);
      dgFn_dsigma(gIndex, out.Flux(j), states[j], abscissae[j]);
      dgFn_dphi(gIndex, out.Aux(j), states[j], abscissae[j]);
      if (geometry)
        dgFn_dgeom(gIndex, out.GeometryMatrix().col(static_cast<Index>(j)), states[j],
                   abscissae[j]);
    }
  }

  /// dg/d(geometry slot) at one point, for an objective that reads State::geom.
  /// Arrives zeroed; an objective that reads no geometry leaves it so.
  virtual void dgFn_dgeom(Index, VectorRef, const State &, Position) {}
  // For computing F_p
  virtual void dSigmaFn_dp(Index i, Index pIndex, Value &, const State &s,
                           Position x) = 0;
  virtual void dSources_dp(Index i, Index pIndex, Value &, const State &s,
                           Position x) = 0;

  virtual void dSigma(Index i, GlobalStateDerivative &out, GlobalState const &states,
                      std::vector<Position> const &abscissae) {
    for (size_t j = 0; j < states.size(); ++j) {
      for (Index pIndex = 0; pIndex < getNpInternal(); ++pIndex) {
        auto &vout = out.Variable(j)(
            pIndex); // we use the variable to represent p derivatives
        dSigmaFn_dp(i, pIndex, vout, states[j], abscissae[j]);
      }
    }
  }
  virtual void dSources(Index i, GlobalStateDerivative &out, GlobalState const &states,
                        std::vector<Position> const &abscissae) {
    for (size_t j = 0; j < states.size(); ++j) {
      for (Index pIndex = 0; pIndex < getNpInternal(); ++pIndex) {
        auto &vout = out.Variable(j)(
            pIndex); // we use the variable to represent p derivatives
        dSources_dp(i, pIndex, vout, states[j], abscissae[j]);
      }
    }
  }

  virtual void dAux(Index i, GlobalStateDerivative &out, GlobalState const &states,
                    std::vector<Position> const &abscissae) {
    for (size_t j = 0; j < states.size(); ++j) {
      for (Index pIndex = 0; pIndex < getNpInternal(); ++pIndex) {
        auto &vout = out.Variable(j)(
            pIndex); // we use the variable to represent p derivatives
        dAux_dp(i, pIndex, vout, states[j], abscissae[j]);
      }
    }
  }

  virtual void dAux_dp(Index i, Index pIndex, Value &, const State &s,
                       Position x) {
    // This was `std::logic_error(...);` -- an exception object constructed and
    // immediately discarded, not thrown. The caller (dAux, and
    // SystemSolver.cpp:1436) then read back an untouched output slot, so a
    // missing aux parameter derivative produced a silently wrong gradient
    // instead of an error. No C++ adjoint problem overrides this; the Python
    // trampoline does.
    throw std::logic_error("nAux > 0 but no G derivative provided");
  };

  // dG_s/dp for the global scalar constraint s: the parameter derivative of
  // TransportSystem::ScalarG, taking exactly its arguments -- the state on the
  // k+1 basis nodes, one quadrature weight per node, and phiBoundary.
  //
  // (np, 1) when each parameter is one number. With spatialParameters it is
  // (np, nPoints), column m holding dG_s/d(p at physics node m), the nodes
  // getPhysicsNodes returns: the same discrete derivative as the rest of G_p,
  // so whatever weights G_s integrates the parameter with belong in it. A
  // boundary parameter is one number either way and reports in column 0.
  //
  // Required whenever the transport system has global scalars. A constraint
  // that does not depend on the parameters says so by returning zeros; the
  // default throws rather than assume it, because a missing term here is a
  // plausible wrong gradient beside a correct G.
  virtual Matrix dScalarG_dp(Index s, GlobalState const &y, GlobalState const &ydot,
                             std::vector<Position> const &abscissae,
                             Values const &weights, Matrix const &phiBoundary,
                             Time t) {
    throw std::logic_error(
        "The transport system has global scalars, so its adjoint problem must "
        "provide dScalarG_dp: the derivative of each scalar constraint with "
        "respect to the parameters (zeros if they do not enter it).");
  }

  // dR_f/dp for row f of an attached FieldModel's residual -- a coil current
  // or a boundary flux that is both in the field constraint and in the
  // parameter vector. Takes FieldResidual's arguments: psi and psi', the state
  // on the k+1 basis nodes (carrying du/dt when the model's spec reads it), one
  // quadrature weight per node. Shaped as dScalarG_dp: (np, 1), or
  // (np, nPoints) with spatialParameters.
  //
  // The gradient gains -z_psi(f) times it, z_psi being the field block of the
  // adjoint state. Unlike dScalarG_dp this has a default, an empty matrix,
  // meaning the field rows do not read the parameters: a FieldModel has no
  // notion of an adjoint parameter of its own, so a model that does read one
  // is the exception, and the adjoint problem that knows it is the one place
  // that can say so. field_adjoint_tests pins what an adjoint problem that
  // leaves it out gets for such a parameter: zero.
  virtual Matrix dFieldResidual_dp(Index f, Vector const &psi, Vector const &dpsidt,
                                   GlobalState const &states, std::vector<Position> const &points,
                                   Vector const &weights, Time t) {
    return Matrix();
  }

  virtual std::string getName(Index pIndex) const {
    return "p" + std::to_string(pIndex);
  };

  virtual bool computeUpperBoundarySensitivity(Index i, Index pIndex) {
    return false;
  };
  virtual bool computeLowerBoundarySensitivity(Index i, Index pIndex) {
    return false;
  };

  // The derivative of a general end's rows with respect to the parameters:
  // nVars x np, row r being d(row r)/dp. Only reached at a TraceRow or FluxRow
  // end, and only for a variable whose computeLower/UpperBoundarySensitivity
  // says so -- a Dirichlet datum goes through F_p and a Neumann or Mixed one
  // through L_global, neither of which needs this.
  //
  // A *linear data* row needs no override: its parameter is the datum c_r, and
  // SystemSolver fills that in itself (-1 in a trace row, -n in a flux row).
  // This exists for a hook row, whose c_r is whatever the case computed.
  // The arguments match TransportSystem's BoundaryRows hooks -- same side, same
  // face State -- so a case that computes its rows from the face can compute
  // their parameter derivative the same way. `out` is sized and zeroed by the
  // caller.
  virtual void dBoundaryRows_dp(BoundarySide side, State const &face, Time t,
                                Matrix &out) {
    throw std::logic_error(
        "A hook boundary row is declared a boundary sensitivity, but this "
        "AdjointProblem does not override dBoundaryRows_dp, so the derivative "
        "of its rows with respect to the parameters is unknown. A linear data "
        "row needs no override; a hook row does.");
  };

  int getNg() const { return ng; }
  int getNp() const { return np; }
  int getNpBoundary() const { return np_boundary; }

  int getNpInternal() const { return np - np_boundary; }

  // True if internal index ; false if boundary index
  inline bool isAdjointIndexInternal(int pIndex) const {
    return (pIndex < np - np_boundary);
  }

  inline bool areParametersSpatial() const { return spatialParameters; }

protected:
  int ng = 1;
  int np;
  int np_boundary = 0;

  bool spatialParameters =
      false; // whether the parameters have spatial dependence
};
#endif

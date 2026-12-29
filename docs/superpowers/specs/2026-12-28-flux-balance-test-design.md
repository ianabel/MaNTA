# Stopping a steady solve on power balance

**Status:** design, awaiting approval (2026-12-28). Nothing is built.

## Intent

A run has no calibrated measure of its own error (`TODO`, "Revisit a better error
measure for the discretisation"). What stalled that item was which quantity to
measure. Ian settled it on 2026-12-28: the flux, because a steady transport solve
is a statement of power balance. The flux through a surface equals the power
deposited inside it, so at every radius compare

    r = (flux needed for balance - flux from the flux model) / (flux needed)

The aim is one number a user can set in terms they already think in ("2% power
balance at every radius"), which stops the solve when it is reached and says so
when the mesh cannot reach it.

## Goals

1. Report `r`, per variable and per face, for any steady solve that asks.
2. A steady test that stops when `|r|` is at or below a target at every face.
3. Tell "the mesh is the limit" apart from "not converged yet".

## Non-goals

- Stopping early on an objective. That is the next piece of work.
- Choosing the target, the mesh or the degree automatically.
- Correcting for the error in the deposited power itself (see Limits).
- Time-marched solves, where `du/dt` is part of the balance.

## Anti-goals

- A run that uses none of this must be byte-identical to today's.
- The measure must not be described as an error bound. It is an estimate, and its
  measured range is what the docs quote.
- It must not cost a second sweep of the profile per iteration.

## Why it works

With the stored `sigma = -sigma_hat`, the scheme's numerical flux
`sigma n + tau (u - lambda)` is single-valued on each face, and testing the `u` row
with 1 makes its difference across a cell equal to the scheme's own integral of the
source. So a converged state is in balance to round-off on any mesh: balance
alone says nothing about the error. That is balance between faces. The flux at the
first face is only as good as the row that end imposes, hence the anchor below.

`q_h` integrates over a cell to exactly the jump in `lambda`, so it is the gradient
of a continuous profile. The model flux at `(lambda, q_h)` is therefore the flux
that profile would really carry, and for a source independent of the state the
needed flux is exact up to quadrature. `r` is then the relative error in the model
flux, with no unknown constant, whether or not the solve has converged.

### Measured

Throwaway script, one variable, `sigma_hat = x (0.2 + C max_soft(|q| - 1)) q` with
`C` = 1 and 20, `k` = 1 to 3, 5 to 20 cells, tau = 1, zero flux at the axis.
Heating either fixed or growing as `1 + u^2/2`. "True" is the relative error in
the model flux against `k = 6` on 40 cells; both are the largest over the faces.

- Converged, source integrated accurately: estimate/true is 0.95 to 1.04 over 36
  solves.
- Converged, source integrated by the scheme's own rule, which is what this design
  uses: 0.99 to 1.01 at `k` = 2 and 3 on 10 and 20 cells; 0.86 to 0.96 at `k = 1`.
- Part-converged, `k = 3`, 10 cells: the estimate follows the true error from
  above 100% down to its converged value. It reads up to 27% low while the error
  is over 100%, and within 3% once it is below 60%.
- `C = 20`, fixed heating, by step. The imbalance is the largest difference between
  the numerical flux and the deposited power, relative to that power:

  | step | imbalance | estimate | true |
  |---|---|---|---|
  | 4 | 1.9e-3 | 1.25 | 1.25 |
  | 6 | 3.3e-5 | 5.7e-2 | 5.7e-2 |
  | 7 | 1.2e-6 | 1.5e-2 | 1.5e-2 |
  | 10, converged | 1e-14 | 1.5e-2 | 1.5e-2 |

  So the imbalance cannot be used to decide that the algebra is done.
- One solve read 1.3e-2 on its way to a converged 2.5e-2. Hence two states running.

- A plain Neumann axis (`q = 0`, which is what most cases declare) does not pin the
  scheme's numerical flux: at convergence it leaked up to 1.2% of the peak flux
  through the axis on 5 to 10 cells. Anchoring the needed flux on that leak gave
  estimate/true of 0.53 to 1.29, and 3.9 once. Anchoring on the model flux at the
  datum gave 0.92 to 1.05 over 24 solves, `k` = 1 to 3, floor 0.1.

**Not measured:** more than one variable, exchange between channels, auxiliary
variables, global scalars, geometry, a Dirichlet lower end, `Superconvergent`, and
a flux that depends on `u`.

## Approaches

- **A. At the cell faces, with the scheme's own source integral. Chosen (Ian,
  2026-12-28).** Two flux evaluations per cell and no extra source evaluation. It
  does not see the interior of a
  cell.
- **B. Throughout each cell.** Catches an interior error a face misses, for extra
  flux and source evaluations at new points. The worst point was usually beside the
  axis. With the denominator floored at 10% of the peak it usually found nothing
  worse than A.
- **C. The existing dual-weighted estimate, with the flux at each radius as an
  objective.** It would include the error in the deposited power, but needs
  adjoints, one per radius, and is refused with global scalars or a field or
  equilibrium model.

## The measure

For variable `v`, on the face at `x_j`, from the cell on side `s`:

- **Model flux** `F`: `sigma_hat_v` at `faceStates(Y, t)`, which already builds the
  one-sided face states (`u` from the trace, `q` from the cell) and fills the
  geometry there. One batched `ComputePhysics` over the `2 nCells` points.
- **Needed flux** `N`: the source integrated from the anchor to `x_j` with the
  scheme's weights, on the source values the residual computed at the same state,
  plus the flux at the anchor. In the sign of `sigma_hat`, `N` falls by the
  integral of `S_v` as `x` rises.
- **Anchor:** an end whose condition gives the flux, the lower one if both do:
  - a zero-flux end (`zeroFlux`, or a `Mixed` row with only `d`): the flux in the
    datum;
  - a Neumann end otherwise: `sigma_hat` at the trace `u` and `q` equal to the
    datum, *not* `q_h` and not the numerical flux. At an axis this is zero.

  Any other end (Dirichlet, a general `Mixed` row, `FluxRow`, a case's own rows)
  is not an anchor. If neither end is, use the numerical flux at the lower face.
- **Ratio:** `r = (N - F) / max(|N|, floor * peak_v)`, where `peak_v` is the
  largest `|N|` over the faces of that variable. The floor defaults to 0.1.
- **Every face counts**, the axis included: there `N` is zero and the floor is what
  makes the ratio defined.
- **No flux at all:** if `peak_v` is zero, the variable passes when `F` is zero to
  round-off. Otherwise it fails, and the warning names the variable.

The value of a state is the largest `|r|` over its variables and faces, each divided
by that variable's target when the test is on.

## The stopping test

`SteadyStateTest = "FluxBalance"`, for `Newton` and `PseudoTransient`, in the loop
that serves `NewtonStep` and `Objective`. The names are generic because the core
holds no physics.

- **Which states:** the state whose residual has just been evaluated: the start of
  each damped step, and each iterate of an undamped solve. A solve in `Newton` mode
  is one undamped solve, so testing only between steps would not be enough.
- **Pass:** at or below target at two such states running. A rejected or undone
  step clears the count. **The solve returns the second passing state itself**, not
  the iterate a further correction would give, so `Converged` always means the
  reported number met the target.
- **Auxiliary variables:** the ratio does not see the constraints `G_j = 0`
  converge, so for a case that has them a pass also needs the last correction to
  each, at its largest, to be at or below the smallest target times that variable's
  largest magnitude.
- **Mesh-limited:** the value is above target, and either
  - the `NewtonStep` test passes, or
  - over two consecutive undamped corrections, no face's `r / target` changed by
    more than 10% of the largest `|r| / target` **among the variables still above
    target**, and each correction was at most half the size of the one before.

  Only full undamped corrections count: a small `dt`, a bound (`BoundStepFraction`)
  or a limited correction (`maxNewtonStep`) also makes the change small. The
  halving rules out a slowly converging solve. The solve returns, with a new outcome
  `MeshLimited`, a warning giving the value, the worst face and variable, and the
  advice to refine or raise the degree.
- **A `run_ss()` that ends mesh-limited returns normally** with that warning, as
  `Stalled` does.

## Interface

| key | meaning |
|---|---|
| `SteadyStateTest = "FluxBalance"` | stop on it |
| `FluxBalanceTolerance` | the target, one value or one per variable; required by the test, no default |
| `FluxBalanceFloor` | the floor, as a fraction of the peak; default 0.1 |
| `MeasureFluxBalance` | report it at the end of a steady solve under any test; default false |

`steadyStats()` gains `flux_balance` (the largest `|r|`), and the per-face values,
the needed and model fluxes and the face positions as arrays.
`SteadyStateStepDiagnostics` gains a column under the test. The end-of-solve report
gives the value and where it is worst.

## Refusals, at configuration

- `SteadyStateSolver = "TimeMarch"`, for the test and the measure.
- The test with a `FieldModel`: the ratio does not see the field equations
  converge. The measure is allowed, and so is an `EquilibriumModel` for both.
- The test with global scalars, for the same reason. The measure is allowed.
- The test with degree or mesh adaptation or a ladder, whose drivers would need a
  meaning for `MeshLimited`. The measure is allowed.
- `FluxBalanceTolerance` without the test.

## Constraints

- The new face evaluation is a new `EvaluationKind` in `evaluationPlanFor`, and its
  geometry call is announced, only when the test or the measure is on. Cases that
  serve only announced points depend on it.
- Cost with the test on: one batched `ComputePhysics` on the `2 nCells` faces per
  tested state, plus one point where the anchor is a Neumann end. That entry point
  returns sources too, and they are ignored. Nothing is added at the physics nodes
  and no Jacobian is built.
- Nothing a run changes may survive into the next on a reused solver.
- A sliced solve must reach the same state as an unsliced one, so the two-state
  count and the previous ratios carry across slices.

## Limits, to be stated in the docs

- With heating that depends on the state, `N` carries the error of the profile it
  was computed from. It was at most 2% at convergence here. Stronger feedback,
  such as alpha heating, could make it larger.
- A small flux error implies a small gradient error in stiff transport. Where
  transport is weak it does not.
- With no anchor at either end, a common offset in the numerical flux is not seen,
  and it need not vanish at convergence.

## Done when

- C++ tests on a manufactured problem hold estimate/true to 0.9 to 1.1 at `k` = 2
  and 3, for fixed and state-dependent sources and for both a zero-flux and a plain
  Neumann axis, and fail if the sign of either flux
  is flipped.
- The same comparison has been run for two coupled channels, a flux depending on
  `u`, a Dirichlet lower end, `Superconvergent`, auxiliary variables and geometry
  from an `EquilibriumModel`, and the docs quote the result.
  **If a case falls outside 0.8 to 1.25, bring it back before shipping the test for
  that case.**
- Each outcome, each refusal, the two-state rule and slicing have a test.
- Counters confirm the cost above, and `cmp` confirms the inert case.
- `docs/running.rst`, `docs/configuration.rst`, `docs/dev/solver.md` and the `TODO`
  item are updated.

## Left to the builder

Class and function names, how the residual's source values are kept for reuse, how
the convergence callback is arranged, and the layout of the arrays in Python.
The thresholds (10%, the halving, two states, the 0.1 floor) are proposals; change them on evidence and
record it here.

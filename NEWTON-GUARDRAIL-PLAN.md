# A fraction-to-the-boundary step rule for bounded variables, and what KINSOL would need — design

Steps 1-3 are **on `main`** (`guardNewtonCorrection`, and the
`BoundStepFraction` key); the rest of this file is the design they follow,
written 2026-12-11 against `main` at 45cedbe and SUNDIALS v7.9.0 (312fc0f36,
`~/projects/sundials/src`) from reading the code. §8 records what was decided
and measured when they were built.

Steps 4-5 are design only, and **blocked upstream**: they need a step hook in
KINSOL beside the convergence-test hook, and §8 records that nothing was sent.
There is no work here until SUNDIALS carries it.

Ian's direction, 2026-12-11: add the step rule as a final guardrail, and, since
the Newton solver is being changed anyway, see how big a patch it would be to
give KINSOL the features MaNTA wants.

The guardrail is the second of two layers for positive quantities. A further
layer, positivity by choice of variable (`w = log n`, `ACCUMULATION-PLAN.md`),
is parked: measured on Shestakov's problem, it reached less far than the
density and needed a Newton step limit of its own.

1. **The declared bound** (`Bounds.cpp`): the model is never evaluated at a
   breaching state, and no breaching state is accepted. This keeps the model
   out of the region where it is undefined.
2. **This plan:** a Newton step may cover at most a fraction `tau` of the
   remaining distance to the bound, so iterates cannot run up to it in one
   step. This changes the path of the iteration, never its fixed point.

## Status

| step | what | state |
|---|---|---|
| 1 | the ratio test, beside `boundViolation` | built |
| 2 | the rule in the NewtonStep loop, with the convergence test told | built |
| 3 | statistics, docs, the paper's sentence | built; §8 now carries the measurement the paper's sentence was waiting on |
| 4 | the KINSOL patch: a step hook, beside the convergence-test hook | design; upstream |
| 5 | the Residual (KINSOL) path on the hook, once a release carries it | design |

---

## 1. The problem

A bound is checked as pass or fail. A Newton correction that takes a density
from 1 to 1e-12 is accepted, and the model is then evaluated there. For a model
whose Jacobian diverges as `u -> 0`, such as Shestakov's
`d sigma_hat/du = -2 D0 q^3/u^3`, the next correction is useless, and the solve
spends its continuation steps backing off. A refused step cuts `dt` by four;
nothing in the step itself pulls the iterate back from the bound.

Interior-point methods use the standard rule: never let a step consume more
than a fraction `tau` of the distance to a bound (IPOPT's
"fraction-to-the-boundary" rule, `tau = max(0.99, 1 - mu)`). KINSOL applies a
crude version to its own constraints: `KINConstraint` (`kinsol.c:1777-1801`)
scales the step by `0.9 * min_i |u_i|/|p_i|` over the violating components.

MaNTA does not use KINSOL's or IDA's constraints, for reasons
`docs/dev/solver.md` ("Bounds") records: they bound only at zero, they act on
the coefficients rather than on `u*` at the star nodes, and they project a
small violation onto the bound instead of refusing it. The same reasons rule
out KINSOL's rule here. The rule has to act on MaNTA's own checked values.

---

## 2. The rule

For each checked value `v_p` of a bounded variable, with limit `l_p` and
change `d_p` under the full correction:

```
lambda_max = min over p with d_p < 0 of  tau (v_p - l_p) / (-d_p)
lambda     = min(1, lambda_max)
```

and the correction is scaled by `lambda`.

* **The checked values are the ones `boundViolation` checks** (`Bounds.cpp:111`):
  the `k+1` nodal coefficients of `u`, or `u* = B11 q + B12 u` at the `k+2` star
  nodes under the superconvergent scheme. Both are linear in the state, so `d_p`
  is the same map applied to the correction, and the test is closed-form: one
  pass over the bounded variables, the cost of one `boundViolation`.
* **`BoundCheck = "WholeCell"`.** The minimum of a cell's interpolant is not
  linear in the state. Take `lambda` from the nodes, then check the cell minimum
  at `uPrev + lambda * delta` with `PolynomialMinimum` and halve `lambda` until it
  holds. The minimum of `v + lambda d` over the cell is concave in `lambda`, so
  the set of admissible `lambda` is an interval and halving finds a point in it.
* **The whole step is scaled, not each component.** That keeps the Newton
  direction. `maxNewtonStep` clips components, because on GF1 the runaway was a
  single degree of freedom; this rule is about the distance to a bound and
  applies to every component together.
* **`NonNegative` bounds** have limit `-eps` and the model sees `max(u, 0)`. The
  rule uses the limit, `-eps`, as the bound.
* **`tau`.** A configuration key, `BoundStepFraction`, default **0.9** (KINSOL's
  value; IPOPT's 0.99 is for a barrier method whose iterates must stay strictly
  interior). **Decision for Ian:** the default, and whether the rule is on by
  default for bounded variables (§6).
* **Inert when unused.** No bounded variable, no rule: the function returns at
  once, and every run without a bound is byte identical by `cmp`. No case in
  `PhysicsCases/` declares a bound, so that is every regression config.

---

## 3. Where it goes: the NewtonStep loop

The default steady path (`SteadyStateTest = "NewtonStep"`) runs on SUNDIALS'
generic Newton, `SUNNonlinSol_Newton`, with MaNTA's callbacks
(`SteadyState.cpp:182-190`). Every correction passes through `nlsLSolve`
(`SteadyState.cpp:251-282`), which already calls `limitNewtonCorrection` on it,
and `nlsSys` has just stored the iterate the correction is taken from as `nlsU`
(`SteadyState.cpp:197`). So:

* **The rule runs in `nlsLSolve`, after `limitNewtonCorrection`**, on `nlsTmp`
  with `nlsU` as the current state. That covers the damped single iteration of
  every continuation step and every iteration of the undamped solve.
* **The relaxation of the reversal safeguard** (`nsLambda`, applied when `Y` is
  formed, `SteadyState.cpp` about line 615) multiplies afterwards. A shorter step
  along the same line stays admissible, so the order is safe.
* **`refuseBreach` stays as the backstop** (`SteadyState.cpp:625`). With the rule
  in place a breach can come only from round-off or from the `WholeCell` check
  failing to converge, and both are counted.

### 3.1 The trap: a shortened step must not pass the convergence test

`nlsConvTest` (`SteadyState.cpp:284`) measures the correction it is handed. A
correction shortened by the rule can be arbitrarily small, while the iterate is
nowhere near converged: near `u = 0` the error weights are dominated by `atol`,
and `tau * u` can be far below them. The test would then accept it, at its
`stoppedMoving` branch ("round-off in the error weights") or through the
`R/(1-R)` factor of a rate the shortening itself produced.

So:

* `nlsLSolve` records `nlsStepShortened` for the iteration, with the factor.
* `nlsConvTest`, on a shortened iteration, returns **continue**: no
  convergence, no `stoppedMoving`, and no update of the rate estimate, whose
  ratio of norms the shortening falsifies.
* The undamped probe's abandonment test (rate above 0.9) also skips a shortened
  iteration, for the same reason.
* A run of shortened iterations up to `newtonMaxIters` ends the solve
  unconverged, like any other, and the loop answers it by damping.

KINSOL has the same issue with its own constraints and answers it the same
way. After `KINConstraint` shortens a step, a step below `scsteptol` returns
`STEP_TOO_SMALL` ("stuck"), not convergence (`kinsol.c:1334-1340`).

`maxNewtonStep` has the same issue in principle: a clipped correction is
shorter than the true one. It is benign only because a clipped component stays
at the limit `L`, which is far above the convergence threshold for any sane
limit. **The same flag should cover it**, which closes the hole rather than
relying on that.

### 3.2 What the rule does not touch

* **Time marching (IDA).** IDA's step-size control is the guardrail in time: a
  refused residual or a breaching corrector (`idaBoundedNLS`) cuts the step.
  Shortening IDA's corrections would bias its convergence-rate estimate and its
  local error estimate, which compares predictor and corrector. And the
  linear-solve wrapper (`SunLinSolWrapper::Solve`) does not see the iterate the
  correction is taken from. Recorded as deliberately not done.
* **`IDACalcIC`.** It has its own line search, and the same objections apply.
* **The Residual test (KINSOL).** `SunLinSolWrapper::Solve` does not see the
  iterate here either, and KINSOL's own constraint mechanism is unsuitable
  (§1). Until KINSOL has a step hook (§5), the Residual path keeps refusal
  only, and the docs say so.

---

## 4. Statistics, docs and the paper

* `SteadyStepStats` gains the number of shortened iterations and the smallest
  factor, and the step record's closing note names them
  (`closeRecord`, as "result breaches a bound: rejected" is named now).
* `docs/running.rst` "Bounded variables" describes the rule and the key;
  `docs/dev/solver.md` "Bounds" gets the convergence-test trap of §3.1;
  `ConfigSchema.cpp` gets `BoundStepFraction`.
* **The paper.** This is a step-length rule, not a change to the method, so it
  gets at most one sentence in §4.3, beside the existing refusal. It is not a
  future-work item.

## 5. Tests

* **The ratio test against a closed form**: a single cell with known `v_p` and
  `d_p`, plain and superconvergent; `lambda` equal to the hand value; and the
  `WholeCell` case, where the nodes admit a step that the interpolant's minimum
  does not.
* **No shortened step converges**: a case whose correction is cut to `1e-12` of
  itself near `u = 0` must not end the solve on it. Without the §3.1 change this
  test passes the solve wrongly, so it pins the trap.
* **The fixed point is unchanged**: on the bounded-variable fixtures
  (`VariableBoundTests.cpp`) and on Shestakov in `n`, the converged state with
  the rule on equals the state with it off, to the solve tolerance, wherever
  both converge.
* **The measurement it exists for**: Shestakov in `n` at the paper's
  resolutions, with the rule on and off, counting refused steps and visits per
  point. If the rule does not reduce refusals there, it is not earning its
  place, and that is a result.
* **Byte identity** on every regression config without a bound.

---

## 6. KINSOL: what MaNTA wants and how big the patch is

### 6.1 What MaNTA's own loop has that KINSOL lacks

| feature | in MaNTA's NewtonStep loop | in KINSOL 7.9 |
|---|---|---|
| stop on the Newton correction (IDA's test, masked, rate-guarded) | `nlsConvTest` | no; `fnormtol` and a "stuck" step test only |
| Jacobian reuse across iterations | rebuilt in `nlsLSolve` | yes, `KINSetMaxSetupCalls` |
| a bound on derived values (`u*`), refused, not projected | `refuseBreach` | constraints at zero on components, projected by 0.9 |
| fraction-to-the-boundary at MaNTA's limits | this plan | only for its own constraints |
| per-component step limits | `limitNewtonCorrection` | a scalar `mxnewtstep` on the scaled norm |
| reversal safeguard (cosine of successive corrections) | `nsLambda` | no |
| refuse a state before evaluating it | `refuseBreach` before `steadyResidual` | only by a recoverable system-function error, after the call |
| a stop on objectives (`"Objective"`) | `objectiveVerdict` in the test | no |

### 6.2 Two hooks cover all of it

**A convergence-test hook** is already designed:
`docs/superpowers/specs/2026-10-12-kinsol-convergence-test-hook-design.md`.
`KINSetConvTestFn`, called after the step is final and before `F` is evaluated
at the new iterate. That design estimates about 120 lines of C. It carries the
correction test, the masked norm, the rate guard and the objective stop.

**A step hook** is the new piece:

```c
/* Called on the Newton step pp after the mxnewtstep and constraint scaling,
   before the convergence test and before F is evaluated at uu + pp. The hook
   may modify pp in place. *modified reports whether it did. Returns 0 on
   success, > 0 for a recoverable failure (the step is refused and KINSOL
   proceeds as for a recoverable system-function error), < 0 to stop. */
typedef int (*KINStepFn)(long int iter, N_Vector uu, N_Vector pp,
                         N_Vector fval, sunbooleantype* modified,
                         void* user_data);
SUNDIALS_EXPORT int KINSetStepFn(void* kinmem, KINStepFn step_fn);
```

What it carries, in MaNTA's hands:

* the fraction-to-the-boundary rule of §2, on MaNTA's own values and limits;
* `limitNewtonCorrection`, per component;
* the reversal safeguard: the hook sees `pp`, and `user_data` can keep the last
  one;
* refusing a state before it is evaluated: a step whose result breaches
  returns `> 0` without a system-function call.

Placement: exactly where the constraint block is now, in both `KINFullNewton`
(`kinsol.c:1322-1346`) and `KINLineSearch` (`kinsol.c:1486-1510`), after it, so
that `pnorm`, `ratio`, `kin_stepl` and, under the line search, `rlmax` are
recomputed from the modified step as the constraint block recomputes them.
Newton strategies only. Picard and fixed point have no Newton step, and the
hook is not called there.

**One amendment to the convergence-test design follows from §3.1.** Its test
receives `delta` after scaling, so it cannot tell a converged step from a
shortened one. `KINConvTestFn` should also receive
`sunbooleantype step_modified`, set when the step hook or KINSOL's own
constraints shortened the step, so a test can refuse to converge on it.
KINSOL's own scaled-step test already treats a shortened, tiny step as
"stuck", which is the same judgement.

### 6.3 Size

* **C, `src/kinsol`:** the step hook is about 60-80 lines: a field and its
  initialisation in `kinsol_impl.h` and `KINCreate`; `KINSetStepFn` and two
  return-flag names in `kinsol_io.c`; the call, and the recomputation after it,
  at the two sites in `kinsol.c`. With the convergence-test hook, about 200 lines
  in all.
* **Tests:** a `test/unit_tests/kinsol/C_serial` test for each hook, plus the
  error-handling gtest for the new return codes; every existing test and
  example unchanged with no hook set.
* **Docs:** `doc/kinsol/guide/source/Usage/index.rst` (the optional inputs, the
  typedefs, the return flags), `Mathematics.rst` (the step and the stopping
  criteria), `CHANGELOG.md`, `doc/shared/RecentChanges.rst`.
* **Fortran:** `swig/kinsol/fkinsol_mod.i` and the regenerated `fmod_int32` and
  `fmod_int64`. Mechanical.
* **Python:** `bindings/sundials4py/kinsol` callback wrappers and their tests, in
  the pattern of `KINSetDampingFn`.

So: a small C change, with the usual surrounding PR obligations. `CONTRIBUTING.md`
warns that the team lacks resources for large additions. Recommended: one
issue describing both hooks and the use case, then two PRs, the convergence
test first.

### 6.4 Is it worth it

* **What it buys:** one Newton implementation for both steady tests. The
  Residual test would gain the guardrail, the reversal safeguard and
  pre-evaluation refusal. `nlsLSolve`'s re-implementation of Jacobian reuse
  would go.
* **What it costs:** MaNTA's SUNDIALS floor is 7.1.0
  (`cmake/MantaDependencies.cmake:234`), so the `SUNNonlinSol` path stays until
  the floor passes whichever release carries the hooks. Until then there are
  two paths, chosen by `check_symbol_exists(KINSetStepFn ...)`, and a CI leg on
  a SUNDIALS with the hooks to run the NewtonStep tests on both.
* **What it does not change:** the guardrail itself needs no KINSOL change on
  the default path. Steps 1-3 stand alone.

**Recommendation.** Build steps 1-3 in MaNTA's loop now. Open the SUNDIALS
issue for both hooks, since the convergence-test design was already waiting
for a reason to be sent and this is a second one. Move the Residual path, and
then possibly `NewtonStep` itself, onto KINSOL when a release carries them.

---

## 7. Open questions for Ian

1. **`tau`'s default**, 0.9 or 0.99, and **whether the rule is on by default**
   for bounded variables. On by default changes the path of every bounded run,
   not its answer. No case in `PhysicsCases/` declares a bound, so the
   regression configs stay byte identical either way; the runs that move are
   the bounded fixtures in `VariableBoundTests.cpp` and users' bounded cases,
   such as the mirror case in mirror-physics.
2. **Whether `maxNewtonStep` should share the §3.1 flag** now, as a fix in its
   own right, before the rest.
3. **The upstream route**: one issue for both hooks, then two PRs, as
   recommended; or keep MaNTA on `SUNNonlinSol` and drop the KINSOL path for
   NewtonStep permanently.

---

## 8. As built, and measured (2026-12-12)

**Decisions taken** (§7): `BoundStepFraction` defaults to **0.9** and the rule
is **on** for every bounded variable under the NewtonStep test; 1 turns it off.
`maxNewtonStep`'s clipped corrections share the convergence-test flag
(`nlsStepModified`). Nothing was sent upstream (steps 4-5).

**What changed from §3.** The rule and the clip run together in
`guardNewtonCorrection`. On a guarded iteration `nlsConvTest` returns continue,
clears the objective history, and the next whole correction becomes the rate's
new baseline (`nlsRateBase`), tested with `ss = NLS_SS_FIRST` as a first
iteration is. A damped step reports its unguarded norm as `firstCorrection`,
which is the loop's gauge for attempting an undamped solve.

**Checks.** Full ctest green (unit, regression, python); `docs` and
`stubs-check` clean; all 17 regression configs byte-identical to `main` by
`cmp`. `a_shortened_correction_never_ends_a_steady_solve` fails with the flag
disabled (the solve reports Converged at a state that solves nothing) and
passes with it: 56 shortened corrections, smallest factor 3e-38, ending
`OutOfSteps` with the case never handed a breach.

**The saturating-sink fixture** (`VariableBoundTests.cpp`): rule off, 11
continuation steps with 3 refused; rule on, 8 steps, 1 shortened, none refused;
the same answer to 1e-16.

**Shestakov in `n` with a Positive bound** (the measurement of §5), steady,
rtol 1e-6, atol 1e-3, NewtonStep at 0.33, the paper's five resolutions, wall
values 5e-2, 1e-2, 1e-3, 1e-6 and 0, from the shipped start (`u(0) = 1`) and
from the wall-matched one (`ACCUMULATION-PLAN.md` §3.4). Runs whose initial
condition already breaches (k = 1 at the smallest walls) are left out.

| start, solver | converged, rule off | converged, rule on | rule fixes / breaks | refused steps off / on | visits on/off, median (range) |
|---|---|---|---|---|---|
| shipped, PseudoTransient | 21/23 | 23/23 | 2 / 0 | 0 / 0 | 1.00 (1.00-1.10) |
| shipped, Newton | 21/23 | 23/23 | 2 / 0 | 0 / 0 | 1.00 (1.00-1.22) |
| matched, PseudoTransient | 13/24 | 16/24 | 7 / 4 | 27 / 0 | 1.00 (0.56-1.12) |
| matched, Newton | 19/24 | 22/24 | 4 / 1 | 0 / 1 | 1.22 (1.00-2.76) |

* The rule earns its place: 84 of 94 solves converge with it against 74
  without, and it removes the refusals. The shipped-start solves it rescues are
  `u_b = 0` at `k = 3`, both resolutions, under both solvers; why those fail
  without it was not traced.
* It is not uniformly better: 5 solves converge only without it, 4 of them
  pseudo-transient from the wall-matched start. Under Newton it costs a median
  22% more visits from that start, because each shortened iteration restarts
  the rate estimate.
* With the bound declared, the wall-matched start converges less often than
  the shipped one (13-19 of 24 against 21 of 23 with the rule off). Without the
  bound it converged in every one of these runs. At small walls the discrete
  solution there undershoots zero slightly (-6e-9 at 10 cells, `k = 3`,
  `u_b = 0`), which a Positive bound with no margin cannot accept.
* atol = 1e-3 is a third of the solution's scale at the smallest walls, so two
  converged runs that differ only in the rule can differ by up to 50% in
  relative L1 error. They are converged to that tolerance, not to the same
  discrete solution.

**Why the failures fail** (traced afterwards, on single runs with
`SteadyStateStepDiagnostics`):

* **The k = 1 entries left out**: the start's projection onto linears
  undershoots in the wall cell (-2.5e-4 from the shipped start, -2.3e-7 from
  the matched one), so the initial condition is refused before any solve.
* **Refusal alone, rule off**: an accepted step can land a node next to the
  wall within round-off of zero (1e-25 at `u_b = 0`). Every later damped step
  then breaches whatever `dt` is, and `dt` falls to 1e-28 over the remaining
  steps. This is the failure the rule exists for, and it rescues these runs.
* **Pseudo-transient from the matched start is mostly an artefact of the
  benchmark**: the first pseudo-time step is 1e3 (the configuration's
  `delta_t`), effectively undamped, and it throws the profile to `n` of order
  100 and below zero. Without a bound the iteration recovers through negative
  densities; with one it cannot. With `PseudoTransientInitialStep = 0.1`, six
  of the eight such failures with the rule on converge in 8-13 steps, and the
  rule never acts in them. So the matched pseudo-transient row above measures
  the start more than the rule.
* **The one Newton solve the rule breaks** (matched start, `u_b = 0.05`, 20
  cells, `k = 3`): from the matched start the first Newton correction has a
  norm of 3e9 in the error weights, and the next one undoes it. Without the
  rule the undamped solve converges in 18 iterations. With it, six shortened
  iterations slow the return, and the solve stops at the 20-iteration cap
  (`NewtonMaxIterations`) with the correction at 2.4. The damped fallback then
  starts at `dt = 1e3` and makes the same excursion.
* **Not traced**: why the first Newton correction from either start is that
  large (a candidate is the axis, where `q = 0` makes the flux, and with it the
  Jacobian, insensitive to both `u` and `q`); and the three solves that fail at
  20 cells whatever the rule and the initial step (pseudo-transient at
  `u_b = 1e-6` with `k = 2` and at 0 with `k = 3`; Newton at 0 with `k = 3`).

The paper's sentence (§4) waited for the branch, which merged in PR #126.

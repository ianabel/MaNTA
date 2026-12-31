# Geometry in the initial, boundary and output hooks — design

**Built and merged, 2026-12-31.** Every step 0-8 is on `main`. Steps 0-2
landed first and outside §10.1's order -- step 0 the day after this was written,
in PR #103 (b3fb22d), before the plan itself reached `main`, and steps 1 and 2
on 2026-12-26 in PR #136, whose own plan (`GEOMETRY-OUTPUT-PLAN.md`) records
what that took and the four corrections its tests forced. The rest followed in
§10.1's order, P0 (#138) through P8 (#154, #155, #156). **The Status table
below says which PR built each step, and what it was built as.**

This file is kept as the design record, with the steps as they were written.
It is therefore *not* a description of the code: several steps were built
differently from the design below. **§10 is the authority wherever this file
and the code disagree** -- read it first.

**Nothing in the code points here.** Twenty source and test files used to cite
this file by section, which asked a reader to open a plan to find out why their
code is shaped the way it is -- provenance, not explanation. Those comments now
either carry the reason themselves or cite `docs/`, which is the documentation
that ships; what reached `docs/` is the part of this design worth keeping, and
the rest is history. §§10.13-10.15 are the three defects the build found that nothing
in the design predicted, each one found by the first code that actually ran the
feature rather than by the test that was written for it.

Written 2026-12-01 against `main` at b3f4ba8 (PR #102, scalars beside geometry,
just merged), from reading the code only, so **nothing below §10 was measured
when it was written.** Every "costs N calls" is arithmetic from the code as it
stood that day, and PR #136 moved some of that code: §10 is the survey of this
file against the code of 2026-12-26. Every claim that something changes or does
not change a run was a prediction that its step's tests had to confirm before
it was trusted.

Ian's request, 2026-12-01:

> MaNTA should pass geometry into those hooks [the initial-value and
> boundary-value hooks]. Output -- we should design a better system. Ideally
> the Geometry object has an API for asking for output from a solved state (we
> can also add an API to warn MEQ what the output points are going to be in
> advance, as a performance win over post-hoc); MaNTA has hooks for physics
> modules to add other outputs etc (maybe we want to write out some derived
> quantity rather than post-process), and they should have access to geometry.

The driving case is GridFire's mirror case
(`~/projects/manta/mirror-physics`, branch `feat/meq-coupling`, pure
`manta.jax`) coupled to MEQ through a Python `manta.EquilibriumModel`
(`~/projects/meq/source/python/meq/manta.py`). The design is general: every
piece covers a `FieldModel` and a C++ `EquilibriumModel` too.

## Status

| step | what | state |
|---|---|---|
| 0 | steady-state output time; output failures masking solver failures | **built**, PR #103 |
| 1 | the geometry plan: every point set announced to the source in advance | **built** (`GEOMETRY-OUTPUT-PLAN.md` tasks 1-3): `GeometryPlan.hpp`, `geometryPlanFor`, `prepareGeometry` on both models and the Python trampoline, and `every_geometry_call_is_announced` holding both directions. Two corrections to the design are recorded in §1.2 below |
| 2 | geometry output: one batched call per write, off the run's cache, slots selectable | **built**: the batched call, the separate output cache and `WriteGeometry` by `477f96d` (2026-12-03, two days after this was written and without reference to it); `OutputGeometry`, `FieldSlot::output`, the `GeometryOutputSlots` key and the fill-value guard by `GEOMETRY-OUTPUT-PLAN.md` tasks 4-6. **D2 and §1.1 below are the design, not the code**; `GEOMETRY-OUTPUT-PLAN.md` §1 and §1.2 have the accounting |
| 3 | a geometry source's own output group | **built** (P4): `ModelOutput`, the three hooks on both models, `FieldModelEquilibrium`'s forwarding, `writesOutput` on both specs, and the four naming refusals. The Python half is **built (P8b)**: `manta.OutputGroup` as a per-call handle (§10.14), the three hooks on `manta.EquilibriumModel`, and `writes_output`. `ModelOutput::addVariable` has no `timeDependent` argument -- see §10.8 |
| 4 | declared case outputs, handed geometry | **4a built** (P3): `SystemSpec::outputs`, `ComputeOutputs`, the `Output` plan site and the `Outputs` group -- profiles only. **4b' built** (P6): `OutputKind`, `OutputSpec::kind`, `ComputeOutputTotals`, `numOutputProfiles`/`numOutputTotals`, the `OutputTotals` plan site, the `AtOutput` basis-node geometry site (the widening), and `totalStatesAt`/`computeDeclaredOutputTotals`. The Python half is **built (P8b)**: `manta.Output`, `manta.OutputKind`, `SystemSpec.outputs`/`outputGroup`, both trampolines keyed by output name, and `manta.jax`'s `output` / `output_total`. The `outputSlice()` accessor shipped in P1. Two rulings in §10.11 |
| 5 | initial state with geometry (two-stage) | **5a built** (P5): `InitialProfilesAt`, `InitialEquilibrium`, `InitialFieldFromProfiles`, `InitialState`, `InitialScalarValueFromState`, the warm-start seed, the derived `q0`, `GeometryCadence::OncePerRun`, the `InitialState` plan site, the measurement line, and the opt-in Picard loop with `InitialGeometryIterations`. **5b built** (P5b): `EquilibriumModel::ReadRestart`, `FieldModel::{WriteRestart, ReadRestart}`, `FieldModelSpec::writesRestart`, `FieldModelEquilibrium`'s forwarding, `SystemSolver::{setRestartPath, readModelRestart, modelRestartPath, haveEquilibriumAt}`, `restartFileFor`, and the gate split. The Python half of both is **built (P8c)**: `SystemSpec.initialStateReadsGeometry`, `InitialProfilesAt`, `InitialState`, `InitialScalarValueFromState`, `InitialEquilibrium`, `ReadRestart`, and `manta.jax`'s `initial_profiles` / `initial_state`. It is what first ran stage 3 with a scalar that reads the geometry, and found §10.15. The three new hooks are *not* overloads -- see §10.9 |
| 6 | boundary values with geometry: Dirichlet, every tier forward | **built** (P2): `BoundaryValue` and its two derivatives, `SystemSpec::boundaryReadsGeometry`, `assembleBoundaryData(Y, t, dt)`, the tier-2 `A1` entries and tier-1 `ReducedBlocks::boundaryAg`, and both refusals. **One of those refusals is retired by P7** -- a datum is no longer Dirichlet-only. The Python half is **built (P8a)**: `SystemSpec.boundaryReadsGeometry`, the three trampolines handed a named read-only geometry view, the class attribute on `manta.TransportSystem`, and `manta.jax`'s `boundary_value` with its two gradients. It is also what first *ran* the feature against a real field model, and found the initial-condition ordering bug in §10.13 |
| 7 | Neumann and Mixed data with geometry at tiers 1 and 2 | **built** (P7), on `BOUNDARY-CONDITIONS-PLAN.md`'s step 6 rather than on this one (D7): `boundaryDatumTraceRows`, `A1_trace` and its transpose, `ReducedBlocks::boundaryTraceAg`, the widened `AdjointCouplingOperator::applyCT`, and the retired refusal. It covers a **linear general row** too, not only Neumann and Mixed -- see §10.12, which also records what the transposition actually cost and one prediction here that did not hold |
| 8 | the transposed boundary coupling, for adjoints | **built at tier 2** (P2), and it arrived free exactly as predicted: nothing was written for it, because `assembleAdjointOperator` rebuilds `A1` from the forward blocks and transposes wholesale. **Tier 1 is the case the fallback was kept for** and is refused; see §10.7 |

Steps 0-2 fixed the immediate failure: a coupled run with output on failed at
its first write. **That failure was live until PR #136 merged on 2026-12-26**
-- `477f96d` had made it one refused call a slice instead of 103,243, which is
the same refusal -- and step 1's announcement is what fixed it.

The residue that left -- an `AutodiffTransportSystem` case with `nAux > 0` making
`nAux x nOut` single-point `Geometry` calls on every write -- went with the
batched provider and `outputSlice()` (PR #142): one call now serves the slice.
Steps 5 and 6 are what the mirror case needs for its physics, and 5 is the one
left.

---

## 1. The problem

### 1.1 Output fails, and is expensive when it does not

> **Stale in part since `477f96d` (2026-12-03).** The call count below, the
> warm-start defect and "there is no switch" are all answered on `main`; the
> refusal is not. `GEOMETRY-OUTPUT-PLAN.md` §1 says which is which, and is the
> authority where this section and the code disagree.

`initialiseFieldOutput` and `writeFieldTimeslice` (`NetCDFIO.cpp:244-300`)
write each geometry slot as a variable on the output grid, `OutputPoints`
(default 301) uniform points. They go through `geometryAt`
(`SystemSolver.cpp:357-366`), which asks for **one point and every slot**, and
keeps one slot:

```cpp
for (Index g = 0; g < nGeom; ++g)
    file.AppendToGroup(name, tIndex, geometry[g].name, [this, g, tEval](Position x) {
        Vector slots = Vector::Zero(nGeom);
        geometryAt(slots, y, x, tEval);   // Geometry(g, eq, {x}): all nGeom slots at one point
        return slots(g);
    });
```

That is `nGeom x nOut` single-point `Geometry` calls per write, each computing
`nGeom` slots. MEQ serves 343 slots a point, so a write is 343 x 301 = 103,243
Python calls. The writes are the t0 slice, every output slice, and the restart
file (`NetCDFIO.cpp:476`). In practice the first of those calls is refused:
MEQ serves geometry only at the points it froze at its first `Solve` (faces,
basis nodes, star nodes), and the output grid is none of them. **So a coupled
run with `WriteOutput = true` fails at its t0 slice.** There is no switch to
turn the geometry output off short of `WriteOutput = false`, which turns off
everything.

Three more defects sit on the same path (section 9 has the file:line for each):

* **On a steady solve, the slice is written at the label `STEADY_STATE_TIME =
  1.0`, not at `t0`**. The geometry and the diagnostics are evaluated at
  `t = 1`, which is not when the solve evaluated anything. The restart file
  writes at `tret = t0`, so the `.nc` and the `.restart.nc` disagree for any
  geometry with explicit time dependence. And because the equilibrium cache
  keys on `t`, an equilibrium run makes one extra `Solve` at `t = 1`.
* **Writing output can move an equilibrium run.** `equilibriumAt` holds one
  equilibrium. Output asks for one at the output state, IDA's interpolant at
  `tout`, which no residual was evaluated at. That replaces the cached
  equilibrium, and so replaces the warm start of the next residual's `Solve`.
  A model whose answer depends on its warm start within its tolerance (any
  iterative code; MEQ) therefore gives different trajectories with
  `WriteOutput` on and off. This has not been measured. Step 2's first test
  shows it red, or the claim goes.
* **On the failure paths, the output can mask the failure.** The time loop
  writes a slice before throwing "IDASolve could not complete", and the steady
  solve's `catch (...)` writes one before rethrowing. In both, a `Solve` that
  fails at the failing state throws first, and that exception replaces the
  solver's.

### 1.2 The initial and boundary hooks see no geometry

`InitialValue(i, x)`, `InitialDerivative(i, x)` and `InitialAuxValue(i, x)` are
pointwise, take no geometry, and are evaluated at **30 Gauss points a cell**
(the L2 projection, `SystemSolver.cpp:787`, `NodalBasis::abscissae()` being 15
long). `LowerBoundary(i, t)` and `UpperBoundary(i, t)` take no geometry either.

The mirror case evolves contents per unit x, `u = v <n>` with
`v = V'(x)/V_u`. Its initial values and its boundary data are therefore
functions of `V'`. Without geometry they fall back to the vacuum field. So:

* the initial contents are built on the vacuum `V'`, which the first
  equilibrium contradicts;
* **a Dirichlet condition on a content pins the wall content**, so the wall
  density `u/v` drifts as the equilibrium's `V'` moves. That is the wrong
  boundary condition, not a less accurate one.

The comment beside the geometry derivative hooks, "a geometry-dependent
boundary condition is out of scope" (`TransportSystem.hpp:709`), states the
present limit.

### 1.3 There is a chicken-and-egg at t0

For an `EquilibriumModel` the geometry is a function of the transport state:
`G = Solve(u, q, sigma, aux)`. Once the initial-value hooks read geometry, the
initial state is a function of the geometry. Neither exists first.

For a `FieldModel`, `psi` has its own initial value (`InitialFieldValue`), so
`Geometry(psi0, x, t0)` is known before the transport state is. That holds
exactly only if `psi` is differential. **For an algebraic `psi`, `IDACalcIC`
recomputes `psi` from the transport state while holding `u` fixed**, so the
same mismatch appears there, at the size of `psi0`'s error.

### 1.4 Python cases cannot write output at all

`initialiseDiagnostics`, `writeDiagnostics` and `finaliseDiagnostics` are not in
`PyTransportSystem.hpp` or `Python.cpp`. A Python or `manta.jax` case has no
way to add a derived quantity to the file, with or without geometry.

---

## 2. Rules carried from the tree

These rules shape every decision below. Each has cost real time here.

* **The evaluation plan is complete** (CLAUDE.md, `docs/dev/physics-cases.md`):
  a physics call at a point the plan does not list is a bug. A plan is a
  function of the configuration, never of the run.
* **A reused solver equals a fresh one, bit for bit.** State a run changes is
  reset in `initialize()`'s unconditional part (the `RF_cellwise` trap).
* **Inert when unused, checked by `cmp`.** Build `main`, run both binaries over
  every `Tests/RegressionTests/*.conf`, and compare the `.nc` and `.restart.nc`
  byte for byte.
* **The adjoint is the forward Jacobian's transpose, block for block.** Add a
  coupling to both, or refuse the adjoint.
* **Pin a value against a closed form, not only a rate.** A sign error in a
  boundary datum converges at the right rate to the wrong function. A
  manufactured solution consistent with an unchecked boundary condition reaches
  design order with the defect in place. Each end is pinned separately.
* **Declared as data, not inferred from an override** (`geometryDerivatives`,
  `EquilibriumResponse`). The plan and the refusals need to know which hooks
  read geometry before anything runs.

---

## 3. Decisions

### D1. Announce every geometry point set in advance: a geometry plan

**Recommendation.** Add `GeometryPlan`, the geometry source's counterpart of
`EvaluationPlan`. It lists every point set at which `Geometry`, `OutputGeometry`
and `applyResponse` will be asked, each set tagged with its use and its cadence:

* **`EverySolve`**: physics nodes, basis nodes, faces, boundary faces, and the
  tier-1 coupling points.
* **`AtOutput`**: the output grid.

`initialize()` delivers the plan, in its unconditional part, before the first
`Solve`, through `prepareGeometry(plan)` on whichever source is attached. It is
told only when the plan differs from the last one that model was handed, the
`deliverEvaluationPlan` pattern. `SystemSolver::geometryPlan()` builds it from
`evaluationPlan()` plus the boundary faces and the output points, so it is a
function of the configuration alone. **MaNTA then never asks for geometry at an
unannounced point**, and a test enforces that (step 1). A model may refuse
any other point.

This is Ian's "warn MEQ what the output points are going to be in advance",
generalised. It also replaces two pieces of MEQ guesswork:

* MEQ infers the transport degree from the first `Solve`'s point count;
* MEQ re-derives the star nodes with a copy of `Postprocessor::starPointsOn`'s
  arithmetic (`manta.py:75-84`), which must match bit for bit or every star
  node is refused.

The cadence tag is what makes announcing the output points a win rather than a
cost. If MEQ froze the output points as lines extracted on every `Solve`, it
would add 301 extractions to every residual's equilibrium. Tagged `AtOutput`,
MEQ can set those lines up once and extract them only in `OutputGeometry`.

**Rejected:**

* *`announceOutputPoints(points)` alone.* It solves the output case and leaves
  the residual points to inference, which is the fragile half.
* *Putting geometry points in the case's `EvaluationPlan`.* The case and the
  geometry source are different parties. The model is never handed the case's
  plan, and should not have to filter it.
* *Interpolating geometry from served points to the output grid.* Geometry is
  not a polynomial on the mesh. A spline through 1e5 slot values per write is a
  quantity nobody asked for, written as if it were the model's.

### D2. Geometry output: one call per write, its own equilibrium, selectable slots

**Recommendation:**

* **One call per write.** `writeFieldTimeslice` and `initialiseFieldOutput` make
  one `OutputGeometry(g, eq, outputPoints, slots)` call (a `FieldModel`:
  `OutputGeometry(g, psi, outputPoints, slots, t)`) and write the rows they get
  back. The defaults call `Geometry` and select rows: a `FieldModel` point by
  point, exactly as now, so its output stays bit for bit; an `EquilibriumModel`
  once over all the points.
  * `OutputGeometry` is distinct from `Geometry` because it may be expensive
    and may extract at points the residual never uses. A model that can serve
    new points after the fact (MEQ, from its session snapshot) overrides it.
* **The output's equilibrium is never the run's.** The output uses
  `outputEquilibriumAt(Y, t)`:
  * if the run's cache holds `(Y, t)` (as it does whenever the last residual
    was evaluated at the written state), reuse it;
  * otherwise `Solve` once, warm-started from the run's cached equilibrium, and
    keep the result in a separate one-slot `outputCache`.

  Nothing on the output path writes `equilibriumCache`, so the run's
  trajectory cannot depend on `WriteOutput` through MaNTA's state. The restart
  file is written at the same `(Y, t)` as the last slice, so it reuses
  `outputCache`. Both caches are reset in `initialize()`'s unconditional part.
* **Choosing the slots.** `FieldSlot` gains `bool output = true`: the model's
  default choice, as data in its spec. MEQ marks its 325 per-node slots
  (`R_j_<i>`, `B_j_<i>`, `phi_j_<i>`, `n_j_<s>_<i>` at 65 nodes)
  `output = false`. The new configuration key
  `GeometryOutputSlots` overrides it:
  * absent: the spec's choice;
  * an array of slot names: exactly those;
  * an empty array: none, which is the switch that was missing.

  An unknown name is refused with the nearest one suggested, as any key is.
  Presence, not value, is the signal, as for `t_final`.
* **Physical time, not the label.** A steady solve writes its geometry, and
  hands its diagnostics, `t0`. `STEADY_STATE_TIME` stays the slice's label in
  `t`, which is what it is for. This is step 0.
* **A failure to produce output never fails the run.** If `OutputGeometry` or a
  model's output hook throws:
  * the slice's geometry is written as the netCDF fill value;
  * a warning names the model, the time and the message;
  * the run goes on.

  On the two failure paths, the output is attempted inside a guard and the
  solver's own exception is the one that propagates. This is the same bargain
  `finishRun` already makes for the adjoint: the solution is not optional.

**Rejected:**

* *Use the last residual's equilibrium for the output state.* It is free, and
  it is the wrong geometry for the written state, off by IDA's interpolation
  between steps. A written slice whose `u` and geometry belong to different
  states is worse than no geometry.
* *Write geometry at the solver's nodes instead of the output grid.* It costs
  MEQ nothing, since those points are served anyway, and it puts geometry on a
  different axis from every transport profile. Section 8 lists it as an
  option (Q1), not the default.
* *Let the model choose its slots only in code, with no key.* A user turning off
  a 343-slot dump should not need to edit the model.

### D3. A geometry source's own output

**Recommendation.** Both model types gain `initialiseOutput(out, eq_or_psi, t)`,
`writeOutput(out, eq_or_psi, t, tIndex)` and `finaliseOutput(out)`. The model
writes into **its own group**: the one named by `spec.name`, which already
holds `label`, `psi` and the slots. It writes through a `ModelOutput` writer
restricted to that group:

* time series and profiles on the run's `t` and output grid;
* arrays on dimensions of the model's own (`R`, `Z`, a flux label), with or
  without `t`;
* attributes.

MEQ's `psi(R, Z)` at each slice is `add_dimension("R", R)`,
`add_dimension("Z", Z)`, `add_variable("psi_RZ", ["t", "R", "Z"])` and
`put("psi_RZ", values, tIndex)`.

The writer is bound to Python as `manta.OutputGroup`, so a Python model writes
through MaNTA's open file rather than opening one of its own. A name that
collides with a slot, a DOF, `label` or another of the model's own variables is
refused at setup, naming both. The four naming refusals in `setFieldModel` and
`FieldModelSpec::validate` set the precedent: left to netCDF, the error names
`ncGroup.cpp` and neither the model nor MaNTA. The hooks run after MaNTA's own
writes to the group, on the same equilibrium (`outputCache`), at every slice,
and are bracketed by `finaliseOutput` before `closeOutputFiles()`.

**Rejected:**

* *The model writes its own file.* This needs no API, and MEQ can do it today.
  But it gives two files whose time axes must be kept in step by hand, a
  steady solve's `t = 1` label to reproduce, and a restart that knows nothing
  of the second file. It stays the fallback for a model that wants a format
  netCDF cannot hold.
* *Hand the model a raw `NcGroup` / `netCDF4.Group`.* No `netCDF4.Group` can be
  made from a C++ `NcFile` handle, and a raw C++ group lets a model write
  outside its group.

### D4. Case outputs, handed geometry

**Recommendation.** A case **declares** derived outputs as spec data and
**returns** their values. MaNTA does the writing. Two kinds:

* **`Profile`**: a value at each output point.
  `ComputeOutputs(out, states, points, t)`, where `states` is the state at the
  output points, with geometry rows. That is the state the physics would see
  there:
  * `u*` under `Superconvergent`, since the flux reads `u*`;
  * the `NonNegative` clamp applied, as in `physicsNodesAt`;
  * `VariableDot` when the case reads `du/dt`, and zero on a steady solve.

  Q6 asks whether that is the right `u`.
* **`Total`**: one number per slice, a time series.
  `ComputeOutputTotals(out, states, points, weights, phiBoundary, t)` on the
  `k + 1` basis nodes with their geometry. This is `ScalarG`'s signature, so
  an integral uses the run's own quadrature weights, which is a correctness
  matter here: `ScalarTestLD3`'s private rule was 8% off its own Jacobian.

The outputs go into one group, `Outputs` (renamable in the spec). Profiles are
on `(t, x)` and totals on `(t)`. They are written at every slice: the t0 slice,
each output time, the steady slice at physical time `t0`, and the failure
paths, under D2's failure rule. They are not written into the restart file:
they are functions of the state, which the restart file carries. A restarted
run's first slice is computed from the file's state.

The plan entry is two sites in the case's `EvaluationPlan`:

* `Output` (entry `ComputeOutputs`, cadence `PerOutput`, the output points);
* `OutputTotals` (entry `ComputeOutputTotals`, cadence `PerOutput`, the basis
  nodes).

Both are listed only when the spec declares outputs, so every existing case's
plan is unchanged. Two consequences are deliberate:

* **`Output` sites count for `==` but not for `evaluatesAtTheSamePointsAs`.**
  The case is told when the output points change. A `Fixed` case is not
  refused a reconfigure that only changes `OutputPoints`: output points change
  nothing the case compiled for the residual.
* **`PerOutput` is not a recurring cadence**, so `MaxPhysicsBatch` does not bound
  an output batch. The batch is `OutputPoints` points and is announced, so a
  JAX case can compile for it.

The C++ diagnostics hooks stay, unchanged, for C++ cases that want raw
`NetCDFIO` access. They gain an accessor, `outputSlice()`: the slice's output
points and their states with geometry, computed once per write. `fillGeometry`
at an output point is served from that table rather than by a single-point
`Geometry` call. That is what moves `AutodiffTransportSystem::writeDiagnostics`
off per-point calls (`AutodiffTransportSystem.cpp:598, 641`) with no change to
the case.

**Rejected:**

* *Bind `initialiseDiagnostics` / `writeDiagnostics` to Python with a netCDF
  handle.* That runs into D3's problem, and it makes a JAX case write files from
  inside what should be a pure function.
* *Let the case call its own physics at the output points with no plan entry.*
  That breaks the plan rule. A JAX case compiled per shape would meet a
  301-point batch at the first write.
* *Write the outputs into the restart file.* It doubles the cost of the final
  write for data that is derivable.

### D5. The initial state with geometry: two stages, through the model

**Recommendation: the two-stage IC MEQ asked for, with the first stage
optional.**

1. **Profiles.** The case states its *physical* initial profiles (densities,
   temperatures, a Mach number: whatever it is natural to prescribe), by name,
   at the `k + 1` basis nodes: `InitialProfilesAt(points, t0)`.
2. **Initial equilibrium.** The source solves from those profiles:
   `EquilibriumModel::InitialEquilibrium(profiles, points, weights, t0)` returns
   an `Equilibrium`, or null if the model has none. A `FieldModel` gets
   `InitialFieldValue(psi0, profiles, points, weights, t0)`, which forwards to
   today's `InitialFieldValue(psi0)` by default.
3. **State.** The case forms its transport state from that geometry:
   `InitialState(out, at, points, t0)`, batched at the basis nodes, where `at`
   carries the geometry there. MaNTA sets the nodal coefficients from it. The
   basis is nodal, so that is interpolation, not the L2 projection at Gauss
   points.
4. **First solve.** The equilibrium from stage 2 becomes the **warm start** of
   the first `Solve`. It is stored as `equilibriumCache.eq` with an empty key,
   so it can never satisfy a cache lookup. It is not the equilibrium of the
   state just formed, so it must not be served as one. Everything after, from
   `assignSigmaFromFlux` on, sees `Solve(u0)`'s geometry, exactly as now.

The case declares this path as data (`SystemSpec::initialStateReadsGeometry`).
Without it, the solver calls `InitialValue` / `InitialDerivative` /
`InitialAuxValue` at the Gauss points, as today. **With it and no geometry
source**, `InitialState` is still called, with empty geometry rows, so a case
has one initial-condition path whatever it is coupled to.

The order inside `setInitialConditions` changes on this path only, and the
`RF_cellwise` rule is why:

* The `updateBoundaryConditions(t0)` call at the top (`SystemSolver.cpp:818`)
  still runs. Today it is what fills the boundary data for a case whose data
  reads no state.
* For a case whose boundary data reads geometry (D6), it runs again once
  `y` is formed, at `y`'s geometry, before `ApplyDirichletBCs` and the
  `du/dt` solve read it.
* All of this is in `setInitialConditions`, which every `initialize()` runs, so
  a reused solver repeats it from the same inputs.

**Why this answers the chicken-and-egg.** The model solves from the
*profiles*, which do not depend on the geometry. A table-driven solve from
profiles is the path MEQ offers for this. The stage-3 note in mirror-physics
records its content-driven `resolve` from the case's GF1 initial state
stalling at 0.18 of its first residual. The model's delivered contents are, by construction, `V'(eq0)` times
the profiles. So the state formed in stage 3 is the content-driven input whose
equilibrium is `eq0`, up to MaNTA's representation of it. The first
`Solve(u0)` therefore starts from `eq0` and moves by about the interpolation
error of the contents on the basis. Two qualifications:

* That is a prediction. Step 5 measures it on a fixture, and logs it on every
  run (one `info` line: the WRMS change of the geometry between `eq0` and
  `Solve(u0)` at the basis nodes).
* For a model that does not implement stage 2, the hooks see empty geometry:
  today's behaviour, unchanged.

**Initial derivatives.** `q` is algebraic: `IDACalcIC` corrects it on a time
march and the steady Newton solves it. So `q0` is a guess, and its quality
costs iterations, not accuracy.

* `InitialState` may fill `Derivative`. If it does not, MaNTA takes `q0` from
  the derivative of the interpolated `u0`, cell by cell.
* That has to be the default on this path. The `manta.jax` default,
  `jax.grad(InitialValue, x)` (`transport_system.py:181`,
  `vectorized.py:244`), cannot differentiate through geometry handed in as
  slot data. A content `V' n` would lose its `n dV'/dx` term silently.
* A case that has `dVprime_dx` as a slot, as the mirror case does, can fill
  `Derivative` exactly.

**Initial scalar values** get the same treatment, an overload carrying the
nodal states with geometry, `ScalarG`'s signature. A controller's initial
integral reads `V'` too.

**Restarts.** The file holds the state. No profile, initial-equilibrium or
initial-state hook is called, as `InitialFieldValue` is not called today, and
the plan lists those sites as `OncePerRun` upper bounds, so a restart is not a
change of plan. The first `Solve` is therefore cold (`warm = nullptr`). For
MEQ that is the content-driven cold solve the stage-3 note saw stall. Q3 asks
whether the model should persist its warm start in the restart file.

**Reuse.** `resetForRun()` and the cache reset precede `setInitialConditions`,
which calls `InitialEquilibrium` afresh. So a reused solver repeats stages 1-4
from the same inputs and is bit for bit a fresh one, provided the model's
`InitialEquilibrium` is a function of its arguments. That is part of the model
contract (section 6).

**FieldModel.** `psi0` comes from the profiles overload when the model
implements it, otherwise from `InitialFieldValue(psi0)`. The geometry at the
basis nodes is then `Geometry(psi0, x, t0)`, known before the transport state,
as section 1.3 says. That initial state is exact for a differential `psi`.
For an algebraic `psi` it is as good as `psi0`, because `IDACalcIC` holds
`u0` while it re-solves `psi`. The profiles overload is how a model makes
`psi0` good.

**Rejected:**

* *A model-supplied initial equilibrium from the model's own configuration,
  with no profiles.* This is the same as the recommendation with empty
  profiles, which remains allowed. As the only path it would make the case's
  initial profiles live in two places (the case's config and the model's
  tables) that must agree by hand.
* *A fixed-point iteration at t0 as the mechanism.* Iterate
  `u^{m+1} = U(G(u^m))` from the vacuum geometry, `G` a content-driven
  `Solve`, and stop when `||u^{m+1} - u^m||` in the run's WRMS norm is at most
  0.1, or the ratio of successive increments reaches 1 (no contraction: stop
  and warn), or after `InitialGeometryIterations` passes. It has three
  problems:
  * it costs one equilibrium solve a pass;
  * contraction is not guaranteed;
  * each pass is exactly the cold content-driven solve that MEQ could not
    converge.

  It is a cheap *addition* on top of D5 (iterate from `eq0` rather than from
  vacuum, default 0 passes). Q4 asked whether to build it.

  **Reversed by Ian's ruling of 2026-12-26 (§8 Q4): build it, as the opt-in
  branch.** The three problems above stand and are not answered -- they are why
  the loop is opt-in, why a steady solve takes no passes, and why it ships beside
  a measurement of the gap it is meant to close. What changes is the default: a
  case gives `u0` in its evolved variables with no geometry at all, and only a
  case that states `n_i` instead of `V'<n_i>` asks for passes.
* *Geometry in the pointwise hooks at the Gauss points.* That is 30 points a
  cell, which MEQ refuses, and it costs `3 nVars x 30 nCells x (k + 1)` Python
  calls. Interpolating geometry onto them is the same objection as in D1.
* *Interpolation instead of projection for every case.* It changes every
  existing case's initial condition, which the `cmp` rule forbids. It is opt-in
  through the spec flag.

### D6. Boundary values with geometry

**The primitive is "the datum gets the geometry at its face", not "a State at
the face".** Handing the hook a `State` would invite a datum that reads `u`, `q`
or `sigma` at the face:

* At a Dirichlet face, `u` *is* the datum, so a datum reading it is circular.
* A datum reading `q` or `sigma` is a nonlinear Robin condition. The trace
  machinery carries only `a u + b q + d sigma = c` with constant coefficients,
  and a Dirichlet end is an identically zero trace row and column.

Geometry is exactly what the mirror case needs: `g_D = V'(x_wall) n_wall`.
Global scalars stay out of scope too, since a controller-set wall value would
need its own Jacobian column.

**Recommendation.** One new hook replaces the pair for a case that wants
geometry:

```cpp
virtual Value BoundaryValue(Index i, BoundarySide side, Time t, GeometryView g) const;
virtual Value dBoundaryValue_dt(Index i, BoundarySide side, Time t, GeometryView g) const;
virtual void  dBoundaryValue_dGeometry(Index i, BoundarySide side, VectorRef out, Time t,
                                       GeometryView g) const;   // out arrives zeroed
```

The defaults forward to `LowerBoundary` / `UpperBoundary` /
`dLowerBoundary_dt` / `dUpperBoundary_dt`, so every existing case is untouched.
A new name rather than a third argument on the old one:

* A Python override cannot be told apart by arity without `inspect`, which
  `manta.jax`'s decorated, jitted methods defeat.
* One hook with a side halves the surface the trampolines and stubs carry.

The case declares it as data, `SystemSpec::boundaryReadsGeometry`, which puts
the two boundary faces into the geometry plan, extends tier 1's coupling
points, and arms the refusals.

**Where it is evaluated.**

* `assembleBoundaryData` gains the state, as `assembleBoundaryData(Y, t, dt)`,
  and fetches the geometry at the two boundary faces once:
  * tiers 0 and 1: `Geometry(equilibriumAt(Y, t), {x_L, x_R})`, a cache hit
    inside a residual or a Jacobian build;
  * tier 2: `Geometry(psi, x, t)` at the two faces.
* It stores `gLower` / `gUpper` for the other readers at the same `(Y, t)`:
  `faceStates` (whose geometry must now be filled before the datum is read),
  `faceJumps`, and the `IDACalcIC` and steady entry points.
* `ApplyDirichletBCs(Y, t)` computes its own at the state it reports, since it
  runs where no assembly has.
* `JacSetup` already has `yy` and passes it.

**What it does to each part of the solve:**

* **Residual.** A Dirichlet datum enters `RF_cellwise` of the two boundary
  cells, in the `q` and `u` rows. A Neumann or Mixed datum enters `L_global`'s
  trace row. With geometry, both now depend on the state through the geometry
  at the face. The trace rows stay unwritten for Dirichlet ends, and the
  reported trace still takes the datum, now at the reported state's geometry.
* **Jacobian, tier 0.** Nothing. The tier-0 Jacobian holds geometry fixed, and
  the datum is part of that geometry dependence. Newton converges linearly in
  the coupling, which is tier 0's stated price. All three boundary kinds are
  allowed.
* **Jacobian, tier 2.** For a Dirichlet end, the new term is
  `-(dRF/dg_D)(dg_D/dg)(dGeometry/dpsi at the face)`. It is a rank-one column
  block in the `q` and `u` rows of `A1_cellwise[0]` and `A1_cellwise[N-1]`, so
  every tier-2 solve (sweep, Krylov, exact) carries it with no structural
  change. `dg_D/dg` is `dBoundaryValue_dGeometry`, or a difference per slot
  under `GeometryDerivatives::Differenced`: two faces, so cheap.
  * A Neumann or Mixed datum would need a **trace-row** block. `A1` has none
    today ("neither do the trace rows", `TransportSystem.hpp:709`), so that is
    new structure in the condensation. **Step 6 refuses Neumann and Mixed
    geometry data at tiers 1 and 2**; step 7 adds the trace block.
    *Built in P7: `A1_trace` and `ReducedBlocks::boundaryTraceAg` are that
    structure, and the refusal is retired. A linear general row's datum turned
    out to come down the same route and is carried too -- §10.12.*
* **Jacobian, tier 1.** The same Dirichlet term through `A_g`. When
  `boundaryReadsGeometry`, the coupling variable carries the geometry at the
  two boundary faces as well: `couplingPoints` gains them, and
  `applyResponse`'s `geometryPoints` with it. MEQ serves faces already.
  `geometryWeights` covers them by the same AlgebraicMax rule.
* **`dBoundaryValue_dt` and `consistentAlgebraicDerivatives`.**
  `explicitTimeDerivative` is `dF/dt` **at fixed state**, so the hook means
  "at fixed geometry". At tier 2 that is exact (`psi` is state). At tiers 0
  and 1, a model whose `Solve` depends explicitly on `t` moves the geometry at
  fixed state, and no hook says by how much. That is the same gap every
  physics hook has with geometry today. The existing forward-difference check
  (`Solver.cpp:968`) catches it and warns, at the cost of one equilibrium
  solve at `t0 + 1e-7`.
* **`IDACalcIC`.** At tiers 0 and 1, `IDACalcIC` moves `q`, `sigma` and `aux`,
  which the equilibrium reads. The datum therefore moves within `IDACalcIC`,
  with nothing in the tier-0 Jacobian for it. The line search is already off at
  tier 0 for the same reason. No new mechanism; step 6's runs are the evidence.
* **Adjoint.** Refused for `boundaryReadsGeometry` at tiers 1 and 2 until step 8
  transposes the new blocks (`A1^T` boundary entries, `A_g^T` face columns), at
  the three refusal points the scalar-geometry refusal uses: `geometrySourceFor`,
  `initialize()`, and `assembleAdjointOperator` on demand. Tier 0 has no adjoint
  anyway. Running a forward-only coupling under an adjoint would give a gradient
  silently wrong by the boundary's share beside a correct `G`: the asymmetry
  `docs/dev/field-coupling.md` describes.

**Rejected:**

* *A `State` at the face.* See the opening of this decision.
* *A Mixed condition with a geometry-dependent coefficient* (`a = 1/V'`,
  `c = n_wall`). `BoundaryCondition`'s coefficients are data, and `a`-type
  conditions are imposed weakly. That is a different boundary condition, not a
  re-expression of this one.
* *Geometry in the pointwise physics at the face, via `faceStates`.* That only
  runs under a Diffusive tau. The datum has to be right on every run.

---

## 4. The APIs

### 4.1 C++

`GeometryPlan.hpp` (new; pybind-free, installed with the headers):

```cpp
enum class GeometryUse {
    PhysicsNodes,   // residual, Jacobian, tier-1 A_g: the basis nodes, or the star nodes
    BasisNodes,     // every Solve's input points; scalar constraints; the initial state
    Faces,          // both faces of every cell: the Diffusive tau's face kappa
    Boundary,       // the two boundary faces: BoundaryValue, when boundaryReadsGeometry
    Coupling,       // tier 1's coupling points (applyResponse's geometryPoints)
    Output,         // the output grid: OutputGeometry, and the case's declared outputs
};
enum class GeometryCadence { EverySolve, AtOutput };

struct GeometryPointSet {
    GeometryUse use;
    GeometryCadence cadence;
    std::vector<Position> points;   // in the order the calls will hand them over
    bool operator==(GeometryPointSet const &) const = default;
};

struct GeometryPlan {
    Grid grid;
    Index k = 0;
    bool superconvergent = false;
    std::vector<GeometryPointSet> sets;

    std::vector<Position> pointsAt(GeometryCadence) const;   // sorted, unique union
    bool announces(std::vector<Position> const &points) const;
    bool operator==(GeometryPlan const &) const = default;
};
```

`FieldModelSpec.hpp`:

```cpp
struct FieldSlot {
    std::string name, description, units;
    bool output = true;   // written to the netCDF group unless GeometryOutputSlots says otherwise
};
```

`EquilibriumModel.hpp`. All are new virtuals with defaults, so every existing
model compiles and behaves as before:

```cpp
virtual void prepareGeometry(GeometryPlan const &) {}

virtual std::unique_ptr<Equilibrium> InitialEquilibrium(InitialProfiles const &profiles,
                                                        std::vector<Position> const &points,
                                                        Vector const &weights, Time t0)
{ return nullptr; }   // null: the initial state sees no geometry, as today

// (slots.size(), points.size()). Default: Geometry over all the points, rows selected.
virtual void OutputGeometry(MatrixRef g, Equilibrium const &e, std::vector<Position> const &points,
                            std::vector<Index> const &slots);

virtual void initialiseOutput(ModelOutput &, Equilibrium const &, Time) {}
virtual void writeOutput(ModelOutput &, Equilibrium const &, Time, size_t tIndex) {}
virtual void finaliseOutput(ModelOutput &) {}
```

`FieldModel.hpp`, the same shape with `psi` in place of the equilibrium:

```cpp
virtual void prepareGeometry(GeometryPlan const &) {}
virtual void InitialFieldValue(VectorRef out, InitialProfiles const &, std::vector<Position> const &,
                               Vector const &, Time) { InitialFieldValue(out); }
// Default: Geometry point by point -- bit for bit today's output.
virtual void OutputGeometry(MatrixRef g, Vector const &psi, std::vector<Position> const &points,
                            std::vector<Index> const &slots, Time t);
virtual void initialiseOutput(ModelOutput &, Vector const &psi, Time) {}
virtual void writeOutput(ModelOutput &, Vector const &psi, Time, size_t tIndex) {}
virtual void finaliseOutput(ModelOutput &) {}
```

`FieldModelEquilibrium` forwards every one of these to its `FieldModel`.

`ModelOutput.hpp` (new). A writer over one netCDF group, which it cannot
leave:

```cpp
class ModelOutput {
public:
    void addDimension(std::string const &name, std::vector<double> const &coordinate);
    void addVariable(std::string const &name, std::vector<std::string> const &dims,
                     std::string const &description, std::string const &units);
                                                    // "t" and "x" are the run's own; "t" only first.
                                                    // No timeDependent flag: see 10.8
    void put(std::string const &name, Eigen::Ref<const Matrix> values,
             std::optional<size_t> tIndex = {});    // up to two non-time dims
    void putTensor(std::string const &name, std::vector<double> const &values,
                   std::vector<size_t> const &shape, std::optional<size_t> tIndex = {});
    void addAttribute(std::string const &name, std::string const &value);
};
```

`SystemSpec.hpp`:

```cpp
enum class OutputKind { Profile, Total };
struct OutputSpec { std::string name, description, units; OutputKind kind = OutputKind::Profile; };

// in SystemSpec
bool initialStateReadsGeometry = false;
bool boundaryReadsGeometry = false;
std::vector<OutputSpec> outputs;
std::string outputGroup = "Outputs";
```

`State.hpp` / `TransportSystem.hpp`:

```cpp
enum class BoundarySide { Lower, Upper };

// The geometry at one point, read-only: by slot index or by the source's slot name.
// Empty with no source attached.
struct GeometryView {
    Eigen::Ref<const Vector> values;
    std::vector<std::string> const *names;
    Index size() const;
    bool empty() const;
    Value operator()(Index s) const;
    Value operator[](std::string_view name) const;   // throws naming the slot and the source
};

// The case's physical profiles, by name, at the points handed over.
struct InitialProfiles {
    std::vector<std::string> names;
    Matrix values;   // (names.size(), points.size())
};

// TransportSystem, new virtuals:
virtual Value BoundaryValue(Index i, BoundarySide, Time t, GeometryView) const;      // -> Lower/UpperBoundary
virtual Value dBoundaryValue_dt(Index i, BoundarySide, Time t, GeometryView) const;  // -> d*Boundary_dt
virtual void  dBoundaryValue_dGeometry(Index i, BoundarySide, VectorRef out, Time t, GeometryView) const {}

virtual InitialProfiles InitialProfilesAt(std::vector<Position> const &points, Time t0) const { return {}; }
// Fill out.Variable() and out.Aux(); out.Derivative() optionally (returns true if it did).
// `at` carries the Geometry rows at `points` (none without a source).
virtual bool InitialState(GlobalState &out, GlobalState const &at,
                          std::vector<Position> const &points, Time t0) const;   // default throws
virtual Value InitialScalarValue(Index s, GlobalState const &states, std::vector<Position> const &points,
                                 Values const &weights, Matrix const &phiBoundary, Time t0) const
{ return InitialScalarValue(s); }

// out: (number of Profile outputs, points.size()), in declaration order
virtual void ComputeOutputs(Matrix &out, GlobalState const &states,
                            std::vector<Position> const &points, Time t) {}
// out: one entry per Total output, in declaration order
virtual void ComputeOutputTotals(Vector &out, GlobalState const &states, std::vector<Position> const &points,
                                 Values const &weights, Matrix const &phiBoundary, Time t) {}

// For the C++ diagnostics hooks, during a write: the output points and their states with geometry.
struct OutputSlice { std::vector<Position> const &points; GlobalState const &states; Time t; };
OutputSlice const *outputSlice() const;
```

`GeometryProvider` becomes batched,
`(MatrixRef out, DGSoln const &y, std::vector<Position> const &points, Time t)`,
and is served from `outputSlice()` during a write. That makes `nodalStates`
one `Geometry` call, not `k + 1` per cell
(`TransportSystem.hpp:869-877`).

`EvaluationPlan.hpp` gains the kinds `InitialProfiles`, `InitialState`, `Output`
and `OutputTotals`, the entries `InitialProfiles`, `InitialState`,
`ComputeOutputs` and `ComputeOutputTotals`, and the cadence `PerOutput`.
`evaluatesAtTheSamePointsAs` skips sites of kind `Output`.

`SystemSolver` (private): `geometryPlan()`; `outputEquilibriumAt(Y, t)` and
`outputCache`; `geometryForOutput(Y, t)` (one call, cached per `(Y, t)` for
the restart file); `assembleBoundaryData(Y, t, timeDerivative)`; and
`boundaryGeometry(Y, t)`.

`ConfigSchema.cpp`: `GeometryOutputSlots`, an array of strings, optional, read
by presence. Q4's `InitialGeometryIterations` only if Ian wants it.

### 4.2 pybind (`manta`)

```python
manta.GeometrySlot(name, description="", units="", output=True)
manta.GeometryPlan          # .grid, .k, .superconvergent, .sets -> [manta.GeometryPointSet]
manta.GeometryPointSet      # .use: manta.GeometryUse, .cadence: manta.GeometryCadence, .points: ndarray
manta.BoundarySide          # Lower, Upper  (py::native_enum, as SteadyOutcome)
manta.Output(name, description="", units="", kind=manta.OutputKind.Profile)
manta.OutputGroup           # add_dimension(name, coordinate), add_variable(name, dims, description,
                            #   units), put(name, values, t_index=None),
                            #   put_tensor(name, values, shape, t_index=None),
                            #   add_attribute(name, value)      # no time_dependent: see 10.8

class Case(manta.TransportSystem):
    initial_state_reads_geometry = True       # class attributes, read into the spec
    boundary_reads_geometry = True
    outputs = [manta.Output("n_D", "deuteron density", "m^-3"),
               manta.Output("N_D", "deuteron inventory", "", kind=manta.OutputKind.Total)]

    def InitialProfiles(self, points, t0) -> dict[str, np.ndarray]: ...
    # `at` is the GlobalState dict with only "Geometry" (nPoints, nGeometry);
    # return {"Variable": (nPoints, nVars), "Aux": (nPoints, nAux)[, "Derivative": ...]}
    def InitialState(self, at, points, t0) -> dict: ...
    def BoundaryValue(self, index, side, t, geometry) -> float: ...
    # geometry: a read-only view, g["Vprime"] or g[3] or np.asarray(g)
    def dBoundaryValue_dt(self, index, side, t, geometry) -> float: ...
    def dBoundaryValue_dGeometry(self, index, side, t, geometry) -> np.ndarray: ...
    def ComputeOutputs(self, states, points, t) -> dict[str, np.ndarray]: ...   # by output name
    def ComputeOutputTotals(self, states, points, weights, phi_boundary, t) -> dict[str, float]: ...

class Model(manta.EquilibriumModel):
    def prepareGeometry(self, plan): ...
    def InitialEquilibrium(self, profiles, points, weights, t0): ...   # -> object or None
    def OutputGeometry(self, equilibrium, points, slots): ...          # -> (len(slots), len(points))
    def initialiseOutput(self, out, equilibrium, t): ...
    def writeOutput(self, out, equilibrium, t, t_index): ...
    def finaliseOutput(self, out): ...
```

Each is optional and probed once (`initializeOverrides`, `py::get_override`
with a stable name pointer). A Python dict return is checked for exactly the
declared names, so a missing or misspelt output is an error naming it, not a
column of zeros. `PyEquilibrium` already holds the GIL to drop a returned
object. An `OutputGroup` must not outlive the call it is handed to, and the
binding enforces that the way `StateView` does (valid only inside the call).
The stubs are regenerated (`stubs-update`). `__init__.pyi` gains the hook
signatures with the usual `# type: ignore[override]`.

### 4.3 `manta.jax`

Pure functions beside `sigma`, `source`, `aux` and `scalar`. The base classes
derive the trampoline methods from them:

```python
def initial_profiles(self, x, t0, params) -> dict[str, Array]     # vmapped over the basis nodes
def initial_state(self, x, geometry, t0, params) -> State          # Variable, Aux; Derivative None => derived
def boundary_value(self, index, side, t, geometry, params) -> Array
#   -> BoundaryValue; jax.grad in geometry gives dBoundaryValue_dGeometry,
#      and in t gives dBoundaryValue_dt
def output(self, index, state, x, t, params) -> Array               # vmapped over the output points
def output_total(self, index, states, integrator, t, params) -> Array   # as `scalar`
```

`initial_state` returning `Derivative = None` gives MaNTA's derived `q0`. On
this path the `jax.grad(InitialValue, x)` default is not used, for the reason
in D5. Geometry slot names reach a JAX case through
`TransportSystem.geometrySlotNames()` before the first call, as the mirror
case's `SlotLayout` reads them now.

---

## 5. Implementation order and tests

Each step is one reviewable PR, inert when unused, with the `cmp` check over
every `Tests/RegressionTests/*.conf` (`.nc` and `.restart.nc`) against `main`
stated in its body. A test written to catch a defect is shown red against the
code before the fix and green after. Each step says what its tests do **not**
cover.

### Step 0. Steady output at `t0`; failure paths keep their own error

**Built in PR #103** (b3fb22d, 2026-12-02), the day after this was written.
`WriteTimeslice(double tLabel, Time tEval)` takes the stamp and the evaluation
time separately, the steady path passing `(STEADY_STATE_TIME, t0)`; the guard
is `SystemSolver::writeBeforeFailing`, which runs the write, logs and drops any
throw from it and always closes the files, used by the steady catch, the
IDASolve failure path and `PyRunner`'s sliced solve. The tests landed in
`Tests/UnitTests/SolverLifecycleTests.cpp` under two names rather than the
three proposed below: `a_steady_slice_is_evaluated_at_t_initial_not_at_its_stamp`
covers the geometry and the diagnostics together, and
`a_failure_writing_the_output_does_not_hide_the_solve_failure` is the third.
What follows is the proposal as written.

* `WriteTimeslice(label, tPhysical)`. Steady calls pass `(STEADY_STATE_TIME,
  t0)`; geometry and `writeDiagnostics` take `tPhysical`.
* The two failure-path writes are guarded, so the solver's exception
  propagates and the files are closed.
* Tests:
  * `a_steady_solve_writes_geometry_at_t0`. A `FieldModel` fixture with
    explicit time dependence, `g = 1 + psi cos(pi x) + t`, at `t0 = 0.25`. The
    steady slice's `g` must equal the closed form at `t0`, and differ from it
    at `t = 1` by 0.75. Red on `main`.
  * `a_steady_solve_hands_its_diagnostics_t0`.
  * `a_failed_step_reports_the_integrator_not_the_output`. An equilibrium
    fixture whose `Solve` throws at the state IDA fails on, with output on. The
    exception that reaches the caller must be the IDA failure, and the `.nc` is
    closed and readable.
* Does not cover: a steady run whose geometry has no explicit `t` (correct
  before and after).
* `cmp`: every regression config is a time march or a steady solve with no
  geometry. All byte identical.

### Step 1. The geometry plan

* `GeometryPlan`, `SystemSolver::geometryPlan()`, delivery in `initialize()`'s
  unconditional part before `setInitialConditions`, and `prepareGeometry` on
  both models and the Python trampoline.
* Tests:
  * `every_geometry_call_is_announced` (new `GeometryPlanTests.cpp`). Recording
    `FieldModel` and `EquilibriumModel` fixtures log every `Geometry`,
    `OutputGeometry` and `applyResponse` point across a matrix:
    `Superconvergent` on and off; tiers 0, 1, 2; tau Constant, face and
    nodal; scalars on and off; steady and march; output on and off. Fail on any
    point outside the plan, and on an `EverySolve` set never used. This is
    `EvaluationPlanTests.cpp`'s method, and must be red when one site is
    deleted from `geometryPlan()`.
  * `the_geometry_plan_is_delivered_before_the_first_solve_and_once_per_change`.
  * `a_geometry_plan_does_not_depend_on_the_run`: equal across reuse, restart,
    and steady versus march.
  * `test_geometry_plan.py`: a Python model receives it, numpy point sets.
* Does not cover: whether a model uses the plan correctly. MEQ's own tests own
  that.
* `cmp`: no source, no code path. The theta-pinch configs byte identical: the
  plan reaches no equation.

### Step 2. Geometry output

* `OutputGeometry` on both models, the default implementations,
  `outputEquilibriumAt` / `outputCache` (reset in `initialize()`),
  `geometryForOutput` reused for the restart file, `FieldSlot::output`,
  `GeometryOutputSlots`, and fill values plus a warning on failure.
* Tests:
  * `geometry_output_is_one_call_per_write`. A counting model: exactly one
    `OutputGeometry` per slice, all points, the selected slots, and no
    `Geometry` call from the output path.
  * `writing_output_does_not_change_the_run`. An equilibrium fixture whose
    answer depends on its warm start at about 1e-8 (a fixed number of
    fixed-point passes from `warm`), run twice with `WriteOutput` true and
    false. The final `yJac` must agree bit for bit. **Must be red on `main`**;
    if it is green there, section 1.1's second claim is withdrawn, and the
    separate cache is justified by cost alone.
  * `the_geometry_output_slots_follow_the_spec_and_the_key`: spec default, an
    explicit list, `[]`, and an unknown name refused with a suggestion.
  * `a_refused_output_point_writes_fill_values_and_the_run_completes`.
  * `a_coupled_run_writes_the_field_group` (`SolverLifecycleTests.cpp:3155`),
    unchanged and green.
  * Python: the same three on a `manta.EquilibriumModel`.
* Does not cover: the geometry's correctness at the output points. That is the
  model's.
* `cmp`: no-geometry configs byte identical. Tier-2 `FieldModel` runs byte
  identical: the default is today's per-point call. **Tier-0 and tier-1
  equilibrium runs are expected to change**, run and output both; record by how
  much on the theta pinch, rather than call it noise.

### Step 3. A model's own output group

**Built in P4** (`ModelOutput.hpp`/`.cpp`, the three hooks on `EquilibriumModel`
and `FieldModel`, `FieldModelEquilibrium`'s forwarding, `writesOutput` on both
specs, and `SystemSolver::{initialiseModelOutput, writeModelTimeslice,
finaliseModelOutput}`). `manta.OutputGroup` and the Python model's three hooks
are P8's, per §10.1.

* `ModelOutput`, `manta.OutputGroup`, the three hooks on both models, and the
  name-collision refusal.
* Tests, in `Tests/UnitTests/ModelOutputTests.cpp` (7 cases):
  * a C++ fixture writing a `(t, R, Z)` array and a time series, read back
    against what it wrote at every slice and at the steady label. The array and
    the series are written to satisfy an identity -- `psi_RZ(t, i, j) =
    psi_axis(t) + i + 10 j` -- so the readback needs nothing from the physics,
    and the fixture mesh is 3 x 2 rather than square so that R and Z the wrong
    way round is a shape error rather than a silent transpose. **Worst cell miss
    0 at every slice**, on the march, at tier 2, and through
    `FieldModelEquilibrium`'s forwarding;
  * a collision with a slot name refused at setup, naming both -- extended to
    three collisions, since one refusal checked would not distinguish a general
    rule from a special case: a variable named after a geometry slot, a
    dimension named `x`, an attribute named `label`;
  * an `OutputGroup` held past its call raises;
  * a Python model doing the same (`test_model_output.py`) -- **P8**;
  * added: the control, `a_model_that_declares_no_output_is_asked_for_nothing`,
    which is `writesOutput`'s whole argument -- no hook call *and*
    `getOutputEquilibriumSolves() == 0` on a `WriteGeometry = false` run; and
    `the_model_s_own_output_is_not_in_the_restart_file`, which §10.4 requires
    and which the shared `initialiseFieldOutput` would otherwise have given
    away for free.
* Does not cover: netCDF limits on the model's dimension sizes.

### Step 4. Declared case outputs

**4a built in P3** (profiles) and **4b' built in P6** (totals, and the
basis-node widening). What each hook is handed, and how the two kinds are
gated, is §10.11; the Python halves are P8's.

* `SystemSpec::outputs`, `ComputeOutputs`, `ComputeOutputTotals`, the
  `Output` / `OutputTotals` plan sites, `outputSlice()` and the batched
  provider, the trampolines, and `manta.jax`'s `output` / `output_total`.
* Tests:
  * `declared_outputs_match_their_closed_form`. A manufactured diffusion with
    a known `u(x, t)` on a fixture geometry `g(x) = 1 + x^2`; the output is
    `n = u/g` at each slice, and the total is `Int u dx`. The profile must
    match the closed form to the discretisation error, which the test also
    checks falls with `h` at the expected rate. The total must match the
    quadrature of the closed form. Run at a time march's slices and at a steady
    solve's slice (physical `t0`).
  * `a_restarted_run_writes_the_outputs_of_its_file_state`.
  * The `EvaluationPlanTests.cpp` matrix gains `Output` and `OutputTotals`:
    every call announced, never outside.
  * `changing_only_output_points_is_not_a_regrid` for a `Fixed` case.
  * Python and `manta.jax` versions in `test_outputs.py`, the latter checking
    a vmapped output's orientation from inside the call (the caster
    transposes).
* Does not cover: whether a case's output formula is right. The closed form
  checks the plumbing.
* `cmp`: inert. No existing case declares outputs.

### Step 5. The initial state with geometry

**5a built in P5**: `TransportSystem::{InitialProfilesAt, InitialState,
InitialScalarValueFromState}`, `SystemSpec::initialStateReadsGeometry`,
`EquilibriumModel::InitialEquilibrium`, `FieldModel::InitialFieldFromProfiles`,
`FieldModelEquilibrium`'s forwarding, `InitialProfiles` and the optional
`Derivative` block in `State.hpp`, `DGSoln::{AssignUFromNodes, AssignQFromNodes,
AssignAuxFromNodes, AssignQFromU}`, `SystemSolver::{basisNodesOf,
setInitialStateFromGeometry, initialGeometryAt, initialStateChange}`,
`GeometryCadence::OncePerRun`, `EvaluationKind::InitialState`, and the
`InitialGeometryIterations` key.

**5b built in P5b**: `EquilibriumModel::ReadRestart`,
`FieldModel::{WriteRestart, ReadRestart}`, `FieldModelSpec::writesRestart`,
`FieldModelEquilibrium`'s forwarding of both halves,
`SystemSolver::{setRestartPath, readModelRestart, modelRestartPath,
haveEquilibriumAt}`, `SolverConfig`'s `restartFileFor`, and the gate split.
`Tests/UnitTests/ModelRestartTests.cpp`, 10 cases.

The trampolines, the bindings, the `.pyi` and the `__init__.py` re-export --
for all four restart hooks and for 5a's three initial-state hooks -- are P8's,
per §10.1. **That chain is named here because its failure is silent**: a Python
model whose hook is never reached looks exactly like one with nothing to save,
which is how `meq.manta`'s `writes_restart` took three attempts. P8's checklist
must assert the hook *fires*, not merely that the name binds.

* `InitialProfilesAt`, `InitialEquilibrium`, `InitialFieldFromProfiles`,
  `InitialState`, and `InitialScalarValueFromState`. **None of the last three is
  an overload of the hook it sits beside** -- see §10.9.
* The cache warm-start seed, the second `updateBoundaryConditions` once `y` is
  formed, the derived `q0`, the plan sites (`OncePerRun`, basis nodes), the
  info line measuring `eq0` against `Solve(u0)`, the trampolines, and
  `manta.jax`. The second `updateBoundaryConditions` arrived in P2 and needed
  nothing here: it sits below the whole branch. The "info line" is
  `std::println`, not `logmsg<LOG_LEVEL::INFO>`, which a Release build compiles
  out -- see §10.9.
* **The opt-in Picard loop** (§8 Q4): the spec flag a case sets to state its
  profiles instead of its contents, `InitialGeometryIterations`, the convergence
  and no-contraction tests in the run's WRMS norm, the warning path, the
  pass counter reset in `initialize()`'s unconditional part, and no passes on a
  steady solve. The plan must announce the **upper bound** on the basis-node
  extraction: how many passes a run takes is a function of the run, which a plan
  may not be, so a run that converges in one pass announces points it asks for
  once.
* **The restart warm start** (§8 Q3), through `WriteRestart`: the missing
  reader, the same pair on `FieldModel`, and the `writesRestart` gate split so
  that the save is unconditional while the equilibrium-at-the-restart-state cost
  stays gated. The Python chain -- trampoline, binding, `.pyi`,
  `__init__.py` -- is named here because its failure is silent.
  * **Built as written, with one refinement the ruling implies but does not
    spell out.** "The save may be unconditional" is true only where the save is
    free, which is a field model always and an equilibrium model whenever a
    cache is already at `(y, tret)`. Where it is not free the gate is exactly
    where it was. So the flag now gates `outputEquilibriumAt`'s *solve* and
    nothing else, and `haveEquilibriumAt` -- `outputEquilibriumAt`'s own cache
    test, lifted out -- is how the writer asks whether it would take one.
  * The **read is gated by nothing** beyond the file existing, on the same
    reasoning taken one step further: reading costs no solve at all, so there
    is nothing for a flag to protect, and a flag in front of a free hook is a
    flag that gets forgotten.
  * `FieldModelEquilibrium::ReadRestart` returns null, and that is not a gap:
    psi is the wrapped model's at tier 0 and comes back through the model's own
    `InitialFieldValue`. See §10.10.
* Tests:
  * `the_initial_state_is_formed_on_the_initial_equilibrium`. A fixture model
    whose `InitialEquilibrium` from a profile `p(x)` gives `V'(x)` in closed
    form; the case sets `u0 = V' p`. The nodal coefficients of `u0` must equal
    the closed form at the nodes to 1e-14 (interpolation is exact there).
  * `the_first_solve_is_warm_started_from_the_initial_equilibrium`: the
    `warm` pointer, and a lookup that never hits the seed.
  * `a_restart_makes_no_initial_profile_or_equilibrium_call`: call counts.
  * `a_reused_solver_with_an_initial_equilibrium_matches_a_fresh_one_bit_for_bit`:
    zero tolerance, with a `resetForRun` that a test can disable to see it fail.
  * `the_initial_state_reaches_t0_not_zero` (`t0 = 0.25`).
  * `a_field_model_forms_psi0_from_the_profiles`: tier 2, differential and
    algebraic `psi`. The algebraic case records the post-`IDACalcIC` change in
    `psi` rather than asserting it is zero.
  * `the_initial_state_is_listed_in_the_plan` (the `EvaluationPlanTests.cpp`
    matrix).
  * **All of the above are in `Tests/UnitTests/InitialGeometryTests.cpp`** (12
    cases), with four the plan did not name:
    `a_case_with_no_geometry_source_still_forms_its_state_from_the_hook` (the
    empty-geometry contract), `the_picard_passes_are_an_upper_bound_and_the_loop_stops_early`,
    `a_picard_loop_that_is_not_contracting_stops_and_warns`, and
    `a_steady_solve_takes_no_initial_geometry_passes`. The tier-2 case covers
    the differential `psi` only; the algebraic one needs a full `IDACalcIC` run
    and is 5b's.
  * Python and `manta.jax`: the same closed form, and `Derivative = None` gives
    the cellwise derivative of `u0`.
* Does not cover: how far `Solve(u0)` lands from `eq0` on a real model. It is
  logged, not asserted, because only the fixture has a closed form for it.
* `cmp`: inert (opt-in flag).

### Step 6. Dirichlet boundary values with geometry, every tier forward

* `BoundaryValue`, `dBoundaryValue_dt` and `dBoundaryValue_dGeometry`;
  `assembleBoundaryData(Y, t, dt)` and its readers; the tier-2 `A1` boundary
  entries; the tier-1 face columns in `A_g` with the faces in `couplingPoints`;
  the refusals (Neumann and Mixed geometry data at tiers 1 and 2; any adjoint
  with `boundaryReadsGeometry`); and the trampolines and `manta.jax`'s
  `boundary_value`.
* Tests. The family's history says a boundary datum checked only by rate is
  not checked, so each test fixes **each end separately**, by closed form,
  before any rate:
  * `a_geometry_dirichlet_datum_reaches_the_closed_form_at_each_end`. A
    manufactured case `u = g(x) n(x, t)`: `g` from a fixture source at tiers 0,
    1 and 2, `n` known, Dirichlet `g_D = g(x_wall) n(x_wall, t)`, run once with
    geometry on the lower end only and once on the upper. Three checks:
    * the reported trace at the Dirichlet face equals `g(x_wall) n(x_wall, t)`
      to round-off;
    * the interior `u` matches the closed form to the discretisation error;
    * the error falls with `h` at design order.

    Plus a negative control where the datum ignores geometry (today's
    behaviour), which must miss the closed form by O(`g - 1`).
  * `the_boundary_geometry_coupling_matches_a_finite_difference`
    (`FieldJacobianTests.cpp` style). At tier 2, finite-difference the residual
    in `psi` and require `J dy = g`; zeroing the new `A1` boundary entries must
    fail it by orders. The same at tier 1 against `A_g`.
  * `tier_one_equals_tier_two_eliminated_with_boundary_geometry`.
  * `a_geometry_datum_with_explicit_t_gives_consistent_algebraic_derivatives`:
    `dBoundaryValue_dt` declared gives no warning; omitted, the warning fires
    and the difference is used.
  * The refusals, each at its earliest point, naming the case and the boundary.
  * `the_initial_condition_uses_boundary_data_at_t0_with_geometry`: the `t0`
    half of the `RF_cellwise` trap, with a geometry-dependent datum.
  * Python and `manta.jax`: the closed form at tier 0, and
    `dBoundaryValue_dGeometry` from `jax.grad` against a finite difference.
* Does not cover: Neumann and Mixed geometry data at tiers 1 and 2 (refused);
  adjoints (refused).
* `cmp`: inert. The defaults forward, and `assembleBoundaryData` asks for no
  geometry unless the flag is set.

### Step 7. Neumann and Mixed data with geometry at tiers 1 and 2

> **Built in P7, and superseded in its framing by `BOUNDARY-CONDITIONS-PLAN.md`
> D7.** That plan's step 6 is the work that was done, on its own
> general-boundary primitive rather than on this one; steps 6 and 8 here are
> unchanged by it. §10.12 records what it took and the two things this section
> got wrong.


* A trace-row coupling block, carried through the condensation and every
  coupled solve.
* Tests: the step-6 tests with a Neumann end, and a Mixed end with `a != 0`, at
  each end; the finite-difference Jacobian check with the trace block zeroed as
  the negative control.

### Step 8. The transposed boundary coupling

> **Ships in step 6's PR, not its own** (survey, §10.1). Not because the
> both-or-neither rule forces it -- a refusal would be legal, and there is
> precedent at three points -- but because `assembleAdjointOperator` rebuilds
> `A1` from the forward blocks at `alpha = 0` and transposes wholesale. Put the
> Dirichlet geometry term where it naturally goes, in `A1_cellwise` and `A_g`,
> and the transposition arrives free; shipping a refusal instead means writing
> it, testing it at three points, then deleting it. Keep the refusal only as the
> fallback: if the term turns out not to fit those blocks, step 8 is a real
> transposition and the two are genuinely separable.

* `A1^T` boundary entries and `A_g^T` face columns in
  `assembleAdjointOperator`, materialised so a test can zero them. The step-6
  refusal is then lifted.
* Tests: `FieldAdjointTests.cpp`'s pattern. The gradient against a
  finite difference of `G` through a geometry-dependent datum; zeroing the
  transposed entries must leave `G` exact and the gradient wrong by the
  boundary's share.

---

## 6. What MEQ implements

Against `meq.manta` (`~/projects/meq/source/python/meq/manta.py`).

**By step 2 (output works):**

1. **`prepareGeometry(plan)`.** Freeze the session's lines from
   `plan.pointsAt(EverySolve)`. This replaces inferring the degree from the
   first `Solve` and the private `star_points()` copy (`manta.py:75-84`); keep
   the inference only as a cross-check. Set up the `AtOutput` points so that
   `OutputGeometry` can extract them without a re-solve. Whether they are
   extracted on every `Solve` is MEQ's call (Q2), and the plan's cadence is
   there to make it.
2. **`OutputGeometry(eq, points, slots)`** on the `Answer`'s snapshot: one
   extraction pass for all the points, returning only the requested rows.
3. **Mark the per-node slots `output=False`**:
   `manta.GeometrySlot(name, output=False)` for `R_j_*`, `B_j_*`, `phi_j_*`
   and `n_j_*`, unless they are wanted in the file.
4. **`Solve` must be a function of its arguments**, `(states, points, weights,
   t, warm)`, and not of the session's history. The output path now calls
   `Solve` at states the run never visits. MaNTA no longer lets that move its
   own warm start, but MEQ's session moves. `response()` already re-poses when
   the session's sequence moved; `Solve` with an explicit `warm` must be as
   clean.
5. **`resetForRun()`.** `meq.manta` does not override it, so a `Session`
   persists across runs on a reused solver. The reuse rule (bit for bit) rests
   on item 4, or on resetting the session here.

**By step 3 (optional):** `initialiseOutput` / `writeOutput` to write
`psi(R, Z)`, the flux-surface quantities and anything else of MEQ's into its
own group, through `manta.OutputGroup`.

**By step 5 (initial state):**

6. **`InitialEquilibrium(profiles, points, weights, t0)`**: MEQ's table-driven
   solve from named profiles at the basis nodes. A `[MEQEquilibrium]` key maps
   the case's profile names to MEQ's species tables, beside `Contents` (for
   example `InitialProfiles = { D = "n_D", e = "n_e", T_i = "T_i", T_e = "T_e",
   omega = "omega" }`). It returns an `Answer`, which MaNTA hands back as `warm`
   for the first content-driven `Solve`.
   * It is the first call of a cold run, so the session opens here, from the
     plan's points.
   * It must be deterministic (item 4).

**By step 6 (boundary):** nothing new. The two boundary faces are among the
frozen lines, and at tier 1 `applyResponse` is asked at them, as at the
other coupling points.

**Open on MEQ's side:** a restart's first `Solve` is cold and content-driven
(Q3).

What the mirror case then does:

* sets `initial_state_reads_geometry` and `boundary_reads_geometry`;
* moves its `InitialProfiles` into `initial_profiles`;
* forms contents in `initial_state` from `Vprime`, filling `Derivative` from
  `dVprime_dx`;
* writes `boundary_value` as `V'(x_wall) n_wall / V_u`;
* declares as outputs the tube averages it now post-processes.

---

## 7. Byte-identity: how "inert when unused" is checked

For every step:

* build `main` and the branch;
* run both binaries over every `Tests/RegressionTests/*.conf` from the same
  directory;
* `cmp` the `.nc` and `.restart.nc`.

The `docs/dev/field-coupling.md` procedure adds the theta-pinch variants: the
regression config, a `Superconvergent` one and a `Newton` one. Expected:

* Steps 0, 1 and 3 through 8: byte identical everywhere.
* Step 2: byte identical except tier-0 and tier-1 equilibrium runs, which
  change by design (a separate output equilibrium). Record the difference.

None of this has been run for this document. The machine is reserved for MEQ's
timing race.

---

## 8. Open questions for Ian

1. **Where is geometry written: on the output grid (the default here), or on
   the solver's nodes?** The nodes cost MEQ nothing, since those lines are
   served anyway. The output grid matches every transport profile's axis, and
   costs one extraction pass per slice. Or both, behind a key.

   **Settled by building D2's recommendation** (`GEOMETRY-OUTPUT-PLAN.md`
   task 4): the output grid, in one `OutputGeometry` call a written state, at
   the slots `GeometryOutputSlots` chooses — so the pass costs the slots that
   are read and no others, and a model that cannot serve the grid at all gets
   fill values rather than a failed run. The nodes are not written; nothing
   asked for them, and the question can be reopened as a key if something
   does.
2. **Should `AtOutput` points be extracted on every `Solve`** (cheap output,
   costlier residuals) **or only at output?**

   **Settled, 2026-12-26: only at output.** That is also what PR #136 built --
   `geometryForOutput` is reached from the two writers and nowhere else -- so the
   decision and the code already agree. A model may still extract them earlier if
   it wants to; the plan carries the information either way.
3. **Restart warm start.** Should an equilibrium model persist its warm start,
   so a restart's first `Solve` is not a cold content-driven one? The stage-3
   note is the reason to suspect MEQ needs it.

   **Settled, 2026-12-26: yes, in step 5's scope, through the `WriteRestart`
   hook that already exists** -- not a new `saveWarmStart`/`loadWarmStart` pair,
   and not a second file. Ian's ruling: the geometry model exposes a "save state
   so we can restart" function; every model exposes it; one capable of efficient
   cold starts may leave it a no-op. `WriteRestart` already is that function, and
   its default comment already says exactly that.

   Three things are missing, and they are step 5's work:

   * **There is no reader.** Nothing reads `<base>.restart.<name>.nc` back. The
     save half shipped in PR #117/#119 without the load half, which is why a
     restarted coupled run is cold today even for a model that wrote its state.
   * **`FieldModel` has no restart hook at all**, so tier 2 can save nothing.
   * **The `writesRestart` gate defaults off**, and that has already bitten:
     `meq.manta` must set `writes_restart = True` or the hook never fires, which
     took three goes to make reachable from Python.

   The gate is not tidiness. Its comment records a measured cost: writing a
   model's restart hands it the equilibrium *at the restart state*, and when
   neither cache holds that state -- every run with `WriteGeometry` off -- that
   is an extra equilibrium solve, which
   `write_geometry_off_asks_nothing_for_output` pins. **A warm start does not pay
   it**, being state the model already holds when its last solve finished and
   needing no equilibrium at any particular state. So the save may be
   unconditional while the gate stays on the part that needs an equilibrium
   handed to it.

   Step 5's checklist must name the Python chain explicitly -- trampoline,
   binding, `.pyi`, `__init__.py` re-export -- because that is the chain that
   took three attempts and whose failure is silent.
4. **The fixed-point option at t0** (`InitialGeometryIterations`, default 0,
   iterating from `eq0`): build it in step 5, or leave it until a case needs it?

   **Settled, 2026-12-26, and the question was the wrong shape.** Ian's ruling
   restates D5 rather than choosing an option inside it:

   * The default is that **geometry runs from the evolved variables**. A case
     gives `u0` in the `{u_i}` it evolves, with no geometry; the model's geometry
     follows from that state. No iteration, no two stages.
   * **Every physics case must give an initial guess before it has a geometry.**
     A contract, not a default.
   * A case whose initial condition is naturally `n_i` rather than `V'<n_i>` is
     supported **only** by the iterated mechanism and must **opt in**. On opt-in,
     MaNTA Picard-iterates the model's geometry hook against the case's
     state-from-geometry hook to reach a consistent `t0` state.
   * **A steady solve defaults to no iterations.** It converges to the consistent
     state regardless; the cost of starting inconsistent there is Newton steps,
     never correctness.

   So D5's two-stage path becomes the opt-in branch rather than the default, and
   `InitialGeometryIterations` is how a case asks for passes. Build the loop.

   **One warning, from the survey.** Each Picard pass is a cold, content-driven
   equilibrium solve -- exactly the operation the stage-3 note records stalling at
   0.18 of its first residual in MEQ. The loop built for the coupled case is made
   out of the thing that case is worst at, so the first case to opt in may find
   one pass costs more than the inconsistency it removes. Step 5 therefore also
   builds the **measurement**: one info line a run giving the WRMS gap between
   `eq0` and `Solve(u0)` at the basis nodes. That line is the only evidence that
   can say whether a pass is worth paying for. §10.2 records which case would
   violate the contract, and why none does today.

   **What the guess is, in practice.** The contract does not ask a case to
   invent numbers. A case that means to fix `n(x, t0)` and evolve `u = V'<n>`
   computes its guess with a **fallback geometry it owns** -- for a mirror, the
   vacuum field it already carries (§10.2) -- and the iteration then replaces
   that `V'` with the model's. Ian's worked example, 2026-12-26: fix
   `n(psi, t = 0)`, pass `V'<n>` on a vacuum field, iterate.

   So the formula lives in one place. The case implements `InitialValue` by
   applying `ComputeInitialStateGivenGeometry` to its own fallback geometry, and
   MaNTA applies the same hook to the real geometry on every later pass. Nothing
   is written twice, and MaNTA needs no fallback of its own.

   **What iterates, and what does not.** The **contents** `u` iterate, because
   `V'` changes under them, and the convergence test is on the contents. The
   physical profile the case is holding fixed -- `n(x)`, the thing it actually
   means -- does not, and the case holds it itself rather than handing it to
   MaNTA.

   "Profile" is overloaded and has already caused one misreading: in MaNTA it
   normally means the spatial profile of an evolved `u_i`, which **is** the
   state. This file says **contents** for `u` and **physical profile** for `n`,
   and `InitialPhysicalProfiles` was withdrawn (§8 Q7) partly because its name
   invited the same confusion.
5. **Is a Dirichlet datum enough for the mirror case** at tiers 1 and 2, or are
   step 7's Neumann and Mixed data needed soon?

   **Settled, 2026-12-26: Neumann and Mixed are required, not optional.** Ian:
   tokamak cases at tier 1/2 will certainly use them, mirrors may. The route is
   unchanged -- `BOUNDARY-CONDITIONS-PLAN.md` D7 still supersedes step 7 -- and
   the survey found a reason stronger than either plan gave.

   **The linear general row.** A general end can be declared with coefficients
   instead of supplied by a hook (`BoundaryCondition::fluxRow(a, b, d)`,
   `isLinearRow()`); for a linear row the solver assembles the row itself and
   takes its datum `c` from `LowerBoundary`/`UpperBoundary`. So a Neumann end
   re-declared as `fluxRow(zeros, e_i, zeros)` keeps its datum in exactly the
   geometry-reading hook step 6 is already building, needs no `BoundaryRows`
   override, and therefore does **not** wait on `BOUNDARY-CONDITIONS` step 4's
   unbuilt autodiff and `manta.jax` halves. `a_diagonal_flux_row_is_mixed` pins
   that such a row reproduces Mixed, and `manta.FluxRow` is bound, stubbed and
   re-exported today.

   Both routes must build the same new thing -- a geometry column on a trace row,
   carried through the condensation and every coupled solve -- but on the D7 route
   it is one block on `BoundaryRowJacobian`, written through
   `addBoundaryRowJacobian`, which is already the single place both the forward
   Jacobian and the adjoint take their boundary-row derivatives. One write serves
   both, so "both or neither" is satisfied by construction.

   **The cost, and it is accepted** (Ian, 2026-12-26: round-off changes are
   fine). A Neumann end that reads geometry is **re-spelled** as a flux row, not
   given a different condition: `BoundaryKind::Neumann` fixes `q_i = c`, and the
   linear flux row `sum_j (a_j lambda_j + b_j q_j + d_j sigma_j) = c` is that
   same equation at `a = 0`, `b = e_i`, `d = 0`. `a_diagonal_flux_row_is_mixed`
   and `a_unit_trace_row_is_dirichlet` pin the same relationship for the other
   two kinds.

   What moves is arithmetic order. The first of those tests says so in its own
   comment -- *"The same row through the static path and through the general
   one. The arithmetic is not the same, so this is round-off, not bits"* -- and
   checks agreement to 1e-9 rather than to the last bit. So a respelled case's
   answers shift at round-off.

   This does not weaken the `cmp` evidence: no regression `.conf` exercises the
   mirror case, so all seventeen stay byte-identical, and the inert-when-unused
   rule is untouched. What was accepted is that the respelled case's own output
   stops being bit-identical with its past.

   The alternative was to teach the static Neumann path a geometry-reading
   datum, keeping the spelling and the bits. It was rejected because the
   geometry column has to land on a trace row and `addBoundaryRowJacobian` is
   already the one place the forward Jacobian and the adjoint both take their
   boundary-row derivatives: one write serves both, where the static path would
   be a second mechanism and a second transposition for the same capability.
6. **Which `u` do declared outputs see under `Superconvergent`?**

   **Settled, 2026-12-26: `u*` with the clamp, as the physics does**, so a
   derived flux in the file is the flux the run used. Ian: `u*` is only useful on
   a superconvergent run and is no better than `u_h` on a normal one -- so a
   non-superconvergent run's outputs see `u_h`.

   State the rule as **"outputs see exactly what the physics saw"** rather than as
   a condition to re-derive. `physicsNodesAt` already switches on
   `superconvergent`, and that is the predicate to follow.

   **The trap is live.** `postprocessor` is built whenever
   `k >= 1 && massFromHook`, which is most normal runs, and `NetCDFIO` already
   writes a `u_star` variable under a bare `if (postprocessor)` -- so a
   non-superconvergent `k >= 1` run today ships a `u_star` group its physics never
   used. An implementer who copies that idiom into step 4 gets `u*` in outputs on
   runs whose physics used `u_h`, which inverts this ruling rather than merely
   wasting effort.
7. **Names.** `BoundaryValue`, `InitialState`, `InitialProfiles`,
   `OutputGeometry`, `GeometryOutputSlots`, the group `Outputs`. All follow the
   UpperCamelCase rule; change them before step 1 if any reads wrong.

   **Settled, 2026-12-26.** `InitialState` becomes
   **`ComputeInitialStateGivenGeometry`**, Ian's name in UpperCamelCase, and it
   is the **only** new hook step 5 adds. **`ComputeGeometry`** is prose for the
   existing `Solve`-then-`Geometry` pair, not a third name for it.

   `InitialProfilesAt` and `InitialEquilibrium` are both **withdrawn**. D5
   needed them to construct a geometry out of nothing; Q4's contract that every
   case gives a guess before it has a geometry supplies that seed directly, so
   pass 0's geometry is `ComputeGeometry` applied to the case's ordinary
   `InitialValue`, and each later pass calls
   `ComputeInitialStateGivenGeometry`. The case holds its own `n_i` -- it parsed
   the config -- so nothing is carried through MaNTA, and the collision between
   `InitialProfiles` and `AutodiffTransportSystem`'s member of that name goes
   with the hook. Tier 2 is unchanged: `psi0` comes from `InitialFieldValue` and
   its geometry is known before the transport state.
8. **Should the equilibrium cache key on the inputs a model reads?** See
   section 9, item 10. It is not part of this design, but MEQ pays for it on
   every `IDACalcIC` iteration.

---

## 9. Found while reading

Broken or inconsistent now, independent of this design:

0. **`printOnNodes` solves an equilibrium at the residual vector.** In a
   `PHYSICS_DEBUG` build, `.dydt.dat` and `.res.dat` are written by
   `printOnNodes(out, t, res)` / `(out, t, dYdt)`
   (`Solver.cpp:625, 631, 1329, 1330, 1358, 1363`), and it calls
   `evaluateGeometry` on that vector as if it were a state
   (`SystemSolver.cpp`, `printOnNodes`). So MaNTA asks the model to solve an
   equilibrium at a residual, prints geometry from the answer, **and leaves it
   in `equilibriumCache`** — the next real lookup then misses and warm-starts
   from nonsense. Debug-only and older than this design; found by the review of
   `GEOMETRY-OUTPUT-PLAN.md`, and left alone there because fixing it means
   deciding what geometry a residual print should show. The geometry plan does
   announce those points, so a model that honours the plan is not *refused*;
   it is merely asked something meaningless.

1. **Steady output evaluates geometry and diagnostics at `t = 1`.**
   * `WriteTimeslice(STEADY_STATE_TIME)` (`Solver.cpp:1186, 1375`) passes the
     label (`SystemSolver.hpp:124`) as the evaluation time to
     `writeFieldTimeslice` and `writeDiagnostics` (`NetCDFIO.cpp:326, 328`).
   * The restart file uses `tret = t0` (`NetCDFIO.cpp:476`).
   * The cache keys on `t` (`SystemSolver.cpp:342`), so an equilibrium run
     makes an extra `Solve` at `t = 1`.

   Step 0.
2. **Output can perturb an equilibrium run.** The output's `geometryAt` →
   `equilibriumAt` (`SystemSolver.cpp:357-366`, `336-355`) replaces the
   single-slot cache at IDA's interpolated output state. The next residual's
   `Solve` then warm-starts from it. Predicted, not measured; step 2's test
   decides.
3. **`nGeom x nOut` single-point `Geometry` calls per write**, each computing
   every slot (`NetCDFIO.cpp:268-277, 291-299`), at the t0 slice, at every
   slice, and in the restart file. 103,243 calls a write for MEQ's 343 slots,
   the first of which is refused.
4. **An output failure masks the solver's failure.**
   * `Solver.cpp:1240-1245`: `WriteTimeslice` runs before
     `throw "IDASolve could not complete"`.
   * `Solver.cpp:1185-1187`: inside the steady `catch (...)`, a throw from
     `WriteTimeslice` replaces the original exception, and `closeOutputFiles()`
     is skipped.
5. **Output-time geometry is fetched point by point at points no fixed-point
   source serves.** `AutodiffTransportSystem::initialiseDiagnostics` /
   `writeDiagnostics` call `fillGeometry` per output point
   (`PhysicsCases/AutodiffTransportSystem.cpp:598, 641`). `nodalStates` calls
   the provider once per basis node (`TransportSystem.hpp:869-877`).
6. **Python cases have no diagnostics hooks at all**: none of the three are
   bound in `PyTransportSystem.hpp` or `Python.cpp`.
7. **`manta.jax`'s default `InitialDerivative` is `jax.grad(InitialValue, x)`**
   (`python/manta/jax/transport_system.py:181`, `vectorized.py:244`). It is
   correct today. It becomes silently wrong for any initial value that reads
   geometry handed in as data, which is why D5 derives `q0` instead.
8. `TransportSystem.hpp:709`'s "a geometry-dependent boundary condition is out
   of scope" is accurate today. Step 6 must change it.
9. `updateBoundaryConditions(t0)` runs before the initial state exists
   (`SystemSolver.cpp:818`). Correct for every datum today; a state-dependent
   datum needs the second call D5 adds.
10. **The equilibrium cache keys on the whole `[sigma | q | u | aux]` prefix**
    (`SystemSolver.cpp:341-344`), while MEQ reads only `Variable`. So:
    * every `IDACalcIC` iteration (`u` held, the algebraic parts moved) is a
      fresh `Solve` with identical MEQ inputs;
    * a cold time march solves once inside `assignSigmaFromFlux` (`sigma`
      still zero) and again for the initial `du/dt` solve, on the same `u`.

    A spec field declaring which components a model reads would key on those
    alone. Cost, not correctness.
11. `consistentAlgebraicDerivatives`' forward difference (`Solver.cpp:968`)
    evaluates the residual at `t0 + 1e-7`. For an equilibrium run that is one
    more `Solve`, and it evicts the cached equilibrium. A model with no
    explicit time dependence could declare so, and the key would drop `t`.
    Cost only.

On MEQ's side:

12. `meq.manta`'s model does not override `resetForRun` (`manta.py:468-484`),
    and its `Session` survives across runs (section 6, item 5).
13. `star_points()` (`manta.py:75-84`) duplicates
    `Postprocessor::starPointsOn` operation for operation, because bit-equal
    points are required. Step 1's plan removes the need.

---

## 10. Survey against the code of 2026-12-26

Steps 1 and 2 landed in PR #136 and moved code this file describes. Two agents
read the two halves of steps 3-8 against `main` at 487194a, and a third
re-opened the files to check them. This section is the authority wherever it and
the body of this file disagree; the body is kept as written, since it is the
argument the rulings in §8 were made against.

**Citations in the body are pre-#136 and have drifted.** The survey checked
about sixty `file:line` claims and corrected ten. Treat every line number in
§§1-9 as needing re-checking before it is acted on.

### 10.1 The PR order, and what can actually run at once

Nine PRs, in this order. P0 first because without it the first lane to land
rewrites three shared surfaces and the second rebases through conflicts that
have nothing to do with its own change.

0. **P0, shared precursor.** `FieldModelEquilibrium` forwards `prepareGeometry`
   and `OutputGeometry` to its wrapped `FieldModel` (see §10.3), plus the
   merge-surface edits: the `py::class_<EquilibriumModel>` chain terminator on
   its own line, all four new boolean fields pre-added to `GeometryPlanTests`'
   `Options`, and a defaulted `everySiteUsed` escape on
   `checkEveryAskIsAnnounced`. All inert.
1. **P1, step 4b's batched provider and `outputSlice()`.** The only change in
   either lane that removes a cost live on `main`. It deliberately moves written
   bytes, so it goes early and alone, **before anyone else's `cmp` baseline is
   taken**.

   Two small PRs go beside it, both independent of either lane and both
   byte-moving, so they land in the same window: the geometry-less `ScalarG`
   fix (§10.3 item 15 -- Ian: wherever it reaches `main` fastest, which is its
   own PR) and the fill-value revert (§10.5).
2. **P2, steps 6 + 8 together.** Dirichlet boundary values with geometry and the
   adjoint in one PR. The longest pole, and the tier-1/2 capability §8 Q5 made
   mandatory.
3. **P3, step 4a:** Profile outputs only. Needs no new `NetCDFIO` primitive.
4. **P4, step 3:** the model's own output group. Collides with P3 only inside
   `WriteTimeslice` and `initialiseFieldOutput`, so sequence those two.
5. **P5, step 5a:** the initial state with geometry, C++ core. First PR to edit
   the superconvergent basis-node gate in `geometryPlanFor`, and the first to
   need a third `GeometryCadence`.
6. **P6, step 4b':** Total outputs and the basis-node widening. The *other*
   editor of that same gate; must follow P5 and cannot overlap it.
7. **P7, `BOUNDARY-CONDITIONS` step 6:** Neumann and Mixed through the linear
   flux row. Depends on P2, and is the only change in either plan that breaks
   `solveTransportAdjoint`'s stated invariant that the trace rows' right-hand
   side is identically zero -- so it goes alone and re-states that contract.

   > **Built. The last sentence was wrong**, and the contract is re-stated to
   > say why rather than to weaken it: `A1` is a *column* block of the forward
   > Jacobian, so its transpose carries the adjoint lambdas out of that solve
   > and never into its right-hand side. §10.12.
8. **P8, the Python halves of everything**, and one `stubs-update`.

   > **Split into three, one per lane, built in this order.** The reason P8 is
   > one item above is the `.pyi` conflict, and that is a hazard between
   > *concurrent* branches only: three PRs in sequence each end with their own
   > `stubs-update` and never meet. Against that, one PR carrying the boundary
   > data, the outputs, the model's output group and the initial state would be
   > four unrelated surfaces in one review, each with its own RED.
   >
   > * **P8a, the boundary half** (steps 6 + 7). Built.
   > * **P8b, the output half** (steps 3, 4a and 4b'): `manta.Output`,
   >   `OutputKind`, `ComputeOutputs`, `ComputeOutputTotals`,
   >   `manta.OutputGroup` and the model's three output hooks. Built; §10.14
   >   has what it found.
   > * **P8c, the initial-state half** (steps 5a + 5b): `InitialProfilesAt`,
   >   `InitialState`, `InitialEquilibrium`, `InitialScalarValueFromState`, and
   >   `ReadRestart`. Built; §10.15 has what it found.
   >   `InitialFieldFromProfiles` is **not** in it, and cannot be: `FieldModel`
   >   has no pybind11 class at all, so there is nothing for a tier-2 hook to
   >   hang on. That is a known limitation of the Python surface as a whole,
   >   not a gap in this lane.

**Concurrency is two sustained, three at the peak**, and the ceiling is not code
overlap:

* `python/manta/_manta.pyi` is committed and regenerated wholesale, and its
  `__all__` is one sorted line. Any two in-flight PRs that bind anything
  conflict there, and hand-merging a generated stub is how it silently stops
  matching the module. **Never resolve a `.pyi` conflict by hand: rebase, then
  rebuild the `stubs-update` target.** That alone is why P8 exists.
* The superconvergent basis-node gate in `geometryPlanFor` has exactly one
  editor per lane, with different intent. P5 and P6 cannot overlap at all.
* The `cmp` proof is against a moving `main`. P1 changes a written time series,
  so the moment it lands every other branch rebuilds its baseline. P1 is a
  barrier for everyone's evidence, not just its own merge.

The merge point does not parallelise: `main` is protected with `strict: true`,
so each PR must be up to date before it merges, and a full `ctest` plus a build
plus two `cmp` runs is 30-45 minutes on the critical path whatever else is
happening. **Concurrency buys author throughput, not merge throughput.** Each
live worktree also needs its own build directory, and `cmp` needs a build of
`main` beside it -- two worktrees is four build trees plus SUNDIALS.

### 10.2 Which case violates "an initial guess before geometry"

§8 Q4 makes it a contract that every physics case gives an initial guess with no
geometry. **No case in the tree violates it, and exactly one satisfies it by
carrying a private geometry of its own.**

`python-physics/mirror-plasma` builds every initial value out of the geometry:
the profile shape is a cosine **in major radius**, `R = MagneticField.R_x(x)/a`,
and the angular momentum is `omega R^2 n0` with `omega = sqrt(Te) M0 / R`. Its
`InitialAuxValue` goes through `MirrorPlasmaState.from_state`, which reads
`VPrime` and `dRdx`. Its `LowerBoundary` and `UpperBoundary` are literally
`InitialValue(index, 0.0)` and `(index, 1.0)`, so the boundary data reads
geometry by the same route.

This is intrinsic, not sloppiness: `Rmin` and `Rmax` are metres and the edge
values are stated at a wall radius, while `x` is the coordinate the equilibrium
*produces*. Asking that case for a profile in `x` with no geometry asks it to
state a real-space condition in a coordinate it does not yet know -- §1.3's
chicken-and-egg in its physical form.

It complies today because `params.MagneticField` is the case's **own analytic
field**, a fixed map it builds in its own constructor. It violates the contract
the moment that field becomes MEQ's, which is what tier-1/2 coupling does. So
the opt-in branch of §8 Q4 exists for precisely the case that currently
satisfies the contract by carrying a private geometry -- and when it moves onto
MEQ its initial guess becomes "use my analytic field", a sensible seed that one
Picard pass replaces. It is not starting from nothing.

Two consequences. **The same case needs step 6 for the same reason it needs
step 5**: shipping step 5 alone leaves it able to form a `t0` state it cannot
then hold at the wall. And a clean counterexample exists:
`ThetaPinchDiffusion` sets `readsGeometry = true` and throws from every
geometry-blind hook, yet takes its initial value from an analytic profile in `x`
with no geometry at all. Geometry-dependent physics with a geometry-free initial
condition is not a contradiction.

### 10.3 Defects found, independent of this design

14. **`FieldModelEquilibrium` forwards neither `prepareGeometry` nor
    `OutputGeometry`** to the `FieldModel` it wraps. It overrides only `Solve`,
    `Geometry`, `applyResponse`, `applyResponseTranspose` and `resetForRun`, so
    a tier-2 model wrapped as a tier-0/1 equilibrium receives neither the
    geometry plan nor the batched output hook. A gap left by PR #136, which
    neither its review nor the review commissioned for it caught. P0.
15. **The diagnostics writers call `ScalarG` with a geometry-less state.**
    `AutodiffTransportSystem`'s `initialiseDiagnostics` and `writeDiagnostics`
    build the state with `evalOnNodes`, which carries no geometry rows, while
    the residual path uses `scalarStatesAt`. For a case with a geometry-reading
    scalar constraint that is an out-of-range `State::geom(i)` read in a
    non-DEBUG build. It is in the output path and fixing it changes a written
    time series, so it cannot ride along silently. P1.
16. **The restart file re-enters `initialiseFieldOutput`.** That function serves
    both the slice file and the restart file, on its own freshly built grid. A
    step-3 output hook hung off it would fire initialise, write, finalise, then
    initialise again -- and would write the model's group into
    `<base>.restart.nc`, which contradicts D4's own principle that derived
    output stays out of the restart file. One decision is needed for both.
17. **`NetCDFIO` writes `u_star` under a bare `if (postprocessor)`**, so a
    non-superconvergent `k >= 1` run ships a `u_star` group its physics never
    used. Pre-existing; §8 Q6 says why it must not be copied.

### 10.4 Settled after the survey, 2026-12-26

* **A case declares which geometry slots its outputs read**, as data, the way
  `geometryDerivatives` and `EquilibriumResponse` are declared (§2). MaNTA then
  asks the model for the union of the written slots and the declared-read slots,
  the output table stays in **spec order**, and a case whose output reads a slot
  `GeometryOutputSlots` dropped is **refused at setup, naming the output and the
  slot**. MEQ pays for what is used and nothing is renumbered.

  The alternative -- serving outputs from the written slots alone -- was
  rejected as a trap that cannot be fixed locally. The output table is
  renumbered `0..slots.size()-1` while `State::geom(i)` is in full spec order,
  so a case reading `g(Vprime)` under `GeometryOutputSlots = ["B"]` gets `B`,
  finite and plausible and wrong; the same case gives different output values on
  two runs differing only in a config key; a case reading `g(2)` from a one-row
  table makes an out-of-range read in a non-DEBUG build; and with
  `WriteGeometry = false` the table has no rows at all. Fixing it means handing
  the case a slot-to-row map that changes per run, which makes the case's own
  output formula configuration-aware, and that propagates into `manta.jax` and
  the Python layer.

* **`initialStateReadsGeometry` is per case, not per variable.** A case that
  needs geometry for one initial profile is unlikely to ignore it for the rest,
  and under an iteration a profile that does not change costs little to carry.
  So when the flag is set the geometry-aware hook fills every variable, the
  pointwise `InitialValue` path is used only for pass 0's guess, and **P5 must
  drop the `InitialProjection` evaluation-plan site under the flag** or the plan
  announces 30 Gauss points a cell that nothing visits. A case wanting geometry
  for one variable and not the others writes all of them through the hook and
  ignores the argument in the rest, at no cost.

* **A restart file carries enough to reconstruct MaNTA's state and nothing
  else.** Ian's rule. Diagnostics are derived, so a model's own output group
  (step 3) goes in the slice file and in **neither** restart file. Model
  *state* splits by tier: at tier 2 `psi` is in the DAE vector, so it is MaNTA's
  state and belongs in `.restart.nc`; at tiers 0 and 1 the state is the model's
  own and goes to `<base>.restart.<name>.nc`, where `WriteRestart` already
  writes it.

  **The rule also indicts the restart file as it stands.** Beyond the
  `RestartData` group that holds the N_Vector, `WriteRestartFile` writes `u`,
  `q` and `sigma` interpolated onto a 301-point output grid (its own comment
  says `// Include profiles for debugging`), `u_star` when a postprocessor
  exists, and the whole geometry group through `initialiseFieldOutput`. All of
  that is derived. **The rule applies retroactively** (Ian, 2026-12-26): those
  parts come out. It is future work and nothing waits on it -- see `TODO` -- but
  **nothing built from here may depend on them still being there.** When they
  go, the restart file stops asking a coupled model for geometry at all, and the
  shared `OutputGeometry` call between the restart file and the last slice that
  PR #136 introduced goes with them.

  Two readers, and only one is at risk. `MaNTA.cpp`'s `LoadFromFile` reads the
  `RestartData` group alone, so the restart path proper is unaffected.
  `AutodiffTransportSystem::LoadDataToSpline` -- the `InitialProfile = "NcFile"`
  feature -- reads the per-variable `u` and `q` on the output grid, which is
  exactly what comes out. It opens whatever file it is given, and the main `.nc`
  output carries the same groups, so that feature keeps working when pointed at
  a run's output file and stops working when pointed at a `.restart.nc`. The
  cleanup checks that rather than discovering it.

* **Step 8's first consumer is a test case, not the mirror case**, because the
  mirror keeps its controller scalars in the configurations that want gradients.
  The scalars-beside-geometry refusal is adjoint-only and substantive -- the
  forward Jacobian carries the scalar rows' coupling through the geometry, but
  neither adjoint solve does, so the gradient would drop a share beside a
  correct `G` -- and step 8 does not lift it. Build step 8 for the rule and the
  capability, and do not sell it as unblocking the mirror.

  **The fixture is `Tests/UnitTests/ThetaPinchMMSTests.cpp`**, which already
  runs a manufactured theta pinch at all five tier configurations -- tier 0
  consistent, tier 1 reduced, tier 1 with `G'` differenced, tier 1 native on
  `ThetaPinchPressureBalance`, tier 2 coupled -- transient and steady, with a
  mesh study holding each lower tier to tier 2's answer. Geometry-reading
  physics, no scalars, closed form, every tier. Steps 6 and 8 extend it rather
  than building a case; D6's test list is written as though they had to start
  from nothing.

### 10.5 The fill-value bargain is reverted

PR #136 shipped a bargain: a model that refuses geometry at the output points
gets `NetCDFDoubleFill` written into the file and a warning, and the run
continues. **Ian reversed it on 2026-12-26.** A physics case is handed the
config file and chose the model it couples to, so a request the model cannot
serve is a configuration error, not a runtime surprise, and MaNTA bails.

Two findings behind the reversal: a fill value consumed by a case's own formula
becomes *finite* garbage with nothing marking it, and nothing sets a
`_FillValue` attribute on the variable, so a reader sees `9.96921e36` as an
ordinary float rather than as missing data.

What the revert removes: the `try`/`catch` in `geometryForOutput`, the
`outputGeometryFailures` counter and its warn-once, the run-summary line,
`NetCDFDoubleFill` itself (that was its only use), and the test
`a_refused_output_point_writes_fill_values_and_the_run_completes`, inverted.
Plus the three documentation passages that describe the bargain as the contract.

**Two things must survive it.** `writeBeforeFailing` (step 0, PR #103) is a
different guard for a different purpose: it stops an output throw from replacing
the solver's own exception on an already-failing run, and from skipping
`closeOutputFiles()`. And the better place to refuse is earlier still:
**`prepareGeometry` announces the output points at setup**, before any solve, so
a model that cannot serve them says so there and the run dies with a message
naming the points rather than at the t0 slice. The bargain was designed before
that announcement existed in the same change.

This simplifies step 4: with no bargain there is no line for declared case
outputs to fall on either side of.

### 10.7 Step 8 at tier 1: the fallback was the right one to keep

Step 8 shipped in step 6's PR on the argument that the Dirichlet term goes
naturally into `A1` and `A_g`, and that `assembleAdjointOperator` transposes
those wholesale, so the transposition arrives without being written. **At tier 2
that is exactly what happened**: the forward term was added to `A1_cellwise`,
nothing was written for the adjoint, and `the_adjoint_inverts_the_transpose_
through_a_geometry_datum` passes at 9.6e-10 against 2.31 with the datum's rows
dropped from the record.

**At tier 1 it does not, and the reason is structural.** Tier 1's adjoint
coupling variable is `op.n = nCells * nPerCell()` -- the geometry at the physics
nodes, cell by cell -- while the forward coupling variable is longer than that
whenever anything reads the geometry anywhere else. The scalar rows already hit
this, which is why a tier-1 adjoint with scalars and geometry is refused; the
boundary's two faces hit it the same way, because a cell's `A_g` columns are
that cell's physics nodes and the faces are not among them (Chebyshev points of
the first kind are strictly interior). The forward solve carries them in a block
of its own, `ReducedBlocks::boundaryAg`, and `reducedAdjointCouplingOperator`
has no place for it.

So the refusal step 6 described is kept, at tier 1 only, in the same two places
the scalar one is made. Lifting it is a real transposition -- an extended
adjoint coupling variable with `applyCT`/`applyLT` over the appended points --
and it would lift the scalar refusal with it, since both want the same thing.
That is one piece of work, not two, and it belongs to neither P2 nor P7.

### 10.8 `addVariable` has no `timeDependent` argument

§4.1 gave it one, beside a `dims` list whose comment said "`t` and `x` are the
run's own" and whose worked MEQ call is `add_variable("psi_RZ", ["t", "R",
"Z"])`. Those are two spellings of one fact, and they disagree: with `t` in
`dims` the flag carries no information, and without it the flag would have to
be authoritative and the MEQ call is wrong.

**`dims` wins and the flag is dropped.** It is the one that already has to be
right -- the dimension list is what netCDF is given -- and a variable's time
dependence is exactly "does it carry `t`". Two spellings of one fact is the
shape of defect this tree keeps meeting (`getDoF()`'s three copies,
`outputGridFor`'s three), and the usual remedy of checking one against the other
does not apply here: a new API need not grow a redundant argument just so that
it can be validated against itself. `put` already says which slice is being
written, and the writer refuses a time index on a variable without `t` and
demands one on a variable with it.

One rule follows and is enforced: `t` may appear only first, because netCDF
grows only the unlimited dimension and only in first position. Left to netCDF
that is an `NcBadDim` at the first `put`, long after the declaration that is
wrong.

**P8 binds it without `time_dependent`.** §4.2's signature is superseded here.

### 10.9 Three hooks that could not be overloads, and a log level that could not be INFO

Three findings from building 5a, each of which cost a build and none of which
the design could have predicted from reading the code.

**`-Woverloaded-virtual` forbids the natural spelling.** The design gives
`InitialScalarValue` and `InitialFieldValue` a second form taking the geometry
(§4.1), which reads as an overload and was written as one. It does not compile:
a derived class that overrides only one of two virtual overloads *hides* the
other, and this build makes that warning an error. For `InitialScalarValue`
that is **every case with a global scalar**, and for `InitialFieldValue` every
field model. The first failure was not even in a case -- it was pybind11's
`.def("InitialScalarValue", &TransportSystem::InitialScalarValue)`, reporting
`op_enable_if_hook is not a member of char[19]`, which names neither the
overload nor the ambiguity.

So the two new hooks are `InitialScalarValueFromState` and
`InitialFieldFromProfiles`, and `InitialState` likewise sits beside
`InitialValue` rather than overloading it. P8 binds these names.

**`logmsg<LOG_LEVEL::INFO>` is compiled out of a Release build.**
`Logging.hpp` sets `max_log_level` to `WARNING` unless `DEBUG` or `VERBOSE` is
defined, and `logmsg` tests it with `if constexpr`. §8 Q4 asks for the
`Solve(u0)`-against-`eq0` gap as "one info line"; an INFO line is invisible in
every build a user runs, so the measurement would have existed only in the
source. It is `std::println`, like the run summary's own lines
(`Solver.cpp`'s `Equilibrium mesh adapts`). The per-pass lines are `std::println`
too and print only on a run that asked for passes; the non-contraction warning
stays `WARNING`, which is compiled in.

**The no-contraction test needs slack.** §8 Q4 says to stop "when the ratio of
successive increments reaches 1". The increments are measured in the run's error
weights, `1/(rtol |u| + atol)`, which is *relative* -- so for a map diverging
geometrically with multiplier `b`, the ratio tends to `(b-1)/b` from one side
and the test is then decided by round-off. A fixture with `b = 1.5` ran its full
budget of 12 passes under a bare `>=`. The test is `change >= 0.9 *
previousChange`, which stops it at 5; a loop contracting by less than a tenth a
pass would in any case exhaust its budget without reaching tolerance, which is
the waste the check exists to catch.

### 10.10 Naming the restart file, and where the reader goes

Two things from building 5b, neither of which the design records.

**The run's restart filename had three spellings and the model's had one.**
`<OutputFilename>.restart.nc`-or-`RestartFile` was open-coded in `MaNTA.cpp` and
`PyRunner.cpp`, and `writeModelRestart` built `<baseName>.restart.<name>.nc`
from a base that is `inputFilePath.filename()` -- which is `OutputFilename`, so
the two agreed only by coincidence and only when `RestartFile` was unset. A
reader that spelled it for itself would have found nothing whenever a run was
restarted from a named file, and nothing would have failed: the model would
simply cold-start, which is what it did before the reader existed. So
`restartFileFor` names the run's restart file once and `modelRestartPath` names
the model's once, from whichever file the run was actually loaded from.

**The reader goes above `ApplyDirichletBCs` in the restart branch.** The seed
must be in `equilibriumCache` before anything evaluates physics at the restored
state, because the first `Solve` is the one that gets the warm start -- and on
the projection path that first `Solve` is taken by `assignSigmaFromFlux` a few
lines below. This is the same ordering constraint 5a's measurement has, from
the other end.

**`FieldModelEquilibrium::ReadRestart` returns null.** At tier 0 psi is the
wrapped model's alone -- MaNTA's own restart file does not carry it, since it is
not a solver unknown -- and `FieldModelEquilibrium` does not own the file the
model just read, so it cannot build a `FieldModelState` from it. What it can do
is let the model restore itself; the psi then comes back through the model's own
`InitialFieldValue`, which `Solve` asks for when it has no warm start. A return
value here would require this class to agree with the model about the file's
contents, which is the coupling these hooks exist to avoid.

### 10.11 What a total is handed, and what gates it

Two things D4 leaves open, settled in P6 and written down because neither is
recoverable from the code without the argument.

* **A total is handed `ScalarG`'s state, not the output state.** D4 spells out
  the profile's state -- `u*` under the superconvergent scheme, the
  `NonNegative` clamp applied -- and says of a total only that the signature is
  `ScalarG`'s, "so an integral uses the run's own quadrature weights". That
  settles the weights and not the state, and the two cannot be chosen
  independently: the weights belong to the degree-*k* basis, so
  `weights.dot(u)` is the exact integral of the discrete solution, while `u*`
  is degree *k+1* and the same rule integrates its degree-*k* interpolant --
  a quadrature of nothing in particular. The clamp goes the same way: `ScalarG`
  is handed unclamped values and a case that writes one quantity as a scalar
  constraint and as a total should get one number, not two.

  So `totalStatesAt` is `Y.evalOnNodes()` with geometry, and the geometry *is*
  a write's: `geometryForOutput`, off the output equilibrium, because that is
  the state being written and it is what the `AtOutput` site announces.
  `a_total_is_handed_the_nodal_state_not_the_output_state` pins it directly --
  the handed `u` equals `yJac.u(0)(x)` at every basis node under the
  superconvergent scheme, with the gap between `u` and `u*` asserted first so
  the check cannot pass vacuously.

* **A total is gated on `WriteOutput` and not on `OutputPoints`.** A profile
  needs a grid to be written on and a total does not: it is a time series on
  `(t)` alone, read off the basis nodes. So the two kinds are gated differently
  in both plans and in both writers, and a run with `OutputPoints = 1` -- which
  makes no grid at all, the pre-existing edge the output path carries -- writes
  its totals and no profiles. The group is not created when there is nothing to
  put in it, so a case with profiles only and no grid still writes no group.

One cost is worth recording. `geometryForOutput` caches one state, keyed on the
points as well, so asking for the basis nodes after the output grid displaces
it: **one extra `OutputGeometry` call per written slice**. Both writers take
the totals last, after everything that reads the grid, which makes it one per
slice rather than one per writer. Asking for the union of the two sets in one
call would remove it and is not open to us: the two plans announce two sets,
and a model that refuses what it was not promised would refuse the union.

**Two defects found while building this, both fixed here and neither caused by
it.**

* **`WriteRestartFile` kept a second copy of the output-grid arithmetic**, and
  the two copies agreed for every `nOut` but one. At `nOut == 1` the formula
  `i * (b - a) / (nOut - 1)` is `0 / 0`, so every point came out NaN and the
  first profile write threw `Evaluation outside of grid`, while `outputGridFor`
  returns an empty grid for the same input. **A run configured with a single
  output point died at its restart write**, with a message about the solution
  rather than about the grid. This is exactly the trap the geometry plan's own
  `AtOutput` comment says is already avoided -- "the slice file and the restart
  file build from `nOut` with the same formula, so one set, not two" -- and it
  was true only away from the edge. Both callers take the points from
  `outputGridFor` now, and `WriteRestartFile` checks its `nOut` argument against
  the member as `initialiseNetCDF` does. For every `nOut > 1` the arithmetic is
  unchanged character for character, so no written byte moves; `cmp` holds that.

  It surfaced because a total needs no output grid, which made `OutputPoints =
  1` a configuration worth a test for the first time
  (`a_total_is_written_for_a_run_with_no_output_grid`).

* **`docs/dev/configuration.md` had the flux sign backwards**, saying the state
  a declared output is handed carries `State::sigma` as "the *physical* flux
  rather than the stored negated one". That contradicts `outputStatesAt`'s own
  comment and `an_output_reads_the_flux_with_the_sign_every_hook_does`, which
  asserts `stored == -flux`. The code is right and the sentence was wrong.

### 10.12 What the trace block cost, and two things step 7 had wrong

Step 7 and §10.1 between them made three claims about this work. One held, two
did not, and both failures are the kind that is invisible once the code is
written -- so they are recorded here rather than left for the next reader to
re-derive.

**Held: a trace-row block is new structure in the coupled Jacobian.** `A1` is
`(3 nVars + nAux)(k+1)` rows per cell and a trace unknown is in none of them,
so the block is a member of its own at each tier: `A1_trace`, two
`(nVars, nField)` blocks, and `ReducedBlocks::boundaryTraceAg`, two
`(nVars, nGeom)`. Forward they go in through `scatterA1Column` and
`subtractA1Times` at tier 2 and through `reducedCouplingOperator`'s
`subtractRows` at tier 1 -- the three places a coupling increment already met a
full-length vector, so no solve changed shape. `solveHDGJac` already took a
right-hand side in the trace rows (`F = g4`), which is why the forward half
needed nothing else at all.

**Wrong (1): "the transposition arrives free".** That is what step 8 found for
the Dirichlet term and the reason it shipped in P2's PR, and it does not carry
over. `assembleAdjointOperator` transposes `A1_cellwise` cell by cell; a trace
unknown lives on a face *between* two cells and so has no cellwise block to be
transposed along with. `A1_trace_transpose` is built explicitly beside it,
`applyA1TraceTranspose` pairs it with the adjoint lambdas, and
`AdjointCouplingOperator::applyCT` had to take those lambdas -- a signature
change at five call sites, each of which already had the lambda in scope
because `solveTransportAdjoint` returns it. The general lesson is narrower than
"transposition is free": **it is free for a block that lives where an existing
transposed block lives, and for no other.**

**Wrong (2): this breaks `solveTransportAdjoint`'s right-hand-side contract.**
It does not, and the contract now says why. That contract is that the trace
rows' *right-hand side* is identically zero, which holds because the objective
has no trace dependence and neither has `A2`. `A1` is `d(transport residual)/
d(psi)`: a **column** block of the forward Jacobian. Its transpose therefore
reads the adjoint lambdas *out of* the solve and writes into the field rows; it
puts nothing into the right-hand side going in. The prediction confused a
column block with a row block, which is exactly the confusion the declaration's
comment now forestalls. What would break the contract is a trace dependence in
`A2`, and `transposeFieldCoupling` still *checks* for that rather than assuming
it away.

**And one thing neither section saw: it is not only Neumann and Mixed.** A
*linear* general row -- `BoundaryKind::TraceRow` or `FluxRow` given by
coefficients -- takes its datum from the same `boundaryDatum` a Mixed end's
comes from (`SystemSolver::boundaryRows`), so it reads the geometry by exactly
the same route and would have had exactly the same missing block. Narrowing the
refusal to "general ends" instead of retiring it would have left that hole with
a message that said the opposite. The signs are `boundaryRowDp`'s, for the same
four kinds: `+1` at the lower face and `-1` at the upper for Neumann, Mixed and
`FluxRow`, and `-1` at both for `TraceRow`.

A row the `BoundaryRows` **hook** supplies is the one case left out, and not by
refusal: `boundaryFaceState` builds its `State` with `ngeom = 0`, so it has no
geometry to read in the first place. Giving it one is
`BOUNDARY-CONDITIONS-PLAN.md` step 6's other half -- a geometry block on
`BoundaryRowJacobian` -- and is not done here.

**What it costs.** Nothing for a case that does not declare
`boundaryReadsGeometry`, and nothing for one whose ends are all Dirichlet: both
blocks stay empty, every apply returns at its first line, and `cmp` holds over
the whole regression tree. For a case that does declare it with a trace-row
end, one `(nVars, nGeom)` by `(nGeom, nField)` product per face per Jacobian
build, beside a `dGeometry_dpsi` call the Dirichlet half was making already --
the two kinds share one call per face, because it is one geometry at one point
and only the rows that read it differ.

**The refusal that is left** is tier 1's adjoint, unchanged and for its own
reason: that tier's transposed coupling variable is the geometry at the physics
nodes cell by cell, and the two faces are not among them. §10.7 has it. Tier
2's adjoint carries both halves and is checked against a transposed finite
difference at each.

### 10.13 What the Python half found: a datum assembled before psi

P8a is the first thing in either plan to run a geometry-reading boundary datum
against a **real** field model, and it failed on the first try, in the C++ that
shipped with P2 and passed every check P2 ran:

```
RuntimeError: ThetaPinchEquilibrium: V' = 0.000000 at x = 0.000000,
and no equilibrium has a non-positive V'
```

`setInitialConditions` opened with `updateBoundaryConditions(t0)` -- which
assembles `RF_cellwise` and `L_global`, and therefore evaluates every boundary
datum -- and seeded `psi` from `InitialFieldValue` **four lines later**. So the
first datum of the run was handed the geometry of a zero field. P2 knew that
much: it put a second, guarded `updateBoundaryConditions(y, t0)` at the bottom
of the same function, with a comment saying the first set of numbers is
overwritten before anything reads them.

**That reasoning holds for the numbers and not for the call.** A real
equilibrium model does not *return* the geometry of a zero field; it refuses
it, because its metric divides by something the field sets. The call never came
back, so there was nothing to overwrite. Nothing in the tree caught it: no C++
case declares `boundaryReadsGeometry`, and the unit tests' models are closed
forms that are perfectly happy at `psi = 0`.

The fix is ordering, not arithmetic. The opening assembly is skipped for a case
that declares the flag, and `assembleInitialBoundaryData` runs it on each path
at the point where `psi` is final -- after `InitialFieldValue` and after
`setInitialStateFromGeometry`'s Picard passes on the cold path, after the
restart's copy or transfer on the other -- and in both cases before
`ApplyDirichletBCs`, which is the only reader of a boundary datum in between.
The guarded assembly at the bottom stays, for the one path where the two
differ: a restart at another degree rebuilds sigma and the trace between them.

Two things worth carrying forward from it.

* **A toy model is not a model.** Every test of this feature before P8a used a
  geometry that is a closed form of `x` and never refuses anything, which is
  exactly the property a real one does not have. The refusal is the interesting
  behaviour, and it was on the other side of a boundary no test crossed.
* **"It is overwritten before anything reads it" is an argument about values.**
  It says nothing about whether the write itself is allowed to happen, and a
  hook that can refuse turns the two into different questions.

### 10.14 What the output half found: a writer that outlives nothing

P8b bound four surfaces -- `manta.Output` and `OutputKind`, the two
declared-output hooks, `manta.OutputGroup`, and the model's three output hooks
-- and two of them needed a decision the C++ side had never had to make.

**A writer that is safe in C++ is a dangling pointer in Python.** `ModelOutput`
is held by the solver for the length of a run and made *usable* only inside a
hook call by `ModelOutput::Scope`, which is the whole of the contract a C++
model meets: a model that stashes it and writes between calls is refused,
naming its group. Bound the obvious way -- `py::class_<ModelOutput>` and a
`return_value_policy::reference` cast -- a Python model gets the same refusal
for the same mistake, and a *different* mistake for free: keeping the object
past the end of the run, where the writer has been destroyed and the refusal
reads its own group name out of freed memory. That is what the first build did,
and the symptom was the test's `match="ThetaPinch"` failing against the message
`ModelOutput for the group '`, truncated exactly where the name should be.

So Python is handed `OutputGroupHandle` (`PyModelOutput.hpp`): one per hook
call, pointing at the writer for that call, cleared by an `OutputGroupScope`
when the call returns however it returns, and holding the group's name **by
value** so the message can still name it afterwards. Both mistakes are now
refused and neither reaches freed memory. §4.2 said the binding should enforce
the lifetime "the way `StateView` does"; this is stronger than `StateView`,
which is a value copy over a reference that can still dangle, and the
difference is that a model is *expected* to keep its writer across three calls
while nothing keeps a `StateView` at all.

**The output hooks are keyed by name, where C++ indexes by position.** A C++
case fills row *o* of a matrix; a Python case returns `{name: values}` and the
trampoline checks the dict for exactly the declared names of that kind. The
asymmetry is deliberate, and the argument is the one that runs through this
whole plan: **a declared output nobody computed is written, as zero, and no
reader can tell that from a computed zero.** Indexing by position makes a
misspelt output silent; keying by name makes it an error naming the output, at
the first written slice. The same reasoning makes "declares outputs, defines no
hook" a refusal rather than a default, which is the one place a Python case is
stricter than the C++ base it inherits from.

Two smaller things:

* **The names must come from the spec, not from the class attribute.** A case
  declares `outputs = [...]` at class scope, which shadows any property of that
  name on the bound base -- so the bound accessor is `declaredOutputs`, and
  `manta.jax` reads it. The same trap would have caught `variables` had the
  C++ side ever exposed it under that name; it does not, and that is why the
  pattern has worked until now.
* **Three enum values were in C++ and unbound**, exactly as
  `GeometryCadence::OncePerRun` was before P8a: `EvaluationKind::{Output,
  OutputTotals}`, `EvaluationEntry::{ComputeOutputs, ComputeOutputTotals}` and
  `EvaluationCadence::PerOutput`. A Python case could not name the sites it was
  being promised. `the_output_sites_of_the_plan_are_nameable_from_python` is
  the check, and it is worth having one per lane: the gap is invisible from the
  C++ side and costs nothing to leave.

### 10.15 What the initial-state half found: a formed state with no geometry

The hook `InitialScalarValueFromState` exists so that a controller whose
initial value is an integral of the state can read :math:`V'` out of it --
`SystemSolver.cpp`'s own comment at the call site says so, and
`docs/field_coupling.rst` documents it. The state it was handed had **no
geometry**: `formState` built its out-parameter with the right number of
geometry rows and never filled them, so every slot was zero.

Nothing saw it, for one reason: **no case had ever overridden the hook.** The
C++ base ignores its state argument entirely and forwards to
`InitialScalarValue`, `InitialGeometryTests.cpp`'s fixture has no scalars, and
nothing in `PhysicsCases/` sets `initialStateReadsGeometry`. So the first body
ever written for it was a Python one, in this lane, and it divided by
:math:`V' = 0`. The symptom was not a zero or a wrong number -- it was `nan`
in the scalar, then `IDACalcIC could not complete` with retval -14, which
names neither the geometry nor the hook.

Two things are worth taking from it beyond the one-line fix (`out` gets the
same geometry `at` has):

* **A hook whose only implementation is the base that ignores its arguments is
  untested however green the suite is.** `InitialScalarValueFromState` had
  shipped, was documented, and had a plan row; what it did not have was a
  caller that used the argument in question. The three other hooks of step 5
  all had fixtures. This one had a default that could not fail.
* **The bindings are a second implementation of the contract, and that is
  what makes them worth more than their surface.** P8a found the
  initial-condition ordering bug (§10.13) and P8b found a lifetime one
  (§10.14), both the same way: writing the first real client. A lane that
  looks like plumbing has now found one core defect each.

### 10.6 Still open

Nothing in this plan now waits on a decision. One thing waits on work that is
not in this plan:

* **The scalars-beside-geometry adjoint refusal** is what actually blocks
  coupled gradients for the mirror case, which keeps its controller scalars.
  Step 8 does not lift it and it is larger than anything here. It was recorded
  nowhere until 2026-12-26 and is now an entry in `TODO`.

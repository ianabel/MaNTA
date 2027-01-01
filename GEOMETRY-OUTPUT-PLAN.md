# MaNTA announces its geometry points, and serves output from them — geometry I/O steps 1 and 2

> `GEOMETRY-IO-PLAN.md`, which this file cross-references, was deleted once
> every step of it was built: the code and `docs/` carry what survived. Git still
> has it — `git show ba3a306:GEOMETRY-IO-PLAN.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: use `superpowers:subagent-driven-development`
> or `superpowers:executing-plans` to implement this plan task by task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Built and merged (2026-12-26, `110af91..f8f2e86`).** Written the same day
against `main` at 110af91 from reading the code only, and executed task by task
the same day. Where the plan and the code differ, **the code is right and §1.2
and §6 say so** -- the tests made four corrections to it, two of them to
conditions the design had wrong in the direction that costs a model work for
nothing. The arithmetic in the sections below was unmeasured when written and is
left as it was.

**One thing it built has since been reverted (2026-12-27).** The fill-value
guard of §6 -- a failed `OutputGeometry` writing `NetCDFDoubleFill`, warning
once and letting the run finish -- is gone, with its failure counter and its
run-summary line, and its test is inverted. A refusal ends the run. Ian reversed
the bargain on 2026-12-26 (`GEOMETRY-IO-PLAN.md` §10.5): a fill value a case's
own formula consumes becomes *finite* garbage with nothing marking it, and
nothing set a `_FillValue` attribute, so a reader saw `9.96921e36` as an
ordinary float. The sections below are left as they were written -- they are the
record of what was built, not of what is there now.

**Goal:** MaNTA announces every point it will ask geometry at before it asks,
and the output path asks through a hook a model can serve from a snapshot, for
the slots that are wanted. Then a coupled MEQ run can write a file.

**Architecture:** `GeometryPlan`, the geometry source's counterpart of
`EvaluationPlan`, built from the configuration alone and delivered through
`prepareGeometry` in `initialize()`'s unconditional part before the first
`Solve`; `OutputGeometry` on both models, whose defaults are today's behaviour;
`FieldSlot::output` and `GeometryOutputSlots` for choosing what is written; and
a guard that turns a failed output into fill values and a warning (**reverted;
see the note above**).

**Design:** `GEOMETRY-IO-PLAN.md`, D1 and D2, which this executes — **with the
amendments in §1 below, which are not optional reading.** That file's §5 lists
steps 1 and 2 at outline depth; this is the task-by-task version, with the parts
already built taken out.

---

## 1. What the design says that is no longer true

`GEOMETRY-IO-PLAN.md` was written 2026-12-01. Two days later `477f96d` ("Output
geometry in one call a slice, solved apart from the run") built most of D2
without reference to it. The plan's status table still says step 2 is "design",
and its §1.1 still describes the old path. **Read this section before D2.**

Built already, on `main`:

* **One batched call a slice, not `nGeom x nOut` single-point calls.**
  `initialiseFieldOutput` and `writeFieldTimeslice` call
  `geometryAt(y, file.OutputGrid(), tEval)`, which asks an `EquilibriumModel`
  for every slot at every output point in one `Geometry` call. §1.1's "a write
  is 343 x 301 = 103,243 Python calls" is answered: it is one.
* **Output has its own equilibrium.** `outputEquilibriumAt` serves the run's
  cache when it holds `(Y, t)` and otherwise solves once, warm-started from the
  run's and kept in a separate `outputEquilibriumCache`; both are reset in
  `initialize()`'s unconditional part, and `getOutputEquilibriumSolves()` counts
  the extra solves. So §1.1's second defect -- a run taking different steps with
  output on than off -- is fixed, and D2's "the output's equilibrium is never the
  run's" is built. `EquilibriumTests.cpp`'s `writing_output_leaves_the_solve_as_it_was`
  is the test the design called `writing_output_does_not_change_the_run`.
* **A switch.** `WriteGeometry` (bool, default true) leaves the slots out of the
  output and asks the model for nothing;
  `write_geometry_off_asks_nothing_for_output` pins that it costs no `Solve`.
  §1.1's "there is no switch short of `WriteOutput = false`" is answered for the
  all-or-nothing case.
* **The restart file takes the same path.** `WriteRestartFile` calls
  `initialiseFieldOutput(restart_file, tret)` on its own grid, which is the same
  `nOut` uniform points as the main file's.

Still true, and still the reason a coupled run cannot write a file:

* **MEQ serves geometry only at the points it froze at its first `Solve`** --
  faces, basis nodes, star nodes -- and the output grid is none of them. The one
  batched call is refused exactly as the 103,243 were. **A coupled MEQ run with
  `WriteGeometry` on still fails at its t0 slice.** The failure is now one
  refusal instead of a hundred thousand; it is the same failure, and only the
  announcement fixes it.
* **A throw from the output's geometry call still ends the run**, everywhere
  except the two failure paths step 0 guarded (`writeBeforeFailing`). D2's fill
  values and warning are not built.
* **Slots are all or nothing.** `FieldSlot` has `name`, `description`, `units`
  and no `output`; there is no `GeometryOutputSlots`. MEQ's 325 per-node slots
  cannot be dropped while keeping the rest.
* **Nothing is announced.** `GeometryPlan`, `geometryPlan()`, `prepareGeometry`
  and `OutputGeometry` are all absent, re-checked at 110af91.

So step 2's remaining scope is tasks 4-6 below, not the whole of D2, and step 1
is untouched. The one-line summary for the status table of
`GEOMETRY-IO-PLAN.md`: **step 2 is half built, and the half that is left is the
half that makes MEQ work.**

---

### 1.2 As built: two corrections the tests made

Recorded here rather than left in the commits, because both are conditions the
design got wrong in the direction that costs a model work for nothing, and both
are the sort of thing a reader re-derives wrongly.

**The output grid is gated on `WriteOutput`, not on `WriteGeometry`.** The
obvious reading -- geometry output off, so no geometry at the output points --
is wrong. `AutodiffTransportSystem.cpp`'s diagnostics writers call
`fillGeometry` one point at a time at each output-grid point, through the
pointwise provider, whenever a slice is written; `WriteGeometry` governs only
whether the *model's own slots* are written into its group. A model that freezes
the announced points and refuses everything else therefore has to be told about
the output grid even on a `WriteGeometry = false` run. Found by a Python test
(`FreezesEverySolveOnly` refusing `x = 0.0`), and now pinned on both sides.

**`scalarStatesAt`'s basis nodes need `nScalars > 0` as well as
`Superconvergent`.** The design listed the basis nodes under `Superconvergent`
alone and named `geometryInputAt` as the site. `geometryInputAt` evaluates no
geometry whatever -- it is `evalOnNodes` with the scalars dropped. The site is
`scalarStatesAt`, reached from `ScalarGPrime` and the two scalar-constraint
sites, each behind `nScalars > 0`. Announced on a case without scalars it is
`k+1` lines a cell that a model freezes and is never asked for, which is what
`every_geometry_call_is_announced`'s tight direction reported. The same
correction applies to the tier-1 coupling points.


## 2. Global Constraints

* **Only `PhysicsCases/` may be physics; the core is generic.** Nothing here
  names MEQ.
* **Inert when unused.** With no geometry source attached, no new call is made
  and no byte of any existing run changes. With a `FieldModel`, the
  `OutputGeometry` default is today's point-by-point call, so tier-2 runs stay
  byte identical too. Checked by `cmp` over every `Tests/RegressionTests/*.conf`
  (`.nc` and `.restart.nc`) against `main`, as CLAUDE.md requires, not by the
  regression suite's 5e-3 tolerance.
* **A plan is a function of the discretisation and the configuration alone** --
  never of the run, a restart, or whether this is a solver's first run. That is
  `EvaluationPlan`'s own rule (`EvaluationPlan.hpp`), and it is what lets `==`
  mean "this model is asked for geometry the same way".
* **State a run changes is reset in `initialize()`'s unconditional part** -- the
  `RF_cellwise` rule. `a_second_integration_on_one_solver_matches_a_fresh_one`
  has zero tolerance and must stay green.
* **A physics call at a point the evaluation plan does not list is a bug**, and
  after task 3 the same holds for geometry.
* **New unit-test `.cpp` files go in `MANTA_TEST_SOURCES`** in
  `Tests/UnitTests/CMakeLists.txt` -- it is an explicit list.
* **Run tests from the build tree**: `build/Tests/UnitTests/UnitTests
  --run_test=...` and `build/python/Tests/run-pytest ...`.
* **A new configuration key is declared in `ConfigSchema.cpp`**, so
  `build/MaNTA --list-options` shows it.

## 3. Review Focus

Four things the design implies and no obvious test exercises.

1. **A point set that is listed and never used.** A plan that over-promises is
   as wrong as one that under-promises: MEQ would freeze lines it extracts on
   every `Solve` and pay for them forever. Task 3's test must fail on an
   `EverySolve` set the run never visits, not only on an unannounced call.
2. **The `AtOutput` cadence is the whole win.** If MEQ froze the output points
   as `EverySolve` lines it would add `nOut` extractions to every residual. The
   tag has to survive into what `prepareGeometry` hands over, and a test has to
   read it there rather than in `geometryPlan()`'s return. → Task 2.
3. **The restart file's grid.** It builds its own `nOut` uniform points rather
   than reading the main file's. They agree today by construction; a plan that
   announced one and not the other would refuse the restart's write on a model
   that honours the plan strictly. → Task 1.
4. **A tier-2 run must not move.** `OutputGeometry`'s `FieldModel` default is
   point by point, which is what is there now; the batched `EquilibriumModel`
   default is the call that is there now. Both are "today's behaviour spelled as
   a default", and the `cmp` check is what says so. → Task 4.

---

## 4. The tasks

| task | what | state |
|---|---|---|
| 1 | `GeometryPlan`, `geometryPlan()`, and equality | **built**, `84fcbe1`. No `steady` field: no site's points depend on it |
| 2 | delivery: `prepareGeometry` on both models and the trampoline | **built**, `29d62d0`. The plan crosses to Python by value, not as the `shared_ptr` |
| 3 | `every_geometry_call_is_announced` | **built**, `760f89f`. Found two over-announcements, not the `IDACalcIC` under-announcement step 3 predicted |
| 4 | `OutputGeometry`, and the output and restart paths on it | **built**, `1315b46`. `geometryForOutput` caches per written state, so the last slice and the restart share one call |
| 5 | slot selection: `FieldSlot::output` and `GeometryOutputSlots` | **built**, `bf9cb7e` |
| 6 | a failed output never fails the run; the docs and the `cmp` check | **built**, `5b92ad2`; the review's fixes in `f8f2e86` |

Tasks 1-3 are step 1 of `GEOMETRY-IO-PLAN.md`; tasks 4-6 are what is left of its
step 2. Tasks 1-3 are inert by construction -- they add a call that tells a model
something and change no equation -- so they can merge ahead of a decision on
anything in that plan's §8.

### Task 1: `GeometryPlan`, `geometryPlan()`, and equality

**Files:**
- Create: `GeometryPlan.hpp`
- Modify: `SystemSolver.hpp` (`geometryPlan()` beside `evaluationPlan()`, ~line 1184)
- Modify: `SystemSolver.cpp` (`geometryPlanFor(grid, k)` beside `evaluationPlanFor`, ~line 686)
- Create: `Tests/UnitTests/GeometryPlanTests.cpp`
- Modify: `Tests/UnitTests/CMakeLists.txt` (`MANTA_TEST_SOURCES`)

**Interfaces — produces:**

```cpp
/// When a geometry source is asked for geometry, and where.
enum class GeometryCadence
{
    EverySolve, ///< points the equilibrium is needed at on every Solve: the
                ///< physics nodes, the basis nodes, the faces, the boundary
                ///< faces, and the tier-1 coupling points.
    AtOutput,   ///< the output grid: asked only when a slice or a restart file
                ///< is written, and only with WriteGeometry on.
};

struct GeometrySite
{
    GeometryCadence cadence;
    std::string use;             ///< the solver code that asks, for a refusal's message
    std::vector<Position> points;
    bool operator==(GeometrySite const &) const = default;
};

struct GeometryPlan
{
    Grid grid;
    Index k = 0;
    bool superconvergent = false;
    Index nGeom = 0;

    std::vector<GeometrySite> sites;

    bool operator==(GeometryPlan const &) const = default;
    std::vector<Position> pointsAt(GeometryCadence) const; ///< every point of that cadence, sorted, deduplicated
    bool covers(Position x, GeometryCadence) const;
};
```

and `GeometryPlan SystemSolver::geometryPlan() const`, built from
`evaluationPlanFor(grid, k)`'s point sets plus the boundary faces and the output
grid -- a function of the configuration alone, as `EvaluationPlan` is.

- [ ] **Step 1: Write the failing tests**

In `Tests/UnitTests/GeometryPlanTests.cpp`:

```cpp
BOOST_AUTO_TEST_CASE(a_geometry_plan_does_not_depend_on_the_run)
{
    // One configuration, four plans: a fresh solver, a reused solver's second
    // initialize(), a restart, and a steady solve against a march. All four ==.
}
BOOST_AUTO_TEST_CASE(the_plan_lists_the_points_each_tier_is_asked_at)
{
    // Tiers 0, 1 and 2 x Superconvergent on/off x tau Constant, face and nodal.
    // The EverySolve set must contain the physics nodes, the basis nodes and
    // every face; at tier 1 the coupling points; under Superconvergent the star
    // nodes. Taken from evaluationPlanFor's sites, so it is red if a site is
    // added there and not here.
}
BOOST_AUTO_TEST_CASE(the_output_grid_is_listed_once_for_both_files)
{
    // The restart file builds its own nOut uniform points (NetCDFIO.cpp:458).
    // pointsAt(AtOutput) must contain them, and must contain each exactly once:
    // the two grids are the same points, so the plan lists one set.
}
BOOST_AUTO_TEST_CASE(write_geometry_off_leaves_the_output_points_out)
{
    // WriteGeometry = false: no AtOutput site at all, so a model freezes nothing
    // for an output that will never be asked for.
}
```

- [ ] **Step 2: Run them and watch them fail**

`build/Tests/UnitTests/UnitTests --run_test=geometry_plan_tests`
Expected: compile failure -- `geometryPlan` is not a member.

- [ ] **Step 3: Write `GeometryPlan.hpp`**

Mirror `EvaluationPlan.hpp`'s shape and its header comment's discipline: say in
prose that a plan is a statement of what *can* happen, that it never depends on
the run, and that a model may refuse any point outside it.

- [ ] **Step 4: Build it in `geometryPlanFor(Grid const &, unsigned int) const`**

From `evaluationPlanFor(grid, kPlan)`'s `pointSets()`, which already accounts for
`Superconvergent`, the tau scaling and the tier, plus `grid`'s boundary faces and
`nOut` output points. Deduplicate: the basis nodes and the faces overlap.

- [ ] **Step 5: Run the tests; all four pass**

- [ ] **Step 6: Commit**

```bash
git add GeometryPlan.hpp SystemSolver.hpp SystemSolver.cpp \
        Tests/UnitTests/GeometryPlanTests.cpp Tests/UnitTests/CMakeLists.txt
git commit -m "A geometry plan: every point a source will be asked at, from the configuration alone"
```

---

### Task 2: delivery — `prepareGeometry` on both models and the trampoline

**Files:**
- Modify: `EquilibriumModel.hpp` (beside `resetForRun`), `FieldModel.hpp`
- Modify: `PyEquilibriumModel.hpp` (the trampoline)
- Modify: `Python.cpp` (`manta.GeometryPlan`, `manta.GeometryCadence`, and a
  no-op `prepareGeometry` stub on the class, for the reason #119 gives:
  a trampoline-only hook cannot be discovered)
- Modify: `Solver.cpp` (`initialize()`, beside `deliverEvaluationPlan`, ~line 231)
- Test: `Tests/UnitTests/GeometryPlanTests.cpp`, `python/Tests/test_geometry_plan.py` (new)

**Interfaces — produces:**

```cpp
/// Every point this run will ask for geometry at, before it asks. A model may
/// set up whatever it serves them from -- MEQ freezes its lines here -- and may
/// refuse any point outside the plan. Offered on every run; the model is told
/// only when the plan differs from the last one it was handed.
virtual void prepareGeometry(std::shared_ptr<const GeometryPlan>) {}
```

Python: `prepare_geometry(self, plan)` with `plan.points_at(cadence)` returning
a numpy array. **The cadence must survive into Python**: §3's item 2.

- [ ] **Step 1: Write the failing tests**

```cpp
BOOST_AUTO_TEST_CASE(the_plan_reaches_the_model_before_its_first_solve)
{
    // A recording model logs prepareGeometry and every Solve. The first entry
    // is the plan, and it arrives before setInitialConditions evaluates
    // anything.
}
BOOST_AUTO_TEST_CASE(a_model_is_told_once_per_change)
{
    // Two runs on one solver with the same configuration: one prepareGeometry.
    // A regrid between them: two.
}
BOOST_AUTO_TEST_CASE(delivery_leaves_a_reused_solver_bit_for_bit)
{
    // a_second_integration_on_one_solver_matches_a_fresh_one's fixture with a
    // geometry source attached, zero tolerance.
}
```

```python
def test_a_python_model_receives_the_plan():
    # points_at(EverySolve) is a numpy array of the nodes; points_at(AtOutput)
    # is the output grid; the two are different lengths.

def test_the_cadences_are_separable_in_python():
    # A model that freezes only EverySolve points and refuses the rest still
    # runs with WriteGeometry off, and raises with it on. That is the shape MEQ
    # has today, and it must stay diagnosable.
```

- [ ] **Step 2: Run them and watch them fail**

- [ ] **Step 3: Add the virtual to both models and the trampoline**

`py::get_override` and fall through to the base when absent -- the optional-hook
pattern, not `required()`. `py::gil_scoped_acquire` first.

- [ ] **Step 4: Deliver it in `initialize()`**

In the unconditional part, beside `deliverEvaluationPlan` and before
`initialiseMatrices` and `setInitialConditions`. Hold the last plan handed to
each model as a `shared_ptr` on the solver and compare, the
`deliverEvaluationPlan` pattern; the plan reads no state and the hook writes
none of the solver's, so a reused solver stays bit for bit a fresh one.

- [ ] **Step 5: Bind the plan and the stub in `Python.cpp`**

`manta.GeometryPlan` read-only, `manta.GeometryCadence` as an enum, and
`prepare_geometry` as a no-op stub on `py::class_<EquilibriumModel>`, so
`hasattr` and the stub file find it. **#119's trap:** a bound stub must not
break the fall-through -- `py::get_override` returns nothing when the attribute
resolves to a `cpp_function` -- so pin it with a test that drives a real run with
a model that defines the hook and one that does not.

- [ ] **Step 6: Run the tests; all five pass**

- [ ] **Step 7: Regenerate the stub, and commit**

```bash
cmake --build build --target stubs-update && cmake --build build --target stubs-check
git add EquilibriumModel.hpp FieldModel.hpp PyEquilibriumModel.hpp Python.cpp \
        Solver.cpp python/manta/_manta.pyi Tests/UnitTests/GeometryPlanTests.cpp \
        python/Tests/test_geometry_plan.py
git commit -m "Hand the geometry plan to the model before the first Solve"
```

---

### Task 3: `every_geometry_call_is_announced`

The task that makes the plan mean anything. `EvaluationPlanTests.cpp`'s method.

**Files:**
- Modify: `Tests/UnitTests/GeometryPlanTests.cpp`

- [ ] **Step 1: Write the test**

A recording `FieldModel` and a recording `EquilibriumModel` log every point of
every `Geometry` and `applyResponse` call. Over the matrix -- `Superconvergent`
on and off; tiers 0, 1, 2; tau `Constant`, face and nodal; scalars on and off;
steady and march; `WriteGeometry` on and off -- the run must fail on:

* any point outside `plan.covers(x, cadence)`;
* any `EverySolve` set the run never visits (§3's item 1).

- [ ] **Step 2: Watch it fail with a site deleted**

Delete one site from `geometryPlanFor` and watch it go red, as
`EvaluationPlanTests.cpp` requires of itself. **Record which site, and the
message, in the commit.** A test of this kind that has never been seen red is
not a test.

- [ ] **Step 3: Fix whatever it finds**

Expect it to find something: the design's §9 item 10 says `IDACalcIC` asks for
geometry at points nobody enumerated.

- [ ] **Step 4: Run the whole unit suite**

Run: `ctest --test-dir build -R '^unit$' --output-on-failure`

- [ ] **Step 5: Commit**

```bash
git commit -m "MaNTA never asks for geometry at a point it did not announce"
```

---

### Task 4: `OutputGeometry`, and the output and restart paths on it

**Files:**
- Modify: `EquilibriumModel.hpp`, `FieldModel.hpp`, `PyEquilibriumModel.hpp`, `Python.cpp`
- Modify: `NetCDFIO.cpp` (`initialiseFieldOutput`, `writeFieldTimeslice`)
- Modify: `SystemSolver.hpp`/`.cpp` (`geometryForOutput(Y, t)`, one call both
  writers and the restart file share)
- Test: `Tests/UnitTests/EquilibriumTests.cpp`, `python/Tests/test_geometry_plan.py`

**Interfaces — produces:**

```cpp
/// Geometry for the output file, at the plan's AtOutput points. Distinct from
/// Geometry because it may be expensive and may be asked at points no residual
/// visits: a model that keeps a snapshot (MEQ) serves it without re-solving.
/// The default is Geometry, so a model that does not override it is written
/// exactly as it is now.
virtual void OutputGeometry(MatrixRef out, Equilibrium const &e,
                            std::vector<Position> const &points,
                            std::vector<Index> const &slots);
```

- [ ] **Step 1: Write the failing tests**

```cpp
BOOST_AUTO_TEST_CASE(output_asks_output_geometry_once_a_slice)
{
    // A counting model: exactly one OutputGeometry per slice and one for the
    // restart file, all the points, and no Geometry call from the output path.
}
BOOST_AUTO_TEST_CASE(a_model_without_output_geometry_is_written_as_before)
{
    // The default: a tier-0 fixture's written slots equal what geometryAt gives,
    // to the bit, and a FieldModel's are the point-by-point values.
}
BOOST_AUTO_TEST_CASE(the_restart_file_and_the_slice_share_one_call)
{
    // A run ending at an output time makes one OutputGeometry for the two
    // writes, not two: same (Y, t), same points.
}
```

- [ ] **Step 2: Run them and watch them fail**

- [ ] **Step 3: Add the hook, its defaults, and the trampoline**

- [ ] **Step 4: Put the output and restart paths on `geometryForOutput`**

- [ ] **Step 5: Run the tests, and the `cmp` check against `main`**

§3's item 4: a tier-2 run and a tier-0 run must both be byte identical, since
both defaults are today's call. **If a tier-0 run moves, stop**: the batched
default is not equivalent and the reason has to be understood before anything
else lands.

- [ ] **Step 6: Commit**

```bash
git commit -m "Ask the model for output geometry, at the points it was promised"
```

---

### Task 5: slot selection

**Files:**
- Modify: `FieldModelSpec.hpp` (`FieldSlot::output`), `ConfigSchema.cpp`,
  `SolverConfig.{hpp,cpp}`, `Solver.cpp`, `Python.cpp` (`manta.GeometrySlot`)
- Test: `Tests/UnitTests/EquilibriumTests.cpp`

`FieldSlot` gains `bool output = true` -- the model's own default, as data in its
spec. `GeometryOutputSlots` overrides it: absent, the spec's choice; an array of
names, exactly those; an empty array, none. Presence, not value, is the signal,
as for `t_final`.

- [ ] **Step 1: Write the failing tests**

```cpp
BOOST_AUTO_TEST_CASE(the_output_slots_follow_the_spec_and_the_key)
{
    // Four runs: spec default; an explicit list; []; and an unknown name, which
    // is refused with the nearest slot suggested, as any key is.
}
BOOST_AUTO_TEST_CASE(a_dropped_slot_is_not_asked_for)
{
    // The slots vector handed to OutputGeometry holds only the chosen indices:
    // a model that serves 343 slots is asked for the 18 that are written.
}
```

- [ ] **Step 2: Run them and watch them fail**
- [ ] **Step 3: Add the field, the key and the refusal**
- [ ] **Step 4: Run the tests; both pass**
- [ ] **Step 5: Commit**

```bash
git commit -m "Choose which geometry slots reach the file, in the spec or in the key"
```

---

### Task 6: a failed output never fails the run; the docs and the `cmp` check

**Files:**
- Modify: `NetCDFIO.cpp`, `docs/configuration.rst`, `docs/field_coupling.rst`,
  `docs/dev/field-coupling.md`, `docs/physics_interface.rst`
- Modify: `GEOMETRY-IO-PLAN.md` (status table and §1.1: step 1 built, step 2
  built, and §1's corrections here folded in)
- Test: `Tests/UnitTests/EquilibriumTests.cpp`

- [ ] **Step 1: Write the failing test**

```cpp
BOOST_AUTO_TEST_CASE(a_refused_output_point_writes_fill_values_and_the_run_completes)
{
    // A model whose OutputGeometry throws at the output points: the slice's
    // geometry is the netCDF fill value, a warning names the model, the time and
    // the message, the run completes, and the solution is the one it would have
    // reached with WriteGeometry off, bit for bit.
}
```

- [ ] **Step 2: Run it and watch it fail** (today the throw ends the run)
- [ ] **Step 3: Guard the two writers**

The same bargain `finishRun` makes for the adjoint and `writeBeforeFailing` makes
for the failure paths: the solution is not optional, the output is.

- [ ] **Step 4: Document it**

`GeometryOutputSlots` and the amended `WriteGeometry` in the configuration
reference; the plan, the two cadences and `prepareGeometry` in
`docs/physics_interface.rst` beside "Evaluation plans"; `OutputGeometry` and the
fill-value bargain in `docs/field_coupling.rst`.

- [ ] **Step 5: Build the docs with `-W`, as CI does**

Run: `cmake --build build --target docs`
Expected: no warnings. (CLAUDE.md: a spliced reST label is caught by nothing else.)

- [ ] **Step 6: The byte-identity check**

Build `main` into `build-main`, run both binaries over every
`Tests/RegressionTests/*.conf`, `cmp` the `.nc` and `.restart.nc`. Expected:
identical for every config. Record the command and its result in the PR body.

- [ ] **Step 7: Run all three suites, and commit**

Run: `ctest --test-dir build --output-on-failure`

```bash
git commit -m "Record the geometry plan and the output hooks, and correct the design"
```

---

## 5. What this does not cover

* **Steps 3-8 of `GEOMETRY-IO-PLAN.md`**: a model's own output group, declared
  case outputs, the initial state with geometry, and boundary values with
  geometry. Steps 5 and 6 are what the mirror case needs for its *physics*; this
  is what it needs to write a file at all.
* **Step 7 is superseded.** `BOUNDARY-CONDITIONS-PLAN.md` D7: once general
  boundary rows exist -- they are merged -- a flux row reading geometry gives
  `dPhi/dg` as the geometry column of a general row, so geometry step 7 becomes
  that plan's step 6. Steps 6 and 8 are unchanged. `GEOMETRY-IO-PLAN.md`'s D6
  still does not say so; task 6 is where to fold it in.
* **MEQ's half.** `GEOMETRY-IO-PLAN.md` §6 items 1-5: freezing the session's
  lines from `plan.pointsAt(EverySolve)`, serving `OutputGeometry` from the
  snapshot, marking the per-node slots `output=False`, making `Solve` a function
  of its arguments, and `resetForRun`. Item 4 is the one with teeth: MaNTA has
  stopped moving MEQ's warm start, but MEQ's session still moves.
* **Whether a model uses the plan correctly.** Task 3 enforces MaNTA's half --
  that it asks only where it said it would. That a model serves what it froze is
  its own suite's.
* **The open questions.** `GEOMETRY-IO-PLAN.md` §8. Q1 is settled here by
  building what D2 recommends: geometry on the output grid, which is where it is
  written today, with the solver's nodes not offered. Q2 is MEQ's and the plan
  carries the cadence either way. Q3, Q5 and Q8 belong to steps 5 and 6 and are
  not reached. **Say so when Q1 is confirmed, or task 4 changes shape.**

---

## 6. As built: what the review changed

A fresh reviewer over `110af91..5b92ad2` returned "ready to merge: with fixes" --
three Important findings, all real, two of them worse than reported. `f8f2e86`.

1. **`printOnNodes` asked at the basis nodes and the plan did not say so.** In a
   `PHYSICS_DEBUG` build the `.dydt.dat` and `.res.dat` writers evaluate geometry
   at `tmp_y.getPoints()` unconditionally. The condition is now
   `superconvergent && (nScalars > 0 || (physics_debug && writeDebugDatFiles))`,
   proved red and green in a `MANTA_PHYSICS_DEBUG` build. §3's item 1 was right
   that the tight direction matters; it was the *complete* direction that caught
   this one.
2. **The output cache was keyed on the cell blocks.** That is the right key for
   an equilibrium and excludes the whole of what a field model's geometry depends
   on, since `psi` lives past `lambda` and the scalars. Keyed on `getDoF()` now.
   Called latent by the review; the test says it was live for tier 2.
3. **`adaptEquilibrium` did not clear `outputGeometryCache`**, falsifying the
   invariant its own comment states about every state-keyed holder.

Re-graded up from Minor and also fixed: a tier-1 run through the enforcement test
(green first time), `nOut` given `ConfigSchema`'s default now that
`geometryPlan()` is public and reads it, and the fill-value bargain documented as
covering the model's slots and not a case's own diagnostics.

Left alone, recorded as `GEOMETRY-IO-PLAN.md` §9 item 0: `printOnNodes` solves an
equilibrium at the *residual vector* and leaves it in `equilibriumCache`.
Debug-only, older than this work, and fixing it means deciding what geometry a
residual print should show.

**Evidence:** `ctest` all three suites, 1324 s, exit 0; `cmp` against `main` over
every `Tests/RegressionTests/*.conf` -- 34 `.nc` and `.restart.nc` files, all
identical, run three times across the branch; `docs` with `-W`, no warnings;
`stubs-check` up to date.

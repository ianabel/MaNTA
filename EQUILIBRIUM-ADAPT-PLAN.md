# MEQ adapts its mesh inside a coupled run — MaNTA's half of AS-4

> **For agentic workers:** REQUIRED SUB-SKILL: use `superpowers:subagent-driven-development`
> or `superpowers:executing-plans` to implement this plan task by task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

A plan, not a description of the code: nothing here is built. Written 2026-12-20
against `main` at 186bbff, from reading the code only. No build, test or run was
made for it, so **nothing below is measured**. Every "costs N calls" is
arithmetic from the code.

**Goal:** let an `EquilibriumModel` move its own mesh at a safe point in a
coupled run, and write its own restart data beside MaNTA's, so that MEQ's
`feature/adaptive-session` half has something to call.

**Architecture:** two optional virtuals on `EquilibriumModel`, trampolined to
Python; one `SystemSolver::adaptEquilibrium` that calls `Adapt` and then fixes
up everything built on the old equilibrium; two call sites (an accepted step at
an output time, and the start of a resumed steady slice); and one `WriteRestart`
call beside `WriteRestartFile`. Inert unless `AdaptEquilibrium = true`.

**Spec:** `~/projects/manta/mirror-physics/notes/2026-12-16-handoff/MANTA-ADAPTIVE-SESSION-REQUESTS-FROM-MEQ.md`
(MEQ's request) and `MANTA-ADAPTIVE-SESSION-REPLY-FROM-MANTA.md` (the reply that
settled the interface; both points in it were accepted by MEQ on 2026-12-15).
MEQ's half is on its `main` since `ffe772b7`: `meq.manta`'s model defines
`Adapt(self, equilibrium, states, points, weights, t)` and
`WriteRestart(self, equilibrium, path)`, and both are dead code until this
lands.

## Status

| task | what | state |
|---|---|---|
| 1 | the two virtuals and their defaults, trampolined | design |
| 2 | `AdaptEquilibrium`, and `adaptEquilibrium()`'s cache fix-up | design |
| 3 | the time-march safe point: `IDAReInit`, and counters that survive it | design |
| 4 | the steady-slice safe point: a forced Jacobian rebuild | design |
| 5 | `WriteRestart` beside every restart file | design |
| 6 | the log line, the run summary, docs, and the byte-identity check | design |

## Global Constraints

* **Only `PhysicsCases/` may be physics; the core is generic.** Nothing here
  names MEQ.
* **Inert when unused.** With `AdaptEquilibrium` absent or false, no new call is
  made and no byte of any existing run changes. Checked by `cmp` over every
  `Tests/RegressionTests/*.conf` (`.nc` and `.restart.nc`) against `main`, as
  CLAUDE.md requires, not by the regression suite's 5e-3 tolerance.
* **State a run changes is reset in `initialize()`'s unconditional part** — the
  `RF_cellwise` rule. `equilibriumAdapts` and the reinit counters are such state.
  `a_second_integration_on_one_solver_matches_a_fresh_one` has zero tolerance and
  must stay green.
* **New unit-test `.cpp` files go in `MANTA_TEST_SOURCES`** in
  `Tests/UnitTests/CMakeLists.txt` — it is an explicit list.
* **Run tests from the build tree**: `build/Tests/UnitTests/UnitTests
  --run_test=...` and `build/python/Tests/run-pytest ...`.
* **A new configuration key is declared in `ConfigSchema.cpp`**, so
  `build/MaNTA --list-options` shows it.

## Review Focus

Five things the spec implies and no obvious test exercises. Each has a test
assigned to the task that owns the code.

1. **A model that adapts at an unchanged `Y`.** The cache key holds no
   generation, so a kept entry would serve the old equilibrium at a state whose
   bytes did not move. This is the hazard MEQ named, and the one test that
   matters most. → Task 2.
2. **`AdaptEquilibrium = true` with no equilibrium model**, or beside a
   `FieldModel`. Refused at the earliest point that knows, not ignored. → Task 2.
3. **`Adapt` throwing.** MEQ's `coupling.adapt` raises `ValueError` when its
   session has no `[adaptivity]`. A throw at an output time must end the run with
   *its own* message, and must not leave a half-updated cache. → Task 2.
4. **Counters across a mid-run `IDAReInit`.** The existing site at `t0` *assigns*
   `idaResidualEvalsBeforeReinit`; a second reinit that assigns loses the first
   segment, and `IDAGetNumSteps` has no accumulator at all, so the run summary
   silently under-reports. → Task 3.
5. **A restart written when the model has never solved.** `WriteRestart` must be
   handed the equilibrium at the restart state, which at an output time comes
   from `outputEquilibriumCache`; a run that wrote no output at all has neither
   cache filled. → Task 5.

---

## 1. Why a key, and why these two safe points

MEQ's request says a MaNTA that calls neither method runs as it does now, and
with the defaults below that is true for any model. It is **not** true for MEQ
itself: `meq.manta`'s `adapt()` raises `ValueError` when its session has no
`[adaptivity]` table, so a MaNTA that called `Adapt` unconditionally would break
every non-adaptive MEQ run. Hence `AdaptEquilibrium`, default false.

The safe points are MEQ's: an accepted step at an output time, and between the
stages of a steady solve. Both are outside a residual, outside a Jacobian build,
outside `IDACalcIC` and outside KINSOL, and neither can fall between a residual
and the Jacobian that linearises it.

The fix-up after an adapt is the reply's, and it is three things, not one:

* `equilibriumCache` is **replaced** with `(Y, t, the new equilibrium)`, not
  dropped. Dropped, the next lookup at the same `Y` would solve again from a
  null warm start — the opposite of what an adapt is for.
* `outputEquilibriumCache` is dropped. At an output-time adapt it is the cache
  holding the old generation at this very `Y`.
* `reducedBlocks` is dropped. It holds a `shared_ptr` to the old equilibrium
  (`SystemSolver.cpp:3386`, `b.eq = equilibriumCache.eq`).

---

## 2. The tasks

### Task 1: the two virtuals, their defaults, and the trampolines

**Files:**
- Modify: `EquilibriumModel.hpp` (after `resetForRun`, ~line 200)
- Modify: `PyEquilibriumModel.hpp` (beside `resetForRun`, ~line 130)
- Create: `Tests/UnitTests/EquilibriumAdaptTests.cpp`
- Modify: `Tests/UnitTests/CMakeLists.txt` (`MANTA_TEST_SOURCES`)
- Test: `python/Tests/test_equilibrium_adapt.py` (new)

**Interfaces — produces:**

```cpp
/// The model's chance to move its own mesh, at a safe point: never from a
/// residual, a Jacobian build, IDACalcIC or KINSOL. `e` is the equilibrium at
/// (states, points, weights, t); the arguments are Solve's.
///
/// Null means unchanged -- the model kept the mesh it had, or its adapt failed
/// and left the session as it was. A non-null return is a new equilibrium at
/// the same inputs, on a new mesh: every equilibrium, Jacobian and response of
/// the older generation is then stale, and the solver drops them.
///
/// Null rather than "returns its argument" because Solve returns a
/// unique_ptr and the cache holds a shared_ptr<Equilibrium const>: a C++ model
/// cannot hand back the argument it was lent. The Python trampoline maps
/// `result is equilibrium` to null, so a Python model keeps MEQ's contract.
virtual std::unique_ptr<Equilibrium> Adapt(Equilibrium const & /*e*/,
                                           GlobalState const & /*states*/,
                                           std::vector<Position> const & /*points*/,
                                           Vector const & /*weights*/, Time /*t*/)
{
    return nullptr;
}

/// The model's own restart data for `e`, at `path`: written beside each of
/// MaNTA's restart files, so a restart can resume the model's state as well as
/// the transport's. The default writes nothing.
virtual void WriteRestart(Equilibrium const & /*e*/, std::string const & /*path*/) {}
```

Python: `Adapt(self, equilibrium, states, points, weights, t)` returning the
equilibrium it was handed (or a new object), and `WriteRestart(self, equilibrium, path)`.
Neither is bound on `py::class_<EquilibriumModel, ...>` in `Python.cpp` — the
pattern `Solve`, `Geometry` and `applyResponse` already follow, since the
trampoline is the only caller.

- [ ] **Step 1: Write the failing tests**

In `Tests/UnitTests/EquilibriumAdaptTests.cpp`, against a minimal
`EquilibriumModel` subclass that defines only `Solve` and `Geometry`:

```cpp
BOOST_AUTO_TEST_CASE(the_default_adapt_keeps_the_mesh)
{
    // model.Adapt(e, states, points, weights, 0.0) returns nullptr.
}
BOOST_AUTO_TEST_CASE(the_default_write_restart_writes_nothing)
{
    // model.WriteRestart(e, dir / "nothing.nc"); the path must not exist after.
    // The temporary directory is under PROJECT_BINARY_DIR, never the checkout.
}
```

In `python/Tests/test_equilibrium_adapt.py`:

```python
def test_a_python_model_without_adapt_keeps_its_mesh():
    # A manta.EquilibriumModel subclass defining only Solve and Geometry runs a
    # short march with AdaptEquilibrium on and completes.

def test_adapt_returning_the_same_object_is_unchanged():
    # A model whose Adapt returns its argument: the run makes no extra Solve
    # (runner's equilibrium-solve count equal to the same run with
    # AdaptEquilibrium off).
```

- [ ] **Step 2: Run them and watch them fail**

`build/Tests/UnitTests/UnitTests --run_test=equilibrium_adapt_tests`
Expected: compile failure — `Adapt` and `WriteRestart` are not members.

- [ ] **Step 3: Add the two virtuals with the bodies above to `EquilibriumModel.hpp`**

- [ ] **Step 4: Add the two trampolines to `PyEquilibriumModel.hpp`**

`py::get_override` and fall through to the base when absent — the optional-hook
pattern `responseStep` uses, not `required()`, which throws. `Adapt` compares the
returned handle with `held(e)` by identity (`result.is(held(e))`) and returns
null on a match, otherwise `std::make_unique<PyEquilibrium>(result)`. Both take
`py::gil_scoped_acquire` first.

- [ ] **Step 5: Run the tests; both pass**

`build/Tests/UnitTests/UnitTests --run_test=equilibrium_adapt_tests` and
`build/python/Tests/run-pytest python/Tests/test_equilibrium_adapt.py`

- [ ] **Step 6: Commit**

```bash
git add EquilibriumModel.hpp PyEquilibriumModel.hpp \
        Tests/UnitTests/EquilibriumAdaptTests.cpp Tests/UnitTests/CMakeLists.txt \
        python/Tests/test_equilibrium_adapt.py
git commit -m "EquilibriumModel: optional Adapt and WriteRestart hooks"
```

---

### Task 2: `AdaptEquilibrium`, and the cache fix-up

**Files:**
- Modify: `SystemSolver.hpp` (declaration beside `outputEquilibriumAt`, ~line 3101; `equilibriumAdapts` beside `outputEquilibriumSolves`)
- Modify: `SystemSolver.cpp` (definition after `outputEquilibriumAt`, ~line 385; reset in `initialize()`)
- Modify: `ConfigSchema.cpp`, `SolverConfig.cpp`, `SolverConfig.hpp`
- Test: `Tests/UnitTests/EquilibriumAdaptTests.cpp`

**Interfaces — consumes:** Task 1's `EquilibriumModel::Adapt`.
**Interfaces — produces:**

```cpp
/// MEQ's AS-4. At a safe point only -- an accepted step at an output time, or
/// the start of a resumed steady slice. Returns true if the equilibrium moved,
/// in which case the caller must also discard whatever IDA or the Newton loop
/// built on the old one (Solver.cpp, SteadyState.cpp).
bool adaptEquilibrium(DGSoln const &Y, Time t);

long getEquilibriumAdapts() const { return equilibriumAdapts; }
```

and the key `AdaptEquilibrium` (bool, default false) in `[configuration]`.

- [ ] **Step 1: Write the failing tests**

```cpp
BOOST_AUTO_TEST_CASE(an_adapt_replaces_the_cache_at_an_unchanged_state)
{
    // A model whose Solve returns an equilibrium tagged with a generation, whose
    // Geometry writes that generation into every slot, and whose Adapt returns a
    // new equilibrium of generation+1 at the SAME state.
    // Fill the cache with equilibriumAt(Y, t); adaptEquilibrium(Y, t) -> true;
    // then geometryAt(Y, points, t) must read generation 1, with no further Solve
    // (the model's solve counter unchanged). Red before the fix-up: the byte-equal
    // key serves generation 0.
}
BOOST_AUTO_TEST_CASE(an_adapt_drops_the_output_cache_and_the_reduced_blocks)
{
    // outputEquilibriumAt(Y, t) first, then adaptEquilibrium: the output cache is
    // empty, and reducedBlocks.eq is null.
}
BOOST_AUTO_TEST_CASE(an_adapt_that_keeps_the_mesh_changes_nothing)
{
    // Adapt returning null: false, caches untouched, no Solve.
}
BOOST_AUTO_TEST_CASE(a_throwing_adapt_reports_its_own_error_and_keeps_the_cache)
{
    // Adapt throws std::runtime_error("mesh is not adaptive"); adaptEquilibrium
    // propagates it unchanged, and equilibriumAt(Y, t) afterwards still serves
    // the pre-adapt equilibrium with no new Solve.
}
BOOST_AUTO_TEST_CASE(adapt_equilibrium_without_an_equilibrium_model_is_refused)
{
    // AdaptEquilibrium = true on a run with no equilibrium model, and on one with
    // a FieldModel, each throws std::invalid_argument naming the key.
}
BOOST_AUTO_TEST_CASE(the_adapt_count_is_reset_for_a_reused_solver)
{
    // Two integrations on one solver: getEquilibriumAdapts() after the second
    // equals its value after the first.
}
```

- [ ] **Step 2: Run them and watch them fail**

Run: `build/Tests/UnitTests/UnitTests --run_test=equilibrium_adapt_tests --log_level=all`
Expected: FAIL — `adaptEquilibrium` is not a member.

- [ ] **Step 3: Implement `bool SystemSolver::adaptEquilibrium(DGSoln const &Y, Time t)`**

Returns false at once when `!equilibriumModel || !adaptEquilibriumKey`. Otherwise
takes the equilibrium for `(Y, t)` through `outputEquilibriumAt(Y, t)` (the
output-time state is the one the safe point holds), calls `Adapt` with
`geometryInputAt(Y)`, `Y.getPoints()`,
`integrator.integrationWeights(Y.getBasis(), grid)` and `t` — the same four
`equilibriumAt` hands `Solve` — and on a null return gives false with nothing
touched. On a non-null return, in this order: build the new
`EquilibriumCache{bytes of Y, t, std::move(next)}` into a local, assign it to
`equilibriumCache`, then `outputEquilibriumCache = {}` and `reducedBlocks = {}`,
`++equilibriumAdapts`, return true. The local first so a throw out of `Adapt`
leaves every cache as it was.

- [ ] **Step 4: Declare the key and its refusals**

`AdaptEquilibrium` in `ConfigSchema.cpp` with its one-line description, carried
on `SolverConfig`, read in `initialize()`. The refusal (no equilibrium model, or
a field model instead) goes beside the other geometry-source refusals in
`Solver.cpp:109-120`, which is the earliest point that knows both. Reset
`equilibriumAdapts = 0` in `initialize()`'s unconditional part, beside
`equilibriumCache = {}`.

- [ ] **Step 5: Run the tests; all six pass**

- [ ] **Step 6: Commit**

```bash
git add SystemSolver.hpp SystemSolver.cpp Solver.cpp ConfigSchema.cpp \
        SolverConfig.cpp SolverConfig.hpp Tests/UnitTests/EquilibriumAdaptTests.cpp
git commit -m "AdaptEquilibrium: adapt at a safe point, and drop what the old equilibrium built"
```

---

### Task 3: the time-march safe point

**Files:**
- Modify: `Solver.cpp` (the march loop, after `WriteTimeslice(tret, tret)`, ~line 1279; the counters at ~line 1300; `initialize()`'s reset at ~line 654)
- Modify: `SystemSolver.hpp` (`idaStepsBeforeReinit`, beside the two at line 3355)
- Test: `Tests/UnitTests/EquilibriumAdaptTests.cpp`

**Interfaces — consumes:** Task 2's `adaptEquilibrium(Y, t)`.

- [ ] **Step 1: Write the failing tests**

```cpp
BOOST_AUTO_TEST_CASE(a_march_adapts_only_at_output_times)
{
    // A recording model logs the call site of every Solve, Geometry and Adapt.
    // Over a march of four output steps: exactly four Adapt calls, each with a t
    // equal to an output time, and none between a residual and the Jacobian that
    // followed it.
}
BOOST_AUTO_TEST_CASE(an_adapt_reinitialises_ida_and_keeps_the_counters)
{
    // A model that adapts at every output time. The reported total steps,
    // residual evaluations and Jacobian setups must each be at least the
    // same run's with AdaptEquilibrium off -- red if the mid-run reinit
    // assigns the counters instead of accumulating them, since the totals
    // then fall to the last segment's alone.
}
BOOST_AUTO_TEST_CASE(an_adapt_is_followed_by_a_jacobian_setup)
{
    // IDAGetNumLinSolvSetups is non-zero over the step after an adapt:
    // IDAReInit sets nst = 0 and IDA calls its linear setup on the next step.
}
```

- [ ] **Step 2: Run them and watch them fail**

- [ ] **Step 3: Add `idaStepsBeforeReinit` and make all three counters accumulate**

The existing site (`Solver.cpp:808`) assigns, which is right exactly once from
zero; a second reinit must add. Change both to `+=` through a local, add
`idaStepsBeforeReinit` the same way, and add it to the `nsteps` reported at
line ~1296. Reset all three in `initialize()`.

- [ ] **Step 4: Add the safe point to the march loop**

After `WriteTimeslice(tret, tret)` and before the `TerminateOnSteadyState` test:
if `adaptEquilibrium(y, tret)`, accumulate the three counters from IDA, then
`consistentAlgebraicDerivatives(Y, dYdt, tret)` and `IDAReInit(IDA_mem, tret, Y, dYdt)`,
checked with `ErrorChecker::check_retval` as the `t0` site is.

- [ ] **Step 5: Run the tests; all three pass, and the whole unit suite is green**

Run: `ctest --test-dir build -R '^unit$' --output-on-failure`

- [ ] **Step 6: Commit**

```bash
git add Solver.cpp SystemSolver.hpp Tests/UnitTests/EquilibriumAdaptTests.cpp
git commit -m "Adapt the equilibrium at an output time, and reinitialise IDA for it"
```

---

### Task 4: the steady-slice safe point

**Files:**
- Modify: `SteadyState.cpp` (`solveSteadyState(bool resume)`, ~line 922)
- Test: `Tests/UnitTests/EquilibriumAdaptTests.cpp`

**Interfaces — consumes:** Task 2's `adaptEquilibrium(Y, t)`.

- [ ] **Step 1: Write the failing tests**

```cpp
BOOST_AUTO_TEST_CASE(a_sliced_steady_solve_adapts_between_slices)
{
    // continueSteadyState() on an adapting model: one Adapt per resumed slice,
    // none inside one, and the solve still converges.
}
BOOST_AUTO_TEST_CASE(an_adapt_between_slices_rebuilds_the_jacobian)
{
    // NewtonJacobianReuse = 5, a counting model. The first Newton step of the
    // slice after an adapt must build a Jacobian. Red without the forced
    // rebuild: the kept factorisation is the old generation's.
}
BOOST_AUTO_TEST_CASE(a_sliced_solve_without_adapts_still_resumes_bit_for_bit)
{
    // AdaptEquilibrium off: the existing sliced-resume guarantee, unchanged,
    // at zero tolerance.
}
```

- [ ] **Step 2: Run them and watch them fail**

- [ ] **Step 3: Adapt at the top of a resumed slice**

In `solveSteadyState(resume)`, when `resume` is true and before any Newton work,
call `adaptEquilibrium` at the current `Y` and `t0`. On true, force the next
`nlsLSolve` to rebuild by setting `nlsSolvesSinceBuild = newtonJacReuse`
(`SteadyState.cpp:259` then takes the `>=` branch), rather than inventing a
second flag. Under the `Residual` (KINSOL) test the same point is before
`KINSol` is next called.

- [ ] **Step 4: Run the tests; all three pass**

- [ ] **Step 5: Commit**

```bash
git add SteadyState.cpp Tests/UnitTests/EquilibriumAdaptTests.cpp
git commit -m "Adapt between steady-state slices, and rebuild the Jacobian after one"
```

---

### Task 5: `WriteRestart` beside every restart file

**Files:**
- Modify: `Solver.cpp` (~line 1444, beside `WriteRestartFile` — the only site;
  `SteadyState.cpp` writes no restart of its own, it only zeroes `dYdt` for this one)
- Test: `Tests/UnitTests/EquilibriumAdaptTests.cpp`, `python/Tests/test_equilibrium_adapt.py`

**Interfaces — consumes:** Task 1's `EquilibriumModel::WriteRestart`.

The path is `<base>.restart.<model name>.nc`, with `<base>` the same stem
`WriteRestartFile` uses and `<model name>` the model's `EquilibriumSpec::name`
**lowercased**. For MEQ that is `<base>.restart.meq.nc`, which is the name the
2026-12-15 reply proposed and the one MEQ's driver sets `[MEQEquilibrium]
RestartFile` to. Lowercased because the name is a file name, not a netCDF group
name: a spec name is UpperCamelCase by MaNTA's own rule, and a run would
otherwise write `GF1.conf.restart.MEQ.nc` beside `GF1.conf.restart.nc`. The
lowercasing is ASCII and locale-independent.

- [ ] **Step 1: Write the failing tests**

```cpp
BOOST_AUTO_TEST_CASE(a_restart_write_calls_the_model_once_at_the_restart_state)
{
    // A recording model named "MEQ": exactly one WriteRestart per run, its path
    // ending ".restart.meq.nc" -- lowercased, and red against the un-lowercased
    // name -- and the equilibrium it is handed the one the cache holds for the
    // restart state (compare generations).
}
BOOST_AUTO_TEST_CASE(a_run_that_writes_no_output_calls_no_write_restart)
{
    // WriteOutput = false: no restart file, so no WriteRestart.
}
BOOST_AUTO_TEST_CASE(a_model_that_never_solved_is_not_asked_for_a_restart)
{
    // A run whose integrate() threw before any Solve: WriteRestart is not
    // called with a null equilibrium.
}
```

- [ ] **Step 2: Run them and watch them fail**

- [ ] **Step 3: Call `WriteRestart` beside `WriteRestartFile`**

Immediately after `WriteRestartFile(baseName + ".restart.nc", Y, dYdt, nOut)`,
when an equilibrium model is attached and a cache holds an equilibrium: take the
equilibrium at the restart state through `outputEquilibriumAt(y, tret)` — which
serves `equilibriumCache` or `outputEquilibriumCache` when either is at that
state, and solves only when neither is — and hand it to `WriteRestart` with the
path above.

- [ ] **Step 4: Run the tests; all three pass**

- [ ] **Step 5: Commit**

```bash
git add Solver.cpp Tests/UnitTests/EquilibriumAdaptTests.cpp \
        python/Tests/test_equilibrium_adapt.py
git commit -m "Write a model's own restart data beside MaNTA's restart file"
```

---

### Task 6: the record, the docs, and the byte-identity check

**Files:**
- Modify: `Solver.cpp` (the run summary, ~line 1310)
- Modify: `docs/dev/field-coupling.md`, `docs/running.rst`, `docs/field_coupling.rst`
- Modify: `python/manta/_manta.pyi` via `cmake --build build --target stubs-update`
- Modify: `TODO` (strike AS-4; record that netCDF output of the adapts waits on the output rework)

MEQ's item 3 asks for each adapt in MaNTA's output. The 2026-12-15 reply already
told MEQ that netCDF output waits on the output rework, and that until then
`model.coupling.adapts` is the record. So: a log line and a summary count here,
not a netCDF group.

- [ ] **Step 1: Log each adapt and count them**

`logmsg<LOG_LEVEL::INFO>` at each adapt that moved, naming the model, `t` and the
adapt's ordinal; and one line in the run summary beside the equilibrium-solve
counts: `equilibrium adapts : N`.

- [ ] **Step 2: Document it**

`AdaptEquilibrium` in the configuration reference; the two hooks, the two safe
points and the "never from a residual, a Jacobian build, `IDACalcIC` or KINSOL"
rule in `docs/dev/field-coupling.md`; the restart file's name beside it.

- [ ] **Step 3: Build the docs with `-W`, as CI does**

Run: `cmake --build build --target docs`
Expected: no warnings. (CLAUDE.md: a conflict-spliced reST label is caught by
nothing else.)

- [ ] **Step 4: Regenerate and check the stub**

Run: `cmake --build build --target stubs-update && cmake --build build --target stubs-check`

- [ ] **Step 5: The byte-identity check**

Build `main` into `build-main`, run both binaries over every
`Tests/RegressionTests/*.conf`, and `cmp` the `.nc` and `.restart.nc` byte for
byte. Expected: identical for every config, since none attaches an equilibrium
model and `AdaptEquilibrium` defaults false. Record the command and its result in
the PR body.

- [ ] **Step 6: Run all three suites**

Run: `ctest --test-dir build --output-on-failure`

- [ ] **Step 7: Commit**

```bash
git add Solver.cpp docs TODO python/manta/_manta.pyi
git commit -m "Record and document the equilibrium adapts"
```

---

## 3. What this does not cover

* **Whether MEQ's adapt is any good.** The acceptance — a GF1 transient at
  `[accuracy] Target` 1e-4 reaching the same steady state as a run on its final
  mesh held fixed, within Target — is MEQ's, and needs a coupled run.
* **The adapts in the netCDF file.** Waiting on the output rework
  (`GEOMETRY-IO-PLAN.md`, steps 3 and 4), as the reply told MEQ.
* **A `FieldModel` that adapts.** Tier 2 has no equivalent, and nothing asks for
  one.
* **Rebuilding a model whose buffers are sized by the geometry.** gffp's
  `KineticResponse` fixes its node counts at construction and throws on a
  mismatch. That is gffp's and mirror-physics' to handle; MaNTA only has to make
  the adapt visible, which the log line does.
* **An adapt inside `IDACalcIC`.** Refused by construction: there is no call
  site there, and `every_geometry_call_is_announced`-style coverage of the
  *absence* waits on `GEOMETRY-IO-PLAN.md` step 1.

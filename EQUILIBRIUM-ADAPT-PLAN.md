# MEQ adapts its mesh inside a coupled run — MaNTA's half of AS-4

> `GEOMETRY-IO-PLAN.md`, which this file cross-references, was deleted once
> every step of it was built: the code and `docs/` carry what survived. Git still
> has it — `git show ba3a306:GEOMETRY-IO-PLAN.md`.

**Built and merged.** Tasks 1-6 are on `main` in PR #117 (merged 2026-12-21),
with PR #119 the day after for two things MEQ hit in its first day on the hooks.

This file is kept as the design record, with the tasks as they were written. It
is therefore *not* a description of the code: four of the six were built
differently from the design below, and the other two picked up corrections in
review. **§4 is the authority wherever this file and the code disagree.** Read
§4 first.

Written 2026-12-20 against `main` at 186bbff, from reading the code only, so
everything below §4 was a prediction; §4 says which ones held and what the build
measured.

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
`WriteRestart(self, equilibrium, path)`. Both were dead code until #117; the
second stays dead until `meq.manta` sets `writes_restart = True` on its spec
(§4.3).

## Status

| task | what | state |
|---|---|---|
| 1 | the two virtuals and their defaults, trampolined | **built** (#117); also bound on the class, so they can be discovered (#119, §4.4) |
| 2 | `AdaptEquilibrium`, and `adaptEquilibrium()`'s cache fix-up | **built** (#117); the fix-up is eight holders, not three (§4.1) |
| 3 | the time-march safe point: `IDAReInit`, and counters that survive it | **built** (#117); the counters took two goes (§4.5) |
| 4 | the steady-slice safe point: a forced Jacobian rebuild | **built** (#117) **without the forcing** -- it was unnecessary (§4.2) |
| 5 | `WriteRestart` beside every restart file | **built** (#117), gated on a declared `writesRestart` the design did not have (§4.3) |
| 6 | the log line, the run summary, docs, and the byte-identity check | **built** (#117); the summary line comes from `finishRun()` (§4.5) |

What is left is not in this plan. `TODO`, under "MEQ adapts its mesh inside a
coupled run (AS-4)", is the live list; §4.7 says what the build added to it.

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
assigned to the task that owns the code. All five got one, and number 4 was a
real bug rather than a precaution (§4.5).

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

**Amended by §4.1: three was wrong.** The branch review found four more holders
of the superseded equilibrium, one of them on the adjoint side, where a stale
block is a wrong gradient rather than a slow Newton. A later branch (#136) added
an eighth, and the count is not the point: the point is that nothing enumerates
these, so every cache keyed on the state's bytes is one somebody has to remember.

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

**Superseded by §4.4.** Both are bound, as no-op stubs matching the C++
defaults, because unbound they could not be discovered: `hasattr`, `dir()` and
the stub file all missed them, and MEQ asked within a day.

- [x] **Step 1: Write the failing tests**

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

- [x] **Step 2: Run them and watch them fail**

`build/Tests/UnitTests/UnitTests --run_test=equilibrium_adapt_tests`
Expected: compile failure — `Adapt` and `WriteRestart` are not members.

- [x] **Step 3: Add the two virtuals with the bodies above to `EquilibriumModel.hpp`**

- [x] **Step 4: Add the two trampolines to `PyEquilibriumModel.hpp`**

`py::get_override` and fall through to the base when absent — the optional-hook
pattern `responseStep` uses, not `required()`, which throws. `Adapt` compares the
returned handle with `held(e)` by identity (`result.is(held(e))`) and returns
null on a match, otherwise `std::make_unique<PyEquilibrium>(result)`. Both take
`py::gil_scoped_acquire` first.

- [x] **Step 5: Run the tests; both pass**

`build/Tests/UnitTests/UnitTests --run_test=equilibrium_adapt_tests` and
`build/python/Tests/run-pytest python/Tests/test_equilibrium_adapt.py`

- [x] **Step 6: Commit**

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

- [x] **Step 1: Write the failing tests**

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

- [x] **Step 2: Run them and watch them fail**

Run: `build/Tests/UnitTests/UnitTests --run_test=equilibrium_adapt_tests --log_level=all`
Expected: FAIL — `adaptEquilibrium` is not a member.

- [x] **Step 3: Implement `bool SystemSolver::adaptEquilibrium(DGSoln const &Y, Time t)`**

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

- [x] **Step 4: Declare the key and its refusals**

`AdaptEquilibrium` in `ConfigSchema.cpp` with its one-line description, carried
on `SolverConfig`, read in `initialize()`. The refusal (no equilibrium model, or
a field model instead) goes beside the other geometry-source refusals in
`Solver.cpp:109-120`, which is the earliest point that knows both. Reset
`equilibriumAdapts = 0` in `initialize()`'s unconditional part, beside
`equilibriumCache = {}`.

- [x] **Step 5: Run the tests; all six pass**

- [x] **Step 6: Commit**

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

- [x] **Step 1: Write the failing tests**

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

- [x] **Step 2: Run them and watch them fail**

- [x] **Step 3: Add `idaStepsBeforeReinit` and make all three counters accumulate**

The existing site (`Solver.cpp:808`) assigns, which is right exactly once from
zero; a second reinit must add. Change both to `+=` through a local, add
`idaStepsBeforeReinit` the same way, and add it to the `nsteps` reported at
line ~1296. Reset all three in `initialize()`.

- [x] **Step 4: Add the safe point to the march loop**

After `WriteTimeslice(tret, tret)` and before the `TerminateOnSteadyState` test:
if `adaptEquilibrium(y, tret)`, accumulate the three counters from IDA, then
`consistentAlgebraicDerivatives(Y, dYdt, tret)` and `IDAReInit(IDA_mem, tret, Y, dYdt)`,
checked with `ErrorChecker::check_retval` as the `t0` site is.

- [x] **Step 5: Run the tests; all three pass, and the whole unit suite is green**

Run: `ctest --test-dir build -R '^unit$' --output-on-failure`

- [x] **Step 6: Commit**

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

- [x] **Step 1: Write the failing tests**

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

- [x] **Step 2: Run them and watch them fail**

- [x] **Step 3: Adapt at the top of a resumed slice**

In `solveSteadyState(resume)`, when `resume` is true and before any Newton work,
call `adaptEquilibrium` at the current `Y` and `t0`. On true, force the next
`nlsLSolve` to rebuild by setting `nlsSolvesSinceBuild = newtonJacReuse`
(`SteadyState.cpp:259` then takes the `>=` branch), rather than inventing a
second flag. Under the `Residual` (KINSOL) test the same point is before
`KINSol` is next called.

**Amended by §4.2: the forcing was not built, because nothing needs forcing.**
The call on `resume` is, and it sits above the dispatch so all three steady
paths get it. The second sentence above is wrong about SUNDIALS, and so was
MaNTA's 2026-12-15 reply to MEQ.

- [x] **Step 4: Run the tests; all three pass**

- [x] **Step 5: Commit**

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

**Amended by §4.3:** the call is gated on `EquilibriumSpec::writesRestart`
(`writes_restart` in Python), which this design did not have and which turned
out to be necessary rather than tidy -- without it, every tier-0 run paid an
extra equilibrium solve for a restart the default `WriteRestart` discarded.

The path is `<base>.restart.<model name>.nc`, with `<base>` the same stem
`WriteRestartFile` uses and `<model name>` the model's `EquilibriumSpec::name`
**lowercased**. For MEQ that is `<base>.restart.meq.nc`, which is the name the
2026-12-15 reply proposed and the one MEQ's driver sets `[MEQEquilibrium]
RestartFile` to. Lowercased because the name is a file name, not a netCDF group
name: a spec name is UpperCamelCase by MaNTA's own rule, and a run would
otherwise write `GF1.conf.restart.MEQ.nc` beside `GF1.conf.restart.nc`. The
lowercasing is ASCII and locale-independent.

- [x] **Step 1: Write the failing tests**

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

- [x] **Step 2: Run them and watch them fail**

- [x] **Step 3: Call `WriteRestart` beside `WriteRestartFile`**

Immediately after `WriteRestartFile(baseName + ".restart.nc", Y, dYdt, nOut)`,
when an equilibrium model is attached and a cache holds an equilibrium: take the
equilibrium at the restart state through `outputEquilibriumAt(y, tret)` — which
serves `equilibriumCache` or `outputEquilibriumCache` when either is at that
state, and solves only when neither is — and hand it to `WriteRestart` with the
path above.

- [x] **Step 4: Run the tests; all three pass**

- [x] **Step 5: Commit**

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

- [x] **Step 1: Log each adapt and count them**

`logmsg<LOG_LEVEL::INFO>` at each adapt that moved, naming the model, `t` and the
adapt's ordinal; and one line in the run summary beside the equilibrium-solve
counts: `equilibrium adapts : N`.

- [x] **Step 2: Document it**

`AdaptEquilibrium` in the configuration reference; the two hooks, the two safe
points and the "never from a residual, a Jacobian build, `IDACalcIC` or KINSOL"
rule in `docs/dev/field-coupling.md`; the restart file's name beside it.

- [x] **Step 3: Build the docs with `-W`, as CI does**

Run: `cmake --build build --target docs`
Expected: no warnings. (CLAUDE.md: a conflict-spliced reST label is caught by
nothing else.)

- [x] **Step 4: Regenerate and check the stub**

Run: `cmake --build build --target stubs-update && cmake --build build --target stubs-check`

- [x] **Step 5: The byte-identity check**

Build `main` into `build-main`, run both binaries over every
`Tests/RegressionTests/*.conf`, and `cmp` the `.nc` and `.restart.nc` byte for
byte. Expected: identical for every config, since none attaches an equilibrium
model and `AdaptEquilibrium` defaults false. Record the command and its result in
the PR body.

- [x] **Step 6: Run all three suites**

Run: `ctest --test-dir build --output-on-failure`

- [x] **Step 7: Commit**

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

---

## 4. As built (2026-12-20/21, PRs #117 and #119)

Where the build departed from the design above, and what it measured. The
commits are `1ffb535`, `9a3ce73`, `691c1e6`, `4c8b7a9`, `b268750`, `08b32f6`,
`f80803c` (the whole-branch review) and `409782f` (#119).

Names as built, which the tasks above do not use: the flag is
`adaptEquilibriumAtSafePoints`, not `adaptEquilibriumKey`; the key sits in
`Category::FieldSelection`, beside the keys that configure what it adapts.

### 4.1 The fix-up is eight holders, not three

§1 and task 2 list `equilibriumCache`, `outputEquilibriumCache` and
`reducedBlocks`. The branch review found four more, each keyed on the state's
bytes with no mesh generation in the key, so each would serve at an unchanged
`Y` what it built on the mesh that has gone:

* `jacobianDerivatives.reduced`
* `adjointDerivatives.reduced`
* `adjointReducedBlocks`
* the adjoint solution cache (`adjointSolutions`, `adjointSolutionState`)

No wrong answer is reachable through the two call sites that exist today --
`updateMatricesForJacSolve` writes `jacobianDerivatives` unconditionally and the
steady path's LSetup runs first -- but that is an accident of those two sites
rather than an invariant, and `adjointDerivativesAt` *does* reuse its record.
CLAUDE.md's rule is why this is not left to the accident: a stale block in the
forward Jacobian only slows Newton, and the same block in the adjoint is a
silently wrong gradient beside a correct `G`.
`an_adapt_drops_every_holder_of_the_old_equilibrium` pins the four this branch
found; `an_adapt_drops_the_output_cache_and_the_reduced_blocks` pins the rest.

**An eighth arrived with #136.** `outputGeometryCache` holds the geometry the
output writers evaluated, keyed on the state's bytes and the points -- the same
key shape, with the same blind spot -- so an output-time adapt would serve the
new mesh's output from the old mesh's metric. That branch's own review caught
it, and the fix is the line beside the other drops. The count in this heading
will go stale again: there is no list of these caches anywhere, and the only
thing that finds a new one is somebody reading `adaptEquilibrium` beside the
cache they just added.

### 4.2 Nothing is forced after a steady-slice adapt

Task 4 step 3 says to force a Jacobian rebuild, and MaNTA's 2026-12-15 reply to
MEQ said a resumed slice carries its factorisation. **Both are wrong.**
`SUNNonlinSolSolve` is handed `callLSetup = SUNTRUE`, and SUNDIALS' Newton runs
LSetup at the start of every nonlinear solve (`sunnonlinsol_newton.c`), so every
continuation step -- the first of a resumed slice included -- begins with
`steadyJacSetup` and a fresh factorisation. `NewtonJacobianReuse` governs reuse
*within* a step's Newton iterations, and an adapt never lands inside a step. The
KINSOL path is the same: `KINSetMaxSetupCalls` caps reuse within one `KINSol`,
which sets up on its first iteration.

Writing the forcing anyway would have been dead code that looks load-bearing,
which the next reader preserves. So the invariant is pinned instead, by
`an_adapt_between_slices_leaves_no_stale_jacobian`, which is green before the
change as well as after -- it characterises what was already true -- and which
fails if `callLSetup` ever becomes conditional, the change that would make the
forcing necessary after all. **MEQ's session should be told**, since its request
assumes the opposite.

### 4.3 `WriteRestart` is gated on a declared flag, and that took three goes

`outputEquilibriumAt` *solves* when neither cache holds the state, and neither
does on any run with `WriteGeometry` off, whose output path asks the model for
nothing. Written as task 5 describes it, the restart call therefore charged
every tier-0 run an extra equilibrium solve to produce a restart that the
default `WriteRestart` then discarded; `EquilibriumTests.cpp`'s
`write_geometry_off_asks_nothing_for_output` went red at 1 != 0.

Hence `EquilibriumSpec::writesRestart`, declared as data rather than inferred
from the override: a default that writes nothing looks from outside exactly like
one that does. Then twice more, because a flag MEQ cannot set is a hook that
never fires:

* the review found the pybind constructor still took four arguments, so no
  Python model could set it -- `writeModelRestart` returned at its first line on
  every Python run, silently, for the one consumer the hook was written for,
  while the user documentation told Python authors to set a field they could not
  reach. Bound as `writes_restart` (#117, `f80803c`).
* #119 found that a class-level `writes_restart` was dropped in silence when a
  model passed its own spec, which is exactly what `meq.manta.model()` does. An
  explicit spec stays authoritative, as it is for geometry, label, name and
  response; but those are visible when dropped and this one is not, so the
  contradiction is now refused with a message naming both halves and both ways
  out.

**`meq.manta` must set `writes_restart = True` on its spec**, or `WriteRestart`
is never called.

A throwing `WriteRestart` is also guarded. It runs after `closeOutputFiles()`
and before `captureState()`, and runs arbitrary model code -- `outputEquilibriumAt`
may solve -- so unguarded it would lose the solution of a run that integrated
perfectly (`a_throwing_write_restart_does_not_lose_the_solution`).

### 4.4 The hooks are bound, so that they can be found

Trampoline-only hooks resolved through `py::get_override` are invisible:
`hasattr`, `dir()` and `_manta.pyi` all missed them, and an adapter could not
ask whether MaNTA had them. #119 binds both as no-op stubs matching the C++
defaults exactly, which also puts their contracts in the stub for a type
checker. The stubs are never what the solver reaches -- `py::get_override`
returns nothing when the attribute resolves to a `cpp_function`, so a model
defining no `Adapt` still falls through to the C++ default -- and that
fall-through is pinned by a test that drives a real run with each kind of model
(`test_binding_the_stubs_did_not_break_the_fall_through`), not by the reasoning.

For anyone writing such a probe: these are on the base class, so
`"Adapt" in vars(SomeModel)` is still False, exactly as it is for `Solve`.
`dir()` walks the MRO; `vars()` does not.

### 4.5 The counters, and one claim that was wrong in the docs

`accumulateCountersForReinit()` adds rather than assigns, carries a step count
that nothing carried before, and replaces the open-coded pair at the `t0` site,
so there is one way to do this and not two. Task 3's reasoning held: assignment
is right exactly once from zero, and an adapt reinitialising at every output
time would otherwise have reported the last segment's totals alone.

Two things the first pass still got wrong, both fixed in the review:

* the *per-output* step count still reset at every reinit, so an adapting march
  printed 118 timesteps, then 52, then 38 -- the number a long run is watched by
  (`the_per_output_step_count_carries_across_an_adapt`);
* `docs/dev/field-coupling.md` claimed a projected restart now reports different
  totals. It does not: the `t0` reinit precedes every `IDASolve`, and
  `IDACalcIC` does not touch `ida_nst`, so the change is a no-op on every
  pre-existing path -- which the byte-identity run says independently.

The run summary prints `Equilibrium mesh adapts` from `finishRun()`, not from
`integrate()`'s march summary, which a steady run never reaches: a sliced steady
solve adapts between its slices and would otherwise report nothing. It is
guarded on there having been any, so a run that never adapts prints what it
printed before the key existed.

### 4.6 What was measured

* **Byte identity against `main`**: every `Tests/RegressionTests/*.conf` under
  both binaries, 17 configs / 34 `.nc` and `.restart.nc` files, all identical --
  `ThetaPinchNative`, a tier-0 equilibrium run, among them.
* **The reinit's cost**, on the march in `an_adapt_reinitialises_ida_and_keeps_the_counters`,
  three adapts over three output steps: 162 -> 208 timesteps, 248 -> 292
  residual evaluations, 22 -> 59 Jacobian computations. The Jacobian count is
  the reinit doing what it is for.
* `ctest` 3/3; 824 unit cases; 11 Python adapt tests after #119; docs clean
  under `-W`; the stub regenerated and `stubs-check` up to date.

### 4.7 Still open

`TODO`, under "MEQ adapts its mesh inside a coupled run (AS-4)", is the live
list; §3's four exclusions are all still exclusions. One item is not in §3,
because the build created it: `equilibriumSolves` and `outputEquilibriumSolves`
are counted and reachable through `getEquilibriumSolves()` but never printed,
and MEQ's AS-4 acceptance asks for them beside IDA's totals, so the run summary
should carry them before the GF1 acceptance run. Left out here because it
changes what every coupled run prints, which was not what this change was for.

The one to act on first is the last of §3: **no coupled run has exercised any of
this.** Both halves exist now -- MEQ's since `ffe772b7`, MaNTA's since #117 --
so the acceptance is runnable rather than blocked.

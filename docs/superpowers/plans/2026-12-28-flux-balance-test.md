# Flux Balance Test Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** report, and stop a steady solve on, the relative difference between the flux power balance needs and the flux the model gives, at every cell face.

**Architecture:** a new file, `FluxBalance.cpp`, measures a state from the sources its residual kept and one batched `ComputePhysics` on the faces. The test hooks `nlsSys`, which has just evaluated the residual at the state judged, and ends `SUNNonlinSolSolve` with a private return code, so the state returned is the state tested.

**Tech Stack:** C++23, Eigen, SUNDIALS `SUNNonlinSol_Newton`, pybind11, Boost.Test, pytest.

**Spec:** `docs/superpowers/specs/2026-12-28-flux-balance-test-design.md`

## Global Constraints

- Keys: `SteadyStateTest = "FluxBalance"`, `FluxBalanceTolerance` (no default), `FluxBalanceFloor` (0.1), `MeasureFluxBalance` (false).
- A run using none of them is byte-identical to `main`.
- One face sweep per tested state, plus one point per end with a Neumann anchor; nothing added at the physics nodes, no Jacobian build.
- `MeshLimited` goes after `Refined` in `SteadyOutcome`: the FFI ops return the numbers.
- Core code and messages say flux and source, never power or heat.

## Review Focus

- A channel with no source and a flat profile must not block the solve (Task 1).
- The same state evaluated twice, after a failed undamped attempt, must not count as two passes (Task 2).
- A second run on one solver must match a fresh one (Task 2).
- A face call that throws at the final state must not replace the solve's own outcome (Task 1).
- `Runner.steadyStats()` after a solve that measured nothing must return empty arrays, not fail (Task 3).

### Task 1: The measure

**Files:** Create `FluxBalance.cpp`, `Tests/UnitTests/FluxBalanceTests.cpp`. Modify `SystemSolver.hpp`, `SystemSolver.cpp` (`residual`, `evaluationPlanFor`, `geometryPlanFor`), `SteadyState.cpp` (both `finish` lambdas), `EvaluationPlan.hpp`, both `CMakeLists.txt`.

**Interfaces, produced:**
- `struct SystemSolver::FluxBalance { bool valid; std::vector<Position> points; Matrix needed, model, ratio; double value; Index variable, point; }`, matrices `nVars x 2 nCells`, fluxes in the sign of `sigma_hat`.
- `FluxBalance SystemSolver::fluxBalanceAt(DGSoln const &Y, Time t)`
- `setMeasureFluxBalance(bool)`, `setFluxBalanceFloor(double)`
- `SteadyStats::fluxBalance`
- `EvaluationKind::FluxBalance`, `EvaluationCadence::PerSteadySolve`

- [ ] Tests: `the_estimate_is_the_error_in_the_flux` (estimate/true in 0.9 to 1.1 at k = 2, 3; fixed and state-dependent source; zero-flux and Neumann axis), `a_neumann_end_anchors_on_the_datum`, `an_unsourced_channel_passes`, `the_measure_costs_one_face_sweep`, `the_plan_lists_the_face_calls`.
- [ ] Implement, run, commit.

### Task 2: The test

**Files:** Modify `SteadyState.cpp`, `SystemSolver.hpp`, `FluxBalance.cpp`, the test file.

**Interfaces, produced:** `SteadyTest::FluxBalance`, `SteadyOutcome::MeshLimited`, `setFluxBalanceTolerance(std::vector<double>)`, `SteadyStepStats::fluxBalance`.

- [ ] Tests: `the_solve_stops_at_the_second_passing_state`, `the_returned_state_meets_the_target`, `a_target_below_the_mesh_ends_mesh_limited`, `a_sliced_solve_matches_an_unsliced_one` (zero tolerance), `a_reused_solver_matches_a_fresh_one`, `auxiliary_variables_must_settle`, `the_refusals`.
- [ ] Implement, run, commit.

### Task 3: Configuration, Python and docs

**Files:** Modify `ConfigSchema.cpp`, `SolverConfig.{hpp,cpp}`, `PyRunner.cpp`, `Python.cpp`, stubs, `Tests/UnitTests/ConfigSourceTests.cpp`; create `python/Tests/test_flux_balance.py`; docs named in the spec.

- [ ] Tests: each refusal in the spec, both dict and TOML; `steadyStats()` keys `flux_balance`, `flux_balance_ratio`, `flux_needed`, `flux_model`, `flux_faces`.
- [ ] Implement, run, commit.

### Task 4: The accuracy cases, and the inert check

- [ ] Measure estimate/true for two coupled channels, a flux depending on `u`, a Dirichlet lower end, `Superconvergent`, auxiliary variables, and geometry from an `EquilibriumModel`. Outside 0.8 to 1.25: refuse or report back, per the spec. Put the numbers in `docs/running.rst`.
- [ ] `cmp` every `Tests/RegressionTests/*.conf` output against `main`'s. Full suites, docs `-W`, stubs, typecheck. Commit.

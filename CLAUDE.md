# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

MaNTA (Maryland Nonlinear Transport Analyzer) solves 1-D reaction–diffusion /
transport systems with a hybridizable discontinuous Galerkin (HDG) spatial
discretisation, integrated in time as an index-1 DAE by SUNDIALS IDA.

This file is the summary: what is needed on almost every task, and where the
rest lives. The detail, the measurements behind each decision and the traps in
each subsystem are in the files below; **read the one for the area you are about
to change before changing it.** Nothing here repeats what one of them says at
length — where this file states a rule in one line, that file has the reasoning.

| File | Read it before touching |
|---|---|
| `docs/dev/build.md` | compiler flags, CMake, dependencies, out-of-tree plugin builds; any compiler-, BLAS- or link-specific failure |
| `docs/dev/ci.md` | a CI leg (added, dropped, renamed) or the branch-protection rule |
| `docs/dev/solver.md` | `Solver.cpp`, `SteadyState.cpp`, `Bounds.cpp`, initial conditions, restarts, sources reading `du/dt`; reading an IDA failure |
| `docs/dev/parallelism.md` | `MANTA_OPENMP`, `util/ParallelFor.hpp`, BLAS threading, the trace solve (`util/BandedMatrix.hpp`) |
| `docs/dev/configuration.md` | `ConfigSchema.cpp`, `SolverConfig`, a new or renamed key, the output files |
| `docs/dev/discretisation.md` | `Superconvergent`, `Postprocessing`, `tauScaling` |
| `docs/dev/physics-cases.md` | `SystemSpec`, boundary conditions, case registration, the evaluation plan, regrids |
| `docs/dev/field-coupling.md` | `FieldModel`, `EquilibriumModel`, the coupling tiers, the field solves |
| `docs/dev/python.md` | `Python.cpp`, the trampolines, `PyRunner`/`SteadySolve`, `manta.jax`, the stubs, the staged package |
| `docs/dev/adjoints.md` | anything adjoint: gradients, spatial parameters, the discretisation estimate |
| `Tests/README.md` | adding tests, interpreting a coverage number; the known gaps |
| `docs/formulation.rst` | the equations as written up, and the flux sign convention in full |
| `TODO`, `PERFORMANCE.md`, `MESH-REFINEMENT.md`, `FEATURES.md` | open work, timings, mesh adaptation, the feature list |

`README.md` covers first-time setup (dependencies, `CMakeUserPresets.json`,
installing SUNDIALS); `docs/*.rst` is the user documentation.

## Commands

**The build is CMake, out of source.** Machine-specific paths go on the configure
line or into a gitignored `CMakeUserPresets.json`.

```sh
cmake --preset default    # configure into build/ (Release; also: debug, coverage, portable)
cmake --build build -j    # solver + libmanta.so + the Python module + the unit tests
ctest --test-dir build    # all three suites
export PYTHONPATH=$PWD/build/python   # use the build's package in place
build/MaNTA --list-options            # every configuration key, from ConfigSchema.cpp
```

**`docs/dev/build.md` has the rest**: every other target (install, docs, stubs,
typecheck, coverage, the cleaners), the build variants and `MANTA_*` options, how
to run one test from any directory, and which interpreter the suites use. There
is no `clean` target and no need for one: `rm -rf build`.

**A build writes nothing outside its build directory, and the suites run from
there too** — CI checks it, with `git status --ignored` after the suites.
`stubs-update` and the docs component of `install` are the only things that write
into the checkout, and both exist to. Keep it that way: anything new that a
target or a test writes goes under `PROJECT_BINARY_DIR`.

**A Release build keeps `assert()` and Eigen's assertions** (`MANTA_ASSERTS`,
default on). They are free at low polynomial degree and cost single-digit percent
at high, so **a timing claim that does not state `k` is under-specified**.

## Branch protection on `main`

**`main` is protected: work goes on a branch and merges through a pull request.**
No approving review is required, so a PR merges as soon as its required checks
are green. `strict` is off (2026-12-27), so a branch need not be up to date with
`main` first.

**A required context is matched by the job's rendered name**, so adding, dropping
or relabelling a leg changes what the rule must list, and a context nothing
publishes blocks every PR silently. Update the rule in the same change, only
once the leg is on `main`. Read the live rule rather than any list written down:
`gh api repos/ianabel/MaNTA/branches/main/protection`. `docs/dev/ci.md` has the
legs, which of them are required, and the `diff` that checks rule against
workflow.

## Working on this repository

Traps in the surrounding tooling rather than in the code. Every one of these has
cost real time here, and none of them announces itself.

* **Run any `gh` subcommand once and look at what it actually returns before
  building a wait loop on it.** The `gh` version is part of the configuration: a
  `gh` too old for `--json` fails by printing usage to *stderr* and nothing to
  stdout, so a poll loop never sees a terminal state and waits forever, in
  silence. `gh pr view <N> --json statusCheckRollup` is the form that has
  worked across versions.
  A new enough `gh` breaks the same loop from the other end: 2.108.0 writes a
  polling hint to *stderr*, so a pipeline written `2>&1 | ...` feeds that hint
  to the parser, ahead of the JSON. The symptom names neither `gh` nor stderr —
  it is a parse error at line 1 column 1 — and `gh`'s own stdout was valid all
  along. Do not merge `gh`'s stderr into anything that parses; `| grep '^{'`
  rescues a pipeline already written that way.
  `gh pr create` and `gh pr edit` fail differently again, on a Projects-classic
  GraphQL deprecation; open and edit PRs through `gh api
  repos/ianabel/MaNTA/pulls` instead. `docs/dev/ci.md` has the detail.

* **`git diff main <branch>` does not answer "does this branch hold work I would
  lose".** For a branch that is fully merged but sitting at an older point, that
  diff reports `main`'s *subsequent* commits backwards — a merged branch here
  showed "89 files changed, 7917 insertions(+)", which reads like unmerged work
  and is the opposite. The question is `git rev-list --count main..<branch>`,
  which is 0 for exactly the branches that are safe to delete. `git branch -d`
  applies that same test and refuses when it fails, so prefer it to `-D` and let
  git hold the veto.

* **`git reset` clears `MERGE_HEAD`.** Unstaging something in the middle of a
  conflicted merge turns the merge into an ordinary one-parent commit, so the
  merge silently does not happen — and GitHub then reports the PR `CONFLICTING`
  against a `main` whose content it appears to contain already. Rebuilding the
  commit with `git commit-tree $TREE -p <ours> -p <theirs>` fixes it without
  redoing the resolution; confirm with an empty `git diff` against the broken
  commit and `git merge-base --is-ancestor origin/main HEAD`.

* **`git add -A` sweeps up untracked local files.** `.gitignore` covers `build/`,
  `build-*/`, run output (`*.nc`, `*.dat`) and the machine-local build settings
  (`CMakeUserPresets.json`, `/Makefile.local`), but it cannot anticipate every
  scratch file a working tree accumulates. Stage by name.

* **A conflict resolved by splicing strings damages prose in ways nothing
  compiles.** Two reached `main` that way: a `Solver.cpp` comment joined
  mid-sentence into "does not apply about it does not either", and a blank line
  dropped before a reST label, which deletes the label outright. The compiler
  sees neither. The docs one is caught by the `docs` target, which builds with
  `-W`, and by CI's `Docs` leg; a comment is caught by nothing. Read every
  resolved hunk that is prose, and run `cmake --build build --target docs` before
  pushing anything touching `docs/`.

* **A clean rebase can still revert a fix.** When the branch and the commits it
  replays onto both touch a file, "no conflicts" means git found no textual
  overlap — not that the result is what you want. `git range-diff <old-base>..<old>
  <new-base>..<new>` reports whether each patch survived unchanged, `=` on every
  line being the thing to look for, and then read the merged region itself. This
  matters most for a file a *bugfix* branch also touched, which is precisely when
  the rebase is least likely to conflict and most likely to matter.

## Architecture

### The equation being solved

A physics case defines, per variable `i`:

```
a_i d_t u_i + d_x sigma_i = S_i(u, q, sigma, phi, du/dt, x, t)
sigma_i    = sigma_hat_i(u, q, x, t)          # the flux
q_i        = d_x u_i                          # introduced as an unknown
G_j(phi, u, q, sigma, x) = 0                  # nAux algebraic auxiliary constraints
G_s(mu, y, dy/dt, t)     = 0                  # nScalars global (non-spatial) unknowns
R_m(psi, dpsi/dt, y, t)  = 0                  # nField magnetic-field unknowns
```

**A source may read `du/dt`, and only `du/dt`** (`State::udot(j)`), and it is
zero unless some variable's `FieldSpec` sets `sourceReadsTimeDerivatives`. It
enters the Jacobian as `- alpha * dS/d(udot)` beside the mass term, so it is
invisible at `alpha = 0`. `docs/dev/solver.md` has the four consequences.

`sigma`, `q`, `u` and the auxiliary variables `phi` live per cell; `lambda` is
the HDG trace unknown on cell faces; `mu` are the global scalars; `psi` are a
field model's unknowns and are absent unless one is attached. That ordering —
**`[sigma | q | u | aux]` per cell, then all of `lambda`, then `mu`, then
`psi`** — is the DOF layout of both the solution vector (`DGSoln::Map`) and the
local Jacobian block `MX`, and getting a column index wrong there is the most
common way to break the solver silently. **`DGSoln::getDoF()` is the one
authority on the total length**: the formula was open-coded in three places, and
the copy that did not know about `nField` wrote a *short* restart file whose
recorded `nDOF` matched the uncoupled formula, so the truncated file read back as
consistent. Note that only `PhysicsCases/` may be physics; the core is generic.

**The stored `sigma` is `-sigma_hat`, a sign convention and not an identity.**
`residual` enforces `sigma_h = -Pi(sigma_hat)`, so the PDE actually integrated is
`a_i d_t u_i - d_x[ sigma_hat_i ] = S_i`. Two consequences: a manufactured source
must be differentiated with that minus sign, and get it backwards and the case
still converges, to the wrong function, at the right rate — an order study will
not catch it, only a closed-form comparison will. And `State::sigma(i)` is the
stored, negated value while `State::sigmaHat(i)` is the physical flux. The
autodiff layer hands `Source` and `GFunc` the physical flux and negates
`dSources_dsigma` and `AuxGPrime`'s sigma block to match.
`docs/formulation.rst` has it in full, with the worked example;
`AutodiffSigmaTests.cpp` pins both halves.

### Solve path, in brief

`Solver.cpp:runSolver` drives three phases that can also be called separately:
`SystemSolver::initialize`, `integrate(tFinal)` and `destroySundials`.
`docs/dev/solver.md` has all of it; what matters on almost every change:

* **Steady solves have four tests** — `SteadyStateTest = "NewtonStep"` (the
  default, MaNTA's own loop on IDA's corrector test), `"Residual"` (KINSOL),
  `"Objective"` (the named objectives' algebraic error) and `"FluxBalance"` (the
  flux the source needs against the flux the case gives, at every face). A steady solve can be
  taken in slices, and a sliced solve resumes bit for bit.
* **The Jacobian is never assembled.** IDA gets a custom `SUNLinearSolver` and a
  deliberately empty `SUNMatrix`. `residual` does not write the Dirichlet
  boundary rows, so a finite-differenced Jacobian is rank-deficient by the number
  of Dirichlet boundaries. `solveJacEq` borders the condensed solve for the
  global scalars with a Schur complement and **must never invert `N` on its own**
  (`the_bordered_solve_does_not_invert_n_on_its_own`).
* **So an error in the Jacobian is slow Newton convergence, never a wrong
  answer.** The tests that see it are `SolveJacTests.cpp` and
  `MMSConvergenceTests.cpp`.
* **The adjoint operator is the forward Jacobian's transpose, block for block.**
  A block missing from the forward Jacobian only slows Newton; the same block
  missing from the adjoint is a silently wrong gradient beside a correct `G`.
  **Add a coupling to both or to neither.** `docs/dev/adjoints.md`.
* **A reused solver gives the same answer as a fresh one, bit for bit**
  (`a_second_integration_on_one_solver_matches_a_fresh_one`, zero tolerance — do
  not relax it). `initialize` skips `initialiseMatrices` on a reused solver, so
  anything computed there must be run-independent, and **anything a run changes
  is reset in `initialize()`'s unconditional part** — see the `RF_cellwise` trap
  below.
* **A physics call at a point set the evaluation plan does not list is a bug.**
  Adding a physics call means adding its site to `evaluationPlan()`
  (`docs/dev/physics-cases.md`). Only `PhysicsCases/` may be physics.
* **When IDA gives up, get its own account first**: SUNDIALS is built with
  logging, so `SUNLOGGER_INFO_FILENAME=... SUNLOGGER_DEBUG_FILENAME=...
  build/MaNTA foo.conf` records every step attempt. `docs/dev/solver.md` decodes
  the return codes.
* **Inert-when-unused features are checked by `cmp`, not by the regression
  suite**, whose 5e-3 tolerance cannot see a change of that kind: build `main`,
  run both binaries over every `Tests/RegressionTests/*.conf` and compare the
  `.nc` and `.restart.nc` byte for byte. Bounds, field coupling, OpenMP and the
  `Constant` tau path all rest on it.

### Non-owning state views

`DGSoln` / `DGApprox` are **`Eigen::Map` views over memory SUNDIALS owns**, not
containers. `SystemSolver::y` maps the `N_Vector` that `initialize` allocates and
`destroySundials` frees, so it dangles after a run; `yJac`/`dydtJac` own their
memory and are what outlives the solve. **Anything reading "the solution" after a
run must use `yJac`**, which `initialize` also seeds with the initial condition,
so it is valid before `integrate` too. `DGSolnImpl` holds its basis **by value**,
so `getBasis()` returns a reference into the `DGSoln`: binding that to a
reference which outlives the owning object is a use-after-free.

## Traps worth knowing before you edit

* **autodiff expression templates hold references to their operands.** A lambda
  passed to `trapezoid` (or anything that stores the result) must declare
  `-> Real` explicitly; with a deduced return type it hands back an expression
  referring to dead temporaries, and the symptom is a silently wrong (often zero)
  answer rather than a crash. See `Tests/UnitTests/UtilityTests.cpp`.
* **Never slice an Eigen `solve()` result.** `lu.solve(B)` returns a lazy `Solve<>`
  expression with no coefficient accessor, so `lu.solve(B).topRows(n)` compiles and
  then corrupts the heap; the symptom is a SIGSEGV inside `free()` in an
  unrelated static's destructor. Assign to a `Matrix` first, then slice.
* **Include `<Eigen/Core>` and `<Eigen/Dense>` before the project headers**, the
  way `SystemSolver.hpp` does. The build defines `EIGEN_USE_BLAS`, and a header
  that reaches Eigen only through `Basis.hpp`'s `<Eigen/LU>` gives its translation
  units a different set of definitions; LTO then picks one, and the symptom is
  heap corruption at exit in an unrelated static destructor. `docs/dev/build.md`.
* **`RF_cellwise` and `L_global` hold *time-dependent* boundary data, and only
  `updateBoundaryConditions(t)` may fill them.** Filled anywhere else, a run with
  `t0 != 0` builds its initial condition from the wrong boundaries, and — because
  `initialize()` skips `initialiseMatrices` on a reused solver — a second run
  solves its initial `dydt` out of the previous run's final-time boundary values.
  This is **the `RF_cellwise` trap**, and the general rule: state a run changes
  must be reset in `initialize()`'s unconditional part. `docs/dev/solver.md`.
* **Unanchored `.gitignore` patterns match at every depth.** The root scratch
  entries (`Plots/`, `runs-for-bhavin/`, `scalar-tests/`, `toy-model/`) are
  written with a leading slash for that reason: unanchored, `toy-model/` also
  ignored `python-examples/toy-model/`, so the example was left out of a commit
  with nothing to say so. `git check-ignore -v <path>` names the line
  responsible.
* **Tests reach private `SystemSolver` members** through `MANTA_TEST_PRIVATE`,
  which a `-DTEST` build widens to `public`. No friend declarations needed.
* **Eigen 3.4.x and 5.0.x are both supported**, and `extern/autodiff` tracks a
  fork for it; **with clang, the libstdc++ version is part of the
  configuration.** A build error that splits CI by compiler is almost always the
  standard library. `docs/dev/build.md` has the version-branching rule, the fork,
  the local reproduction and the gcc floor.

## Known limitations

Deliberate and documented. `Tests/README.md` and `TODO` have the full versions.

* **No regression reference carries adjoint output**, so the regression driver
  makes no adjoint comparison and says nothing about it. The gradients are
  verified through `PyRunner::getAdjointGradients` in `python/Tests/test_adjoint.py`
  and `test_adjoint_aux.py`, and `z` through `test_adjoint_on_demand.py`.
* **A tier-2 field model cannot be written in Python.** `FieldModel` has no
  pybind11 class, so a Python run couples a field's own unknowns only through a
  C++ model named in the dict; `manta.EquilibriumModel` (`PyEquilibriumModel.hpp`)
  is tiers 0 and 1 written in Python.
* **There is no C++ mirror plasma.** `python-physics/mirror-plasma` is the
  implementation, and its own suite is not run by the `python` CTest test
  (`pytest.ini` is `testpaths = python/Tests`). `PhysicsCases/MagneticFields`
  survives for `AdjointPlasma`, with `MagneticFieldTest.cpp` its only coverage.

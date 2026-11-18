# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

MaNTA (Maryland Nonlinear Transport Analyzer) solves 1-D reaction–diffusion /
transport systems with a hybridizable discontinuous Galerkin (HDG) spatial
discretisation, integrated in time as an index-1 DAE by SUNDIALS IDA.

`README.md` covers first-time setup (dependencies, `CMakeUserPresets.json`,
installing SUNDIALS). `Tests/README.md` covers test conventions and the current known gaps
in detail — read it before adding tests or interpreting a coverage number.

## Commands

**The build is CMake, out of source.** There is no Makefile in this tree any more
and no `Makefile.local` to write: machine-specific paths go on the configure line
or into a gitignored `CMakeUserPresets.json`.

```sh
cmake --preset default    # configure into build/ (Release; also: debug, coverage, portable)
cmake --build build -j    # solver + libmanta.so + the Python module + the unit tests
ctest --test-dir build    # all three suites

cmake --build build --target MaNTA        # the solver only, at build/MaNTA
cmake --build build --target _manta       # the manta package, at build/python/manta
cmake --build build --target UnitTests    # build/Tests/UnitTests/UnitTests
cmake --install build --prefix ...        # bin/, lib/ (+ pkgconfig, the Python package),
                                          # include/manta, share/doc; DESTDIR honoured
export PYTHONPATH=$PWD/build/python       # use the build's package in place
pip install .             # the `manta` package and the `manta` console script
pip install .[jax]        # ...and manta.jax (jax, equinox, jaxtyping)

cmake --build build --target unit_tests | regression_tests | python_tests
cmake --build build --target docs         # build/docs/html, via build/venv-docs built from
                                          # docs/requirements.txt; -W, as Read the Docs runs it
cmake --install build --component docs    # ...and copy it to docs/_build/html
cmake --build build --target stubs        # generate _manta.pyi into build/stubs/
cmake --build build --target stubs-check  # fail if the committed stub differs (CI runs this)
cmake --build build --target stubs-update # copy the generated stub over python/manta/_manta.pyi
cmake --build build --target typecheck    # mypy over the manta package
cmake --build build --target venv         # build/venv from requirements.txt, plus gcovr
cmake --build build --target clean_data   # run output (.nc/.restart.nc/.dat) at the root and in
                                          # Tests/RegressionTests, python/Tests/ and each
                                          # directory under python-examples/ and python-physics/
cmake --build build --target clean_coverage

cmake --preset coverage                            # a build directory of its own
cmake --build build-coverage --target coverage     # all three suites instrumented + gcovr

build/MaNTA --list-options   # every configuration key, straight from ConfigSchema.cpp
```

There is no `clean` target and no need for one: `rm -rf build`. **A build writes
nothing outside its build directory, and the suites run from there too** — CI
checks it, with `git status --ignored` after the suites. `stubs-update` and the
docs component of `install` are the only things that write into the checkout,
and both exist to. Keep it that way: anything new that a target or a test
writes goes under `PROJECT_BINARY_DIR`.

The regression and Python suites need `requirements.txt` installed, but **nothing
needs to be on `PATH`**. CMake finds one interpreter — preferring `build/venv`,
then a `.venv` in the repo root — and runs the regression driver and pytest with
that one. Name a different one once, with `-DPython3_EXECUTABLE=...`.

Running one test:

```sh
build/Tests/UnitTests/UnitTests --run_test=solve_jac_tests/solve_hdg_jac_agrees_with_a_dense_solve --log_level=all
build/Tests/UnitTests/UnitTests --run_test=mms_convergence_tests --log_level=message   # see BOOST_TEST_MESSAGE output
build/python/Tests/run-pytest python/Tests/test_adjoint.py::test_adjoint_gradient_matches_finite_differences
build/Tests/RegressionTests/run-regression --tolerance 1e-2
ctest --test-dir build -R '^unit$' --output-on-failure
```

`run-pytest` and `run-regression` are generated into the build tree and are what
CTest runs, so a test run by hand from any cwd runs exactly as it does there:
from the build tree, against that build's package, with pytest's cache, its
temporary directories and the tests' bytecode kept out of the source tree. A bare
`pytest` from the repo root does none of that. New unit-test `.cpp`
files must be added to `MANTA_TEST_SOURCES` in `Tests/UnitTests/CMakeLists.txt` —
kept an explicit list, unlike `PhysicsCases/*.cpp`, which is globbed with
`CONFIGURE_DEPENDS`.

Build variants are build types and `MANTA_*` options, not command-line variables:
`--preset debug` (`-O0 -g -DDEBUG -DPHYSICS_DEBUG`, and `State.hpp`'s
`checkShapeAndSet` becomes shape-checking rather than a plain assignment),
`--preset coverage`, `MANTA_OPENMP` (threads the cell-independent loops through
`util/ParallelFor.hpp` — see Parallelism below, and read it before turning this
on), `MANTA_VERBOSE`, `MANTA_PHYSICS_DEBUG`,
`MANTA_NATIVE_ARCH`, `MANTA_ASSERTS`, `MANTA_TESTS`, `MANTA_PYTHON`, `MANTA_XLA_FFI`/`MANTA_CUDA`
(JAX FFI, needs jaxlib headers). `cmake -B build -LH` lists them all.

**A Release build does not define `NDEBUG`, deliberately** — CMake would add it
and this build strips it back out, under `MANTA_ASSERTS`, which defaults **on**.
`NDEBUG` disables `assert()` and takes Eigen's assertions with it, and those are
the diagnostic of record here: the adjoint's spatial-parameter transpose was
reported by nothing but Eigen's `resize()` assertion, and under `NDEBUG` it would
have silently transposed a gradient. `MANTA_ASSERTS=OFF` defines it.

**What that costs depends on `k`, and the first measurement of it was taken in
the regime where the answer is "nothing".** Measured 2026-08-25, g++-15.2.0 at
`-O3 -flto -march=native` (znver2), paired A/B, 5 alternating reps, medians,
`MKL_NUM_THREADS=1`:

| workload | asserts on | `NDEBUG` | `NDEBUG` is |
|---|---|---|---|
| `NonlinDiffTest`, 400 cells, k=3 | 5233 ms | 5104 ms | +2.5% |
| `AuxVarTest`, 50 cells, k=8 | 1902 ms | 1740 ms | **+8.5%** |
| `AuxVarTest`, 20 cells, k=10 | 976 ms | 904 ms | **+7.4%** |

So the assertions are close to free at the polynomial degrees the fixtures use
and cost 7-9% at k = 8-10. The mechanism is why: Eigen's assertions guard its
*API* — `operator()`, resize, block construction — not its inner kernels, which
address raw pointers; MaNTA's own are 26 shape checks in `Matrices.cpp`, one or
two per assembled block. Both are O(1) per *call*, so what matters is how many
calls there are per unit of arithmetic, and that is what raising `k` changes: the
blocks get bigger without the call count following.

**The trap here is one of scope, and it is worth remembering rather than the
number.** The first pass measured only k = 3 and k = 4, found −1.6% and +0.3%,
and would have supported "NDEBUG buys nothing in this tree" as a general claim.
It does not; it buys nothing *there*. Any timing statement about this solver that
does not say which `k` it was taken at is under-specified, because `k` moves the
balance between per-cell arithmetic and everything else by more than most changes
do — see the phase breakdown under OpenMP below, where it moves the dominant cost
from a global factorisation to the per-cell loops.

### Where the build lives

| File | What it holds |
|---|---|
| `CMakeLists.txt` | targets, source lists, install rules |
| `CMakePresets.json` | the four presets; `CMakeUserPresets.json` is yours and gitignored |
| `cmake/MantaCompilerFlags.cmake` | warnings, build types, `-march`, the g++-14 warning, `MANTA_GCOV` |
| `cmake/MantaDependencies.cmake` | SUNDIALS, Eigen, netCDF, Boost, BLAS, the `extern/` submodules |
| `cmake/MantaPython.cmake` | which interpreter, and pybind11 |
| `cmake/MantaTools.cmake` | docs, coverage, venv, the two cleaners |
| `Tests/UnitTests/CMakeLists.txt` | `MANTA_TEST_SOURCES`, `-DTEST`, `TEST_DATA_DIR` |
| `python/CMakeLists.txt` | the `_manta` module, XLA FFI, stubs, typecheck |

## Branch protection on `main`

**`main` is protected: work goes on a branch and merges through a pull request.**
Read the live rule rather than trusting this paragraph —
`gh api repos/ianabel/MaNTA/branches/main/protection` — but as it stands:

* **No approving review is required** (`required_approving_review_count: 0`), so
  a PR can be merged by its own author as soon as the checks are green. The PR
  is a gate for CI, not for review.
* **`strict: true`**, so a branch has to be up to date with `main` before it can
  merge. If `main` moves while a PR is open, rebase or merge it in and let CI
  run again.
* **Force-pushes and deletions of `main` are refused**, and there is no linear
  history requirement, so an ordinary merge commit is fine.
* **`enforce_admins` is off**, so the repo owner can still push straight to
  `main`. "Protected" therefore means something different depending on who you
  are, and a workflow that works for `ianabel` is not evidence it works for
  anyone else.

**Thirteen of the fifteen contexts `ci.yml` publishes are required**, each pinned to app
15368 (GitHub Actions), so a status of that name from anything else does not
count:

```
Build + tests (g++-14)                    Build + tests (clang++-19)
Build + tests (g++-15)                    Build + tests (clang++-20)
Build + tests (g++-16)                    Build + tests (clang++-21)
Build + tests (g++-15, Eigen 5.0.1)       Build + tests (fedora:latest)
Build + tests (clang++-19, Eigen 5.0.1)   Build + tests (fedora:latest, OpenMP)
Build + tests (g++-15, OpenMP)            Docs
Out of tree
```

**`Build + tests (almalinux:10, gcc 14)` is not required, and that is a choice
about its failure mode rather than its value.** It installs its dependencies from
the AlmaLinux and EPEL mirrors on every run, and a mirror serving a corrupt
`repomd.xml` fails it with nothing wrong in the change. What it alone covers is
RHEL's packaging: EPEL's Eigen and netCDF, CRB's BLAS, `/usr/lib64`. gcc 14
itself is gated by `Build + tests (g++-14)`. So a red AlmaLinux leg beside a
green g++-14 one is either a mirror or a packaging problem, and the log says
which within its first minute.

**`Coverage` is the other context that is deliberately *not* required**, and it
publishes without gating anything for a different reason. It runs `make coverage`'s
successor — all three suites under an instrumented build — so what it would gate
is what the required build legs already gate, at the cost of the slowest leg's wall-clock
on every PR. It has no percentage threshold and never did, so it was never
measuring coverage in the sense of holding a number: it was a duplicate build.
Removed from the rule 2026-08-26. It still runs, and a red `Coverage` beside green
build legs is worth reading — an instrumented `-O0` build failing where the
optimised ones pass is a real signal — but it does not block a merge.

**A new leg's context can only be required once the leg is on `main`**, and that
ordering is forced rather than fussy. A required context is matched by *name*
against what a PR's own workflow publishes, so a PR branched from a `main` whose
`ci.yml` lacks the leg cannot publish it: require it early and every unrelated PR
sits at "Expected — waiting for status to be reported" indefinitely, while the
green ticks beside it say the build is fine. `Build + tests (g++-15, OpenMP)` was
required early once, in the change that added the leg, and had to be reverted for
exactly that reason; it was added for real once that branch merged.

So the sequence is: merge the leg, then add the context, then check the two agree
with the `diff` below rather than assuming. The g++-16 leg builds
`MANTA_LAPACK=OFF` but is *not* renamed by it, deliberately: it carries no
`label`, so it goes on publishing
`Build + tests (g++-16)` and the required list did not have to move for it. A
matrix key that changes behaviour without changing the rendered name is the
cheap way to add coverage here.

**Those strings are the job's *rendered* name, and that couples the rule to the
matrix.** The job is `name: Build + tests (${{ matrix.label || matrix.cxx }})`,
so adding, removing or relabelling a leg renames its context — and a required
context that nothing publishes is not an error anywhere. GitHub matches exactly;
the check simply never arrives, the PR sits at "Expected — waiting for status to
be reported", and the green ticks beside it are the legs that *are* reporting.
That is not hypothetical: the rule required `Build + C++ tests` — a name no job
has ever published, differing both in wording and in carrying no matrix suffix —
so until it was corrected the protection blocked every non-admin and gated
nothing CI would have caught.

**So whenever a leg is added, dropped or relabelled, update the required list in
the same change**, and check the two agree afterwards rather than assuming:

```sh
gh api repos/ianabel/MaNTA/branches/main/protection/required_status_checks -q '.contexts[]' | sort > /tmp/req
gh pr view <N> --json statusCheckRollup -q '.statusCheckRollup[].name' | sort > /tmp/got
diff /tmp/req /tmp/got     # left-only = required but impossible; right-only = ungated
```

## Working on this repository

Traps in the surrounding tooling rather than in the code. Every one of these has
cost real time here, and none of them announces itself.

* **`gh` on this box is too old for `gh pr checks --json`**, and it fails by
  printing usage to *stderr* and nothing to stdout. A poll loop built around it
  therefore never sees a terminal state and waits forever, in silence — the shape
  of bug where the absence of a notification is indistinguishable from "still
  running". `gh pr view <N> --json statusCheckRollup` works and is the one to
  use. `gh pr create` and `gh pr edit` fail differently again, on a
  Projects-classic GraphQL deprecation; open and edit PRs through
  `gh api repos/ianabel/MaNTA/pulls` instead. **Run any `gh` subcommand once and
  look at what it actually returns before building a wait loop on it.**

* **`git diff main <branch>` does not answer "does this branch hold work I would
  lose".** For a branch that is fully merged but sitting at an older point, that
  diff reports `main`'s *subsequent* commits backwards: a merged branch here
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

* **`git add -A` is unsafe on a branch based on `main`.** `.gitignore` covers
  `build/` but not `build-*/`, and this tree accumulates `build-omp/`,
  `build-debug/` and `build-coverage/`. Stage by name.

* **A conflict resolved by splicing strings damages prose in ways nothing
  compiles.** Two reached `main` that way: a `Solver.cpp` comment joined
  mid-sentence into "does not apply about it does not either", and a blank line
  dropped before a reST label, which deletes the label outright. The compiler
  sees neither. The docs one is caught by the `docs` target, which builds with
  `-W`, and by CI's `Docs` leg, which runs the same script
  (`cmake/MantaDocs.cmake`); a comment is caught by nothing. Read every resolved
  hunk that is prose, and run `cmake --build build --target docs` before pushing
  anything touching `docs/` rather than waiting for the leg.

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

**A source may read `du/dt`, and only `du/dt`.** It reaches a case as
`State::udot(j)`, filled by the solver from the `dYdt` vector, and is **zero
unless some variable's `FieldSpec` sets `sourceReadsTimeDerivatives`** — which is
what keeps every case that does not declare it identical to what it was, down to
not allocating the rows. The derivative is `dSources_dudot`, and it enters the
Jacobian as `- alpha * dS/d(udot)` beside the mass term in the `u` block
(`assembleCellMatrix`). Four consequences, each of which has a test:

* **It is invisible at `alpha = 0`.** A finite-difference check of the Jacobian
  written only at the steady point passes with the term deleted, which is why
  `TimeDerivativeSourceTests.cpp` carries both an `alpha != 0` case and an
  `alpha = 0` one that records the blindness rather than relying on it. The
  adjoint is built at `alpha = 0` and is therefore unaffected by this feature
  entirely.
* **It changes what multiplies the time derivative**, from `X` to
  `X - dS/d(udot)`, which is no longer diagonal in the variable index and which a
  case can make *singular* by writing `a_i d_t u_i` into its own source. That
  raises the index of the system; `checkEffectiveMassMatrix` assembles the
  operator at the initial state and refuses the run by name, in the same place
  and for the same reason as the differential-field-DOF check beside it.
* **A steady solve sees `udot = 0`** — `PseudoTransient`'s damping term vanishes
  at its fixed point and `Newton` never has one — so "steady state" means
  `d/dt = 0` inside the sources too, which is the right reading.
* **There is deliberately no `qdot`, `sigmadot` or `phidot`, and the reason is
  `IDASetId` rather than availability.** IDA supplies `y'` for every component,
  algebraic ones included, and `variableTimeDerivatives` already builds a whole
  `GlobalState` from `dYdt` and keeps only its `Variable()`. What makes those
  entries unusable is what the solver has *declared*: `id` marks `u` differential
  and nothing else, so a residual reading `q_dot` would put `alpha`-weighted
  entries in the `q` columns of `dF/dy'` and contradict it. They are also exactly
  zero at the initial point — `setInitialConditions` fills only the differential
  rows and `IDA_YA_YDP_INIT` holds the algebraic `y'` fixed — so a term reading
  one would be wrong for precisely the evaluations `IDACalcIC` converges on, and
  right afterwards.

`docs/superpowers/specs/2026-09-21-time-derivative-sources-design.md` is the
design, including the two phases not built: geometry time derivatives (`dV'/dt`,
`dpsi/dt`) and the field rows.

`sigma`, `q`, `u` and the auxiliary variables `phi` live per cell; `lambda` is
the HDG trace unknown on cell faces; `mu` are the global scalars; `psi` are a
field model's unknowns and are absent unless one is attached. That ordering —
**`[sigma | q | u | aux]` per cell, then all of `lambda`, then `mu`, then
`psi`** — is the DOF layout of both the solution vector (`DGSoln::Map`) and the
local Jacobian block `MX`, and getting a column index wrong there is the most
common way to break the solver silently. `DGSoln::getDoF()` is the one authority
on the total length: the formula was open-coded in three places, and the copy
that did not know about `nField` wrote a *short* restart file whose recorded
`nDOF` matched the uncoupled formula — so the truncated file read back as
consistent. Note that only `PhysicsCases/` may be physics; the core is generic.

**The second line above is a sign convention, not an identity: the stored `sigma`
is `-sigma_hat`.** `residual` forms the flux row as
`res.sigma = A sigma_h + (I_h sigma_hat, phi)` with `A` the mass matrix, so what
it enforces is `sigma_h = -Pi(sigma_hat)`. (`setInitialConditions` does it
explicitly, with a "remember minus sign" comment.) The PDE actually integrated is
therefore

```
a_i d_t u_i - d_x[ sigma_hat_i(u, q, x, t) ] = S_i
```

Two consequences. A manufactured source must be differentiated with that minus
sign — the check is `ManufacturedDiffusion` in `MMSConvergenceTests.cpp`, whose
`SigmaFn` returns `kappa q` against `S = sin(pi x)(1 + kappa pi^2 (1+t))`, which
is `u_t - kappa u_xx` for `u = sin(pi x)(1+t)`: a diffusion equation, not the
anti-diffusion `+` would give. Get it backwards and the case still converges, to
the wrong function, at the right rate — so an order study will not catch it, only
a closed-form comparison will. And the stored flux a hook reads
carries the negated `sigma_h`: `State::sigma(i)` is that stored value,
`State::sigmaHat(i)` the physical flux `SigmaFn` returned. The autodiff layer
hands `Source` and `GFunc` the physical flux (`physicalFlux`) and negates
`dSources_dsigma` and `AuxGPrime`'s sigma block to match, since autodiff then
differentiates in `sigma_hat` while the Jacobian's column is the stored sigma.
No case in the tree reads it; `AutodiffSigmaTests.cpp` is what pins both halves
-- a manufactured solve for the value, which the wrong sign misses by O(1), and
a finite-differenced Jacobian for the derivative, which a missing negation
fails while the solve still passes.

### Solve path

`Solver.cpp:runSolver` is the driver. It is three phases, which can also be
called separately:

* `SystemSolver::initialize` — allocate the SUNDIALS objects, build the initial
  condition, open the output files, and *sometimes* run `IDACalcIC`. Two
  independent reasons not to:

  * **A steady solve skips it outright.** `solveSteadyState` drives the whole
    residual to zero from `Y` with KINSOL, so a correction made first is
    discarded by the first accepted continuation step. The gate is
    `solvesForSteadyState()`, so `SteadyStateSolver = "TimeMarch"` and a plain
    transient both keep the call.
  * **A restart skips it too, on the copy path.** It resumes from a state the
    previous run had already driven onto the constraint manifold, and `IDACalcIC`
    cannot find that out cheaply: its convergence test is on the Newton *step*, so
    `IDANewtonIC` calls `lsolve` and only then tests `||J^-1 F|| <= epsNewt`
    (`ida_ic.c:404-417`), `IDAnlsIC` calls `lsetup` unconditionally first
    (`ida_ic.c:345`), and the outer loop runs the whole thing twice on success
    (`ida_ic.c:232`). Measured floor, handed a state it had just converged to:
    **2 residual evaluations, 2 Jacobian builds, 2 Jacobian solves, 0 Newton
    iterations** — every time, and on an already consistent `AuxVarTest` warm
    start at rtol 1e-6 that floor is the whole of the saving: 2 residual
    evaluations of 89 and 2 builds of 21.

    **Only the copy path.** A restart onto a *different* degree is projected —
    `setInitialConditions` transfers `u`, `q`, aux and the scalars and then
    rebuilds `sigma` and the trace — so what it hands IDA is a guess like any
    other, and skipping there is a broken run rather than a saving: `AuxVarTest`
    resuming at a lower degree fails with `IDA_ERR_FAIL` when `IDACalcIC` is
    skipped and completes when it runs. `restartWasProjected` carries that from
    `setInitialConditions` to `initialize`, and
    `only_a_copied_restart_is_treated_as_already_consistent` pins both halves.

  **A cold time-marching run always runs it, and there is no option to turn that
  off.** Its guess is not a consistent state, `IDA_ERR_FAIL` on the first step is
  what starting from one looks like, and a caller who does not care about the
  transient wants `SteadyStateSolver = PseudoTransient` or `Newton` rather than an
  uncorrected time march. `ForceConsistentIC` therefore only ever *adds*
  `IDACalcIC` back — to a steady solve, or to a restart that is not as consistent
  as a restart is supposed to be. `initialize` evaluates the residual once and
  reports its WRMS norm through `getInitialResidualNorm()` on every time-marching
  run, armed or not, so a caller can see how consistent the state they resumed
  from actually was; `initialConditionWasCorrected()` says whether CalcIC ran.

    **The decision is made from what the run *is*, not from a residual threshold,
    and that is a measurement.** This replaced `ConsistentICTolerance`, which
    skipped when the initial weighted residual fell below a number the caller
    supplied. What `IDACalcIC` tests is
    `||J^-1 F||_wrms` — a *correction to y* — and `weightedResidualNorm` says as
    much. The two differ by the per-row amplification `s_i = ||J^-1 e_i||_wrms`,
    and `s_i` is nowhere near proportional to the `ewt` the norm applies. Measured
    per block, as `s_i / ewt_i`, on three cases (`LinearDiffusion`, `MatTest`,
    `AuxVarTest`):

    | block | `s/ewt` | reading |
    |---|---|---|
    | `sigma`, `q` | 0.6 – 10 | about right, and uniform, so harmless |
    | `u` | 2.3e-4 – 2.0 | over-weighted up to ~4000x |
    | `lambda`, Dirichlet ends | **exactly 0** | weight 1e5–1e8 on rows nothing can reach |
    | `aux` | 0.9 – 39 | under-weighted up to ~10x *relative to `sigma`* |

    The `u` rows are the differential ones, whose residual IDA absorbs into `u'`;
    the Dirichlet trace rows are the ones `residual` never writes, so `J^-1 e_i`
    is identically zero there and they can only dilute the mean. The `aux` row's
    spread is the one that bites, because it is a *relative* error against the
    block a corrected state's residual lands in.

    **What that costs, on the tree as it stands, is calibration.** Across six
    `AuxVarTest` warm-start states — three tolerances, corrected and not — the
    amplification `||J^-1 F|| / ||F||` runs from **15 to 187**. One problem, one
    discretisation. A threshold on `||F||` therefore means something different at
    each of them, which is what makes "set it per problem" honest advice rather
    than a hedge.

    **Until recently it was worse than uncalibrated — it was inverted**, and that
    is how the underlying defect was found. Before `AuxVarTest`'s missing
    `dSigma_dPhi` block was declared, a warm start there measured `||F||` = 1.6e-4
    uncorrected against 3.8e-4 corrected — the uncorrected state 2.4x *better* —
    while `||J^-1 F||` made it 2.0e-2 against 3.1e-3, 6.3x *worse*. The run sided
    with the second: skipping failed with `IDA_CONV_FAIL`, correcting worked. IDA's
    own log showed why — the failing Newton's correction plateaued at 1.98e-2 as
    `h` fell, which *is* `||J^-1 F||`, while `||F||` could not see it. Note that
    `||J^-1 F||` predicted that failure using the *defective* `J`, which is the
    point of the quantity: it measures the Newton the solver will actually run,
    not the one it ought to.

    That fixture is fixed. `SigmaFn` adds `(a - u*u)` to both variables' fluxes
    while the derivative was declared for variable 0 only, so off the manifold —
    i.e. exactly on a warm start — Newton diverged; finite-differencing put the
    block out by 98% before and 4.2e-9 after. **Every restart round trip in the
    suite now completes with the skip armed**, at every tolerance measured, and on
    the current tree the two norms order those states the same way. So there is no
    longer a case in the tree that *requires* `IDACalcIC`.

    So there is no number to pick, which is why the decision is now made from what
    the run *is*. A test that would be correct — `||J^-1 F||` itself — costs one
    residual, one Jacobian build and one Jacobian solve against `IDACalcIC`'s floor
    of two of each: a factor of two, not a near-free test, and not obviously worth
    having when the run already knows whether it is a steady solve or a copied
    restart.

    ~~Note the opposite failure too: a TestDiffusion warm start at rtol 1e-6 /
    atol 1e-8 cannot complete `IDACalcIC` at all.~~ **That was a MaNTA bug, and it
    is fixed.** `initialize` passed `IDACalcIC` the *interval* `dt0 > 0 ? dt0 : dt`
    where `tout1` wants an absolute time. Every fixture in the tree starts at
    `t0 = 0`, where the two agree bit for bit, so no cold start ever noticed; a
    restart resumes at the time the file was written, and that fixture restarts at
    `t0 = 0.05` with an output cadence of `0.05`, so `tout1` came out *exactly*
    equal to `t0` and IDA refused the input — `IDA_ILL_INPUT` (-22), before
    evaluating a single residual. Nothing to do with the tolerance: it reproduced
    at every tolerance, and with `tout1 = t0 + dt` that same warm start converges
    in 3 residual evaluations, as does a degree-projection restart whose weighted
    residual is 8.7e3. Worse was available — a restart with `dt0` set and
    `t0 > dt0` handed IDA a `tout1` *behind* `t0`, i.e. the wrong direction of
    integration. For scale, TestDiffusion round trips separate cleanly (cold 0.30
    at `atol = 1e-3` and 417 at `1e-8`; warm 7.7e-4 to 1.9e-2).

  On either skip the `t0` output slice sees the guess `setInitialConditions`
  built, which is the state the run really started from.

* `SystemSolver::integrate(tFinal)` — the time loop, then the adjoint solve and
  the final netCDF / restart output.
* `SystemSolver::destroySundials` — free all of it. Idempotent, and safe with no
  preceding `initialize`, which is what lets `runSolver` free on both the normal
  and the exceptional path.

**A steady solve can also be taken in slices.** `MaxContinuationSteps` (default
200) bounds one `solveSteadyState`; running out of it is a budget exhaustion, not
a failure of method, and `continueSteadyState()` resumes from the state *and* the
pseudo-time step SER climbed to. `integrate()`'s tail is factored as
`writeSteadyState()` + `finishRun()` so a sliced solve ends the same way an
unsliced one does; `finishRun` is shared with the time-marching branch and closes
the output files, so it runs once per run. A second `solveSteadyState()` would resume from
neither — `SteadyState.cpp` re-enters at `PseudoTransientInitialStep` unless the
`resume` flag says otherwise — and re-climbing the ramp is the whole solve rather
than a margin on it: a `NonlinearDiffusion` needing 15 continuation steps takes
the same 15 in slices of three when each resumes, and does not converge in 40
slices when each starts over
(`a_resumed_steady_solve_does_not_re_climb_the_ser_ramp`). Slicing requires
driving the phases directly, because `runSolver` frees the state on its way out
of a failed solve, so `PyRunner::run_ss()` cannot do it.

**What a steady solve spends on physics is counted in whole grid sweeps, and the
budget is exact rather than approximate**: `2 + 3n` for `Newton` and `2 + 4n`
for `PseudoTransient`, `n` being continuation steps, pinned by
`a_steady_solve_spends_the_physics_sweeps_it_has_to_and_no_others`. The two
fixed sweeps are `assignSigmaFromFlux` building `sigma` from the initial condition and
the merit function's `||F||` at the initial state; each step is then KINSOL's
residual at both ends plus one Jacobian, and a step at *finite* `dt` costs a
fourth. Two properties keep it there, and both are the kind that would be lost
silently, since a duplicate sweep changes no answer and only shows up on the
bill of a case whose flux is expensive:

* **`setInitialConditions` returns early on a steady solve**, before solving the
  initial `du/dt` out of the u row. That derivative reaches nobody there --
  `solveSteadyState` damps through its own zeroed `ptcDYdt`, and on convergence
  it overwrites `dYdt` with zero, since the defining property of the answer is
  that `dy/dt` vanishes. The gate is `solvesForSteadyState()`, so `TimeMarch`
  keeps it: that path reaches a steady state through IDA, which wants a
  consistent `y'` at `t0` like any transient.
* **`steadyResidual` records its own norm when `dt` is infinite**, and the loop
  reads that instead of calling `steadyNorm()` again. At `dt = inf` the damping
  term is identically zero, so the function KINSOL evaluates *is* the steady
  residual, at the same state -- it is recorded rather than recomputed so the
  number is bit for bit what `steadyNorm()` would have returned, which is what
  keeps the SER schedule and every run's step sequence unchanged. A stamp
  counter guards it: a `KINSol` that made no successful steady-mode evaluation
  leaves the stamp where the loop's snapshot found it, and the loop evaluates
  for itself. Never consulted at finite `dt`, where the damped residual is a
  different function and any small enough `dt` makes it small.

**All of the above is the `SteadyStateTest = "Residual"` path; the default,
`"NewtonStep"`, is a second loop** (`solveSteadyStateNewtonStep`, `SteadyState.cpp`)
that `solveSteadyState` dispatches to before touching KINSOL. A test of the KINSOL
path's mechanics -- its sweep budget, its counters, the ||F||-based rejection --
must therefore name `Residual`, as the ones in `SolverLifecycleTests.cpp` do.
It is IDA's corrector test,
`ss * ||J0^-1 F||_WRMS(ewt) <= SteadyStateStepTolerance`, on the undamped Newton
correction, with `SUNNonlinSol_Newton` as the inner solver because KINSOL has no
hook for a convergence test of the caller's own. Its budget is `1 + n` flux
sweeps and `n` derivative sweeps over `n` Newton iterations in `Newton` mode,
pinned by `a_newton_step_solve_spends_one_flux_and_one_derivative_sweep_per_iteration`;
no merit evaluation exists to be duplicated. A damped continuation step is a
single Newton iteration, accepted as it stands (Kelley and Keyes), halved when
its correction reverses the last one -- the signature of a kink in the flux, which
no `dt` damps because sigma and q are algebraic -- and only the undamped solve
that ends the run is iterated and tested. Because a damped step is accepted
before its result's residual is evaluated, the loop keeps where the last one
started (`nsLastGood`) and undoes it when the next step finds no finite
residual there or the case throws there; retrying in place evaluates the same
residual at any `dt`, and is what it used to do
(`a_damped_step_onto_a_state_with_no_residual_is_undone`). A step whose result
breaches a variable's bound is not taken in the first place: `steadyNewtonSolve`
checks the result before acceptance, puts `Y` back and returns it unconverged
(`nlsBoundRejected`, per step, not carried), so the undo is never needed for a
bound -- relying on it costs 14 continuation steps on the saturating-sink
fixture where checking first costs 11 (see "Bounds" below). Everything it carries
between steps (`ptcStep`, `nsFprev`, `nsNextUndampedDt`, `nsUndampedNext`,
`nsLambda`, `nsCalmSteps`, `nsHaveDprev`, the vector `nlsDprev` and the undo
state `nsLastGood`, `nsHaveLastGood`, `nsLastGoodDt`, `nsLastGoodFprev`) is a member, so a
sliced solve resumes bit for bit, and `a_sliced_newton_step_solve_resumes_exactly`
pins that at zero tolerance.
`docs/superpowers/specs/2026-10-12-kinsol-convergence-test-hook-design.md` is the
upstream KINSOL change that would let this path return to KINSOL.

**`SteadyStateTest = "Objective"` is the same loop with a different test**: the
undamped solve stops when, for every objective, `|z^T F|` -- the algebraic error
in G -- is below the algebraic share of `ObjectiveTolerance` (`ObjectiveBudget`,
with `ObjectiveAbsoluteTolerance` as the floor). **It makes no adjoint solve.**
Since `J^T z = dG/dy`, `z^T F = (dG/dy) . J^-1 F`, and `J^-1 F` is the Newton
correction the iteration has just computed from the same build; an adjoint solve
per iteration measured 36-55% slower for the same number to 1e-15
(`the_estimate_is_the_adjoint_one` pins the agreement). The estimate is trusted
from the second iteration once the corrections contract, and at the first only
when that correction is within one error-weight unit. A tolerance the solve
cannot resolve returns `SteadyOutcome::Stalled` rather than spinning. It controls
**only the named objectives** -- anything else may be less converged than
`NewtonStep` would leave it -- and it needs `solveAdjoint`. The objective keys
are read by this test and by `AdaptationTarget = "Objective"`, and refused under
neither rather than ignored. `ObjectiveSteadyTests.cpp`
pins its threshold, its sweep budget and exact resumption of a sliced solve.

**The residual at the initial state is not one of the removable ones**, despite
duplicating KINSOL's first evaluation: it is also the already-converged test,
the early return that makes a warm start cost one sweep rather than a Newton
solve. And KINSOL offers no way to hand it a residual it did not compute, so
three sweeps -- two residuals and a Jacobian -- is the floor for a Newton method
on a problem it does not know is linear. `PERFORMANCE.md` has the comparison
against a direct solve, which pays one.

Every SUNDIALS handle is a member, not a local, so those three can be split.
`ctx` is the exception: it belongs to the `SystemSolver`, not to a run, and
`destroySundials` must not touch it.

**IDA's error weights are `ErrorWeights = "AlgebraicMax"` by default, not
pointwise**, and that is a measurement (`docs/running.rst`, "Error weights", has
the table). `getErrorWeights` gives every unknown `1/(rtol |y_i| + tau_i)`;
the default floors `tau` for sigma, q and aux at `rtol` times the variable's
largest magnitude on the grid, where `Pointwise` uses `atol` everywhere. Under
`Pointwise`, sigma and q next to a Dirichlet wall -- crowded Chebyshev nodes, a
stiff diffusive mode, backward Euler lagging its slow manifold by ~h dg/dt --
were held to ~atol absolutely, and IDA read that lag as local error that jumps
when h doubles: an order-one limit cycle, ~25000 steps for ~200, on the coupled
theta pinch, under *both* field solves and at *any* FieldSolveTolerance. Which
runs fell in was set by round-off, so it showed up as a CI leg timing out on
one compiler and BLAS and not another -- and a green run proved nothing. The
weights are also the norm of IDA's Newton test, the field sweep's stopping test
and the NewtonStep steady test, so a change here moves all four.
`SuppressAlgebraicError` is separate and composes with any scheme. **It is on by
default for a run with a field** -- a `FieldModel` or an `EquilibriumModel` --
and off otherwise; the config key is a `std::optional` read by presence and the
solver resolves it (`suppressesAlgebraicError`), since only the solver knows by
`initialize()` whether a field is attached. With the algebraic rows in IDA's
error test the coupled theta pinch falls into an order-2 trap or does not as
round-off decides (149-290 steps over a +-8% tolerance sweep, 564 on one CI
runner); suppressed it takes 99-101 at every tolerance. Without a field the
trade goes the other way: its error stops following the tolerance on the
nonlinear-flux configs, and a restart reads `sigma` and `q` back from the file,
so `LinearDiffusion`'s restarted `q` lands 100x further from the uninterrupted
run. `docs/running.rst` has the tables.

**The three can be run again on the same object**, and a reused solver gives the
same answer as a fresh one *bit for bit*. That is pinned by
`a_second_integration_on_one_solver_matches_a_fresh_one`, at exactly zero
tolerance, and the tolerance is the point: the last defect here left the second
run completing, plausible, and wrong in the eleventh digit. Anything that reuses
a solver — a `PyRunner` that stopped rebuilding one, an optimisation driver — is
resting on that test, so do not relax it to something approximate. Note that
`initialize` skips `initialiseMatrices` when `initialised` is already set, so
anything that function computes *once* must either be genuinely run-independent or
be refreshed per run; getting that wrong is what broke reuse before (see the
`RF_cellwise` trap below).

IDA is handed a **custom `SUNLinearSolver`** (`SunLinSolWrapper`) plus a
**deliberately empty `SUNMatrix`** (`SunMatrixWrapper`) whose only job is to
convince IDA it has a matrix-based direct solver; the Jacobian is never
assembled.

* `SystemSolver::residual` — evaluates the whole residual. Does **not** write the
  Dirichlet boundary rows; those constraints are imposed inside the linear solve,
  so a finite-differenced Jacobian is rank-deficient by exactly the number of
  Dirichlet boundaries.
* `SystemSolver::updateMatricesForJacSolve` — builds and factorises the per-cell
  `MX` blocks from `Matrices.cpp`.
* `SystemSolver::solveHDGJac` — static condensation onto `lambda`, then
  back-substitution.
* `SystemSolver::solveJacEq` — wraps that in a bordered elimination for the
  global scalars: a Schur complement `(N + W^T A^-1 V) mu = s - W^T A^-1 r`,
  then back-substitution. It costs `nScalars + 1` transport solves. **It never
  inverts `N` on its own, and must not.** A differential scalar whose row reads
  itself only through its own `d/dt` (an integral controller's `dH/dt - E`)
  has `alpha` on its diagonal of `N` and nothing else, so `N` is exactly
  singular at an undamped steady step and nearly so at a large pseudo-time
  step, while the bordered system stays well posed. A Woodbury form, which
  inverts `N`, returns NaN there, and the NewtonStep test then never passes.
  `the_bordered_solve_does_not_invert_n_on_its_own` is the guard.

Because the Jacobian is never formed, **an error in it does not produce a wrong
answer — only slow Newton convergence**. That is why several defects in this area
survived a passing regression suite for months, and why the tests that matter here
are `SolveJacTests.cpp` (finite-difference the residual, require `J dy = g`) and
`MMSConvergenceTests.cpp` (observed order of accuracy).

**When IDA does give up, get its own account of the step before theorising.**
SUNDIALS is built here with `SUNDIALS_LOGGING_LEVEL 4`, and `SUNContext_Create`
builds its logger from the environment (`sundials_context.c` calls
`SUNLogger_CreateFromEnv`), so

```sh
SUNLOGGER_INFO_FILENAME=/tmp/ida-info.log SUNLOGGER_DEBUG_FILENAME=/tmp/ida-debug.log build/MaNTA foo.conf
```

yields IDA's per-attempt record — step size, order, `dsm`, and whether the attempt
died in the error test or the nonlinear solve — for no code change at all. Write it
to a file rather than to `stderr` if a test is running, because `CapturedOutput`
redirects the standard descriptors.

Two return codes worth being able to read without looking them up:

* **`IDA_ERR_FAIL` (-3) on the *first* step means the initial condition violates
  the algebraic constraints.** It takes ten error-test failures in one step attempt
  to produce it, and each one cuts `h`; a local error estimate that will not shrink
  with `h` is the signature of an inconsistent state, when `IDASetSuppressAlg`
  is off and so `sigma`, `q`, `lambda` and `phi` are all in the error test. Look
  at what `IDACalcIC` was given, not at the time loop. A `dsm` that *does* fall
  in proportion to `h` and runs into `MinStepSize` is a different thing: an
  algebraic `y'` that is wrong -- the predictor's error in those rows goes like
  `h |y'|`, first order where the test expects second. `initialize()` solves the
  algebraic `y'` exactly after `IDACalcIC` (below), so look at the case's
  explicit time derivatives: a warning that they disagree with the residual
  means a `d..._dt` hook is missing.
* **`IDA_CONV_FAIL` (-4) from `IDACalcIC`** is the same problem one stage earlier:
  the Newton/linesearch could not reach a consistent state from the guess
  `setInitialConditions` built. The guess is worth suspecting before the solver is.
* **`IDA_ILL_INPUT` (-22) with "tout1 too close to t0" is not about the state at
  all** — it is `initialize` handing `IDACalcIC` the wrong `tout1`. That argument
  is an absolute *time*, "the first value of t at which a solution will be
  requested", and it used to be passed the *interval* `dt0 > 0 ? dt0 : dt`. The
  two agree only at `t0 = 0`, which is where every fixture in the tree starts, so
  `t_initial = delta_t` would make `tout1` land exactly on `t0` and kill the run,
  so it is `t0 + (dt0 > 0 ? dt0 : dt)` — the first time `integrate()` asks for —
  and `initialize_starts_at_a_nonzero_time` pins that. Worth knowing because the
  symptom *looks* like a hard initial condition and is not: it reproduces at every
  tolerance, and a warm start that hits it converges in 3 residual evaluations
  once `tout1` is right.
* **`IDA_LINESEARCH_FAIL` (-13) from `IDACalcIC` means some residual row cannot be
  reduced *at all*, which is usually a declaration error rather than a bad guess.**
  `IDA_YA_YDP_INIT` solves for algebraic *values* and differential *derivatives*,
  so it holds every differential value fixed. A row whose only unknowns are
  differential values is therefore a constant, no Newton direction touches it, and
  the backtracking loop runs to exhaustion. The way to get one is to declare a
  scalar differential whose `ScalarG` contains no time derivative: the constraint
  is then algebraic in a quantity `CalcIC` has frozen. That is exactly what kept
  `python-physics/mirror-plasma`'s voltage controller from ever starting — and the
  C++ `MirrorPlasma` had the same misdeclaration, so neither implementation ever
  ran with `useConstantVoltage`. **Before theorising about the guess, ask which
  unknowns each failing row can actually reach** -- `checkScalarDerivative`
  (`Tests/UnitTests/ScalarDerivativeCheck.hpp`) asks it of every scalar row it is
  handed, through `scalarRowsCalcICCannotReach`. A row reaches CalcIC if it
  touches a `d/dt` of `u` or of a differential scalar, or the value of `sigma`,
  `q`, an aux variable or an algebraic scalar. `ScalarTestLD3`'s `G_0 = E - (M0 - M)`
  did not while E was declared differential; E is a function of `u`, so it is
  algebraic, and the `dE/dt` its controller reads is `-dM/dt`, a `du/dt` term.
  A scalar whose `d/dt` some row wants is not thereby differential. The trap is that the
  residual can be tiny — 4.3e-6 there, just the difference between two quadrature
  rules for the same integral — and still fatal, because irreducible beats small.

### Bounds on a case's variables (`FieldSpec::bound`)

A variable may be declared `VariableBound::Positive` (`u > eps`, eps default 0)
or `NonNegative` (`u >= -eps`, eps default the variable's `AbsoluteTolerance`,
and the physics handed `max(u, 0)`); `manta.Field(bound=manta.Bound.Positive,
bound_epsilon=...)` from Python. `Bounds.cpp` is the whole mechanism and
`docs/running.rst` "Bounded variables" what each solve does. What to know before
touching it:

* **The invariant is "never evaluated, never accepted", and it takes two
  checks per solver.** A residual callback refuses a breaching state as a
  recoverable failure before the physics is called -- `static_residual` (IDA,
  `IDACalcIC`) and `steadyResidual` (KINSOL, the NewtonStep loop) -- and every
  acceptance point checks the result: `steadyNewtonSolve` after forming `Y`;
  the KINSOL loop, which also turns `KIN_REPTD_SYSFUNC_ERR` into a rejected step
  *only* when the bound count moved during that call (otherwise it stays the
  fatal error it always was); and IDA through `idaBoundedNLS`, SUNDIALS' Newton
  wrapped so a converged corrector whose `y0 + ycor` breaches is
  `SUN_NLS_CONV_RECVR`. IDA never evaluates its converged corrector, so the
  residual check alone cannot cover it -- though in every time-march fixture in
  `VariableBoundTests.cpp` the residual callback refuses the breaching iterate
  first and the wrapper never fires in a run, which is why it is tested directly
  (`the_corrector_is_checked_before_ida_accepts_it`).
* **`IDASetConstraints` is deliberately not used**, and `Solver.cpp`'s
  `constraints` vector is allocated and never handed to IDA. IDA's constraints
  bound only at zero, check the coefficients rather than the `u*` the
  superconvergent scheme evaluates, and *project* a small violation (one within
  the Newton tolerance) onto zero, or to `0.2 (rtol |y| + atol)` above it for a
  strict bound, rather than refuse it: the run carries on from a state nobody
  computed, which is what refusing exists to avoid.
* **Checked where the physics reads u**: the k+1 basis-node coefficients, or
  `u* = B11 q + B12 u` at the star nodes, formed in `boundViolation` itself
  rather than through `postprocessor->computeUStar`, whose cache the residual and
  the output own. `BoundCheck = "WholeCell"` adds the exact minimum of each
  cell's interpolant of those values (`util/PolynomialMinimum.hpp`: endpoints
  plus the real parts of the derivative's colleague-matrix eigenvalues, clipped
  into the cell, which can only add candidates, never miss one).
* **The clamp lives in `physicsNodesAt`, with its derivative beside every
  `ComputePhysicsDerivatives` on those nodes.** `zeroClampedDerivatives` runs in
  `evaluatePhysicsDerivatives` and `adjointDerivativesAt`; the scalar coupling
  (`evaluateScalarCoupling`) reads the same clamped nodes, and needs no zeroing,
  dS/dmu being no derivative in a clamped variable. A new derivative
  site on physics nodes needs the same call, or its Jacobian is that of an
  unclamped residual -- `the_clamp_jacobian_matches_a_finite_difference_of_its_residual`
  goes from 1.7e-10 to 3e-2 without it. The objective's two evaluations pass
  `clamp = false`: an objective reads the state as it is, as `GFn` does.
  `clampedVars` is filled in the *constructor*, so the discretisation
  estimate's `enrichedSolver`, which never initialises, clamps too.
  `NonNegative` is refused with `tauScaling = "Diffusive"` (`resolveBounds`): the
  face kappa and the nodal `d tau / dy` differencing do not see the clamp.
* **Inert when unused, checked by `cmp`.** Every entry point returns on an
  empty `boundedVars` / `clampedVars`, and no wrapper is attached. Re-run the
  regression-config byte comparison after touching any of it.

### Parallelism (`MANTA_OPENMP`, off by default)

**Every `#pragma omp` in the tree is inside `util/ParallelFor.hpp`.** Nothing
else may write one, and nothing else may thread either: the build defines
`EIGEN_DONT_PARALLELIZE` (`cmake/MantaDependencies.cmake`, and `manta.pc`), so
Eigen does not thread its matrix products under `-fopenmp` the way it would by
default. BLAS threading is the one exception, and it is the BLAS's, below.
`manta::parallel_for(n, body, grain)` is the only entry point, and it exists
because three properties were needed at all eight sites and present at none of
them.

**Exceptions.** A physics hook throwing is *supported*: `static_residual`
catches it, prints, and returns 1, which IDA treats as recoverable and retries
with a smaller step. It is also how a Python case's exception reaches the
solver. An exception that escapes an OpenMP structured block does not
propagate — gcc's outlined function has no handler above it, so
`__cxa_call_terminate` aborts the process. With the bare pragmas this replaced,
`MANTA_OPENMP=ON` **aborted the unit suite**:

```
__cxa_call_terminate / __cxa_throw
ThrowingDiffusion::SigmaFn(...)
TransportSystem::SigmaFn(...) [clone ._omp_fn.0]
libgomp.so.1
```

Note how it hid: run that test alone and the throwing iteration lands on the
master thread, where the exception *can* reach the handler, and it passes. It
takes a worker thread to kill the process. `parallel_for` catches per iteration,
keeps the first exception, and rethrows on the calling thread.
`utility_tests/an_exception_from_the_body_reaches_the_caller` pins it, and throws
from the *last* index for that reason.

**A trip-count floor**, because forking a team for a handful of iterations costs
more than it saves and the fixtures here are 3–10 cells. The two grains differ by
16x on purpose: `TransportSystem::physicsGrain` is 64 because an iteration is one
pointwise hook call, `SystemSolver::cellGrain` is 4 because an iteration is a
dense factorisation. A single value cannot serve both — a floor of 32 on the cell
loops would have turned off the *only* regime where threading actually pays.

**Only the solver's cell loops are threaded. The physics is never threaded, and
that is a policy rather than an omission.** The default batched wrappers in
`TransportSystem.hpp` — the fallback for a case that supplies only pointwise
hooks — are plain serial loops. A case that has not provided a batched
implementation is assumed to have a reason, and threading its hooks would call
arbitrary case code concurrently on one instance, which nothing here can check
and the case never agreed to. A case that *wants* parallel physics overrides the
batched level, which is what those methods are virtual for.

For a Python case the rule is not merely prudent but load-bearing. Every
pointwise trampoline in `PyTransportSystem` takes the GIL, so N threads serialise
on it and pay a lock handoff *per point*. Measured: with the wrappers threaded,
`MANTA_OPENMP=ON` at four threads took the Python suite from ~110 s to **over
1500 s, where it hit ctest's timeout without finishing** — a floor of 13.6x
slower, not a failure to speed up. It reached CI as a red required leg. With the
wrappers serial the same suite is **109.6 s at `OMP_NUM_THREADS=4`**, i.e. back
to indistinguishable from serial. The vectorised path was always right:
`PyTransportSystem::ComputePhysics` takes the GIL *once* for the whole grid, and
`manta.jax` goes through it.

Parallel, then: the per-cell factorisation in `updateMatricesForJacSolve`, the
per-cell solves in `solveHDGJac`, and both back-substitutions. Serial, each
saying so at the site: anything accumulating into `K_global` or `F`, because
**lambda lives on cell faces** so neighbours share the block they write; and the
adjoint's matrix build, which grows `adjoint_CEBlocks`/`adjoint_CGBlocks` with
`emplace_back` and runs once per run rather than once per Newton iteration.

**Nothing under a parallel loop calls into a physics case any more, and getting
there found real waste.** `assembleCellMatrix` — which *is* inside the threaded
cell loop — built its `X` block by integrating `alphaValue * aFn` through a
30-point Gauss rule per entry, per variable, per cell, on every Jacobian build.
`aFn` is a pointwise hook and `PyTransportSystem` overrides it with
`PYBIND11_OVERRIDE`, so a Python case's `aFn` was being called from OpenMP worker
threads, taking the GIL per quadrature point. But `initialiseMatrices` already
stores exactly that matrix unweighted in `XMats`, `MassMatrix` is linear in its
weight, and `aFn` takes no time argument — so `alphaValue * XMats[i]` is the same
quantity for none of the work. Removing the recomputation is worth **24-32%** on
its own:

| | before | after |
|---|---|---|
| k=3, 400 cells | 555 ms | 395 ms |
| k=4, 200 cells | 2147 ms | 1624 ms |
| k=8, 50 cells | 1226 ms | 828 ms |
| k=10, 20 cells | 755 ms | 512 ms |

The general point is worth more than the number: a quantity that depends on
neither the state nor the time was being rebuilt once per Newton iteration
because the assembly that needed it was written in terms of the hook rather than
in terms of the thing already derived from the hook.

**What threading is worth**, with all of the above in place. `MKL_NUM_THREADS=1`,
best of 3:

| | 1 thread | 4 threads |
|---|---|---|
| k=3, 400 cells | 482 ms | 371 ms (1.30x) |
| k=4, 200 cells | 2007 ms | 1235 ms (1.63x) |
| k=8, 50 cells | 1183 ms | 687 ms (1.72x) |
| k=10, 20 cells | 676 ms | **379 ms (1.78x)** |

Note that taking the physics *out* of the parallel region cost nothing and helped
everywhere: every absolute time above improved, the single-thread baselines
included, because `parallel_for` was charging its own overhead — an atomic flag, a
try/catch, an `exception_ptr` — on loops whose bodies were a single hook call.

**Threading changes no answers, and that is checkable rather than hoped for.**
There is no reduction anywhere in `parallel_for` — every iteration writes its own
slot — so the arithmetic is the same operations in the same order whatever the
team size. Verified the way `CLAUDE.md` verifies this class of claim elsewhere:
the k=10 case run by the serial build and by the OpenMP build at four threads
gives **byte-identical `.nc` and `.restart.nc`**, not merely agreement at the
regression suite's 5e-3. Re-run that after touching `util/ParallelFor.hpp` or any
loop that goes through it; the regression tolerance is far too loose to see a
change of this kind. It is also the sharp contrast with BLAS threading below,
which *does* move the last bits.

Both suites pass under `MANTA_OPENMP=ON` at `OMP_NUM_THREADS=6`, and the unit
suite is *faster* that way — 16.1 s against 26.5 s serial, because
`MMSConvergenceTests` runs at exactly the high degrees where this pays.

**Oversubscription is not a mild loss here — it is a 2x regression.** Eight
threads on 20 cells costs 1963 ms against 528 at four, and eight on 200 cells
costs 33359 against 16399 at one. Cap `OMP_NUM_THREADS` near the cell count and
well below the core count; there is no `num_threads` clause in `parallel_for`
doing it for you.

**Building with OpenMP silently turns on BLAS threading, and that changes
answers.** `-fopenmp` loads `libgomp`, which is enough for a dispatching BLAS to
start threading itself — on the development box `libblas.so.3` is
`libmkl_rt.so`, and with `OMP_NUM_THREADS=6` the multithreaded MKL changed
`dgemm` reduction order enough that `afn_tests/the_jacobian_agrees_with_the_
residual_for_a_nonunit_coefficient` failed with `IDACalcIC could not complete`.
**That test parallelises none of MaNTA's own loops** — `nCells = 3` is below
`cellGrain` and its 12 physics points are below `physicsGrain` — which is what
makes the attribution certain, and it was confirmed by separating the two
variables: `OMP_NUM_THREADS=6 MKL_NUM_THREADS=1` passes, `OMP_NUM_THREADS=1
MKL_NUM_THREADS=4` fails. Set `MKL_NUM_THREADS` (or `OPENBLAS_NUM_THREADS`)
explicitly whenever `OMP_NUM_THREADS` is set, and note the two want opposite
things: BLAS threading is the *only* thing that helps the k=4 case (1.39x) and it
hurts the k=10 one (1.7x slower).

**Nothing in CI builds with `MANTA_OPENMP=ON`**, which is why all of the above
survived to be found by hand. The `utility_tests` cases are the guard, but they
only bite in a build that sets it.

### The trace solve (`util/BandedMatrix.hpp`)

Static condensation leaves a matrix on the cell faces, `K_global`, and
`solveHDGJac` factorises it on **every Newton iteration**. It used to be a dense
`Eigen::FullPivLU` of side `nVars * (nCells + 1)` — O(nCells^3) in the one
quantity the method exists to make O(nCells) — and it was **91% of a 400-cell
k=3 run and 73% of a 200-cell k=4 one**. It is now a banded LU with partial
pivoting: `dgbtrf`/`dgbtrs` when a LAPACK was found, an equivalent built-in when
not. Measured 9.4x and 7.6x on those two cases; `TODO` has the table and the
per-phase numbers behind it.

**It is banded only in an ordering the solution vector does not use.** Lambda is
laid out `var * (nCells + 1) + node`, and in that order two nodes of different
variables sit `nCells + 1` apart — a full-width matrix. Indexed `(node, var)`
instead, cell `i` touches only nodes `i` and `i+1`, so the bandwidth is
`2 * nVars - 1` either side. The band form therefore carries **its own ordering**
and the solve gathers into it and scatters back (`toTraceMajor` /
`fromTraceMajor`). That is deliberate and worth preserving: the DOF layout, the
restart format, `DGSoln::Map` and the pybind11 casters are all untouched, and the
permutation is O(n) against a solve that is now O(n * band^2).

**`K_global` is singular, and the dense decomposition was hiding it.** A
Dirichlet end sets `Hvar`'s diagonal to zero (`initialiseMatrices`) and nothing
else writes that trace DOF, so the row *and* the column are identically zero —
the same rank deficiency `CLAUDE.md` already records for the finite-differenced
Jacobian, here in the operator itself. `FullPivLU` returns the particular
solution with the free components zeroed, which is the right answer arrived at by
accident; a banded LU has no such behaviour to fall back on and reports the zero
pivot. So `imposeDirichletTraceRows` writes the constraint down — identity on the
row, zero on the right-hand side, which is correct because `delta lambda = 0` at
a face already sitting at `g_D(t)`. Measured rank 3/5 and 4/6 on the fixture
solves, with the banded answer matching the dense one to 2.7e-15. **If you touch
the boundary assembly, that identity is load-bearing**: without it the solver
throws on the first step rather than degrading quietly, which is the one mercy
here.

**The singular-matrix report is a `throw`, and it needed a catch that was not
there.** `SunLinSolWrapper::Solve` is a SUNDIALS C callback — it reaches
`solveJacEq` through a function pointer — so an escaping exception is undefined
behaviour, exactly the hazard `static_residual` was written to close. It now has
the same try/catch, returning 1, which IDA treats as a recoverable linear-solver
failure and responds to by cutting the step and re-forming the Jacobian. Worth
knowing that this closes a **pre-existing** hole too: `solveJacEq` allocates, so a
`bad_alloc` — or anything a field model threw — was already unwinding through C
frames before any of this.

**This changes answers at round-off, unlike the OpenMP work.** A different
factorisation moves the last bits and IDA's step sequence follows, so byte
comparison is the wrong check — measured worst relative difference in the netCDF
output is 4.2e-13 at k=3 and 2.7e-11 at k=10, against run tolerances of 1e-8 and
1e-6. Contrast the threading, which is byte-identical because it is the same
operations in the same order. Know which kind of change you are making before
choosing the check.

**LAPACK is optional and pinned to the BLAS's vendor, and the reason is the
dlopen trap.** `cmake/MantaDependencies.cmake` asks `FindLAPACK` for whatever
vendor the BLAS actually resolved to, copies `LAPACK_LIBRARIES` **out by value**,
and links the paths rather than `LAPACK::LAPACK`. That last part was measured, not
guessed: CMake's `FindLAPACK` creates the imported target under
`if(NOT TARGET LAPACK::LAPACK)` but sets `INTERFACE_LINK_LIBRARIES` on it
*outside* that guard, so `SUNDIALSConfig.cmake`'s `find_dependency(LAPACK)` a few
lines later **rewrites the contents of the target this project already linked**.
On the development box that put `libmkl_gf_lp64 + libmkl_gnu_thread +
libmkl_core + libgomp` — the layered link that is unsafe to `dlopen`, and the one
the BLAS block exists to avoid — onto the link line of `libmanta` and the *Python
module*, while an isolated `find_package(LAPACK)` with the same `BLA_VENDOR`
resolved cleanly. It is the BLAS trap one level deeper: not the variable this
time, the target.

The block also `unset`s `LAPACK_LIBRARIES` from the cache before every find. That
is what makes it self-healing: `FindLAPACK` short-circuits on a cached value, and
without the unset a single bad configure is permanent — the poisoned value is
read back, captured and re-pinned forever, and reconfiguring does not clear it.
Verified by poisoning a build directory and watching it recover.

**LAPACK is not faster than the built-in here, and that is expected rather than
disappointing.** Measured within noise on all four benchmarks, the built-in
marginally ahead on three (537 vs 555 ms, 1180 vs 1226, 718 vs 755, 2163 vs
2147). The bands are 1 wide for a single-variable case and 3 for two, so
`dgbtrf`'s blocking has nothing to exploit and its call overhead is comparable to
the arithmetic. LAPACK is preferred because it is the reference implementation
and someone else maintains it — not for speed — and it will start to matter for a
case with many variables, where the band is `2 * nVars - 1`. So do not "optimise"
by dropping the LAPACK path on the strength of these numbers; they say the two
are equivalent at `nVars` of 1 or 2 and nothing about `nVars` of 8.

`utility_tests` exercises **both** the LAPACK path and the built-in one in every
build, whatever the build found, through `factorizeBuiltin`/`solveInPlaceBuiltin`.
Without that the fallback would rot on every box that has LAPACK, which is most
of them — and it is the boxes that do not that need it.

### Configuration

**Every key MaNTA accepts is declared once**, in `ConfigSchema.cpp`: canonical
name, deprecated aliases, type, category, per-reader requiredness, default and a
line of documentation. `build/MaNTA --list-options` prints the table. There used to
be two — `runManta` open-coded ~120 lines of `toml::find_or`, `PyRunner::configure`
carried its own `params` list — and they had drifted: two names for the initial
time (`t_initial`/`tZero`), two defaults for `Absolute_tolerance` (`1e-2` against
`1e-3`), and six keys that existed on one surface only. Nothing reported any of
it, and `docs/configuration.rst` carried a hand-maintained table of the
differences.

The path is `ConfigSource` -> `loadSolverConfig` -> `SolverConfig` -> `makeGrid`
and `applySolverConfig`. `ConfigSource` is the only piece that differs between
the surfaces: `TomlConfigSource` (in `SolverConfig.cpp`) and `DictConfigSource`
(in `PyConfigSource.hpp`). What to know before editing any of it:

* **`ConfigSchema.hpp`, `SolverConfig.hpp` and their `.cpp` files must stay
  pybind11-free.** They link into `MaNTA`, `libmanta.so` and `Tests/UnitTests`.
  `DictConfigSource` is the python-side half and lives in a header `PyRunner.cpp`
  alone includes. Neither header is in `INSTALL_HEADERS`, and neither belongs
  there: an out-of-tree case is handed the parsed `toml::value` and reads its own
  table through toml11, never through the solver's schema.
* **`applySolverConfig` is the single point at which a configuration reaches the
  solver.** That is what stops the two surfaces configuring differently, and it
  is also why a `set*` call dropped from it un-configures *both* at once, where
  the same slip used to cost one. `both_sources_produce_the_same_solver_config`
  compares `SolverConfig`s, not solvers, so it would not notice.
* **`Category` and `Reader` are two different enums.** `Category` says what a key
  *is* (`Solver`, `ProblemSelection`, `FieldSelection`, `Cli`); `Reader` says who is asking
  (`Toml`, `Dict`). Requiredness differs by reader for exactly three keys:
  `t_final` and `TransportSystem` are required of a config file only,
  `OutputFilename` of a dict only — a file falls back to its own stem.
* **Presence, not value, is the signal for `t_final` and `SteadyStateTolerance`**,
  which are `std::optional` in `SolverConfig`. A present `SteadyStateTolerance`
  arms steady-state termination on both surfaces; `run_ss()` arms it regardless,
  falling back to `1e-3`. `Runner.run()` with no argument uses `t_final`, and
  `run(tFinal)` overrides it.
* **An unknown key is an error, with the nearest schema entry suggested.** The
  sweep sees `[configuration]` only — a physics case's own table is read by the
  case and checked against nothing. The three `PythonModule*` keys are in the
  schema as `Category::Cli` purely so the eight config files carrying them are
  not rejected; the solver never reads them. Conversely `TransportSystem` and
  `PhysicsPlugins` are `Category::ProblemSelection` and are an *error* in a dict,
  rather than being accepted and ignored.
* **The geometry source is built in one place, `GeometrySource.cpp`.**
  `FieldModel`, `EquilibriumModel` and `FieldCoupling` are
  `Category::FieldSelection`: read by both surfaces, and turned into a model
  and a coupling by `geometrySourceFromConfig` -- or `geometrySourceFor`, for a
  Python `EquilibriumModel` object -- which runManta and `PyRunner::configure`
  both call, then `attachTo` the solver before `applySolverConfig`. That is
  `applySolverConfig`'s job for these keys, and for the same reason: two copies
  of the coupling choice is how the surfaces would drift.
  `test_a_dict_couples_a_field_exactly_as_a_config_file_does` compares the two
  bit for bit at every tier.
* **Configuration errors propagate.** `loadSolverConfig` throws
  `std::invalid_argument`, which pybind maps to `ValueError` for `manta.run()`;
  `main()` catches it and prints one line for the command line.
  `PyRunner::configure` re-throws it as `std::runtime_error` so that surface goes
  on raising `RuntimeError`, which is what it always has. "Could not start"
  conditions — no such config file, an unknown `TransportSystem`, an unopenable
  restart file — still make `runManta` log and return 1.
* **`UpperCamelCase` is the convention for new configuration keys, and for
  renames of existing ones.** It is what the schema already mostly is — measured
  over `--list-options`, 23 keys are `UpperCamel` against 3 `lowerCamel`
  (`initialTimestep`, `solveAdjoint`, `zeroFlux`), 2 bare lower-case (`restart`,
  `tau`) and the remaining stragglers with underscores. So a new key should be
  `MaxDegreeIncrement`, not `max_degree_increment` or `maxDegreeIncrement`.

  **The rest is not being regularised wholesale.** `delta_t`, `t_initial` and
  `t_final` keep their spellings;
  churning every config file in the tree for no functional gain is a job for
  never. What is regularised is a group of keys that is being *changed anyway* —
  the grid keys went `Grid_size` → `GridSize`, `Lower_boundary` →
  `LowerBoundary`, `Polynomial_degree` → `PolynomialDegree` and so on alongside
  the graded-mesh work, since editing them for another reason is the one moment
  the rename is free, and `Absolute_tolerance` and `Relative_tolerance` →
  `AbsoluteTolerance` and `RelativeTolerance`, as a pair.

  **A rename is a deprecated alias, never a removal.** The schema's `aliases`
  field is what makes that a one-line change: `presentSpelling` warns when the
  old name is used, and refuses a config that gives both. So every existing
  `.conf` and every `Runner.configure` dict in and out of the tree keeps working
  untouched, which is what kept the grid rename from touching 35 Python files.
  Grep `--list-options` before adding a key, because a rename that forgets the
  alias is silent for anyone whose config predates it.

### Superconvergence (`Superconvergent = true`)

MaNTA *is* an interpolatory HDG method: `residual` evaluates `SigmaFn`, `Sources`
and `AuxG` at the `k+1` nodes of the degree-`k` nodal basis and applies
`InterpolateOntoBasis`, i.e. `I_h F(u_h)` with `I_h` mapping into `W_h = P_k`.
`Matrices.cpp` cites arXiv:1811.09667 for the Jacobian form, which is exactly the
paper that method comes from. Its two sequels (`refs/SuperconvergentHDG-I/II.pdf`, indexed with their dois in
`refs/Refs.md`; the PDFs are gitignored, so fetch them if you need them)
exist because that scheme loses the `k+2` superconvergence of the postprocessed
solution, and paper I's fix is what the flag implements.

`Postprocessing.{hpp,cpp}` reconstructs `u* ∈ P_{k+1}` per cell from `(u_h, q_h)`
by the local Neumann problem of paper I eq. (7) — sign-flipped, because MaNTA
carries `q = +d_x u` and the paper `q = -grad u`. Eliminating the Lagrange
multiplier gives `gamma = B11 alpha_q + B12 beta_u`, so the per-cell operators are
built once in `initialiseMatrices` and reused. Two more come with them:
`V = [phi_j(x_m)]` samples a `P_k` field at the `k+2` star nodes, and
`A9 = [(chi_m, phi_i)]` projects a `P_{k+1}` interpolant onto the `P_k` test
space, replacing the mass matrix `InterpolateOntoBasis` applies.

With the flag on, the physics is evaluated on the star nodes with `u*` in place of
`u_h`, and every Jacobian block gains a chain factor
(`SystemSolver::accumulateStarBlocks`):

```
d/d(u coeffs)     = A9 diag(dX/du) B12
d/d(q coeffs)     = A9 [ diag(dX/dq) V + diag(dX/du) B11 ]
d/d(sigma, phi)   = A9 diag(dX/dZ) V
```

`diag(dX/du) B11` in the `q` column is the only new coupling: `u*` depends on the
cell's `q` as well as its `u`. Every block stays `(k+1)x(k+1)` and `u*` is
cell-local, so **the DOF layout, `MX`, `solveHDGJac`, `solveJacEq`, the restart
format and the pybind11 casters are all untouched.** `ComputePhysics` loops over
`states.size()`, so no physics case — C++, Python or JAX — needs changing to be
evaluated at `k+2` points instead of `k+1`.

The reconstruction is built for every run with `k >= 1` regardless of the flag, so
`u_star` is always in the netCDF output and the `.dat` files; the flag controls
only whether the *method* uses it. `Tests/README.md` has the measured orders and
the list of what is not covered.

### Stabilisation (`tauScaling`)

`tau` enters five places — the `D`, `E`, `G`, `H` blocks and the `tau g_D`
Dirichlet term in `RF_cellwise` — and **all of them are written by
`assembleTauBlocks`**, reached through `applyResidualTau` (the residual's copies)
and `applyJacobianTau` (the `MBlocks`/`CEBlocks`/`CG_cellwise` parts and
`H_jac_cellwise`). `initialiseMatrices` calls both with the constant, with the
arithmetic in its original order: a `Constant` run is **byte-identical** to the
tree before the split, checked by `cmp` over every regression config's `.nc` and
`.restart.nc`. Re-run that check after touching `assembleTauBlocks`.

Under `Diffusive`, `faceTau` evaluates `tau * (kappa/h + floor * max kappa/h)`
per face, one-sided. `TauKappa` says where `kappa` comes from:

* **`Nodal` (the default)** — `nodalKappaOverH` takes the cell's `d sigma_hat /
  d q` at the physics nodes and extrapolates each cell's interpolant of it to its
  two faces; where the line goes non-positive and every node is positive it
  extrapolates `log kappa` instead, and where a node is non-positive the face
  gets the floor alone. It evaluates the case nowhere the residual does not.
* **`Face`** — `faceStates` builds the state at each face from the trace (the
  Dirichlet datum at a Dirichlet end) and the cell's own one-sided `q`, and
  `faceKappaOverH` makes one batched `ComputePhysicsDerivatives` on the `2 nCells`
  faces.

The residual applies tau at *its* state, the Jacobian build at `yJac` — which is
why `H` is split into `H_cellwise` and `H_jac_cellwise`: it is the one tau block
both read directly, and `solveHDGJac` reads it at *solve* time, long after the
residuals of a Newton iteration have overwritten the residual's copy.

Under `tauUpdate = Residual` the Jacobian carries `d tau / dy` in the blocks
`applyJacobianTau` rewrites, by a forward difference per component of the state
kappa is read from, every point perturbed in one batched call. `faceTauJacobian`
differences the face state, so `1 + 3 nVars + nAux` face calls per build, and
reaches `u` through `lambda`. `nodalTauJacobian` differences the nodal state —
only `3 nVars + nAux` calls, since kappa itself comes off the build's own
derivatives — and chains it onto the cell's coefficients, so nodal tau has no
`lambda` column at all; under `Superconvergent` the `u` component goes through
`B12` *and* `B11`, `u*` reading `q`. What both leave out is the floor's
grid-maximum term, and `LocalTauTests.cpp` shows that is *all* they leave out —
the mismatch against a finite-differenced residual falls from 3e-7 to 1e-9 when
the floor is taken to 1e-9. `the_nodal_dtau_dy_is_chained_through_every_component`
covers `u`/`q`, aux and the log branch with and without `Superconvergent`;
dropping the `B11` path moves it from 1e-8 to 3e-3, dropping the aux path to 5e-2.

Under `ContinuationStep` the continuation loop sets `tau` (`freezeTauAt`), the
residual and the Jacobian leave it alone, and `steadyNorm` refreshes it before
measuring convergence; a transient run is refused in `initialize()`. Under
`Face` the refresh evaluates the faces at the current state. Under `Nodal` it
reads `jacobianKappaOverH`, which every Jacobian build fills from the derivatives
it has just taken — so a held nodal tau costs no evaluation at all, at the price
of lagging the state by however many Newton iterations ago that build was. Before
a run's first build there is none, and `freezeTauAt` evaluates once; the flag is
cleared in the unconditional part of `initialize()`, which is what keeps a reused
solver from starting on the previous run's kappa (the `RF_cellwise` trap again).
`JacobianBuild` is `ContinuationStep` plus a refresh in each Jacobian build
(`tauRefreshedPerJacobian`), so tau is fixed across the Newton iterations sharing
a Jacobian; KINSOL evaluated the residual before the rebuild with the old tau, so
that step is lagged and costs Newton iterations.

Measured cost on the wall layer, against a constant tau, `Nodal` / `Face`:
`Residual` 2.6-2.8x / 1.6-1.7x — nodal pays `N(k+1)` points per residual against
`2N`, though the same number of *calls*; `ContinuationStep` 1.01-1.13x /
1.06-1.15x; `JacobianBuild` 1.04-1.31x / 1.27-1.49x. Answers agree to 2% in `u`.
On Shestakov's degenerate flux `Face` under `Residual` converged to a wrong steady
state in three runs of twelve and `Nodal` in none, and at a zero Dirichlet value
the face evaluation is a 0/0 that `Nodal` never makes. `docs/formulation.rst`
has the tables. `ContinuationStep` is a fixed-point iteration on tau that
pseudo-time cannot damp (tau reads `q`, and under `Face` `lambda`, which are
algebraic); it stalled once, under the default Jacobian reuse, and not with
`NewtonJacobianReuse = 1`. The adjoint would carry neither, so
`applySolverConfig` refuses `Diffusive` with `solveAdjoint`.

### Non-owning state views

`DGSoln` / `DGApprox` are **`Eigen::Map` views over memory SUNDIALS owns**, not
containers. `SystemSolver::y` maps the `N_Vector` that `initialize` allocates and
`destroySundials` frees, so it dangles after a run; `yJac`/`dydtJac` own their
memory (`yJacMem`) and are what outlives the solve. Anything reading "the
solution" after a run must use `yJac`. `initialize` seeds it with the initial
condition, so it is also valid *before* `integrate` — which matters now that a
caller can stop between the two.

`DGSolnImpl` holds its basis **by value** (`const BasisType Basis`), so
`getBasis()` returns a reference into the `DGSoln`, not into a shared singleton.
Binding that to a reference which outlives the owning object is a use-after-free;
`SystemSolverTests.cpp` did it for years and only started failing when an
unrelated new test file changed the allocation pattern.

### Physics cases

`PhysicsCases::map` is a process-global map populated by static-initialisation
side effects: `REGISTER_PHYSICS_HEADER(T)` in the header plus
`REGISTER_PHYSICS_IMPL(T)` in the `.cpp` instantiate a `PhysicsCaseRegister<T>`
whose constructor inserts a factory. Consequences:

* A case only appears if its object file is linked in — nothing references it
  directly, so a missing entry is a link-line problem with no compile error. An
  unknown name now throws from `InstantiateProblem` with the list of what *is*
  registered, rather than returning `nullptr` for every caller to check.
* A **duplicate name throws**. It used to be a bare `map::insert`, so the first
  registration silently won and the second case was unreachable.
* The map is never reset, so tests must use unique throwaway names.
* A case can live **outside this tree**: build it as a shared object against the
  installed headers and name it in the config's `PhysicsPlugins` array, which
  `runManta` dlopens before instantiating. See "Out-of-tree builds" below.

**A case declares itself as data.** `TransportSystem`'s only constructor takes a
`SystemSpec` (`SystemSpec.hpp`): the variables, scalars and aux variables with
their names, descriptions, units, per-end `BoundaryCondition` and the differential
flag. `nVars`/`nScalars`/`nAux` are `const` and derived from it; the spec is
validated in the constructor, so a part-built case cannot exist.

**There are three boundary kinds, and the solver only has two booleans.**
`BoundaryKind` is `Dirichlet | Neumann | Mixed`, and a `BoundaryCondition` carries
the coefficients of `a u + b q + d sigma = c` for the last of them (`c` is what
`LowerBoundary`/`UpperBoundary` returns, so the coefficients are data and only the
datum depends on `t`). But `isLower/isUpperBoundaryDirichlet` are the only
interface `SystemSolver` uses, so **every `!isLowerBoundaryDirichlet(var)` means
"Neumann *or* Mixed"** — ask `lowerBoundaryKind` / `isLowerBoundaryMixed` /
`lowerBoundaryCondition` where the difference matters. In the assembly it usually
does not: `effectiveBoundaryCondition` turns a Neumann end into `b = 1` (or
`d = 1` under `zeroFlux`, which is now the flag's only reader), so both kinds go
through one path. Three properties are load-bearing and easy to lose:

* **Neumann *is* `b = 1`, bit for bit.** `zeroFlux` is `d = 1`. That equivalence
  is what licensed reimplementing the flag, and it was checked by building the
  previous binary and diffing the netCDF output byte for byte, because the
  regression suite compares at 1e-2 and no config sets `zeroFlux` at all.
* **Dirichlet is *not* `a = 1`.** It is an identically zero trace row *and*
  column with the datum substituted into the cell rows; `a = 1` is a weakly
  imposed Dirichlet. `validate()` refuses `b = d = 0` for that reason.
* **`a` goes on the `H` diagonal (the lambda column), carrying the outward
  normal** — `-a` below, `+a` above. The HDG literature imposes a boundary
  condition as a relation between the *numerical flux* and the *trace unknown*
  (`refs/HDG-Helmholtz-Robin.pdf` eq. 2.3), not the interior `u`. A sign error
  here converges at the right rate to the wrong function, so it is pinned by
  closed-form tests at each end separately rather than by an order study.

`docs/physics_interface.rst` has the stability constraint on the signs of `a` and
`b`, which is a real restriction rather than advice: the wrong pairing is
anti-dissipative and the run diverges. This replaced
assigning `nVars` in a constructor body, nine naming virtuals,
`isLower/isUpperBoundaryDirichlet`, `isScalarDifferential`, and a pair of
uninitialised bools the boundary virtuals read. A case whose shape depends on its
config builds the spec in a static helper: `: TransportSystem(buildSpec(config))`.
`numberedFields/Scalars/Aux` produce the placeholder names
`Var0`/`Scalar0`/`AuxVariable0`, and are for a case whose width comes from its
config and so has no names to give — `MatrixDiffusion`, `MatrixDiffusionTest`
and `LinearDiffSourceTest`. Every other case names its variables, and the netCDF
groups take those names, so nothing reads output by `Var0` any more: the
regression harness finds a variable's group by its holding a `u`, and
`LoadDataToSpline` reads back `getVariableName(i)`.

Two layers sit above `TransportSystem`: cases may implement its virtuals
directly, or derive from `AutodiffTransportSystem` and supply `Flux`/`Source` in
terms of `autodiff` types, which then derives every Jacobian entry automatically.
Its constructor is `(config, grid, SystemSpec)`.

**Derivative out-parameters arrive zeroed.** `State` and `GlobalState` zero
themselves on construction, so a hook assigns only its nonzero entries; an
omitted one is zero rather than uninitialised heap. `State`'s vectors are private; reach them
through `u(i)`/`q(i)`/`sigma(i)`/`sigmaHat(i)`/`phi(i)`/`scalar(i)` for an entry,
bounds-checked under `DEBUG`, or the same names with no argument for the whole
vector (`s.u()`), which is what the autodiff layer builds its RealVectors from.

**Every physics hook exists in two forms**: pointwise (`SigmaFn(i, State, x, t)`)
and batched (`SigmaFn(i, GlobalState, positions, t)`). The batched defaults in
`TransportSystem.hpp` are serial loops over the pointwise version, several under
`#pragma omp parallel for`; a case may override either level.

**The solver tells a case where it will evaluate it, and the list has to stay
complete.** `SystemSolver::evaluationPlan()` builds an `EvaluationPlan`
(`EvaluationPlan.hpp`): one site per kind of evaluation, entry point and cadence,
with the exact abscissae, plus the grid and `k`. `initialize()` offers it to the
case in its unconditional part, *before* `initialiseMatrices` -- which calls `aFn`
on a solver's first run -- through `TransportSystem::deliverEvaluationPlan`, which
calls `prepareEvaluation` **only if the plan differs from the last one that
instance was handed**. A case may compile per batch shape against it, so **a
physics call at a point set the plan does not list is a bug, not a fallback**:
`EvaluationPlanTests.cpp` records every call a case is handed across a matrix of
configurations and fails on any outside the plan, and on any announced site never
used. Adding a physics call means adding its site to `evaluationPlan()`. The
`TauFaces` and `TauNodes` sites are keyed off `tauEvaluatesFaces()` and
`tauEvaluatesNodes()` and nothing else, so a change to where tau evaluates is a
one-line change there.

**A plan depends on the discretisation and configuration, never on the run**, and
that is load-bearing: `==` is plain defaulted equality, and "nothing changed" is
what decides whether a case hears anything and whether a reuse is a regrid. So a
site only some runs reach is listed always, with its count an upper bound --
`MassMatrix` (a solver's first run only), `InitialProjection` (cold starts only),
`InitialCondition`'s `sigma` sweep (skipped on a copied restart). Making a
site conditional on `initialised`, the restart state or anything else a run
moves turns every rerun into a spurious regrid.

**A changed plan on an instance that already has one is a regrid, and the case
decides whether it survives one.** `SystemSpec::regrid` is `RegridPolicy::Fixed`
by default (a Python attribute cannot be called `None`) or `InPlace`, which takes
the new plan through `prepareEvaluation`. A `Fixed` case is refused a changed plan
(`deliverEvaluationPlan`, and `PyRunner::configure` for a reconfigured case object)
-- unless an adaptation driver may rebuild it. That is the configuration key
`RebuildPhysicsOnRegrid`, a fallback for cases written before plans:
`PhysicsInstance` (`PhysicsInstance.hpp`) holds the caller's case and adjoint
slots and a registry rebuild function, and `solverFor` builds a probe solver,
compares plans, and if needed destroys the case, re-instantiates it by name for the
new grid, moves the restart state across (`copyRestartFrom`) and re-obtains the
adjoint. Order matters: the previous solver must be gone before `solverFor`,
because a rebuild destroys the case it pointed at, and warm-start restart values
are set *after* `solverFor`. Only runManta and a `Runner` built from a case *name*
can rebuild; the drivers refuse a case that can do neither up front, whenever they
*may* change the plan, before the first solve.
Every C++ case in the tree declares `InPlace`; those holding `xL`/`xR` take them
again from each plan (`AutodiffTransportSystem::prepareEvaluation` for the
autodiff cases), so a case added with grid-dependent state has to do the same or
stay `Fixed`. The rebuild path is reached only by the `Fixed` fixtures in
`EvaluationPlanTests.cpp` and `test_evaluation_plan.py`.

**`PhysicsParallelism` costs a level by its plan, so a plan must be buildable for
any level.** `SystemSolver::evaluationPlanFor(grid, k)` is the plan this solver's
configuration would make elsewhere, and `ParallelFill.hpp` counts its recurring
batched sites in rounds of N to *fill* each level a controller chooses (degree up
to `MaxPolynomialDegree`, past `MaxDegreeIncrement`; graded cells; ladder rungs).
So everything `evaluationPlanFor` reads must be the configuration or its
arguments, never the solver's own grid, k or run state;
`a_plan_for_another_level_is_the_plan_a_solver_there_makes` compares it with a
solver built at that level and is what fails if a site starts reading `y`. The
graded-mesh fill keeps the wall cell and caps the layer's ratio at 1/2 because
`gradedMeshPoints` puts boundaries at `layer * ratio^j`: past 1/2 the wall cell's
neighbour is the narrower of the two.

**`MaxPhysicsBatch` is enforced twice, and the second is the one that cannot be
forgotten.** Every function in `ParallelFill.hpp` that chooses a level takes it as
`maxBatch`, and `runAdaptiveDegree` lowers its ceiling with `degreeCeiling`; then
`initialize()` refuses any plan whose `largestRecurringBatch()` exceeds it,
*before* `deliverEvaluationPlan`, so a new route to a level that forgets the cap
throws instead of handing the case a batch it was promised it would not get.
Keep that check ahead of the delivery. The discretisation estimate's batch at the
enriched nodes is larger than the residual's, and goes through the same check.

### Self-consistent magnetic fields (`FieldModel`)

A `FieldModel` (`FieldModel.hpp`) contributes `nFieldDOF` unknowns `psi`, one
residual row each, and `nGeometry` derived *geometry slots* `g_s(psi, x, t)`.
It follows the physics-case pattern throughout — a validated spec, a
process-global registry with the same two throws, its own toml table, selected
by name from the config. `docs/field_coupling.rst` is the interface document and
`--list-options` prints the five keys; what follows is what neither says.

**The geometry slots are the only channel into the transport physics**, and they
are not unknowns: they are a function of `(psi, x)` evaluated at the physics
nodes and cached per residual, in the same standing as `sigmaHat`. A case reads
them as `State::geom(s)`. Nothing else crosses in either direction.

**`FieldModelSpec` is not `FieldSpec`.** `SystemSpec.hpp` already defines a
global `struct FieldSpec`, the per-transport-variable descriptor bound to Python
as `manta.Field`. Reusing the name compiles every translation unit cleanly and
fails only at link time, as an ODR violation naming neither type. Do not shorten
it back.

**The whole thing is inert when unused, and that is checked by hand rather than
asserted.** `psi` goes *last* in the layout so nothing before it moves, and
every existing config has no field model. The check is to build `main`, run both
binaries over every `Tests/RegressionTests/*.conf` from the same directory and
`cmp` — netCDF files carry no timestamp of their own, so a byte comparison is
legitimate, and the regression suite's 5e-3 is far too loose to see a change of
this kind. Last measured: all 14 `.nc` byte identical; all 14 `.restart.nc`
identical apart from the deliberately added `int nField = 0`. Re-run it after
anything that touches the DOF layout, the residual or the Jacobian solve.

**Which test catches which failure class — the three-way split is the point.**

* A wrong `A1` or `A2` (the coupling Jacobian blocks) costs Newton iterations
  and *nothing else*, because the coupled Jacobian is never assembled. Only
  `FieldJacobianTests.cpp` sees it, by finite-differencing the residual and
  requiring `J dy = g` with `FieldSolve = exact`.
* A wrong coupled *residual* — a sign, a factor — converges at the right rate to
  the wrong function. No Jacobian check sees it; only the closed-form comparison
  in `MMSFieldTests.cpp` does. A 5% error in the field row, not even a sign
  error, drops the `k = 2` orders to 0.26, 0.00, -0.00.
* A wrong *transpose* of either is a silently wrong gradient beside a perfectly
  good `G`, and only `FieldAdjointTests.cpp` sees that. **This is the adjoint
  asymmetry, and it is the same one `dSigma/dPhi` demonstrated**:
  `assembleAdjointOperator` stores `A1^T` and `A2^T` beside `M^T`, so
  a coupling added to `updateMatricesForJacSolve` and not to it degrades a
  forward run's convergence and corrupts a gradient. They are *materialised*
  rather than transposed at each use precisely so a test can zero one and
  require the gradient to go wrong. **The field blocks are the one thing the
  adjoint and forward operators share**: the adjoint writes its `alpha = 0`
  blocks over the forward ones and sets `fieldBlocksHoldAdjoint`, and
  `solveJacEq` puts the forward ones back from `jacobianDerivatives` before its
  next use. Drop that restore and an adjoint solve between two slices of a
  steady solve changes the forward solve;
  `an_adjoint_solve_leaves_the_forward_field_blocks_alone` is what notices.

Two more properties nothing else pins. `resetForRun()` is called from the
**unconditional** part of `initialize()` — not from `initialiseMatrices`, which
`initialize` skips when already initialised: that is the `RF_cellwise` trap, and
a model caching an equilibrium across runs is exactly the shape that falls into
it. `a_coupled_solver_reused_matches_a_fresh_one_bit_for_bit` is the only thing
standing between that and a second run that completes, looks plausible and is
wrong; breaking either the fixture's `resetForRun` or `initialize`'s call to it
moves the answer by 3.2e-4. And `psi_round_trips_through_a_restart` uses a
**differential** field DOF deliberately: `IDA_YA_YDP_INIT` solves for algebraic
*values*, so an algebraic `psi` would be recomputed from the restored transport
state and the case would pass without ever reading `psi` off disk.

**A field can also be a black box: `EquilibriumModel`, `FieldCoupling =
"consistent"`** (tier 0). It adds no unknowns: the
solver holds the last `Equilibrium` as a cache keyed byte for byte on the
solution vector's cell prefix and the time (`equilibriumAt`), solves a new one
only when that changes, warm-starts it from the last, and fills `State::geom`
from it in `evaluateGeometry`. `FieldModelEquilibrium` runs any `FieldModel`
that way -- Newton on its rows alone -- and is what `geometrySourceFromConfig`
attaches for `"consistent"`. Four things are load-bearing. **The cache is dropped in
`initialize()`'s unconditional part**, the `RF_cellwise` trap again: deleting
that moves a reused theta-pinch run by 1.6e-8, and
`a_reused_tier_zero_theta_pinch_solver_matches_a_fresh_one_bit_for_bit` is the
guard (the manufactured field's linear row lands on the same bits from any warm
start, so `equilibrium_tests` alone cannot see it). **`IDACalcIC` runs with its
line search off** at tier 0: the Jacobian carries no coupling, so its Newton
direction need not descend `||F||`, and on the theta pinch at T = 0.9 the line
search fails where full steps converge. **No adjoint** -- refused in
`initialize()` and, for the on-demand paths, in `assembleAdjointOperator`. And
**one source of geometry**: `setFieldModel` and `setEquilibriumModel` share
`checkGeometrySource`, which refuses the second.

**Which of the two runs is `FieldCoupling = "auto"`'s call (`chooseFieldCoupling`,
`SolverConfig.cpp`), from `SystemSpec::geometryDerivatives`**: `None` (the
default) cannot be coupled -- `setFieldModel` refuses it, since the hooks'
no-op defaults would build A1 out of zeros -- and runs as a black box;
`Analytic` couples; `Differenced` couples transients and runs steady solves as
a black box, because the solver then differences `ComputePhysics` once per
geometry slot plus once at the state per Jacobian build, and a steady solve
builds a Jacobian nearly every iteration, so coupling a differenced steady
solve costs more than the black box saves; `docs/field_coupling.rst` has the
measured table. A field with dynamics or an
adjoint forces the coupled mode, and is refused for a `None` case. Two things
are load-bearing. **The `Analytic` path is byte identical to the code before
`geometryResponse`**, which only hoisted `dGeometry/dpsi` out of the row loop:
re-run the theta-pinch `cmp` (the regression config, a `Superconvergent` and a
`Newton` variant) after touching the A1 assembly. **The unperturbed
`ComputePhysics` goes last** in `differencedGeometryResponse`, because
`ComputePhysics` also writes the case's source cache, which the output reads;
`a_build_spends_what_its_geometry_derivatives_declare` pins that and the call
counts.

**Tier 1 is `FieldCoupling = "reduced"`: the equilibrium coupled through its
response** (`EquilibriumModel::applyResponse`, `solveReducedJac`). The
Jacobian is `A + A_g G' P` with no unknowns added; `A_g` is A1 without the
chain through dGeometry/dpsi, built per Jacobian build into `reducedBlocks`
beside the equilibrium at `yJac`, and the response defaults to a forward
difference of `Solve` (`FieldModelEquilibrium` supplies the exact one, tier 2
with psi eliminated). The coupled solves are written once for both tiers over
a *coupling variable* (`CouplingOperator`: dpsi at tier 2, the geometry
increment at the physics nodes at tier 1): `couplingSweep`, `couplingKrylov`
(SUNDIALS SPGMR on c itself, `(I + L A^-1 C) c = c0 + L A^-1 r`, scaled by c's
error weights, so its residual is the change one more sweep would make to c)
and `couplingExact`. At tier 1 the sweep re-solves dx against the accepted c
before returning -- the transport increment is the whole Newton update there,
and handing back the one solved against the previous c cost IDA 199 steps
against the exact solve's 163 -- and GMRES weights c by the AlgebraicMax rule
applied to the geometry (`ReducedBlocks::geometryWeights`), since IDA has no
weights for it.
Three things are load-bearing. **The tier-2 sweep is byte identical across
that split**: `fieldCouplingOperator`'s `affine` is the old arithmetic
operation for operation; re-run the theta-pinch `cmp` after touching it.
**`ReducedBlocks::states` is a `shared_ptr<GlobalState const>`**, never assigned,
because `GlobalState`'s copy *assignment* copies `Aux` only into an object
already sized for it -- a default-constructed one dropped the pressure, and the
model then read a state with no aux rows -- and the blocks are copied into every
`PhysicsDerivatives` record and every adjoint. And **`reducedBlocks` and
`adjointReducedBlocks` are cleared in `initialize()`'s unconditional part**, the
`RF_cellwise` trap again: they hold an equilibrium of the last run's.

**The tier-1 adjoint** solves `(A^T + P^T G'^T A_g^T) z = G_y + P^T G'^T G_g`
through the transposed coupling code (`AdjointCouplingOperator`:
`adjointCouplingSweep`, `adjointCouplingKrylov`, `adjointCouplingExact`), in
the coupling variable's adjoint `zeta = G_g - A_g^T z`; tier 2's `krylov`
adjoint is the same GMRES with `zeta = B^T z_psi`. It needs
`EquilibriumModel::applyResponseTranspose`, whose default assembles G' column
by column through `applyResponse` -- (3 nVars + nAux) N(k+1) columns, each an
equilibrium solve when differenced -- and caches it on the `Equilibrium`
itself, so it cannot outlive the equilibrium it differentiates.
`FieldModelEquilibrium` transposes exactly. The same discipline as A1^T and
A2^T: **`Ag_transpose_cellwise` is materialised** in `assembleAdjointOperator`
so a test can zero it, and **the record carries the blocks**
(`PhysicsDerivatives::reduced`, from `buildReducedBlocks`), so an adjoint on
demand makes no physics call. `auto` still couples a field model for an
adjoint: the tier-2 adjoint needs no transposed response.

**A native `EquilibriumModel` has a registry of its own** (`EquilibriumModels`,
`EquilibriumModel = "<name>"`), the field models' exactly, and the two keys are
refused together. It runs at `consistent` or `reduced` only;
`chooseEquilibriumCoupling` is its own function beside `chooseFieldCoupling`,
and takes the model's response as an input, since a differenced one multiplies
equilibrium solves on a steady solve. `ThetaPinchPressureBalance` is the
registered one: the theta pinch's balance in closed form on the transport's own
`p_h`. **Its `dV'/dx` reads `p_x` from a fit to cell means, and that is
load-bearing**: read off `p_h` the manufactured study goes at k, and fitted to
`p_h`'s nodal values it decays to order 1 at k = 1, because the fit
differentiates the shape the interpolation error repeats in every cell.
`the_native_balance_converges_slot_by_slot` is the guard.

**The theta pinch is the registered model** (`PhysicsCases/ThetaPinchEquilibrium`,
read by `PhysicsCases/ThetaPinchDiffusion`; `docs/field_coupling.rst` has the
physics). Three things about it are load-bearing. Its pressure crosses as the
transport case's aux variable, so its `A2` lives *only* in aux columns and its
`A1` runs through four geometry slots — the combination the manufactured
fixtures never reach. Its spline's knots are the transport mesh's faces
(`IntervalsPerCell`, default 1), so `nField` is independent of `k` -- which is
what lets a degree-changing restart carry `psi` verbatim
(`setInitialConditions`' projection path) -- and not of the mesh, so a restart
onto another mesh is refused by its `nField`. The knots follow the mesh because
`p_h` jumps at every face and a spline finer than the mesh resolves the jumps
into spikes in `dV'/dx`, which the flux reads: four intervals per cell costs an
order at `k = 1`, and more stalls IDA under either `FieldSolve`. The model's
header has the measurements, and refuses an unknown key in its table rather
than running on a default. And
`ThetaPinchDiffusion` refuses to run without a field model unless
`VacuumGeometry = true`, so a frozen-geometry run is a choice rather than a
forgotten key.

**Irons-Tuck accelerates only along aligned increments**, and that guard is
the difference between converging and diverging on the theta pinch's adjoint.
The step extrapolates along the last increment as though the sweep had settled
into its dominant eigendirection. A non-normal iteration matrix amplifies and
turns an increment before that — tenfold, at `cos = -0.27`, on the theta pinch
at `cj = 0`, with a spectral radius of 0.14 — and extrapolating from that pair
took the sweep to a backward error of 1e68, every gradient silently rescued by
the exact fallback. `ironsTuck` now requires `|cos| >= 0.9`; the divergent
fixtures it exists for give `|cos| > 0.99`. A fallback that always rescues is
also a fallback that hides: `getFieldSweepStats().adjointFellBack` is what
`the_objective_estimate_carries_the_field_share` asserts against.

**`FieldSolve = iterative` is a cost choice, never an accuracy one.** The block
Gauss-Seidel sweep escalates to the exact Schur solve when it exhausts its cap,
in *both* the forward and the adjoint directions, so it can be slower than
`exact` and can never be less accurate. The break-even is
`#sweeps < nField + 1` — one transport solve per sweep against `nField + 1` for
the exact solve, plus its dense `O(nField^3)` Schur factorisation — and which
side a problem is on is a property of the coupling. The manufactured fixtures
lose (2.0-2.8 sweeps per solve against an `nField + 1` of 2 to 6); the theta
pinch wins at every resolution measured, from 1.5x at `nField = 12` to 12x at
`nField = 132`, because its sweep contracts at 0.10-0.19 at every `cj` and
takes ~3.7 sweeps per solve whatever `nField` is. `docs/field_coupling.rst` has
the table. Note that isolated Jacobian solves with *random* right-hand sides
need 10-23 sweeps at `nField = 5`, while a real integration averages 2.0-2.8
and has never hit the cap; Newton's right-hand sides are far more benign than
random vectors, and neither number says anything about the cap on its own.

**The sweep has to stop in IDA's own terms, or "a cost choice" becomes a 100x
cost, and it took three tests to learn which terms.** The forward sweep stops once one sweep
changes the *whole* increment, transport and field, by less than
`FieldSolveTolerance` (1e-4) in the run's error-weighted RMS norm -- absolute,
in the norm IDA's Newton test is in -- or by less than a millionth of the
increment, whichever is larger. Each alternative was measured failing, and
the failure is never a wrong answer, only IDA stalling at order one with a tiny
step, which looks like a hard problem rather than a solver defect:

* a relative 2-norm test on `psi` alone (the original) leaves an error in
  `sigma` and `q` near the axis, where values sit near zero and the weights are
  ~1/atol, that is O(1) in IDA's norm: 20000+ steps against the exact solve's
  213 on the manufactured theta pinch, uncured by tightening it to 1e-11;
* an absolute bound of 1e-2 is too loose for IDA's Newton rate estimate,
  `||del_m|| / ||del_0||`: 658 steps against 166;
* a bound *relative to the increment* at 1e-3 lets a first Newton update of
  size ~2 carry 2e-3: 29000 steps against 214 at `k = 4`;
* and the absolute bound alone cannot be met on `IDACalcIC`'s first step,
  whose increment at `cj ~ 1e9` is ~4e8 units: every run escalated to the exact
  solve exactly once, which is what the millionth is for -- it governs only
  above 100 units, where a 1e-6 relative error moves Newton's rate by nothing.

`the_iterative_solve_does_not_stall_ida` (`ThetaPinchMMSTests.cpp`) and
`exact_and_iterative_field_solves_give_the_same_run` (`ThetaPinchRunTests.cpp`)
are the guards, and they have to be *runs*: a unit test with random right-hand
sides at a fixture state cannot see any of the three, because the residue only
concentrates where it hurts on Newton's own corrections. The adjoint sweep has
no error test to measure against and keeps a relative backward error, under its
own key, `FieldSolveAdjointTolerance`.
`FieldSolveMaxAdjointSweeps` defaults to 100 against `FieldSolveMaxSweeps`'s 20
because the adjoint always runs at `cj = 0`, where the coupling is stiffest.
`TODO` records two candidate latches for a run that falls back on every solve;
neither is implemented.

The refusals, each at the earliest point the combination is known:
a field model on a case whose `SystemSpec::readsGeometry` is false
(`setFieldModel` — the geometry slots are the field's only channel, so it
could not reach the solution; `PlainDiffusion` in `CoupledResidualTests.cpp`
declares it while reading nothing, on purpose, to hold the transport rows blind
for the layout tests, and `PlainDiffusion(false)` is what the refusal is tested
against); `nScalars > 0` with a field model (`setFieldModel` — both schemes now
take dS/dmu at the residual's own nodes, geometry included, so the branch
disagreement that made it a refusal is gone, but no fixture couples a field to
global scalars, and it stays refused until one does); a field DOF
declared differential whose row carries no `d/dt` (`initialize`, naming the DOF,
because left to IDA it is `IDA_LINESEARCH_FAIL`); a restart whose file's
`nField` disagrees with the configured model's; and **four naming refusals that
exist because the spec's names are now netCDF names** — a name netCDF would
reject, and a DOF sharing a name with a geometry slot, both in
`FieldModelSpec::validate()`; a group name colliding with a transport variable,
an aux variable or one of `Grid`/`RestartData`/`x`/`t`/`nVariables`, in
`setFieldModel`, which is the earliest point that knows both. Left to netCDF
these are an `NcBadName` or `NcNameInUse` out of `ncGroup.cpp` at the *first
write*, naming netCDF's source and a line number and neither MaNTA nor the
spec. The DOF-versus-slot one is new with this layout: the two lists used to be
written nowhere near each other and now share one group, and `checkNames`
compares each list only with itself.

**The restart test's oracle is the raw netCDF array, not `getSolution()`.**
`yJac` is filled through `DGSoln::copy`, which is the function that carries the
field block — so a comparison rooted in `getSolution()` on both sides agrees at
zero when `psi_ = other.psi_` is deleted, and the case passes while `psi` is not
being copied at all. Measured: green under that deletion with the old oracle,
three failures with the new one. The same trap applies to any future check of a
quantity `copy` moves.

### Python layer

`Python.cpp` defines `_manta`, the compiled core of the **`manta` package**;
`python/manta/__init__.py` re-exports it and adds the parts better written in
Python. Users `import manta`, and `pip install .` makes that work from anywhere
(the build shells out to CMake, reusing `build/` if it is configured, so it still
needs a working dependency setup — see `setup.py`).
A Python case declares itself with class attributes:

```python
class MyCase(manta.TransportSystem):
    variables = [manta.Field("n", "density", "m^-3", lower=manta.Neumann)]
    def __init__(self, config, grid):
        super().__init__()          # reads the class attributes
```

`super().__init__(spec)` and `super().__init__(variables=[...])` also work, for a
case whose shape depends on its config. `nVars`/`nScalars`/`nAux` are read-only.
**Only `SigmaFn` and `Sources` are required**: an absent derivative hook means
that block is identically zero, which is what the zeroed out-parameter already
gives. Four pieces to know:

* **Trampolines.** `PyTransportSystem` / `PyAdjointProblem` dispatch each virtual
  to a Python override. `PyTransportSystem::initializeOverrides` probes the
  subclass once. It is *vectorised* if it overrides both `ComputePhysics` and
  `ComputePhysicsDerivatives`; otherwise each hook is pointwise or batched
  (`SigmaFn_v`, `Sources_v`, `AuxG_v`, `dSigma`, `dSources`, `AuxGPrime_v` --
  `batched_hook_names`), freely mixed, and a requirement -- including the extra
  ones when `nScalars > 0` or `nAux > 0` -- is met by either form. Look up
  overrides with `override_for(name)`, never `method_overrides[name]` — the
  latter default-constructs a null `py::function` and calling it segfaults. And
  hand `py::get_override` a stable name pointer, never a temporary's `c_str()`:
  pybind11 caches a *missing* override keyed on the pointer, so a reused buffer
  makes one name's miss answer for the next.
* **State is a view, GlobalState is a dict.** A pointwise `State` reaches Python
  as a non-owning window onto solver memory (`PyState.hpp`) with named fields —
  `s.u`, `s.q`, `s.sigma`, `s.sigmaHat`, `s.phi`, `s.scalars` — each indexable by
  position or by declared name. It is valid only inside the call; `np.array(v,
  copy=True)` to keep anything, and note that `__array__` has to honour `copy`
  or numpy hands back a view of a destroyed temporary. There is no way to build
  one from Python, which is why the tests drive the pointwise path through the
  batched entry point. `GlobalState` still crosses as a `dict` of
  `(nPoints, nVars)` arrays — what the JAX path wants — and **its caster
  transposes in both directions** (C++ stores `(nVars, nPoints)`), so a
  round-trip test cannot detect a missing transpose; check the orientation from
  inside a batched call instead. Its `"VariableDot"` entry is `du/dt`, and it is
  an **empty** array rather than a grid of zeros in a run where no variable
  declares `sourceReadsTimeDerivatives` — and also in the calls that build the
  initial condition, which happen before there is a `dYdt` to read. A batched
  case therefore tests `.size` rather than indexing it. The pointwise view does
  not have that shape: `s.udot` is always `nVars` long and reads zero.
* **`prepareEvaluation` is optional, and dispatched with `PYBIND11_OVERRIDE`**
  like `aFn`, so a case not defining it pays an override lookup per new plan. The
  plan crosses as a copy, with numpy point sets. `regrid = manta.Regrid.InPlace`
  is a class attribute that `manta.TransportSystem.__init__` honours on both its
  paths, copying an explicit spec rather than editing it; the JAX base classes
  deliberately leave it `Fixed`, since a subclass may cache what the plan says.
  `Grid` and the plan types are bound *before* `TransportSystem` so the generated
  stub names them. A case object handed to `Runner(system)` is never told its grid
  at construction -- `configure()` builds it afterwards -- so the plan is the only
  place such a case learns the mesh, and reconfiguring one object onto another
  mesh or degree needs `InPlace`.
* **`PyRunner`** (`configure(dict)` / `run` / `run_ss` / `getSolution` / `G` /
  `getAdjointGradients`) is the API the optimisation drivers use, and the only
  route supporting repeated configure/run cycles in one process — it works by
  building a *fresh* `SystemSolver` in every `configure()` (`PyRunner.cpp:117`),
  which is load-bearing; see Known limitations. Its parameter table is
  declarative and lives at the top of `PyRunner.cpp`.

  **A steady solve can be driven in slices from here too**, which is what makes
  the resumable continuation above reachable from Python: `start_steady` /
  `continue_steady` / `finish_steady` / `abandon_steady`, wrapped as
  `manta.SteadySolve`. Three things are load-bearing. `OutOfSteps` is *returned*
  and a `SolverFailed` throws, so a driver tells a spent budget from a dead solve
  without reading a message — which relies on `solveSteadyState` clearing
  `steadyOutcome` on entry, since `finish()` is the only thing that sets it and
  an exception from inside the residual bypasses it entirely; a stale
  `OutOfSteps` there is an infinite loop, not a wrong label. Each slice calls
  `captureState()`, because
  `getSolution` reads `yJac` and would otherwise hand back the initial condition
  — silently, since `yJac` is always *a* valid state. And a live loop owns
  SUNDIALS objects that **nothing else frees** — `~SystemSolver` does not call
  `destroySundials` — so `configure()`, `~PyRunner` and any exception out of the
  loop all abandon it explicitly; that is why the context manager is the form to
  prefer. Under `DegreeAdaptation` the loop is `runAdaptiveDegree`'s own,
  `DegreeAdaptationLoop`, a level at a time: the slice that converges a level
  finishes the run on it exactly as `runSolver` would, closes the level, and if
  the degree goes up builds and initialises the next and returns `Refined` (the
  enum's last value, so the FFI's int32s keep their meaning). One loop is what
  makes a sliced run land on `run_ss()`'s state bit for bit
  (`test_a_sliced_degree_adaptation_reaches_the_answer_run_ss_does`); a second
  copy of the sequencing would drift. Every exit clears the restart state the
  level transfers set -- `abandonAdaptation` -- or the next run on the
  configuration resumes from the last level handed on. `MeshAdaptation` and the
  ladders are still refused: they replace the mesh too.
  The same four names are FFI ops (`ffi.hpp`, CPU only like `run`/`run_ss`), so
  `manta.SteadySolve(ffi_runner)` works — `steadyStats()` and
  `objectiveEstimate()` need none, being host-side reads that touch no device
  memory. The outcome crosses as an `int32`. Eagerly `FFIRunner` makes it a
  `SteadyOutcome`, which forces the sync a Python `while` needs; under a trace
  (`jit`, a `custom_jvp`) the solve has not run, `int()` of the tracer raises,
  and it comes back as the traced scalar. **`SteadyOutcome` is bound with
  `py::native_enum` as an `enum.IntEnum` for that reason**: its members are
  ints, so `jnp.equal(outcome, SteadyOutcome.Converged)` traces, where a
  `py::enum_` member is an object JAX refuses. A single slice can therefore be
  branched on under `jit` with `lax.cond`, which is how
  `python-physics/stellarator` drives its solve; a *loop* of slices still
  cannot, and belongs in eager code or an `io_callback`.
  `test_ffi_steady_outcome.py` pins both, on an `XLA_FFI` build only.

  `G` returns the objective without the gradient. The saving is in the run, not
  in `G` itself: `integrate` calls `runAdjointSolve()` whenever `solveAdjoint` is
  set, so with `solveAdjoint = True` the gradients are already computed by the
  time `run` returns and `getAdjointGradients` only reads `G_p`. Configure with
  `solveAdjoint = False` to skip the adjoint solve, and `G` builds an
  `AdjointProblem` on demand purely to evaluate `GFn`. That object is kept in a
  separate member from `adjoint` so its presence can never be mistaken for "the
  gradients have been computed". Under `Superconvergent` it is the `u*`-based
  objective, the same number `getAdjointGradients()[0]` and
  `objectiveEstimate()["value"]` report; `G` used to evaluate the plain one and
  disagreed with them by up to 1.1% at `k = 1`, which
  `test_G_agrees_with_the_G_from_getAdjointGradients` now pins in both schemes.

**The scalar hooks are one name each, and the same in both languages.** There
used to be four names and five signatures — `ScalarG`, `ScalarGExtended`,
`ScalarGPrime` and two `ScalarGPrimeExtended` overloads, one taking a
`std::function` test function and an `Interval` and asking the case to integrate
against them — plus a *different*, flatter set on the Python side that the
trampoline translated to. The flat one won:

```
ScalarG(s, y, ydot, abscissae, weights, phiBoundary, t)          -> Value
ScalarGPrime(dG, dGdot, y, ydot, abscissae, weights, phiBoundary, t)
InitialScalarValue(s)                                            -> Value
InitialScalarDerivative(s, y, dydt)   [C++ takes DGSoln; Python takes nodal data]
dSources_dScalars(s, out, state, x, t)   — indexed by *scalar*, not by variable
ComputeSourceScalarDerivatives(out, states, abscissae, t)
                                         — every variable at every physics node
```

The solver asks for the scalar coupling through the batched
`ComputeSourceScalarDerivatives` (`out[i]` is nScalars x nPoints), once per
Jacobian build at the residual's physics nodes, k + 1 or k + 2 per cell. Its
default loops over the pointwise `dSources_dScalars`, so a case writing only
that is unchanged; a vectorised case answers in one call -- for a Python case
the pointwise form was a round trip into Python per node per variable. A Python
override returns one `(nPoints, nScalars)` array per variable.

`y`/`ydot` are the solution sampled on the element nodes; `weights` is one
quadrature weight per node, so `Int u dx` is `ScalarHooks::integrate(...)` and
its derivative with respect to node j is `weights(j)`. **A case must use these
weights rather than a rule of its own** — `ScalarTestLD3` used a global adaptive
Kronrod rule over a piecewise polynomial, which is not a smooth function of the
coefficients, and disagreed with its own Jacobian by 8%. `phiBoundary` is
`(k+1, 2)` and is the *only* way to reach a boundary point value, because the
nodes are Chebyshev points of the first kind and strictly interior;
`ScalarHooks::boundaryValue` / `addBoundaryDerivative` do that contraction.
`ScalarGPrime` reports every scalar at once, as d/d(DOF), into buffers that
arrive zeroed.

`checkScalarDerivative` in `ScalarJacobianTests.cpp` finite-differences a case's
own `ScalarG` against its `ScalarGPrime` and is the first thing to run when a
scalar system converges slowly. `python/Tests/test_scalars.py` exercises the
Python side against a closed form, algebraic and differential.

* **`manta.cli`** is the `manta` console script: it reads the config, imports the
  physics module it names, and hands over to the same `runManta` the binary uses.
  That is what lets a Python case and its driver live outside this tree.
  `load_physics_modules` accepts **two forms**, and `python/Tests/util.py`
  delegates to it so the rule has one implementation:

  * `PythonModule` — an importable dotted name, the documented form.
  * `PythonModuleFile` (+ optional `PythonModuleName`) — a path, **resolved
    relative to the config file, not the cwd**. Every config in the tree is
    written as though that were true; the retired `PyManta` resolved against the
    cwd, which is why they only ran from one directory.

  Either way the module is imported for its registrations, and if it defines
  `registerTransportSystems()` that is called afterwards. Registering at import
  via `registerPhysicsCase` is the documented convention; the hook is what every
  example under `python-examples/` actually uses, and without honouring it none
  of those configs run. `python-physics/` is neither: both systems there build a
  `manta.Runner` in Python and register nothing.

JAX physics cases use **`manta.jax`** (`python/manta/jax/`), which wraps the dict
interface in equinox modules via the `MaNTA_Decorator` / `Physics_Decorator`
adapters. It was six flat modules in `python/` until the examples split, and
three properties of the subpackage are load-bearing rather than stylistic:

* **`manta/__init__.py` must never import `.jax`.** JAX is an optional extra
  (`pip install manta[jax]`), so a top-level re-export would make it mandatory
  for every user of the solver — and it would turn the subpackage's relative
  imports into a cycle, since `transport_system.py` does `import manta`.
  `test_jax_layer.py` AST-scans `__init__.py` for exactly this.
* **`manta/jax/__init__.py` must not import `ffi_runner` eagerly.** That module
  registers XLA FFI targets at module scope, and the bindings it looks for —
  `runner_ffi_ops`, `runner_ffi_ops_cuda` — are `#ifdef XLA_FFI`
  (`Python.cpp:361`). Eager, it would take `from manta.jax import State` down on
  every default build. A module-level `__getattr__` serves `FFIRunner`,
  `Platform` and the two `register_ffi_*` helpers instead, and the module itself
  raises an `ImportError` naming the flag rather than an `AttributeError` from
  inside a loop.
* **No module in the layer may write `os.environ` at import.** `FFIRunner.py`
  set three variables and `JAXTransportSystem.py` forced
  `JAX_PLATFORM_NAME=cpu`; as library code that last one would have disabled the
  GPU path `ffi_runner` exists to provide. Those writes live in the drivers that
  need them now — `python-physics/stellarator/`.
* **A vectorised JAX case can write its physics as one vector**,
  `physics(state, x, t, params)` -> `[fluxes, sources, aux]` at a point
  (`manta/jax/vectorized.py`), and should: the values are then one compiled
  program and the derivatives one `jacrev` of the whole vector, which also
  answers `ComputeSourceTimeDerivatives` (its `VariableDot` slice) and
  `ComputeSourceScalarDerivatives` (its `Scalars` slice). The Jacobian is kept,
  keyed on its inputs and `params` (`hooks.InputCache`), because the solver asks
  for the three on the same states in turn. Channel by channel -- `sigma`,
  `source`, `aux` with a traced index -- every hook is its own program, and a
  case writing its channels as a `lax.switch` traces every branch in each: on
  mirror-physics's GF1 that was 154k HLO lines and 120 s of XLA, against 119k
  and 63 s written as a vector (`docs/superpowers/specs/2026-11-17-jax-interface-design.md`).
  `test_jax_physics_vector.py` holds the two forms to round-off, hook by hook.
* **Both JAX bases jit the initial hooks** a subclass defines (`InitialValue`,
  `InitialAuxValue`; `manta/jax/hooks.py`), the instance and an integer index
  static. The solver calls them at every point outside any trace, and eagerly
  a `scan` or `fori_loop` whose body is a closure compiles anew on every call:
  a mirror-physics commit compiled 40,914 of them before its first step.
  `jit_initial_hooks = False` opts a case out.
* **The persistent compilation cache is a call**, `manta.jax.enable_compilation_cache()`,
  never an import-time side effect (no module of the layer changes global state
  at import, as above). It saves a rerun's compile, not a first run's.
* **A JAX case's global scalars come from one pure function**,
  `scalar(index, states, states_dot, integrator, t, params)`, or all of them at
  once from `scalars(states, states_dot, integrator, t, params)` -- then
  `ScalarG` is one cached evaluation and `ScalarGPrime` one `jacrev`, and
  `scalar` is derived from it -- beside `sigma`,
  `source` and `aux` (`manta/jax/scalars.py`). Both bases derive `ScalarG`,
  `ScalarGPrime` and `dSources_dScalars` from it and `source`, and
  `JAXAdjointProblem` derives `dScalarG_dp` — the one hook with no C++ default.
  It is optional: a case writing `ScalarG` itself, as mirror-plasma does, keeps
  its own methods, and only its adjoint stops, asking for `scalar`. Two details
  are load-bearing. `dg`'s `Scalars` entry has to be *integrated* dG/dmu, and a
  vmapped gradient carries it per point — `State.to_manta` would keep the first
  point's and drop the rest — so `JAXAdjointProblem.dg` contracts it with
  `manta.getPhysicsWeights` over the plan's grid. And with spatial parameters
  the batched coupling maps the parameters over the points as every batched
  hook does, while the pointwise `dSources_dScalars` finds its node's by position
  in the plan's `Residual` points; with uniform fields, or a coupling that does
  not read them, a wrong lookup is exact, which is why
  `test_a_spatial_scalar_coupling_reads_each_nodes_parameters` uses neither.

`python/` holds exactly two things: `manta/` and `Tests/`. Every driver, config
and notebook is one self-contained directory under either **`python-examples/`**
or **`python-physics/`**, and the split between those two is *purpose*, not
mechanism. Both import `manta` and `manta.jax` absolutely, the way out-of-tree
code does; both survive being copied elsewhere. An example is written to be
read — small, one idea each, no dependency outside `requirements.txt`. A system
under `python-physics/` is run to get physics: `mirror-plasma/` (a package, its
own tests, needs `optimistix`) and `stellarator/` (DESC, yancc, interpax, and an
`XLA_FFI` build). Neither `python-physics/` system is reached by
the `python` CTest test — `pytest.ini` is `testpaths = python/Tests` — so nothing
in CI runs them, and their READMEs carry the status instead.

### Type stubs

`python/manta/_manta.pyi` is **generated**: `stubs` writes a fresh one into
`<build>/stubs/`, `stubs-check` diffs the committed one against it and is what CI
runs, because a stale stub is worse than none — it reports the old signature as
fact — and `stubs-update` copies it over. `typecheck` runs mypy over the build's
package, i.e. against the *committed* stub, which is what ships.
`python/manta/__init__.pyi` is hand-written and covers the Python layer, chiefly
the hook signatures a case implements.

Three things to know:

* Every hook declaration carries `# type: ignore[override]`, and that is load
  bearing rather than a workaround. The bound base method's signature is the C++
  one — the derivative hooks take a `VectorRef` out-parameter, and pybind11
  widens `int` to `SupportsInt | SupportsIndex` — while a Python case writes
  `(i, state, x, t)` and *returns* the vector. The declarations are what a
  user's subclass is checked against, which is the point; `warn_unused_ignores`
  is on, so the ignores cannot outlive the asymmetry.
* `check_untyped_defs` is what makes any of this bite. A physics case is
  unannotated Python and mypy skips unannotated defs without it.
* Two bindings were removed to keep the generated stub valid:
  `TransportSystem::ScalarGPrime` and `ComputePhysicsDerivatives` both take
  `GlobalStateMatrix`, which has no Python type, so the bound base methods were
  never callable from Python — they only put unresolvable names in the stub.
  `registerPhysicsCase` is `def`d after `TomlValue` for the same reason:
  pybind11 renders a `std::function` parameter from the types registered at that
  point, and binding it earlier left the raw toml11 C++ name in the signature.

### Out-of-tree builds

`cmake --install build --prefix ...` installs the headers under
`$PREFIX/include/manta`, `libmanta.so`, and `manta.pc`. **`manta.pc` is written at
*install* time, not configure time**, so `--prefix` is recorded correctly and
`DESTDIR` is honoured; a plain `configure_file` bakes in whatever the prefix was
when cmake last ran, and the first symptom of that is a plugin compiling against
the wrong headers. It also carries the include directories of what the installed
headers include: the vendored toml11, installed under `include/manta/extern`, and
SUNDIALS, Eigen, Boost and netCDF wherever this configure found them (`manta_deps`'s
usage requirements, evaluated at generate time), less the compiler's own search
directories -- without them the documented plugin build did not compile anywhere
SUNDIALS was not in a system directory. The installed binaries likewise carry an
RPATH to SUNDIALS's library directory, named from the linked targets rather than
left to `INSTALL_RPATH_USE_LINK_PATH`, which skips anything inside the project --
and `./build_sundials` installs into `./sundials/install`, so the documented setup
installed a solver that could not find `libsundials_ida` at startup. There is
deliberately **no installed CMake package**: an
exported target would invite `target_link_libraries(mycase manta)`, and linking
`libmanta` is exactly the mistake below. A physics case built as a shared object and named
in the config's `PhysicsPlugins` array is dlopened by `runManta` before
`InstantiateProblem`; its static initialiser registers it into the same
process-global map. CI's `Out of tree` job runs both routes the way a user does --
this install, a plugin built with pkg-config's flags, and `pip install .` into a
fresh venv driving a Python case through `manta` -- from `Tests/OutOfTree/`,
whose files `docs/out_of_tree.rst` includes. Two traps, neither of which is a link error:

* **A plugin must be compiled with the flags `pkg-config --cflags manta`
  reports.** Eigen aligns its types to the widest vector unit the compiler knows
  about and inlines its expression templates into both sides of the boundary, so
  a plugin built without the core's `-march=` faults inside an aligned AVX-512
  load (`_mm512_load_pd`) the first time the solver touches its state. `manta.pc`
  records the *concrete* architecture (`-march=znver4`, not `native`) so a
  mismatch is a compile error rather than a run-time crash. `-DEIGEN_USE_BLAS`
  and `-DEIGEN_DONT_PARALLELIZE` travel for the same reason.
* **A plugin must not link `-lmanta`.** The solver links the core objects
  directly, so a plugin that also pulled in `libmanta.so` would get a second copy
  of `PhysicsCases::map` and register into a map the solver never reads —
  silently. Compile against the headers alone and let the loader bind the MaNTA
  symbols to the host, which is linked `-rdynamic` for exactly that.
  `libmanta.so` is for embedding the solver in another program.

### Adjoints

`AdjointProblem` defines an objective `G = ∫ g dx` and its parameter
derivatives. `computeAdjointGradients` fills `G_p`: `adjointDerivativesAt` →
`assembleAdjointOperator`, once for every objective → per objective
`assembleObjectiveGradient` → `solveAdjointState` → `accumulateAdjointGradients`.
`np` splits into `np_boundary` trailing boundary parameters and the rest
internal; several defaults loop only to `getNpInternal()`.

`assembleAdjointOperator` assembles `M^T` per cell from the same derivative
blocks `assembleCellMatrix` assembles `M` from, so **the two must be kept in step
block for block** — the adjoint operator *is* that transpose. This is where the
two differ in consequence: a block missing from the forward Jacobian only slows
Newton down, but a block missing from the adjoint matrix produces a silently
wrong gradient with a perfectly good `G`. The `dSigma/dPhi` block was absent
here for exactly that reason, and cost nothing visible until
`python/Tests/test_adjoint_aux.py` was written. If you add a coupling to one
function, add it to the other.

**An adjoint solve makes no physics call.** Every `updateMatricesForJacSolve`
moves the derivatives it took into `jacobianDerivatives`, with the state, time
and `alpha` they were taken at, and the adjoint assembles from those at
`alpha = 0` into its own factorisations (`adjointMXSolvers`), leaving the
forward Jacobian's as it found them. What is reused is the *derivatives*, not
the factorisation: the forward one is of `MX` at the build's `alpha`. So:

* **On demand** -- `solveAdjointAt`, `Runner.solve_adjoint` -- it is solved from
  the last build whatever state that was at, and says so
  (`operator_at_state`). `adjoint_state`, `objective_gradient` and
  `objective_sensitivity` (`w = dG/dGamma` per node, for the flux and the
  sources) read it, `adjoint_state` and `objective_gradient` with the scalars'
  block beside the cells'. `tauScaling = "Diffusive"` is refused: the operator
  carries no `d tau / dy`.
* **At the end of a run** the last build is reused only when it was taken at
  exactly the final state -- `memcmp` on the state, the same time and `psi'` --
  which in practice means after `estimateObjective`'s build; otherwise
  `adjointDerivativesAt` evaluates once (the `Adjoint` plan site,
  `PerAdjointSolve`). A case whose sources read `du/dt` is always evaluated
  afresh. Note the final state is `y`, and the last build is usually an
  iterate behind it, so "reuse the build" without the bitwise check would move
  every gradient.
* `AdjointOnDemandTests.cpp` counts physics calls and requires zero, and pins the
  on-demand adjoint at the final state to the end-of-run one bit for bit. Every
  existing `z`, `G_p` and objective estimate hashed identical across the
  refactor.

**`w` is checked node by node, against data that separates `diag(w)` from the
mass matrix.** `the_sensitivity_matches_finite_differences_node_by_node`
finite-differences G under a single-node perturbation of the flux and of the
source, and carries a guard that the wrong operator misses by orders of magnitude
-- the lesson of the `DerivativeSubVector` trap below.

**The discretisation estimate** (`EstimateDiscretisationError`) is dual-weighted
against an adjoint solved at degree `k + 2` (`k + 3` under `Superconvergent`), on
`enrichedSolver`: a second `SystemSolver` on the same case and grid that **never
runs** -- no SUNDIALS objects, no `initialize()` -- and whose
`initialiseMatrices` skips `aFn` (`massFromHook`), so building it asks the case
for nothing. It shares the residual's body, `assembleTransportResidual`, so a
change to `residual()` reaches it; keep that shared. It costs exactly one
`ComputePhysics` and one `ComputePhysicsDerivatives` at the enriched nodes per
estimate, the `DiscretisationEstimate` plan site at `PerObjectiveEstimate`
cadence. One degree richer was measured and is not enough: the plain scheme's
`G` converges at `h^(k+2)` for even `k`, and `Superconvergent` at `k` reproduces
the plain scheme at `k + 1`. Two limits, both documented in `docs/adjoints.rst`:
an error that decays only algebraically in `k` is **underestimated with nothing
to flag it** (Shestakov, effectivity 0.43-0.80), and **the per-cell `eta_K`
cancel** -- `sum |eta_K| / |eta|` reaches 1e6 -- so they are not a localisation.

**`AdaptationTarget = "Objective"`** adapts `DegreeAdaptation` and
`MeshAdaptation` to `|eta| / (eps_disc |G|)` instead of `||u* - u_h||`. Because
of the cancellation above, **the objective decides *whether* to grade and the
modal decay still decides *where*** -- grading on the share of `eta_K` was built,
measured, and lost (false positives at 41 of 1217 smooth ends off uniform
meshes). It turns the estimate on and makes `"Objective"` the default steady
test, so both shares of `ObjectiveBudget` are enforced. The degree ceiling is
held so the enriched batch, `N(k+3)` or more, fits `MaxPhysicsBatch`
(`discretisationEstimateFits`); `ParallelFill` itself does not know about it.

Anything indexed per auxiliary variable is sized `nAux`, not `nVars`. Those
coincide in every fixture except `test_adjoint_aux.py`, so a confusion between
them is invisible in the rest of the suite; `dGdaux_Vec` had two.

**With `spatialParameters = true` each parameter takes its own value at every
*physics* node, and `G_p` is `(ng * nCells * nPhys, np)` — one row per
(objective, node), one column per parameter *field*.** `nPhys` is
`physicsNodesPerCell()`: `k+1` basis nodes, or `k+2` star nodes with
`Superconvergent = true`, because that is where the case evaluates the field.
`manta.getPhysicsNodes` returns the same points in the same order. Interpolating
a basis-node field onto the star nodes instead would make the parameter count
scheme-independent, and is the wrong trade: a coefficient like `kappa(x)` in
`kappa(x) q` is data at the points the flux is evaluated, and an interpolant of
it is a different coefficient.

Every entry is the **discrete** derivative `dG/dp_m`, and the two halves of
`accumulateAdjointGradients` have to agree on that, not merely on the shape:

* the adjoint term is `-z^T F_p` with column `m` of `F_p` the projection of node
  `m`'s value alone (`projectOntoTestSpace`: `A9` or the mass matrix), written to
  `G_p(gIndex * nPoints + i * nPhys + m, pIndex)`;
* the explicit term is `w_m dg/dp_m` (`PyAdjointProblem::explicitParameterDerivative`),
  `w` being the quadrature `GFn` integrates `g` with. `dgFndp` reports
  `(np, nPoints)`, so it is weighted and transposed on the way in;
  `checkDgFndpShape` refuses the other orientation by name, because
  `checkShapeAndSet` is a plain assignment outside `DEBUG` and a square mismatch
  would transpose silently.

An unweighted explicit term is a pointwise derivative beside a discrete one,
off by `1/w_m` — 20 to 100 at `k = 4` — and nothing that zeroes
`dgFndp` sees it, which is every value test that differences the *physics*.
`test_a_spatial_field_in_the_objective_is_weighted_by_the_quadrature` puts the
field in `g` alone, so `Runner.G()` on the one converged state differences it
exactly at every node. And note the sum test's blind spot: summing over nodes
cannot see a row-stride error in the adjoint term, which preserves the total —
only the node-by-node finite difference catches that.

**With `Superconvergent = true` the explicit term is taken at the star nodes, at
`u*`, with the star weights `b1`** — `AdjointProblem::dGFndp(gIndex, y, pp)`,
the derivative of `GFn(gIndex, y, pp)`, for spatial and scalar parameters alike.
Taken at `u_h` with the basis weights it is a derivative of a different
objective, 2.3% out at `k = 1`. That is invisible to any `g` *linear* in `u`,
because `u*` has the cell means of `u_h` by construction (paper I's local
Neumann problem constrains them), so the check needs a `g` at least quadratic in
`u` and a `k` at which `u*` differs from `u_h`. A C++ case's `dGFndp(g, p, y)`
integrates for itself and leaves no nodal values to weight, so the C++ base
falls back to it; such a case differentiates the `u*` objective by overriding
the `pp` overload, as `AutodiffAdjointProblem` does. `Runner.G()` reports the
`u*` objective too, as `getAdjointGradients()` does.

**`GFn(g, y)` is the nodal sum `Σ_j w_j g(Z_j)` by default, and an override
must keep it that.** That sum is the functional `dg` differentiates
(`assembleObjectiveGradient` weights the nodal `dg/dZ` by `diag(w)`), so
integrating `g(u_h)` any other way -- exactly, say -- reports a different
objective from the one the adjoint differentiates. The two differ only at the
level of the quadrature error, which a finite-difference gradient check at a
loose tolerance cannot see; `the_autodiff_objective_is_the_functional_dg_differentiates`
checks the pair at round-off, against a guard that the exact integral is
visibly different.

Only Python can set the flag (`Python.cpp` exposes it on `PyAdjointProblem`;
the C++ base defaults false and `AdjointProblemTests.cpp` asserts as much).

The spatial gradient is exact per node as well as in total, on both node sets,
pinned in `test_adjoint.py`. Getting there turned up the more general trap below.

**Global scalars border the adjoint as they border the forward solve.**
`solveTransportJac` solves `[[A, -V], [W^T, N]]`, `v` being the projected
dS/dmu (`ComputeSourceScalarDerivatives`), `w` the scalar rows' `dG_s/dy` and
`N` their `dG_s/dmu`; `solveBorderedAdjoint` solves its transpose. The coupling
is cached like the field's: `evaluateScalarCoupling` is the physics half
(`ComputeSourceScalarDerivatives`,
`ScalarGPrime`), each build keeps its result in `jacobianDerivatives.scalar`
beside the transport derivatives (and `stateDot`, since `ScalarGPrime` reads
it), and `assembleAdjointOperator` applies it at `alpha = 0` into storage of the
adjoint's own -- `v`, `w` and `N_global` keep the forward solve's alpha -- so an
adjoint on demand still makes no physics call. A record that lacks it is refused
by name rather than indexed. The gradient gains `-z_mu^T dG_s/dp`, from `AdjointProblem::dScalarG_dp`, which has
no default: an adjoint problem must say a constraint does not read the
parameters by returning zeros. The objective's `dG/dmu` is `dg`'s `Scalars`
entry, already integrated. Without the border the adjoint treats the scalars as
constants, and the gradient misses the share that comes through them — 2-6% on
a one-scalar diffusion problem, `mu - int u dx = 0` feeding the source, with `G`
itself exact.

`test_adjoint_combinations.py` checks every combination of aux, scalars, spatial
parameters and the superconvergent scheme against finite differences, and its
fixture is shaped by one trap: **a transposition in the border is invisible
unless the problem is asymmetric enough to see it.** With one scalar every block
is 1x1 and a transposed `N` or Schur complement is exact. With two, it was
*still* exact while the source read both with constant weights (so `V` had rank
one) and the second constraint weighted `u` by `x`: `u` is symmetric about
`x = 1/2`, so `int x u = int u / 2`, the same ratio as the source's, and
`V^T A^-T W` came out symmetric. Hence `mu + x nu` in the source and `x^2` in the
constraint. Each of the six ways to break the border — no border, `N` for `N^T`,
swapped Schur indices, no `G_mu`, no `dScalarG_dp`, no `G_mu . delta_mu` in
`estimateObjective` — fails it, and the on-demand test fails on a build that
keeps no scalar coupling or an operator that assembles none. The `"Objective"`
steady test takes the same `G_mu . delta_mu`; the discretisation estimate, whose
enriched solver records derivatives of its own without the scalars, still
refuses them.

**The adjoint's `dG/dZ` is `diag(w)`, not the mass matrix, and the difference is
invisible in every aggregate.** `GFn` reports `G = Σ_m w_m g(Z_m)` — the
interpolatory quadrature, `∫ I_h[g] dx` — so the exact derivative in the nodal
coefficient `Z_i` is `w_i dg/dZ|_i`. `DerivativeSubVector` used to apply
`InterpolateOntoBasis`, i.e. the cell mass matrix `M`. Since **`M·1 = w`
exactly** — a mass matrix's row sums *are* the quadrature weights — the two
agree whenever `dg/dZ` is constant across a cell and otherwise differ by
`(M − diag(w))·dg/dZ`, an operator that annihilates constants.

That last property is the whole reason it survived: the error summed to zero
over every cell, so `G_p.sum()`, the scalar-parameter gradient (exact to 7e-16
against a closed form) and every finite-difference check in the suite were
untouched. It was reachable *only* per node — i.e. only through spatial adjoint
parameters — where it appeared as an error set purely by the intra-cell node
index, symmetric and alternating in sign, decaying as O(h^4). That decay is a
convergence rate of an inconsistency, not a discretisation order: refining the
mesh hid it and nothing removed it. The generalisation worth keeping is that
**two quadratures agreeing is not evidence either is right** — the fixture that
should have caught this instead pinned the defect, because it differenced an
exactly-integrated `GFn` that no real case reports.

The pointwise `DerivativeSubVector` overload and the `dGdu_Vec`/`dGdq_Vec`/
`dGdsigma_Vec` wrappers over it are gone — they computed `∫ dg/dZ φ_i dx`, the
derivative of `∫ g dx`, and no solve ever called them. `dGdaux_Vec` was the last
one left and is now the same operator over `nAux` blocks: it takes the nodal
`dg/dphi` from the batched `dg` and weights it. A C++ case's `dgFn_dphi` still
reaches it, through `AdjointProblem::dg`'s default, which samples the hook at the
nodes; a Python case supplies `dg` and `PyAdjointProblem::dgFn_dphi` raises.

**Beware how nearly `diag(w)` and `M` agree — it is far more than the constants
the argument above needs.** `(M v)_i = ∫ φ_i v` and `(diag(w) v)_i = v_i ∫ φ_i`,
so they coincide whenever the interpolatory rule integrates `φ_i v` exactly; on
`k+1` Chebyshev points of the first kind that rule is symmetric, hence exact to
degree `k+1` for even `k`. At `k = 2` — which is what the adjoint fixtures use —
that covers every *affine* `dg/dZ`, and the mocks' hooks are affine in `x`. Both
`the_derivative_sub_vector_weights_dg_by_the_integration_weights` and its aux
sibling therefore passed with the mass matrix reinstated, by 3e-16 and 5e-16,
until each was given a second half driven by a synthetic degree-`k` `dg/dZ` and a
guard that the two operators still differ on it. Those two guards are the whole of
the coverage, so keep them: a reference built "straight from the weights" pins the
formula, not the operator, if the data cannot tell them apart.

## Traps worth knowing before you edit

* **autodiff expression templates hold references to their operands.** A lambda
  passed to `trapezoid` (or anything that stores the result) must declare
  `-> Real` explicitly; with a deduced return type it hands back an expression
  referring to dead temporaries, and the symptom is a silently wrong (often zero)
  answer rather than a crash. See `Tests/UnitTests/UtilityTests.cpp`.
* **Never slice an Eigen `solve()` result.** `lu.solve(B)` returns a lazy `Solve<>`
  expression with no coefficient accessor, so `lu.solve(B).topRows(n)` compiles and
  then corrupts the heap. It cost an afternoon in `Postprocessing.cpp`, where the
  symptom was a SIGSEGV inside `free()` in an unrelated static's destructor.
  Assign to a `Matrix` first, then slice.
* **`extern/autodiff` points at a fork, and `git submodule update --remote` would
  silently undo that.** Upstream `autodiff/autodiff` specialises `VectorTraits` on
  `Eigen::internal::SingleRange` as a plain type, which Eigen 5.0 made a template,
  so upstream does not compile against Eigen 5 *at all* — and its `main` has not
  moved since January 2025, i.e. predates Eigen 5. The submodule therefore tracks
  `ianabel/autodiff` branch `eigen-5-singlerange`, which carries that one patch;
  `.gitmodules` records why. Upstream PR autodiff/autodiff#397 is the thing to
  watch: when it merges, point the submodule back and delete the fork. Until then
  a plain `--remote` update reverts to a commit that cannot build with Eigen 5,
  and the failure appears as a wall of template errors inside a third-party
  header rather than as anything about submodules.

* **Eigen 3.4.x and 5.0.x are both supported, and `EIGEN_VERSION_AT_LEAST` cannot
  tell them apart.** Eigen 5.0 moved to semver by keeping `EIGEN_WORLD_VERSION` at
  3 forever and renumbering the rest, so `EIGEN_MAJOR_VERSION` went 4 -> 5 and the
  macro's arguments changed meaning underneath it: it compares
  `(WORLD, MAJOR, MINOR)` in 3.4 and `(MAJOR, MINOR, PATCH)` in 5.0. So
  `EIGEN_VERSION_AT_LEAST(3, 3, 90)` is *true* under Eigen 5 — it reduces to
  `5 > 3` — which is how `extern/autodiff` came to compile a block guarded against
  old Eigens into a version that cannot accept it. **Use `EIGEN_MAJOR_VERSION >= 5`
  to branch on the major version**, never `EIGEN_VERSION_AT_LEAST`.

  Two things moved that MaNTA cared about. `Eigen::all` is now only
  `Eigen::placeholders::all`, and in 3.4 that spelling exists but is
  `EIGEN_DEPRECATED` — so with `-Werror` neither spelling compiles on both, and the
  warning fires at *our* call site, where `-isystem` cannot suppress it. Every use
  was a `.row()`, `.middleCols()` or `.leftCols()` written the long way and is now
  spelled that way, so no version branch is needed in this tree. And
  `internal::SingleRange` became a template, which is the autodiff patch above.
* **Include `<Eigen/Core>` and `<Eigen/Dense>` before the project headers**, the
  way `SystemSolver.hpp` does. The build defines `EIGEN_USE_BLAS`, which swaps in
  BLAS-backed product specialisations; a header that reaches Eigen only through
  `Basis.hpp`'s `<Eigen/LU>` gives its translation units a different set of
  definitions from ones that include `<Eigen/Dense>`. LTO then picks one, and the
  symptom is heap corruption surfacing at exit in whichever static destructor runs
  first — for us, `ChebyshevBasis::singletons`, which the change had nothing to do
  with. `Postprocessing.hpp` carries a comment saying so.
* **The Python package lives in the build tree, one per build directory.**
  `_manta` links into `<build>/python/manta/`, and `manta_package` fills the rest
  of that directory with a symlink to each `.py`/`.pyi` under `python/manta/`
  (`cmake/MantaStagePackage.cmake`, run on every build, so an added or deleted
  file is picked up without a reconfigure). `<build>/python` is then a `sys.path`
  entry, and every Python process a target or test starts gets it through
  `MANTA_PYTHON_ENV` (`python/CMakeLists.txt`), together with a
  `PYTHONPYCACHEPREFIX` in the build tree for the modules imported from the
  source tree — the test files, and pytest's assertion rewrite of them. Links
  rather than copies, so a `.py` edit reaches the next import without a rebuild,
  and because Python does not resolve them — a module's `__file__` is the path it
  was found at — the package's own `__pycache__` lands in the build tree too.

  What that buys is that two build directories cannot see each other's
  extension, which a single shared location cannot promise: CMake calls a target
  up to date when the file on disk is newer than its objects, whoever wrote it.
  What it leaves is the one way left to test the wrong module — something ahead
  of `PYTHONPATH` on `sys.path`, an installed `manta` in a `.pth` say — so
  `conftest.py` compares `manta.__file__` and `manta._manta.__file__` against
  `MANTA_PYTHON_ROOT` and exits if either is elsewhere. That check is what lets a
  coverage run's Python suite be trusted to have measured the instrumented
  module: the failure it guards is silent, a passing suite and a report that
  never mentions the binding layer.

  Two things follow for anything that ships the package. `pip install .` takes
  the `.py` files from `python/manta/` and copies the extension in from the build
  directory (`setup.py`); pyproject's package-data deliberately does not list
  `*.so`, so a stray one in the source tree cannot be shipped instead. And
  `pip install -e .` has no extension to find — `PYTHONPATH=<build>/python` is
  the editable form.

* **g++-14.2.0 miscompiled this tree at `-O3 -flto -march=native`, and the
  symptom is a wrong number rather than a crash.** Measured 2026-08-23 on
  g++-14.2.0, znver2; the README's floor for gcc is 14.3 because of it.
  **g++-14.3.0 does not reproduce it** (2026-11-06): all three suites pass at the
  release flags, and with the inert member below in place the reproduction test
  and three full unit-suite runs are clean. Whether 14.3 fixed it or the rebuilt
  test misses it is not known, which is why two CI legs carry gcc 14 again --
  the ubuntu-24.04 image's, which is 14.3.0 there too, and RHEL 10's system
  compiler, on `almalinux:10`. Nothing in CI builds 14.2.0. RHEL 10 keeps
  gcc 14 for the life of the release, so this is a platform question rather than
  a curiosity.

  The trigger is **any change to `SystemSolver`'s member layout**. Adding one
  inert member — a `bool` and an unused `std::vector<double>`, referenced by no
  code anywhere — took a clean tree from 12/12 passing to 8/12 failing, on a test
  that densely finite-differenced `residual()` inside the test translation unit.
  Only the `AuxDiffusion` cases failed, plain and superconvergent, at every `k`,
  with a relative drift of about 1.24: an O(1) error, not a tolerance one.
  Nothing else in the suite ever failed.

  **The test of that shape is `an_aux_jacobian_matches_a_finite_difference_of_its_residual`**
  (`SolveJacTests.cpp`): the same `AuxDiffusion` case, a dense finite difference
  of `residual()` inlined into the test TU, checked as `J dy = g` at k = 1-3,
  plain and superconvergent. With an inert member added to `SystemSolver` it is
  the reproduction. The defect was never diagnosed, only bounded, so treat it as
  live on 14.2.

  What breaks is the **finite-difference reference**, not the assembly. `|J|` of
  the assembled Jacobian is bit-identical every run (7.9144520420784605 at
  k = 1); the differenced Jacobian loses the column of the first interior trace
  DOF — index 33 at k = 1, 49 at k = 2, 65 at k = 3, always `lambda[1]` —
  differencing it to 0 against an assembled -1.5. The drift is then exactly
  1.5 / 1.2071067811865475 = 1.2426406871192851, which is how you recognise it.

  **All three of g++-14, `-flto`, and `-march=native` are required.** Drop any
  one and it is 10/10 clean; so is `-O0`. g++-15 is clean, clang++-19 is clean.

  Ruled out, each by measurement rather than by argument: build staleness;
  leftover output files; ASLR (`setarch -R` still flakes, and with a fixed
  environment, which is the odd part — passing runs are bit-identical to each
  other while failing runs all differ); BLAS threading; uninitialised trivial
  automatics (`-ftrivial-auto-var-init=zero` *and* `=pattern` both still flake);
  and anything AddressSanitizer sees — under ASan it is 12/12 clean with no
  invalid access reported.

  **It is a heisenbug, and that is what makes the usual bisection useless.** Any
  instrumentation in the affected translation unit makes it vanish: a read of `Y`
  before the differencing, one extra term in an existing `BOOST_TEST_MESSAGE`, a
  store into a file-scope array. So do `-fno-strict-aliasing` and
  `-fno-tree-vectorize` — and **that is the trap**: with *every* codegen
  perturbation hiding it, "flag X makes it pass" carries almost no information,
  and reading `-fno-strict-aliasing` as evidence of an aliasing violation would
  be reading noise. The only reliable signal is the one asymmetry: adding a
  member to `SystemSolver` reliably *creates* it. Change what is computed, or
  change the compiler; do not try to print your way to it.

  **Scope, as measured.** `MaNTA` itself — the solver binary, built without
  `-DTEST` from a different object set — produced **bit-identical netCDF output
  over 8 runs** of `Tests/RegressionTests/AuxVarTest.conf`, the aux-variable
  fixture, with the inert member in place. So the run-to-run variation is
  confined to the unit-test binary, which points at the header-only
  `fdjac::jacobian` being inlined into the test TU rather than at the solver. That
  bounds it; it does not clear it, because a deterministic wrong answer is still
  wrong and nothing here has checked the solver's numbers against anything but
  themselves.

  **g++-14 was dropped from CI for this and is back on two legs**, `Build + tests
  (g++-14)` (the runner image's, 14.3.0) and `Build + tests (almalinux:10, gcc 14)`. The
  coverage job stays on g++-15, and the Eigen 5.0.1 legs on g++-15 and
  clang++-19. A failure on either gcc 14 leg in a test that differences the
  residual, by the drift above, is this defect rather than the change under
  review. Both pass every suite (2026-11-07): the runner's g++ 14.3.0 and
  AlmaLinux 10's gcc 14.3.1, Red Hat's build of the compiler RHEL 10 keeps for
  the life of the release. The release build warns below 14.3; `TODO` has the
  full reproduction.

* **gcc and clang do not diagnose the same things, so build with clang
  occasionally** — that is what CI's clang matrix legs are for. (CI is nine
  `build-and-test` legs: g++-14/15/16 and clang++-19/20/21 against the distro's
  Eigen 3.4.0, plus g++-15 and clang++-19 against Eigen 5.0.1, plus g++-15 with
  `MANTA_OPENMP=ON`; then three container legs, Fedora with and without OpenMP
  and AlmaLinux 10 on its system gcc 14, which keep the build's notions of a
  system prefix — `/usr/lib64`, pkg-config-discovered netCDF, EPEL — from
  quietly becoming Ubuntu-specific.) gcc never
  diagnoses a polymorphic base with a non-virtual destructor; clang does
  (`-Wdelete-non-abstract-non-virtual-dtor`), and it reports it at the point of
  *destruction* inside libstdc++, once per instantiating translation unit, which
  makes the message look like a standard-library problem rather than yours. That is
  how `MagneticField`'s missing virtual destructor was found.

  Until `283b9a3` this entry also warned that `-Wno-parentheses` was applied
  globally and that on gcc it silently takes `-Wdangling-else` with it, so gcc
  could not report a dangling `else` and only clang would. **That suppression is
  gone**, along with `-Wno-deprecated-literal-operator`; `-Wall` enables
  `-Wparentheses`, so gcc now diagnoses a dangling `else` like everything else,
  and under `-Werror` it is an error rather than a warning.

  Worth keeping the reason they went, because it generalises. Both existed to
  silence *third-party* headers — `-Wno-deprecated-literal-operator` for toml11's
  `operator""_toml`, declared without the space C++23 wants — and both became
  unnecessary once those headers moved to `-isystem`, which suppresses their
  warnings at source. What they went on doing in the meantime was hiding defects
  in *our* code: a global `-Wno-` outlives whatever it was added for, and nothing
  reports that it has stopped earning its place. Prefer `-isystem` on the
  dependency to a blanket suppression on the project.
* **With clang, the libstdc++ version is part of the configuration.** clang selects
  the newest GCC installation on the box, so a local clang build and CI's clang
  legs need not use the same standard library: CI gets the `ubuntu-24.04` image's
  libstdc++ 14 (14.2.0), a box with g++-15 installed gets libstdc++ 15. So "it
  builds with clang here" is weaker evidence than it looks. Pin the library to
  check portability: `--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/14`, or
  extract noble's `libstdc++-14-dev` .deb and point `-nostdinc++ -isystem` at it
  when the patch level matters.

  It has cost one red CI already. `std::bind_front` converted to `std::function`
  is rejected by clang ≥ 20 with libstdc++ < 14.4: libstdc++ gives
  `_Bind_front::operator()` two implementations chosen by
  `#if __cpp_explicit_this_parameter`, clang defines that macro only from clang 20,
  and the explicit-object-parameter branch failed `std::function`'s `_Callable`
  probe until 14.4. `SystemSolver::setInitialConditions` and `DGSoln::AssignU` use
  lambdas rather than the bind family for that reason — don't reintroduce it.

  **And a second: `std::format` of a `std::vector` needs libstdc++ 15.** P2286's
  range formatters landed there, so formatting a container whole compiles on a box
  with g++-15 and is a `static_assert` inside `<format>` on CI's clang legs —
  *"std::formatter must be specialized for each type being formatted"*, naming
  `<format>` and `variant` and nothing in this tree. What triggered it was adding
  `std::vector<unsigned int>` to `ConfigSchema::Value` for the ladders without
  adding it to the vector branch of `main.cpp`'s `defaultText`, so it fell through
  to the generic `std::format("{}", x)`. Every vector alternative of that variant
  has to be named in that branch, which formats element by element. All five gcc
  legs were green and all five clang legs red, which is the signature — a build
  error that splits the matrix by compiler is almost always the standard library
  rather than the compiler.

  **Reproduce it locally before pushing a fix rather than after.** Both halves of
  CI's configuration are installable here, and the check costs a syntax-only pass:

  ```sh
  clang++-19 -std=c++23 --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/14 \
      -fsyntax-only -I. -Iextern/toml11/include main.cpp
  ```

  That gave 4 errors before the fix and 0 after — the same 4 CI reported. Run it
  *without* the fix too: a clean result from a probe that never reproduced the
  failure is evidence of nothing.
* **Third-party includes must be `SYSTEM`.** An imported target's include
  directories are already treated that way; anything added by hand needs
  `target_include_directories(... SYSTEM ...)`, as `manta_vendored` and the netCDF
  and Eigen fallbacks in `cmake/MantaDependencies.cmake` do. `-Werror` is on, and
  Eigen's own headers do trip `-Wunused-but-set-variable` under clang — reachable
  only from the pybind11 build, which pulls in `SparseCore`. Adding a dependency
  without `SYSTEM` re-arms that.
* **...but never hand the compiler a directory it already searches.** Passing a
  default system directory with `-isystem` is not a no-op: gcc and clang both
  de-duplicate it, dropping the directory from its proper place at the *end* of the
  system chain and searching it where the flag appeared — ahead of the libstdc++
  headers. `<cstdlib>` then does `#include_next <stdlib.h>`, which only considers
  directories *after* the one holding it, so every translation unit dies with

  ```
  /usr/include/c++/16/cstdlib:83:15: fatal error: stdlib.h: No such file or directory
     83 | #include_next <stdlib.h>
  ```

  `NETCDF_DIR=/usr` did exactly that, which is what a package-manager install means
  on Debian/Ubuntu, and `EIGEN_DIR=/usr/include` did the same. `Makefile.config`
  carried a compiler probe and a `sysinclude` filter for it; **CMake does the
  filtering itself**, stripping anything in `CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES`
  from the flags it generates, so the filter is gone. That is a property to keep
  testing rather than to trust: CI configures a scratch build directory with
  `-DCMAKE_PREFIX_PATH=/usr` and greps `compile_commands.json`, on *every* leg,
  because the implicit-directory list comes from a compiler probe whose output
  differs between gcc and clang.
* **`FindBLAS` left to itself does not pick what `-lblas` picked, and the
  difference can be fatal to the Python module only.** `MANTA_BLAS_VENDOR` defaults
  to `Generic` — a plain `-lblas`, the distribution's alternatives symlink — for
  this reason. Asked freely, `FindBLAS` walks its vendor list and on a box with
  Intel's libraries takes the *layered* MKL link (`mkl_gf_lp64` + `mkl_gnu_thread`
  + `mkl_core` + `libgomp`). Both are MKL on such a box; `-lblas` there is
  `libmkl_rt`, the dispatch layer that initialises itself. The layered link with
  the GNU threading layer is unsafe to `dlopen`, and importing a C extension *is* a
  `dlopen`: the module died mid-solve and took the interpreter with it, leaving
  pytest to report a bare exit 2 with no traceback, while the standalone solver —
  linked from the very same objects — ran the whole regression suite. **That
  asymmetry is the signature**, and the obvious reading of it ("CMake found MKL,
  the Makefile found `-lblas`, so this is reference-versus-vendor") is wrong.
* **A find_package can be overruled by a dependency's own config file, silently.**
  `SUNDIALSConfig.cmake`, when SUNDIALS was built with LAPACK on, writes the BLAS
  *its own* configure resolved straight into the cache as a hardcoded path list,
  before calling `find_dependency(LAPACK)`. `set(... CACHE ...)` without `FORCE` is
  a no-op when the entry exists — but when it does not, CMake *removes the normal
  variable of the same name from the calling scope*, and `FindBLAS` leaves
  `BLAS_LIBRARIES` a normal variable. So MaNTA's choice was replaced by whatever
  machine SUNDIALS happened to be built on, and `BLAS::BLAS` followed it.
  **Ordering alone does not save you** — the BLAS block already ran first.
  `cmake/MantaDependencies.cmake` writes its answer into the cache with `FORCE`,
  and the configure summary prints `BLAS_LIBRARIES` *after* `find_package(SUNDIALS)`
  precisely so a recurrence is visible rather than inferred.
* **`CMAKE_CXX_COMPILER_ID` distinguishes gcc from clang** for the few flags that
  differ: `-fprofile-abs-path` (gcc-only, a hard error on clang),
  `-fno-inline-small-functions` / `-fno-default-inline` (gcc-only, ignored with a
  warning by clang), and `MANTA_GCOV`, which is `gcov-15` for gcc but has to be
  `llvm-cov gcov` for clang. `-flto=auto` is fine on both — clang has accepted it
  as a spelling of full LTO since clang 17, and the CI matrix starts at 19. Two
  flags are *probed* with `check_cxx_compiler_flag` rather than assumed:
  `-march=native` and `-Wno-invalid-feature-combination`, the latter because an
  unknown `-Wno-` name is itself an error under `-Werror`.
* **`MANTA_GCOV` must match the compiler that wrote the `.gcno` files**, and it
  is derived from `CMAKE_CXX_COMPILER_VERSION`, not from the compiler's *name*.
  The Makefile substituted `gcov` for `g++` in `$(CXX)`, which works for `g++-15`
  and does nothing whatever for `/usr/bin/c++` — leaving a bare `gcov`, i.e. the
  distribution's default. That is gcov-13 on ubuntu-24.04, whose image ships gcc
  12/13/14 with 13 as the default while the workflow builds with `g++-15`. gcovr
  then exits 3 with `AdjointVectors.gcno:version 'B42*', prefer 'B33*'`, which it
  promotes to a hard error, and the coverage job fails with exit 64 on CI while
  passing locally. Note how easily this hides: on a box whose default `gcov`
  happens to match its default `c++` — as the development box does — the broken
  derivation gives the right answer. Under the Makefile it additionally needed
  `GCOV` derived *outside* `ifdef COVERAGE`, because the parent make ran gcovr and
  only the child had `COVERAGE=on`; a Coverage build directory has no such split.
* **A `add_custom_target` COMMAND is not shell-quoted unless you say `VERBATIM`,
  and the failure is a shell syntax error attributed to nothing.** The `coverage`
  target passes gcovr a filter regex — `[A-Za-z0-9_]+\.(cpp|hpp)$` — and without
  `VERBATIM` the parentheses reached `/bin/sh` bare:

  ```
  /bin/sh: 1: Syntax error: "(" unexpected
  ```

  after all three suites had run to completion, so the cost was twenty-three
  minutes of instrumented tests and no report. The same target passes
  `MANTA_GCOV` around, which is the two words `llvm-cov gcov` under clang, so it
  has a second reason to need it. Any custom command carrying a regex, a glob or
  an argument with a space wants `VERBATIM`.
* **`gcovr` is looked for beside `Python3_EXECUTABLE`, not just on `PATH`.**
  `pip install gcovr` into a virtualenv puts it in that environment's `bin/`,
  which is on `PATH` only if the environment has been activated — and the point of
  CMake finding the interpreter itself is that it need not have been. Searching
  `PATH` alone made the `venv` and `coverage` targets disagree about whether gcovr
  existed.
* **A restart used to have its trace thrown away.** `setInitialConditions`
  finished every restart with `EvaluateLambda()`, which sets `lambda` to
  `{{u}}` -- the average of the two cell traces (`DGSoln.hpp`) -- and that is not
  the equation `lambda` solves. The HDG trace row is
  `Csigma sigma + Cq q + G_c u + H lambda = L(t)`, so applying the average to a
  file that already holds a converged trace replaces it with something that
  solves nothing: measured on a `TestDiffusion` round trip at
  `AbsoluteTolerance = 1e-8`, that one call takes the weighted residual from
  2.6e-3 to 556. It is why a restart needed roughly ten times as many residual
  evaluations inside `IDACalcIC` as a cold start. What changed is *not* the order
  of the two calls -- `ApplyDirichletBCs` still runs first, and the comment at the
  site says why -- but that `EvaluateLambda` became conditional on
  `!sameDiscretisation && !sameGrid`. So the copy path and a degree projection
  over the same mesh never reach it and keep the datum, while a restart onto a
  different mesh still runs it and behaves exactly like a cold start.

  **The trace is kept whenever the *mesh* matches, not only the discretisation.**
  `lambda` has no polynomial degree — `DGSoln::Map` gives it `nCells + 1` entries
  and no basis — so a change of degree leaves it transferable verbatim even though
  `copy()` refuses the state as a whole. That matters beyond `lambda` itself,
  because the `q` row carries a `<lambda, v n>` term: on a `LinearDiffusion`
  restart coarsened from `k = 4` to `k = 3` at `atol = 1e-10`, keeping the trace
  takes the `q` block from 7.3e7 to 3.2e-7. Only a genuine remesh rebuilds it.
* **A Dirichlet trace entry is written by hand or it is wrong, and it has to be
  rewritten every time the state is reported.** Its row *and column* in
  `K_global` are identically zero, `imposeDirichletTraceRows` pins the correction
  to zero and `residual` never writes the row, so it is an unknown appearing in no
  equation: nothing in the integration can move it, and it keeps whatever was last
  stored there. `setInitialConditions` seeds it; that used to be the only write, so
  a run with **time-dependent** Dirichlet data reported `g_D(t0)` for ever. Measured
  on `MatTest`, whose `g_D` decays like `exp(-t pi^2 / 4)`: at `t = 0.5` the restart
  file's lower-face trace held 0.99999993 against a datum of 0.29121, with the first
  interior trace node at 0.28962 -- discontinuous from its own neighbour by a factor
  of three.

  `ApplyDirichletBCs(y, t)` is therefore called at each point the state is settled
  and about to be read: after `IDASolve` returns, at the top of `writeSteadyState()`,
  and on the steady-solve failure path. One call covers every reader, because `y`
  aliases the `N_Vector` `IDASolve` writes its output into and the netCDF slice, the
  `.dat` files, the restart file's DOF vector and `yJac` all read that memory. **It
  reaches no equation**: `IDASolve` treats `Y` as an output and resumes from its own
  internal state, so a write between calls is discarded, and the cell rows take the
  datum from `RF_cellwise` as they always have -- `MatTest`'s `.nc` is byte
  identical across the change, its restart DOF vector bit identical on all 388
  entries that are not one of the four trace DOFs, at the same 25 residuals and 11
  Jacobian builds.

  Note the time argument. `ApplyDirichletBCs` used to read the member `t`, which is
  assigned `t0` in `setInitialConditions` and never moves again, so a call added
  without it would have written `g_D(t0)` and looked like it worked. Any new
  reporting path needs the same call; `the_reported_dirichlet_trace_follows_the_
  boundary_datum` and the ladder equality test are what would notice one that
  forgot.

  **The two *seeds* still differ, deliberately.** A cold start runs
  `ApplyDirichletBCs` and then an unconditional `EvaluateLambda`, which sets every
  trace entry to `{{u}}` and so overwrites the datum; a restart that keeps its
  mesh skips `EvaluateLambda` and keeps it. So a cold steady solve of
  `LinearDiffusion` at k = 3 on eight cells seeds 0.9999991 at a face whose datum
  is 1, where a degree ladder seeds 1 -- identically at every tolerance, since
  nothing moves that entry. Making the cold path match was tried and reverted:
  `systemsolver_init_tests` holds the initial trace to the initial function at
  the faces, and its `exp(-25x^2)` is 1 at an axis whose datum is 0, so pinning
  the face would hand `IDACalcIC` a jump of 0.9 where `{{u}}` is smooth. Both
  are defensible *guesses* for an initial condition that breaks its own boundary
  condition, and since every reported state carries the datum, no reader sees
  the difference.
* **`sigma` is loaded on a copy-path restart, not recomputed, and that is a
  measurement too.** `DGSoln::copy` brings `sigma` across with everything else and
  `ApplyDirichletBCs` touches only `lambda`, so `assignSigmaFromFlux` would rebuild it
  from bit-identical inputs — at the price of a full `ComputePhysics` over every
  node, which is *exactly one residual evaluation's worth of physics*
  (`residual` makes the same call, `SystemSolver.cpp:1329`). It also evaluates
  `Sources` for every variable and `AuxG` for every auxiliary one and drops both,
  since only the flux is used. On a copy-path restart, which now skips
  `IDACalcIC` entirely, that was half of all the physics `initialize()` did.

  The trade is real and small: a rebuilt `sigma` satisfies its row *exactly*,
  where the file's satisfies it only as well as the previous run's Newton
  converged. Measured on the `sigma` row, recomputed against loaded —
  `LinearDiffusion` 4.3e-19 / 1.5e-18 (both round-off), `AuxVarTest` 6.9e-18 /
  5.6e-9, `nonlin` 3.5e-18 / 4.1e-7. No outcome moves: the whole restart
  round-trip tolerance matrix is unchanged. And the loaded value is the more
  faithful one — it is the `sigma` the previous run was actually integrating with
  when it wrote the file, where the rebuilt one is a state that run never had.
  The *projection* path still rebuilds it, because a degree change leaves the
  stored coefficients in the wrong space.
* **`y'` is loaded on a copy-path restart too, and that one is not a saving but
  a correctness fix.** `setInitialConditions` builds `dydt` by solving `du/dt`
  out of the `u` row and leaving every other component at zero. On a cold start
  or a projected restart `IDACalcIC` runs and IDA picks its own first step, so
  the zeros are harmless; on the copy path `IDACalcIC` is skipped, and
  `IDA_YA_YDP_INIT` would hold the algebraic `y'` fixed anyway. IDA's predictor
  then sees sigma, q, lambda, the aux variables and the field standing still
  while they move, and the first step's error estimate goes like `h |y'|`
  instead of `h^2`: measured on `AuxVarTest`, 4.1e4 at the cadence and falling
  only in proportion to `h`, eight error-test failures of the ten IDA allows. So
  the copy path takes the file's `dYdt` -- IDA's own derivative when it wrote the
  file -- and *then* solves `du/dt` over it as before. Not the file's `du/dt`:
  that is an interpolant at the output time and satisfies the `u` rows only to
  IDA's tolerance, a weighted residual of 0.3 on the warm `TestDiffusion`
  restart against 0.0026 with the solve, which
  `a_warm_start_from_a_restart_file_does_not_run_calcic` holds below 0.01.
  `psi_round_trips_through_a_restart` compares every other component with the
  file bit for bit; with the old zeros, 56 of the 58 entries that are not `u`
  differ.

  The restart then takes the steps a consistent state allows, which at loose
  tolerances can land it further from an uninterrupted run than the old one did
  -- the old first step failed down to a tiny `h` and crept forward, accurate by
  accident. Compare restarts at tight tolerances: on `LinearDiffusion` at
  1e-6 / 1e-8 the restarted run is 1.8e-7 from a 1e-10 reference against the old
  2.0e-7, in 36 steps against 48 and with half the error-test failures.
  `test_a_run_can_be_restarted_from_its_own_output` runs that way for this
  reason.
* **`setRestartValues` recovers boundary data only for a case that has none.**
  The `LowerBoundary`/`UpperBoundary` defaults read `uL`/`uR`, and a case may
  fill those itself -- every `AutodiffTransportSystem` does, from its config --
  so recovering them from the restarted profile replaced the case's data with
  values sampled off the solution. HDG imposes Neumann and mixed data weakly, so
  `q_h` at the face is not the datum: `ADTest`'s zero-flux axis resumed as a
  flux of 2.7e-4, the resumed run solved a different problem, and at rtol 1e-6
  its first step failed ten times with a `dsm` of 1.17 that no `h` moved -- the
  inconsistent-state signature, from a state that was consistent with the
  problem it was written by. `uL`/`uR` are now recovered only when absent, or
  when an earlier restart recovered them (`lowerFromRestart`), and a Dirichlet
  end takes the trace entry, which holds `g_D(t)` exactly.
  `a_restart_keeps_the_boundary_data_the_case_owns` is the guard; the same call
  is how `DegreeAdaptation` and `MeshAdaptation` hand state between levels, so
  those were resampling an autodiff case's boundary data at every rung too.
* **A cold start and a projected restart solve for their algebraic `y'`,
  exactly, after `IDACalcIC`.** `IDA_YA_YDP_INIT` makes algebraic *values* and
  differential *derivatives* consistent and leaves the algebraic derivatives at
  zero. On a projected restart -- mid-run, first step at the cadence -- that zero
  failed the error test ten times at a cadence of `t0 / 5`; on a cold start it
  forced the first step below `MinStepSize`'s default at a tight tolerance, and
  10 of the 17 regression configs failed at 1000x their tolerances (all 17 run
  now, and 4 at 10x). `consistentAlgebraicDerivatives`
  (`Solver.cpp`) solves for them from the requirement that every row of the
  residual stays zero along the trajectory, `F_y y' + F_y' u'' + F_t = 0`, with
  `u'` given and `u''` and `z'` the unknowns. Where no algebraic row reads `y'`
  that is `G_z z' = -G_t - G_u u'` and `u''` is a by-product; where one does --
  `ScalarTestLD3`'s controller reads `dM/dt` -- its row reads `u''`, which only
  the differentiated differential rows pin down, and setting `u'' = 0` there
  gives a `y'` contradicting its own constraint. `J(alpha) = F_y + alpha F_y'`
  solves the whole system to O(1/alpha) with `x_d = u' + u''/alpha`:
  `J x = alpha F_y' u' - F_t + F_y P_d (x_d - u')`, the last term iterated by
  a residual difference -- four or five passes and one Jacobian build on the
  fixture. **`alpha` sets the convergence rate, not the answer, and the solve
  finds its own.** Each pass contracts by about `s / alpha`, `s` the fastest
  rate in the differential rows, so `alpha` has to beat the stiffness. It
  starts at 1e8 and, when a pass contracts slower than 1e-3, is multiplied by
  the shortfall against 1e-6 and the Jacobian rebuilt, up to a cap: 1e10 where
  an algebraic row reads `y'`, since that row's `alpha F_y' x_d` and
  `alpha F_y' u'` cancel to its answer with an error of about
  `alpha eps |F_y' u'|`, and 1e14 otherwise. It must not be tied to `delta_t`:
  that was `1e8 / delta_t`, which on Shestakov's `delta_t = 1e3` stalled and
  handed IDA an algebraic `y'` 4-18% out on every mesh.
  `the_algebraic_derivative_solve_raises_alpha_until_it_converges` starts it at
  1 and requires the default start's `y'`;
  `algebraic_derivatives_do_not_depend_on_alpha_where_an_algebraic_row_reads_du_dt`
  requires `ScalarTestLD3`'s three starts to agree. `G_t` is the case's own explicit time derivative
  (`dSigmaFn_dt`, `dAuxG_dt`, `dLowerBoundary_dt`, ... -- zero by default) through
  `explicitTimeDerivative`, which assembles `dF/dt` at fixed state with the
  residual's own code on a zero state. **A missing hook is checked for, not
  trusted**: a forward difference of the residual in `t` gives `G_t` to ~1e-8
  for any case, and where the hooks disagree with it beyond that the difference
  is used and the case is warned about. A case that makes its data depend on `t`
  and declares nothing otherwise starts from a `y'` contradicting its own
  boundary, which is *worse* than zero in the cells at that boundary --
  `MatrixDiffusionTest`, missing `dLowerBoundary_dt`, ran at 1000x with zeros and
  failed its first step without the check. One residual per pass, and three more. The
  restart's counts also survive the `IDAReInit` that hands IDA the derivatives
  (`idaResidualEvalsBeforeReinit`), which clears IDA's counters.
  `a_cold_start_begins_with_consistent_algebraic_derivatives` is the guard.

* **`RF_cellwise` and `L_global` hold *time-dependent* boundary data, and only
  `updateBoundaryConditions(t)` may fill them.** `initialiseMatrices` sizes and
  zeroes them; `setInitialConditions` calls `updateBoundaryConditions(t0)` before
  solving the initial `dydt` out of them, and `residual` / `updateMatricesForJacSolve`
  refresh them at their own time. `initialiseMatrices` used to fill them itself at
  a hardcoded `t = 0.0`, which was wrong twice over: a run with `t0 != 0` built its
  initial condition from the wrong boundaries, and because `initialize()` skips
  `initialiseMatrices` when already initialised, a second run on the same solver
  solved its initial `dydt` out of the *previous run's final-time* boundary values.
  That second effect is half of what made a second integration fail — see
  `Tests/README.md`. Nothing in the tree notices a `t0` error, because every
  fixture starts at zero, so `the_initial_condition_uses_boundary_data_at_t0` is
  the only thing standing between that and a silent return.
* **`OutputFilename` names the output, and only its *basename* survives.**
  `loadSolverConfig` fills it from the config file's stem when the key is absent,
  so a run still defaults to `myrun.conf` -> `myrun.nc`; `Solver.cpp` then takes
  `inputFilePath.filename()` of it. `filename()`, **not** `stem()`: the value it
  is given is already a base name, and stemming it a second time would turn
  `run.v2.conf` into `run.nc`. The directory part is dropped, so `.nc` / `.dat` /
  `.restart.nc` still land in the current directory whatever path
  `OutputFilename` carries — `OutputFilename = "runs/case7"` writes `./case7.nc`.
  That is pinned by `test_output_filename_keeps_only_the_basename`, which records
  it as behaviour to change deliberately rather than by accident. An explicit
  `RestartFile` is *not* filtered that way and is opened as given.
* **Not every `.nc` in the tree is output.** `clean_data` sweeps generated data
  from the directories listed in `cmake/MantaCleanData.cmake`, sparing
  `*.ref.nc` / `*.ref.dat`.
  `Tests/UnitTests` is deliberately absent: its data files are tracked test
  *inputs* — `testic.nc` (`AutodiffTest.cpp`) and `MatrixDiffusion.restart.nc`
  (`SystemSolverTests.cpp:378`) — and the second has no `.ref.` in its name, so
  the keep-pattern would not save it. Check tracked status, not the filename,
  before adding a directory there. Nothing it sweeps comes from a build or a
  suite, which write only into the build tree; it is for runs started by hand
  inside the checkout. `python` is absent for a
  different reason: since the drivers moved out to `python-examples/` and
  `python-physics/`, nothing writes output there. `.h5` and `.pkl` are not in the
  pattern list either — the DESC equilibria under `python-physics/stellarator/`
  are expensive, and `python-physics/mirror-plasma/land.pkl` is generated once by
  `landreman.py` rather than by a run.
* **Unanchored `.gitignore` patterns match at every depth.** The root scratch
  entries (`Plots/`, `runs-for-bhavin/`, `scalar-tests/`, `toy-model/`) are
  written with a leading slash for that reason: unanchored, `toy-model/` also
  ignored `python-examples/toy-model/`, so the example was left out of a commit
  with nothing to say so. `git check-ignore -v <path>` names the line
  responsible.
* **`printSources` reads the source cache through a basis of the residual's
  order.** With `Superconvergent = true` the cache holds `k+2` values per cell
  rather than `k+1`, so `SystemSolver::print` picks its basis and stride from the
  flag; hardcoding `k+1` there reads across cell boundaries.
* **netCDF is the default output; the `.dat` files are opt-in.** A run writes
  `<stem>.nc` and `<stem>.restart.nc` unless `WriteOutput = false`, which gates
  every netCDF and restart write in `Solver.cpp`. The plain-text gnuplot output
  needs `WriteDatFile = true`, and `<stem>.dydt.dat` / `<stem>.res.dat` need
  `WriteDebugDatFiles = true` *and* a `PHYSICS_DEBUG` build. Those two are
  deliberately **not** nested under `WriteOutput`: they are opt-in already, so a
  config asking only for `WriteDatFile` gets it. All three are accepted by
  `runManta` and `PyRunner::configure` alike — `WriteOutput` was read into an
  unused local on the Python side and read by nothing at all on the TOML side
  until the schema landed, while nine test call sites passed `WriteOutput: False`
  and went on writing the files they believed they had suppressed.
* **Tests reach private `SystemSolver` members** through `MANTA_TEST_PRIVATE`,
  which a `-DTEST` build widens to `public`. No friend declarations needed.
* **The extension's ABI suffix and the interpreter that imports it now come from
  the same place, and that retired a whole class of failure.** Worth knowing what
  it was, because a report of it may still be in flight. The Makefile named the
  module from `$(PYTHON_CONFIG) --extension-suffix` and took its headers from the
  same program, so the two matched each other but not necessarily the interpreter
  that would import them; `PYTHON_CONFIG` fell back to plain `python3-config`,
  which follows the distribution's unversioned `python3` symlink. On a box whose
  `python3` had moved ahead of `.venv`, `make python` *succeeded* while
  `python_tests`, `stubs-check` and `typecheck` all failed — each with a message
  pointing somewhere else. `stubs-check` was the worst: regenerating the stub
  needs the import too, so it failed to write one and then reported the committed
  `_manta.pyi` stale, which was a claim about a tracked file that was fine.
  `cmake/MantaPython.cmake` finds **one** interpreter — `$VIRTUAL_ENV`, else
  `build/venv`, else a `.venv` in the repo root — and pybind11 derives the headers
  and the suffix from it, so the three cannot disagree. Name a different one with
  `-DPython3_EXECUTABLE=...`; `setup.py` passes `sys.executable` for the same
  reason, so `pip install .` always builds for the interpreter doing the
  installing. If an import of `_manta` ever does fail, `ls <build>/python/manta/*.so` against
  `python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))'`
  is still the check — but the answer is now a build directory configured for a
  different interpreter, not a silent fallback.
* **gcov counts a templated line once per instantiation**, which makes
  `NetCDFIO.hpp` and `util/trapezoid.hpp` look far worse than they are. Judge
  those by distinct uncovered lines; `Tests/README.md` has the numbers.

## Known limitations

These are deliberate and documented, not oversights — see `Tests/README.md` and
`TODO` for the full versions:

* **No regression reference carries adjoint output**, so the regression
  driver's adjoint comparison prints `SKIPPING`. `WriteAdjoints = true` writes
  `G`, `G_p` and `z` into the netCDF output, but `AdjointTestProblem.ref.nc` was
  generated without it. The gradients themselves are verified through
  `PyRunner::getAdjointGradients` in `python/Tests/test_adjoint.py` and
  `test_adjoint_aux.py`, and `z` through `test_adjoint_on_demand.py`.
* ~~Restarting is fragile at tight tolerances, more so with `nAux > 0`.~~ Fixed.
  All three regression round trips now survive `1e-6 / 1e-8`; the ceiling that
  remains at `1e-8 / 1e-10` belongs to the cases (`MatTest`'s *uninterrupted* run
  fails there too) rather than to the restart path. Two fixes closed it, neither
  in the restart machinery: `setInitialConditions` discarding the converged trace
  a restart file carries, and `AuxVarTest`'s missing `dSigma_dPhi` block.
  `MatTest` stays at `1e-4` for cost, not capability — 1e-6 takes 101 s against
  6.0 s.
  A coupled restart is not in that class either — `psi` is copied out of the
  file and, being differential, held fixed by `IDACalcIC`, so it round-trips
  bit for bit at whatever tolerance the run itself survives.
* **A tier-2 field model cannot be written in Python.** `FieldModel` has no
  pybind11 class, so a Python run couples a field's own unknowns only through a
  C++ model named in the dict; `manta.EquilibriumModel` (`PyEquilibriumModel.hpp`)
  is tiers 0 and 1 written in Python. The equilibrium object a Python `Solve`
  returns is held in a `PyEquilibrium`, which takes the GIL to drop it, since
  the last reference may go from a C++ frame.
* ~~`python/Tests/test_reference_solutions.py::test_jax_aux_test` is a
  `strict=True` xfail.~~ Fixed. It was four faults in `manta.jax`, all reachable
  only with `nAux > 0`: `AuxGPrime` and `dAux_dp` take an extra argument ahead
  of the state and so need `ShiftedState_Decorator` rather than
  `MaNTA_Decorator`; `dgFn_dphi` was undecorated and indexed its result as a
  dict; and `JAXAdjointProblem` never bound `transport_system.aux`. See
  `Tests/README.md`, and note that the symptom the xfail *recorded* was not the
  symptom it *had* by the time it was fixed — re-run before theorising.
* **There is no C++ mirror plasma any more.** `PhysicsCases/MirrorPlasma.{cpp,hpp}`,
  `PhysicsCases/MirrorPlasma/` (`AmbipolarPhi`, `ConstantVoltage`,
  `PlasmaConstants`, `PlasmaDiagnostics`) and `PhysicsCases/CurvedMirrorPlasma/`
  were removed: `python-physics/mirror-plasma` is the implementation that is
  developed now, and two of them was one too many. `MirrorPlasmaTest.cpp`, the
  nine `Config/*.conf` files that selected it, `CylindricalMagneticField.py` (it
  generated the `Bfield.nc` only `useNcBField` read) and `util/mirror_plots.py`
  (it read `Var0`-style groups, so it had already been broken by the
  name-your-own-variables change) went with it.

  Three things survive that were shared. `PhysicsCases/MagneticFields.{cpp,hpp}`
  stays — `AdjointPlasma` includes it, though its field member is commented out,
  and `MagneticFieldTest.cpp` is now the *whole* of its coverage rather than a
  supplement, since nothing instantiates either field class. `AdjointPlasma`
  itself is untouched: every `PlasmaConstants` use in it was already commented
  out. And `AutodiffTransportSystem::MMS_Solution` remains as a facility no
  physics case overrides; `AutodiffSigmaTests.cpp` is what exercises it, with
  `MMS_Geometry` for a case that reads the geometry.

  The cost is real and worth naming: `plasma_init_tests` and
  `neutral_model_tests` are gone from CI, and the Python case's own suite is not
  run by the `python` CTest test (`pytest.ini` is `testpaths = python/Tests`)
  because it needs `desc` and `optimistix`. `Tests/README.md` records this.
* The `UseMMS` options on `LinearDiffusion` and `LinearDiffSourceTest` have been
  removed: the first's manufactured solution did not satisfy its own boundary
  conditions, and the second never applied `MMS_Source` at all. Order of accuracy
  is measured by `Tests/UnitTests/MMSConvergenceTests.cpp`, which builds its own
  manufactured problems.

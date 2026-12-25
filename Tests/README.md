# MaNTA test suites

Three suites, all registered with CTest (`ctest --test-dir build`), and all run
from the build tree: each starts in the build directory's copy of its source
directory, writes its output there, and reads its inputs from here. By hand,
`build/python/Tests/run-pytest` and `build/Tests/RegressionTests/run-regression`
are the launchers CTest itself uses, and work from any cwd.

| Test | Suite | Location |
|---|---|---|
| `unit` | Boost.Test C++ unit tests | `Tests/UnitTests/` |
| `regression` | Solver run against checked-in `.ref.nc` references | `Tests/RegressionTests/` |
| `python` | pytest suite for the pybind11 module | `python/Tests/` |

Each also has a build target of the same name plus `_tests` — `unit_tests`,
`regression_tests`, `python_tests` — which builds what it needs and runs that one
suite.

The Python suite writes its solver output into the *current directory*, not into
pytest's `tmp_path`: `OutputFilename` is passed to `setInputFile`, and
`Solver.cpp` keeps only `inputFilePath.stem()`. Tests that need output files
therefore use unique cwd-relative names and clean up after themselves; see
`test_output_filename_keeps_only_the_basename` in `test_runner.py`, which pins
the behaviour.

A run writes netCDF (`<stem>.nc`, `<stem>.restart.nc`) by default and no text
output at all; `.dat` files need `WriteDatFile` (and `WriteDebugDatFiles` for
the `.dydt.dat` / `.res.dat` pair), both off by default. Test cleanup code must
therefore treat `.dat` as optional.

`cmake --preset coverage && cmake --build build-coverage --target coverage`
builds with `--coverage -O0`, runs all three, and writes
`build-coverage/coverage/index.html` (numerical core + Python bindings) and
`.../physics.html` (`PhysicsCases/`, informational). See the README.

Note that the unit tests now run from the **build directory** rather than the
repo root, because CTest launches them there. Fixtures are unaffected — they are
reached through the absolute `TEST_DATA_DIR` — but a test that writes output and
cleans up after itself is doing so in `build/` now.

## Unit tests

Boost.Test in header-only mode (`boost/test/included/unit_test.hpp`), so there
is no `-lboost_unit_test_framework` link step -- `libboost-dev` is enough.
`Tests/UnitTests/main.cpp` defines the module; every other `.cpp` listed in
`MANTA_TEST_SOURCES` (`Tests/UnitTests/CMakeLists.txt`) contributes suites.

Two things worth knowing when adding a test:

* **Private access.** Tests exercise the HDG block assembly, the static
  condensation solve and the adjoint vectors directly, all of which are private
  to `SystemSolver`. A `-DTEST` build widens that section via
  `MANTA_TEST_PRIVATE` (`SystemSolver.hpp`), so no per-test friend declaration
  is needed. This replaced a scheme that befriended one generated struct per
  `BOOST_AUTO_TEST_CASE` and needed a new forward declaration in the header for
  every new test.
* **Fixture paths.** netCDF fixtures (`testic.nc`, `MatrixDiffusion.restart.nc`,
  `Bfield.ref.nc`) must be reached with `testDataPath()` from `TestPaths.hpp`,
  which resolves against the `TEST_DATA_DIR` baked in by
  `Tests/UnitTests/CMakeLists.txt`. Do not hardcode `./Tests/UnitTests/...`; that
  only works from the repo root, which is no longer where the binary runs.
* **A passing run is silent.** Several tests deliberately provoke output --
  they run the full solver, hand `ErrorChecker` a null pointer, or make the
  physics throw so `static_residual` has to report it. Wrap those calls in a
  `CapturedOutput` (`CapturedOutput.hpp`) so the noise does not bury a real
  failure. It redirects at the file-descriptor level. The project's own output
  is all `std::print`/`std::println` now, but that still lands in two different
  places -- `std::print(stderr, ...)` writes to the C `FILE*` while
  `std::print(ofstream, ...)` goes through the stream -- and SUNDIALS' error
  handler writes to stderr from C regardless. Only the descriptor is common to
  all three, so swapping `std::cout`'s streambuf would not do.

  Two rules when using it. **Capture the noisy call, restore, then assert** --
  Boost.Test writes failures to stdout, so an assertion that fires while
  captured is swallowed. And prefer asserting on `capture.text()` to merely
  discarding it: `ErrorChecker` and `logmsg` exist to say something useful, so
  checking *what* they printed is worth more than checking that they did not
  throw.

Run a single suite or case directly:

```sh
Tests/UnitTests/UnitTests --run_test=dg_approx_tests/grid_test --log_level=all
```

## Regression tests

`TestSolutions.py` runs the solver over each `.conf` and compares in four modes:
against a closed-form analytic solution, against a steady state, against a
checked-in `<name>.ref.nc`, and -- for three cases -- against itself via a
restart round trip. Tolerance is 5e-3, overridable with `--tolerance`.

**A reference comparison covers every solution field a run writes**: `u`, `q`,
`sigma` and `u_star` of each variable, the aux values and the scalar time series
at the root of the file, and a field model's group. Not the diagnostic groups a
case adds -- `AuxG` is the aux constraint's residual sampled between the nodes it
is enforced at, interpolation noise about zero -- and a reference that lacks a
field the run writes is an error, so a new output cannot go unchecked by default.

Each field is compared per output time, relative to the reference's norm there or
to the run's `AbsoluteTolerance`, whichever is larger: `||got - ref|| <= tol *
max(||ref||, atol)`. The floor is for a field the run holds at noise level --
PIDTest's mass error `E`, which its controller keeps near 1e-7 -- where a change
of step sequence is an O(1) relative change and means nothing. `q` and `sigma`
are held to twice the tolerance. The numbers behind both, measured on every
reference case (the worst field of each kind, relative per time slice):

| perturbation | `u`, `u_star` | `q`, `sigma` | aux values |
|---|---|---|---|
| g++-16 or clang++-19 against g++-15 | 4.2e-13 | 1.0e-11 | 1.6e-12 |
| `AggressiveTimesteps = true` | 9.9e-4 | 2.6e-3 | 2.3e-6 |
| `initialTimestep = 1e-6` | 2.2e-3 | 4.4e-3 | 1.1e-6 |

The binding case is `MatTest`, whose `q` moves twice as far as its `u` under a
different first step; elsewhere the ratio runs up to 30 (`LinearDiffusion`, where
both are far inside). So a change that moves the step sequence -- a new
factorisation, different error weights -- can be expected to pass, and a change
to the answer cannot hide in a field nothing looks at. That is not hypothetical:
making t0 output report the CalcIC-corrected state moved the t0 `sigma` of
`AuxVarTest` by 2.3e-2, invisible in `u` because `IDACalcIC` holds the
differential unknowns fixed, and the references written before it carried the
uncorrected values until every one was regenerated with this comparison.

The restart round trip runs to `t_final` in one go, then again in two halves via
a `.restart.nc` file, and requires the final states to match. It is the only
test of `WriteRestartFile` -> `StoreGridInfo` -> the restart branch of
`runManta` -> `setRestartValues`, and it is what would catch a repeat of the
clustered-grid contiguity defect (a grid rebuilt from a restart file must
compare *equal* to the one that wrote it).

**All three round trips survive 1e-6 / 1e-8** -- see the measured table beside
the calls in `TestSolutions.py`.

The ceiling above that belongs to the *cases*, not to the restart path. At
1e-8 / 1e-10 `MatTest`'s **uninterrupted** run fails as well, so nothing there
implicates restarting; the other two resume-fail with `IDA_ERR_FAIL` (-3).
`LinearDiffusion` and `AuxVarTest` run at 1e-6; `MatTest` stays at 1e-4 because
1e-6 costs 101 s against 6.0 s for agreement of 2.7e-10 that nothing needs.

Two things are load-bearing for that, and both are easy to undo by accident:
`setInitialConditions` must keep the trace a restart file carries rather than
rebuilding it with `EvaluateLambda()`, and `AuxVarTest` must declare
`dSigma_dPhi` for *both* variables (both described below).

`.ref.nc` files are committed -- `.gitignore` has `*.nc` with a `!*.ref.nc`
negation.

**`AuxVarTest.ref.nc` has been regenerated twice, both times because the case was
running too loose to pin a solution at all.** That is the thing to understand
before touching it again: a reference is only a reference if the run that made it
is more accurate than the tolerance it is compared at, and for years this one was
not.

The first regeneration followed the `dAux_Mat` column-layout fix (see the
paired-implementations section below); the old reference came from `f35e3ee`, the
commit that introduced that defect, so it recorded a run whose Jacobian was
missing `dG/du` entirely.

The second followed a *second* missing Jacobian block in the same case.
`SigmaFn` adds `(a - u*u)` to **both** variables' fluxes, but `dSigma_dPhi`
declared the derivative only for variable 0. On the constraint manifold
`a = u*u`, so the stray term vanishes and nothing notices -- and a warm start is
precisely the state that is *off* the manifold, where Newton then diverged.
Finite-differencing `residual` against the assembled Jacobian put the `sigma[1]`
block out by 98% of the residual scale before the fix and 4.2e-9 after it, every
other block unchanged. The fix declares the derivative rather than removing the
term from `SigmaFn`, so the physics -- and the solution -- are untouched.

Both times the trigger was the same and was not the fix: at
`RelativeTolerance = AbsoluteTolerance = 1e-2` **the case's own answer is 4.1%
from the converged one**, against a comparison tolerance of 5e-3. Measured
against a rtol = 1e-10 run of the same discretisation:

| run | max relative L2 from converged |
|---|---|
| the 1e-2 configuration | 4.1e-2 |
| 1e-4 / 1e-6 | 3.5e-5 |
| **1e-6 / 1e-8 (now)** | **4.2e-7** |

So any change that moved the Newton path moved the output past the threshold
without either answer being wrong -- the two 1e-2 answers straddle the converged
one, each 1-4% out. The reference was pinning a step sequence.

`AuxVarTest.conf` now runs at `1e-6 / 1e-8`, four orders inside the comparison,
and the reference is a solution. What that buys, measured by forcing different
step sequences on the tightened configuration (`initialTimestep`, `MinStepSize`
within its working range, `AggressiveTimesteps`): the answer moves by **at most
1.8e-6**, where the same class of change used to move it by 0.93% and fail.

Two costs, neither of them free:

* **`MinStepSize` is load-bearing and must stay in the config.** At the default
  1e-7 the case dies with `IDA_ERR_FAIL` (-3) at these tolerances. The limit is
  between 1e-8 (fails) and 1e-9 (works); the config sets 1e-12.
* **An explicit `initialTimestep` above ~1e-4 now fails** where 1e-3 worked at
  1e-2. Nothing in the tree sets it for this case -- the default of 0 lets IDA
  choose -- but a first step too large for the requested accuracy is not
  recoverable, which is the same family as the `MinStepSize` floor.

Runtime went from 0.07 s to 0.15 s.

**`AuxVarADTest.ref.nc` was regenerated for the same reason, and its config
tightened the same way.** It is the same problem written on the autodiff layer,
and it ran at `1e-2` too. Its closed-form comparison is at the final time, where
it is two orders inside the suite's tolerance, but the reference comparison is at
every output, and at `t = 1` the `1e-2` answer was 1.46% from converged. Changing
the default error weights to `AlgebraicMax` moved that answer to 0.49% from
converged -- three times *closer* -- and failed the comparison at 1.95%. At
`1e-6 / 1e-8` (and `MinStepSize = 1e-12`, without which it dies on the first
step) both weight schemes are within 8.4e-7 of a rtol = 1e-10 run at every
output, and the new reference is that run.

Earlier references are kept out of the tree; recover one from
`git show <commit>:Tests/RegressionTests/AuxVarTest.ref.nc` if a comparison ever
needs repeating.

## Reading the coverage number

One caveat before chasing the headline percentage: **gcov counts a templated line
once per instantiation**, and `NetCDFIO.hpp` is almost entirely templates
(`AddVariable`, `AppendToVariable`, `AppendToGroup`) instantiated from several
translation units.

That one 128-line header is reported as **625 lines**, of which only 18% are
covered -- yet just **39 distinct source lines** are actually uncovered. It
contributes roughly 40% of the whole uncovered total on its own and depresses
the in-scope figure by about 8 points:

```
headline (as gcovr reports it)                    3726/4920 = 75.7%
NetCDFIO.hpp counted once per source line         3698/4423 = 83.6%
```

`util/trapezoid.hpp` (75%, 17 distinct uncovered lines out of 191 reported),
`Logging.hpp` (75%, 6 distinct) and `DGApprox.hpp` (86%, 10 distinct) are
distorted the same way, less severely.

**Writing tests for it makes the reported denominator grow, not shrink.** Adding
`NetCDFIOTests.cpp` took the header from 551 reported lines to 625, because each
distinct callable passed to `AddVariable`/`AppendToVariable` is a new template
instantiation with its own line records. The distinct uncovered lines really did
improve (48 -> 39) but the percentage only moved from 7% to 19%. The metric is
structurally unable to reflect progress on this file.

`gcovr --merge-mode-functions` does not help either -- it merges functions, not
per-instantiation line records (all three modes give identical output).

So: treat the headline as a floor, and judge work on this header by the count of
*distinct* uncovered lines, not by its percentage.

**And a number is only worth reading if the Python suite ran against the
instrumented module.** Each build directory has a package of its own, at
`<build>/python/manta/`, and `conftest.py` exits unless `manta` and its extension
were both imported from the build under test -- an installed `manta` ahead on
`sys.path` would otherwise give a passing suite and a report that never mentions
the binding layer. If a binding-layer figure ever looks impossibly low, that
check is the first thing to suspect.

## The scalar (bordered) path in solveJacEq

`SolveJacTests.cpp` builds the Jacobian by finite-differencing `residual` under
IDA's convention (`J = dF/dY + cj dF/dY'`) and requires the vector the linear
solve returns to satisfy `J dy = g`. With `nScalars = 0` that passes at 3e-10.
With `nScalars = 3` (`ScalarTestLD3`) it came out **O(1)** -- and not only in the
scalar rows, so it did not say whether the fault was in `solveJacEq`'s bordered
elimination or in the physics case's hand-written derivatives.

`ScalarJacobianTests.cpp` settles it by supplying scalar systems whose Jacobians
are known in closed form:

    d_t u = d_x( kappa d_x u ) + COUPLING * mu        G = mu - BETA * Int u dx

so `v = COUPLING`, `w = -BETA * Int phi`, `N = 1`, with a differential variant
(`G = d(mu)/dt - BETA * Int u dx`, giving `N = alpha`) run at two values of
alpha, because with an algebraic scalar the `alpha * dG/dmu'` term is identically
zero and any handling of it looks correct.

The differential variant also runs at `alpha = 0` and `alpha = 1e-12`. There
`N = alpha` is singular or nearly so, while the bordered system is not, so the
elimination must not invert `N` on its own; a Woodbury form does, and returns
NaN at `alpha = 0`. That is an undamped steady step on any case with an
integral controller (`the_bordered_solve_does_not_invert_n_on_its_own`).

**`solveJacEq` is correct**: both satisfy `J dy = g` at 1e-10. The O(1) failure
was three separate defects, none of them in the elimination:

1. `ScalarTestLD3::ScalarGPrimeExtended` reported `dG_0/du = -Int phi` where
   `G_0 = E - (M0 - M)` gives `+Int phi`. `w` enters the bordered elimination, so
   one sign there corrupts the *whole* solve -- which is what made the original
   symptom ambiguous.
2. `ScalarTestLD3::dSources_dScalars` assigned `v[0]` and `v[1]` and left `v[2]`
   alone, and `dSources_dScalars_Mat` hands it an uninitialised Eigen vector.
   Undefined behaviour, and a garbage column in the scalar coupling matrix.
3. `dSources_dScalars_Mat` integrated `dS/dmu` exactly by quadrature, while
   `residual` uses `InterpolateOntoBasis( I, S(nodes) )` -- the projection of the
   *interpolant* of S. The two agree only when `dS/dmu` is a polynomial the basis
   represents; `ScalarTestLD3`'s is a narrow Gaussian, and they differed by 7% of
   the residual at k = 2 on 4 cells. Now interpolatory, like every other block in
   `Matrices.cpp`.

Two smaller things fell out: `dG_1/dI = -gamma_I` was never differentiated
(latent, `gamma_I` defaults to 0), and the case integrated its own mass with a
*global* adaptive Kronrod rule over a piecewise polynomial, so the integral was
not a smooth function of the coefficients -- the finite-difference reference
disagreed with the exact `Int phi` by 8% at k = 4 on 16 cells. Both fixed;
`ScalarTestLD3` now agrees at 1e-9 or better across k = 2..6 and 4..32 cells.

The reusable piece is `checkScalarDerivative`: finite-difference a case's own
`ScalarGExtended` and require `ScalarGPrimeExtended` to match, coefficient by
coefficient. That answers "does this physics case report its own scalar Jacobian
correctly" for any case, and is the first thing to run when a scalar system
converges slowly.

## Order of accuracy

`Tests/UnitTests/MMSConvergenceTests.cpp` is the strongest correctness signal in
the suite: it exercises the residual, the block assembly, the static-condensation
solve and IDA's time integration *together*, and measures the observed L2 order.
A wrong sign in a single block still converges -- to the wrong answer -- but not
at the right rate to the right limit.

Measured, for `u(x,t) = sin(pi x)(1 + t)` on `[0,1]`:

| k | grids | observed order | expected |
|---|---|---|---|
| 1 | 4, 8, 16, 32 | 1.96 | 2 |
| 2 | 4, 8, 16 | 2.97 | 3 |
| 3 | 4, 8, 16 | 3.98 | 4 |

Two things make this work, and both are easy to get wrong when adding a case:

* **The manufactured solution must satisfy the boundary conditions the physics
  case imposes.** `sin(pi x)` vanishes at both ends for every `t`. This is what
  the removed `UseMMS` option on `LinearDiffusion` got wrong: its manufactured
  solution was the initial Gaussian, about 0.29 at the domain edge against a
  boundary condition of 0, so an order study against it could not show `k+1`.
  `LinearDiffSourceTest`'s was worse -- it read `useMMS` and never applied
  `MMS_Source`, so the option silently did nothing. Both are gone; the
  manufactured problems here are self-contained and never depended on them.
  `AutodiffTransportSystem::MMS_Solution` is still there, and no physics case
  overrides it; `AutodiffSigmaTests.cpp` checks `MMS_Source` against closed
  forms, with the geometry `MMS_Geometry` supplies, and runs a coupled case
  forced by it.
* **The time-integration tolerance must be well below the spatial error, but not
  so tight that IDA cannot start.** At 1e-12 it fails at `t = 0` for `k >= 2`
  with "the error test failed repeatedly or with |h| = hmin"; 1e-9 leaves three
  orders of margin over the smallest spatial error in the sweep.

## Order of accuracy with a field model coupled

`Tests/UnitTests/MMSFieldTests.cpp` is the same instrument pointed at the
self-consistent field coupling, and it is the only test class that can catch an
error in the coupled *equations*. The split is worth restating, because the two
halves catch disjoint things:

* The coupled Jacobian is never assembled, so a wrong `A1` or `A2` costs Newton
  iterations and nothing else. Only `FieldJacobianTests.cpp` sees that.
* A sign error in the coupled *residual* converges at the right rate to the
  wrong function. Only a closed-form comparison sees that -- which is this file.

The problem is `u_t - d_x[ g(x; psi) kappa u_x ] = S` with `kappa = 0.7`,
`u = sin(pi x)(1 + t)` and `g` supplied by the field model, all in `MMSHarness.hpp`
alongside the uncoupled sweeps. `kappa != 1` deliberately: a case that used the
geometry slot *as* the diffusivity rather than as a factor multiplying it would
be indistinguishable at `kappa = 1`.

**The manufactured source is checked before the solver is.** `S` is derived
symbolically as `u_t - kappa (g' u_x + g u_xx)`, and
`the_manufactured_source_is_consistent_with_the_exact_solution` evaluates
`u_t - d_x[kappa g u_x] - S` at 21 and 30 `(x, t)` points respectively. Both
models come back at **5e-13**, against a 1e-10 threshold. The derivative there is
a six-point `O(h^6)` stencil at `h = 2e-3`, not a plain central difference: the
flux carries `cos^2(pi x)`, so its seventh derivative goes as `(2 pi)^7` and the
obvious `h = 5e-3` lands at 4e-11 -- close enough to the threshold to be worth
not doing.

Measured local orders, `t = 0.25`, grids 4, 8, 16, 32, `Superconvergent = false`:

| model | k | u | u* | psi |
|---|---|---|---|---|
| `ManufacturedField` (1 DOF) | 1 | 1.90, 1.96, 1.98 | 2.21, 2.09, 2.05 | 2.09, 2.07, 2.04 |
| `ManufacturedField` (1 DOF) | 2 | 2.95, 2.98, 2.99 | 4.47, 4.08, 3.96 | 4.82, 3.93, 3.87 |
| `ManufacturedField` (1 DOF) | 3 | 3.96, 3.99, 4.00 | 4.99, 4.89, 4.71 | 5.12, 4.37, 4.10 |
| `ManufacturedFieldVector` (5 DOF) | 2 | 2.93, 2.98, 2.99 | 4.04, 4.01, 4.00 | 4.03, 4.01, 4.00 |

and `u*` with the flag off against the flag on, `ManufacturedField`:

| k | `u` flag on | `u*` flag off | `u*` flag on |
|---|---|---|---|
| 1 | 1.87, 1.96, 1.98 | 2.21, 2.09, 2.05 | **3.12, 3.05, 3.01** |
| 2 | 2.92, 2.97, 2.99 | 4.47, 4.08, 3.96 | 4.24, 3.99, 3.97 |
| 3 | 3.94, 3.98, 3.99 | 4.99, 4.89, 4.71 | 5.27, 4.98, 4.94 |

Three things to read out of that.

* `u_h` holds `k+1` at every degree and on both models, which is the headline.
* **`u*` reaches `k+2` with the flag on at every degree, so the fourth test
  asserts it** rather than asserting that the flag throws. Geometry is a function
  of `(psi, x)` and the star nodes are just more `x`, so the coupling needs no
  special case in `ComputePhysics`'s `states.size()` loop -- and does not get one.

  **`k = 1` is the row that earns the test**: it is the only configuration in the
  file where the flag-on assertion is not also satisfied flag-off, i.e. the only
  one showing the flag *doing* something rather than failing to break something,
  and it is asserted as such. That is not a new phenomenon -- it reproduces,
  under coupling, the `k = 1` / `k = 2` split the uncoupled study measures and
  the next section records as unexplained: flag off, the interpolatory scheme's
  postprocessing superconverges at `k = 2` but not at `k = 1`. The coupling
  neither causes nor cures it. The `k = 3` flag-off row is the one genuinely new
  number, and it *decays* -- 4.99, 4.89, 4.71 -- the same shape as the nonlinear
  flux's transient superconvergence below, where the flag-on column does not.
* **`psi` starts above `k+1` and slows down**, which is why the assertion is at
  `k+1` and why the extra order is not claimed. `k = 2` gives 4.82, 3.93, 3.87
  and `k = 3` gives 5.12, 4.37, 4.10. There *is* a mechanism for `k+2` -- the
  field quadrature is exact on a degree-`k` field, so `psi_h` is exactly
  `Int u_h dx` and its error is `Int (u_h - u) dx`, a linear functional of the
  error rather than its `L2` norm, which superconverges by the usual duality
  argument -- but a falling rate at `n = 32` is precisely the pattern this
  codebase has already measured and been caught by. See "the two italicised
  flag-off entries" below: the nonlinear flux's `u*` fell by 6.9, 11.7, 9.1 and
  then 2.3, so a sweep ending at `n = 32` reported 3.21 and looked perfectly
  healthy. Until this sweep is refined far enough to tell a settled `k+2` from a
  pre-asymptotic transient, `k+1` is what the evidence supports. The multi-DOF
  model's `psi` is the one column that does *not* decay (4.03, 4.01, 4.00), and
  it is asserted at `k+1` too, on the same three-refinements-is-not-settled
  grounds.

### Which solve produced these numbers

`solveCoupledJacIterative` escalates to the exact Schur solve when it exhausts
`FieldSolveMaxSweeps`, so a sweep that never converged would yield exactly the
exact path's answer with nothing in the result to say so.
`the_coupled_problem_converges_at_k_plus_one_in_u` therefore runs the whole `k =
1, 2, 3` study on **both** modes and requires the local orders to agree.

They do, to **7.6e-9, 1.4e-8 and 1.5e-6** at `k = 1, 2, 3` -- so the numbers above
are the iterative mode's own, and the table would be unchanged had it been the
exact mode's. The assertion is pinned at 0.01, the brief's "third digit of a
rate", rather than at the measured gap: the gap is set by where IDA's Newton
lands inside its own tolerance, which is not a portable quantity, while a real
disagreement between two solves of the same equations would be an order of 0.1 or
worse.

**`getFieldSweepStats().fallbacks` is zero at every refinement, on every case in
the file, and that is asserted rather than printed** (`checkNoFallbacks`). The
distinction is the whole finding: forcing an escalation by capping the sweep at
one iteration leaves every local order in the file unchanged to the digits
printed -- the escalation returns the exact path's answer -- and moves the
two-mode gap no further than a different step sequence moves it anyway (1.0e-6
at `k = 3`, against 1.5e-6), so the agreement check passes as before while the
study has mostly stopped measuring the iterative mode. Only the fallback count
tells the difference, and only if something checks it.

The sweep runs 2.0 to 2.8 iterations per Jacobian solve here. Read that beside
`FieldJacobianTests.cpp`'s 10 to 23 sweeps on *random* right-hand sides, where
one of six exhausts the shipped cap of 20: the two are not in tension, and the
contrast is the explanation for why that cap is adequate in a real run. Newton's
right-hand sides are small, smooth corrections about a nearby state; a random
vector is the hard case. Neither number says anything about the cap on its own.

**These tests are not vacuous, and that was checked rather than assumed.** Three
mutations, applied and reverted:

| mutation | effect |
|---|---|
| `SigmaFn` drops `s.geom(0)`, i.e. the geometry never reaches the physics | the flux check fails at every sample point; both single-DOF studies die with `IDASolve could not complete`; the multi-DOF orders collapse to -0.001, -0.000, -0.000 |
| `ManufacturedField::FieldResidual` becomes `psi - 1.05 Int u dx`, a 5% error in the field row -- not even a sign error | `k = 1` orders fall to 1.79, 0.85, 0.07; `k = 2` to 0.26, 0.00, -0.00; `k = 3` to 0.005, 0.000, 0.000; `psi` to -0.007 |
| `FieldSolveMaxSweeps` capped at 1, so every Jacobian solve whose increment is not already below the tolerance escalates | every order unchanged, the two-mode gap moves by no more than the step sequence moves it, and only `checkNoFallbacks` fires -- 335 fallbacks in 357 solves at `k = 1, n = 4` |

The second is the one that matters for the equations: it is the failure mode the
whole file exists for, and the study loses the rate entirely rather than
degrading by an order. The third is the one that matters for the *method*, and it
is why the fallback count is asserted.

Note that the two solve modes still agreed -- to 1e-8 under the first two
mutations, and exactly under the third. That is the point of the cross-check
rather than a weakness in it: it is a statement about the linear solve, and
carries no information whatever about the equations.

### What the coupled study does not cover

* **`Superconvergent = true` on the multi-DOF model.** The flag is measured at
  `k = 1, 2, 3`, but only against `ManufacturedField`; nothing runs the star nodes
  against a geometry with five field unknowns behind it.
* **A settled rate for `psi`, or for `u*` at `k = 3`.** Both sweeps stop at
  `n = 32` and both are still moving there. Refuting a pre-asymptotic transient
  takes `n = 64`, as `the_flag_off_superconvergence_at_k2_is_genuine_not_pre_asymptotic`
  had to do for the uncoupled case.
* **A differential field DOF.** Both manufactured models are algebraic here.
  `CoupledResidualTests.cpp` runs the differential declaration end to end at one
  grid and compares its answer to the algebraic one, but nothing measures its
  order.
* **`nAux > 0` with a field.** Measured separately: `FieldJacobianTests.cpp`'s
  `GeometricAuxDiffusion` has both, but that is a Jacobian check, not an order
  study. So is `nScalars > 0` with a field: `ScalarGeometryTests.cpp` checks
  its Jacobian, the geometry each hook sees and a run's scalar against the
  closed-form geometry, but measures no order.
* **A geometry that is not a smooth function of `x` within a cell.**
  `ManufacturedFieldVector`'s hat interpolant is only piecewise linear, so `g'`
  jumps at 0, 0.25, 0.5, 0.75, 1 and the manufactured source jumps with it. Every
  grid in the sweep is a multiple of 4, so those land on cell boundaries. A grid
  that put one *inside* a cell would lose the rate for a reason that has nothing
  to do with the coupling -- and the source-consistency check would still pass,
  since it samples away from the kinks by more than the stencil's reach.

### The theta pinch's own order study

`ThetaPinchMMSTests.cpp` runs the registered pair -- `ThetaPinchDiffusion`'s
own flux and aux row, under `ThetaPinchEquilibrium` -- against a manufactured
density `n = (1 + cos(pi x)/2)(1 + t)`. With `p = T n` independent of `V'`, the
equilibrium is closed form up to the constant `C(t)`, which a root-find on the
wall condition gives, and the source is `N_t - d_x sigma_hat` with every term
analytic. Before trusting any order, the file checks the case's own `SigmaFn`
on the exact state against the manufactured flux (2.3e-15) and the PDE residual
by a six-point stencil of that `SigmaFn` (1.9e-10 against `|S|` = 30) -- the
sign convention trap, which an order study cannot see.

Local orders, one interval per cell, at `1e-9 / 1e-11`:

| `k` | `N`, n = 8 -> 16 -> 32 (-> 64) | `V'` |
|---|---|---|
| 1 | 1.99, 1.99, (2.00) | 2.55, 2.49, (2.42) |
| 2 | 3.01, 3.00, (3.00) | 3.59, 3.53, (3.47) |
| 3 | 3.95, 3.99, (4.03) | 3.97, 3.98, (4.06) |

The bracketed 64-cell column is measured and left out of the test for its cost.
`N` goes at `k + 1`, the transport's own rate; `C` converges too, at 1.4 to 4.1,
not cleanly enough to assert. At `k = 6` on 8 cells, where the spline is what
limits the answer, halving the knot spacing goes at 4.03 in `N` and 4.00 in
`V'`. Zero fallbacks throughout, asserted.

**Every field-coupling tier runs the same study**, and is held to tier 2's
answer as well as its orders, since a tier converging at the right rate to a
different function is exactly what an order alone would pass. The tier is a
value of `Tier` in the file: `Coupled`, `Consistent`, and `Reduced` and
`ReducedDifferenced` for tier 1 with the exact and the differenced G'.

* *Tier 0* (`FieldModelEquilibrium`, `FieldCoupling = "consistent"`) through
  the transient study above, one case per degree: tier 2's orders to the digit,
  and its errors in `N` to 6e-11 - 3.4e-9 against an `rtol ||N||` of 4.4e-9 --
  integration error, asserted below ten times that, because the two tiers take
  different steps. The price is Newton iterations, not order: with no coupling
  in the Jacobian Newton converges linearly, and tier 0 makes two to three times
  tier 1's equilibrium solves at about tier 2's steps. That needs the algebraic
  error out of IDA's test, as a run with a field has by default; with it in,
  the steps went 2 to 18 times tier 2's (2234 against 120 at `k = 3`, 16 cells).
* *Tier 1* (`FieldCoupling = "reduced"`, `FieldSolve = "iterative"`), at both
  responses, one case per degree: tier 2's orders to the digit, its errors in
  `N` to 1.5e-11 - 1.2e-9, and tier 2's steps -- 59 - 168 against 61 - 166 --
  with no fallback. `krylov` gives the same table in 45 s against the sweep's
  16 s, and is not run.
* *Steady*, at every tier: the source frozen at `t = 0.25`, a Newton solve from
  the transient's `t = 0`, on 16, 32 and 64 cells (8 -> 16 is pre-asymptotic at
  `k = 3`, 3.89). `N` at 2.00, 3.00 and 3.98 - 4.00, `V'` at 2.45 - 3.99. Tier 1
  agrees with tier 2 to 9e-15 in 4 Newton iterations against 5, tier 0 to
  3e-13 - 2e-11 in 8 - 14. A second or two per tier.
* *The manufactured field models* (`MMSFieldTests.cpp`,
  `the_lower_tiers_converge_at_k_plus_one`): both, at tiers 0 and 1, reproduce
  tier 2's `u` and `psi` orders to the digit, with gaps of at most 1.3e-10 in the
  `u` error; about a second per tier, the coupling there being too weak to slow
  IDA. Both declare `Analytic` geometry derivatives, so tier 1 runs on both.
* *The native model* (`ThetaPinchPressureBalance`, `EquilibriumModel`, tier 1)
  is a different discretisation of the same balance, so it is held to tier 2's
  answer at the discretisation error, not at `rtol`: the distance between the
  two runs' `N` must converge at `k + 1` and stay within 5 times tier 2's own
  error (measured 0.10 - 4.2). Its orders are `k + 1` transient on 16, 32, 64
  cells and steady on 32, 64, 128, one level finer than the others because its
  five-cell gradient fit is pre-asymptotic at `k = 3` on 8. Read off `p_h`
  instead, the gradient costs an order; `EquilibriumRegistryTests.cpp` pins the
  slots on an exact pressure.

**Two findings about the method came out of this study, and each has a test
that only a run can provide.**

* *The field grid has to follow the transport mesh.* With knots finer than the
  mesh the spline resolves the `O(h^{k+1})` jumps of `p_h` at the faces into
  spikes in `d_x V'`, which the flux reads: four intervals per cell at `k = 1`
  goes at order 1.0, and two per cell on 64 cells at `k = 3` stalls IDA at order
  one under either `FieldSolve`. Breaking `V'` at the faces instead is worse,
  about order `k`. `ThetaPinchEquilibrium.hpp` has the measurements.
* *The sweep has to stop in IDA's own terms.* Under the original test -- a
  relative 2-norm change in `psi` alone -- `k = 3` on 8 cells took more than
  20000 steps against the exact solve's 213, and the answer was right. The
  sweep left an error in `sigma` and `q` near the axis that is O(1) in IDA's
  error weights. `the_iterative_solve_does_not_stall_ida` runs that case in both
  modes and requires the iterative run's steps within twice the exact run's.
  That holds because a run with a field suppresses the algebraic error by
  default, and then both modes take 99-101 steps over a +-8% tolerance sweep.
  With the algebraic rows in IDA's error test it would not: IDA falls in and
  out of an order-2 trap on this case in both modes, as round-off decides, and
  exact takes 149 to 278 steps and iterative 142 to 564 over small changes of
  tolerance or CPU. No unit test
  with random right-hand sides at a fixture state sees it, because the residue
  only concentrates there on Newton's own corrections.

### The coupled regression case

`Tests/RegressionTests/ThetaPinch.conf` runs the registered field model,
`ThetaPinchEquilibrium`, under `ThetaPinchDiffusion`, through a `.conf` file:
the config plumbing, the registry and the netCDF field group. The reference
check compares the field group as well as the transport -- psi's time series and
every geometry slot, relative to the reference's magnitude -- because the
transport's L_2 check sees the field only through what it does to `u`. Its
restart round trip resumes an algebraic psi, so it pins the coupled state rather
than the field block of the file, which `psi_round_trips_through_a_restart`
pins with a differential one.

The manufactured models stay unregistered: they exist to be compared with closed
forms. What covers the coupled path beyond the regression case, and what each
catches:

| test | what only it sees |
|---|---|
| `MMSFieldTests.cpp` (order study) | an error in the coupled *equations*: a sign or a factor in the residual, which converges at the right rate to the wrong function |
| `FieldJacobianTests.cpp` | an error in `A1` or `A2`, which costs Newton iterations and nothing else, since the coupled Jacobian is never assembled |
| `FieldAdjointTests.cpp` | an error in the *transpose* of either, which is a silently wrong gradient beside a perfectly good `G` |
| `SolverLifecycleTests.cpp::psi_round_trips_through_a_restart` | psi missing from, or misread out of, `<stem>.restart.nc`, and a resumed state that cannot be integrated on |
| `SolverLifecycleTests.cpp::a_coupled_solver_reused_matches_a_fresh_one_bit_for_bit` | a field model that caches across runs, or an `initialize()` that stops calling `resetForRun` |
| `SolverLifecycleTests.cpp::a_coupled_run_writes_the_field_group` | the netCDF group: its name, its `label`, and psi and geometry written to the wrong shape |
| `FieldModelSpecTests.cpp` (two name cases) + `CoupledResidualTests.cpp` (two collision cases) | a spec whose names netCDF cannot use, which is otherwise an `NcBadName`/`NcNameInUse` out of `ncGroup.cpp` at the first write |
| `ThetaPinchEquilibriumTests.cpp` | the theta pinch's spline, its derivatives, its sparse block solve in both directions, and its equilibrium against the closed form `V' = Phi / sqrt(C - p)`, at local orders 3.8-3.9 in the field resolution |
| `FieldJacobianTests.cpp` (theta pinch cases) | the coupled Jacobian of a model whose `A2` lives only in an aux column and whose `A1` runs through four slots; that its sweep contracts at every `cj`, so a sweep that diverges on it is the sweep's defect |
| `ThetaPinchMMSTests.cpp` | an error in the registered pair's coupled equations; a field grid that outresolves the mesh; an iterative sweep that stalls IDA; a tier that converges to something other than tier 2's answer; a native equilibrium that loses an order |
| `EquilibriumRegistryTests.cpp` | the equilibrium registry's throws; the native theta pinch's table, and a slot of its balance -- `dV'/dx` above all -- converging below `k + 1` on an exact pressure |
| `ThetaPinchRunTests.cpp` | a degree-changing restart losing psi; diagnostics evaluated without geometry; a reused solver; the coupled gradient for a parameter that reaches the transport only through the field (`T`); `G_field` against differences of the reported `G`; the objective estimate's field share; the adjoint sweep falling back when it should converge |

**The restart case's oracle is the raw netCDF array, not `getSolution()`, and
that is load bearing.** `yJac` is filled by `DGSoln::copy` — the function this
work taught to carry the field block — so comparing `getSolution()` on both
sides of the round trip agrees perfectly when `psi_ = other.psi_` is deleted:
both are zero. Measured: with the oracle rooted in `getSolution()` that deletion
left the case *green*; rooted in `Y[nDOF - 1]` it fails three ways, the first
being `0.4421 != 0`. The vacuity guard has to exclude zero explicitly too — the
"psi actually moved away from `PSI0`" guard is satisfied by zero, since `PSI0`
is 0.5.

**The gap that leaves is real and is not covered by any of the above: nothing
exercises the coupled path through a `.conf` file.** The config plumbing --
`FieldModel` reaching `FieldModels::InstantiateFieldModel`, `FieldSolve` and the
three sweep keys reaching the solver through `applySolverConfig`, and the
restart branch of `runManta` shaping its `DGSoln` from `RestartData/nField` --
is covered by unit tests only. So is the netCDF group. The nearest thing to
end-to-end cover is the zero-coupling check below, which runs the binary over
every regression config and proves the coupling is *inert*, not that it works.

**The zero-coupling invariant is checked by hand, not asserted.** Every existing
config has no field model, so every one of them must produce output identical to
the same run built before the branch. Run each `Tests/RegressionTests/*.conf`
under both binaries from the same directory and `cmp` the results -- netCDF
files carry no timestamp of their own, so a byte comparison is legitimate, and
the regression suite's own 5e-3 is far too loose to see a change of this kind.
Measured at the point the serialisation landed: **all 14 `.nc` files byte
identical**, and all 14 `.restart.nc` files identical apart from the one
deliberately added `int nField = 0`.

### The tier-1 adjoint

`FieldCoupling = "reduced"` solves its adjoint through the transposed response
(`EquilibriumModel::applyResponseTranspose`), and is checked at two levels, as
tier 2's is:

| test | what only it sees |
|---|---|
| `FieldJacobianTests.cpp::the_reduced_adjoint_inverts_the_transpose_of_the_tier_zero_jacobian` | a wrong `A_g^T` or `G'^T`: `J_red^T z = g` against a finite difference of the tier-0 residual at `cj = 0`, under every `FieldSolve`, plain and superconvergent, with the model's transpose and the assembled one |
| `FieldJacobianTests.cpp::the_reduced_adjoint_check_sees_a_missing_transpose` | the guard: `A_g^T` zeroed, or a transposed response that does nothing, misses by 6.3 against 2e-8 |
| `FieldJacobianTests.cpp::the_reduced_adjoint_is_tier_twos_with_psi_eliminated` | tier 1's `z` against tier 2's with psi on its equilibrium, 1e-14 under `exact`; the geometry share of the right-hand side; tier 2's `krylov` adjoint |
| `FieldJacobianTests.cpp::the_assembled_transpose_is_the_transpose_of_the_response` | the default `applyResponseTranspose` against the adapter's exact one, and its assembly made once per equilibrium |
| `ThetaPinchRunTests.cpp::the_reduced_gradient_matches_finite_differences_and_tier_two` | the gradient end to end, for objectives reaching it through `G_y`, through `G_geometry` and through both, against central differences of `G` and against tier 2's `G_p` |
| `ThetaPinchRunTests.cpp::dropping_the_transposed_response_makes_the_reduced_gradient_wrong` | the same guard on the gradient: 6.5-100% wrong |
| `ThetaPinchRunTests.cpp::a_reduced_adjoint_on_demand_makes_no_physics_call` | an on-demand adjoint asking the case for anything, and the equilibrium solves it makes, pinned |
| `ThetaPinchRunTests.cpp::a_reused_reduced_adjoint_matches_a_fresh_one_bit_for_bit` | a tier-1 cache surviving `initialize()`, in `G_p` |

**The finite-difference floor is the check's, not the solve's.** The transpose
check measures 2e-8 to 3e-8 in every mode alike, `exact` included, and its
bound is the 1e-7 tier 2's transpose checks use; the assembled transpose, a
forward difference good to about 1e-7 of `G'`, reaches 5e-7 and is bounded at
1e-6. On the gradient the assembled transpose's error is on the scale of the
largest entry of `G_p`, so the `B (1 + x^2)` objective, whose entries are 300
times smaller, is bounded against that scale rather than its own.

## Superconvergence

`Superconvergent = true` switches the residual and Jacobian to the interpolatory
HDG_k scheme of Chen, Cockburn, Singler & Zhang (*J Sci Comput* 81:2188): the
physics is evaluated at the `k+2` nodes of the degree-`k+1` basis with the
postprocessed `u*` in place of `u_h`, and interpolated into `P_{k+1}` rather than
`P_k`. The reconstruction itself is `Postprocessing.{hpp,cpp}` and is built for
every run with `k >= 1`, flag or no flag, so `u_star` appears in the netCDF
output and in the `.dat` files unconditionally.

Four files carry this, in increasing order of scope.

**`PostprocessingTests.cpp`** pins the four per-cell operators. The anchor is
polynomial exactness: fed the `u_h` and `q_h` of a polynomial of degree `<= k+1`,
the reconstruction must return that polynomial. That single property fixes the
sign of the `A2` block (MaNTA carries `q = +d_x u`, the paper `q = -grad u`), the
scaling with `h`, and both `B11` and `B12` at once. Everything runs on a uniform
*and* a `High_Grid_Boundary` grid, because the operators are per-cell and a
mistake in the `h` scaling is invisible when every cell is the same size.

**`SolveJacTests.cpp`** finite-differences `residual()` with the flag on and
requires `solveHDGJac` to satisfy `J dy = g`. This is the only check that can
catch an error in the chain rule, since the Jacobian is never assembled and a
wrong one costs Newton iterations rather than accuracy. It uses a locally defined
`NonlinearDiffusion` whose flux *and* source depend on `u`; a constant-coefficient
case cannot see the `B11` term at all, which is the one genuinely new coupling
the scheme introduces. Measured `||J dy - g|| / ||g||` is 2e-10 to 5e-10 for
`k = 1, 2, 3`.

**`TimeDerivativeSourceTests.cpp`** covers sources that read `State::udot`. Ten
cases, and the split between them is the point: an order study is the only thing
that sees a wrong *residual*, and a finite-difference of the Jacobian is the only
thing that sees a wrong *Jacobian*, because the Jacobian is never assembled.

The manufactured problem is two variables solving the same equation, with
variable 1's source carrying `C * udot(0)` and a compensating `- C * du_exact/dt`
subtracted, so the exact solution is unchanged and a solver that never filled
`udot` would be integrating a source short by `C du/dt`. Measured orders of
`u(1)`, which is the variable whose source carries the coupling:

| k | u(0) | u(1) | u* (flag on) |
|---|---|---|---|
| 1 | 1.89 | 1.95 | 3.09 (local, n=8->16) |
| 2 | 2.96 | 2.98 | 4.09 |
| 3 | 3.98 | 3.99 | 5.01 (local, n=8->16) |

**That last column answers the design's open question.** `udot` is *interpolated*
onto the star nodes rather than reconstructed, and the worry was that this would
cap the postprocessed rate at `k+1`. It does not: `u*` reaches `k+2` with the
coupling present, at every degree measured. Which is what settles it, because
the reconstruction `d(u*)/dt = B11 q_dot + B12 u_dot` is *available* -- IDA
supplies `y'` for the algebraic rows too and both operators are already built --
and is ruled out by `IDASetId` and by `q_dot` being identically zero at the
initial point rather than by the value being absent. The measurement is what
says the exact derivative would buy nothing to pay that for.

**The `alpha` pair is the trap this suite exists to record.** The new Jacobian
term is `- alpha * dS/d(udot)`, so it is *identically invisible* at `alpha = 0`.
`the_udot_block_is_invisible_at_zero_alpha` passes with the term deleted, by
construction, and is kept beside `..._at_nonzero_alpha` so that the two are never
collapsed into one. Verified by deleting the term and rebuilding: the
`alpha = 3.7` case goes from `8.8e-10` to failing, the `alpha = 0` case does not
move. The same fact is why the adjoint needs nothing: it is built at `alpha = 0`.

`a_cancelled_mass_term_is_refused_by_name` drives the other new failure mode. A
source containing `a_i du_i/dt` cancels its own mass term, which makes the row
algebraic and raises the index; the run is refused at `initialize()` with the
variable named, rather than failing later inside `IDACalcIC` with nothing to say
where it came from.

**`MMSConvergenceTests.cpp`** and **`MMSAuxScalarTests.cpp`** measure the observed
orders, flag off and flag on, for `u` and for `u*`. The shared sweep, the
least-squares fit and the exact solution live in `MMSHarness.hpp`; the first file
holds the problems with no couplings, the second the ones with `nAux > 0` or
`nScalars > 0`.

| case | k | flag off: u, u* | flag on: u, u* |
|---|---|---|---|
| linear, constant kappa | 1 | 1.96, 2.19 | 1.96, **3.05** |
| linear, constant kappa | 2 | 2.97, 4.08 | 2.97, 4.03 |
| nonlinear reaction `u^3 - u` | 1 | 1.96, 2.23 | 1.97, **3.07** |
| nonlinear reaction `u^3 - u` | 2 | 2.95, 4.10 | 2.97, 4.03 |
| nonlinear flux `(1+u^2) q` | 1 | 1.96, *2.81* | 1.92, **3.08** |
| nonlinear flux `(1+u^2) q` | 2 | 2.94, 4.20 | 2.92, 4.42 |
| aux `phi = u^2`, `(1+phi) q` | 1 | 1.85, *2.69* | 1.89, **3.18** |
| aux `phi = u^2`, `(1+phi) q` | 2 | 2.89, 4.12 | 2.89, 4.59 |
| algebraic scalar `mu = Int u dx` | 1 | 1.96, 2.16 | 1.96, **3.08** |
| algebraic scalar `mu = Int u dx` | 2 | 2.97, 4.07 | 2.97, 4.03 |
| differential scalar `mu' = Int u dx` | 1 | 1.96, 2.17 | 1.96, **3.08** |
| differential scalar `mu' = Int u dx` | 2 | 2.97, 4.07 | 2.97, 4.03 |

and the coupled quantities themselves:

| case | k | flag off | flag on |
|---|---|---|---|
| aux `phi` | 1 | 1.91 | 2.00 |
| aux `phi` | 2 | 2.78 | 2.98 |
| scalar `mu`, algebraic | 1 | 2.15 | **3.09** |
| scalar `mu`, differential | 1 | 2.26 | **2.96** |

Read the first table carefully, because it is not what a first reading of the
papers predicts. With the flag on, `u*` reaches `k+2` in every case and `u_h`
keeps its optimal `k+1`. With the flag off, `u*` superconverges at `k = 2` but
*not* at `k = 1`, and this is true whether or not the source is nonlinear. So the
flag restores the extra order at `k = 1` and preserves it at `k = 2`.

For the linear and reaction cases the loss is not driven by the nonlinearity, as
the papers' analysis of `I_h F(u_h)` would suggest. Interpolating a *known* smooth
source at the Chebyshev nodes leaves an error that is very nearly
`L2`-orthogonal to `P_k`, so it does not pollute the duality argument the way
evaluating `F` at the `O(h^(k+1))`-accurate `u_h` does.

**The two italicised flag-off entries are fits through a rate that is still
falling, and are the reason the flag earns its keep.** For the nonlinear flux at
`k = 1`, flag off, `u*` falls 4.55e-2, 6.58e-3, 5.60e-4, 6.18e-5, 2.74e-5 --
ratios 6.9, 11.7, 9.1, then 2.3. It superconverges over the coarse grids and then
stops. A sweep ending at `n = 32` reports 3.21 and looks superconvergent; the
2.81 above only appears because that case runs to `n = 64`. With the flag on the
same column falls by 8.5, 8.7, 8.4, 8.2 -- `2^3` every time. The aux case, which
is the same PDE with `(1+u^2)` routed through `phi`, behaves the same way. So for
a flux outside the papers' theory the postprocessing gain is real but transient
without the flag, and durable with it.

**That does not, however, explain away the `k = 1` / `k = 2` split in the linear
rows, and it was worth checking that it did not.** The obvious suspicion is that
the linear `k = 2` flag-off entry (4.08 over `n = 4, 8, 16`) is the same transient
caught before it breaks. `the_flag_off_superconvergence_at_k2_is_genuine_not_pre_asymptotic`
refines that sweep to `n = 64` and refutes it:

| n | flag-off u* | local order |
|---|---|---|
| 4 | 2.101e-04 | |
| 8 | 1.228e-05 | 4.10 |
| 16 | 7.387e-07 | 4.05 |
| 32 | 4.516e-08 | 4.03 |
| 64 | 2.739e-09 | 4.04 |

Four consecutive refinements at `k+2`, with none of the decay the nonlinear flux
shows by its third. So the two phenomena are distinct and both real: for a linear
flux at `k = 2` the interpolatory scheme keeps the extra order without the flag,
and for a nonlinear flux it loses it. The `k = 1` / `k = 2` anomaly stands
unexplained.

That last point is worth 2.7e-9, close enough to the 1e-9 relative tolerance to
ask whether it is measuring space at all, so the test carries a control:
loosening the tolerance tenfold moves `u*` from 2.739e-9 to 2.718e-9, about 1%,
where a tolerance-limited error would move by ten. `Tolerances` is a parameter of
`solveAndMeasureBoth` for exactly this purpose. **Prefer the local orders in the
per-`n` output to the single fitted slope** -- a fit averages a changing rate away,
which is how the nonlinear-flux breakdown hid at `n <= 32`.

The tests assert what is measured -- `u*` reaches `k+2` with the flag on, `u_h`
does not regress, and the coupled quantity keeps `k+1` -- and do not assert that
the flag improves on the flag-off rate, because for the linear problems there is
not always anything to improve.

**Scalars never see `u*`.** `ScalarG` and `ScalarGPrime` are evaluated on
`Y_h.evalOnNodes()`, the element nodes with `u_h`, in both the residual
(`SystemSolver.cpp:1194-1201`) and the Jacobian (`SystemSolver.cpp:815-818`),
regardless of the flag -- by design, since the scalars do not enter the
postprocessing. So a scalar cannot superconverge *through* the reconstruction,
and no test claims one does. What the second table shows is subtler and worth
keeping: `mu` still gains an order with the flag on, because it is a linear
functional of `u_h`, the flag changes what `u_h` is, and the functional error of
the flag-on solution is an order better than its `L2` error even though the two
solutions share an `L2` rate. The `k = 2` `mu` figures are omitted from that
table deliberately -- those errors reach 1e-8, within about an order of the 1e-9
relative integration tolerance, so the fits sit on the temporal noise floor and
the apparent `k+3` there is not a rate.

`phi` is capped at `k+1` and is not expected to do better: it is a `P_k` field
whatever it is constrained to equal, so interpolating a `k+2`-accurate `u*^2`
back into `P_k` gains nothing.

One trap worth stating, because it silently produces a vacuous test. The
`ManufacturedReaction` device of writing `Sources = f(x,t) - F(u)` so that the
compensating term vanishes at the exact solution **does not work against an
auxiliary variable**. `residual` evaluates `Sources` and `AuxG` on the same
states at the same abscissae and pushes both through the same
`projectOntoTestSpace` (`SystemSolver.cpp:1104`), so `Sources = S - G` gives
`S_cellwise = P(S) - res.Aux` exactly, and adding the term is precisely the row
operation `res.u += res.Aux`. The discrete solution set is unchanged at every
`h`, in both modes, and the study measures the uncoupled problem while looking
entirely healthy. `ManufacturedAux` therefore compensates against
`uExact(x,t)`, a known function of `x` and `t`, which cannot cancel against any
residual row.

### What is not covered

* **`k = 0`** is rejected (`std::invalid_argument`). The degree-0 `NodalBasis`
  returns from its constructor before building `Vandermonde` or
  `BarycentricWeights` (`Basis.hpp:369-377`), so it cannot be evaluated off-node.
  Paper I requires `k >= 1` for the superconvergence in any case.
* **More than one aux variable or scalar at a time.** Every manufactured case
  here has `nAux <= 1` and `nScalars <= 1`, so a block-indexing error that only
  appears at the second one would not show. `SystemSolverMatrixTests.cpp` covers
  the layout with two scalars and `ScalarJacobianTests.cpp` with three.
* **`nAux > 0` together with `nScalars > 0`.** The two are measured separately.
* `dSourcedPhi_Mat` (`Matrices.cpp`) and the second `dAux_Mat` overload build
  their blocks by Gauss quadrature while the residual interpolates, so for
  `nAux > 0` they were *already* inconsistent with the residual before this work.
  The flag-on path uses interpolatory forms; the flag-off path is left exactly as
  it was so regression output stays bit-identical.

## Testing paired implementations

Several Jacobian builders exist in pairs -- one taking a pointer-to-member and
evaluating the physics per node, one reading precomputed batched values out of a
`GlobalDerivativeArray`. The batched forms are what the solver calls; the per-node
forms are the older code, and `dAux_Mat`'s and `dSourcedPhi_Mat`'s now have no
callers at all. Keep them anyway: they are independent reference implementations
of the same block, and comparing the two is what the tests below do. Do not
reintroduce a call to either -- `dSourcedPhi_Mat` integrates by quadrature where
the residual interpolates, which is why `initializeMatricesForAdjointSolve` no
longer uses it.

Comparing the two is the single highest-signal test available for this code, and
it is how the `dAux_Mat` column-layout defect was found. Two things make it work:

* **`DerivativeSubMatrix`'s two overloads implement the same formula**
  (`MassMatrix * diag(f(nodes))`), so they must agree exactly for any state.
  `SystemSolverMatrixTests.cpp` asserts this for all five blocks on every cell.
* **`dAux_Mat`'s two overloads do not** -- one is interpolatory, the other
  integrates by quadrature. They coincide only when the derivative is constant
  across the cell, where both reduce to `c * M`. The mock therefore uses
  *constant* aux derivatives, which isolates the column layout from the
  quadrature scheme. Give them distinct primes (2, 3, 5, 7, 11, 13, 17) and a
  mis-slotted entry cannot come out right by accident.

## Auxiliary variables through the autodiff layer

There is now a third pairing, and it came out of a defect that a pair would have
caught years earlier. `AuxVarTest` and `AuxVarADTest` are **the same problem
written twice** --

```
d_t u - kappa d_xx u = a + f(x),   a = u^2,   f = -kappa U'' - U^2,   U = cos(pi x / 2)
```

-- once on `TransportSystem` with every derivative by hand, once on
`AutodiffTransportSystem` with every derivative from autodiff. Both are in the
regression suite; `AuxVarADTest` additionally checks its steady state against
that closed form, which no self-generated reference can do.

They were not a pair before, and neither half worked as advertised:

* **`AutodiffTransportSystem` never overrode `dSigma_dPhi`.** It overrides
  `dSources_dPhi` and stops, so `TransportSystem`'s default stood -- and that
  default *throws* when `nAux != 0`. Every case on that layer with an auxiliary
  variable therefore died with "nAux > 0 but no coupling to fluxes provided" as
  soon as the Jacobian was assembled. The correct override is a **no-op**:
  `Flux` is declared `(Index, u, q, x, t)` and takes no `phi`, so the derivative
  is structurally zero. The base cannot know that, which is why it is right to
  throw and right to say so explicitly here.

  The corollary is a real limitation worth knowing before choosing a layer: **a
  case whose flux depends on an auxiliary variable cannot be written on
  `AutodiffTransportSystem` at all** and must implement `TransportSystem`
  directly, as `AuxVarTest` does.

* **`AuxVarADTest::Source` had dropped the coupling.** It returned
  `kappa (pi/2)^2 U`, naming `u` and `phi` and using neither, where
  `AuxVarTest::Sources` returns `kappa (pi/2)^2 U + (a - U^2)`. So even once it
  could run, every `phi`-coupling block was identically zero and
  `dSources_dPhi` -- the autodiff gradient at
  `AutodiffTransportSystem.cpp:171` -- was never evaluated by anything.

**Why a right answer hid it.** The two missing terms cancel at the steady state,
where `a -> U^2`. The case converged to `U` to 9.9e-05 and satisfied its own
constraint `a = u^2` to 2.3e-08 with the aux variable an inert passenger. A
closed-form check on the steady state cannot see this either, and that is why the
regression case carries a reference comparison as well: the coupling changes the
*transient*, contributing `u^2 - U^2` -- about -0.5 near `x = 0.5` at `t = 0`,
against a source of about 1.7 there.

`AutodiffAuxTests.cpp` is the unit-level half, and is the thing that was missing
rather than a test of the fix: **nothing had ever constructed an
`AutodiffTransportSystem` with `nAux > 0`.** It finite-differences
`dSources_dPhi` against `Sources` and all four blocks of `AuxGPrime` against
`AuxG` (agreeing to ~1e-11, and to the closed forms exactly), checks
`dSigma_dPhi` returns zero rather than throwing, and -- the part that keeps the
fix honest -- checks the *base* default still throws, so "the layer defines this"
and "nothing checks this any more" cannot be confused.

Not covered: a full `J dy = g` check for an aux case on this layer, in the style
of `SolveJacTests.cpp`. `t_final` in the regression case is 20 rather than the 5
`Config/AuxVarADTest.conf` uses, because the approach to the steady state is
exponential -- measured error against `U`: 8.8e-03 at `t = 5`, 7.5e-04 at 10,
4.7e-05 at 20, 2.3e-06 at 40 -- and tightening the *time* tolerances does not
improve it (1e-4 gives the same 8.4e-03 at `t = 5`; 1e-6 fails outright).

## Geometric mesh grading

`gradedMeshPoints` (`gridStructures.hpp`) returns cell boundaries rather than a
`Grid`, which is what lets the geometry be pinned without constructing anything:
six cases in `GridTests.cpp` cover it, and six in `ConfigSourceTests.cpp` cover
the four config keys that reach it. `Grid(std::vector<Position>)` is still where
the validation of the *result* lives, so a construction that produced an
out-of-order or zero-width list is caught there.

What the geometry cases pin, and why each is worth a line:

* **The ratio structure, which is the easy thing to get wrong.** It is not a pure
  geometric progression -- the cell touching the graded end runs all the way to it,
  so it is `1/(1-r)` wider than continuing the progression would give. The first
  width ratio inside the layer is `(1-r)/r` and every later one is `1/r`. A pure
  progression would still look like a graded mesh in a plot, with a different `h0`
  and so a different answer.
* **Therefore `h0 = fraction * span * ratio^(cells-1)` in closed form**, checked
  directly. `MESH-REFINEMENT.md` §8 measures the error on Shestakov's problem as
  `0.0487 * h0` and as depending on nothing else, so that expression *is* the knob
  and a test on the widths alone would not pin it.
* **Uniformity outside the layer**, because the bulk length is measured from the
  layer's far edge rather than from the domain -- using the domain would leave the
  first bulk cell the wrong width and nothing else would notice.
* **Upper-end grading as an exact mirror of lower-end**, which is how it is
  implemented (reflect, then pin the endpoints, since `Grid::operator==` compares
  them exactly and the restart round trip rebuilds from what it wrote).
* **Offset and scale independence**, on `[-3, 5]`, since nothing may assume
  `[0, 1]`.

One measured limit rather than a gap. **An upper-end grading cannot represent its
narrowest cell's width to better than about `eps/h0` relative** -- 3.4e-11 for
`h0 = 6.6e-6` on `[0, 1]`, against 6.0e-12 observed -- because the boundary next to
`uBound` is a number near `uBound` and the width is a difference of nearly equal
numbers. That is why
`grading_the_upper_end_is_the_exact_mirror_of_the_lower` holds `h0` to 1e-10 where
the lower-end case gets 1e-12. It is not the reflection's doing: building the mesh
directly as `uBound - layer*ratio^j` has the identical cancellation. It bites only
at far harder gradings, where the boundary eventually coincides with `uBound` and
`Grid` rejects the zero-width cell -- which is the right failure and a loud one.

The end-to-end value is verified outside the suite, because it needs a solve on a
physics case with a closed form: the config keys reproduce the hand-built mesh
`MESH-REFINEMENT.md` §9 measured, 3.2922e-07 against 4.9080e-03 uniform on the same
10 cells and 60 DOF. Nothing in `make test` asserts that, so the measurement lives
in `MESH-REFINEMENT.md` and the suite covers the geometry and the plumbing only.

## Known gaps

These are deliberate and tracked, not oversights:

* **A field from Python is pinned the same way, and then against ports.**
  `python/Tests/test_field_coupling.py` runs the theta pinch from a config file
  and from a dict at all five tier/model pairs and requires the transport and
  field groups equal bit for bit, which is what holds `GeometrySource` to being
  the one place the coupling is chosen. The Python layer's own pieces are then
  checked against C++ they reimplement, at round-off rather than exactly, since
  a different summation order moves IDA's steps: `theta_pinch_balance.py`
  (a numpy `ThetaPinchPressureBalance`, as a `manta.EquilibriumModel`) to 7e-11
  at tiers 0 and 1, `theta_pinch_case.py` (`ThetaPinchDiffusion` by hand and on
  `manta.jax`, reading `state.geom` by slot name) to 2e-11 at tiers 0-2, and
  both together to 1.6e-10. What it does not cover: a Python model's own
  `applyResponse` (the port declares none, so tier 1 differences `Solve`), and
  a vectorised JAX case reading geometry.

* **Driving a C++ case from Python is pinned by an exact comparison against the
  TOML surface, and the gap is plugins.** `python/Tests/test_cpp_cases.py` runs
  two cases -- `LinearDiffusion` and `AdjointTestProblem` -- twice each, once
  from a config file it generates and once from the dict that file was generated
  *from*, and requires the netCDF output to be equal **bit for bit**. That is the
  whole strength of the file: both surfaces already share
  `loadSolverConfig`/`applySolverConfig`/`makeGrid`, so a difference can only be
  in the new half — a physics table that did not arrive, a float that became an
  integer, a grid handed over after construction — and none of those is small
  enough to hide under a tolerance. Compared through the netCDF rather than
  `getSolution` for a reason: both files are written from `y` at the same output
  times, while `getSolution` reads `yJac`, the state as of the last Jacobian
  evaluation, which can lag the final step and would force a tolerance back in.

  `AdjointTestProblem` is there to carry what `LinearDiffusion` cannot: **two**
  physics tables, a case deriving from `AutodiffTransportSystem` (whose
  constructor is the only in-tree code that actually *reads* the `Grid` it is
  handed -- `xL`/`xR`), boundary *kinds* set from a table rather than a
  coefficient, and `solveAdjoint = true`. `ADTestProblem` would have been the
  closer analogue and cannot be used: `Config/ADTestProblem.conf` does not run on
  `main` either, dying in `IDACalcIC` with `IDA_ERR_FAIL`. `Config/AuxVarADTest.conf`
  is likewise broken ("nAux > 0 but no coupling to fluxes provided"). Both
  predate this work; nothing in CI runs the `Config/` files, which is why neither
  is noticed.

  What is **not** covered: `load_physics_plugin` on a real plugin. Only the
  missing-file path is tested. A plugin needs `cmake --install` and a shared object
  compiled with the flags `pkg-config --cflags manta` reports, which is more than
  a pytest should build -- and it is the same gap the TOML surface's
  `PhysicsPlugins` key already has, so the `dlopen` flags and the
  do-not-link-`-lmanta` rule are covered by inspection on both surfaces. Nor does
  anything exercise a **restart** through a C++ case named from Python other
  than the coupled theta pinch's (`test_a_coupled_restart_resumes_from_python`),
  or a case with `nScalars > 0`.

* **Degree adaptation is covered in three separable layers, and the gaps are in
  the physics it has been driven on rather than in the code.**
  `DegreeAdaptationTests.cpp` splits Giorgiani's rule (arithmetic, no solver),
  the accuracy indicator (a solution, no loop) and the driver (both), so a
  failure says which of the three moved; `python/Tests/test_degree_adaptation.py`
  covers the ownership change that only the Python surface has, where `run_ss()`
  replaces the solver `configure()` built.

  What no test reaches: **`nAux > 0` and `nScalars > 0`**. The indicator is
  formed per *variable* and the auxiliary variables are not looked at, which is
  a real question rather than a missing line — an under-resolved `phi` would not
  raise the degree. Nor is a **multi-variable** case exercised, so the "worst
  variable wins" reduction and the per-variable `AbsoluteTolerance` floor are
  covered by inspection only. Under the solution target nothing reads the adjoint
  problem, so `setAdjointProblem` being re-applied to each level's solver is
  tested only through the objective target, below, whose every level needs it.

  Two numbers worth keeping. On `AdjointPoster` at 6 cells and the default
  `tau = 1` the loop runs `k` = 2, 5, 8, 11 and takes the estimate 4.2e-2,
  1.7e-4, 3.2e-7, 6.8e-10 -- four solves under the default
  `MaxDegreeIncrement = 3`. Without the cap it is three solves, 2, 10, 11,
  reaching the same place with nothing to read in between. (At `tau = 20`, as
  `RegressionTests/nonlin_ss.conf` sets it, the sequence is 2, 5, 8, 10 with
  estimates 2.1e-3 ... 2.0e-10, but the true error is 25-54 times the estimate
  there; see the `tau` point under degree adaptation in `docs/running.rst`.)
  On `NonlinDiffTest` it climbs to the ceiling and stops, because that case's
  exact solution is `(1 - x/sqrt(t))^(1/n)` — a square-root branch point sitting
  on the upper boundary, inside the last cell — and the estimate falls like
  `1/k` exactly. That is the *right* answer on a problem p-refinement cannot
  fix, and it is the same regularity cap `MESH-REFINEMENT.md` records for
  Shestakov. Worth knowing before reading a climb to the ceiling as a defect.

* **A restart can change the polynomial degree but not the mesh.** Three cases
  in `SolverLifecycleTests.cpp` cover the degree change end to end -- refining
  reproduces the coarse state to 2.2e-16, coarsening lands on a cold run's state
  to the same, and equal degrees still take `DGSoln::copy` bit for bit. The
  exactness in the middle one is not luck: L2 projections onto nested spaces
  compose, so `P_{k-1}(P_k(f)) = P_{k-1}(f)`. That nesting is **per cell and
  needs the same cell boundaries**, so none of it carries over to a remesh, and
  a projection onto a different mesh would also want a merge-walk over the two
  boundary lists -- `DGApprox::operator()` finds its cell by linear scan, so the
  naive version is O(nCells^2 k).

  What is not covered: the `nDOF_file != nDOF` check is still written out
  separately in `MaNTA.cpp` and `PyRunner.cpp`, with the DOF formula duplicated
  in both, and no test drives either. It can only catch an
  `nVars`/`nAux`/`nScalars` mismatch, since the cell count and the file's degree
  both come from the file itself. Nor does anything drive `restartRunOrder`
  through a real config file -- the unit tests reach `setRestartValues`
  directly, so the config plumbing on both surfaces is covered by inspection
  only.

* **The smoothness sensor has no consumer.** `SmoothnessSensor.{hpp,cpp}` and
  the `NodalBasis::ToModal` it is built on are covered by
  `SmoothnessSensorTests.cpp` -- against polynomials whose Legendre
  coefficients are known exactly, against the `j^-(a+1)` decay theory predicts
  for `|x|^a`, and end to end over a grid -- but nothing in the solver calls
  any of it. There is no config key, no output, and no adaptive loop; it is a
  measurement waiting for step 4 of `MESH-REFINEMENT.md`. So its *unit*
  coverage is good and its *integration* coverage is nil, and the usual
  reassurance that the regression suite would catch a mistake does not apply
  here, because no regression case executes a line of it.

  Two specifics worth knowing. The `DGSoln` overload is only ever exercised on
  `u`, though it takes any variable index, and the sensor is built for a single
  cell at a time with no state, so `q` or `sigma` would work identically and
  are simply not measured. And the whole thing rests on the modal coefficients
  being separable from round-off: the floor is `(k+1)*eps` of the cell's
  largest coefficient, a bound on the transform's own error rather than a
  physical threshold, and the case that pins it
  (`a_spectrum_with_structural_zeros_is_not_fitted_through_the_gaps`) checks
  *both* populations -- that the structural zeros are below 1e-14 and the real
  modes above 1e-3 -- because a fixture whose two populations had drifted
  together would keep passing while testing nothing.

* **Adjoint output is written only on request, and no reference file carries
  it.** `WriteAdjoints = true` writes `ng`, `G<i>`, the `G<i>_p` /
  `G<i>_boundary` groups and each objective's adjoint state beside the solution;
  `python/Tests/test_adjoint_on_demand.py` reads one back against the closed form
  and against `getAdjointGradients`. No regression configuration sets it, and
  `AdjointTestProblem.ref.nc` carries no adjoint groups, so both suites' adjoint
  comparisons print a SKIPPING warning rather than silently passing.

  The adjoint *gradients* are verified without the file.
  `python/Tests/test_adjoint.py` reaches `G_p` through
  `PyRunner::getAdjointGradients` and checks it two independent ways for a
  problem with a closed-form solution: against central finite differences of the
  objective (re-running the solver at perturbed parameters) and against the
  analytic `dG/dp`. `Tests/UnitTests/AdjointOnDemandTests.cpp` checks the adjoint
  state itself node by node: the sensitivity `w = -z^T dF/dGamma` against finite
  differences of `G` under a one-node perturbation of the flux and of the source,
  with a guard that the data separates the mass-matrix projection from `diag(w)`,
  and a count of the case's entry points that has to stay at zero across an
  adjoint solve.

  `Tests/UnitTests/DiscretisationEstimateTests.cpp` checks the discretisation
  estimate against closed forms: effectivity within [0.9, 1.2] over three
  manufactured problems, four objectives, `k = 1..4` and both schemes on eight
  cells, within 2e-3 of 1 for linear diffusion with a linear objective, the
  per-cell indicators summing to the total, the aux rows on sixteen cells, and
  exactly one `ComputePhysics` and one `ComputePhysicsDerivatives` per estimate.
  What it does not cover: a solution whose error decays only algebraically in
  `k` (Shestakov's axis), where the estimate underestimates by a `k`-dependent
  factor that is documented rather than tested. Its two disabled cases,
  `measure_effectivity` and `measure_cost`, regenerate the tables in
  `docs/adjoints.rst`; run them by name.

  `Tests/UnitTests/ObjectiveAdaptationTests.cpp` drives `AdaptationTarget =
  "Objective"` against closed forms: the degree loop from `k = 1` meeting 1e-3,
  1e-5 and 1e-7 on a manufactured nonlinear problem for `int u` and `int u^2`;
  the target deciding where the solution indicator would decide the other way,
  in both directions; the degree ceiling held to the estimate's batch under
  `MaxPhysicsBatch`; `p -> h -> p` grading `x - x^(4/3)` at 1e-5 and meeting it,
  and not grading it at 1e-3, which the uniform sample meets; the same from a mesh
  given as boundaries, its end cell split at 1e-5 and not at 1e-3; a smooth
  problem left uniform; and a named `"Solution"` target identical bit for bit to
  the default. `EvaluationPlanTests.cpp` checks every batched call of an objective
  degree loop and an objective `p -> h -> p` run against the plan in force when
  it was made. What no test reaches: `ng > 1` end to end (the per-objective
  tolerances are checked on fabricated estimates only), the objective target
  from a `GradedGridBoundary` mesh, and `PhysicsParallelism` fills under it. Whether it meets its tolerance across problems, meshes and degrees is
  measured, not tested -- 560 runs in
  `python-examples/objective-tolerance/adaptation.py`, one of which converged
  outside its tolerance (`docs/adaptivity.rst`).

  `python/Tests/test_adjoint_aux.py` does the same at `nAux = 2`, `nVars = 1`.
  That intersection -- adjoints *and* auxiliary variables -- was uncovered, and
  three defects lived in it, all fixed:

  * `initializeMatricesForAdjointSolve` never wrote the `dSigma/dPhi` block, so
    the stored matrix was not the transpose of the forward Jacobian whenever the
    flux depended on `phi`. The fixture routes the *entire* flux/derivative
    coupling through that block (`sigma_hat = kappa*phi_q` with `phi_q - q = 0`,
    so `dSigmaFn_dq == 0`), which makes the adjoint operator singular without
    it: the gradient comes out `-4e14` instead of `-9.9e-3`, while `G` itself is
    unaffected. That asymmetry is the point -- a bad forward Jacobian costs
    Newton iterations, a bad adjoint matrix costs correctness silently.
  * the same function used `dSourcedPhi_Mat` (quadrature) where the residual
    interpolates; it now uses `dPhi_Mat`, as the forward Jacobian already did.
  * `dGdaux_Vec` sized two things by `nVars` that are indexed to `nAux` -- its
    output-length assert, and the scratch vectors passed to `dgFn_dphi`. Both
    are latent at `nAux == nVars`, which every other aux fixture has.

  `nAux != nVars` is deliberate in that fixture: it is what distinguishes the
  two lengths. The extra auxiliary variable (`phi_u - u = 0`) is otherwise
  unused.

* **The coupled adjoint is covered in C++ and reached from Python.**
  `Tests/UnitTests/FieldAdjointTests.cpp` covers the field coupling's adjoint end
  to end -- against a closed-form `dG/dp`, against finite differences, and
  against the transpose of a finite-differenced coupled Jacobian -- and from
  Python `test_an_objective_reading_the_geometry_has_the_right_gradient` checks a
  `manta.jax` objective reading `B` against central differences, with a guard:
  without the `"Geometry"` rows of its `dg` the gradient is 0.85% out.

  A field row may read an adjoint parameter, through the adjoint problem's
  `dFieldResidual_dp`; `a_parameter_in_the_field_row_reaches_the_gradient` checks
  it against a closed form and a finite difference, and its companion records
  that an adjoint problem leaving the hook out gets zero for such a parameter. An
  objective may read `State::geom`; its `dG/dpsi` is covered in
  `ThetaPinchRunTests.cpp`.

  One defect that fixture found was **not** in the coupling. The adjoint's local
  matrix stored `+Sq` where the forward Jacobian builds `-Sq` -- the `u` row's
  `q` column, i.e. `dSources_dq` -- so `initializeMatricesForAdjointSolve` had
  not been the transpose of `assembleCellMatrix` for any case whose source reads
  `q`. Every adjoint fixture in the tree has `dSources_dq` identically zero, so
  `Sq` was the zero matrix and its sign never mattered; the coupled fixture
  carries `dSources_dq = 0.2` and put the gradient 0.48% out. The `J^T z = g`
  check is what localised it to the operator rather than to `F_p` or to a state
  that was not quite steady.

* **`python/Tests/test_reference_solutions.py::test_jax_aux_test` passed and the
  xfail is gone.** It had been `strict=True` xfail since `fdd5ee1`. The
  conclusion the note above reached -- that the C++ `nAux > 0` path was sound
  and the fault lay in `manta.jax` -- was right, and there were four faults, all
  reachable only with `nAux > 0`, which no other JAX fixture has:

  * `AuxGPrime(i, out, state, x, t)` and `dAux_dp(i, pIndex, state, x)` carry an
    extra argument *ahead of* the state, and both were decorated with
    `MaNTA_Decorator`, whose wrapper is `(self, index, states, positions,
    *args)`. So it converted the extra argument as though it were the state and
    passed the state to `jnp.array()`. They take `ShiftedState_Decorator` now.
  * `dgFn_dphi` was not decorated at all, so it was handed a raw `manta.State`
    inside a `jax.jit`, and it indexed its result `["Aux"]` -- left from when a
    State crossed as a dict, where `jax.grad` now returns the State module.
  * `JAXAdjointProblem.__init__` bound `sigma` and `source` but not `aux`, so
    `dAux()` raised `AttributeError` on the third branch of
    `ComputePhysicsDerivatives`.

  Two things about the diagnosis are worth keeping. The symptom the mark
  recorded -- "IDA's corrector will not converge at t = 0" -- was **not** the
  symptom by the time it was fixed; it had become a `TypeError` out of
  `AuxGPrime`. The first fault hit changes as the surrounding code moves, so an
  xfail *reason* ages badly in a way an xfail *mark* does not, and re-running
  before theorising was what showed it. And the reference the run is compared
  against was generated in February, before any of this broke: the solution
  reproduces it to 1e-2 relative L2 at every output time, so the fixture really
  was innocent all along.

  `python/Tests/test_jax_aux.py` now catches three of the four directly, against
  hand-differentiated closed forms rather than against another autodiff run. The
  fourth, `dgFn_dphi`, is gone from `manta.jax` since: `dg/dphi` arrives with the
  rest of the batched `dg`, and `PyAdjointProblem::dgFn_dphi` raises rather than
  dispatching to Python at all.

* **`AuxG_v` was bound to the pointwise `AuxG`** (`Python.cpp`), where
  `SigmaFn_v` and `Sources_v` name the batched `(GlobalState, positions)`
  overload. That made it an exact duplicate of `AuxG` and left the aux path the
  only one a test could not drive through the C++ serial loop -- which is how
  the pointwise hooks are exercised from Python, a `State` having no constructor
  there. Fixed, and pinned by `test_aux.py::test_auxg_v_is_the_batched_overload`.

* **A second integration on the same `SystemSolver` now works**, and
  `SolverLifecycleTests.cpp::a_second_integration_on_one_solver_matches_a_fresh_one`
  pins it -- three consecutive `runSolver()` calls on one object, compared bit for
  bit against a fresh solver. It used to fail with `IDA_ERR_FAIL` (-3) on the
  first step of the second run. Two defects combined, and it needed both:

  * `id` was all zeros, so IDA was told the whole system was algebraic and
    `IDA_YA_YDP_INIT` solved the wrong initialisation problem; and `IDACalcIC`'s
    return value was discarded, so a failure there carried on into the time loop
    from IDA's partial state. Since the algebraic components are in IDA's error
    test and their error estimate is then independent of `h`, no step was small
    enough to pass -- ten error-test failures, then `IDA_ERR_FAIL`. Both fixed in
    `536d856`, which is *after* the note recording the failure was written
    (`c9f175d`); nobody re-tested it.
  * What made the second run differ from the first: `initialiseMatrices` filled
    `RF_cellwise` and `L_global` at a hardcoded `t = 0.0` and `initialize()`
    skips it when already initialised, so a re-initialise solved its initial
    `dydt` out of the *previous run's final-time* boundary data. Those arrays are
    now sized there and filled by `updateBoundaryConditions(t0)`.

  The second defect is worth knowing about beyond this bug, for two reasons.
  With the `id` fix alone the second run completed and looked right to any
  reasonable tolerance -- it was off by 1.7e-10, which is why the pinning test
  compares bit for bit rather than approximately. And the hardcoded `0.0` was
  independently wrong for any run with `t0 != 0`;
  `the_initial_condition_uses_boundary_data_at_t0` covers that separately,
  because every other fixture in the tree starts at zero.

* **Warm starts: what a restart hands the solver, and whether `IDACalcIC` has to
  run.** Two cases in `SolverLifecycleTests.cpp`, and unlike the three
  degree-transfer cases beside them they go through an actual `.restart.nc`
  rather than through `setRestartValues` on an in-memory vector -- the netCDF
  round trip is part of what decides whether the state is still consistent.

  * `the_warm_start_keeps_the_trace_the_file_carries`. `setInitialConditions`
    finished every restart with `EvaluateLambda()`, which sets `lambda` to
    `{{u}}` -- the average of the two cell traces -- and that is not the equation
    `lambda` solves. On a restart it discarded a converged trace and replaced it
    with something that solves nothing. The test measures both: keeping the trace
    gives a weighted residual of 2.6e-3, re-averaging it gives 556, a factor of
    2e5. That is the whole of the gap, and it is what made a restart need about
    ten times as many residual evaluations inside `IDACalcIC` as a cold start --
    the effect `TestSolutions.py`'s comment beside `check_restart_round_trip` had
    already noticed and attributed correctly. On `AuxVarTest`'s round trip
    keeping the trace takes the resumed run from 1139 residual evaluations to
    1033.
  * `a_warm_start_from_a_restart_file_does_not_run_calcic`. `IDACalcIC` has no
    cheap path -- 2 residual evaluations, 2 Jacobian builds and 2 Jacobian solves
    even on a state it just converged to, because its test is on the Newton step
    -- so a restart skips it by default. The test sets no key at all, checks
    `IDAGetNumResEvals` is zero after `initialize()`, **and integrates**, because
    nothing else establishes that the state can be stepped from. It separately
    checks the warm start's residual really was small, so the integration is not
    passing for a reason nobody chose; its control is a cold start of the same
    problem, three orders further out, which is still corrected; and it finishes
    by setting `ForceConsistentIC` on the same restart and requiring `IDACalcIC`
    back, which is the only thing that would notice the key being ignored.

  * `only_a_copied_restart_is_treated_as_already_consistent`. The default is
    conditional on the transfer having been a *copy*. A restart onto a different
    degree is projected -- `setInitialConditions` moves `u`, `q`, aux and the
    scalars and then rebuilds `sigma` and the trace -- so it is a guess like any
    other, and skipping there is a broken run rather than a saving: `AuxVarTest`
    resuming at a lower degree fails with `IDA_ERR_FAIL` when `IDACalcIC` is
    skipped and completes when it runs. Both halves are asserted, because without
    the second the projection path would quietly start from an inconsistent state.
    Note that the three degree-transfer cases beside it only `initialize()` and
    compare state; none of them integrates, which is why this was not already
    covered.

  What is *not* covered, and is why the key is a boolean rather than a threshold:
  **a residual norm is not the quantity that decides the question.** It replaced
  `ConsistentICTolerance`, which compared the initial weighted residual against a
  number the caller supplied. `IDACalcIC`'s own test is `||J^-1 F||_wrms` -- a
  correction to `y` -- and the two differ by the
  per-row amplification `s_i = ||J^-1 e_i||_wrms`, which is nowhere near
  proportional to the error weights. Measured as `s_i / ewt_i` on three cases: the
  `u` rows are over-weighted by up to ~4000x, the Dirichlet `lambda` rows carry
  the largest weight in the vector on rows whose sensitivity is *exactly zero*
  (`residual` never writes them), and the `aux` rows are under-weighted by up to
  ~10x relative to `sigma`. What that costs is calibration: over six `AuxVarTest`
  warm-start states -- three tolerances, corrected and not -- `||J^-1 F|| / ||F||`
  runs from **15 to 187**, for one problem at one discretisation.

  It used to be worse than uncalibrated. Before `AuxVarTest`'s missing
  `dSigma_dPhi` block was declared, `||F||` made that warm start's uncorrected
  state look 2.4x *better* (1.6e-4 against 3.8e-4) where `||J^-1 F||` made it 6.3x
  *worse* (2.0e-2 against 3.1e-3) -- and the run agreed with the second, the
  failing Newton's correction plateauing at 1.98e-2 as `h` fell. `||J^-1 F||`
  predicted that using the *defective* `J`, which is the point of it: it measures
  the Newton the solver will actually run. With the block declared every round
  trip completes with the skip armed and the two norms order those states alike,
  so there is now **no fixture in the tree that requires `IDACalcIC`** -- which
  removes the counter-example without establishing that any threshold is safe.
  Hence a boolean: a caller restarting from a state they know is converged has
  information the norm does not, and the key is how they say so.

  A correct test costs one residual, one Jacobian build and one Jacobian solve
  against `IDACalcIC`'s floor of two of each: a factor of two, not the near-free
  test this is. And the floor is all the skip saves -- measured on an already
  consistent warm start, 2 residual evaluations and 2 Jacobian builds, which is 2
  of 89 and 2 of 21 on `AuxVarTest` at rtol 1e-6.

  The opposite failure -- a `TestDiffusion` warm start at rtol 1e-6 that could not
  complete `IDACalcIC` at all -- **was a MaNTA bug and is fixed**. `initialize()`
  passed `IDACalcIC` the interval `dt` where `tout1` wants an absolute time; every
  fixture starts at `t0 = 0` where the two agree, and that one restarts at
  `t0 = 0.05` with a cadence of `0.05`, so `tout1` landed exactly on `t0` and IDA
  refused the input. It was never about the tolerance -- it reproduced at every
  tolerance, and with `tout1 = t0 + dt` that warm start converges in 3 residual
  evaluations, as does a degree-projection restart at a weighted residual of
  8.7e3. Two cases had been written around the belief that it was a hard state;
  both are corrected, and the fail-open case below now says so.

* **`SteadyState.cpp` is barely covered, and what covers it now is its output
  rather than its algorithm.** Until recently nothing called `solveSteadyState`
  from a test at all -- the only mentions of it under `Tests/` were config
  parsing in `ConfigSourceTests.cpp` and the tolerance setter in
  `SolverPlumbingTests.cpp`. Two cases in `SolverLifecycleTests.cpp` now drive it
  end to end, both provoked by defects rather than written for coverage:

  * `a_steady_solve_writes_its_answer_to_the_output_file`. Every output call
    lived inside the time loop, which `PseudoTransient` and `Newton` skip, so a
    steady run's `.nc` held exactly one timeslice -- the `t0` one
    `initialiseNetCDF` writes during `initialize()`, i.e. the *initial
    condition* -- and its `.dat` one block of the same. The converged state
    reached `yJac` and the restart file's `Y`, so `getSolution` was always right;
    only the files were wrong, and every steady run in this tree is driven from
    Python, which reads `yJac`. `writeDiagnostics` is called from
    `WriteTimeslice` and nowhere else, so a physics case's per-slice diagnostics
    were never called at all while `initialiseDiagnostics` and
    `finaliseDiagnostics` both ran -- the scaffolding at both ends with nothing
    hung on it. The converged state is now stamped
    `SystemSolver::STEADY_STATE_TIME` (1.0, a label rather than a time -- see
    `docs/running.rst`), and the test checks it against the closed form `u = 1-x`
    as well as requiring the two slices to differ.
  * `a_converged_steady_state_leaves_no_stale_derivative`. `solveSteadyState`
    damps through a scratch vector and never wrote back to `dYdt`, so on return
    it still held the `t0` derivative `IDACalcIC` left -- 103.4 in norm on
    `AdjointPoster` at a converged steady state, where the defining property of
    the answer is that it vanishes. `WriteRestartFile` and `writeDiagnostics`
    both read it, so a restart from a steady run resumed with a `y` and a `y'`
    that did not belong together. The check is exactly zero, not merely small: it
    is set rather than converged to.

  More cases have landed since, each also provoked by a defect:

  * `the_SER_rate_and_floor_change_the_cost_and_not_the_answer` measures the schedule through physics evaluations -- 180 at the defaults, 1236 with the floor at 1, 636 with the floor at 1 and the rate at 2, under the default `NewtonStep` test -- and requires the converged state to be identical in all three. An option that changed the answer would be a bug; one that changed nothing would be inert.
  * `the_steady_diagnostics_count_the_whole_solve_not_the_last_step`. **KINSOL zeroes its own counters at the top of every `KINSol` call**, so the continuation loop has to sum them as it goes; reading them once at the end -- the obvious thing, and what this did first -- reported 1 Newton iteration against 5 continuation steps and 35 Jacobian solves. Self-evidently impossible, and it still looks like a number, which is why the test asserts invariants (`newtonIters >= steps`, `residualEvals == kinFuncEvals + steps + 1`) rather than values. The second of those also pins the counter snapshot being taken before the first `steadyNorm()`, which it was not to begin with.
  * `a_failed_steady_solve_still_writes_the_last_state_it_reached`, using a tolerance nothing can reach so the solve stalls at ~1e-16 and exits by the "ran out of continuation steps" path. It also checks the per-step trace survives the throw and is complete, since a run that failed is the one whose trace is worth having.
  * `the_per_step_records_sum_to_the_totals`. The per-`KINSol` records and the totals are gathered by two different routes -- the totals difference MaNTA's monotonic counters across the whole solve, each record differences them across one step -- so their agreement is a check rather than a restatement. It is what would catch a step whose record was never closed, and two of the three exits from the loop body are a `return` and a `throw`, so that is not hypothetical. The offsets are asserted exactly: `sum(jacBuilds)` and `sum(jacSolves)` *equal* the totals because nothing builds or solves outside the loop, while `sum(residualEvals) + 1` is the total, the one being the merit evaluation made before any step exists to charge it to. It also pins the records being cleared per solve rather than accumulated, which `PyRunner` depends on.
  * `newton_jacobian_reuse_trades_builds_for_solves` and `newton_max_iterations_caps_every_inner_solve`, which read the two KINSOL settings back through the diagnostics rather than through KINSOL -- there is no `KINGet` for `msbset`, and behaviour is the thing worth pinning anyway. Both need a **nonlinear** fixture, so `SolverLifecycleTests.cpp` carries a small `NonlinearDiffusion` (`sigma = (1 + u^2) q`): on `TestDiffusion` every inner solve converges in one Newton iteration, builds equal solves at every setting, and a reuse test would pass while measuring nothing. That degeneracy is checked for explicitly rather than assumed, so a change to the fixture that quietly made it linear fails the test instead of hollowing it out. Measured: reuse 1 gives 16 builds for 16 solves, reuse 10 gives 7 for 29, and the two agree on the answer to 1e-8. The iteration cap is read per step rather than in total, because a total could be held down by the solve simply needing fewer iterations, where a per-step maximum of exactly the cap can only come from the cap binding.
  * `the_newton_settings_refuse_values_that_cannot_work`. Zero iterations cannot make progress, and zero *reuse* is KINSOL's "use the default" sentinel -- so passing it through would silently mean 10 rather than what was asked. Zero is meanwhile legitimate for the step tolerance, where KINSOL implements exactly that meaning, and the test pins both readings of zero so they cannot be regularised into one.
  * `the_per_step_diagnostics_print_without_the_summary`. `SteadyStateStepDiagnostics` and `SteadyStateDiagnostics` are independent; this pins the direction that is easy to get wrong, since a trace implemented as extra detail inside the summary block would make the more specialised request unreachable without the less specialised one. Rows are counted from the outcome column rather than by counting lines, so an unrelated line elsewhere in the run cannot make it pass.
  * `only_a_time_marching_run_pays_for_calcic` and
    `skipping_calcic_leaves_the_steady_answer_alone`. `initialize()` ran
    `IDACalcIC` unconditionally, including for a solve that never takes an IDA
    step and so discards its answer with the first accepted continuation step.
    Worse than wasted: `IDACalcIC` is a damped Newton solve in its own right and
    fails on initial conditions the steady solver handles easily --
    `python-examples/jardin-critical-gradient` records `IDA_CONV_FAIL` (-4) from
    starting at the *exact* steady state, which is the one guess a steady solve
    would have taken instantly. The first test reads `IDAGetNumResEvals` straight
    after `initialize()`, which is zero unless something asked IDA to solve;
    MaNTA's own `nResidualEvals` would not do, since the debug `.dat` blocks and
    the steady solve increment it too. It covers three configurations, because
    the condition is `solvesForSteadyState()` -- the *conjunction* of armed
    termination and a non-`TimeMarch` mode -- and the trap is reading the default
    `PseudoTransient` as a steady solve when nothing armed termination. Mutating
    the gate to a constant fails it in both directions. The second test pins the
    thing that actually matters: what the solve converges to must not depend on a
    correction that was going to be thrown away, checked at both steady modes
    against `TestDiffusion`'s closed form. Measured on the benchmarks, this cut
    physics evaluations per point by four on `park-convergence` and
    `jardin-critical-gradient` and by thirty-five on `shestakov-nonlinear`, at
    both steady modes, with every converged answer identical bit for bit and
    `TimeMarch` untouched. Quoted as a difference rather than as totals because
    the totals move whenever anything else in the prologue does; `PERFORMANCE.md`
    carries the current ones.
  * `a_steady_solve_spends_the_physics_sweeps_it_has_to_and_no_others` pins the
    whole budget instead of one saving in it: `2 + 3n` grid sweeps of the
    physics for `Newton` and `2 + 4n` for `PseudoTransient` over `n`
    continuation steps, counted by a `CountingDiffusion` that tallies `SigmaFn`
    and `dSigmaFn_dq` separately. It exists because nothing else here would
    notice a duplicate sweep: it changes no answer, so every other test in this
    file passes with one reinstated, and the only symptom is the bill a case
    with an expensive flux pays. The two fixed sweeps are `assignSigmaFromFlux` and the
    already-converged test; the extra one per step in the damped column is the
    merit evaluation that a finite `dt` still has to make. `rejected == 0` is
    asserted alongside, so a fixture that started rejecting steps would report a
    changed solve rather than a broken count.

  And four cover the merit function, which was the largest of the remaining
  gaps: everything the solve decides is decided by comparing that one number
  against `steady_state_tol` or against its own previous value, and it used to
  be a lambda inside `solveSteadyState` that nothing could reach. It is now
  `SystemSolver::steadyResidualNorm`, and **weighted** rather than flat --
  `1/sqrt(h_K)` on the rows that are pairings against the basis, 1 on the trace
  rows and the scalars, from `SystemSolver::residualWeights`.

  * `the_steady_merit_function_is_the_undamped_residual_two_norm` recomputes it
    from outside -- zero derivative, `residual` at `t0` and `Y`, then the weights
    **written out by hand** rather than read back from `resScale`, since reusing
    the solver's own vector would pin the contraction and say nothing about the
    weights. Exact equality, and separately that the result is neither the flat
    norm nor an RMS one. Then it sets a distant `uPrev` and `ptcStep = 1e-4` and
    requires the value not to move while the damped residual KINSOL sees moves by
    more than 10x. That last half is the part worth having: a merit function that
    included the damping could be driven to zero by shrinking `dt` without the
    state going anywhere.
  * `the_steady_merit_function_does_not_move_with_the_mesh` is the property the
    weights exist for, and it **replaces a case that asserted the opposite**. Same
    physics, same `k`, same initial function, 4 / 8 / 16 cells: `‖F‖` is
    1.11145 / 1.11294 / 1.11344, ratios 1.00134 and 1.00044, where the flat norm
    gave 0.5557 / 0.3935 / 0.2784 and a ratio of 1/sqrt(2). Held to 1%, which
    discriminates against the old behaviour by a factor of 300, plus a second
    assertion that the departure from 1 *shrinks* with `h` -- measured by 3.0 over
    one refinement, and extended to 64 cells the sequence reaches 1.113613 with
    departures falling by 3.2, 3.8, 4.8. That is what separates converging on a
    limit from being close on three meshes; a norm still carrying a fractional
    power of `h` would hold the ratio constant and could slip through the window
    alone.
  * `the_weighted_norm_is_mesh_independent_only_near_a_solution` is the honest
    limit of that claim, and it is the finding this work turned up. Overwrite `u`
    with a fixed function and leave `sigma`, `q` and `lambda` stale, and the `q`
    and `lambda` rows hold the `O(1)` trace and derivative terms of the weak form
    rather than an `O(h)` pairing -- the `1/h` from `phi'` cancels the `h` from the
    measure. The flat norm then **grows** like `1/sqrt(h)` (4.275, 6.166, 8.834,
    12.58, 17.86 on 4 to 64 cells) where the consistent state fell like `sqrt(h)`,
    and the weighted norm grows like `1/h` (7.495, 14.57, 28.74, ratios 1.94 and
    1.97). Two mechanisms, opposite signs, and which dominates is a property of
    the *state* -- so **no fixed row weighting is mesh-independent everywhere**,
    and this one does not claim to be. What it fixes is the regime the convergence
    test fires in, which is the one where the residual is small.
  * `KINSOL_measures_the_same_thing_the_continuation_loop_does` pins the coupling
    that makes a one-sided fix wrong. `KINSetFuncNormTol` is handed the same
    `steady_state_tol` and KINSOL's own test is `N_VWL2Norm(fval, fscale)`, so the
    fix is to hand KINSOL the *same weights* as `f_scale` rather than to normalise
    one side -- `solveSteadyState` passes `resScale` where it used to pass
    `kinScale` twice, and the agreement is structural instead of a coincidence
    that held while both were flat. In `Newton` mode the damping term is
    identically zero, so the two are the same number: measured bit-identical at
    1.302e-15. The case asserts `u_scale` is still unit *and* that `f_scale` is
    not, because those are different vectors -- `u_scale` drives the step-length
    test and the Newton step clamp -- and a version checking only the first would
    pass while comparing two flat norms.

  Verified against the two configs in the tree that arm a continuation solve, at
  `SteadyStateTolerance = 1.0e-11`: the initial `‖F‖` rises by exactly `1/sqrt(h)`
  -- park-convergence 0.553794 to 1.10759 on 4 cells (2.0000 against 2.0000),
  jardin-critical-gradient 1.23603 to 3.90868 on 10 (3.1622 against 3.1623) --
  and **neither run's continuation step count changes**, 3 and 5 respectively,
  both still converging to round-off. `shestakov-nonlinear` is unaffected because
  it pins `TimeMarch`, which makes its steady test only at output times, and
  under the default `NewtonStep` test does not read this norm at all.

  What is still uncovered is the rest of the algorithm -- step rejection, the
  `KINSetMaxNewtonStep` clamp, and the hard-`KINSol`-failure path (the ordinary
  exhaustion path above shares its `catch (...)` in `Solver.cpp`, but not the
  code that reaches it).

  **That gap has now cost something, so it is worth stating what it cost.** Which
  `KINSol` return codes the loop tolerates is decided in one condition and no test
  reaches it. `KIN_MXNEWT_5X_EXCEEDED` (-7) was treated as fatal where
  `KIN_MAXITER_REACHED` was treated as "this dt was too ambitious, damp and retry",
  and under continuation those are the same signal -- so pseudo-transient
  continuation appeared to have an intrinsic limitation on `shestakov-nonlinear`
  that it did not have. `MESH-REFINEMENT.md` §5 recorded that as a property of the
  method for months; §11 has the retraction and the measurements. The same
  condition also excluded `KIN_STEP_LT_STPTOL`, which is `+2` and therefore cannot
  reach a `retval < 0` branch at all -- dead for as long as it had been there.

  Covering it needs a case whose Newton direction genuinely diverges, which
  `TestDiffusion` cannot supply and none of the registered C++ cases does either.
  The behaviour is exercised only by `python-examples/shestakov-nonlinear`, which
  `make python_tests` does not run (`pytest.ini` is `testpaths = python/Tests`), so
  **nothing in CI would catch a regression here.** That is the honest status.

* **`SpectrumTests.cpp`** -- where the semi-discrete spectrum lies, and what the
  flux has to do to put it there. This exists because the time integrator is
  chosen on a claim about the spectrum: BDF of order three to five are only
  `A(alpha)`-stable, at 86.03, 73.35 and 51.84 degrees, so an eigenvalue further
  than that from the negative real axis is outside the wedge and the choice is
  wrong. Nothing else in the suite looks at the spectrum at all.

  The quantity is the finite spectrum of the pencil `(dF/dY, -dF/dYdot)`, both
  finite-differenced from the residual, with the Dirichlet trace unknowns
  eliminated first -- their rows are identically zero, since the residual does
  not write them, which makes the pencil *singular* rather than merely
  rank-deficient if they are left in. Note that a mode `exp(lambda t)` is a
  value of `lambda` at which `J(lambda)` is singular, so this is the set of
  coefficients the linear solve must never be handed, not a new object.

  Four things are pinned. The count of finite eigenvalues equals `rank(M)`,
  which is the index-one statement counted rather than asserted. For constant
  `kappa` the low modes reproduce `-n^2 pi^2` to 1e-9 and the extreme eigenvalue
  scales as `h^-2` -- the validation, and the parabolic scaling that makes an
  implicit method necessary. Every diffusive flux tried, including a
  critical-gradient `chi(q)`, gives a real negative spectrum. And, the sharp one:
  for a matrix flux the angle is `max_k |arg mu_k(D)|` with `D = d(sigmahat_j)/d(q_k)`,
  reproduced to six digits against `arctan b` for
  `D = [[1, b], [-b, 1]]`.

  That last case is why the test is worth having rather than obvious. `D`
  positive definite is *not* sufficient for the wedge: that matrix has symmetric
  part the identity and is outside BDF5's wedge at `b = 3` and BDF4's at
  `b = 10`. A symmetrisable `D = S A` is at angle zero however asymmetric it
  looks, which is the condition a transport model actually satisfies.
  `docs/physics_interface.rst` states it for case authors.

  Not covered: a state-dependent `D` whose spectrum leaves the sector somewhere
  in the domain but not everywhere, which is the case where the angle would be
  neither constant nor predicted by a single `D`.

  Note also what the fixture cannot show: `TestDiffusion` is *linear*, so each
  inner solve converges in one Newton iteration and Jacobian builds equal
  Jacobian solves. The separation those two counters exist to report only
  appears on a nonlinear problem -- `AdjointPoster` at `k = 3` on 6 cells pays 7
  builds against 35 solves. An assertion of `builds < solves` was written here
  first and failed for exactly that reason.

* **The C++ mirror plasma is gone.** `PhysicsCases/MirrorPlasma.{cpp,hpp}`,
  `PhysicsCases/MirrorPlasma/` and `PhysicsCases/CurvedMirrorPlasma/` were
  removed in favour of `python-physics/mirror-plasma`, which is the
  implementation that is developed now. `MirrorPlasmaTest.cpp` went with them:
  two cases, `plasma_init_tests` and `neutral_model_tests`, both of which
  constructed a `PlasmaConstants` and checked collision times and neutral rates
  against hand values. Nothing replaces them here — the equivalent checks are
  `python-physics/mirror-plasma/test_mirror.py`, which is not run by
  the `python` test (`pytest.ini` is `testpaths = python/Tests`) and needs
  `desc` and `optimistix`. That is a real reduction in what CI covers, recorded
  here rather than left to be discovered.

  `CurvedMirrorPlasma/` had never compiled in any case (commit `c17fa42`,
  "start to add in curved stuff (doesn't compile)"): 49 errors, including
  references to a `CurvedMagneticField` class and a `PlasmaTypes` enum that were
  never written. It was excluded from the build's physics sources for that
  reason, and it
  depended on `MirrorPlasma` and `PlasmaConstants`, so it could not have
  outlived them.

* **`PhysicsCases/` is reported but not gated.** It is exercised as test
  fixtures rather than as a coverage target in its own right.

## Threading

The physics is never threaded — the batched wrappers that fall back on pointwise
hooks are serial loops whatever `MANTA_OPENMP` says, because a case that supplies
only pointwise hooks never agreed to be called concurrently, and because a Python
case's GIL makes it more than 13x *slower* rather than faster. Only the solver's
own cell loops are parallel. `docs/physics_interface.rst` states the rule and
`docs/dev/parallelism.md` has the measurements.

`UtilityTests.cpp` carries four `parallel_for` cases. Three of them are near-
tautologies in an ordinary build — without `MANTA_OPENMP` the helper is a plain
loop — and they are there because the thing they pin cost a **process abort**: an
exception thrown by a physics hook inside an OpenMP loop reached
`__cxa_call_terminate` instead of `static_residual`'s handler, killing the whole
suite. `an_exception_from_the_body_reaches_the_caller` throws from the last index
deliberately, because the original defect passed whenever the throw landed on the
master thread.

**They only bite in a build that sets the option.** Until 2026-08-25 nothing did
— no CI leg, no preset — which is how the abort survived. `ci.yml` now has a
`Build + tests (g++-15, OpenMP)` leg, and it is in the branch-protection required
list, so a red one blocks a merge.

To run them by hand:

```sh
cmake -B build-omp -DMANTA_OPENMP=ON && cmake --build build-omp -j 6
OMP_NUM_THREADS=6 MKL_NUM_THREADS=1 ctest --test-dir build-omp --output-on-failure
```

`MKL_NUM_THREADS=1` is not optional on a box whose BLAS threads itself. With it
unset, `OMP_NUM_THREADS=6` also threads the BLAS, and the changed reduction order
was enough to fail `afn_tests/the_jacobian_agrees_with_the_residual_for_a_nonunit_coefficient`
with `IDACalcIC could not complete` — in a configuration where **none of MaNTA's
own loops were parallel at all**, since that test's 3 cells and 12 physics points
are both below the grain floors. Confirmed by separating the variables:
`OMP_NUM_THREADS=6 MKL_NUM_THREADS=1` passes, `OMP_NUM_THREADS=1
MKL_NUM_THREADS=4` fails. Worth remembering before attributing any threaded-build
failure to a race.

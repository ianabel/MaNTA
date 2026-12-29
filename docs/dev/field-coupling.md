# Self-consistent magnetic fields

Field models, equilibrium models, the coupling tiers and the coupled solves. `docs/field_coupling.rst` is the user-facing interface document.

A `FieldModel` (`FieldModel.hpp`) contributes `nFieldDOF` unknowns `psi`, one
residual row each, and `nGeometry` derived *geometry slots* `g_s(psi, x, t)`.
It follows the physics-case pattern throughout — a validated spec, a
process-global registry with the same two throws, its own toml table, selected
by name from the config. `docs/field_coupling.rst` is the interface document and
`--list-options` prints the keys; what follows is what neither says.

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
`initialize()`'s unconditional part**, with its twin `outputEquilibriumCache`,
which is what everything outside the residual and the Jacobian reads
(`geometryAt`: output, diagnostics, a case's initial reads) so that none of
them replaces the solve's warm start -- output is written at IDA's
interpolated states, which the solve never evaluated. That is the `RF_cellwise` trap again: deleting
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
a field or equilibrium model on a case whose `SystemSpec::readsGeometry` is false
(`checkGeometrySource` — the geometry slots are the field's only channel, so it
could not reach the solution; `PlainDiffusion` in `CoupledResidualTests.cpp`
declares it while reading nothing, on purpose, to hold the transport rows blind
for the layout tests, and `PlainDiffusion(false)` is what the refusal is tested
against); an adjoint with global scalars beside any source of geometry
(`geometrySourceFor` for a configured run, `initialize()` for one set up
through the API, `assembleAdjointOperator` on demand -- see below); a field DOF
declared differential whose row carries no `d/dt` (`initialize`, naming the DOF,
because left to IDA it is `IDA_LINESEARCH_FAIL`); a restart whose file's
`nField` disagrees with the configured model's; and **four naming refusals that
exist because the spec's names are now netCDF names** — a name netCDF would
reject, and a DOF sharing a name with a geometry slot, both in
`FieldModelSpec::validate()`; a group name colliding with a transport variable,
an aux variable, a scalar or one of `Grid`/`RestartData`/`x`/`t`/`nVariables`, in
`checkGeometrySource`, which is the earliest point that knows both. Left to netCDF
these are an `NcBadName` or `NcNameInUse` out of `ncGroup.cpp` at the *first
write*, naming netCDF's source and a line number and neither MaNTA nor the
spec. The DOF-versus-slot one is new with this layout: the two lists used to be
written nowhere near each other and now share one group, and `checkNames`
compares each list only with itself.

**Global scalars beside a source of geometry** couple through the geometry in
both directions, and every scalar hook sees it. `dSources_dScalars_Mat` reads
the physics nodes (`physicsNodesAt`: geometry filled, the clamp applied) under
both schemes -- its basis-node branch used to rebuild its `State`s from
`DGSoln::evalOnNode`, which has no geometry rows, and read past the end of an
empty vector. `ScalarG`, `ScalarGPrime` and `dScalarG_dt` get `scalarStatesAt`:
the basis nodes with their geometry, copied from the physics nodes' when the two
coincide and otherwise a second `Geometry` call on the *same* cached equilibrium
(no second solve; `the_basis_nodes_geometry_costs_no_second_equilibrium_solve`).
`InitialScalarDerivative` has a four-argument overload carrying `t`, which the
Python trampoline overrides to hand the same state (`TransportSystem::nodalStates`).
The scalar rows' coupling comes from `ScalarGPrime` itself: its `dG` has
geometry rows (`FunctionalDerivativeArray::add(..., nGeom)`), so a `manta.jax` case,
whose gradient is over a state that now carries `Geometry`, returns
`dG_s/d(geometry)` with no change of its own. That is read out as
`ScalarCouplingDerivatives::dGdGeometry` at tiers 1 and 2 and enters as C's
scalar rows: at tier 2 chained through `dGeometry_dpsi` into `A1_scalar`
(`scatterA1Column`, `subtractA1Times`); at tier 1 as `ReducedBlocks::scalarAg`,
for which, under the superconvergent scheme, the coupling variable also carries
the geometry at the basis nodes (`couplingPoints`), since the response there is
not the response at the star nodes. Every coupled solve then composes, because
`solveTransportJac` already borders the scalars. `GeometryDerivatives` governs
the transport hooks only: `ScalarG` is the case's own function, and
`Differenced` does not difference it. Three things are load-bearing. **A
geometry source's input carries no scalars** (`geometryInputAt`): the
equilibrium cache keys on the cell prefix and the response sees only `dx`, so a
model reading a scalar would go stale silently; it is handed an empty vector
instead. **The scalar rows' coupling is checked against a finite difference**
(`ScalarGeometryTests.cpp`), with a guard that zeroing `A1_scalar` or `scalarAg`
misses by orders more, and tier 1 is pinned to tier 2 with psi eliminated,
scalars and all. **The adjoint is refused**: the coupled adjoint solves do not
border the scalars and `solveBorderedAdjoint` does not couple the field, so a
gradient would drop the share crossing between them with `G` exact.

**A boundary datum that reads the geometry at its own face**
(`SystemSpec::boundaryReadsGeometry`). The case this is for is a mirror's wall
density, `g_D = V'(x_wall) n_wall`. `TransportSystem::BoundaryValue(i, side, t,
g)` and its two derivatives default to the `LowerBoundary`/`UpperBoundary` pair,
so a case that knows nothing about it is untouched, and `g` is empty unless the
flag is set and a model is attached. It requires `readsGeometry`, which is the
permission `setFieldModel` consults; without it the geometry asked for could
never be supplied.

**`assembleBoundaryData` takes the state**, because the geometry is a function
of it. That is the substance rather than a signature change: `y` is IDA's
accepted solution and `residual()` is handed a trial state a Newton step away,
so a datum evaluated at `y` inside a residual is assembled from a different
state than the rest of its row. `residual()` passes `Y_h`,
`updateMatricesForJacSolve` passes `yJac`, and the old
`updateBoundaryConditions(t)` survives for the places where `y` *is* the state.
Two orderings moved with it: `faceStates` and `faceJumps` read a Dirichlet
face's trace as the datum and run *before* the residual's assembly -- tau is
wanted at the trial state before the data are built from it -- so each fills the
face geometry for itself; and `setInitialConditions` assembles at the top,
before `psi` is set and before a restart is copied in, so it re-assembles once
the state is there (guarded on the flag, because an unguarded second evaluation
at `t0` is a behaviour change for a hook that is not a pure function of `t`).

The coupling enters the **q and u rows of the first and last cells**, which are
the two terms `assembleBoundaryData` writes, `< g_D, v.n >` and `< tau g_D, w >`.
At tier 2 it is added straight into `A1_cellwise` there; **A1's q rows have been
identically zero since A1 existed**, so they are this feature and nothing else,
which is what makes the test's guard exact. Tier 1 cannot do the same: a cell's
`A_g` columns are that cell's *physics* nodes and the two faces are not among
them (Chebyshev points of the first kind are strictly interior), so the faces
are appended to `couplingPoints` -- before the scalar block, which has to stay
the tail -- and the term gets `ReducedBlocks::boundaryAg`, applied into the cell
that owns each face. `GeometryDerivatives::Differenced` differences
`BoundaryValue` itself, two faces rather than a batch over the grid.

**A datum on any other kind of end goes to that face's trace row instead**, and
has a block of its own there: `A1_trace` at tier 2 and
`ReducedBlocks::boundaryTraceAg` at tier 1, each two `(nVars, nGeom)` or
`(nVars, nField)` blocks, lower face first. `assembleBoundaryData` writes
`-c` into `L_global` at the lower face and `+c` at the upper and the residual
subtracts it, so `d(row)/dc` is `+1` below and `-1` above -- `boundaryRowDp`'s
signs, for the same four kinds. Those blocks are **entirely** this feature:
nothing else in either tier writes a trace row at all, which makes zeroing them
an exact control rather than an approximate one.

**It is not only Neumann and Mixed.** A *linear* general row -- `TraceRow` or
`FluxRow` with coefficients -- takes its datum from the same `boundaryDatum`
that a Mixed end's comes from, so it reads the geometry by the same route and
gets the same block, with `-1` at both ends for a trace row and the flux row's
`-n` otherwise. A general row the `BoundaryRows` hook supplies has no datum and
cannot read the geometry at all: `boundaryFaceState` builds its `State` with no
geometry slots. **Covering every datum that `BoundaryValue` reaches is what
retires the refusal rather than narrowing it.**

The two faces go into tier 1's `couplingPoints` **once**, for both halves of
the data: it is one geometry per face, and a case with a Dirichlet lower end
and a Neumann upper one reads each face in one of the two blocks.

One refusal is left, made at `initialize()` and again at
`assembleAdjointOperator` as the scalar one is. **Tier 1's adjoint is
refused**: its transposed coupling variable is the geometry at the physics nodes
cell by cell, with no place for the two faces, so the gradient would drop the
boundary's share with `G` exact. **Tier 2's adjoint is not.** The cell half of
it arrived free -- `assembleAdjointOperator` rebuilds `A1` from the forward
blocks and transposes wholesale -- but **the trace half did not, and the
difference is structural**: a trace unknown lives on a face *between* two
cells, so it has no cellwise block to be transposed along with. `A1_trace` is
transposed explicitly in `transposeFieldCoupling`, `applyA1TraceTranspose`
pairs it with the adjoint lambdas, and `AdjointCouplingOperator::applyCT` takes
those lambdas for it. `BoundaryGeometryTests.cpp` checks both halves against a
finite difference of the coupled residual transposed, with the relevant rows
dropped from the record as the control (9.6e-10 against 2.31 for the cell half;
8.7e-11 against 1.6e14 for the trace half -- the transposed operator is close
to singular without it, which is what a missing trace row does).

**This does not weaken `solveTransportAdjoint`'s contract**, and the plan that
asked for the work predicted that it would. That contract is that the trace
rows' *right-hand side* is identically zero. `A1` is `d(transport residual)/
d(psi)`: a **column** block of the forward Jacobian, so its transpose carries
the adjoint lambdas *out of* that solve and into the field rows and never puts
anything into the right-hand side going in. What would break the contract is a
trace dependence in `A2` or in the objective, and neither has one --
`transposeFieldCoupling` still checks `A2` for it rather than assuming.

The whole problem has a closed form there: `sigma_hat = q`, `S = 0` and
`psi = Int u dx` close on `psi = 1 + t`, `u(x) = (1+t)(1 + psi - 2 psi x)`,
which is *linear* and so exactly in the discrete space. The residual on it is
1.8e-15 at every tier and 1.26 with a datum that ignores the geometry. That is
deliberately not a convergence study: **a boundary datum wrong by a constant
converges beautifully to the wrong function**, so a rate alone would not see it.

Each trace-row kind has a closed form of its own, by the same construction and
for the same reason. A Neumann upper end closes on `psi = 3`, `u = 4 - 2x`; a
`Mixed(1, 1/2, 0)` one on `psi = 3/2`, `u = 5/2 - 2x`. Both leave 4e-15 at
every tier, and 3.77 with a geometry-free datum. The coupled Jacobian's trace
block is then checked against a finite difference of the residual: 1.4e-10 at
tier 2 and 1.7e-10 at tier 1, against 0.13 and 0.068 with the block zeroed.

**A model that moves its own mesh** (MEQ's AS-4). `EquilibriumModel::Adapt`
and `EquilibriumModel::WriteRestart` are optional, and a model overriding
neither runs byte for byte as it did. `Adapt` is called only under
`AdaptEquilibrium` and only from `SystemSolver::adaptEquilibrium`, which has
exactly two call sites: an accepted step at an output time (`Solver.cpp`'s
march loop, after `WriteTimeslice` and before the steady test) and the start of
a resumed steady slice (`solveSteadyState(resume)`, above the dispatch, so
NewtonStep, Objective and KINSOL all get it). Never from a residual, a Jacobian
build, `IDACalcIC` or KINSOL.

Three things are load-bearing in the fix-up. **`equilibriumCache` is replaced,
not dropped**: its key is the state's bytes and the time and carries no mesh
generation, so a drop would miss at the same `Y`, solve again, and do it from a
null warm start. **`outputEquilibriumCache` and `reducedBlocks` are dropped**:
the first is the one most likely to hold the old generation at this very state,
since an output-time adapt is taken from it, and the second holds a
`shared_ptr` to the equilibrium its blocks were built on. **Everything is built
into locals first**, so a throwing `Adapt` -- how MEQ reports a session that is
not adaptive -- leaves every cache as it was.

**No Jacobian is forced out of the way between steady slices**, contrary to
MaNTA's own 2026-12-15 reply to MEQ. `SUNNonlinSolSolve` is handed
`callLSetup = SUNTRUE`, and SUNDIALS' Newton runs `LSetup` at the start of
every nonlinear solve, so every continuation step -- the first of a resumed
slice included -- begins with `steadyJacSetup`. `NewtonJacobianReuse` governs
reuse *within* a step, and an adapt never lands inside one.
`an_adapt_between_slices_leaves_no_stale_jacobian` pins that invariant.

**A time march reinitialises IDA after an adapt**, which exposed a counter bug
older than this work. `IDAReInit` zeroes IDA's counters; the `t0` site
*assigned* what they held into two carry-overs and carried no step count at
all. Assignment is right exactly once from zero, which is all it ever was when
`t0` held the only reinit in a run. `accumulateCountersForReinit()` adds,
carries the steps too, and is now the only way this is done.

That change is a no-op on every path that exists without `AdaptEquilibrium`,
which is worth knowing before anyone goes hunting for a regression: the `t0`
reinit runs inside `initialize()`, before any `IDASolve`, and `IDACalcIC` does
not touch `ida_nst`, so the step count it now carries is zero; the other two
carry-overs are zeroed just above, and `x += v` from zero is `x = v`. The
byte-identity run over the regression configs says the same thing
independently. What the change buys is the *second* reinit, which an adapting
march takes at every output time it moves at, and which assignment would have
silently thrown the earlier segments away at.

**`EquilibriumSpec::writesRestart` is not tidiness.** `writeModelRestart` hands
the model the equilibrium at the restart state through `outputEquilibriumAt`,
which *solves* when neither cache is at it -- which is every run with
`WriteGeometry` off, whose output path asks the model for nothing. Without the
flag every tier-0 run paid an extra equilibrium solve to build a restart the
default `WriteRestart` discarded;
`write_geometry_off_asks_nothing_for_output` is what caught it.

**`EquilibriumSpec::writesOutput` and `FieldModelSpec::writesOutput` are the
same bargain, for the model's own output group.** `initialiseModelOutput` hands
a tier-0 model the equilibrium at the written state, through the same
`outputEquilibriumAt` -- so without the flag a `WriteGeometry = false` run with
no hooks overridden would pay an equilibrium solve to find out there was
nothing to write. `model_output_tests/a_model_that_declares_no_output_is_asked_for_nothing`
checks both halves: no hook call, and `getOutputEquilibriumSolves() == 0`.

The flag is on both specs although it buys nothing on `FieldModelSpec` -- psi is
in the solution vector, so a field model's hooks cost nothing to call. Two specs
read by the same authors, one of which had the rule, is a rule learnt once and
then not applied. `FieldModelEquilibrium` carries it across from the field
model's spec, or a model run at tier 0 would stop writing its group with
nothing said.

**`ModelOutput` is held by the solver for the run and valid only inside a
hook.** The three hooks are bracketed by `ModelOutput::Scope`, and everything on
the writer throws outside one. It cannot be constructed per call instead: the
variables declared in `initialiseOutput` are what `writeOutput`'s `put` looks
up, so the registry has to outlive the first call. That makes it run state, so
`modelOutputWriter.reset()` goes in `initialize()`'s unconditional part -- the
`RF_cellwise` rule applied to a handle rather than to data, since the group it
holds belongs to the previous run's closed file.

**Reserve every declared slot and DOF, not the written ones.** Which slots a run
writes is `GeometryOutputSlots`, so reserving only those would refuse a model's
variable name on some runs and accept it on others -- and the one that accepted
it would then hit `NcNameInUse` from inside `ncGroup.cpp` the moment the config
changed. `modelOutputReservedNames` asks the spec, not the file.

**The model's group is in the slice file and in neither restart file.**
`initialiseFieldOutput` is called on both files, and `initialiseModelOutput` is
deliberately a separate call made only from `initialiseNetCDF`. A restart
carries what reconstructs MaNTA's state and nothing derived
(GEOMETRY-IO-PLAN.md 10.4); `the_model_s_own_output_is_not_in_the_restart_file`
is what says so.

**The model's restart file is named once, in `SystemSolver::modelRestartPath`,
and the run's restart file is named once, in `restartFileFor`.** The writer and
the reader are on opposite sides of a run and were written months apart; the
`<OutputFilename>.restart.nc`-or-`RestartFile` rule had three copies (MaNTA.cpp,
PyRunner.cpp, and nothing else knew it at all). A reader that spells the
filename for itself is a reader that quietly stops finding what the writer
wrote, and nothing fails — the model just cold-starts.

**`readModelRestart` goes above `ApplyDirichletBCs` in the restart branch, not
below it.** The seed has to be in `equilibriumCache` before anything evaluates
physics at the restored state, because the first `Solve` is the one that gets
the warm start — and on the projection path that first `Solve` is taken by
`assignSigmaFromFlux`, a few lines down.

**`writesRestart` gates the equilibrium solve, not the hook.** What the flag was
introduced to prevent is `outputEquilibriumAt` solving when neither cache is at
`(y, tret)` — `write_geometry_off_asks_nothing_for_output` pins that cost. When
a cache *is* at that state, handing the equilibrium over is free, so the call is
now made whether or not the flag is set, and the read half is gated by nothing
beyond the file existing. The failure this fixes is not hypothetical:
`meq.manta` needing `writes_restart = True` before its hook would fire took
three attempts to make reachable from Python and failed silently each time
(GEOMETRY-IO-PLAN.md §8 Q3). `haveEquilibriumAt` is `outputEquilibriumAt`'s own
test lifted out, so the gate asks the same question the solve would.

**`FieldModelEquilibrium::ReadRestart` returns null on purpose.** At tier 0 psi
is the wrapped model's alone and this class does not own the file the model just
read, so it cannot build a `FieldModelState` out of it. The warm start comes
back through the model's own `InitialFieldValue`, which `Solve` asks for when it
has no warm start. Returning a state here would need this class to agree with
the model about the file's contents, which is exactly the coupling the restart
hooks exist to avoid.

**The three initial-state hooks are not overloads, and that is deliberate.**
`FieldModel::InitialFieldFromProfiles` sits beside `InitialFieldValue` rather
than overloading it, and `TransportSystem::InitialScalarValueFromState` beside
`InitialScalarValue`. Overloaded, a model or case that overrode only the old
one would *hide* the new one, which `-Woverloaded-virtual` makes a hard error in
this build — and for `InitialScalarValue` that is every case with a scalar. The
first attempt did overload them and broke the build in both places, one of them
inside pybind11's `.def`, where the symptom was `op_enable_if_hook is not a
member of char[19]`.

**The initial equilibrium is seeded into `equilibriumCache` under an empty
key.** It is the warm start of the run's first `Solve` and must never be served
as a cache hit: it is the equilibrium of the case's *profiles*, not of the state
that was then formed from them. `equilibriumAt` compares the key's length first,
so an empty key can never match. Serving it would report a wrong geometry as a
hit, which nothing downstream could tell from a right one.

**The measurement at the end of `setInitialStateFromGeometry` is free, and
stays free only if nothing writes to the state between it and
`assignSigmaFromFlux`.** It takes one `Solve` through `equilibriumAt`, whose key
is the per-cell block of `y` — `[sigma | q | u | aux]`, not lambda. At that
point sigma is still zero, and `assignSigmaFromFlux` reads the same state
before it writes sigma, so it hits the cache. Put a write to u, q or aux between
the two and the run pays for a second equilibrium solve at t0 with nothing to
show for it.

**It is `std::println`, not `logmsg<LOG_LEVEL::INFO>`.** INFO is compiled out of
a Release build (`Logging.hpp` branches on `DEBUG`/`VERBOSE`), so an INFO line
is invisible in every build a user runs. The measurement exists to be read; the
per-pass lines print only on a run that asked for passes, so a run that did not
reads exactly as it did before. The non-contraction warning is `WARNING`, which
is compiled in.

**The no-contraction test is `change >= 0.9 * previousChange`, and the slack is
load bearing.** The measure is relative — `1/(rtol |u| + atol)` — so for a map
that is diverging geometrically the *ratio* of successive increments saturates
at a constant instead of growing, and a bare `>=` is then decided by round-off.
A fixture with a multiplier of 1.5 ran its full budget of 12 passes under `>=`
and stops at 5 under `0.9`. A loop contracting by less than a tenth a pass would
in any case exhaust its budget without reaching tolerance, which is the waste
the check exists to catch.

**`basisNodesOf` is the one authority on the basis nodes.** `evaluationPlanFor`
and `geometryPlanFor` had the same seven lines of arithmetic each, and
`setInitialStateFromGeometry` needs the *same* points bit for bit: a case may
tabulate on what it was announced and a model may refuse what it was not
promised. Three spellings of one formula is `getDoF()`'s defect waiting to
happen; it is now one static function the three call.

**`InitialProjection` is dropped from the plan under
`initialStateReadsGeometry`**, not left beside the new site. The cold path no
longer projects, so leaving it in would announce 30 Gauss points a cell that
nothing visits — and a case that compiles for what it is announced would compile
for a point set it is never handed.

**The output grid is announced, and `WriteOutput` is the gate, not
`WriteGeometry`.** `GeometryPlan`'s `AtOutput` site lists the output points, and
the condition on it is `writeOutput && nOut > 1`. Reaching for `writeGeometry`
there is the obvious mistake and it is wrong:
`AutodiffTransportSystem.cpp`'s diagnostics writers call `fillGeometry` at each
output-grid point whenever a slice is written. The first such call fills the
whole slice's table (`TransportSystem::OutputSlice`) through one call of the
geometry provider, and the rest are served from it. A case's declared outputs
read every slot there too (`outputGeometrySlotsWanted`). `WriteGeometry` governs
the *model's own slots*, not whether anything evaluates geometry there. A model that freezes only
the announced points therefore has to be told about the output grid even on a
`WriteGeometry = false` run, and
`every_geometry_call_is_announced` plus `test_write_geometry_off_does_not_stop_the_case_asking_at_the_output_points`
are what hold that.

**A declared total widens the basis nodes to `AtOutput`.** The second
`AtOutput` site, listing the basis nodes rather than the output grid, under
`numOutputTotals() > 0 && writeOutput`. The basis nodes are an `EverySolve`
site already in most configurations -- without `Superconvergent` they *are* the
physics nodes, and with it a scalar constraint announces them (below) -- but a
case may declare a total with neither, and then this is the only site that
carries them. Announced duplicate or not: a duplicate point in a plan costs
nothing and a missing one is a refusal, and the cadence is the other half of
what the site says. The two are also asked at different states: the output
geometry comes off the *output* equilibrium, which is what `geometryForOutput`
exists for. The cost is one extra `OutputGeometry` call a written slice,
because that cache holds one state and the grid and the nodes displace each
other; both writers take the totals last so it is one per slice rather than one
per writer. `every_total_call_is_announced_to_the_case_and_to_the_model` holds
the positive half and `a_case_with_no_totals_has_no_totals_site` the tight one.

**`scalarStatesAt`'s basis nodes need `nScalars > 0` as well as
`Superconvergent`.** The other half of the same plan, and the one the tight
direction caught: the site that evaluates geometry at the basis nodes is reached
only from `ScalarGPrime` and the two scalar-constraint sites, each behind
`nScalars > 0`. Announced on a case with no scalars, it is `k+1` lines a cell
that a model freezes and is never asked for. `geometryInputAt`, whose name the
first version of the comment carried, evaluates no geometry at all -- it is
`evalOnNodes` with the scalars dropped. The positive half lives in
`ScalarGeometryTests.cpp`, which has the only case with both scalars and
geometry; the negative in `GeometryPlanTests.cpp`.

**A failed `OutputGeometry` ends the run.** `geometryForOutput` does not catch:
the model's exception reaches the caller. PR #136 shipped the opposite --
`NetCDFDoubleFill` into the slice, a warn-once, a failure counter and a
run-summary line -- and all five pieces were removed on 2026-12-27. Two
findings drove it: a fill value a case's own formula consumes becomes *finite*
garbage with nothing marking it, and nothing ever set a `_FillValue` attribute,
so a reader saw `9.96921e36` as an ordinary float. `prepareGeometry` is the
place to refuse, since it announces the output points at setup, before any
solve.

`writeBeforeFailing` is **not** that guard and survives untouched: it stops an
output throw from replacing the solver's own exception on an already-failing
run, and from skipping `closeOutputFiles()`.

`geometryForOutput` still caches per written state and grid, so the last slice
and the restart file -- same `(Y, t)`, same grid -- cost one call;
`EquilibriumTests.cpp`'s `writing_output_leaves_the_solve_as_it_was` expects
`slices`, not `slices + 1`, for that reason.

**The restart test's oracle is the raw netCDF array, not `getSolution()`.**
`yJac` is filled through `DGSoln::copy`, which is the function that carries the
field block — so a comparison rooted in `getSolution()` on both sides agrees at
zero when `psi_ = other.psi_` is deleted, and the case passes while `psi` is not
being copied at all. Measured: green under that deletion with the old oracle,
three failures with the new one. The same trap applies to any future check of a
quantity `copy` moves.

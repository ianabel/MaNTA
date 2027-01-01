# Boundary conditions: coupled and nonlinear boundary rows (design)

> `GEOMETRY-IO-PLAN.md`, which this file cross-references, was deleted once
> every step of it was built: the code and `docs/` carry what survived. Git still
> has it — `git show ba3a306:GEOMETRY-IO-PLAN.md`.

This is the design, not a description of the code. **Steps 0-3 are built and on
`main`**, and step 4 in part; the status table says which, and the code and
`docs/physics_interface.rst` are the authority on what was built. It was written
on 2026-12-11 against `main` at 45cedbe, from reading the code only, so every
claim below that something changes, or does not change, a run was a prediction
when written, and still is for the steps not built.

Ian's request, 2026-12-11:

> draft a big Boundary Conditions Plan that includes the above widening [nonlinear
> BCs, alongside d/dt f(u)] and also extending to arbitrary linear combinations
> of variables (so a u_1 + b u_2 = c is now allowed)

The plan has two companions. `ACCUMULATION-PLAN.md` held the other half of the
widening, positivity by choosing the variable inside the model; it is parked,
and nothing here depends on it. `NEWTON-GUARDRAIL-PLAN.md` holds the
solver-side guardrail. This plan also
amends decision D6 of `GEOMETRY-IO-PLAN.md`; §3, D7 says how.

## Status

| step | what | solver change | state |
|---|---|---|---|
| 0 | things found while reading: the Mixed restart recovery, stale comments, dead declarations | small | merged (`HGlobalMat` kept: a test reads it) |
| 1 | the general boundary end, from data: linear rows coupled across variables | yes | merged |
| 2 | nonlinear rows from a hook, with their Jacobian | yes | merged |
| 3 | the adjoint: the transposed rows, and boundary-parameter gradients at every kind of end | yes | **built and merged** (PR #113): Part A the operator, Part B the gradients |
| 4 | the autodiff layer, Python, `manta.jax`, stubs and docs | yes | Python, stubs and docs built, the adjoint interface documented with them; autodiff layer and `manta.jax` not started |
| 5 | rows that read global scalars (optional) | yes | design |
| 6 | rows that read geometry: replaces `GEOMETRY-IO-PLAN.md` step 7 | yes | **the linear half is built** (P7): a Neumann, Mixed or *linear* general row's datum reads the geometry at its face and has a coupling block in the trace rows at both tiers, with the tier-2 transposition. The **hook** half is not: `BoundaryRowJacobian` has no geometry block and `boundaryFaceState` hands the hook a `State` with no geometry slots. `GEOMETRY-IO-PLAN.md` §10.12 records what it took. The **Python** half of both ends is built (P8a): one `BoundaryValue(index, side, t, geometry)` with a named read-only view, or one pure `boundary_value` on `manta.jax` |

Steps 1 and 2 were the request, step 3 the "both or neither" rule's price for
step 2, and all of 0-3 are on `main`. What is left of step 4 is the autodiff
layer and `manta.jax`: a case written in either still writes a general row's
derivatives by hand. Steps 5 and 6 are extensions, written down so that steps 1
and 2 leave room for them -- and step 6's linear half has since been built,
which is the one place the room was actually used.

---

## 1. The problem

### 1.1 What a boundary can say today

Each variable has one condition at each end, and the condition sees only that
variable (`SystemSpec.hpp:29-87`):

* **Dirichlet**: `u_i = g_i(t)`. It is imposed strongly. The trace row and
  column are the identity in the banded solve (`imposeDirichletTraceRows`,
  `SystemSolver.cpp:3843`). The datum enters the boundary cell's `q` and `u`
  rows through `RF_cellwise` (`assembleBoundaryData`, 2239-2258).
* **Mixed**: `a u_i + b q_i + d sigma_i = c_i(t)`, with constant `a, b, d`.
  Neumann is `b = 1` bit for bit, or `d = 1` under `zeroFlux`
  (`effectiveBoundaryCondition`, `SystemSolver.hpp:2960-2988`). The row is
  assembled from static matrices:

  ```
  n (a lambda_i + b q_h,i + d sigma_h,i - c_i) + tau_i (u_h,i - lambda_i) = 0
  ```

  The `a` term multiplies the trace `lambda`, not `u_h`. It sits on the `H`
  diagonal (`assembleTauBlocks`, 1589-1614). The `b` and `d` terms sit in `Cq`
  and `Csigma`, and `-n c` sits in `L_global`.

The datum is `LowerBoundary(Index i, Time t)`. It sees no state, no scalar and
no geometry. Every coefficient is a number fixed at construction.

### 1.2 What cannot be said

* **A linear combination across variables**, `a u_1 + b u_2 = c`. This
  includes flux combinations such as `Gamma_1 + Gamma_2 = 0` at a wall shared by
  two species.
* **A nonlinear condition in one variable.** A case written in a transformed
  variable needs it. In `w = log n`:
  * a Dirichlet value is linear, `w = log n_b`;
  * a zero gradient is linear, `w_x = 0`;
  * a decay-length condition `n_x + n/L = 0` becomes `w_x + 1/L = 0`, also
    linear;
  * a **nonzero** gradient or flux in `n` is not linear: `e^w w_x = g`, or
    `D(e^w, e^w w_x) e^w w_x = Gamma_b`.
* **A nonlinear condition across variables.** A sheath (Bohm) condition sets
  the particle flux to `n c_s(T)` and the heat flux to `gamma n T c_s(T)`. A
  fixed wall pressure is `n T = p_b`.

Shestakov's problem in `w` needs none of this. Its conditions are `w = log n_b`
and `w_x = 0`. The paper's `n_b = 0` case is not reachable in `w` at all, since
it is `w = -infinity`. It is approached through `n_b -> 0`.

### 1.3 Why a datum that reads the state is not enough

The cheap widening, `LowerBoundary(i, t, faceState)`, does not work. A datum
`c` that depends on `lambda`, `q` or `sigma` moves the row's derivative. The
static `H`, `Cq` and `Csigma` then no longer hold that derivative. Newton
converges slowly at best. At a Dirichlet end the datum *is* `lambda`, so a
datum reading it is circular. D6 rejected the face `State` for exactly these
reasons. This plan removes them by making the row itself the hook, with its
derivative.

---

## 2. Rules carried from the tree

* **Inert when unused, checked by `cmp`.** No current case declares a general
  end. Every `Tests/RegressionTests/*.conf` run must therefore give the same
  `.nc` and `.restart.nc`, byte for byte. Dirichlet and Mixed keep their
  current paths.
* **The adjoint transposes the forward Jacobian, block for block.** A boundary
  row's derivative goes into both the forward Jacobian and the adjoint, or into
  neither.
* **Every physics call is in the evaluation plan.** The boundary hooks are not
  physics sites today (§9 of the code map: `assembleBoundaryData` calls them
  directly). A hook that reads the state is physics. It gets a site.
* **The `RF_cellwise` trap.** `RF_cellwise` and `L_global` hold time-dependent
  boundary data, and only `updateBoundaryConditions(t)` fills them. A general
  end writes neither. Its row depends on the state, so it is assembled where the
  state is: in the residual and in the Jacobian build.
* **A reused solver matches a fresh one, bit for bit.** Anything a general end
  caches (its face values, its row derivatives) is reset in `initialize()`'s
  unconditional part.
* **Only `PhysicsCases/` is physics.** A sheath condition is a case's hook, not
  a built-in boundary kind.

---

## 3. Decisions

### D1. One general end, beside the existing kinds

A new end is **general** if any variable declares one of two new kinds there:

* **`TraceRow`**: row `r` is a constraint on the traces alone,
  `Psi_r(lambda, t) = 0`. It is imposed strongly and has no `tau`. A
  `Psi_r = lambda_r - g_r(t)` is a Dirichlet condition imposed without the
  elimination.
* **`FluxRow`**: row `r` is
  `n Phi_r(lambda, q_h|f, sigma_hat_h|f, aux_h|f, t) + tau_r (u_h,r - lambda_r) = 0`.
  For `Phi_r = a lambda_r + b q_r + d sigma_r - c_r` this is today's Mixed row.

Row `r` belongs to variable `r`. The `tau` in a flux row is that variable's
`tau`, so a flux row reduces to the current Mixed row exactly.

> **This is the `e_r` pairing, and it is what is built. §8 Q1 is now resolved
> in favour of projection instead, so this paragraph describes code that is to
> change.** The change is here in D1, not in step 3: the residual's flux row,
> `addBoundaryRowJacobian`, and the `tau` columns of `H` all carry the paired
> term today. Two things make it cheaper than it looks. A *diagonal* row has
> `l = e_r`, so projection reduces to pairing and
> `a_diagonal_flux_row_is_mixed` and the Mixed-versus-FluxRow equivalence are
> unaffected; only a *coupled* flux row changes. And the adjoint follows for
> free, because Part A made `addBoundaryRowJacobian` the one place the row
> derivatives are written. What still needs settling before it is written is
> the projector itself: Q1's energy argument projects onto the complement of
> the subspace the trace rows fix, which is built from the trace rows, not
> read off a single flux row's `b` or `d`. A general end may
mix both kinds. It may also keep Dirichlet or Mixed variables beside its rows.
A row that reads a Dirichlet variable's trace sees the datum, and its
derivative in that column multiplies a zero correction (the column's row is the
identity, with zero right-hand side).

At a general end, `lambda` stays an unknown for every non-Dirichlet variable.
The cell rows keep their `C^T lambda` and `E lambda` coupling, exactly as at a
Mixed end. Only the trace rows change.

**Rejected:**

* *Rewriting Dirichlet and Mixed onto the general path.* The arithmetic order
  changes, so `cmp` fails for every regression case with a Neumann end. A test
  pins the equivalence to round-off instead (step 1).
* *Inferring the kind from the coefficients* (`b = d = 0` meaning a trace row).
  Today that combination is refused as a weakly imposed Dirichlet
  (`SystemSpec.hpp:340-364`). Giving it a new meaning silently is worse than
  declaring the kind.
* *A general pairing of `tau` with rows*, `l_r^T tau (u_h - lambda)` for an
  arbitrary vector `l_r`. It is more general than any example needs. §8 Q1 is
  now resolved in favour of projecting `tau` with the flux row's own left
  vector rather than pairing it with `e_r`, so `l_r` is that vector and not
  free; the `e_r` pairing is not being taken.

### D2. Two forms of a row: data or hook

* **Data, linear:** the case gives coefficient vectors over the variables. A
  trace row is `sum_j a_j lambda_j = c_r(t)`. A flux row is
  `sum_j (a_j lambda_j + b_j q_j + d_j sigma_j) = c_r(t)`. The datum `c_r` comes
  from `LowerBoundary(r, t)` / `UpperBoundary(r, t)` and its `_dt` twin, as
  today. `a u_1 + b u_2 = c` is a linear trace row, and needs no new hook.
  The `d` coefficients multiply the **stored** `sigma`, as Mixed's `d` does, so
  a diagonal linear flux row is Mixed.
* **Hook, nonlinear:** the case writes `BoundaryRows` and its derivative (§4).

The solver implements the data form as the default `BoundaryRows`, so there is
a single general path. A per-residual call at two faces is negligible.

**Rejected:** *the data form on the static matrices.* `Csigma`, `Cq` and `H`
could hold the off-diagonal blocks. The residual, however, reads only their
diagonal per-variable blocks (`SystemSolver.cpp:4131-4136`). Off-diagonal
entries would land in the Jacobian and not in the residual. That is the
"slow Newton, never a wrong answer" failure, except that here it is a wrong
answer.

### D3. The row reads the trace, not `u_h`

A row sees `lambda` at the face, and the cell polynomials' face values of `q`,
`sigma` and `aux`. It does not see `u_h|f`. This is what Mixed does (the `a`
term is on `lambda`, following the HDG Robin construction in
`refs/HDG-Helmholtz-Robin.pdf`). It keeps `u_h` in the `tau` term only. A
second face value of `u` would invite a different scheme.

The hook receives a `State` with `u` holding the trace. Like every `State`, it
carries the stored flux in `sigma()` and the physical one in `sigmaHat()`, so a
row may be written in either. The `sigma` block of `dBoundaryRows` is by the
stored flux, as a hand-written `dSources_dsigma` is; the autodiff and
`manta.jax` layers negate it when they differentiate in `sigmaHat`, as they do
for `Source`. The data form's `d` multiplies the stored flux, as Mixed's does.
(As built: this replaces the first draft, which handed the hook only the
physical flux and negated the block inside the solver.)

### D4. Where a general row is assembled

The steps below follow the paths of the code map.

* **Static matrices.** At a general end, every non-Dirichlet variable's `Csigma`,
  `Cq` and the `a` part of `H` are zero in the boundary face's row. `L_global`
  holds nothing there. The `-tau` on `H` and `tau phi` in `G` stay. In
  `initialiseMatrices` and `assembleTauBlocks` this is one more predicate,
  `isLowerBoundaryGeneral(var)`, beside `isLowerBoundaryDirichlet(var)`.
* **Residual.** `assembleTransportResidual` adds `n Phi_r` (flux rows) at the
  two boundary faces of a general end. For trace rows it **replaces** the row
  with `Psi_r`, removing the `tau` terms that the static product put there. The
  face values come from the boundary cell's coefficients and the basis values
  at `x_L` or `x_R`, which `initialiseMatrices` already evaluates.
* **Jacobian.** `updateMatricesForJacSolve` asks for the derivative of each
  row. It writes the derivative into the boundary cell's `CG_cellwise` row for
  that face (σ, q and aux column blocks of every variable) and into the face
  block of `H_jac_cellwise`. Both are dense per cell already, so the coupling
  across variables needs no new structure. `K_cell = H - CG MX^-1 CE` and its
  scatter into the banded `K` are unchanged. The face block is `nVars` wide,
  and trace-major ordering puts it inside the existing band.
* **Trace rows in `K`.** A trace row has no `CG` entries, so its row in `K` is
  `dPsi/dlambda`. `imposeDirichletTraceRows` does not touch it.
* **The `u_h` dependence of a trace row.** There is none. A flux row's `u_h`
  dependence is `tau` alone. It is already in `G`.
* **`tau`.** `faceStates`, `faceJumps` and `applyFluxBoundaryKappa` treat a
  general end as non-Dirichlet. They read `lambda`. `faceTauJacobian` already
  drops `dtau` at non-Dirichlet boundary faces. Under a trace row the `tau`
  still matters, through the cell rows.
* **`ApplyDirichletBCs`.** It does nothing at a general variable. The trace is
  solved for.

**The rank of the finite-differenced Jacobian.** `residual` writes a general
end's trace rows. A finite-differenced Jacobian is therefore full rank at that
end. It stays rank-deficient by one per Dirichlet variable, as the tests expect.

### D5. Validation: a face must determine its traces

At each general end, form the face matrix `M` (`nVars x nVars`):

* a trace row contributes `dPsi_r/dlambda`;
* a flux row contributes `e_r^T`;
* a Dirichlet or Mixed variable contributes `e_r^T`.

`M` is the trace system in the limit `tau -> infinity`. **It must be
nonsingular.** Rows that leave a combination of traces undetermined are
refused, and the refusal names the end and the rows. For data rows this is
checked in `SystemSpec::validate()`. For hook rows it is checked in
`initialize()` at the initial state.

Example: row 1 a trace row `lambda_1 + lambda_2 = c`, row 2 a flux row. Then
`M = [[1, 1], [0, 1]]`, which is accepted. Row 1 the trace row `lambda_2 = c`
with row 2 a flux row gives `[[0, 1], [0, 1]]`, which is refused: nothing pins
`lambda_1`.

**Dissipativity is warned about, not refused.** `docs/physics_interface.rst`
states the sign rule for one variable: `a` and `b` of opposite signs at the
lower end, the same sign at the upper one. For linear data rows with
`B = [b_rj]` invertible, the rule generalises to the symmetric part of
`-B^-1 A` being positive semi-definite at the lower end and negative
semi-definite at the upper one. Strictly, this holds for a diffusion operator
whose `D` is the identity. With a general `D` the condition involves `D` (§8,
Q3). `validate()` logs a warning when it fails. No current check exists, so a
refusal would be a new policy.

### D6. Time derivatives and the consistent initial condition

`explicitTimeDerivative` evaluates `dF/dt` at fixed state. At a general end:

* a data row contributes `-n dc_r/dt` (flux rows) or `-dc_r/dt` (trace rows),
  from the existing `_dt` hooks;
* a hook row contributes `dBoundaryRows_dt`.

`consistentAlgebraicDerivatives` then needs nothing new. The forward-difference
check (`Solver.cpp:957-1003`) catches a missing hook, and its warning gains
`dBoundaryRows_dt` in its list of hooks to suspect.

### D7. What this does to `GEOMETRY-IO-PLAN.md`

D6 there is right for Dirichlet data: a datum at a Dirichlet face reading `u`
is circular, and the geometry-dependent datum enters `RF_cellwise`. It will be
wrong in two of its stated reasons once step 2 is built:

* "The trace machinery carries only `a u + b q + d sigma = c` with constant
  coefficients." After step 2 it carries any row with its derivative.
* "A Neumann or Mixed datum would need a trace-row block." After step 2, a flux
  row reading geometry gives `dPhi/dg` in the trace row. That is geometry
  plan step 7's block. It becomes the geometry column of a general row.

  *Built in P7, and the second sentence is where it landed: one block serves
  Neumann, Mixed and a linear general row alike, because all four take their
  datum from the same `boundaryDatum`. A hook row is still outside it, for want
  of geometry in the `State` it is handed rather than for want of the block.*

So geometry plan step 7 is replaced by step 6 here. Geometry plan step 6
(Dirichlet with geometry, every tier forward) and step 8 (its transposition)
are unchanged, and built. D6's text there should say this. The "a
`State` at the face" rejection is then replaced by a pointer here.

---

## 4. The API

### 4.1 C++

```cpp
// SystemSpec.hpp
enum class BoundaryKind { Dirichlet, Neumann, Mixed, TraceRow, FluxRow };

struct BoundaryCondition {
    BoundaryKind kind;
    double a = 0, b = 0, d = 0;                 // Mixed
    std::vector<double> rowA, rowB, rowD;       // linear rows; empty = the hook
    static BoundaryCondition mixed(double a, double b, double d);
    static BoundaryCondition traceRow(std::vector<double> a);
    static BoundaryCondition fluxRow(std::vector<double> a, std::vector<double> b,
                                     std::vector<double> d);
    static BoundaryCondition traceRow();        // the hook supplies it
    static BoundaryCondition fluxRow();         // the hook supplies it
};
```

`validate()` checks that each vector is empty or `nVars` long. It refuses a
linear flux row whose `b` and `d` are all zero (it is a trace row). It refuses
a linear trace row whose `a` is all zero. It checks `M` (D5) for linear ends,
and it warns on dissipativity.

```cpp
// TransportSystem.hpp. One call per end returns every row at that end.
// Entries for variables whose row is not a hook row are ignored.
enum class BoundarySide { Lower, Upper };

struct BoundaryRowJacobian {      // each nVars rows; arrives zeroed
    Matrix lambda;                // nVars x nVars
    Matrix q;                     // nVars x nVars
    Matrix sigma;                 // nVars x nVars, in the physical flux
    Matrix aux;                   // nVars x nAux
    Matrix scalars;               // nVars x nScalars; step 5, otherwise refused if nonzero
};

virtual void BoundaryRows(BoundarySide side, State const &face, Time t, VectorRef out) const;
virtual void dBoundaryRows(BoundarySide side, State const &face, Time t,
                           BoundaryRowJacobian &out) const;
virtual void dBoundaryRows_dt(BoundarySide side, State const &face, Time t, VectorRef out) const;

bool isLowerBoundaryGeneral(Index i) const;   // and Upper
```

For linear data rows, the defaults implement the rows and their constant
derivatives. A hook row with no override throws a descriptive error at
`initialize()`, as `boundaryFallback` does today. The pair of whole-end calls
matches the batched whole-vector style of `manta.jax`. It crosses the Python
boundary once per end.

`AdjointProblem` gains `dBoundaryRows_dp(side, face, t, Matrix &out)`
(`nVars x np`) in step 3.

### 4.2 pybind (`manta`)

* `BoundaryKind.TraceRow` and `BoundaryKind.FluxRow`.
* `manta.TraceRow(a=None)` and `manta.FluxRow(a=None, b=None, d=None)`. These
  are functions, like `manta.Mixed`.
* The three hooks on the trampoline. `face` is a `manta.State`.
* `lowerBoundaryKind`, `isLowerBoundaryMixed`, `lowerBoundaryCondition`,
  `isLowerBoundaryGeneral` and their upper twins are bound. Today none of the
  first three is.
* Stubs regenerated (`stubs-update`), and `__init__.py` re-exports.

### 4.3 `manta.jax`

`boundary_rows(side, face, t) -> Array[nVars]` on the transport-system base
classes. The derivative is `jax.jacfwd` over `lambda`, `q`, `sigma` and `aux`,
returning the four blocks. `dBoundaryRows_dt` comes from `jax.jvp` in `t`. No
hand-written derivative is accepted from a JAX case, which follows the
no-finite-difference rule.

### 4.4 The autodiff layer

`AutodiffTransportSystem` gains a templated `BoundaryRowsT` on dual numbers, the
same pattern as its flux and source. It derives `dBoundaryRows` and
`dBoundaryRows_dt` from it.

### 4.5 Configuration

No new `[configuration]` key. Boundary kinds belong to the case. The case
sections read today (`AutodiffTransportSystem`'s `isLowerDirichlet` and the
like) stay as they are. A config-driven way to declare Mixed or linear rows is
a separate change, and it is not needed by any current case.

---

## 5. Implementation order and tests

### Step 0. Found while reading (optional, independent)

* **Mixed restart recovery uses `u_h(x)`, but the row uses `lambda`.**
  `TransportSystem::setRestartValues`' `recover` lambda
  (`TransportSystem.hpp:236-249`) returns `a u(x) + b q(x) + d sigma(x)` from
  the cell polynomial. The assembled row has `a lambda`. The recovered `c` is
  off by `a (u_h - lambda)`, which is small at convergence but not zero. The fix
  reads `lambda` at the face. No regression case uses Mixed, so `cmp` holds.
  The existing test, `a_restart_recovers_c_from_the_mixed_row`, cannot see the
  defect: it sets `lambda` with `EvaluateLambda()`, so `lambda = u_h(x_L)`. A
  new test sets a boundary `lambda` different from `u_h(x_L)`. It must recover
  `a lambda + b q + d sigma` to round-off, and it should fail before the fix.
* `SteadyState.cpp:33-40` says the Dirichlet data enter "the sigma and q rows".
  They enter the `q` and `u` rows.
* `SystemSolver.hpp:2789-2808` declares `timeDifferenceStep` and
  `differenceResidualInTime`. Neither has a definition or a caller.
* `HGlobalMat` / `H_global` are assembled and factorised, and nothing reads
  them (`SystemSolver.cpp:1501-1508`).
* The `MixedBoundaryTests.cpp` header cites `SystemSolver.cpp:1027` for
  `K_cell`. It is at 3918 now; cite the function instead.

### Step 1. The general end, from linear data

D1, D2's data form, D4, D5 and D6. Restart: a general end recovers no datum,
since it holds no table. A linear data row recovers `c_r` by evaluating the row
at the restart state with `lambda`, which is consistent with step 0.

Tests (`Tests/UnitTests/GeneralBoundaryTests.cpp`, new):

* `a_diagonal_flux_row_is_mixed`: each Mixed fixture of `MixedBoundaryTests.cpp`
  declared as a diagonal `fluxRow`. The solution agrees to round-off. It is not
  bit for bit, since the arithmetic differs.
* `a_unit_trace_row_is_dirichlet`: `traceRow(e_i)` against Dirichlet, to
  round-off. The traces are solved for rather than eliminated.
* `a_coupled_trace_row_reaches_its_closed_form`: two decoupled diffusion
  equations, with `lambda_1 + 2 lambda_2 = c` at the lower end, a flux row for
  variable 2, and Dirichlet ends at the top. Compare with the closed form.
* `a_coupled_flux_row_reaches_its_closed_form`: `Gamma_1 + Gamma_2 = 0` at one
  end, plus one trace row.
* `a_general_end_keeps_the_order_of_accuracy`: both fixtures, with the order
  measured as `MMSConvergenceTests.cpp` does.
* `a_general_row_appears_in_the_finite_differenced_jacobian`: the Jacobian is
  full rank at the general end, and `J dy = g` holds in `SolveJacTests.cpp`'s
  sense.
* `the_dense_solve_agrees_with_a_general_end`: `solve_hdg_jac` against a dense
  solve.
* `a_face_that_leaves_a_trace_undetermined_is_refused`: the `[[0,1],[0,1]]`
  case of D5.
* `an_anti_dissipative_row_is_warned_about`.
* `a_general_end_starts_from_consistent_algebraic_derivatives`: time-dependent
  `c_r`, following `ExplicitTimeDerivativeTests.cpp`.
* `a_reused_solver_with_a_general_end_matches_a_fresh_one`: zero tolerance.
* Byte identity: `cmp` over every regression configuration (§7).

### Step 2. Nonlinear rows from a hook

The hook (§4.1). The evaluation plan gains `EvaluationKind::BoundaryRows` at the
point set `{x_L, x_R}`. Its cadence is each residual (rows) and each Jacobian
build (derivatives). The validation of `M` moves to `initialize()` for hook
rows.

Tests:

* `a_log_variable_neumann_row_reaches_its_closed_form`: `w = log n` with
  `e^w w_x = g` at one end. Compare with the closed form in `n`.
* `a_two_variable_sheath_row_converges`: a toy Bohm row,
  `Gamma = n sqrt(T)` and `Q = gamma n T sqrt(T)`. Check the residual at
  convergence and the Newton iteration count against the step-1 linear analogue.
* `the_row_jacobian_matches_a_finite_difference`: the hook's derivative against
  a finite difference of the residual (a test, not the solver: the
  no-finite-difference rule is about solvers).
* `zeroing_the_row_jacobian_slows_newton_but_keeps_the_answer`: the negative
  control. The answer is unchanged, and the iteration count rises.
* `a_hook_row_with_no_override_says_so`.
* `a_missing_dboundaryrows_dt_is_warned_about`: this also covers the
  forward-difference warning, which has no test today.

### Step 3. The adjoint

* **Part A. Built.** `assembleAdjointOperator` carries the rows and the
  `logic_error` that refused a general end is gone. Not as this plan first said,
  which was to transpose the Jacobian's copies: `applyBoundaryRowJacobian` runs
  only from `updateMatricesForJacSolve`, and *neither adjoint entry point calls
  it* -- both build from a fresh `adjointDerivativesAt(y, dydt, jt)`. The copies
  can therefore hold the derivatives of whatever state the last Newton step saw,
  which for a hook row whose derivative depends on the state is a silently wrong
  gradient beside a correct `G`. The rows are recomputed at `yJac, jt` instead,
  through `addBoundaryRowJacobian`, which `applyBoundaryRowJacobian` and the
  adjoint both call with the blocks they want written. `factoriseAdjointTrace`
  reads `adjoint_H_cellwise`, filled only where an end is general, and
  `H_cellwise` as before otherwise. Verified by two tests at ~2e-10 against a
  1e-7 threshold, and by `cmp`: 34 byte-identical regression outputs against the
  parent commit, with a control proving the comparison can fail.
* **Part B. Built.** Boundary-parameter gradients, and both of
  `accumulateAdjointGradients`' refusals are gone -- so a Neumann or Mixed
  datum is differentiable too, which this tree could not do at all before,
  general ends aside. Not by giving `F_p` `lambda` rows, as this plan said: it
  contracts with `adjoint_squ[i]`, one cell's `[sigma | q | u | aux]` block, so
  a datum reaching the residual through a trace row has nowhere to sit in it.
  The term pairs with `z_lambda` instead, beside the scalar and field shares
  that already work that way. `SystemSolver::boundaryRowDp` holds the sign for
  every kind, each derived from where its datum enters: `+1` below and `-1`
  above for Neumann and Mixed, through `L_global`; `-1` for a trace row, which
  is assigned; `-n` for a flux row, which is added scaled. A data row's
  parameter is its `c_r`, so the solver supplies `d(row)/dp = -1` and the kind
  supplies the rest; a hook row's comes from
  `AdjointProblem::dBoundaryRows_dp(side, face, t, out)`, whose arguments match
  the `BoundaryRows` hooks so a nonlinear row can read the face state. Two
  narrower refusals remain: a spatial parameter cannot also be a boundary
  datum, and a hook row without the override says so.
* Tests, built: five gradient cases against a central difference of `G`, two of
  them also against a second route, because a finite difference agrees happily
  with a consistently wrong sign -- `TraceRow([1])` against the closed-form
  Dirichlet `dG/dg_L`, and `FluxRow(b=[1])` against `Mixed(b=1)`, one condition
  reached two ways. A hook row nonlinear on purpose, `lambda_0^2 - c`, since a
  linear one passes even with the derivative taken at the wrong state.
  `test_mixed_boundary.py`'s `..._is_refused` became `..._is_accepted`.
* The negative control, built, and it took two attempts to measure the right
  thing. Zeroing the transposed rows empties a trace row outright and
  `factoriseAdjointTrace` reports a singular matrix -- a loud failure, but an
  artifact of zeroing being a harsher edit than the omission it stands for.
  The operator the adjoint actually had before Part A is the *static* trace
  blocks (`Csigma`, `Cq`, `G`, `H_cellwise`), which carry the rows' `tau`
  terms but not their derivatives. Restoring those does not throw: it solves,
  and returns a `z` whose residual is ~1e15, beside a forward Jacobian and
  residual that are bit for bit unchanged. So the caller gets a meaningless
  gradient, an exact `G`, and nothing raised -- which is what this plan
  expected, and what the test now asserts. The fixture carries a trace row and
  a flux row, so the add-rather-than-replace case is covered with it.

### Step 4. The layers above

§4.2 to §4.4, the stubs, and the docs:

* `docs/physics_interface.rst`: the boundary section, the two new kinds, the
  physical-versus-stored `sigma` difference, D5's rule, and the sign rule
  generalised.
* `docs/formulation.rst`, "The residual and the boundaries": the general row.
* `docs/dev/physics-cases.md`: `effectiveBoundaryCondition` and the general
  predicate.
* `docs/adjoints.rst`: boundary sensitivities at every kind of end.

Tests: `python/Tests/test_general_boundary.py` repeats the step-1 and step-2
closed forms from Python and from `manta.jax`. `test_package_api.py` covers the
new names, and `stubs-check` stays green.

### Step 5. Rows that read global scalars (optional)

A wall value set by a controller, or a sheath row reading a global potential.
`BoundaryRowJacobian::scalars` becomes live:

* `v` (`dF/dmu`) gains `lambda`-row entries at the general end.
  `applyScalarCoupling` fills only `u` rows today ("nothing else is allowed to
  depend on scalars", `SystemSolver.cpp:2760-2769`). `solveTransportJac`
  already passes each `v[i]` through `solveHDGJac`, which accepts a right-hand
  side in the trace rows. The bordered solve is therefore unchanged in shape.
* The evaluation plan's `BoundaryRows` site states that it reads scalars.
* The adjoint transposes the same entries into its bordered solve.
* Tests: a controller that holds `u(x_L)` at a target through a trace row; the
  bordered solve against a dense one; and the gradient against a finite
  difference.

### Step 6. Rows that read geometry

This step replaces `GEOMETRY-IO-PLAN.md` step 7 (D7). The row reads the
geometry at its face, from the same `gLower` / `gUpper` that geometry plan
step 6 added. `BoundaryRowJacobian` gains a geometry block. At tier 2 that
block enters `A1`'s trace rows, which is the new structure that step 7 named.
That plan's step 6 is on `main`, so nothing holds this up.

> **The linear half is built (P7); the hook half is not.** The new structure
> step 7 named is `A1_trace` and `ReducedBlocks::boundaryTraceAg`, and it is
> there, with its tier-2 transposition. What it carries is every datum that
> reaches a row through `LowerBoundary` / `UpperBoundary` -- so Neumann, Mixed
> and a **linear** `TraceRow` or `FluxRow`, since `boundaryRows` takes a linear
> row's `c_r` from the same `boundaryDatum`. The signs are `boundaryRowDp`'s.
>
> `BoundaryRowJacobian` still has no geometry block, and does not need one yet:
> `boundaryFaceState` builds the hook's `State` with `ngeom = 0`, so a hook row
> cannot read the geometry at all. Giving it one is this step's remainder, and
> it is a whole surface -- the `State`, the trampolines, the stubs and
> `manta.jax` -- rather than a block. `GEOMETRY-IO-PLAN.md` §10.12 has the
> accounting, including the two predictions that did not hold.

---

## 6. What it costs

* **Per residual at a general end:** one `BoundaryRows` call per end, plus the
  face values of `q`, `sigma` and `aux` from one cell (`nVars (k+1)` products
  each). This is negligible beside the cell loop.
* **Per Jacobian build:** one `dBoundaryRows` call per end, and a write into
  two dense blocks that already exist. `K`'s structure and bandwidth are
  unchanged.
* **Nothing for an end that is not general.** The new branches are predicates
  in code that runs once per build.

---

## 7. Byte identity: how "inert when unused" is checked

As in the geometry plan:

1. Build `main` and the branch with the same compiler and flags.
2. Run both binaries over every `Tests/RegressionTests/*.conf`.
3. `cmp` the `.nc` and `.restart.nc` files.

No case in the tree declares `TraceRow` or `FluxRow`, so every file must match.
`mirror-physics` declares Dirichlet and Neumann ends only, so its runs should
match as well. Step 0's Mixed-recovery fix changes only a Mixed restart, which
no regression configuration exercises.

---

## 8. Open questions for Ian

1. **How `tau` attaches to a flux row.** *Resolved: projection.* The
   stabilisation is projected with the same left vector as the flux, so that
   where the trace rows fix a subspace `P lambda = g`, the flux rows and the
   `tau` term both act on its complement. This is the energy argument's answer,
   and it avoids the accuracy and stability loss the `e_r` pairing risks when a
   flux row's paired variable is nearly fixed by a trace row. The `e_r` pairing
   was the simpler first version, and is what the code still does: the
   projection is not built (`TODO`).
2. **The flux a hook sees.** Resolved as built (D3): the face `State` carries
   both, and the derivative block is by the stored flux, matching
   `dSources_dsigma`.
3. **Dissipativity.** Warn, as proposed, or refuse? And for which operator: the
   identity-`D` rule of D5, or one that reads `dsigma_hat/dq` at the initial
   state?
4. **Retiring the static Mixed path.** Once `a_diagonal_flux_row_is_mixed`
   holds, Mixed could move onto the general path. `cmp` would change for every
   Neumann case. The recommendation is to keep both paths.
5. **Step 5's priority.** Does the mirror case, or a sheath model, want a
   boundary row that reads a global scalar soon? If not, step 5 waits.
6. **Step 0.** Fix the Mixed restart recovery now, on its own branch, or with
   step 1?

# A nonlinear accumulation term, and positivity by choice of variable — design

**Parked, 2026-12-12.** Step 0 was measured (§3.4) and did not support
building the hook: Shestakov's problem in the density reaches every wall value
in a steady solve, and the log variable reaches less far than the density in a
time march. Ian's decision: the hook is not built, and the paper does not
mention the log variable. The step-0 cases and `log_benchmark.py` are on the
unmerged branch `feat/accumulation-hook` (ef22fd4), not on `main`. The coupled
and nonlinear boundary rows (`BOUNDARY-CONDITIONS-PLAN.md`) do not depend on
this plan.

A plan, not a description of the code: nothing in steps 1-3 is built. Written
2026-12-11 against `main` at 45cedbe, from reading the code only; §3.4 records
the step-0 runs. Every other claim that something changes or does not change a
run is a prediction that its step's tests would have to confirm.

Ian's direction, 2026-12-11: positivity of a profile is a choice of variable
inside the model, not a change to the scheme. A case that evolves `w = log n`
writes its flux as `sigma_hat(e^w, e^w w_x)`, and the solver needs only two
widenings of its interface:

* **an accumulation term `d/dt f(u)` in place of `a(x) d/dt u`** — this plan;
* **nonlinear boundary rows** — `BOUNDARY-CONDITIONS-PLAN.md`.

This plan includes the Shestakov work that tests the idea, since that problem
is the paper's example of what the current formulation cannot do.

## Status

| step | what | solver change | state |
|---|---|---|---|
| 0a | steady Shestakov in `w = log n`, as a case | none | measured: premise not confirmed |
| 0b | transient Shestakov in `w`, through the du/dt source with `aFn = 1` | none | measured: premise not confirmed |
| 1 | the accumulation hook: spec flag, residual, Jacobian, initial condition | yes | not built |
| 2 | the hook in the autodiff, Python and `manta.jax` layers | yes | not built |
| 3 | Shestakov moved onto the hook; the paper's Shestakov section and outlook | none | not built |

Steps 0a and 0b decide whether steps 1-3 are worth building. They were run on
2026-12-11 (§3.4), and they do not support building them for Shestakov's
problem: from a physically scaled start the density form reaches every wall
value down to `n_b = 0` in a steady solve, and in a time march the log form
reaches less far than the density form does.

---

## 1. The problem

### 1.1 What the formulation cannot do

The equation is `a_i(x) d_t u_i - d_x sigma_hat_i = S_i`. A density or a
temperature must stay positive, and the only mechanism today is a declared
bound (`Bounds.cpp`): the solver refuses to evaluate or accept a state that
breaches it. That keeps the model out of the region where it is undefined. It
does not change the discrete answer, and it does not regularise a Jacobian
that diverges as the bound is approached.

Shestakov's problem shows both limits
(`python-examples/shestakov-nonlinear/shestakov_nonlinear.py`). The flux
`sigma_hat = D0 q^3/u^2` is finite in the exact solution at a zero wall value,
but `d sigma_hat/du = -2 D0 q^3/u^3` diverges. Measured (paper §6.4, the
example's docstring and `ANALYSIS.md`):

* `n_b >= 1e-2` works at every resolution of the paper's table, `1e-3` at four
  of five, and `n_b = 0` at one;
* all of it needs `SuppressAlgebraicError = true`, because `sigma` grows without
  bound in a perturbed state and IDA's error test then fails at any step size.

### 1.2 The reformulation

Evolve `w = log n`. Then `n = e^w`, `n_x = e^w w_x`, and Shestakov's equation
becomes

```
d_t e^w - d_x[ D0 e^w w_x^3 ] = S
```

In `w` the flux and both its derivatives stay bounded at the wall:

* `sigma_hat = D0 e^w w_x^3 = D0 q^3/n^2`, the same physical flux;
* `d sigma_hat/d w_x = 3 D0 e^w w_x^2 = 3 D0 q^2/n`, which goes like `(L - x)` at
  the wall, where `n ~ (L - x)^3` and `q ~ (L - x)^2`;
* `d sigma_hat/d w = sigma_hat`, which is bounded.

`n = e^{w_h}` is positive at every node by construction, and everywhere if
reported as `exp(w_h)`. `n_b = 0` itself cannot be imposed (`w = -inf`), but
`n_b = 1e-8` becomes a Dirichlet value of `w = -18.4`.

Two costs are known in advance:

* **`log n` is singular where `n -> 0`.** Near the wall `w ~ 3 log(L - x + c)`,
  which no polynomial on a wide cell resolves. The wall cell needs the graded
  mesh. The modal-decay sensor (`SmoothnessSensor.hpp`) should flag that end
  unaided, which step 0a tests.
* **Exact polynomial solutions are lost.** A case whose `n` is a polynomial no
  longer has a polynomial `w`. That is why the choice is per case and per
  variable, and why nothing in the solver applies it by default.

### 1.3 What the reformulation needs from the solver

* **Steady:** nothing. At `d_t = 0` the equation in `w` is an ordinary steady
  transport equation with a flux the case writes itself.
* **Transient:** the time term `d_t e^w = e^w d_t w`. The solver offers
  `a(x) d_t u` with `a` independent of the state, so this is the widening.
* **Boundary rows:** Dirichlet `n = n_b` is Dirichlet `w = log n_b`; zero flux
  is unchanged, because `sigma` is still the physical flux; zero gradient is
  `w_x = 0`. Shestakov needs nothing more. A nonzero gradient condition on `n`
  is nonlinear in `w`; see `BOUNDARY-CONDITIONS-PLAN.md`.

---

## 2. What the tree has now

* **`aFn(i, x)`** (`TransportSystem.hpp:349`), default 1. It is integrated by a
  30-point Gauss rule into `XMats[i]`, once per solver, in `initialiseMatrices`
  (`SystemSolver.cpp:1462-1474`), and listed in the evaluation plan as
  `EvaluationKind::MassMatrix` (`OncePerSolver`).
* **The residual's time term** is `+ XMats[i] * dYdt.u` in the `u` row
  (`assembleTransportResidual`, `SystemSolver.cpp` about line 4190).
* **The Jacobian's** is `+= alphaValue * XMats[i]` on the `u`-`u` block of `MX`
  (`SystemSolver.cpp:2510`).
* **The initial `du/dt`** is solved per variable per cell by inverting the
  diagonal block of `XMats` (`setInitialConditions`, `SystemSolver.cpp:1182`).
  `IDACalcIC` then corrects it on a cold time-marching run.
* **A source may read `du/dt`** (`FieldSpec::sourceReadsTimeDerivatives`,
  `dSources_dudot`). It enters the Jacobian as `- alpha * Sudot` beside `X`, and
  `checkEffectiveMassMatrix` (`SystemSolver.cpp:2660-2720`, called from
  `Solver.cpp:287`) refuses a run whose `X - Sudot` is singular at the initial
  state. `docs/dev/solver.md` lists the four consequences.
* **Pseudo-transient continuation** passes `ptcDYdt = id * (u - uPrev)/dt` as
  `dYdt` (`SteadyState.cpp:709-714`), so the time term is the damping operator.
* **The adjoint** is built at `alpha = 0` (`assembleAdjointOperator`), where
  `X` does not appear.

---

## 3. Step 0: Shestakov in `w`, with no solver change

Both cases go beside the existing one in `python-examples/shestakov-nonlinear/`,
as a second class in `shestakov_nonlinear.py` (`ShestakovLog`), so they share
`ExactSolution` and the counters. A C++ twin is not needed for the
measurements; it can follow if the result goes into the paper's benchmarks.

### 3.1 Step 0a: steady

The case:

* one variable `w`, lower boundary zero flux (`mixed(0, 0, 1)`), upper
  Dirichlet with `UpperBoundary = log(n_b)`;
* `SigmaFn = D0 exp(w) q^3` with `q = w_x`, and its two derivatives,
  `dSigmaFn_dq = 3 D0 exp(w) q^2` and `dSigmaFn_du = SigmaFn`;
* the source unchanged;
* an initial condition that is the log of a physically scaled one. The current
  case's start is 1080x too large in `sigma_hat` near the wall (`run.conf`'s
  comment), and its log would carry the same defect.

Solved by `SteadyStateSolver = "Newton"` and `"PseudoTransient"`. The
continuation's damping is then a mass term in `w`, which is a damping relative
to `n`; whether the SER schedule behaves is part of what is measured.

Measurements, against the current case at the paper's five resolutions
(10 and 20 cells, `k = 1-3`):

1. the smallest `n_b` reached, over `1e-1` down to `1e-12`, with
   `SuppressAlgebraicError` off;
2. the error in `n = exp(w_h)` against the closed form, uniform and on the mesh
   the adaptive sequence picks; whether the sensor flags the wall as `n_b`
   falls (today it flags the axis);
3. visits per point, against the paper's Table `tab:steady` row;
4. Newton's observed order near convergence. In `n` it is linear at 2/3 per
   iteration on the axis's triple root of `q^3`; `D0 e^w w_x^3` keeps that
   root, so the prediction is the same rate. A small `b` beside `d` in the
   axis row (paper §6.4) is the remedy to try if so.

Prediction: the wall limit moves by orders of magnitude, and the axis limits
stay where they are.

### 3.2 Step 0b: transient, through the du/dt source

With `aFn = 1` the case writes

```
S_case = S + (1 - V'(x) e^w) d_t w,      dSources_dudot = 1 - V'(x) e^w
```

and declares `sourceReadsTimeDerivatives`. The effective mass coefficient is
`1 - dS/d(udot) = V' e^w > 0`, so `checkEffectiveMassMatrix` passes.
`dSources_du` carries `-V' e^w d_t w`, which is the second-derivative term
step 1 has to supply (§4.4).

**Conservation is exact only with `aFn = 1`.** The `u` row is then
`(d_t w_h, v) - (I_h[(1 - V' e^w) d_t w], v)`. Because `d_t w_h` lies in `P_k`,
`I_h[d_t w_h] = d_t w_h`, the two `d_t w` pieces cancel exactly, and what is left
is `(I_h[V' e^w d_t w], v) = d_t (I_h[V' e^w], v)`. So the interpolated content
`sum_K (I_h[V' e^w], 1)_K` changes only by the boundary fluxes and the
interpolated source. With a non-constant `aFn`, `XMats` is Gauss-integrated
while the source is interpolated, the cancellation fails at `O(h^{k+1})`, and
so does exact conservation.

Measurements:

1. the content balance, `d/dt sum_K (I_h[e^w], 1)` against the source integral
   minus the wall flux, at round-off along a transient;
2. IDA's behaviour without `SuppressAlgebraicError`: steps and failures to the
   steady state, against the current case's 258 visits per point;
3. a transient reference. Shestakov's self-similar cooling wave
   (`eta = x^4/(64 D0 t)`, `eta_f = 3.339` with the corrected inversion; the
   docstring reproduces his front positions 0.785, 0.618, 0.321) is the
   candidate. **Check first** which of his problems those front positions
   belong to and what initial and boundary data they assume; his `n = 1`
   start contradicts a Dirichlet wall value, which in `w` is still true.

### 3.3 What step 0 decides

If 0a reaches `n_b <= 1e-6` without `SuppressAlgebraicError`, and 0b conserves
to round-off and integrates without it, the hook is worth building: it removes
the `aFn = 1` restriction and puts the time term where it belongs. If not, the
measurements say why, and this plan stops at step 0.

### 3.4 What step 0 measured

`ShestakovLog` and `WallMatchedDensity` are in
`python-examples/shestakov-nonlinear/shestakov_nonlinear.py`, and
`log_benchmark.py` beside it reproduces every number here (`region`, `rate`,
`adapt`, `transient`, `conservation`). Both forms start from the same density,
the shipped shape with its amplitude taken from the exact wall amplitude
(`ANALYSIS.md` §2's start B); both use `rtol = 1e-6`, `atol = 1e-3`, the
NewtonStep test at 0.33 and a Jacobian reuse of 1; both impose the same axis row.
The error is the relative L1 error of the density against the closed form.

**Steady (0a).** Uniform mesh, Neumann axis, the paper's five resolutions:

| form | Newton | PseudoTransient | visits, 10 cells `k = 3` |
|---|---|---|---|
| `n` | 50/50 converge, `n_b` = 1e-1 ... 1e-12 and 0 | 50/50 | 9-35 (Newton), 13-91 (PT); 161 and 121 at 1e-10 |
| `w` | 3/45 correct; 8 more converge to spurious roots, densities 1e36-1e118 | the same | - |
| `w`, `max_newton_step = 1` | 34/45 | 34/45 | 21-115 (Newton), 25-75 (PT) |

* The density form has no wall limit in a steady solve. At `n_b = 0` it gives
  errors of 5.1e-2, 2.8e-2, 1.2e-2, 2.1e-2, 5.4e-3 at the five resolutions,
  in 9-13 visits per point except 187 at 20 cells `k = 3`. Below `n_b = 1e-6`
  the density undershoots slightly at the wall: -1.3e-6 at `k = 1` and -5e-9
  at 10 cells `k = 3`, `n_b = 1e-12`. The paper's limits (§1.1) are those of a
  time march from the shipped start, which is 1080x too large in the flux.
* The log form fails without a step limit because undamped Newton on `e^w`
  overshoots: at `n_b = 0.05` the iterates reach `w = 330` on the axis, where
  the exact value is -1.97, and `e^w` overflows. The density form does not need a limit because its flux is
  homogeneous of degree 1 in `n`, so Newton corrects an amplitude error in one
  step.
* **Eight of the log form's "converged" runs reach spurious roots of the
  discrete equations.** At `n_b = 1e-3`, 10 cells, `k = 3`, the run ends
  `Converged` on a plateau with `w` up to 89.7, where the exact `log n` is at
  most -4.1. The state is a genuine attracting root, not a false acceptance:
  started from it, Newton returns to the same state (`max w` agrees to 1e-14)
  with a correction test of 2.3e-6, and started from the exact solution's
  interpolant, undamped Newton reaches a similar plateau (`max w` = 95.2). The
  reported `residual_norm = 1.3e26` is `||F||` at the *start* of the last
  Newton solve (`SteadyState.cpp`, `nlsStartNorm`), not at the accepted state.
  With that state re-projected as an initial condition it is 3.4e25, at the
  round-off level of flux terms that reach 3.7e39.
  No convergence test, on the residual or on the step, tells such a root from
  the right one.
* With the step limit, the log form's error exceeds the density form's below
  `n_b = 1e-3` (8.2e-2 against 1.4e-2 at 1e-10, 10 cells `k = 3`). The outer
  branch of the exact density is a cubic, exact at `k >= 3` in `n`; in `w` the
  wall cell carries `3 log(n_b^(1/3) + c (Lx - x))`, which no polynomial on that
  cell resolves.
* With the zero-flux axis, `Mixed(d = 1)`, the log form converges at 29/45 and
  the density form at 50/50 (Newton) and 48/50 (PT).
* Superconvergent with the adaptive mesh: the density form's sensor flags the
  axis for `n_b >= 1e-6` (error 1.3e-6 to 8.0e-6 on the graded mesh) and the
  wall at `n_b = 1e-10`, where the graded solve returns an error of 8.65. The
  log form fails all ten runs, fixed and graded, even with the step limit.
* Newton near convergence, 10 cells `k = 3`, `n_b = 0.05`: the distance to the
  converged solution goes 4.8e-4, 1.6e-5, 2.0e-8, 3.0e-14 over the last four
  iterations in `n`, and 1.9e-10, 5.2e-15 in `w`. Neither is the linear 2/3 of
  §3.1 from this start.

**Transient (0b).** Time march to `t = 1e3`, `SuppressAlgebraicError` off, the
log form through the du/dt source with `aFn = 1`:

* density form: `n_b >= 1e-4` at all five resolutions except three scattered
  failures, `1e-6` at four of five, nothing below; 172-389 visits at 10 cells
  `k = 3`;
* log form: `n_b >= 1e-4` at all five, nothing at `1e-6` or below (19 of the
  20 failures in `IDACalcIC`, one in `IDASolve`); 481-945 visits.

With `SuppressAlgebraicError` on, the density form also completes at
`n_b = 1e-10`, `1e-12` and 0 at 10 cells `k = 1` and nowhere else new; the log
form's results do not change. A graded wall (nine cells halving into
the last one) made both forms worse.

**Conservation (0b).** A closed box, `d_t(V' e^w) - d_x[V' e^w w_x] = 0`, zero
flux at both ends, `n0 = 1 + cos(pi x)/2`. With `aFn = 1` the interpolated
content `sum_K (I_h[V' e^w], 1)_K` follows the tolerance down: at
`rtol = atol = 1e-10` it moves by 4e-11 to 7e-10 over `t in [0, 0.1]`, for
`V' = 1` and `V' = 1 + sin(pi x)/2`. With `aFn = V'` it stops at 3.7e-8
(10 cells, `k = 2`) and 7.4e-8 (10 cells, `k = 3`), and falls 13 and 16 times
at 20 cells. The integral of `V' exp(w_h)` stops at 4e-7 to 7e-7 (10 cells,
`k = 2`) in every variant. So §3.2's claim holds: exact to the solver's tolerance with `aFn = 1`,
an `O(h^{k+1})`-or-better defect otherwise. Round-off is not reachable in a time
march, whose corrector converges only to its own tolerance. In the slab the
transient density converges to the closed form
`1 + exp(-pi^2 t) cos(pi x)/2` at order 3.1 (`k = 2`) and 4.05 (`k = 3`).

**The self-similar reference** (§3.2, item 3) belongs to Shestakov's §2.1
problem: `n0 = 1`, `n(Lx) = 0`. His `eta_f = 3.339` is fitted to his own
numerical front at `t = 1e-5`, so the front positions test the similarity law
against his scheme, not against an independent solution. Neither datum is
available here: `n(Lx) = 0` has no `w`, and a constant `n0` makes the flux and
its `q` derivative vanish everywhere.

---

## 4. Step 1: the accumulation hook

### 4.1 The equation

```
d_t f_i(u, x) - d_x sigma_hat_i = S_i
```

with `f = (f_1, ..., f_nVars)` a function of **all** the profiles at a point.
The default is `f_i = a_i(x) u_i`, the present equation.

**`f` reads `u` and `x`, and nothing else.**

* All profiles, not only `u_i`, because the conserved density of an energy
  equation evolved in temperature is `3/2 n T`, which reads two variables.
* Not `q`, `sigma` or `phi`. A conserved density is a function of the state,
  and their time derivatives are not available: IDA treats only `u` as
  differential (`IDASetId`), the same reason `docs/dev/solver.md` gives for
  there being no `qdot` in a source.
* Not `t` or the geometry, in this version. `d_t f(u, x, t, g)` would add
  `df/dt` and `df/dg dg/dt`. The second is exactly the geometry time
  derivative of a moving `V'` (phase 2 of
  `docs/superpowers/specs/2026-09-21-time-derivative-sources-design.md`), so
  this hook is the natural home for it later. Keeping `f(u, x)` now leaves room
  for that without designing it here.

### 4.2 The discretisation

The time term is treated like every other nonlinear term, by interpolation at
the nodes:

```
( d_t I_h[f_i(u_h)], v )_K = sum_m M_lm  sum_j (df_i/du_j)(u_h(x_m)) d_t u_{j,m}
```

* **Conservation is exact.** `sum_K (I_h[f], 1)_K` changes only by the
  boundary fluxes and `(I_h[S], 1)`. This is what replaces `int a u`.
* **At the basis nodes, with `u_h`, even under the superconvergent scheme.**
  The star nodes would evaluate `f(u*)`, and `u*` depends on `q`, whose time
  derivative IDA does not provide. Whether this costs the superconvergent
  scheme anything in a transient is measured in step 1's order study. At a
  steady state the term vanishes, so steady orders cannot change.
* **The default path is untouched.** A variable that does not declare the hook
  keeps `XMats`, Gauss-integrated, so every existing run is byte identical.
  The hook is not "`aFn` done by interpolation": `f = a u` through the hook
  differs from `aFn` by the quadrature difference, unless `a` is constant.

### 4.3 The interface

Declared as data, like `sourceReadsTimeDerivatives`:

```cpp
// FieldSpec: this variable's row carries d/dt f_i(u, x) from the
// accumulation hooks, not aFn(i, x) d/dt u_i.
bool nonlinearAccumulation = false;
```

Hooks on `TransportSystem`, pointwise with batched defaults that loop:

```cpp
// f_i(u, x)
virtual Value Accumulation(Index i, const State &s, Position x);
// out(j) = df_i/du_j; arrives zeroed
virtual void dAccumulation_du(Index i, VectorRef out, const State &s, Position x);
// out(j) = sum_k d2f_i/(du_j du_k) * udot_k; arrives zeroed. Reads s.udot().
virtual void dAccumulation_du_udot(Index i, VectorRef out, const State &s, Position x);
```

* **`Accumulation` itself is not needed by the residual**, which reads only
  `df/du . udot`. It is needed by the content diagnostic and by any output of
  the conserved density, so it is part of the interface; the solver calls it
  only there. **Decision for Ian:** keep it, or drop it until a diagnostic
  wants it.
* **`dAccumulation_du_udot` is a directional second derivative, not a Hessian.**
  It is one Jacobian-vector product of `df/du` along `udot`: one `jvp` in JAX,
  one nested dual in the autodiff layer, and `e^w w_dot` for the log case.
* A variable declaring `nonlinearAccumulation` does not have `aFn` read. That
  cannot be detected in C++ (it is a virtual with a default), so the docs say
  it, and a Python case that overrides both is refused by the trampoline.

### 4.4 Residual and Jacobian

With `R_u = M I_h[f'(u) u_dot] + ...`:

* **Residual.** `assembleTransportResidual` replaces `XMats * dYdt.u` with
  `M * P` for the declaring rows, where `P` is the nodal vector of
  `sum_j df_i/du_j udot_j`. The states already exist: the basis-node states with
  `udot` filled (`variableTimeDerivatives`, `SystemSolver.cpp:2278`). That is a
  second point set from the physics nodes when the superconvergent scheme is
  on.
* **Jacobian, `dR/d(udot)`:** `alpha * M (df/du)`, block-coupled across
  variables, in place of `alpha * XMats`. Same place as `Sudot`.
* **Jacobian, `dR/du`:** `M (d2f/du2 . udot)`. **This block is not weighted by
  `alpha`**, so it is in the steady-state Jacobian whenever `udot != 0`: in every
  time step, in `IDACalcIC`, and at a damped continuation step, where `udot` is
  the damping term. It vanishes only at a fixed point. Leaving it out is an
  approximate Jacobian, and the rule here is Newton with the exact one.
* **It is invisible wherever `udot = 0`.** A Jacobian check at a steady point,
  or at an initial state with `udot` zero, passes with the block deleted. The
  test must use a nonzero `udot` (§6), just as the du/dt-source tests carry an
  `alpha != 0` case.

### 4.5 Everything else the change touches

* **The initial `du/dt`** (`setInitialConditions`). `M (df/du) udot = rhs` is
  linear in `udot`, since `df/du` is evaluated at the fixed initial `u`. So the
  per-cell solve becomes one dense `nVars(k+1)` solve per cell, coupled across
  variables, and it is exact, not a guess.
* **`checkEffectiveMassMatrix`** checks `M (df/du) - Sudot` in place of
  `X - Sudot`. A non-positive `df_i/du_i`, such as `f = u^2` at `u = 0`, makes the
  system index two, and this is where that is refused by name.
* **Pseudo-transient continuation.** The damping operator becomes
  `M (df/du)/dt`, which for `e^w` is a damping relative to `n`. The
  Kelley-Keyes argument needs it positive definite, not merely nonsingular; the
  same caution as the du/dt source, documented and not guarded.
* **IDA's error test** is on `w`, which is a relative test on `n`. That is a
  change of what the tolerances mean for such a variable, not of the
  mechanism; `docs/running.rst` says so.
* **The algebraic `y'` solve** after `IDACalcIC` uses `dF/dY` and `dF/dY'`. Both
  carry the new blocks through the Jacobian, so nothing extra is needed. The
  explicit `dF/dt` is unchanged, because `f` has no explicit `t`.
* **The adjoint.** It is built at `alpha = 0`, where `M df/du` vanishes. The
  `d2f . udot` block does not vanish there unless `udot = 0`. At a converged
  steady state it is zero, but an on-demand adjoint during a march is built
  from a state with `udot != 0`. CLAUDE.md's rule is both or neither, so
  `assembleAdjointOperator` transposes it too. It costs nothing at a steady
  state, and keeps the adjoint the transpose of the forward Jacobian
  everywhere.
* **The discretisation estimate** runs at `alpha = 0` on a steady state, where
  both blocks vanish. No change.
* **Bounds.** Independent. A variable evolved in `w` needs no bound, and may
  still declare one.
* **The evaluation plan.** Three new sites, each a physics call:
  `dAccumulation_du` and `dAccumulation_du_udot` per residual and per Jacobian
  build, at the basis nodes; and the initial-condition solve. A new
  `EvaluationKind::Accumulation`, and a new `EvaluationEntry` for the batched
  call. A `manta.jax` case compiled to the physics nodes' shape meets a second
  shape under the superconvergent scheme, which the plan announces.
* **Restart.** The stored `dYdt` is `udot` in the case's own variable, which is
  what the new rows read. No format change.
* **Mesh and degree adaptation.** The projection between levels projects `w`.
  The conserved content is not preserved exactly by that projection; it never
  was for `u` either (an `L2` projection preserves cell means of `u`, not of
  `f(u)`). Recorded, not changed.

---

## 5. Step 2: the layers above

* **Autodiff (`AutodiffTransportSystem`):** an `Accumulation(i, u, x)` written in
  dual numbers. `df/du` comes from first-order duals; `d2f/du2 . udot` from a
  nested dual seeded along `udot`, which the autodiff library supports.
  The expression-template trap in CLAUDE.md applies: every lambda declares
  `-> Real`.
* **Python:** the flag on `manta.Field` (`nonlinear_accumulation=`), the three
  hooks in the trampoline (`PyTransportSystem.hpp`), with
  `dAccumulation_du_udot` required when the flag is set, since an absent one is
  a silently approximate Jacobian rather than a zero block. Stubs regenerated
  (`stubs-update`, `stubs-check`).
* **`manta.jax`:** `accumulation(u, x)` as a pure function; `jax.jacfwd` for
  `df/du` and `jax.jvp` of that along `udot` for the second hook; `jax.vmap` for
  the batched entry.

---

## 6. Tests

* **The Jacobian with `udot != 0`** (`SolveJacTests` style): a finite-difference
  check of `dR/dY` and `dR/dY'` on a two-variable case with
  `f = (e^{u_1}, u_1 u_2)`, at two values of `alpha` and with a nonzero `udot`,
  plus an `udot = 0` case that records the blindness rather than relying on it.
* **A manufactured solution in `w`:** `d_t e^w - d_x(kappa e^w w_x) = S` with
  `w` smooth; observed order `k + 1` in `w` and in `e^w`, plain and
  superconvergent, to settle §4.2's open point.
* **Conservation:** `sum_K (I_h[f], 1)` against the time integral of the
  boundary fluxes and the source, to round-off, on a transient.
* **Equivalence with step 0b:** the same problem through the hook and through
  the du/dt source with `aFn = 1`. The residuals agree exactly, because
  `(d_t w_h, v) = (I_h[d_t w], v)`. The solutions should agree to round-off, and
  the Jacobians do: the du/dt route's `dSources_du = -e^w d_t w` is the hook's
  `d2f . udot` block.
* **The effective mass check** refuses `f = u^2` started at `u = 0`.
* **Byte identity:** every `Tests/RegressionTests/*.conf` against `main` by
  `cmp` on `.nc` and `.restart.nc`. No case declares the flag, so nothing may
  change.
* **Python and `manta.jax` parity** with the C++ case on the manufactured
  problem.

---

## 7. Step 3: Shestakov on the hook, and the paper

* Move `ShestakovLog` from the du/dt source onto the hook; drop the `aFn = 1`
  restriction.
* If step 0's results hold, the paper changes in four places:
  * §2.1's equation becomes `d_t f_i(u, x) - d_x sigma_i = S_i`, with `a_i u_i`
    the default;
  * §3.3 states the interpolatory time term and its exact conservation;
  * §4.3 says positivity is obtained by the choice of variable, which the
    accumulation term and nonlinear boundary rows permit, and the bound
    remains for a model evolved in its natural variables;
  * §6.4 reports Shestakov in `w` beside the current table, and the outlook
    drops the positivity item. Its present text offers "an iteration that does
    not differentiate the flux", which is Picard; that goes in any case.

---

## 8. Open questions for Ian

1. **`f` of all profiles, or of `u_i` alone?** Recommended: all, for `3/2 n T`.
2. **Explicit `t` and geometry in `f`:** now, or with the geometry time
   derivatives later? Recommended: later; §4.1 keeps the door open.
3. **Basis nodes even under the superconvergent scheme** (§4.2). Recommended:
   yes, for want of `qdot`; the order study checks the cost.
4. **Keep the `Accumulation` value hook** (§4.3), or only its derivatives until
   a diagnostic needs it?
5. **Shestakov in Python only, or a C++ twin** for the paper's benchmark
   scripts?
6. **Does this go into the JCP paper before submission**, or into a later one?

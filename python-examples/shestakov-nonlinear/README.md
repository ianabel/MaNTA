# Shestakov's degenerate-diffusion benchmark

Nonlinear diffusion whose diffusivity is the inverse-square density scale
length, so the flux goes as the gradient *cubed*. From Shestakov, Cohen,
Crotinger, LoDestro, Tarditi & Xu, *Self-consistent modeling of turbulence and
transport*, Journal of Computational Physics **185** (2003) 399–426, Section
2.1, with the corrigendum at JCP **186** (2003) 360
([`refs/`](../../refs/Refs.md)).

The third of the three benchmarks in this tree, and the one that ends
differently. [`../park-convergence/`](../park-convergence/) measures spatial
accuracy per call and [`../jardin-critical-gradient/`](../jardin-critical-gradient/)
measures the nonlinear solve; **this one marks a boundary MaNTA's formulation
cannot currently cross**, and identifies what stops it.

## The problem

    d_t n + d_x[ Gamma ] = S,   Gamma = -D n_x,   D = l_n^-2 = (n_x/n)^2

so in the form MaNTA integrates, `a d_t u - d_x[sigma_hat] = S`,

    sigma_hat = D0 q^3 / u^2,   q = du/dx

    S(x) = S0 for x < d, 0 otherwise      (S0 = 1, d = 0.1)
    sigma_hat(0) = 0                      (Neumann)
    n(Lx) = n_b                           (Dirichlet; Lx = 1)

Shestakov uses it to show a *semi-implicit* scheme — one that lags `D` — going
unstable. Here `D ~ (d_x n)^p n^q` with **p = 2, q = −2**, and his analysis
gives instability for `p > 1` once `n^2 D dt > 2/(p−1)`. Neither of the
corrigendum's caveats applies: its short-wavelength instability of the *fully*
implicit scheme needs `−2 < n^2 dt D (p+1) < 0` and `p+1 = 3 > 0` here, and its
singular-matrix warning needs `D` to change sign, which a square cannot.

## Running it

    pip install .            # from the repository root, once
    cd python-examples/shestakov-nonlinear
    manta run.conf           # 10 cells, k = 2, n(Lx) = 0.01
    python benchmark.py      # cost, the tractability wall, and the diagnosis
    python diagnostics.py    # why the error is what it is; see ANALYSIS.md
    python diagnostics.py 9  # one section: the axis condition on sigma vs on q

`run.conf` sets `SuppressAlgebraicError = true`, without which this problem does
not run at all *from the initial condition this case uses* — that qualification
matters and is measured in [`ANALYSIS.md`](ANALYSIS.md) §2. See
`docs/running.rst` for what the key costs.

[`ANALYSIS.md`](ANALYSIS.md) is the companion to this file: where the error
actually comes from, what the initial condition does and does not control, and
why none of it is tuned away. Read it before drawing conclusions from the tables
below.

## Two misprints in the paper

**The steady-state branches are swapped.** Integrating `d_x Gamma = S` from the
zero-flux axis gives `Gamma = S0 min(x, d)`, and `w = n^(1/3)` linearises the
rest to `w_x = -(1/3)(Gamma/D0)^(1/3)`, so

    n_e(x) = [ n_b^(1/3) + (1/3)(S0 d/D0)^(1/3) (Lx - x) ]^3               x >= d
    n_e(x) = [ n_b^(1/3) + (1/3)(S0/D0)^(1/3)(
                   0.75(d^(4/3) - x^(4/3)) + d^(1/3)(Lx - d)) ]^3          x <  d

The paper's brace labels `(Lx − x)^3` as the `x < d` branch. Substituted into
the steady equation that leaves a residual of exactly `−S`; swapped, the
residual is finite-difference noise (~1e-6). The `S0 d/27 D0` prefactor
multiplies **both** branches, and the pair above reduces to the paper's at
`n_b = 0`. Continuity at `x = d` and both boundary conditions check out.

**The similarity inversion drops a factor.** The paper gives
`eta = x^4/(64 D0 t)` and then inverts it as `x_f = eta_f t^(1/4)`, which is
missing `(64 D0)^(1/4)`. With the factor restored, the printed `eta_f = 3.339`
reproduces the paper's own tabulated front positions — 0.785, 0.618, 0.321 — to
three figures; as printed it is out by 3–8%. So `eta_f` is right and the
inversion is misprinted.

## Where MaNTA gives out, and what moves the wall

Shestakov's Section 2.1 sets `n_b = 0`, and **that remains out of reach**: it
runs at exactly one of the five resolutions tried, and only with
`SuppressAlgebraicError`. What that key does buy is most of the way there.
`benchmark.py`'s second table, relative L1 error against the closed form:

| `n(Lx)` | flag | 10c/k1 | 10c/k2 | 10c/k3 | 20c/k2 | 20c/k3 |
|---|---|---|---|---|---|---|
| 0 | off | fail | fail | fail | fail | fail |
| 0 | **on** | fail | 2.55e-2 | fail | fail | fail |
| 1e-3 | off | fail | fail | fail | fail | fail |
| 1e-3 | **on** | fail | 3.30e-2 | 1.85e-2 | 1.64e-2 | 5.32e-2 |
| 1e-2 | off | fail | fail | fail | fail | fail |
| 1e-2 | **on** | 4.66e-2 | 1.99e-2 | 1.11e-2 | 9.83e-3 | 5.52e-3 |
| 0.1 | off | 2.55e-2 | 1.06e-2 | 5.87e-3 | 5.21e-3 | 2.90e-3 |
| 0.1 | **on** | 2.55e-2 | 1.06e-2 | 5.87e-3 | 5.21e-3 | 2.90e-3 |

So `n_b >= 1e-2` goes from failing everywhere to working everywhere, the paper's
own Section 2.2 value of 1e-3 becomes usable at most resolutions, and Section
2.1's zero is widened into rather than cured. Note the last two rows: where both
settings work the flag changes the answer by **nothing at all** — every digit
printed agrees.

Two separate obstructions, and neither is the nonlinear solve.

**The paper's initial condition is unusable.** `n0 ≡ 1` contradicts the Dirichlet
value at `x = Lx`, and being constant it makes `D ≡ 0` and `d(sigma_hat)/dq ≡ 0`
everywhere, so the trace system degenerates and `IDACalcIC` fails outright.
Shestakov's primal FEM absorbs both — his mass matrix is invertible with `D = 0`,
and he lags `D` so the first step simply resolves the mismatch — where a DAE
with algebraic trace rows cannot start there. This case therefore keeps his
`n(0) = 1` and zero axis flux but meets the Dirichlet value and vanishes like
`(Lx − x)^3`, so the flux stays finite at the wall as the true solution does.

That last clause is true only in the weak sense that the flux is *bounded*: the
amplitude of the `(Lx − x)^3` is set by `n(0) = 1` rather than by the physics, and
comes out **1080× too large**, so the initial flux is up to 400× the steady one.
This is what makes `SuppressAlgebraicError` load-bearing here, and correcting the
amplitude alone removes the need for it at `n_b ≥ 1e-3` — while *costing* the one
resolution at which `n_b = 0` runs. Both are measured in
[`ANALYSIS.md`](ANALYSIS.md) §1–2, along with the obvious repairs to
`n0 ≡ 1` (a piecewise-linear ramp fails outright; the same ramp taken in
`w = n^{1/3}` is the cheapest start found). The case keeps the initial condition
it has, because the benchmark exists to record what MaNTA does on Shestakov's
problem rather than to be tuned for it.

**The flux is unbounded as the wall density falls.** `sigma_hat = D0 q^3/u^2` is
a 0/0 at `u = 0` — finite in the exact solution, where `n ~ (Lx−x)^3` and
`q ~ (Lx−x)^2` — but unbounded in a perturbed one, and the Jacobian entry
`d(sigma_hat)/du = -2 D0 q^3/u^3` diverges outright. Shestakov never forms
either derivative: he lags `D` over previous iterates and needs no Jacobian at
all, and his `max(0, D)` plus lumping give him an M-matrix that *guarantees*
`n >= 0`. MaNTA has no positivity mechanism and a Newton method that must
evaluate the derivative that blows up. This problem probes exactly that gap.

**What actually fails is IDA's error test.** Run under `SUNLOGGER_INFO_FILENAME`,
every failing step shows the Newton converging in **2 iterations, status
success**, and the step then dying with `dsm = 15.7011094228028` — *identical*
at `h = 1e-7` and at larger `h`. A local error estimate that will not shrink
with `h` is the signature of an algebraic component in the error test, and
`IDASetSuppressAlg` is never called, so `sigma` is in it. Since `sigma` is what
grows without bound here, the error test is unsatisfiable however small the step.

That diagnosis predicts two cures, and both work. Loosening `Absolute_tolerance`
alone admits the paper's Section 2.2 value, in a narrow window — at `n_b = 1e-3`,
`atol = 1e0` runs where `1e-1` and `1e1` do not, the upper end failing because
too loose lets the solution wander to where the flux blows up anyway.

The better one is to take the algebraic rows out of the test altogether, which
is what `SuppressAlgebraicError = true` does (`IDASetSuppressAlg`). `run.conf`
sets it, and at this case's `BOUNDARY_DENSITY` of 0.01 the problem does not run
at all without it. **It is off by default in MaNTA and should stay that way**:
`sigma`, `q`, `lambda` and `phi` are then controlled only by the Newton
tolerance, a restart file serialises all of them — a round trip degrades from
`1.9e-6` to `8.6e-4` — and `phi` is a physics quantity in its own right when
`nAux > 0`. `docs/running.rst` has the full account.

The `AuxVarTest` evidence that used to appear here has been withdrawn: that case
was said to drift 1.0% past its tolerance with the flag on, but it was then
running at `rtol = atol = 1e-2`, where its own answer is 4.1% from converged, so
the "drift" was step-sequence noise. Re-measured at the `1e-6 / 1e-8` the case
now uses, the flag moves `u` by **3.5e-7** and passes the regression outright.
It does still cost accuracy in exactly the fields it drops from the error test —
`q` and `sigma` land 1.0e-6 from converged against 4.1e-7 with the flag off, a
factor of 2.5 — which is the real effect, two orders smaller than the number it
replaces.

## Cost where it is tractable

At `n(Lx) = 0.05` with the flag on, in PERFORMANCE.md's units:

| cells | k | points | flux calls | deriv pts | visits/point | error |
|---|---|---|---|---|---|---|
| 10 | 1 | 20 | 4040 | 660 | 235 | 3.06e-2 |
| 10 | 2 | 30 | 5580 | 900 | 216 | 1.29e-2 |
| 10 | 3 | 40 | 8880 | 1360 | 256 | 7.17e-3 |
| 20 | 2 | 60 | 12180 | 2040 | 237 | 6.35e-3 |
| 20 | 3 | 80 | 14480 | 2960 | 218 | 3.55e-3 |

Two things to read here. The **visit count is 216–256**, against ~120 for Park's
problem and ~200 for Jardin's — this is still the hardest of the three for the
time integrator, which is the point of it. It was 308–375 before
`SuppressAlgebraicError`: dropping the algebraic rows from the error test buys
roughly a third off the call count as well as admitting the problem at all,
which is the same 13–44% saving the other two benchmarks show.

And the **error is ~1e-2 and falls as `h^1` however large `k` is** — an order
study on this problem will not measure what it looks like it measures.
[`ANALYSIS.md`](ANALYSIS.md) §5 localises it, and the answer is more specific
than regularity:

* it is a **constant offset in the flux** — `sigma` is wrong by the same amount
  in every cell, to round-off for `k ≥ 3` — equal to the flux the source deposits
  between the axis and the innermost collocation node, `x_1 ≈ π²h/16(k+1)²`.
  `Gamma_h` vanishes *there* rather than at `x = 0`, and conservation spreads the
  deficit over the whole domain. That single length is where both the `O(h)` and
  the `O((k+1)^{-2})` come from;
* it is made **entirely in the boundary cell**. Refining that cell alone, with
  the other nine left at `h = 0.1`, takes the error from 1.99e-2 to 4.4e-6 —
  **so something certainly can be done about the axis**, and uniform refinement
  was simply the wrong lever (160 uniform cells fails outright);
* it needs *both* a flux that degenerates at the boundary — `q(0) = 0` then says
  nothing about `sigma` there, since any `q` gives zero flux — and the `x^(4/3)`
  in `n_e`, which no polynomial resolves on that cell. Keeping the degeneracy and
  removing the fractional power restores full order (2.96, 4.12, and exact at
  `k = 6`), so neither alone is enough;
* the kink at `x = d` costs **nothing**: it lies on a cell boundary at every
  resolution used here.

Regularity alone would predict `h^(7/3)` in L1 from best approximation on the
boundary cell. The observed `h^1` is worse than that, because a local error is
being amplified into a global one — which is a statement about the scheme's
treatment of a degenerate flux boundary, not about `n_e`.

## Steady solves, and the Jacobian reuse that hid their cost

`SteadyStateSolver` defaults to `PseudoTransient`, and this example's `run.conf`
overrides it back to `TimeMarch` -- not for speed, but because this case exists to
document a boundary, and time marching is the path that follows the physics into
it. On cost, a steady solve wins here as it does elsewhere. Visits per point at 10
cells, `k = 3` (`python-examples/paper-figures/steady_modes.py`): time marching
257, pseudo-transient 31, Newton 29.

That reverses what this section used to say -- pseudo-transient 705 and Newton 731
against time marching's 283, 2.5x worse -- and the reversal is entirely
`NewtonJacobianReuse`. Those numbers were taken at 10, KINSOL's default: on a flux
of `D0 q^3/u^2` a Jacobian several iterations old points somewhere useless, the
inner Newton starts rejecting steps as `dt` grows, and the continuation spends its
iterations backing off. With a fresh Jacobian every iteration -- MaNTA's default
now -- that does not happen.

## Evolving `w = log n`

`ShestakovLog` is the same problem with the density evolved as `w = log n`: the
flux `D0 e^w w_x^3` is the same physical flux, and in `w` it and both its
derivatives stay bounded as the wall density falls. `transient = True` writes
the rest of the time term, `(1 - e^w) d_t w`, into the source, which is exact
with `aFn = 1`. `log_benchmark.py` compares it with the density form from the
same physically scaled start (`WallMatchedDensity`, `ANALYSIS.md` §2's start B),
at the same tolerances and with the same axis row:

    python log_benchmark.py region        # steady: smallest n_b reached, n and w
    python log_benchmark.py transient     # time marching, n and w
    python log_benchmark.py conservation  # content of a closed box along a transient
    python log_benchmark.py rate adapt    # Newton near convergence; the adaptive mesh

What it measures, on the uniform meshes of the tables above:

* **A steady solve in the density form has no wall limit.** `Newton` and
  `PseudoTransient` converge at every `n_b` from 1e-1 to 1e-12, and at
  Shestakov's `n_b = 0`, at all five resolutions; at `n_b = 0` the errors are
  5.1e-2, 2.8e-2, 1.2e-2, 2.1e-2 and 5.4e-3 in 9 to 13 visits per point, 187
  at 20 cells `k = 3`. The physics is evaluated at interior nodes only, where
  `u > 0`, and from a start of the right amplitude the iterates stay there.
* **The log form reaches less far.** Without a Newton step limit it converges
  at 3 of 45 steady runs, and 8 more stop on states 1e36 to 1e118 from the
  answer, which the NewtonStep test accepts because the Jacobian there is of
  order `e^w`. With `max_newton_step = 1` it converges at 34 of 45, at two to
  five times the cost, and with a larger error below `n_b = 1e-3`, since the
  density's outer branch is a cubic and its logarithm is not a polynomial. A
  time march reaches `n_b = 1e-4` in `w` and `1e-6` (four resolutions of five)
  in `n`.
* **The interpolated content is conserved** to the integrator's tolerance when
  the time term goes through the source with `aFn = 1`; with `aFn = V'` it stops
  at about 5e-8.

## What would close the remaining gap

A steady solve from a start of the right amplitude reaches `n_b = 0` already.
What remains is the time march, which reaches `n_b = 1e-6` from that start and
`n_b = 1e-2` from the shipped one. `SuppressAlgebraicError` moved the shipped
start's wall from `n_b >= 0.07` to `n_b >= 1e-2` while making the runs a third
cheaper; it is not free, so it is off by default. Evolving `log n` does not move
the wall further.

Those two are about *tractability*. The accuracy has a separate and narrower
gap, now identified and **measured**: a **zero-flux boundary condition at a point
where the flux degenerates constrains nothing**, so `Gamma_h` is free to vanish at
the innermost collocation node instead of at the boundary.

Imposing the condition on `sigma` instead — which `zeroFlux = true` already does
— confirms it directly: the flux offset falls to round-off, `sigma(0)` from
`-6.4e-3` to `6.1e-5`, and the error by two to three orders (`1.98e-2` to
`9.96e-5` at 10 cells `k=2`; `2.43e-3` to `8.70e-7` at 80). This case asks for
"zero flux on the axis" in those words, and the solver has been reading it as a
gradient.

That is not a setting for this benchmark, for two reasons. It is a *global* flag,
so it cannot express a per-end condition; and a pure flux condition is not yet
robust here — `sigma_hat = D0 q^3/u^2` has a triple root at the `q(0) = 0` the
solution approaches, leaving `q(0)` weakly determined, and 18, 20 and 60 cells
stop converging. What the problem wants is a **mixed** row, `b q + d sigma = c`,
which is `FEATURES.md`'s first item. Collocating at a node set that includes the
cell ends would address the same thing differently.

See [`ANALYSIS.md`](ANALYSIS.md) §5–8 for the evidence — §8 for the measurement
above — and §7 for `n_b = 0`.

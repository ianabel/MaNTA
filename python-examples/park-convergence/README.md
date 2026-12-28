# Park's convergence benchmark

A steady cylindrical transport problem with a closed-form solution, taken from
Park et al., *An efficient transport solver for tokamak plasmas*, Computer
Physics Communications **214** (2017) 1–5, Section 3
([`refs/ParkEfficientSolver.pdf`](../../refs/Refs.md)).

`PERFORMANCE.md` says MaNTA's performance should be measured by the number of
calls into a `TransportSystem` needed for a given accuracy, and compared against
the algorithms in `refs/`. This is that comparison for **spatial accuracy**;
[`../jardin-critical-gradient/`](../jardin-critical-gradient/) is the same
exercise for the **nonlinear solve**.

## The problem

Writing `V' = x` for a cylinder and taking `n = chi = 1`, Park's Eq. (1) in the
form MaNTA integrates is

    d_t u - d_x[ x q ] = S,   q = du/dx,   S = 4 x (1 - x^2) exp(1 - x^2)

with `sigma_hat(0) = 0` on the axis and `u(1) = 0`, whose steady state is

    u(x) = exp(1 - x^2) - 1

`chi` is constant, so the nonlinear iteration that every scheme in `refs/` is
built around does no work — which is the point. This benchmark isolates
accuracy per call from the nonlinear machinery.

## Running it

    pip install .            # from the repository root, once
    cd python-examples/park-convergence
    manta run.conf           # one run at 4 cells, k = 4
    python benchmark.py      # the accuracy-against-cost study

`manta run.conf` writes `run.nc` and `run.restart.nc` beside the config.
`benchmark.py` writes nothing; it prints four tables and takes a few
seconds. The solver prints its own progress lines as it goes, so the tables are
collected and printed at the end — pipe through `tail -40` if that is in the way.

## What it measures

Park reports that his 4th-order IDO scheme at `N = 11` grid points is as
accurate as a 2nd-order finite difference at `N = 101`. His figure carries no
readable numbers, so `benchmark.py` implements that second-order scheme — his
Eq. (17) — and uses it as a bridge, which puts Park's `N = 11` result at a
relative L1 error of about `6e-5`. **That is a proxy for his published number,
not his published number.**

Measured, in his error norm:

| scheme | points | visits/point | flux evals | error |
|---|---|---|---|---|
| 2nd-order FD, N = 101 | 101 | 1 | 101 | 6.02e-5 |
| Park IDO, N = 11 | 11 | 1 | ~11 | ≈6e-5 *(proxy)* |
| MaNTA, 4 cells, k = 3 | 16 | 131 | 1616 | 7.55e-5 |
| MaNTA, 4 cells, k = 4 | 20 | 133 | 2060 | 3.41e-6 |
| MaNTA, 4 cells, k = 5 | 24 | 133 | 2472 | 2.12e-7 |

Two things fall out, and they point in opposite directions.

**Per evaluation point MaNTA is in IDO's league**, and both are far ahead of
second-order finite differences: 16 points reach what IDO reaches in 11, and
what the FD scheme needs 101 for. That is the HDG discretisation earning its
keep at exactly the resolutions `PERFORMANCE.md` targets.

**Time marching visits each point ~130 times where the others visit once**, and
that was the whole of the difference. It is not structural: `SteadyStateSolver`
now chooses how the steady state is reached, and the table `benchmark.py` prints
last is

| `SteadyStateSolver` | flux calls | visits/point | error |
|---|---|---|---|
| `TimeMarch` | 1616 | 131 | 7.5503e-05 |
| `PseudoTransient` (default) | 80 | **8** | 7.5503e-05 |
| `Newton` | 64 | **6** | 7.5503e-05 |

Same answer to every digit, an order of magnitude apart in cost. `TimeMarch`
sizes each step from a local error estimate on a transient that is then
discarded; the other two size it from the residual. See `docs/running.rst`, and
`../shestakov-nonlinear/` for the problem where this goes the other way.

**`Newton`'s six sweeps are not comparable with Park's 9–15 iterations, and the
honest comparison is less flattering.** Those iterations are from his stiff and
TGLF cases; here the diffusivity is constant, so his relaxation is converged at
its first iterate and he solves the linear system in one pass over the grid —
the `1` in his row above. One of the six builds `sigma` from the initial
condition, one evaluates the residual at the state returned, for
`steadyStats()`, and the other four are two Newton iterations of a residual and a
Jacobian each, because the stopping test is on the Newton correction: the first
iteration makes the correction, which is exact, and the second measures it.
Three of those four are the floor for a method that does not know the problem is
linear — a residual to form the right-hand side, a Jacobian, and a residual to
learn the correction was exact. The fourth is the Jacobian rebuilt at the second
iterate, which `NewtonJacobianReuse = 1`, the default, does every iteration.

Also worth noting: every point on the cost/accuracy Pareto frontier used **4
cells**, the coarsest tried. Refining the mesh never paid; raising `k` always
did. That is `PERFORMANCE.md`'s low-cell-count, high-order stance, measured.

## Superconvergence is a real trade, and it depends on k

`benchmark.py`'s third table compares `Superconvergent` on and off *at matched
cost*, on the postprocessed `u*` — which is the fair comparison, since `u*` is
built either way and the flag controls only whether the method uses it.
The flag costs exactly the extra node, `(k+2)/(k+1)`:

| budget | flag on | flag off | winner |
|---|---|---|---|
| ~2060 | 4 cells, k = 3: 2.65e-5 | 4 cells, k = 4: **2.20e-6** | k, by 12× |
| ~2450 | 4 cells, k = 4: **1.11e-7** | 4 cells, k = 5: 1.73e-7 | flag, by 1.6× |
| ~3075 | 6 cells, k = 3: 5.02e-6 | 6 cells, k = 4: **2.00e-7** | k, by 25× |

So the honest answer is *it depends on `k`* — raising the order wins at `k = 2–3`
and the flag wins at `k >= 4`. This is a fixed-resolution cost measurement and
says nothing about orders of accuracy; for those see
`Tests/UnitTests/MMSConvergenceTests.cpp` and `Tests/README.md`.

## Two traps

**Park's printed source and solution disagree by a factor of four.** He gives
`S = S0 (1-rho^2) exp(1-rho^2)` against `T = S0/(n chi) (exp(1-rho^2) - 1)`;
substituting the solution into the steady equation gives `S = 4 S0 (...)`. Both
satisfy the stated boundary conditions, so nothing catches it. The consistent
pair is what is implemented here. Check this before porting his Figure 2
anywhere else.

**`Absolute_tolerance` is what costs, not `Relative_tolerance`.** At or below
`1e-7` this problem used to fail on the first step with `IDA_ERR_FAIL` (-3) at
every resolution; it now runs down to `1e-10`, at about twice the visits of
`1e-3`. `SuppressAlgebraicError` is off by default, so `sigma`, `q` and `lambda`
are all in IDA's error test. Nothing is lost by keeping it loose: the error here is
set by the mesh and is unchanged across four decades of `Relative_tolerance`.

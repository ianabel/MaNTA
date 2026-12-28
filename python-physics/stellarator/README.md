# Stellarator transport, coupled to DESC and yancc

Neoclassical transport in a stellarator, with the transport coefficients coming
from a drift-kinetic solve (`yancc`) on an equilibrium from `desc`, and the
whole thing differentiated so the equilibrium shape can be optimised against a
transport objective.

## Status: unverified

These scripts need `desc`, `yancc` and `interpax`, none of which are in the
project's `requirements.txt` and none of which are installable in the
environment this repository is tested in. Their imports were repointed at the
`manta.jax` package layout by inspection and by a parse check; **they have not
been run since**.

Three specific things to expect:

* `run.conf` asks for a `StellaratorTransport` case from `stellarator.py`, which
  defines no `registerTransportSystems()`. The config has not run in that form.
  It was left as found rather than repaired on a guess, since nothing here can
  check the repair.
* `stellarator.py` and `stellarator2.py` need an `XLA_FFI` build
  (`cmake -B build -DMANTA_XLA_FFI=ON`), because they use `manta.jax.FFIRunner` to put the
  solver inside a JAX computation.
* There are two generations of the whole stack — `stellarator.py` /
  `objective.py` / `yancc_wrapper.py` and their `2` counterparts.
  `desc_optimize.py` and the notebook drive the second; the first is reachable
  only from `desc_optimize-vp.ipynb`. How they differ is not recorded anywhere,
  so both were kept. `stellarator_multichannel.py` is a third, and the one place
  that is written down: see below.

## Layout

| File | What it is |
|---|---|
| `stellarator.py`, `stellarator2.py` | The transport case, built on `manta.jax.FFIRunner` and `manta.jax.State` |
| `stellarator_multichannel.py` | The same, with density, ion energy and electron energy coupled and an ambipolar `Er` |
| `yancc_wrapper.py`, `yancc_wrapper2.py` | Drift-kinetic solves through `yancc`, wrapped as differentiable functions |
| `objective.py`, `objective2.py` | The optimisation objective, as a DESC objective |
| `desc_optimize.py` | The driver: build an equilibrium, optimise it against the objective |
| `desc_optimize-vp.ipynb` | The same, interactively, with plots |
| `desc_optimize_bfgs.py` | Optimise with BFGS rather than DESC's default |
| `scan_eq.py` | Scan an equilibrium parameter, solving transport at each point |
| `scan_eq_ambipolar.py` | The same scan for the multi-channel ambipolar case |
| `sweep_boundary_mode.py` | Sweep a boundary coefficient of a `desc-optimize.py` configuration: the objective, its adjoint gradient and finite differences |
| `paper/scan.py` | Those sweeps for the auxiliary-heating objective, with and without the ITG flux and density evolution, in one figure |
| `paper/plot_consistency.py` | A run's final pressure and <J.B>, MaNTA's against DESC's |
| `stellarator_example.py` | One multi-channel solve, no scan — the smallest example of that case |
| `diagnostics/yancc_gpu_test.py` | A `yancc` GPU sharding benchmark; touches no transport case |
| `diagnostics/` | Checks and measurements run by hand, not by any test suite: the finite-difference checks, `itg_check.py`, the GPU benchmark, and `measure_jvp_memory.py` / `measure_rev_jacobian.py` (peak memory of the objective's derivative, forward against reverse mode). Each puts this directory's parent on `sys.path`, so they run from anywhere |
| `stellarator_state.py` | Named accessors for a multi-channel state, and that case's parameters |

The notebook lives here rather than in a notebooks directory of its own because
it imports `stellarator2`, `objective2` and `yancc_wrapper2` — it has to sit
beside them.

## The six files taken from `origin/optimize-mode`

The bottom six rows came from `python/` on that branch, which forked at
`9af1105` (2026-07-27) — before `python/` became the `manta` package. Their
imports were repointed (`from State import State` → `from manta.jax import
State`, `Stellarator2`/`Objective2` → the lowercase modules here, `import
MaNTA` → `import manta as MaNTA`) and they were parse-checked. Like everything
else here, **they have not been run.**

They are *not* equally close to working, and the differences are not visible
from the imports:

| | how close |
|---|---|
| `diagnostics/yancc_gpu_test.py` | Closest. Uses `manta.jax.State` and `yancc_wrapper2` only — no transport case, so nothing below applies to it |
| `scan_eq.py` | Against `stellarator2.py`. Needed `use_chunking`, which that file reads and the branch had no notion of; added as `False`, which is what it ran with |
| `desc_optimize_bfgs.py` | As above. Its `"optimizeMode": True` has no MaNTA equivalent — see below |
| `scan_eq_ambipolar.py`, `stellarator_example.py` | Against `stellarator_multichannel.py`, which is what their `st_config` describes. `scan_eq_ambipolar.py` has one loose end — see below |
| `stellarator_state.py` | `stellarator_multichannel.py`'s state accessors and parameters |

## `stellarator_multichannel.py`

The branch also rewrote `Stellarator2.py` itself, to evolve density, ion energy
and electron energy together with an ambipolar `Er`, and
`stellarator_state.py`, `scan_eq_ambipolar.py` and `stellarator_example.py` are
that rewrite's state module and its two drivers. It is here as
`stellarator_multichannel.py`, ported to `SystemSpec`.

It was produced by a **three-way merge** against the common ancestor rather than
by hand: `stellarator2.py` here and `Stellarator2.py` there are two descendants
of the same file, one carrying main's interface migration and the other the new
physics, and merging them is what keeps both. Five hunks conflicted — the two
import blocks, the constructor, and two docstrings.

The port's own change is the constructor. `nVars`, `nAux` and the boundary flags
used to be assigned in the body:

```python
MaNTA.TransportSystem.__init__(self)
self.isUpperDirichlet = True
self.isLowerDirichlet = False
...
if self.params.evolveDensity:
    self.nVars = 3
    self.nAux = 1
```

They are read-only now, derived from the `SystemSpec` passed to `__init__`, so
the shape has to be decided before the base class exists. `buildSpec(params)`
does that, and the case is `MaNTA.TransportSystem.__init__(self,
buildSpec(params))` — the same shape as `python-physics/mirror-plasma`. The spec
also names the variables, where the old interface only counted them; the names
are `Channel`'s, because `stellarator_state.StellaratorState` indexes the
solution by that enum.

**What was checked.** `buildSpec` needs only `manta`, so it was run: it
validates, and it reproduces the branch's shape exactly — `evolveDensity` on
gives 3 variables and 1 aux, off gives 1 and 0, every field Neumann below and
Dirichlet above, matching the flags above. The variable order was asserted equal
to `Channel`'s, and a stub subclass was constructed through the same
`__init__` path. Nothing else in the file was run, and cannot be.

**Why it is a separate module and not a new `stellarator2.py`.** Its parameters
are a different class — `stellarator_state.StellaratorParams` splits the single
`SourceCenter`/`SourceHeight`/`SourceWidth` into a particle and a heat source —
so a config written for one will not construct the other. `stellarator2.py` has
five consumers configured its way (`objective2.py`, `desc_optimize.py`,
`scan_eq.py`, `desc_optimize_bfgs.py`, the notebook) and none of them can be run
here to check a conversion. Promoting this file over `stellarator2.py` is a
rename plus those configs; it was not done on a guess.

**The loose end.** `objective2.py` does `from stellarator2 import
StellaratorTransport`, hardwired, so `scan_eq_ambipolar.py` — which calls
`make_objective` as well as constructing the case directly — gets the
single-channel case out of the objective. `stellarator_example.py` does not use
the objective and has no such split. The branch's own `Objective2.py` changes
(a `solveAdjoint` flag and inlining `StellaratorFun`) were **not** taken; `TODO`
records it.

`scan_eq_ambipolar.py` was left as found rather than repointed at
`stellarator2.py`'s parameter names, for the same reason `run.conf` was: the
config it asks for describes physics (a split particle and heat source, three
evolved channels) that `stellarator2.py` does not have, so translating the key
names would produce something that runs and does not mean what it says.

`optimizeMode` has no translation, because MaNTA has no early-exit gate. A sweep
pays for every steady solve it asks for. `TODO` records what a sound early exit
would need — a bound on the objective *between steady states*, not a derivative at
the initial condition.

## The monoenergetic option (`useMDKE`)

With the density fixed (`evolveDensity = False`), `useMDKE = True` -- in a
configs file, `"stellarator": {"useMDKE": True}` -- takes the neoclassical ion
heat flux from yancc's monoenergetic equation, one solve per speed-grid node,
instead of the full drift-kinetic one (`dke_sol.mdke_moments`). It keeps only
pitch-angle scattering: no energy scattering, no momentum conservation. It is
refused with `evolveDensity`, and the test fluxes ignore it.

`diagnostics/mdke_vs_dke.py` compares the two. MDKE / DKE ion heat flux at
rho = 0.5, a/LT = 2, a/Ln = 0.2, T = 10 keV, adaptive pitch grid, nx = 7:

| nu* | `eq_aux_itg` final, 45,23,23 | same, 55,33,33 | `precise_QH`, 45,23,23 | same, 55,33,33 |
|---|---|---|---|---|
| 4e-3 | 0.998 | 1.007 | 0.83 | 0.84 |
| 1e-3 | 1.002 | -- | 0.80 | 0.83 |
| 3e-4 | 0.992 | 1.002 | 0.93 | -- |

The quasisymmetric field has next to no 1/nu transport, and what is left
depends on momentum conservation. The agreement on `eq_aux_itg` is at equal
resolution, and neither grid resolves its 1/nu tail: D11 there, one speed at
E_r = 0 (`_solve_mdke_radial`), against the grid, adaptive pitch,

| na,ntheta,nzeta | D11 at nu* 1e-3 | at 1e-4 | CPU time | peak memory |
|---|---|---|---|---|
| 45,23,23 | 2.4e-4 | 2.5e-4 | | |
| 55,33,33 | 3.0e-4 | 3.7e-4 | | |
| 83,33,53 | 4.16e-4 | 1.02e-3 | 16 / 28 s | 2.9 GB |
| 175,33,53 | 4.17e-4 | 1.03e-3 | 33 / 50 s | 4.4 GB |
| 83,41,67 | 4.60e-4 | 1.66e-3 | 28 / 56 s | 3.5 GB |
| 83,53,85 | 4.83e-4 | 2.32e-3 | 63 / 96 s | 4.7 GB |
| 83,69,109 | 4.93e-4 | 2.76e-3 | 107 / 238 s | 6.4 GB |

The surface grid is the limit, not the pitch grid, adaptive or uniform (175
uniform is within 2% of adaptive), and at 1e-4 the finest one here is still not
converged. A fourth
multigrid level gains nothing on CPU at 83,69,109.

`"yancc": {"coarse_N": 4000}`, the default, sets the unknowns on the coarsest multigrid level
of each solve, for `useMDKE` only. It moves the time and the memory, not the
answer. At 175,33,53 and nu* = 1e-4, on CPU:

| coarse_N | iterations | time | dense matrices, 7 speeds |
|---|---|---|---|
| 500 | 64 | 68 s | 0.01 GB |
| 1000 | 59 | 50 s | 0.06 GB |
| 2000 | 54 | 62 s | 0.2 GB |
| 4000 | 51 | 70 s | 0.9 GB |
| 8000 (yancc's default) | 46 | 97 s | 3.6 GB |

Not timed on a GPU, where the dense solve is cheap and the yancc paper stops at
a few thousand, which is why the default is 4000; on CPU set 1000. The full equation is not affected:
it keeps yancc's 8000, but for one matrix over all speeds and species.

What that does to the flux: the monoenergetic ion heat flux at nu* = 4e-3, the
gradients above, nx = 7, relative to 83,69,109 (W7-X is DESC's example, from its
three fastest speeds), and D11 at x = 2.53, which carries about 63% of it:

| na,ntheta,nzeta | Q, `eq_aux_itg` | Q, W7-X | D11, `eq_aux_itg` |
|---|---|---|---|
| 55,33,33 | -80% | -66% | -83% |
| 181,97,31 | -81% | -- | -84% |
| 83,41,67 | -34% | -26% | -33% |
| 83,31,81 | -- | -21% | -25% |
| 201,31,81 | -22% | -21% | -22% |
| 83,53,85 | -13% | -11% | -13% |
| 83,31,121 | -- | -10% | -12% |
| 83,41,109 | -- | -- | -5% |

The last refinement still added 16% and 12% to Q, so these are lower bounds on
the error. nzeta is what the coarse grids are short of. 201,31,81 and 181,97,31
are the W7-X grids of the yancc paper (Conlin & Landreman 2026); the first is
within 1.3% of 83,69,109 at the lowest collisionality scanned there,
nu_D/v = 1e-4 / m, but the flux here comes from 2e-6 to 2e-5. The stages of
`eq_aux_itg_mdke` in `paper/configs.py` run at 83,33,54 and 83,41,109.

On CPU at 45,7,17,17 the option costs about half the full solve, in time and in
memory, for the flux and for its gradient.

## The NN ITG heat flux (`itg_wrapper.py`)

`useITGProxy = true` adds the ion heat flux predicted by DESC's `NNITGProxy`
(Landreman et al. 2025, a CNN ensemble trained on GX) to the neoclassical one.
It needs DESC's `cj/itg-proxy` branch, `torch` (only to read the `.pth`
weights) and the itg-proxy demo's `neural_networks/` data (`ITG_MODEL_DIR`).

The proxy is declared and built once; a builder then turns any `params` into
a flux with `compute_dke_sol`'s signature:

```python
obj = build_itg_proxy(eq, rho_table, ensemble_dir=..., ensemble_csv=...)  # jitted build
builder = ITGFluxBuilder(obj)
itg = builder(params)                         # traceable in params, jitted
st = StellaratorTransport(config, yancc_wrapper, itg=itg)
```

The network's geometry inputs depend only on `(eq, rho)` and are tabulated on
`rho_table`; the gradients `a/LT`, `a/Ln` enter at the last layers, so the
per-node evaluation is cheap. The transported flux is normalised as
`compute_dke_sol` normalises yancc's, with gyro-Bohm at `PlasmaConstants`'
`B0` and `a`, which makes it `ITGScale * Q * n T^(5/2) / sqrt(2) * V'` --
large, hence `ITGScale` (default 1; the driver uses 1e-2).

In `objective.py` the `ITGFlux` is passed as a fourth element of `tree_in`,
and `StellaratorAdjointProblem` carries each node's geometry signals as spatial
adjoint parameters, so the DESC gradient includes the ITG geometry
sensitivity. `ObjectiveFromUserWithParams` is `ObjectiveFromUser` with `params`
passed to the function as a third argument, which the builder needs; the
driver switches to it when `useITGProxy` is set.

Checks, all under `TEST_STELLARATOR=true`:

| | what it checks |
|---|---|
| `diagnostics/itg_check.py` | the bare ensemble on the table reproduces `NNITGProxy.compute`; interpolation between table points; units; the `compute_dke_sol` signature through `vmap_batched`; Jacobians; floor; no retrace on a new equilibrium; `d/d(params)` through the builder |
| `diagnostics/fd_check_objective.py` | the objective's gradient, and with `--pressure --bootstrap` the consistency rows', against central differences in DESC's data; `--evolve-density --source-scalars --objective HeatingPower` is the aux-power case |
| `diagnostics/fd_check_itg.py --mode params` | the ITG adjoint columns: fields fixed, builder `params` perturbed, JVP against central differences |
| `diagnostics/fd_check_itg.py --mode proximal` | the same objective inside `ProximalProjection` over `ForceBalance`, as `scan_eq_ambipolar.py` uses it |

The network is piecewise smooth in its geometry inputs (max pooling), so
finite differences there need relative steps of 1e-5 or below to agree with the
gradient; it is smooth in the gradients, which is what the state Jacobian uses.

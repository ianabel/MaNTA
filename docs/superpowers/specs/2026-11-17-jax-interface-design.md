# The JAX interface: compile each quantity once, evaluate it once

**Status:** built, on `docs/jax-interface-design` (2026-11-17) and, for proposal 5
and the ahead-of-time half of 6, on 2026-12-28. The one part left out is in "What
was built" below, with its reason. Written at the user's request after the
mirror-physics case's compile cost was cut by doing inside the case what this
document proposes for `manta.jax` itself.

## What was built

| proposal | state | where |
|---|---|---|
| 1. whole-vector `physics` | built | `vectorized.py`: `_physics_v`, `_jacobian_v`, `_jacobian` (cached on inputs and `params`) |
| 2. batched scalar coupling | superseded on `main`, see below | `Matrices.cpp`'s `dSources_dScalars_Mat` reads the `Scalars` block of the batched source derivative; `manta.jax` fills it in both forms |
| 3. scalars as one vector | the vector built; "the physics in hand" not | `scalars.py`: `scalars`, `_scalars_values`, one `jacrev` |
| 4. jitted initial hooks | built | `hooks.py`, both bases' `__init_subclass__` |
| 5. one batch shape | built 2026-12-28 | `vectorized.py`: `_batch_shape`, `_evaluate`; `compiling.py`: `in_one_shape` |
| 6. cache; ahead-of-time | built, ahead-of-time on 2026-12-28 | `cache.py`: `enable_compilation_cache`; `vectorized.py`: `_compile_ahead`; `compiling.py`: `compile_programs` |

**Proposal 2 was built here and superseded on `main` before this branch
merged.** This branch added a hook of its own, `ComputeSourceScalarDerivatives`,
batching dS/dmu at the physics nodes in place of a pointwise
`dSources_dScalars` per node per variable. `main` reached the same end by a
shorter route: `evaluateScalarCoupling` passes the batched source derivative
it already has to `dSources_dScalars_Mat`, which reads dS/dmu from that
record's per-point `Scalars` block and falls back to the pointwise hook only
when a case left the block empty. That costs no physics call at all, where this
branch's hook costs one batched call, and it fixed the same two faults: the
basis-node branch built its states from `DGSoln::evalOnNode`, so a case reading
`State::geom` there read past the end of an empty vector, and a Python case
paid a round trip per node per variable. So the hook, its `EvaluationEntry`,
its trampoline and its tests were dropped in the merge, and nothing of
proposal 2 is in the merged branch; `manta.jax` fills the `Scalars` block
instead, which for the vector form is a slice of the one Jacobian and needs no
code of its own.

**Two corrections to the proposals as first written.**

- **There is no default `physics` built from the per-index hooks.** Stacking
  `sigma`, `source` and `aux` by index would trace a `lax.switch`-based case's
  every branch once per channel, which is worse than today, not "no worse". A
  case that does not define `physics` keeps the per-index path unchanged. Its
  scalar coupling is batched too, from the `dSources` program it already
  compiles, by way of the `Scalars` block above.
- **"The physics in hand" for the scalar constraints is not built.** Handing
  `scalars` the evaluated sources would spare a case writing them twice. It
  would not spare compiling them twice, because the scalar hooks are separate
  calls from the solver and their program traces the physics again either way.
  The saving is in the case's code, not in compile time.

**Proposals 5 and 6, as built (2026-12-28).** Measured on mirror-physics's GF1
case with its hooks put back to the base class's, 12 cells at k = 3, on a shared
machine:

- **The second shape was mostly not a second point count.** The initial condition
  has been on the physics nodes since this was written. What compiled the values
  twice was its missing `du/dt`, a different set of inputs; it is now zeros. A case
  reading `VariableDot` without asking whether it was there used to fail at that
  call, and no longer does.
- **A larger batch is split, not padded to.** The estimate's enriched nodes
  outnumber the residual's, and padding every residual up to them would be the
  wrong way round.
- **A batch visited on every residual keeps its shape.** A second Jacobian shape
  costs about 7 s once; padding 24 points to 48 costs 84 ms on every call. They
  break even near 85 calls, which `tauUpdate = "Residual"` passes within a few
  Jacobian builds.
- **Compiling ahead is worth having for running the compiles side by side**, not for
  moving them: four programs took 14.4 s in turn and 9.2 s together (means of two).
- **Both together**, with `TauKappa = "Face"` and `tauUpdate = "JacobianBuild"`:
  two Jacobian programs became one, and 23.5 s to the first Jacobian build became
  17.3 s (one run each).
- **The parameters became an argument of the programs.** They were read off the
  static `self`, so a driver that replaced them went on getting the old physics.

**Checked:** `python/Tests/test_jax_physics_vector.py` holds the two forms to
round-off hook by hook, the batched coupling to the pointwise one, the
Jacobian to one evaluation for the three hooks on a state, and the jitted
hooks to one compile. `test_jax_scalars.py` runs the full solve and adjoint
gradient through `physics`, and through `physics` with `scalars`, against the
hand-written oracle, with and without spatial parameters and superconvergence.

## Why

A JAX case pays for compilation on every run.

**Mirror-physics's GF1 case**, on `main`'s `manta.jax`, measured from the start
to the end of its first steady-state continuation step:

- 113 compiled programs, 154k HLO lines;
- 120 s of XLA compile time;
- 266 s in all, and 1.59 GB at peak, almost all of it XLA.

The case's state is about 300 unknowns.

**The size comes from the interface, not from the physics.** The same case,
restructured inside itself to evaluate its physics once per point and to take
one Jacobian, compiles 119k lines in 63 s and reaches the same point in 102 s
at 1.27 GB. The program shrank even though, in the same change, it gained a
field-line solve at every point that `main` does not have.

The measurements, and the tool that made them (`tools/compile_cost.py`: one
continuation step under `JAX_LOG_COMPILES` and an XLA dump), are in the
mirror-physics repository, `notes/2026-11-17-compile-cost.md`.

**What is left after that restructuring is `manta.jax`'s:**

| program | HLO lines | what calls it |
|---|---|---|
| the case's values | 21k | `ComputePhysics` (overridden in the case) |
| the case's Jacobian | 21k | `ComputePhysicsDerivatives` (overridden) |
| `_scalar_gradients` | 17.5k | `ScalarGPrime`: the scalar constraints, which re-derive the sources they need |
| `source` (as `dSourcedstate`) | 16k | `dSources_dScalars`, called point by point |
| `InitialAuxValue` | 15k | the initial aux, point by point |
| `scalar` | 11k (4 modules) | `ScalarG`, one program per scalar index |

The physics is compiled four or five times over.

## What `manta.jax` does now, and what it costs

**1. Every hook is its own program, and each traces the whole physics.**

- `VectorizedTransportSystem` compiles `SigmaFn_v`, `Sources_v` and `AuxG_v`
  for the values, and `dSigma`, `dSources` and `AuxGPrime_v` for the
  derivatives (`vectorized.py:47-158`).
- Each takes a traced `index`, so a case writes its channels as a
  `lax.switch` (the mirror case did), and each of the six programs traces
  every channel's branch.
- `ComputeSourceTimeDerivatives` re-runs `dSources` for the `VariableDot`
  block (`vectorized.py:115`).
- On GF1, `jit_dSources` alone was 59k lines and 69 s: over half the compile.

**2. `dSources_dScalars` is point by point and compiles the physics again.**

- The solver calls it at every physics node for every variable
  (`Matrices.cpp:187`, `:221`).
- `manta.jax` serves it from `dSourcedstate = jax.jit(jax.grad(self.source))`
  (`vectorized.py:25`, `:160`).
- That is a further compiled copy of the physics, and a Python round trip
  per node per variable on every Jacobian build.

**3. The scalar constraints re-derive the physics.**

- `scalar(index, states, states_dot, integrator, t, params)` is handed raw
  states.
- A constraint that needs the sources must recompute them: the mirror case's
  voltage controller integrates the angular-momentum source in
  `TotalCurrent`.
- `ScalarG` compiles once per scalar index (four modules for four scalars).
- `_scalar_gradients` loops `jax.grad` over the scalars in Python, inside one
  program (`scalars.py:57`).

**4. Pointwise hooks run eagerly, which can mean one compile per call.**

- `InitialAuxValue` (and `InitialValue`, unless the case jits it) is abstract
  and not jitted, and the solver calls it at every point.
- Run eagerly, a `lax.scan` or `fori_loop` whose body is a closure recompiles
  on every call: JAX caches compiled scans by the function object.
- A mirror-case commit with a table lookup on that path compiled 40,914
  scans in 103 minutes without reaching the first step. On a smaller case
  it compiled 1,921 before LLVM ran out of code memory ("Failed to
  materialize symbols").
- Nothing in `manta.jax` prevents this, and nothing documents it.

**5. Each hook compiles once per batch shape.** The values and derivatives
are evaluated on point sets of two sizes, so every program above is compiled
twice: two modules each in the XLA dump.

**6. Nothing is cached between runs.** Every run recompiles from scratch,
which is a minute or two on GF1 even when nothing has changed.

**7. Per-call conversions.** Every hook converts the solver's `GlobalState`
to a `State` and back (`State.from_manta`, `to_manta`, `eqx.partition`).
That is run time rather than compile time, and is listed for completeness.

## Proposals

Ordered by what each saves for what it costs. 1-3 change the interface's
shape, 4-6 are local.

### 1. A whole-vector physics hook

The case writes one function:

```python
def physics(self, state, x, t, params) -> jnp.ndarray:
    """[fluxes (nVars), sources (nVars), aux (nAux)] at one point."""
```

**From it the base class derives everything, in two programs:**

- **The values:** `ComputePhysics` is one `jit(vmap(physics))`.
- **The derivatives:** `ComputePhysicsDerivatives` is one
  `jit(vmap(jacrev(physics)))`. Its `VariableDot` slice answers
  `ComputeSourceTimeDerivatives`, and its `Scalars` slice answers
  `dSources_dScalars` (proposal 2).
- **Reverse mode is the cheaper direction.** The inputs per point (`State`:
  variables, derivatives, fluxes, aux, scalars, rates) outnumber the outputs
  (2 nVars + nAux) by about two to one, so `jacrev` costs fewer passes than
  `jacfwd`.
- **One Jacobian serves all three hooks.** It is evaluated once per Jacobian
  build and kept until the inputs change. The solver calls the three hooks in
  sequence on the same states, so they share one evaluation.

**The per-index hooks become views of the vector.** `sigma`, `source` and
`aux` by index are the vector's components. They stay available, for the
adjoint, for tests and for anything else that wants one channel.

**Existing cases keep working.** A case that defines `sigma`, `source` and
`aux` and no `physics` gets a default `physics` that stacks them, which
compiles no worse than today. Defining `physics` is the opt-in that lets the
case compute shared quantities once.

**Mirror-physics has done this inside its case** (`MirrorPlasma.physics`,
overriding the three hooks; mirror-physics `e60fa1e`). Checked against the
switch-based version, it agreed to 2.4e-12 in all 289 snapshot arrays. The
compile went from 154k lines and 120 s to 119k lines and 63 s, and that
measurement already includes the costs of proposals 2-3 that it could not
remove.

### 2. `dSources_dScalars` in batches, from the same Jacobian

- **C++:** `dSources_dScalars_Mat` and `_StarMat` loop over points calling
  the pointwise hook. They would call a batched one when the problem provides
  it: an `EvaluationEntry`, as `ComputeSourceTimeDerivatives` already is.
- **`manta.jax`:** it serves that batched hook from proposal 1's Jacobian
  (its `Scalars` slice).
- **What it removes:** a compiled program (16k lines on GF1), and a Python
  call per node per variable on every Jacobian build.
- **Compatibility:** the pointwise hook stays the default for C++ and
  non-vectorised Python cases.

### 3. Scalar constraints as one vector, with the physics in hand

Two changes:

- **One vector, one Jacobian.** `scalars(states, states_dot, integrator, t,
  params) -> (nScalars,)`, with one `jacrev` for both blocks of
  `ScalarGPrime`. That replaces a program per scalar index and a Python loop
  of `grad`s. `scalar(index, ...)` stays, as the vector's component.
- **The physics in hand.** The base class evaluates the case's `physics` at
  the scalar nodes and passes it in, along with its `Scalars` derivative.
  Then a constraint like the voltage controller's, which integrates a source
  at zero current, reads S(I = 0) = S - I dS/dI instead of tracing the
  sources again. Its source is linear in the current, which holds for that
  controller and is what a constraint that wants this would declare.

The first change is local to `scalars.py`; the second changes `scalar`'s
signature, and is opt-in in the same way as proposal 1.

### 4. Jit the pointwise hooks, and document the closure trap

- **Jit them in the base class.** `InitialValue`, `InitialAuxValue` and
  `InitialScalarValue` are wrapped in `jax.jit` (with `self` and `index`
  static) in `VectorizedTransportSystem.__init__`, as `dInitialValue` already
  is. Then a case cannot run them eagerly by accident.
- **Document the trap.** `docs/dev/python.md` should say: a `lax.scan` or
  `fori_loop` with a closure for its body recompiles on every eager call,
  so keep such bodies module-level, or keep the call inside a jitted
  function.

Small, and it removes the failure that cost the mirror case a run.

### 5. One batch shape per hook

- **The goal:** every program compiles once instead of twice.
- **One way:** pad each evaluation to one fixed size per hook, the largest
  the plan asks for, with the padded points masked.
- **The other:** make the plan's evaluation kinds share a point set.
- **The cost:** padding adds work in proportion to the size difference,
  which for GF1's two shapes is small.

### 6. A persistent compilation cache, and ahead-of-time compilation

- **Opt into JAX's persistent cache.** Set `jax_compilation_cache_dir`, with
  a minimum compile time to cache, from a config key or an environment
  variable, under the build or the user's cache directory. That cuts a rerun
  of unchanged code to loading.
- **Compile ahead of time.** Once the evaluation plan is known (in
  `prepareEvaluation`), `lower().compile()` the hooks for its shapes. The
  compile then happens, and can be reported, before IDA starts, rather than
  inside the first residual.

Neither reduces the first run's peak memory.

## How to tell it worked

- **Bit for bit.** A case's outputs must not change. For proposals 1-3 the
  check is the per-index path against the vector path at fixed states, as
  mirror-physics's `tools/snapshot.py` does: every flux, source, aux,
  derivative and scalar hook, to round-off.
- **Compile cost.** Port `compile_cost.py` into `tools/` as a benchmark.
  Record the program count, HLO lines, XLA time and peak memory for the
  in-tree JAX cases, and for one out-of-tree case, before and after each
  proposal.
- **The suites.** `python_tests` covers the JAX hooks, the adjoint
  (`test_adjoint*.py`) and the scalar hooks.

## Relation to moving off JAX

The user's long-term aim is to move the physics off JAX. Proposals 1-3 are
not JAX-specific; they are about the shape of the interface:

- one evaluation of the physics per point, and one Jacobian of it;
- scalar constraints as a vector, with the physics handed to them.

A C++ physics with automatic differentiation (Enzyme, or MaNTA's autodiff
layer) is organised the same way, so these carry over. Proposals 4-6 are
JAX-specific and cheap.

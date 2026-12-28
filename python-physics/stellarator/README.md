# Stellarator transport, coupled to DESC and yancc

Neoclassical transport in a stellarator, with the transport coefficients coming
from a drift-kinetic solve (`yancc`) on an equilibrium from `desc`, and the
whole thing differentiated so the equilibrium shape can be optimised against a
transport objective.

## Status: unverified here

These scripts need `desc`, `yancc` and `interpax`, none of which are in the
project's `requirements.txt`, and the environment this repository is tested in
does not have them all. No suite here runs any of this.

Two specific things to expect:

* `run.conf` does not work. It asks for a `StellaratorTransport` case from
  `Stellarator.py`, which does not exist, and `stellarator_multichannel.py`
  defines no `registerTransportSystems()`. Use a Python driver instead.
* `stellarator_multichannel.py` needs an `XLA_FFI` build
  (`cmake -B build -DMANTA_XLA_FFI=ON`), because it uses `manta.jax.FFIRunner` to
  put the solver inside a JAX computation.

## Layout

| File | What it is |
|---|---|
| `stellarator_multichannel.py` | The transport case, on `manta.jax.FFIRunner`: density, ion energy and electron energy coupled, with an ambipolar `Er`; the ion energy alone with `evolveDensity` off |
| `stellarator_state.py` | Named accessors for its state |
| `config.py`, `constants.py`, `ion_species.py` | Its configuration, parameters and normalisations |
| `dke_sol.py`, `yancc_wrapper.py` | Drift-kinetic solves through `yancc`, wrapped as differentiable functions |
| `util.py`, `partial.py` | A chunked, sharded `vmap`, and a hashable `partial` |
| `objective.py` | The optimisation objective, a JAX function with the adjoint as its derivative |
| `desc-optimize-ambipolar.py`, `.ipynb` | The driver: build an equilibrium, optimise it against the objective |
| `desc-optimize-random.py`, `generate_random_eqs.py` | The same from random initial equilibria, and the script that makes them |
| `scan_eq_ambipolar.py` | Scan an equilibrium parameter, comparing adjoint gradients with finite differences |
| `runStellarator.py`, `make_opt_ic.py` | One transport solve, on a saved equilibrium and on one built in the script |
| `make_source_height.py` | Fit Gaussian sources to the fluxes of given profiles |
| `desc_qa.py` | A DESC-only quasisymmetry optimisation |
| `compare_result.py`, `clear_cache.py` | Plot results; clear JAX's compilation cache |
| `yancc_gpu_test.py` | Compares the case's fluxes across `yancc` resolutions |
| `paper/` | Configurations and scripts for a paper |

## `stellarator_multichannel.py`

This is a port to `SystemSpec` of `Stellarator2.py` from `origin/optimize-mode`,
a branch which forked at `9af1105` (2026-07-27). It was produced by a **three-way
merge** against the common ancestor rather than by hand, which is what keeps both
main's interface migration and the branch's physics. The single-channel
`stellarator.py` and `stellarator2.py` it grew out of, and their drivers, were
removed in `c00eb8e`; the module docstrings still mention them.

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

**What was checked at the port.** `buildSpec` needs only `manta`, so it was run: it
validates, and it reproduces the branch's shape exactly — `evolveDensity` on
gives 3 variables and 1 aux, off gives 1 and 0, every field Neumann below and
Dirichlet above, matching the flags above. The variable order was asserted equal
to `Channel`'s, and a stub subclass was constructed through the same
`__init__` path. Nothing else in the file was run then.

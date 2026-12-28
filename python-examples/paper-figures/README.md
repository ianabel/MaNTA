# Scripts behind the paper's tables and figure

The Park, Jardin and Shestakov `benchmark.py` files under `../` produce most of Section 6 of
`paper/main.tex` on their own. These do the rest, and all of them import
the examples' own cases rather than restating them:

| script | what it produces |
|---|---|
| `steady_modes.py` | `tab:steady` -- visits per point by `SteadyStateSolver` and `NewtonJacobianReuse`, on all three benchmarks at Park 4 cells, Jardin and Shestakov 10, all `k = 3`, with each row's error against the closed form and against the converged discrete solution |
| `park_fig.py` / `park_fig_ptc.py` | the cost/accuracy sweep for `fig:park`, time-marched and by continuation, over 4/6/10/20 cells at `k = 2..6` |
| `plot_park.py` | draws `paper/figures/park-frontier.pdf` from the two JSON files |
| `degree_loop.py` | Appendix C.2: the degree loop on `AdjointPoster` at six cells for four choices of `tau`, each level's estimate against the error from the closed form -- `tab:degree-loop`, `tab:degree-tau`, and `paper/figures/degree-loop.pdf`. A compiled case, so it runs the executable: `MANTA=$BUILD_DIR/MaNTA python3 degree_loop.py` |
| `adjoint_checks.py` | the adjoint's accuracy against the closed form and against central differences (Section 6, `sec:adjoint-results`), and `tab:corrected` -- the raw and corrected objective after solves stopped by each test, with their sweeps |
| `shestakov_wall_zero.py` | `sec:shestakov`'s direct steady solve at `u_b = 0` from the wall-matched start, by Newton and continuation at the five resolutions, over absolute tolerances 1e-3, 1e-7, 1e-9 |
| `adaptivity.py` | the adaptivity section: a Dirichlet wall layer with a closed-form steady state, uniform against `MeshAdaptation` with and without the degree loop and with `tauScaling = "Diffusive"`; then the three benchmarks at `tab:steady`'s resolutions as the controls for the decision to grade; then Shestakov's sensitivity to the initial guess on the graded mesh and to a source `S0 (x/d)^m` |
| `sc_and_tau.py` | `tab:sc-cost`: the superconvergent option at degree `k` against the plain scheme at `k + 1`, which calls the model at the same `k + 2` points per cell, on Park and the pinch, and at equal degree on Shestakov and the wall layer; `tab:tau`: constant `tau` against `tauScaling = "Diffusive"` under each `tauUpdate`, on all five benchmarks, by `PseudoTransient` and by `Newton` |

Run them against a build's package directory:

    PYTHONPATH=$BUILD_DIR/python python3 steady_modes.py

`park_frontier.json` and `park_frontier_ptc.json` are the sweep output as of
2026-12-21, kept so the figure can be redrawn without a re-run.

**A rebuild relinks `$BUILD_DIR/python/manta/_manta*.so` in place**, so a
benchmark that is running against that build when `cmake --build` reaches the
link step dies with `ImportError: file too short`. Build first, then measure --
or measure against a build directory you are not rebuilding.

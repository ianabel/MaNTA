import jax

jax.config.update("jax_enable_x64", True)
from mirror_plasma import MirrorPlasma
from mirror_plasma import configs as config
import numpy as np

# the resolution every Fusion scan ran at (scan.py)
nCells = 25


def cheb_nodes(nCells):
    nodes = np.ndarray((nCells + 1,))
    for i in range(0, len(nodes)):
        nodes[nCells - i] = 0.5 * (1 + np.cos(i * np.pi / nCells))
    return nodes


solver_config = {
    "restart": False,
    "OutputFilename": "mirror",
    "GridPoints": cheb_nodes(nCells),
    "PolynomialDegree": 5,
    "GridSize": nCells,
    "tau": 100.0,
    "SteadyStateSolver": "TimeMarch",
    "LowerBoundary": 0.0,
    "UpperBoundary": 1.0,
    "RelativeTolerance": 1e-4,
    "AbsoluteTolerance": [1e-6],
    "MinStepSize": 1e-12,
    "delta_t": 1.0,
    "Superconvergent": True,
}

# The case to run. plot_mirror.py and compute_totals.py import CONFIG and
# solver_config from here, so they always match what was last run.
CONFIG = config.Fusion_EdgeAD

if __name__ == "__main__":
    MP = MirrorPlasma(CONFIG, solver_config=solver_config)
    # Integrated in time, not solved for steady state: the artificial diffusion's
    # start-up part decays in t and the voltage controller ramps the current, so a
    # steady solve from the initial profiles does not converge. By t = 40 the
    # current has stopped moving (< 0.02% over the last quarter).
    MP.run()

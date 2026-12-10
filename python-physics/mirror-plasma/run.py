import jax

jax.config.update("jax_enable_x64", True)
from mirror_plasma import MirrorPlasma
from mirror_plasma import configs as config
import numpy as np

nCells = 43


def cheb_nodes(nCells):
    nodes = np.ndarray((nCells + 1,))
    for i in range(0, len(nodes)):
        nodes[nCells - i] = 0.5 * (1 + np.cos(i * np.pi / nCells))
    return nodes


solver_config = {
    "restart": False,
    "OutputFilename": "mirror",
    "GridPoints": cheb_nodes(nCells),
    "PolynomialDegree": 7,
    "GridSize": nCells,
    "tau": 100.0,
    "LowerBoundary": 0.0,
    "UpperBoundary": 1.0,
    "RelativeTolerance": 1e-2,
    "AbsoluteTolerance": [1e-6],
    "MinStepSize": 1e-12,
    "delta_t": 0.1,
    "Superconvergent": True,
}

MP = MirrorPlasma(config.Fusion, solver_config=solver_config)
MP.run(20)

"""The objectives desc-optimize.py can optimise for, by name.

A configuration picks one with

    "objective": {"function": "stored_energy"}

and everything else about it comes from here: what MaNTA computes, whether
DESC minimises or maximises it, and how the plasma is held while it does.
To add one, add an entry; base_config.py checks a configuration's choice
against these keys.

    manta           MaNTA's Objective (StellaratorTransport's objectives).
    sense           "min" minimises G; "max" maximises it, by minimising 1 / G
                    (DESC squares the residual, and G > 0, so either way the
                    optimum is the same).
    source_scalars  How the plasma is held, unless the configuration sets
                    source_scalars itself. True: at a fixed operating point,
                    the source heights unknowns holding the content at the
                    targets. False: with the sources fixed at the stellarator
                    section's, the plasma going where they put it.
    label           What to call G in output and plots.

MaNTA's tauE is not here: it is W / P_fusion, not the confinement time.
"""

OBJECTIVES = {
    # the heating needed to hold a target plasma: tau_E = W / P_aux at fixed W
    "aux_power": {
        "manta": "HeatingPower",
        "sense": "min",
        "source_scalars": True,
        "label": "auxiliary heating",
    },
    "stored_energy": {
        "manta": "StoredEnergy",
        "sense": "max",
        "source_scalars": False,
        "label": "stored energy",
    },
    "fusion_power": {
        "manta": "FusionPower",
        "sense": "max",
        "source_scalars": False,
        "label": "fusion power",
    },
    "triple_product": {
        "manta": "TripleProduct",
        "sense": "max",
        "source_scalars": False,
        "label": "triple product",
    },
    # needs use_itg
    "itg_flux": {
        "manta": "ITGHeatFlux",
        "sense": "min",
        "source_scalars": False,
        "label": "ITG heat flux",
    },
}

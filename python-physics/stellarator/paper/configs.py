"""The paper's runs, for ../desc-optimize.py and ../desc-fixed-point.py,
which read this file by default. From this directory, so the outputs land
here:

    python ../desc-optimize.py <name>          # run one
    python ../desc-optimize.py --list          # what is here
    python ../desc-optimize.py <name> --show   # the resolved dict, then exit

Each entry lists only what differs from base_config.BASE (or from the entry
it "inherits"); ../base_config.py documents every key and the merge rules.
"""

import numpy as np
from numpy.polynomial import chebyshev as cheb


def _random(i):
    """Configuration A's physics (eq_aux_high_col) from random boundary i of
    random_equilibria2.h5, which ../generate_random_eqs.py writes here: one
    surface per NFP in its NFPS (2-6) at R0 = 10 m, rescaled to <B> = 5.87 T.
    The paper's figure 5 (section 5.4) shows three of them optimised."""
    return [
        # initial just to get started, use an easy initial profile to get to
        {
            "target_density": 2.0,
            "target_temperature": 0.75,
            "n0_norm": 1e19,
            "description": f"random boundary {i} at configuration A's operating point",
            "inherits": "eq_aux_high_col:0",
            "eq_in": "../random_equilibria2.h5",
            "eq_in_index": i,
            "manta_initial": {"initialTimestep": 0.1},
            "stage_from_initial_profile": True,
            "initial_profile": {
                "temperature": 1.2,
                "density": 1.0,
                # "edge_density": 0.25,
                "edge_temperature": 0.4,
            },
            "grid": {
                "nodes": 0.5 * 0.9 * (1 + cheb.chebpts2(10)),
                "tau": 1.0,
                "degree": 4,
            },
            "stellarator": {"alpha": 4.0, "ScalarsMaxNewtonStep": 1.0},
            "target_ramp_steps": 1,
            # "yancc": {"ntheta": 33, "nzeta": 33, "na": 55},
            "desc": {"free_modes": 4, "max_it": 8},
        },
        # get to real desired stored energy, perform most of the iterations
        {
            "target_density": 2.0,
            "target_temperature": 3.0,
            "n0_norm": 1e19,
            "heating_channel": "Ion",
            # "eq_in": f"eq_random{i}_all_equilibria.h5",
            # "eq_in_index": -1,
            "target_ramp_steps": 1,
            "stage_from_initial_profile": True,
            "initial_profile": {
                "temperature": 1.2,
                "density": 1.0,
                # "edge_density": 0.25,
                # "edge_temperature": 0.4,
            },
            "stellarator": {"alpha": 4.0, "ScalarsMaxNewtonStep": 0.5},
            # "stellarator": {"batch_size": 24, "nchunks": 2},
            # "manta_initial": {
            #     "NewtonJacobianReuse": 1,
            #     "rampSteadyStateSolver": "Newton",
            # },
            # "yancc": {"ntheta": 33, "nzeta": 33, "na": 55},
            # "desc": {"free_modes": 8, "max_it": 8},
        },
        # self consistency
        {
            # "target_density": 2.0,
            # "target_temperature": 5.0,
            "pressure_consistency": {
                "enabled": True,
                "weight": 1.0,
                "beta_error_tol": 1e-3,
            },
            "bootstrap_consistency": {"enabled": True, "weight": 1.0},
            "yancc": {"ntheta": 33, "nzeta": 33, "na": 55},
            "stellarator": {"ScalarsMaxNewtonStep": None},
            "desc": {"free_modes": 8, "max_it": 2},
        },
    ]


CONFIGS = {
    # random_equilibria2.h5 holds one per NFP in generate_random_eqs.py's
    # NFPS = (2, 3, 4, 5, 6): eq_random<i> is NFP = NFPS[i]
    **{f"eq_random{i}": _random(i) for i in range(5)},
    "W7-X_scan": {
        "description": "NBI-heated ions at n = 5, T = 3 from the default surface",
        "eq_in": "W7-X",
        "target_density": 1.0,
        "target_temperature": 3.0,
        "heating_channel": "Ion",
        "target_ramp_steps": 1,
        "initial_profile": {
            "temperature": 1.2,
        },
        "grid": {
            "nodes": 0.5 * 0.9 * (1 + cheb.chebpts2(10)),
        },
    },
    "eq_aux_high_col": [
        {
            "description": "NBI-heated ions at n = 5, T = 3 from the default surface",
            "target_density": 10.0,
            "target_temperature": 3.0,
            "heating_channel": "Ion",
            "target_ramp_steps": 1,
            "initial_profile": {
                "temperature": 1.2,
            },
            "grid": {
                "nodes": 0.5 * 0.9 * (1 + cheb.chebpts2(10)),
            },
        },
        {
            "yancc": {"ntheta": 33, "nzeta": 33, "na": 55},
            "desc": {"free_modes": 8, "max_it": 10},
            "stellarator": {"batch_size": 16, "nchunks": 3},
            "pressure_consistency": {
                "enabled": True,
                "weight": 1.0,
                "beta_error_tol": 1e-2,
            },
            "bootstrap_consistency": {"enabled": True, "weight": 1.0},
        },
    ],
    "eq_aux": [
        # 0: eq_aux_high_col at n0 = 1e19 (n = 5e19, ten times lower), on
        # yancc's 17 x 17 surface grid
        {
            "description": "eq_aux_high_col at n0 = 1e19; yancc 17x17 -> 33x53 -> consistent",
            "inherits": "eq_aux_high_col:0",
            "target_density": 5.0,
            "target_temperature": 3.0,
            "n0_norm": 1e19,
            "yancc": {"ntheta": 17, "nzeta": 17},
            # "stellarator": {"batch_size": 24, "nchunks": 2},
            "desc": {"max_it": 20},
            "initial_profile": {
                "temperature": 0.25,
                # "edge_density": 0.1,
                # "edge_temperature": 0.4,
            },
            "target_ramp_steps": 3,
            "grid": {
                "nodes": 0.5 * 0.9 * (1 + cheb.chebpts2(10)),
            },
        },
        # 1: continues stage 0 on the 33 x 53 surface grid
        # needs to run on multiple nodes, but we can use a higher batch size
        {
            "yancc": {"ntheta": 33, "nzeta": 33, "na": 55},
            "desc": {"free_modes": 8, "max_it": 10},
            "stellarator": {"batch_size": 24, "nchunks": 2},
            "pressure_consistency": {
                "enabled": True,
                "weight": 1.0,
                "beta_error_tol": 1e-3,
            },
            "bootstrap_consistency": {"enabled": True, "weight": 1.0},
        },
        # final iterations at high resolution
        {
            "yancc": {"ntheta": 33, "nzeta": 53, "na": 55},
            "desc": {"max_it": 5},
        },
    ],
    "eq_aux_low_col_sc": {
        "description": "NBI-heated ions at n = 5, T = 3 from the default surface",
        "target_density": 5.0,
        "target_temperature": 3.0,
        "heating_channel": "Ion",
        "yancc": {"ntheta": 33, "nzeta": 53},
        "desc": {"free_modes": 8, "max_it": 20},
        "stellarator": {"batch_size": 16, "nchunks": 3},
        "pressure_consistency": {
            "enabled": False,
            "weight": 1.0,
            "beta_error_tol": 1e-3,
        },
        "bootstrap_consistency": {"enabled": False, "weight": 1.0},
    },
    "eq_aux_itg": [
        {
            "description": "ITG on, density fixed, T = 10 keV; under the test flux",
            "evolve_density": False,
            "test_flux": False,
            "use_itg": True,
            "pressure_consistency": {"enabled": True, "beta_error_tol": 1e-2},
            "target_temperature": 10.0,
            # "grid": {"npoints": 9, "atol": 1e-4},
            "grid": {"nodes": 0.5 * 0.9 * (1 + cheb.chebpts2(10)), "tau": 100.0},
            # straight to the target, no intermediate rungs
            "target_ramp_steps": 1,
            # the fixed density profile: 1e20 on the axis, a quarter at the edge
            "desc": {"free_modes": 4, "max_it": 20},
            "stellarator": {
                "NBIWidth": 0.15,
                "alpha": 6.0,
                "n0": 1.0,
                "EdgeDensity": 0.5,
            },
            "yancc": {
                "ntheta": 23,
                "nzeta": 23,
            },
            "objective": {
                "manta_chunk_fraction": 0.5,
            },
        },
        {
            "yancc": {"ntheta": 33, "nzeta": 33, "na": 55},
            "desc": {"free_modes": 8, "max_it": 10},
        },
        # takes about 3hr
        {
            "desc": {"free_modes": 8, "max_it": 4},
            "yancc": {"ntheta": 33, "nzeta": 53, "na": 83},
        },
    ],
    # eq_aux_itg with the monoenergetic equation, on surface grids the full one
    # cannot afford. On eq_aux_itg's result, at the speed that carries most of the
    # heat flux, D11 is 5% below 69 x 109 at 41 x 109, and 33% below at 41 x 67;
    # more pitch points gain little (README.md)
    #
    "eq_aux_itg_mdke": [
        {
            "inherits": "eq_aux_itg:0",
            "description": "eq_aux_itg with the monoenergetic flux (useMDKE)",
            "stellarator": {"batch_size": 24, "nchunks": 2, "useMDKE": True},
            "yancc": {
                "ntheta": 33,
                "nzeta": 55,
                "na": 83,
                "nx": 5,
            },
            "desc": {"free_modes": 8, "max_it": 5},
        },
        {
            "yancc": {"ntheta": 41, "nzeta": 109},
        },
    ],
    "eq_aux_itg_mdke2": [
        {
            "inherits": "eq_aux_itg:0",
            "description": "eq_aux_itg with the monoenergetic flux (useMDKE)",
            "stellarator": {"batch_size": 24, "nchunks": 2, "useMDKE": True},
            "yancc": {
                "ntheta": 17,
                "nzeta": 17,
                "na": 45,
                "nx": 5,
            },
            # "surface": {"model": "qp"},
            "desc": {"free_modes": 4, "max_it": 20},
        },
        {
            "description": "eq_aux_itg with the monoenergetic flux (useMDKE)",
            "stellarator": {"batch_size": 24, "nchunks": 2, "useMDKE": True},
            "yancc": {
                "ntheta": 33,
                "nzeta": 43,
                "na": 55,
                "nx": 5,
            },
            # "surface": {"model": "qp"},
            "desc": {"free_modes": 4, "max_it": 5},
        },
        {
            "description": "eq_aux_itg with the monoenergetic flux (useMDKE)",
            "stellarator": {"batch_size": 24, "nchunks": 2, "useMDKE": True},
            "yancc": {
                "ntheta": 33,
                "nzeta": 43,
                "na": 55,
                "nx": 5,
            },
            # "surface": {"model": "qp"},
            "desc": {"free_modes": 8, "max_it": 5},
        },
        {
            "description": "eq_aux_itg with the monoenergetic flux (useMDKE)",
            "stellarator": {"batch_size": 24, "nchunks": 2, "useMDKE": True},
            "yancc": {
                "ntheta": 33,
                "nzeta": 55,
                "na": 83,
                "nx": 5,
            },
            # "surface": {"model": "qp"},
            "desc": {"free_modes": 8, "max_it": 5},
        },
        {
            "yancc": {"ntheta": 41, "nzeta": 109},
        },
    ],
    "eq_aux_mdke": [
        {
            "inherits": "eq_aux_itg:0",
            "description": "eq_aux_itg with the monoenergetic flux (useMDKE)",
            "stellarator": {"batch_size": 16, "nchunks": 3, "useMDKE": True},
            "yancc": {"ntheta": 33, "nzeta": 33, "na": 53, "nx": 5},
            "desc": {"free_modes": 8, "max_it": 10},
            "use_itg": True,
        },
        {
            "yancc": {"ntheta": 41, "nzeta": 109},
        },
    ],
    "eq_aux_itg_test": {
        "description": "ITG on, density fixed, T = 10 keV; under the test flux",
        "test_flux": True,
        # a tenth of the default, so the ITG term carries the heat and sets
        # the profile; at 0.25 the profile barely moved over the optimisation
        "test_flux_D": 0.01,
        "evolve_density": False,
        "use_itg": True,
        "pressure_consistency": {"enabled": True, "beta_error_tol": 1e-2},
        "target_temperature": 10.0,
        "grid": {"npoints": 6, "atol": 1e-4},
        "itg_field_lines": 8,
        # straight to the target, no intermediate rungs
        "target_ramp_steps": 4,
        # the fixed density profile: 1e20 on the axis, half at the edge. A
        # quarter made a/Ln ~ a/LT outside rho 0.6 (20 at the edge, outside
        # the network's training box), which stabilised the ITG
        "stellarator": {"alpha": 6.0, "n0": 1.0, "EdgeDensity": 0.5},
        # the fixed density profile: 1e20 on the axis, a quarter at the edge
        "yancc": {
            "ntheta": 17,
            "nzeta": 17,
        },
        # iota held above 0.3, as desc-optimize-itg-flux.py does
        "objective": {
            "manta_chunk_fraction": 0.2,
            "iota_bounds": (0.25, None),
            "iota_weight": 100.0,
        },
    },
    "eq_aux_itg_test_eps": {
        "description": "ITG on, density fixed, T = 10 keV; under the test flux",
        "test_flux": True,
        "eq_in": "precise_QH",
        # a tenth of the default, so the ITG term carries the heat and sets
        # the profile; at 0.25 the profile barely moved over the optimisation
        "test_flux_D": 0.01,
        "evolve_density": False,
        "use_itg": True,
        "itg_gate_width": 0.05,
        "pressure_consistency": {"enabled": True, "beta_error_tol": 1e-2},
        "target_temperature": 10.0,
        "grid": {"npoints": 6, "atol": 1e-4},
        # straight to the target, no intermediate rungs
        "target_ramp_steps": 4,
        # the fixed density profile: 1e20 on the axis, half at the edge. A
        # quarter made a/Ln ~ a/LT outside rho 0.6 (20 at the edge, outside
        # the network's training box), which stabilised the ITG
        "stellarator": {"alpha": 6.0, "n0": 1.0, "EdgeDensity": 0.5},
        # the fixed density profile: 1e20 on the axis, a quarter at the edge
        "yancc": {
            "ntheta": 17,
            "nzeta": 17,
        },
        # iota held above 0.3, as desc-optimize-itg-flux.py does
        "objective": {
            "manta_chunk_fraction": 0.2,
            "iota_bounds": (0.25, None),
            "iota_weight": 100.0,
            "ripple_bounds": (None, 6e-3),
        },
    },
    "eq_aux_itg_rs": [
        {
            "description": "ITG on, density fixed, T = 10 keV; under the test flux",
            "evolve_density": False,
            "test_flux": False,
            "use_itg": True,
            "eq_in": "eq_aux_all_equilibria.h5",
            "eq_in_index": -1,
            "pressure_consistency": {"enabled": True, "beta_error_tol": 1e-2},
            "target_temperature": 10.0,
            # "grid": {"npoints": 9, "atol": 1e-4},
            "grid": {"nodes": 0.5 * 0.9 * (1 + cheb.chebpts2(10)), "tau": 100.0},
            # straight to the target, no intermediate rungs
            "target_ramp_steps": 1,
            # the fixed density profile: 1e20 on the axis, a quarter at the edge
            "desc": {"free_modes": 6, "max_it": 10, "initial_trust_radius": 0.04},
            "stellarator": {
                "NBIWidth": 0.15,
                "alpha": 6.0,
                "n0": 1.0,
                "EdgeDensity": 0.5,
                # "ScalarsMaxNewtonStep": 1.0,
            },
            "yancc": {"ntheta": 33, "nzeta": 33, "na": 55},
            # "yancc": {
            #     "ntheta": 33,
            #     "nzeta": 33,
            # },
            "objective": {
                "manta_chunk_fraction": 0.5,
            },
        },
        {
            "yancc": {"ntheta": 33, "nzeta": 33, "na": 55},
            "desc": {"free_modes": 8, "max_it": 4},
        },
        # takes about 3hr
        {
            "desc": {"free_modes": 8, "max_it": 4},
            "yancc": {"ntheta": 33, "nzeta": 53, "na": 83},
        },
    ],
    "eq_aux_itg_qh": [
        {
            "description": "ITG on, density fixed, T = 10 keV; under the test flux",
            "evolve_density": False,
            "test_flux": False,
            "use_itg": True,
            "eq_in": "ARIES-CS",
            "pressure_consistency": {"enabled": True, "beta_error_tol": 1e-2},
            "target_temperature": 10.0,
            # "grid": {"npoints": 9, "atol": 1e-4},
            "grid": {"nodes": 0.5 * 0.9 * (1 + cheb.chebpts2(10)), "tau": 100.0},
            # straight to the target, no intermediate rungs
            "target_ramp_steps": 1,
            # the fixed density profile: 1e20 on the axis, a quarter at the edge
            "desc": {"free_modes": 6, "max_it": 10, "initial_trust_radius": 0.04},
            "stellarator": {
                "NBIWidth": 0.15,
                "alpha": 6.0,
                "n0": 1.0,
                "EdgeDensity": 0.5,
                # "ScalarsMaxNewtonStep": 1.0,
            },
            "yancc": {"ntheta": 33, "nzeta": 33, "na": 55},
            # "yancc": {
            #     "ntheta": 33,
            #     "nzeta": 33,
            # },
            "objective": {
                "manta_chunk_fraction": 0.5,
            },
        },
        {
            "yancc": {"ntheta": 33, "nzeta": 33, "na": 55},
            "desc": {"free_modes": 8, "max_it": 4},
        },
        # takes about 3hr
        {
            "desc": {"free_modes": 8, "max_it": 4},
            "yancc": {"ntheta": 33, "nzeta": 53, "na": 83},
        },
    ],
    "eq_aux_itg_qh_test": [
        {
            "description": "ITG on, density fixed, T = 10 keV; under the test flux",
            "evolve_density": False,
            "test_flux": True,
            "use_itg": True,
            "eq_in": "precise_QH",
            "pressure_consistency": {"enabled": True, "beta_error_tol": 1e-2},
            "target_temperature": 10.0,
            # "grid": {"npoints": 9, "atol": 1e-4},
            "grid": {"nodes": 0.5 * 0.9 * (1 + cheb.chebpts2(10)), "tau": 100.0},
            # straight to the target, no intermediate rungs
            "target_ramp_steps": 1,
            # the fixed density profile: 1e20 on the axis, a quarter at the edge
            "desc": {"free_modes": 6, "max_it": 20},
            "stellarator": {
                "NBIWidth": 0.15,
                "alpha": 6.0,
                "n0": 1.0,
                "EdgeDensity": 0.5,
                "ScalarsMaxNewtonStep": 1.0,
            },
            "yancc": {
                "ntheta": 23,
                "nzeta": 23,
            },
            "objective": {
                "manta_chunk_fraction": 0.5,
                "bmax_enabled": True,
                # optional; these are the defaults
                "bmax_ratio": 1.2,  # |B| <= 1.2 * B0 on the LCFS
                "bmax_weight": 100.0,
                "mirror_ratio_bounds": None,
                # the test flux cannot see the neoclassical cost: without this
                # the ITG pulled eps_eff from ~1e-4 to 3.5e-2; hold it at W7-X's
                "ripple_bounds": (None, 6e-3),
            },
        },
        {
            "test_flux": False,
            "yancc": {"ntheta": 33, "nzeta": 33, "na": 55},
            "desc": {"free_modes": 8, "max_it": 5},
            "stellarator": {
                "NBIWidth": 0.15,
                "alpha": 6.0,
                "n0": 1.0,
                "EdgeDensity": 0.5,
                "ScalarsMaxNewtonStep": None,
            },
            "objective": {
                "manta_chunk_fraction": 0.5,
                "bmax_enabled": True,
                # optional; these are the defaults
                "bmax_ratio": 1.2,  # |B| <= 1.2 * B0 on the LCFS
                "bmax_weight": 100.0,
                "mirror_ratio_bounds": None,
                # the test flux cannot see the neoclassical cost: without this
                # the ITG pulled eps_eff from ~1e-4 to 3.5e-2; hold it at W7-X's
                "ripple_bounds": None,
            },
        },
        # takes about 3hr
        {
            "desc": {"free_modes": 8, "max_it": 4},
            "yancc": {"ntheta": 33, "nzeta": 53, "na": 83},
        },
    ],
}

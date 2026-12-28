"""The defaults and the rules behind the named runs in a configs file.

The runs live in a configs file of their own, beside the study they belong
to: paper/configs.py unless the command line's --configs names another (or
use_configs does). A run of desc-optimize.py (or desc-fixed-point.py) is BASE
with its entry in that file's CONFIGS
merged over it, section by section: an entry names only what differs, so

    "my_run": {"inherits": "eq_aux_high_col", "target_density": 3.0,
               "desc": {"max_it": 40}}

changes the density and the iteration count and keeps every other DESC
setting. An entry may start from another entry instead of BASE with
"inherits": "<name>". An entry may also be a list of stages -- a run continued with a
change, such as a finer yancc grid:

    "my_scan": [
        {"inherits": "eq_aux_high_col"},
        {"yancc": {"ntheta": 33, "nzeta": 43}},
    ]

run as "my_scan 1" (or "my_scan:1"). Stage k is stage 0 with stages 1..k
merged over it in turn; every stage shares the entry's eq_name, and each
after the first appends onto the one before (set "append": False in a stage
to start it afresh instead). Another entry can start from a stage with
"inherits": "my_scan:1". A key BASE does not have is an error -- a typo should
not quietly run a 20-iteration optimisation with the default -- except inside
the free-form sections in OPEN_SECTIONS, which are handed on to MaNTA or DESC
as they stand and may add keys of their own.

The configuration's name is also the run's name: outputs are
stellarator_opt<name>*, <name>_all_equilibria.h5, <name>_<function>_history.npy,
<name>_config.json and figs/<name>*, unless "eq_name" says otherwise. So
--append on a name picks up where that name's last run stopped.

What the runner derives rather than reads: the grid nodes (from "grid"),
OutputFilename / RestartFile, the normalisation's field and length (from the
initial equilibrium), the initial profile's axis and edge values (from the
targets times "initial_profile"; with the density fixed, its profile is
stellarator.n0 and stellarator.EdgeDensity as given), and the objective's scale P0 (the initial
solve's heating power).

A change here changes every run that does not override it: a new study
belongs in a configs file.
"""

import copy
import importlib.util
import os
import sys

# what objective.function may be
from objective_configs import OBJECTIVES

BASE = {
    "description": "",
    # output prefix; None: the configuration's name
    "eq_name": None,
    # start from an equilibrium in this file (relative to where the run is
    # made); None: from "surface" below
    "eq_in": None,
    # which of eq_in's equilibria: -1 the last of a family, k the k-th (one
    # of random_equilibria.h5, say); ignored for a file holding one
    "eq_in_index": -1,
    # start from the last equilibrium of eq_name's own family (also --append)
    "append": False,
    # the analytic test flux in place of yancc (TEST_STELLARATOR; also
    # --test-flux)
    "test_flux": False,
    # the test flux's diffusivity (dke_sol.test_flux, V' D dT/drho). It
    # depends on the geometry only through V', so the optimiser can hardly
    # move it: kept large it sets the profile alone, and an ITG term beside
    # it carries little and limits nothing. Lower it for the ITG to matter.
    "test_flux_D": 0.25,
    # --- the operating point ----------------------------------------------
    # With source_scalars, the solve holds the particle and heated-channel
    # content of the initial profile fixed; these are that profile's axis
    # values (n0 units, keV). Without, the sources are the stellarator
    # section's as given, and the targets only set the initial profile (and
    # its edge values, the boundary conditions).
    # target_density only with evolve_density: with the density fixed, there
    # is no particle content to hold, and its profile is given instead as
    # stellarator.n0 (axis) and stellarator.EdgeDensity (at rho_upper).
    "target_density": None,
    "target_temperature": 3.0,
    # The initial profile, as fractions of the targets: its own axis values
    # (where the target ramp starts) and its edge values (fixed throughout).
    # The density fractions only with evolve_density.
    "initial_profile": {
        "density": 1.0,
        "temperature": 0.25,
        "edge_density": 0.25,
        "edge_temperature": 0.25,
    },
    # False: one scalar, the ion heating; the density is the fixed profile
    "evolve_density": True,
    # the source heights as unknowns, holding the content at the targets
    # (MaNTA's SourceScalars); None: as the objective's entry in
    # objective_configs.py says
    "source_scalars": None,
    # "Ion" heats with NBI, "Electron" with ECH (needs evolve_density; set
    # stellarator.ECHPower to a nonzero initial guess)
    "heating_channel": "Ion",
    # the NN ITG heat flux beside the neoclassical one
    "use_itg": False,
    # field lines the ITG flux is averaged over (itg_wrapper.itg_field_lines:
    # midpoints of the circle, +-alpha pairs when even). 4 (two pairs) is
    # coarser than 8, which is within 5% of a converged surface average, but
    # each line costs GPU memory in the Jacobian's pullback
    "itg_field_lines": 4,
    # the ITG flux is gated off with its drive, Q x^2 / (x^2 + w^2) for
    # x = a/LT > 0 and zero below (itg_wrapper.ITGFlux._Q), so the network's
    # drive-free flux cannot hold a hollow profile; 0 for none. Narrow: at
    # 0.1 the first solve of eq_aux_itg_test failed at every test_flux_D
    # tried, at 0.02 it converges and the gate acts only on reversed gradients
    "itg_gate_width": 0.02,
    # geometric steps from the initial profile's own values to the targets
    # in the initial solve; see the runner for why
    "target_ramp_steps": 3,
    # a stage that continues a run (append) starts MaNTA from the accepted
    # state, ramping to the stage's targets if they changed. True: solve
    # from the initial profile instead, with the target ramp, as a fresh
    # run's first solve -- on the stage's starting equilibrium, at its
    # targets -- replacing the accepted state. The scale r0 stays the
    # history's.
    "stage_from_initial_profile": False,
    # --- self-consistency with MaNTA inside the one eq.optimize call --------
    # DESC's pressure becomes an even power series pulled to MaNTA's at
    # MaNTA's nodes (see desc-optimize-stored-energy.py). Without
    # evolve_density MaNTA's pressure is the ion pressure alone.
    "pressure_consistency": {
        "enabled": False,
        "weight": 1.0,
        "error_metric": "beta",  # or "relative"
        "beta_error_tol": 1e-4,
    },
    # DESC's current becomes free -- a full power series with c_0 = c_1 = 0,
    # as DESC's bootstrap tutorial recommends -- started consistent with
    # MaNTA's <J.B> by initial_steps Landreman & Catto (2012) eq. C3 steps
    # (each an equilibrium solve), and a residual pulls <J.B> to MaNTA's at
    # its nodes. weight is per row, on the mismatch over MaNTA's peak |<J.B>|,
    # against the objective term's weight. Needs evolve_density.
    "bootstrap_consistency": {
        "enabled": False,
        "weight": 0.1,
        "initial_steps": 3,
        # MaNTA nodes inside this radius are left out of the current fit,
        # the <J.B> error and the objective's <J.B> rows (and the fixed-point
        # driver's). 0, all of them: the fit is to the enclosed current, to
        # which the axis nodes add almost nothing (psi_r -> 0) but I(0) = 0.
        # The 3e6 on-axis <J.B> once taken for axis noise was the old fit's,
        # to dI/drho, which let the edge cell's noise set c_2
        "rho_min": 0.0,
        # likewise MaNTA's last cell, where its <J.B> swings node to node
        # (+2e5 to -3.5e5 across the last 0.012 in rho on eq_aux_low_col)
        "exclude_edge_cell": True,
    },
    # --- fixed-point self-consistency (desc-fixed-point.py) ------------------
    # The boundary held fixed: solve MaNTA on the equilibrium, set DESC's
    # pressure and current from MaNTA's, re-solve the equilibrium, repeat.
    "fixed_point": {
        "max_iter": 10,
        # stop when MaNTA's pressure and <J.B> change by less than this
        # (L2, relative) from one iteration to the next
        "tol": 1e-3,
        # DESC's new profile = relaxation * MaNTA's + (1 - relaxation) *
        # DESC's last; below 1 if the bootstrap current, which feeds back
        # through iota, makes the iteration oscillate
        "relaxation": 1.0,
        "pressure": True,
        # None: whenever evolve_density (there is no bootstrap current
        # without it)
        "bootstrap": None,
        # Landreman & Catto current steps per iteration, each an
        # equilibrium solve
        "current_steps": 1,
    },
    # --- DESC ---------------------------------------------------------------
    "desc": {
        # L = M = N. 8, not 4: a fmintr-bfgs run at 6 ended at a 7% volume-
        # averaged force error the interior could not reduce, 1.7% at 8.
        "resolution": 8,
        # boundary modes with max(|m|, |n|) above this are fixed
        "free_modes": 4,
        # "proximal-lsq-exact" or "proximal-fmintr-bfgs"
        "optimizer": "proximal-lsq-exact",
        "max_it": 20,
        "ftol": 1e-4,
        "xtol": 1e-5,
        "gtol": 1e-6,
        # the trust region's starting radius (DESC's initial_trust_radius, in
        # the x_scale="ess" scaled variables)
        "initial_trust_radius": None,
        # the equilibrium sub-solves; the initial re-solve uses maxiter 500
        "tight_solve": dict(ftol=1e-8, xtol=1e-8, gtol=1e-8, maxiter=100),
        # before anything uses the starting equilibrium, bring its volume back
        # to the family's first equilibrium's, moving only the free boundary
        # modes. The optimisation holds the volume with a penalty, so it
        # drifts, and further with every appended stage (-0.85% after
        # eq_aux_itg_mdke's four). Skipped within "tol" (relative), as a fresh
        # start is
        "volume_stage": {"enabled": True, "tol": 1e-4, "max_it": 10},
    },
    # the starting boundary when neither eq_in nor append gives one. "model"
    # picks the shape, which reads its own parameters below; M, N, Psi, a and B
    # apply to them all
    "surface": {
        # "rotating_ellipse", "fourier" or "qp"
        "model": "fourier",
        # an ellipse making half a turn per field period, on a helical axis.
        # The edge mirror ratio is about sqrt(elongation) / aspect_ratio, less
        # what a counter-wound axis takes off: 0.14 here, to leave room under
        # mirror_ratio_bounds, with iota ~0.4
        "rotating_ellipse": {
            "aspect_ratio": 8,
            "elongation": 2,
            # the axis's helical excursion over the major radius: negative
            # winds it against the ellipse, 0 is a circular axis (0.16),
            # positive winds it with the ellipse (0.23 at 0.03)
            "axis_excursion": -0.03,
            "NFP": 4,
        },
        # the boundary's coefficients as given: a circular cross-section on a
        # helical axis, the default before rotating_ellipse. Its mirror ratio
        # is 0.24 at the edge, over mirror_ratio_bounds from the start
        "fourier": {
            "R_lmn": [1, 0.125, 0.1],
            "Z_lmn": [-0.125, -0.1],
            "modes_R": [[0, 0], [1, 0], [0, 1]],
            "modes_Z": [[-1, 0], [0, -1]],
            "NFP": 4,
        },
        # DESC's near-axis model of a quasi-poloidal boundary, the arguments
        # of FourierRZToroidalSurface.from_qp_model. mirror_ratio is only what
        # the varying cross-section makes, which is the axis's: toroidal
        # curvature adds to it outwards, so these reach 0.18 at the edge (0.1
        # reaches 0.21), and more with NFP, torsion or a smaller aspect ratio
        "qp": {
            "aspect_ratio": 10,
            "elongation": 2,
            "mirror_ratio": 0.05,
            "torsion": 0.4,
            "NFP": 4,
        },
        "M": 4,
        "N": 4,
        "Psi": 0.1,
        # rescaled to this minor radius (m) and <B> (T)
        "a": 1.7,
        "B": 5.86,
    },
    # --- the objective ------------------------------------------------------
    "objective": {
        # a key of objective_configs.OBJECTIVES, which says what MaNTA's G
        # is and whether DESC minimises or maximises it
        "function": "aux_power",
        # the MaNTA term is its residual (G, or 1 / G) over the residual at
        # the start, r0, times this: about this at the start
        "weight": 10.0,
        # a failed MaNTA solve reads as a residual of this times r0
        "failure_factor": 1e3,
        "mirror_ratio_bounds": (0.0, 0.2),
        "mirror_ratio_weight": 10.0,
        # an upper bound on |B| at every point of the LCFS, as a multiple of
        # the run's fixed normalisation field B0 (<|B|>_rms of the starting
        # equilibrium): the field the coils have to make, which the mirror
        # ratio limits only together with the depth of the wells. 1.2 is the
        # default mirror bound's: Bmax = B0 (1 + 0.2) for a field whose mean is
        # B0. Off unless bmax_enabled; it can replace or sit beside the mirror
        # term (mirror_ratio_bounds None drops that one)
        "bmax_enabled": False,
        "bmax_ratio": 1.2,
        # spread over the LCFS grid's points (divided by sqrt of their
        # number), so it does not grow with the resolution. 100, not the mirror
        # term's 10, which both ITG-only runs overshot: at 100 the default-
        # surface result's max |B|/B0 = 1.47 costs ~25, half what the MaNTA
        # term starts at (~50); at 10 it cost 0.25
        "bmax_weight": 100.0,
        # the volume is held at the starting equilibrium's
        "volume_weight": 100.0,
        # (lower, upper) on the rotational transform at yancc's surfaces, None
        # for no bound on that side; None altogether for no iota term
        "iota_bounds": None,
        "iota_weight": 100.0,
        # (lower, upper) on the effective ripple eps_eff (DESC's
        # EffectiveRipple, a bounce-averaged 1/nu measure) at ripple_rho, None
        # for no bound on that side; None altogether for no ripple term. A
        # cheap stand-in for the neoclassical cost the test flux cannot see:
        # an ITG-only run from precise_QH went from eps_eff ~1e-4 to 3.5e-2,
        # against W7-X's ~6e-3, at these settings
        "ripple_bounds": None,
        # eps_eff is absolute (~1e-2), so a residual is weight * (eps_eff -
        # bound): at 300 the ITG-only result's overshoot (3.5e-2 against a
        # 6e-3 bound) costs about what the MaNTA term starts at (10) per
        # surface; at 10 it was 0.3 and the optimiser would not have noticed
        "ripple_weight": 300.0,
        # the surfaces it is evaluated on: each is a bounce-integral sweep, so
        # keep it to a few
        "ripple_rho": (0.25, 0.5, 0.75),
        # DESC's nufft_eps for the bounce integrals. 0: no NUFFT, which is
        # what runs on a GPU -- Perlmutter's jax-finufft has no CUDA build
        # ("MLIR translation rule for primitive 'nufft2' not found for
        # platform cuda"). DESC's own default, 1e-6, is faster on a CPU with
        # jax-finufft installed
        "ripple_nufft_eps": 0.0,
        # Jacobian chunking. The geometry terms (mirror ratio, volume, iota)
        # take forward mode, jac_chunk_size tangents at a time: unchunked,
        # the iota and mirror-ratio terms push every parameter at once over
        # yancc's 3-D grid, a 27.6 GiB transpose with the ITG on (as
        # paper/desc-optimize-itg-flux.py chunked them, at 16)
        "jac_chunk_size": 16,
        # the MaNTA term, under self-consistency a vector: the fraction of
        # its rows pulled back at once. Each row is a pullback through yancc
        # and the ITG geometry: eq_aux_itg_test on CPU peaked at 21.2 GB with
        # one row, 24.8 GB with two, so ~3.6 GB a row over ~18 GB fixed (all
        # 35 rows at once would be ~140 GB), in about the same time
        "manta_chunk_fraction": 0.1,
    },
    # --- MaNTA's grid and tolerances ----------------------------------------
    "grid": {
        # the cell boundaries, by hand: increasing from 0, the last the upper
        # boundary; npoints is then unused. None: 0, then npoints - 1 evenly
        # from 0.05 to 0.99 rho_upper, then rho_upper
        "nodes": None,
        # None: the last node when nodes are given, else 0.9
        "rho_upper": None,
        "npoints": 9,
        "degree": 4,
        "tau": 10.0,
        "rtol": 1e-4,
        "atol": 1e-5,
    },
    "yancc": {
        "ntheta": 17,
        "nzeta": 17,
        "na": 45,
        "nx": 7,
        "pitch_grid": "adaptive",
        # stellarator.useMDKE only: unknowns on the multigrid's coarsest grid,
        # solved directly with one dense matrix per speed. Speed and memory,
        # not the answer: 4000 is meant for a GPU, 1000 was fastest on CPU
        # (README.md)
        "coarse_N": 8000,
    },
    # density unit (m^-3); field and length come from the initial equilibrium
    "n0_norm": 1e20,
    # --- passed through -----------------------------------------------------
    # The StellaratorConfig dict, less what the runner fills in from the
    # operating point above (n0, T0, nTarget, TTarget, EdgeDensity,
    # EdgeTemperature, evolveDensity, HeatingChannel, useITGProxy,
    # SourceScalars). With source_scalars the source heights here are the
    # unknowns' initial guesses; without, they are the sources.
    "stellarator": {
        "ParticleSourceCenter": 0.6,
        # with evolve_density, the initial guess of a scalar unknown
        "ParticleSourceHeight": 1.0,
        "ParticleSourceWidth": 0.6,
        "NBICenter": 0.0,
        # with heating_channel "Ion", the initial guess of the scalar
        "NBIPower": 400.0,
        "NBIWidth": 0.15,
        "ECHCenter": 0.0,
        # with heating_channel "Electron", the initial guess of the scalar
        "ECHPower": 0.0,
        "ECHWidth": 0.1,
        "ADCoefficient": 0.0,
        "FusionFactor": 1.0,
        "reuseF1": False,
        "useShardMap": True,
        # the monoenergetic equation for the neoclassical ion heat flux in
        # place of the full drift-kinetic one; needs evolve_density False
        "useMDKE": False,
        # print a warning wherever a yancc solve does not converge. For
        # diagnosis: the flux kernels are then compiled afresh every run
        "warnUnconverged": False,
        "alpha": 4.0,
        "ITGScale": 1.0,
        "useBatching": True,
        "batch_size": 16,
        "nchunks": 3,
    },
    # MaNTA's solver for the initial (target-ramp) solve; the runner sets
    # OutputFilename, the grid, the tolerances and the restart chain
    "manta_initial": {
        "delta_t": 1.0,
        "initialTimestep": 0.1,
        "MinStepSize": 1e-9,
        "SteadyStateTolerance": 1e-5,
        "WriteDatFile": True,
        "SteadyStateDiagnostics": True,
        "SteadyStateStepDiagnostics": True,
        "NewtonJacobianReuse": 4,
        "NewtonMaxIterations": 25,
        "MaxRejectedSteps": 10,
        "zeroFlux": True,
        "solveAdjoint": False,
        "PseudoTransientSERRate": 0.5,
        "PseudoTransientSERFloor": 2.0,
        # the SteadyStateSolver of the rungs after the first, which restart
        # from the last; None: the same as the first rung. Newton (an
        # infinite first step) has not done well from one rung to the next.
        "rampSteadyStateSolver": None,
    },
    # MaNTA's solver inside the objective; every primal restarts from the
    # last accepted state
    "manta": {
        "delta_t": 100.0,
        "initialTimestep": 1e4,
        "MinStepSize": 1e-10,
        "WriteDatFile": True,
        "NewtonJacobianReuse": 3,
        "NewtonMaxIterations": 10,
        "zeroFlux": True,
        "SteadyStateTolerance": 2e-4,
        "SteadyStateStepTolerance": 0.33,
        "SteadyStateSolver": "Newton",
        "SteadyStateDiagnostics": True,
        "MaxRejectedSteps": 1,
        "MaxContinuationSteps": 30,
        "SteadyStateStepDiagnostics": True,
        "PseudoTransientSERFloor": 2.0,
    },
}


def objective_spec(cfg):
    """OBJECTIVES' entry for the configuration's objective, with
    source_scalars resolved."""
    spec = dict(OBJECTIVES[cfg["objective"]["function"]])
    if cfg["source_scalars"] is not None:
        spec["source_scalars"] = cfg["source_scalars"]
    spec["function"] = cfg["objective"]["function"]
    return spec


# sections that take keys BASE does not list
OPEN_SECTIONS = {"stellarator", "manta_initial", "manta", "desc.tight_solve"}


def _merge(base, over, path=""):
    out = copy.deepcopy(base)
    for key, val in over.items():
        where = f"{path}.{key}" if path else key
        if key not in out and path not in OPEN_SECTIONS:
            raise KeyError(f"unknown configuration key {where!r}")
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], val, where)
        else:
            out[key] = copy.deepcopy(val)
    return out


def split_name(name):
    """ "name:k" -> ("name", k); "name" -> ("name", None)."""
    base, sep, index = name.partition(":")
    return (base, int(index)) if sep else (name, None)


def stage_count(entry):
    """How many stages an entry of CONFIGS has: None for a plain dict."""
    return len(entry) if isinstance(entry, list) else None


def split_run(spec):
    """split_name for a finished run: (name, k), k the last stage where spec
    gives none, and None for an entry without stages."""
    name, index = split_name(spec)
    n_stages = stage_count(all_configs().get(name))
    return name, n_stages - 1 if index is None and n_stages else index


# the study's runs: a file of their own, found by path (see the docstring)
DEFAULT_CONFIGS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "paper", "configs.py"
)
_configs_file = DEFAULT_CONFIGS


def use_configs(path):
    """Read the runs from the configs file at path from here on."""
    global _configs_file
    _configs_file = os.path.abspath(path)


def all_configs():
    """The configs file's CONFIGS. Loaded once and kept as the module
    "configs", so code that imports configs, or adds to its CONFIGS, sees the
    same dict."""
    mod = sys.modules.get("configs")
    if mod is None or os.path.abspath(getattr(mod, "__file__", "")) != _configs_file:
        if not os.path.exists(_configs_file):
            raise FileNotFoundError(f"no configs file {_configs_file}")
        loader_spec = importlib.util.spec_from_file_location("configs", _configs_file)
        mod = importlib.util.module_from_spec(loader_spec)
        loader_spec.loader.exec_module(mod)
        sys.modules["configs"] = mod
    return mod.CONFIGS


def get_config(name, index=None, _seen=()):
    """BASE with CONFIGS[name] (and whatever it inherits) merged over it.

    A staged entry (a list of dicts) needs index, or name given as "name:k":
    stage k is stage 0 with stages 1..k merged over it in turn. All stages
    share one eq_name, and every stage after the first continues the run
    before it (append) unless that stage sets "append" itself.
    """
    CONFIGS = all_configs()

    if index is None:
        name, index = split_name(name)
    if name not in CONFIGS:
        raise KeyError(
            f"no configuration {name!r}; there are: {', '.join(sorted(CONFIGS))}"
        )
    key = name if index is None else f"{name}:{index}"
    if key in _seen:
        raise ValueError(f"configuration {key!r} inherits from itself")
    raw = CONFIGS[name]
    n_stages = stage_count(raw)
    if n_stages is None:
        if index is not None:
            raise ValueError(f"configuration {name!r} has no stages; drop the index")
        stages = [raw]
    else:
        if index is None:
            raise ValueError(
                f"configuration {name!r} has stages 0..{n_stages - 1}; give one"
            )
        if not 0 <= index < n_stages:
            raise IndexError(
                f"configuration {name!r} has stages 0..{n_stages - 1}, not {index}"
            )
        stages = raw[: index + 1]
        for k, stage in enumerate(stages[1:], 1):
            if "inherits" in stage:
                raise ValueError(
                    f"{name}:{k}: only stage 0 may inherit; later stages build "
                    "on the stage before them"
                )

    entry = dict(stages[0])
    parent = entry.pop("inherits", None)
    cfg = get_config(parent, _seen=_seen + (key,)) if parent else BASE
    for stage in [entry, *stages[1:]]:
        cfg = _merge(cfg, stage)
    # its own name unless it says otherwise: a child does not inherit its
    # parent's, so it never writes over the parent's outputs
    cfg["eq_name"] = next(
        (s["eq_name"] for s in reversed(stages) if s.get("eq_name")), name
    )
    # nor its append, which says where this run starts, not what it is: a
    # later stage continues the stage before unless it says otherwise, and
    # anything else starts afresh unless it says otherwise
    later = index is not None and index > 0
    cfg["append"] = (
        stages[-1].get("append", True) if later else entry.get("append", False)
    )
    _check(cfg)
    return cfg


# stellarator keys the runner always sets from the operating point
RUNNER_SETS = {
    "T0",
    "TTarget",
    "EdgeTemperature",
    "nTarget",
    "evolveDensity",
    "SourceScalars",
    "HeatingChannel",
    "useITGProxy",
}
# ...and these with evolve_density; without it the config gives them
FIXED_DENSITY_KEYS = {"n0", "EdgeDensity"}


def _check(cfg):
    function = cfg["objective"]["function"]
    if function not in OBJECTIVES:
        raise ValueError(
            f"objective.function {function!r}: one of {', '.join(OBJECTIVES)}"
        )
    scalars = objective_spec(cfg)["source_scalars"]
    if function == "aux_power" and not scalars:
        raise ValueError(
            "aux_power needs source_scalars: with the sources fixed, the "
            "heating is the input NBIPower / ECHPower, a constant"
        )
    if function == "stored_energy" and scalars:
        raise ValueError(
            "stored_energy with source_scalars holds the content it would "
            "maximise fixed"
        )
    surface = cfg["surface"]
    models = ("rotating_ellipse", "fourier", "qp")
    if surface["model"] not in models:
        raise ValueError(
            f"surface.model {surface['model']!r}: one of {', '.join(models)}"
        )
    for model in ("rotating_ellipse", "qp"):
        for key in ("aspect_ratio", "elongation"):
            if not surface[model][key] > 0:
                raise ValueError(
                    f"surface.{model}.{key} {surface[model][key]!r}: positive"
                )
    # the model divides by it, so 0 would give a surface of NaNs
    if not 0 < surface["qp"]["mirror_ratio"] <= 1:
        raise ValueError(
            f"surface.qp.mirror_ratio {surface['qp']['mirror_ratio']!r}: in (0, 1]"
        )
    ib = cfg["objective"]["iota_bounds"]
    if ib is not None and (len(ib) != 2 or all(b is None for b in ib)):
        raise ValueError(
            f"objective.iota_bounds {ib!r}: (lower, upper), at most one None"
        )
    if cfg["objective"]["bmax_enabled"] and not cfg["objective"]["bmax_ratio"] > 0:
        raise ValueError(
            f"objective.bmax_ratio {
                cfg['objective']['bmax_ratio']!r
            }: positive, a multiple of B0"
        )
    rb = cfg["objective"]["ripple_bounds"]
    if rb is not None and (len(rb) != 2 or all(b is None for b in rb)):
        raise ValueError(
            f"objective.ripple_bounds {rb!r}: (lower, upper), at most one None"
        )
    rr = cfg["objective"]["ripple_rho"]
    if rb is not None and not (len(rr) > 0 and all(0 < r <= 1 for r in rr)):
        raise ValueError(f"objective.ripple_rho {rr!r}: surfaces in (0, 1]")
    if not cfg["objective"]["ripple_nufft_eps"] >= 0:
        raise ValueError(
            f"objective.ripple_nufft_eps {
                cfg['objective']['ripple_nufft_eps']!r
            }: 0 (no NUFFT) or positive"
        )
    # None first: None > 0 raises rather than reading as False
    if cfg["desc"]["initial_trust_radius"] is not None and not (
        cfg["desc"]["initial_trust_radius"] > 0
    ):
        raise ValueError(
            f"desc.initial_trust_radius {
                cfg['desc']['initial_trust_radius']!r
            }: positive"
        )
    if not isinstance(cfg["eq_in_index"], int):
        raise ValueError(f"eq_in_index {cfg['eq_in_index']!r}: an integer")
    if not cfg["test_flux_D"] > 0:
        raise ValueError(f"test_flux_D {cfg['test_flux_D']!r}: positive")
    if not cfg["itg_gate_width"] >= 0:
        raise ValueError(f"itg_gate_width {cfg['itg_gate_width']!r}: 0 or more")
    n_lines = cfg["itg_field_lines"]
    if not isinstance(n_lines, int) or n_lines < 1:
        raise ValueError(f"itg_field_lines {n_lines!r}: a positive integer")
    if function == "itg_flux" and not cfg["use_itg"]:
        raise ValueError("itg_flux needs use_itg")
    st = cfg["stellarator"]
    owned = sorted(RUNNER_SETS & set(st))
    if owned:
        raise ValueError(
            f"stellarator.{owned[0]} is set by the runner from the operating "
            "point (target_temperature, initial_profile, evolve_density, ...)"
        )
    if cfg["evolve_density"]:
        if cfg["target_density"] is None:
            raise ValueError("evolve_density needs target_density")
        given = sorted(FIXED_DENSITY_KEYS & set(st))
        if given:
            raise ValueError(
                f"stellarator.{given[0]} is set from target_density and "
                "initial_profile when the density evolves"
            )
    else:
        if cfg["target_density"] is not None:
            raise ValueError(
                "the density is fixed (evolve_density False): give its profile "
                "as stellarator.n0 and stellarator.EdgeDensity, and set "
                "target_density to None"
            )
        missing = sorted(FIXED_DENSITY_KEYS - set(st))
        if missing:
            raise ValueError(
                f"the density is fixed (evolve_density False): give "
                f"stellarator.{missing[0]}"
            )
    if st["useMDKE"] and cfg["evolve_density"]:
        raise ValueError("stellarator.useMDKE needs evolve_density False")
    if not isinstance(cfg["yancc"]["coarse_N"], int) or cfg["yancc"]["coarse_N"] < 1:
        raise ValueError(f"yancc.coarse_N {cfg['yancc']['coarse_N']!r}")
    if cfg["heating_channel"] not in ("Ion", "Electron"):
        raise ValueError(f"heating_channel {cfg['heating_channel']!r}")
    if cfg["heating_channel"] == "Electron" and not cfg["evolve_density"]:
        raise ValueError("ECH heats the electrons, which need evolve_density")
    if cfg["bootstrap_consistency"]["enabled"] and not cfg["evolve_density"]:
        raise ValueError(
            "bootstrap_consistency needs evolve_density: without electrons "
            "MaNTA carries no bootstrap current"
        )
    if cfg["fixed_point"]["bootstrap"] and not cfg["evolve_density"]:
        raise ValueError(
            "fixed_point.bootstrap needs evolve_density: without electrons "
            "MaNTA carries no bootstrap current"
        )
    if cfg["pressure_consistency"]["error_metric"] not in ("beta", "relative"):
        raise ValueError("pressure_consistency.error_metric is beta or relative")
    _resolve_grid(cfg["grid"])
    o = cfg["objective"]
    if not (isinstance(o["jac_chunk_size"], int) and o["jac_chunk_size"] >= 1):
        raise ValueError(
            f"objective.jac_chunk_size {o['jac_chunk_size']!r}: a positive integer"
        )
    if not 0 < o["manta_chunk_fraction"] <= 1:
        raise ValueError(
            f"objective.manta_chunk_fraction {o['manta_chunk_fraction']!r}: in (0, 1]"
        )
    vs = cfg["desc"]["volume_stage"]
    if not (vs["tol"] > 0 and vs["max_it"] >= 1):
        raise ValueError(f"desc.volume_stage {vs!r}: tol > 0 and max_it >= 1")
    if not 0 <= cfg["bootstrap_consistency"]["rho_min"] < cfg["grid"]["rho_upper"]:
        raise ValueError(
            f"bootstrap_consistency.rho_min "
            f"{cfg['bootstrap_consistency']['rho_min']!r}: in [0, rho_upper)"
        )


def _resolve_grid(g):
    """Check hand-given nodes and fill rho_upper in place: what the runners
    read is always a number."""
    nodes = g["nodes"]
    if nodes is None:
        if g["rho_upper"] is None:
            g["rho_upper"] = 0.9
        if g["npoints"] < 2:
            raise ValueError("grid.npoints is at least 2")
        return
    nodes = [float(x) for x in nodes]
    if len(nodes) < 2 or nodes[0] != 0.0:
        raise ValueError(f"grid.nodes {nodes}: at least two, the first 0")
    if any(b <= a for a, b in zip(nodes, nodes[1:])):
        raise ValueError(f"grid.nodes {nodes}: not strictly increasing")
    if g["rho_upper"] is None:
        g["rho_upper"] = nodes[-1]
    elif g["rho_upper"] != nodes[-1]:
        raise ValueError(
            f"grid.nodes ends at {nodes[-1]} but grid.rho_upper is "
            f"{g['rho_upper']}: drop rho_upper, or make them agree"
        )
    g["nodes"] = nodes


def cli(description, append_flag=False):
    """The command line both drivers take, parsed before their heavy imports
    so --list and --show answer at once:

        <script> <name> [stage] [--show] [--test-flux] [--append [--resolve]]
        <script> --list

    Exits for --list and --show. Returns (args, cfg, run_label), with
    TEST_STELLARATOR set in the environment when the run uses the test
    flux; run_label is "name" or "name:k"."""
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description=description
        + " The run is a named entry of a configs file, over base_config.py."
    )
    parser.add_argument("name", nargs="?", help="a key of the configs file's CONFIGS")
    parser.add_argument(
        "index",
        nargs="?",
        type=int,
        help="the stage to run, for a configuration that is a list of stages",
    )
    parser.add_argument("--list", action="store_true", help="list the configurations")
    parser.add_argument(
        "--configs",
        default=DEFAULT_CONFIGS,
        help=f"the configs file (default {os.path.relpath(DEFAULT_CONFIGS)})",
    )
    parser.add_argument(
        "--show", action="store_true", help="print the resolved configuration and exit"
    )
    if append_flag:
        parser.add_argument(
            "--append",
            action="store_true",
            help="continue from the last equilibrium of this configuration's family",
        )
        parser.add_argument(
            "--resolve",
            action="store_true",
            help="on an append, first re-solve MaNTA's accepted state on the "
            "starting equilibrium at this run's settings (say a new yancc "
            "resolution) with the initial pseudo-transient solver",
        )
    parser.add_argument(
        "--test-flux",
        action="store_true",
        help="run with the analytic test flux (TEST_STELLARATOR=true), not yancc",
    )
    args = parser.parse_args()
    use_configs(args.configs)
    CONFIGS = all_configs()

    if args.list:
        for key in sorted(CONFIGS):
            entry = CONFIGS[key]
            n = stage_count(entry)
            first = entry[0] if n is not None else entry
            stages = f"[{n} stages]" if n is not None else ""
            print(f"{key:30s} {stages:12s} {first.get('description', '')}")
        sys.exit(0)
    if args.name is None:
        parser.error("name a configuration (--list shows them)")
    if args.index is None:
        # "name:k" as well as "name k"
        args.name, args.index = split_name(args.name)
    cfg = get_config(args.name, args.index)
    run_label = args.name if args.index is None else f"{args.name}:{args.index}"
    if getattr(args, "append", False):
        cfg["append"] = True
    if args.test_flux:
        cfg["test_flux"] = True
    if args.show:
        print(json.dumps(cfg, indent=2))
        sys.exit(0)
    print(f"configuration {run_label}")
    apply_test_flux(cfg)
    return args, cfg, run_label


def apply_test_flux(cfg):
    """Set the environment the test flux is read from (TEST_STELLARATOR, and
    its diffusivity STELLARATOR_TEST_D) when cfg runs it. Call before
    stellarator_multichannel is imported: dke_sol reads both at import."""
    if cfg["test_flux"]:
        os.environ["TEST_STELLARATOR"] = "true"
        os.environ["STELLARATOR_TEST_D"] = repr(float(cfg["test_flux_D"]))

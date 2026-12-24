import equinox as eqx
from constants import PlasmaConstants
import ion_species


class StellaratorConfig(eqx.Module):
    ParticleSourceCenter: float
    ParticleSourceWidth: float
    ParticleSourceHeight: float
    NBICenter: float
    NBIPower: float
    NBIWidth: float
    ECHCenter: float
    ECHPower: float
    ECHWidth: float
    # Sources uniform in volume, from the axis to the edge, beside the
    # Gaussians above: what make_source_height.py fits alongside each Gaussian
    # so the integrated source, and so the edge flux, is exactly what the
    # target profile carries. In the units of the Gaussian heights.
    UniformParticleSource: float
    UniformIonHeating: float
    UniformElectronHeating: float
    EdgeTemperature: float
    EdgeDensity: float
    ADCoefficient: float
    rhoUpper: float
    n0: float
    T0: float
    nTarget: float
    TTarget: float
    alpha: float
    FusionFactor: float
    evolveDensity: bool
    Er: float  # Er in units of T0eV, for use in constant density runs
    useSharding: bool
    useBatching: bool
    useITGProxy: bool
    ITGScale: float
    batch_size: int
    nchunks: int
    adaptiveGrid: bool
    # Start each drift-kinetic solve from the last solution at the same point
    # instead of from zero. About 3x fewer Krylov iterations for the ~1%
    # changes of a Newton or late pseudo-time step (measured at 121,7,17,27,
    # rtol 1e-4). The catch: the solve stops anywhere inside its tolerance,
    # and where depends on the start, so the flux becomes a function of the
    # solve history as well as of the state. At rtol 1e-4 that was 2-3% of J,
    # as much as a 1% change of Er moves it; tighten the yancc tolerance if
    # Newton or the steady-state test notice. Static: it changes what is
    # traced.
    reuseF1: bool = eqx.field(static=True)
    # Neoclassical ion heat flux from yancc's monoenergetic equation, one solve
    # per speed-grid node, instead of the full drift-kinetic one: pitch-angle
    # scattering only, no energy scattering or momentum conservation
    # (dke_sol.mdke_moments). Only without evolveDensity, where the ion heat
    # flux is all that is wanted. Static: it chooses what is traced. The test
    # fluxes ignore it.
    useMDKE: bool = eqx.field(static=True)
    # Unknowns on the coarsest multigrid level of each of those solves, which
    # is factorised densely: 8 MDKECoarseN^2 bytes per speed. It changes the
    # iteration count and the memory, not the converged flux.
    MDKECoarseN: int = eqx.field(static=True)
    # Print a line, with the radius, nu* and residual, wherever a yancc solve
    # stops short of its tolerance; its flux is used as it stands with or
    # without this. The flux's own solves only: the transposed solves behind
    # its derivatives do not report. Off by default because JAX does not write
    # a program that calls back to the host to the persistent cache, so with it
    # every run compiles the flux kernels again. Static: it changes what is
    # traced.
    warnUnconverged: bool = eqx.field(static=True)
    # Run each round of a batched evaluation under jax.shard_map, so every
    # device vmaps its own slice of the batch. Without it the round is one
    # program over the sharded batch, and the drift-kinetic solve's while
    # loops stop only when every point on every device has converged -- an
    # all-reduce per iteration, which across nodes is a network round trip
    # per Krylov or multigrid sweep. Same answer to round-off (1e-11 on real
    # yancc at a tiny resolution), except that under reuseF1 a warm-started
    # solve may stop elsewhere inside its tolerance (4.7e-2 measured on the
    # jacobian); see reuseF1. Turns on lineax_ignores_sharding. Static, since
    # it changes what is traced.
    useShardMap: bool = eqx.field(static=True)
    # How Er is determined with evolveDensity on. "Algebraic": an aux variable
    # pinned at every node by ambipolarity, J(Er) = 0. "Diffusive": a fourth
    # transported variable, V' Er, obeying
    #     ErInertia d_t Er = (1/V') d_rho(V' ErDiffusion d_rho Er) - J,
    # whose diffusion selects one root where J(Er) = 0 has several. Static, so
    # it can choose the shape of the system under a trace.
    ErModel: str = eqx.field(static=True)
    ErDiffusion: float
    ErInertia: float
    # SourceScalars: source heights become global scalar unknowns of the
    # solve instead of inputs, each pinned by a constraint that holds a
    # channel's content at that of the initial profile (n0, T0 on the axis,
    # EdgeDensity / EdgeTemperature at rhoUpper, exponent alpha). With
    # evolveDensity there are two: the particle source height, holding the
    # particle content, and one heating height, holding the *total* energy
    # content W_i + W_e (so N and the density-weighted <T> are both fixed,
    # and with them the average collisionality; the ion/electron split
    # floats with the collisional coupling). Without it the density is that fixed profile, and the
    # heating height (ions only) is the one unknown. The axis values
    # themselves cannot be constrained: the variables are V' times a density
    # and V'(0) = 0. HeatingChannel says which heating height is the unknown:
    # "Ion" is NBIPower, "Electron" is ECHPower; the other heating term stays
    # at its config value. The config heights are the scalars' initial values.
    # Steady solves only (start_steady): the constraints read u alone, so to
    # IDACalcIC they are rows it cannot reach. Static: they change the shape
    # of the system.
    SourceScalars: bool = eqx.field(static=True)
    HeatingChannel: str = eqx.field(static=True)
    ScalarsMaxNewtonStep: float

    def __init__(
        self,
        EdgeTemperature,
        EdgeDensity,
        NBICenter,
        NBIPower,
        NBIWidth,
        ECHCenter=0.2,
        ECHPower=0.0,
        ECHWidth=0.05,
        ParticleSourceCenter=0.0,
        ParticleSourceWidth=0.1,
        ParticleSourceHeight=1.0,
        UniformParticleSource=0.0,
        UniformIonHeating=0.0,
        UniformElectronHeating=0.0,
        ADCoefficient=0.0,
        rhoUpper=1.0,
        T0=None,
        n0=None,
        nTarget=None,
        TTarget=None,
        alpha=2.0,
        FusionFactor=1.0,
        evolveDensity=False,
        Er=0.0,
        useSharding=True,
        useBatching=False,
        useITGProxy=False,
        ITGScale=1.0,
        batch_size=16,
        nchunks=2,
        adaptiveGrid=False,
        reuseF1=False,
        useShardMap=False,
        ErModel="Algebraic",
        ErDiffusion=0.0,
        ErInertia=1.0,
        SourceScalars=False,
        HeatingChannel="Ion",
        ScalarsMaxNewtonStep=None,
        useMDKE=False,
        MDKECoarseN=4000,
        warnUnconverged=False,
    ):
        self.ParticleSourceCenter = ParticleSourceCenter
        self.ParticleSourceWidth = ParticleSourceWidth
        self.ParticleSourceHeight = ParticleSourceHeight
        self.NBICenter = NBICenter
        self.NBIPower = NBIPower
        self.NBIWidth = NBIWidth
        self.ECHCenter = ECHCenter
        self.ECHPower = ECHPower
        self.ECHWidth = ECHWidth
        self.UniformParticleSource = UniformParticleSource
        self.UniformIonHeating = UniformIonHeating
        self.UniformElectronHeating = UniformElectronHeating
        self.EdgeTemperature = EdgeTemperature
        self.EdgeDensity = EdgeDensity
        self.ADCoefficient = ADCoefficient
        self.rhoUpper = rhoUpper
        if T0 is None:
            self.T0 = self.EdgeTemperature
        else:
            self.T0 = T0

        if n0 is None:
            self.n0 = self.EdgeDensity
        else:
            self.n0 = n0
        # the axis values the SourceScalars constraints hold the content of;
        # the initial profile's own, n0 and T0, unless given separately
        self.nTarget = self.n0 if nTarget is None else nTarget
        self.TTarget = self.T0 if TTarget is None else TTarget
        self.alpha = alpha
        self.FusionFactor = FusionFactor
        self.evolveDensity = evolveDensity
        self.Er = Er
        self.useSharding = useSharding
        self.useBatching = useBatching
        self.useITGProxy = useITGProxy
        # multiplies the NN ITG heat flux; 1 is the network's prediction
        self.ITGScale = ITGScale
        self.batch_size = batch_size
        self.nchunks = nchunks
        self.adaptiveGrid = adaptiveGrid
        self.reuseF1 = bool(reuseF1)
        self.useShardMap = bool(useShardMap)
        if useMDKE and evolveDensity:
            raise ValueError(
                "useMDKE needs evolveDensity = False: the particle flux, the "
                "ambipolar Er and the bootstrap current want the full equation"
            )
        self.useMDKE = bool(useMDKE)
        self.MDKECoarseN = int(MDKECoarseN)
        self.warnUnconverged = bool(warnUnconverged)

        if ErModel not in ("Algebraic", "Diffusive"):
            raise ValueError(
                f"unknown ErModel {ErModel!r}; expected 'Algebraic' or 'Diffusive'"
            )
        if ErModel == "Diffusive":
            if not evolveDensity:
                raise ValueError("ErModel = 'Diffusive' needs evolveDensity")
            # a zero D_E leaves the Er row without the coupling it exists for,
            # and the steady state no longer depends on ErInertia, so it has no
            # natural default; a negative one is anti-diffusive
            if not ErDiffusion > 0.0:
                raise ValueError("ErModel = 'Diffusive' needs ErDiffusion > 0")
            if not ErInertia > 0.0:
                raise ValueError("ErModel = 'Diffusive' needs ErInertia > 0")
        self.ErModel = ErModel
        # in the normalised units of the Er row: ErDiffusion in current per Er
        # (times rho^2), ErInertia in current * time per Er; see
        # STELLARATOR_UNITS. ErInertia is not free even at a steady state: it
        # sets the weight of the HDG stabilisation in the Er row (see
        # DiffusiveErFlux), so keep it small.
        self.ErDiffusion = ErDiffusion
        self.ErInertia = ErInertia

        if HeatingChannel not in ("Ion", "Electron"):
            raise ValueError(
                f"unknown HeatingChannel {HeatingChannel!r}; expected 'Ion' (NBI) "
                "or 'Electron' (ECH)"
            )
        if SourceScalars and not evolveDensity and HeatingChannel != "Ion":
            raise ValueError(
                "SourceScalars without evolveDensity has the ion energy as its "
                "only channel, so HeatingChannel must be 'Ion'"
            )
        self.SourceScalars = bool(SourceScalars)
        self.HeatingChannel = HeatingChannel
        self.ScalarsMaxNewtonStep = ScalarsMaxNewtonStep

    @property
    def diffusiveEr(self):
        return self.ErModel == "Diffusive"


class StellaratorParams(eqx.Module):
    config: StellaratorConfig
    constants: PlasmaConstants

    def __init__(
        self, _config, ion_species=ion_species.DeuteriumTritium(), **constant_args
    ):
        self.config = _config
        self.constants = PlasmaConstants(ion_species, **constant_args)


# The reference values PlasmaConstants normalises to, under the names a
# config's "Normalization" table uses: density [m^-3], temperature [eV], length
# [m] and field [T]. The last two enter only the time unit, NormalizingTime.
DEFAULT_NORMALIZATION = {"n0": 1e20, "T0": 1000.0, "a": 1.0, "B0": 5.0}


def field_norm_from_eq(eq):
    """Length and field normalisations from a DESC equilibrium: its minor
    radius "a" and its volume-rms field "<|B|>_rms", as "a" and "B0".

    Merge the result into a "Normalization" table. For an optimisation, take it
    once from the initial equilibrium and keep it fixed: a normalisation that
    followed the geometry would move the physical sources with it, through a
    path the adjoint gradient does not carry.
    """
    data = eq.compute(["a", "<|B|>_rms"])
    return {"a": float(data["a"]), "B0": float(data["<|B|>_rms"])}


def normalization_args(normalization):
    """PlasmaConstants keyword arguments from a "Normalization" table."""
    unknown = set(normalization) - set(DEFAULT_NORMALIZATION)
    if unknown:
        raise ValueError(
            f"unknown Normalization keys {sorted(unknown)}; "
            f"expected some of {sorted(DEFAULT_NORMALIZATION)}"
        )
    values = {**DEFAULT_NORMALIZATION, **normalization}
    return {"_" + k: v for k, v in values.items()}


def plasma_constants(normalization=None):
    return PlasmaConstants(
        ion_species.DeuteriumTritium(), **normalization_args(normalization or {})
    )


# What each normalised entry of the "Stellarator" table is measured in. A rate
# is per normalising time, so ADCoefficient (a diffusivity in rho) is one.
STELLARATOR_UNITS = {
    "EdgeDensity": "density",
    "n0": "density",
    "EdgeTemperature": "temperature",
    "T0": "temperature",
    "ParticleSourceHeight": "particle_rate",
    "NBIPower": "heat_rate",
    "ECHPower": "heat_rate",
    "UniformParticleSource": "particle_rate",
    "UniformIonHeating": "heat_rate",
    "UniformElectronHeating": "heat_rate",
    "ADCoefficient": "rate",
    # The Er row is current balance: J is in CurrentNormalization and Er in
    # T0eV volts per unit rho, so D_E is a current per Er and the inertia a
    # charge per Er.
    "ErDiffusion": "er_diffusion",
    "ErInertia": "er_inertia",
}

# The same for the "Solver" table. tau is added to a flux per unit of the
# variable, so it is a rate as well; Absolute_tolerance mixes the units of every
# block and is left alone.
SOLVER_UNITS = {
    "tau": "rate",
    "t_final": "time",
    "delta_t": "time",
    "initialTimestep": "time",
    "MinStepSize": "time",
}


def reference_values(constants: PlasmaConstants):
    """The physical value of one normalised unit of each kind."""
    t0 = constants.NormalizingTime()
    return {
        "density": constants.n0,
        "temperature": constants.T0,
        "particle_rate": constants.DensityEquationNormalization(),
        "heat_rate": constants.HeatEquationNormalization(),
        "rate": 1.0 / t0,
        "time": t0,
        "er_diffusion": constants.CurrentNormalization() / constants.T0eV,
        "er_inertia": constants.CurrentNormalization() * t0 / constants.T0eV,
    }


def _rescale(table, units, old, new):
    ref_old, ref_new = reference_values(old), reference_values(new)
    out = dict(table)
    for key, kind in units.items():
        if key in out:
            out[key] = float(out[key] * ref_old[kind] / ref_new[kind])
    return out


def rescale_config(config, new_normalization):
    """The same physical problem, expressed in another normalisation.

    `config` is a full {"Stellarator", "Solver", "Normalization"} config, and
    the result is a copy with "Normalization" replaced and every normalised
    entry converted to it, so the two describe identical physics and their
    solutions should agree once unnormalised.
    """
    old = plasma_constants(config.get("Normalization", {}))
    new = plasma_constants(new_normalization)
    return {
        **config,
        "Stellarator": _rescale(config["Stellarator"], STELLARATOR_UNITS, old, new),
        "Solver": _rescale(config["Solver"], SOLVER_UNITS, old, new),
        "Normalization": dict(new_normalization),
    }

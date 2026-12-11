import equinox as eqx
import jax
import jax.numpy as jnp
from .constants import PlasmaConstants
from .magnetic_field import _MagneticField, StraightMagneticField
from .ion_species import _IonSpecies, Hydrogen

from jaxtyping import Float, ArrayLike, Bool


class MirrorPlasmaConfig(eqx.Module):
    Rmin: Float
    Rmax: Float
    MagneticFieldSlope: Float
    InitialDensityHeight: Float
    EdgeDensity: Float
    InitialIonTemperatureHeight: Float
    EdgeIonTemperature: Float
    InitialElectronTemperatureHeight: Float
    EdgeElectronTemperature: Float
    InitialMachNumber: Float
    EdgeMachNumber: Float
    gamma: Float
    gamma_d: Float
    gamma_h: Float
    PlasmaVoltage: Float
    useConstantVoltage: Bool = eqx.field(static=True)
    Current: Float
    CurrentDecay: Float
    ParticleSourceCenter: Float
    ParticleSourceWidth: Float
    ParticleSourceHeight: Float
    PlasmaLength: Float
    MagneticFieldStrength: Float
    MirrorRatio: Float
    NeutralDensity: Float
    useNeutralsModel: Bool = eqx.field(static=True)
    ADCoefficient: Float[ArrayLike, "4"]
    ADDecayRates: Float[ArrayLike, "..."]
    ADFinalCoeffs: Float[ArrayLike, "..."]
    ADResolution: Float
    ADLarmor: Float
    ADLarmorPower: Float
    ADLarmorDensityGradient: Bool
    ADElectronOffDiagonal: Bool
    ADCellCentres: Float[ArrayLike, "N"]
    ADCellWidths: Float[ArrayLike, "N"]
    MagneticField: _MagneticField
    IonSpecies: _IonSpecies
    NormalizeToR: Bool = eqx.field(static=True)

    def __init__(
        self,
        Rmin: Float,
        Rmax: Float,
        # Initial conditions
        InitialDensityHeight: Float = 0.1,
        EdgeDensity: Float = 0.05,
        InitialIonTemperatureHeight: Float = 0.1,
        EdgeIonTemperature: Float = 0.1,
        InitialElectronTemperatureHeight: Float = 0.1,
        EdgeElectronTemperature: Float = 0.1,
        InitialMachNumber: Float = 6.0,
        EdgeMachNumber: Float = 3.0,
        # Voltage controller
        gamma: Float = 10000.0,
        gamma_d: Float = 100.0,
        gamma_h: Float = 1000.0,
        PlasmaVoltage: Float = 100.0e3,
        useConstantVoltage: Bool = True,
        Current: Float = 0.2,
        CurrentDecay: Float = 1e-3,
        # Particle source
        ParticleSourceCenter: Float = 0.1,
        ParticleSourceWidth: Float = 0.1,
        ParticleSourceHeight: Float = 50.0,
        # Magnetic field
        PlasmaLength: Float = 0.6,
        MagneticFieldSlope: Float = 0.0,
        MagneticFieldStrength: Float = 0.34,
        MirrorRatio: Float = 10.0,
        # IonSpecies
        IonSpecies: _IonSpecies = Hydrogen(),
        # Neutrals
        NeutralDensity: Float = 1e13,
        useNeutralsModel: Bool = False,
        # Artificial diffusion
        ADCoefficient: Float | Float[ArrayLike, "4"] = 0.0,
        ADDecayRates: Float[ArrayLike, "..."] = 0.1 * jnp.ones((4,)),
        ADFinalCoeffs: Float[ArrayLike, "..."] = 1e-2 * jnp.ones((4,)),
        # 0: the final coefficients act everywhere. > 0: they are switched on
        # where a cell under-resolves the channel's gradient; see
        # artificial_diffusion.resolution_weight. MirrorPlasma fills the cells.
        ADResolution: Float = 0.0,
        # 0: off. > 0: also switched on where a gradient length nears the
        # ion Larmor radius; see artificial_diffusion.resolution_weight.
        ADLarmor: Float = 0.0,
        ADLarmorPower: Float = 2.0,
        # see artificial_diffusion.density_bracket and electron_bracket
        ADLarmorDensityGradient: Bool = False,
        ADElectronOffDiagonal: Bool = False,
        # Normalizations
        NormalizeToR: Bool = True,
    ):
        self.Rmin = Rmin
        self.Rmax = Rmax
        self.MagneticFieldSlope = MagneticFieldSlope
        self.InitialDensityHeight = InitialDensityHeight
        self.EdgeDensity = EdgeDensity
        self.InitialIonTemperatureHeight = InitialIonTemperatureHeight
        self.EdgeIonTemperature = EdgeIonTemperature
        self.InitialElectronTemperatureHeight = InitialElectronTemperatureHeight
        self.EdgeElectronTemperature = EdgeElectronTemperature
        self.InitialMachNumber = InitialMachNumber
        self.EdgeMachNumber = EdgeMachNumber
        self.gamma = gamma
        self.gamma_d = gamma_d
        self.gamma_h = gamma_h
        self.PlasmaVoltage = PlasmaVoltage
        self.useConstantVoltage = useConstantVoltage
        self.Current = Current
        self.CurrentDecay = CurrentDecay

        self.ParticleSourceCenter = ParticleSourceCenter
        self.ParticleSourceWidth = ParticleSourceWidth
        self.ParticleSourceHeight = ParticleSourceHeight
        self.PlasmaLength = PlasmaLength
        self.MagneticFieldStrength = MagneticFieldStrength
        self.MirrorRatio = MirrorRatio
        self.NeutralDensity = NeutralDensity
        self.useNeutralsModel = useNeutralsModel
        # one start-up coefficient per channel; a scalar means the same in all four
        self.ADCoefficient = jnp.broadcast_to(jnp.asarray(ADCoefficient, dtype=float), (4,))
        self.ADDecayRates = ADDecayRates
        self.ADFinalCoeffs = ADFinalCoeffs
        self.ADResolution = ADResolution
        self.ADLarmor = ADLarmor
        self.ADLarmorPower = ADLarmorPower
        self.ADLarmorDensityGradient = jnp.asarray(ADLarmorDensityGradient)
        self.ADElectronOffDiagonal = jnp.asarray(ADElectronOffDiagonal)
        self.ADCellCentres = jnp.array([0.5])
        self.ADCellWidths = jnp.array([1.0])
        self.IonSpecies = IonSpecies
        self.MagneticField = StraightMagneticField(
            _L_z=self.PlasmaLength,
            _B_z=self.MagneticFieldStrength,
            _Rm=self.MirrorRatio,
            _Rmin=self.Rmin,
            _Rmax=self.Rmax,
            _m=self.MagneticFieldSlope,
        )
        self.NormalizeToR = NormalizeToR

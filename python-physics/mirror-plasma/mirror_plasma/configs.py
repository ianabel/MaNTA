from .config import MirrorPlasmaConfig
from .ion_species import DeuteriumTritium, Deuterium
import numpy as np

# Each config's keyword arguments are kept as well as the config, so a variant
# is MirrorPlasmaConfig(**{**CMFX_ARGS, "MirrorRatio": 8.0}).

CMFX_ARGS = dict(
    Rmin=0.1,
    Rmax=0.35,
    gamma=5e4,
    gamma_d=10.0,
    gamma_h=1e6,
    EdgeDensity=1e-2,
    InitialIonTemperatureHeight=0.2,
    InitialElectronTemperatureHeight=0.2,
    InitialMachNumber=8.0,
    EdgeMachNumber=4.0,
    Current=15.0,
    useConstantVoltage=True,
    useNeutralsModel=True,
    NeutralDensity=3e14,
    ParticleSourceHeight=10.0,
    ParticleSourceWidth=0.1,
    ParticleSourceCenter=0.2,
    MagneticFieldSlope=0.2,
    PlasmaVoltage=75e3,
    # IonSpecies=Deuterium(),
    # Gamma's artificial diffusion is driven by n U (artificial_diffusion.py):
    # 0.001 carries ~2% of Gamma and holds the density's single peak at the
    # default and at 43 cells of degree 7; 0.01 at the start failed there.
    ADCoefficient=0.001,
    ADDecayRates=0.5 * np.ones((4,)),
    ADLarmor=0.1,
    ADFinalCoeffs=[0.001, 0.01, 0.01, 0.01],
)
CMFX = MirrorPlasmaConfig(**CMFX_ARGS)

CMFX1keV_ARGS = dict(
    Rmin=0.05,
    Rmax=0.25,
    gamma=5e4,
    gamma_d=100.0,
    gamma_h=1e5,
    InitialIonTemperatureHeight=0.2,
    InitialElectronTemperatureHeight=0.2,
    InitialMachNumber=8.0,
    EdgeMachNumber=4.0,
    Current=15.0,
    useConstantVoltage=True,
    useNeutralsModel=True,
    NeutralDensity=1e14,
    ParticleSourceHeight=100.0,
    ParticleSourceWidth=0.1,
    ParticleSourceCenter=0.2,
    IonSpecies=Deuterium(),
    PlasmaVoltage=100e3,
    ADCoefficient=1.0,
)
CMFX1keV = MirrorPlasmaConfig(**CMFX1keV_ARGS)

Fusion_ARGS = dict(
    Rmin=0.15,
    Rmax=1.05,
    # The controller's proportional gain only shapes the start-up: the
    # integral term drives the voltage error to zero either way, and 0.1 and
    # 0.5 reach the same steady state. At 0.5 the start-up transient was
    # marginal -- a last-bit change in Rmin decided whether it failed at
    # t ~ 0.08 -- and at 0.1 it is not.
    gamma=0.1,
    gamma_d=1e-3,
    gamma_h=1.0,
    InitialMachNumber=8.0,
    EdgeMachNumber=5.0,
    EdgeDensity=0.1,
    EdgeElectronTemperature=0.4,
    InitialElectronTemperatureHeight=1.0,
    EdgeIonTemperature=0.4,
    InitialIonTemperatureHeight=1.0,
    InitialDensityHeight=0.2,
    # Q = P_fusion / (I_r V) ~ 2.27 at steady state: 88 MW of fusion from
    # 39 MW of input, bulk n ~ 1.37e20, Ti ~ 42 keV, inner-edge Ti ~ 2.5x
    # the bulk. (The figures below are from the uniform artificial diffusion
    # these changes were made with, Q ~ 2.1 at the end.) Each of the four changes from the 0.6 m-wide,
    # mirror ratio 3, 7 MV, 2e13 case (Q ~ 0.18) mattered:
    #   width x1.5 (with the particle source): Q 0.88 -> ~2, through volume;
    #   mirror ratio 3 -> 8: lower parallel losses, Q x ~1.3-1.9;
    #   neutrals 5e12: less charge-exchange drag on the rotation, so less
    #     current for the same voltage -- and with it a tame inner-edge layer
    #     (at 1e13 the edge Ti is ~10x the bulk);
    #   15 MV: 18 MV doubles the fusion power at the same Q, but the inner-edge
    #     Ti spike returns (8x the bulk).
    NeutralDensity=5e12,
    PlasmaVoltage=15.0e6,
    MagneticFieldStrength=4.5,
    ParticleSourceHeight=10.0,
    ParticleSourceWidth=0.3,
    ParticleSourceCenter=0.45,
    Current=0.01,
    PlasmaLength=2.0,
    MirrorRatio=8.0,
    MagneticFieldSlope=0.2,
    useNeutralsModel=True,
    IonSpecies=DeuteriumTritium(),
    # Artificial diffusion. The start-up part (ADCoefficient, decaying over
    # ADDecayRates) is uniform. The late-time part is weighted by
    # (rho_i / (ADLarmor L))^2 (artificial_diffusion.larmor_weight): ~0 in the
    # core, switched on where a gradient length nears the ion Larmor radius.
    # At ADLarmor = 0.25: Q ~ 2.27, steady, the core ~35% AD (~77% with the
    # same coefficients uniform, ADLarmor = 0), and rho_i / L <= ~1 at the
    # inner wall. 0.5 and up leave less AD in the core but no longer settle,
    # and the inner-wall layer goes past the Larmor scale.
    ADCoefficient=[0.01, 10.0, 10.0, 10.0],
    ADDecayRates=4.0 * np.ones((4,)),
    ADFinalCoeffs=[0.1, 3.0, 4.4, 200.0],
    ADLarmor=0.25,
)
Fusion = MirrorPlasmaConfig(**Fusion_ARGS)

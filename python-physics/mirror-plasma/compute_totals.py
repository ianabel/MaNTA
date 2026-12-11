import sys

sys.path.append("..")
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx


from scipy.integrate import quad

from mirror_plasma.constants import PlasmaConstants
from mirror_plasma.magnetic_field import StraightMagneticField
from mirror_plasma.ion_species import Hydrogen
from mirror_plasma.mirror_plasma import MirrorPlasma
from mirror_plasma.config import MirrorPlasmaConfig
from mirror_plasma.plasma_state import (
    MirrorPlasmaConfig,
    MirrorPlasmaState,
    MirrorPlasmaParams,
    Channel,
)
from mirror_plasma.parallel_physics import (
    CentrifugalPotential,
    InitialPhiValue,
    ParallelCurrent,
    IonPastukhovLossRate,
    ElectronPastukhovLossRate,
    Xi_i,
)


from mirror_plasma.sources import source_registry, sink_registry
from manta.jax import State
import re


def split_camel_case(text):
    # Inserts a space between a lowercase/number and an uppercase letter
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1 \2", text)
    # Inserts a space between a lowercase letter and an uppercase letter/number
    return re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s1)


plt.rcParams.update({"font.family": "serif", "font.size": 10})
data = Dataset("mirror.nc")

t = jnp.array(data.variables["t"][:])
x = jnp.array(data.variables["x"][:])


n = jnp.array(data.groups["Density"].variables["u"][:])
dn = jnp.array(data.groups["Density"].variables["q"][:])
u_i = jnp.array(data.groups["IonEnergy"].variables["u"][:])
u_e = jnp.array(data.groups["ElectronEnergy"].variables["u"][:])
du_i = jnp.array(data.groups["IonEnergy"].variables["q"][:])
du_e = jnp.array(data.groups["ElectronEnergy"].variables["q"][:])
Gamma = jnp.array(data.groups["Density"].variables["sigma"][:])
qi = jnp.array(data.groups["IonEnergy"].variables["sigma"][:])
qe = jnp.array(data.groups["ElectronEnergy"].variables["sigma"][:])
Pi = jnp.array(data.groups["AngularMomentum"].variables["sigma"][:])
L = jnp.array(data.groups["AngularMomentum"].variables["u"][:])
dL = jnp.array(data.groups["AngularMomentum"].variables["q"][:])
phi = jnp.array(data.variables["AmbipolarPhi"][:])

E = jnp.array(data.variables["VoltageError"][:])
I = jnp.array(data.variables["VoltageErrorIntegral"][:])
Current = jnp.array(data.variables["RadialCurrent"][:])

# the case and solver settings run.py runs
from run import CONFIG, solver_config

MP = MirrorPlasma(CONFIG, solver_config)

params = MP.params
# x is linear in volume: dV/dx, the plasma volume, turns an integral over x
# into one over volume, and a flux in x into the flux through the surface
dV = params.MagneticField.dV


def volume_average(f):
    return jax.scipy.integrate.trapezoid(f, x)


points = MP.points

_final_state = State(
    np.stack((n[-1, :], L[-1, :], u_i[-1, :], u_e[-1, :])).transpose(),
    np.stack((dn[-1, :], dL[-1, :], du_i[-1, :], du_e[-1, :])).transpose(),
    np.stack((Gamma[-1, :], Pi[-1, :], qi[-1, :], qe[-1, :])).transpose(),
    np.atleast_2d(phi[-1, :]).transpose(),
    np.stack((E[-1], I[-1], Current[-1])),
    np.zeros((len(x), 4)),
    # Geometry: no field model, so no columns -- but one row per point, for the vmap
    np.zeros((len(x), 0)),
)

_initial_state = State(
    np.stack((n[0, :], L[0, :], u_i[0, :], u_e[0, :])).transpose(),
    np.stack((dn[0, :], dL[0, :], du_i[0, :], du_e[0, :])).transpose(),
    np.stack((Gamma[0, :], Pi[0, :], qi[0, :], qe[0, :])).transpose(),
    np.atleast_2d(phi[0, :]).transpose(),
    np.stack((E[0], I[0], Current[0])),
    np.zeros((len(x), 4)),
    # Geometry: no field model, so no columns -- but one row per point, for the vmap
    np.zeros((len(x), 0)),
)

_all_states = State(
    np.stack((n, L, u_i, u_e)).transpose(),
    np.stack((dn, dL, du_i, du_e)).transpose(),
    np.stack((Gamma, Pi, qi, qe)).transpose(),
    np.atleast_3d(np.atleast_2d(phi).transpose()),
    np.stack((E, I, Current)),
    np.zeros((len(x), len(t), 4)),
    np.zeros((len(x), len(t), 0)),
)

final_state = jax.vmap(MirrorPlasmaState.from_state, (State.vmap_axes(), 0, None))(
    _final_state, x, params
)
Voltage = jax.scipy.integrate.trapezoid(
    final_state.omega * params.Constants.omega0 / final_state.VPrime, x
)


print("\n")
print("VOLUME AVERAGES (temperatures density-weighted)")
print("------------------------------------------------")
print(f"Density: {volume_average(final_state.n) * params.Constants.n0:.3e} m^-3")
print(
    f"Ion Temperature: {volume_average(final_state.pi) / volume_average(final_state.n) * params.Constants.T0eV:.3f} eV"
)
print(
    f"Electron Temperature: {volume_average(final_state.pe) / volume_average(final_state.n) * params.Constants.T0eV:.3f} eV"
)
print(
    f"Angular Frequency: {volume_average(final_state.omega) * params.Constants.omega0:.3e} 1/s"
)
print(f"Mach Number: {volume_average(final_state.M):.3f}")

print(f"Current: {final_state.Current[0] * params.Constants.I0():.3f} A")
print(f"Voltage: {Voltage:.4e} V")
P_input = Voltage * final_state.Current[0] * params.Constants.I0()
print(f"Input Power: {P_input:.4e} W")

# fusion power as scan_quantities.P_fus counts it: the alpha power, scaled up
# from 3.5 MeV per reaction to the 17.6 MeV total, neutrons included
from scan_quantities import FUSION_MEV, ALPHA_MEV

P_alpha = (
    volume_average(params.Constants.TotalAlphaPower(final_state.n, final_state.pi))
    * params.Constants.HeatEquationNormalization()
    * dV
)
P_fusion = P_alpha * FUSION_MEV / ALPHA_MEV
print(f"Alpha Power: {P_alpha:.4e} W")
print(f"Fusion Power: {P_fusion:.4e} W")
print(f"Q (P_fus / P_in): {P_fusion / P_input:.3f}")

# thermal energy 3/2 (p_i + p_e), pressures in units of n0 T0; at steady state
# the heating (driven input plus alphas) is what is lost, so tau_E = W / P_heat
W_thermal = (
    1.5
    * volume_average(final_state.pi + final_state.pe)
    * params.Constants.n0
    * params.Constants.T0
    * dV
)
tau_E = W_thermal / (P_input + P_alpha)
print(f"Thermal Energy: {W_thermal:.4e} J")
print(f"Energy Confinement Time (W / (P_in + P_alpha)): {tau_E:.4e} s")

print("\n")
print("DENSITY SOURCES")
print("---------------")
density_sources = 0.0
for source in source_registry[Channel.Density]:
    sval = jax.vmap(source, in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None))(
        final_state, x, t[-1], params
    )
    s_int = (
        jax.scipy.integrate.trapezoid(sval, x)
        * dV
        * params.Constants.DensityEquationNormalization()
    )
    density_sources += s_int
    print(f"{split_camel_case(source.name)}: {s_int:.3e} #/s")

print("\n")
print("DENSITY SINKS")
print("-------------")
density_sinks = 0.0
for sink in sink_registry[Channel.Density]:
    sval = jax.vmap(sink, in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None))(
        final_state, x, t[-1], params
    )
    s_int = (
        jax.scipy.integrate.trapezoid(sval, x)
        * dV
        * params.Constants.DensityEquationNormalization()
    )
    density_sinks += s_int
    print(f"{split_camel_case(sink.name)}: {s_int:.3e} #/s")

print("\n")
print("ANGULAR MOMENTUM SOURCES")
print("------------------------")
angular_momentum_sources = 0.0
for source in source_registry[Channel.AngularMomentum]:
    sval = source(final_state, x, t[-1], params)

    s_int = (
        jax.scipy.integrate.trapezoid(sval, x)
        * dV
        * params.Constants.MomentumEquationNormalization()
    )
    angular_momentum_sources += s_int
    print(f"{split_camel_case(source.name)}: {s_int:.3e} N*m/s")

print("\n")
print("ANGULAR MOMENTUM SINKS")
print("----------------------")
angular_momentum_sinks = 0.0
for sink in sink_registry[Channel.AngularMomentum]:
    sval = jax.vmap(sink, in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None))(
        final_state, x, t[-1], params
    )

    s_int = (
        jax.scipy.integrate.trapezoid(sval, x)
        * dV
        * params.Constants.MomentumEquationNormalization()
    )
    angular_momentum_sinks += s_int
    print(f"{split_camel_case(sink.name)}: {s_int:.3e} N*m/s")


print("\n")
print("ION HEAT SOURCES")
print("----------------")
ion_energy_sources = 0.0
for source in source_registry[Channel.IonEnergy]:
    sval = jax.vmap(source, in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None))(
        final_state, x, t[-1], params
    )
    s_int = (
        jax.scipy.integrate.trapezoid(sval, x)
        * dV
        * params.Constants.HeatEquationNormalization()
    )
    ion_energy_sources += s_int
    print(f"{split_camel_case(source.name)}: {s_int:.3e} W")


print("\n")
print("ION HEAT SINKS")
print("--------------")
ion_energy_sinks = 0.0
for sink in sink_registry[Channel.IonEnergy]:
    sval = jax.vmap(sink, in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None))(
        final_state, x, t[-1], params
    )
    s_int = (
        jax.scipy.integrate.trapezoid(sval, x)
        * dV
        * params.Constants.HeatEquationNormalization()
    )
    ion_energy_sinks += s_int
    print(f"{split_camel_case(sink.name)}: {s_int:.3e} W")


print("\n")
print("ELECTRON HEAT SOURCES")
print("---------------------")
electron_energy_sources = 0.0
for source in source_registry[Channel.ElectronEnergy]:
    sval = jax.vmap(source, in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None))(
        final_state, x, t[-1], params
    )
    s_int = (
        jax.scipy.integrate.trapezoid(sval, x)
        * dV
        * params.Constants.HeatEquationNormalization()
    )
    electron_energy_sources += s_int
    print(f"{split_camel_case(source.name)}: {s_int:.3e} W")

print("\n")
print("ELECTRON HEAT SINKS")
print("-------------------")
electron_energy_sinks = 0.0
for sink in sink_registry[Channel.ElectronEnergy]:
    sval = jax.vmap(sink, in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None))(
        final_state, x, t[-1], params
    )
    s_int = (
        jax.scipy.integrate.trapezoid(sval, x)
        * dV
        * params.Constants.HeatEquationNormalization()
    )
    electron_energy_sinks += s_int
    print(f"{split_camel_case(sink.name)}: {s_int:.3e} W")


print("\n")


def report_balance(label, symbol, flux, norm, sources, sinks, unit):
    """Print the steady-state balance V' flux|_xL^xR - (sources - sinks), in
    its units and as a percentage of the scale of the balance: the sum of
    the magnitudes of every term in it (both boundary fluxes, the sources and
    the sinks). A residual that is a small percentage of that is conserved to
    that accuracy, whatever the units."""
    fR, fL = flux[-1] * dV * norm, flux[0] * dV * norm
    src, snk = float(jnp.sum(jnp.asarray(sources))), float(jnp.sum(jnp.asarray(sinks)))
    residual = float(fR - fL - (src - snk))
    scale = abs(float(fR)) + abs(float(fL)) + abs(src) + abs(snk)
    print(f"{label}")
    print("-" * len(label))
    print(f"  V'flux at xR {float(fR): .3e} {unit},  at xL {float(fL): .3e} {unit}")
    print(f"  sources {src: .3e} {unit},  sinks {snk: .3e} {unit}")
    print("    |xR")
    print(f"V'{symbol} | - (Sources - Sinks) = {residual:.3e} {unit}"
          f"  ({100 * residual / scale:.3g}% of the total |terms|, {scale:.3e} {unit})")
    print("    |xL")
    print()


report_balance("PARTICLE CONSERVATION", "Γ", final_state.gamma,
               params.Constants.DensityEquationNormalization(), density_sources, density_sinks, "#/s")
report_balance("ANGULAR MOMENTUM CONSERVATION", "π", final_state.Pi,
               params.Constants.MomentumEquationNormalization(), angular_momentum_sources, angular_momentum_sinks, "N*m")
report_balance("ION ENERGY CONSERVATION", "q", final_state.qi,
               params.Constants.HeatEquationNormalization(), ion_energy_sources, ion_energy_sinks, "W")
report_balance("ELECTRON ENERGY CONSERVATION", "q", final_state.qe,
               params.Constants.HeatEquationNormalization(), electron_energy_sources, electron_energy_sinks, "W")

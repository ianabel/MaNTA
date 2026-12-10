import sys

sys.path.append("..")
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx


from scipy.integrate import quad

from mirror_plasma.configs import CMFX, Fusion
from mirror_plasma.constants import PlasmaConstants
from mirror_plasma.magnetic_field import StraightMagneticField
from mirror_plasma.ion_species import Hydrogen
from mirror_plasma.mirror_plasma import MirrorPlasma
from mirror_plasma.config import MirrorPlasmaConfig
from mirror_plasma.plasma_state import (
    MirrorPlasmaConfig,
    MirrorPlasmaState,
    MirrorPlasmaParams,
)
from mirror_plasma.parallel_physics import (
    CentrifugalPotential,
    InitialPhiValue,
    ParallelCurrent,
    IonPastukhovLossRate,
    ElectronPastukhovLossRate,
    Xi_i,
)
import mirror_plasma.sources as S
from manta.jax import State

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

nCells = 22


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
    "tau": 10000.0,
    "LowerBoundary": 0.0,
    "UpperBoundary": 1.0,
    "RelativeTolerance": 1e-2,
    "AbsoluteTolerance": [1e-3],
    "MinStepSize": 1e-10,
    "delta_t": 0.01,
}


MP = MirrorPlasma(CMFX, solver_config)

params = MP.params
if params.Config.useConstantVoltage:
    E = jnp.array(data.variables["VoltageError"][:])
    I = jnp.array(data.variables["VoltageErrorIntegral"][:])
    Current = jnp.array(data.variables["RadialCurrent"][:])

else:
    E = np.zeros((len(t),))
    I = np.zeros((len(t),))
    Current = np.zeros((len(t),))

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


# The fluxes with and without the artificial diffusion, from the case's own
# sigma with the params passed in: assigning MP.params does not reach the jitted
# ComputePhysics. Both parts of the AD go -- the constant one and the decaying
# start-up one. sigma is the physical flux; the solution stores minus it.
params_no_AD = eqx.tree_at(
    lambda p: (p.Config.ADFinalCoeffs, p.Config.ADCoefficient),
    params,
    (jnp.zeros(4), jnp.zeros(4)),
)


def final_fluxes(p):
    return [
        jax.vmap(
            lambda s, xx: MP.sigma(i, s, xx, t[-1], p), in_axes=(State.vmap_axes(), 0)
        )(_final_state, x)
        for i in range(4)
    ]


fluxes_ad = final_fluxes(params)
fluxes_no_ad = final_fluxes(params_no_AD)
initial_state = jax.vmap(MirrorPlasmaState.from_state, (State.vmap_axes(), 0, None))(
    _initial_state, x, params
)
states = jax.vmap(
    jax.vmap(MirrorPlasmaState.from_state, (State.vmap_axes(), 0, None)),
    in_axes=(1, None, None),
)(_all_states, x, params)
r = final_state.R * params.Constants.a

fig, axs = plt.subplots(2, 2)
ax = axs[0, 0]
# ax.plot(r,n[0,:],label="t=0")
ax.plot(r, final_state.n, label=r"$\hat{n}$")
ax.plot(r, initial_state.n, label=r"$\hat{n}$ t=0")
ax.set_box_aspect(1)
# sol = np.array(data.groups["MMS"].variables["Var0"]);
# ax.plot(r,sol[-1,:],label="MMS solution")
ax.legend()
ax.set_title(r"Density ($10^{20}$  $1/m^3$)")
ax.set_xlabel(r"r $(m)$")
ax = axs[0, 1]
ax.plot(r, final_state.Te, label=r"$\hat{T}_e$")
ax.plot(r, final_state.Ti, label=r"$\hat{T}_i$")
ax.plot(r, initial_state.Te, label=r"$\hat{T}_e$ t=0")
ax.plot(r, initial_state.Ti, label=r"$\hat{T}_i$ t=0")
ax.set_box_aspect(1)
ax.set_xlabel(r"r $(m)$")
ax.legend()
ax.set_title(r"Ion and Electron Temperatures ($keV$)")
ax = axs[1, 0]
ax.plot(r, r * final_state.omega, label=r"$v_\theta$")
ax.plot(r, r * initial_state.omega, label=r"$v_\theta$ t=0")
ax.set_box_aspect(1)
ax.legend()
ax.set_xlabel(r"r $(m)$")
# ax.set_ylabel(r"$v_\theta (m/s)$")
ax.set_title(r"Azumuthal velocity ($km/s$)")

ax = axs[1, 1]
ax.plot(r, final_state.M, label=r"M")
ax.plot(r, initial_state.M, label=r"M t=0")
ax.legend()
ax.set_xlabel(r"r $(m)$")
ax.set_title("Mach Number")
height = 10
fig.set_size_inches(height, height)


fig, axs = plt.subplots(2, 2)
flux_names = [r"$\hat{\Gamma}$", r"$\hat{\pi}$", r"$\hat{q}_i$", r"$\hat{q}_e$"]
flux_titles = [
    "Particle flux",
    "Angular momentum flux",
    "Ion heat flux",
    "Electron heat flux",
]
stored = [final_state.gamma, final_state.Pi, final_state.qi, final_state.qe]
for i, ax in enumerate(axs.flat):
    ax.plot(r, -stored[i], label=flux_names[i] + " (solution)")
    ax.plot(r, fluxes_ad[i], "--", label=flux_names[i] + " (recomputed)")
    ax.plot(r, fluxes_no_ad[i], label=flux_names[i] + " without AD")
    ax.set_box_aspect(1)
    ax.set_xlabel(r"r $(m)$")
    ax.set_title(flux_titles[i] + " (normalised)")
    ax.legend()
height = 10
fig.set_size_inches(height, height)


if params.Config.useConstantVoltage:
    fig, ax = plt.subplots()
    ax.plot(t * params.Constants.NormalizingTime(), Current * params.Constants.I0())
    ax.set_title("Current")
    fig, ax = plt.subplots()
    ax.plot(t * params.Constants.NormalizingTime(), E)
    ax.set_title("Error")
    fig, ax = plt.subplots()
    ax.plot(t * params.Constants.NormalizingTime(), I)
    ax.set_title("Integral")

Voltage = jax.vmap(jax.scipy.integrate.trapezoid, in_axes=(0, None))(
    states.omega * params.Constants.omega0 / states.VPrime, x
)

fig, ax = plt.subplots()
ax.plot(t * params.Constants.NormalizingTime(), Voltage)
ax.set_title("Voltage")
print(f"Final voltage: {Voltage[-1]}")
fig, ax = plt.subplots()
ax.plot(
    r,
    params.Constants.IonElectronEnergyExchange(
        final_state.n, final_state.pe, final_state.pi
    ),
)

viscous_heating = jax.vmap(
    S.ViscousHeating, in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None)
)(final_state, x, t, params)
potential_heating = jax.vmap(
    S.IonPotentialHeating, in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None)
)(final_state, x, t[-1], params)
energy_exchange = jax.vmap(
    params.Constants.IonElectronEnergyExchange,
    in_axes=(0),
)(final_state.n, final_state.pe, final_state.pi)
uniform_heat_source = jax.vmap(
    S.UniformHeatSource, in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None)
)(final_state, x, t, params)
ion_parallel_heat_loss = jax.vmap(
    S.IonParallelHeatLosses, in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None)
)(final_state, x, t, params)
charge_exchange_heat_loss = jax.vmap(
    S.ChargeExchangeHeatLosses, in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None)
)(final_state, x, t, params)
#
# total_ion_source = (
#     viscous_heating
#     + potential_heating
#     + energy_exchange
#     - ion_parallel_heat_loss
#     - charge_exchange_heat_loss
# )
#
fig, ax = plt.subplots()
ax.plot(r, viscous_heating, label="viscous heating")
ax.plot(r, potential_heating, label="potential_heating")
ax.plot(r, energy_exchange, label="energy_exchange")
ax.plot(r, -ion_parallel_heat_loss, label="ion_parallel_heat_loss")
ax.plot(r, -charge_exchange_heat_loss, label="charge_exchange_heat_loss")
# ax.plot(r, total_ion_source, label="total_ion_source")
ax.legend()

jxb_force = S.JxBForce(final_state, x, t, params)
parallel_angular_momentum_losses = jax.vmap(
    S.ParallelAngularMomentumLosses,
    in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None),
)(final_state, x, t, params)
charge_exhance_momentum_losses = jax.vmap(
    S.ChargeExchangeMomentumLosses,
    in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None),
)(final_state, x, t, params)

fig, ax = plt.subplots()
ax.plot(r, jxb_force, label="jxb_force")
ax.plot(r, -parallel_angular_momentum_losses, label="parallel_angular_momentum_losses")
ax.plot(r, -charge_exhance_momentum_losses, label="charge_exhance_momentum_losses")
ax.legend()

particle_source = jax.vmap(
    S.ParticleSource,
    in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None),
)(final_state, x, t[-1], params)
ionization_source = jax.vmap(
    S.IonizationSource,
    in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None),
)(final_state, x, t, params)
parallel_particle_losses = jax.vmap(
    S.ParallelParticleLosses,
    in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None),
)(final_state, x, t, params)

fig, ax = plt.subplots()
ax.plot(r, particle_source, label="particle_source")
ax.plot(r, ionization_source, label="ionization_source")
ax.plot(r, -parallel_particle_losses, label="parallel_particle_losses")
ax.legend()

alpha_heating = jax.vmap(
    S.AlphaHeating,
    in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None),
)(final_state, x, t, params)
radiation_heat_losses = jax.vmap(
    S.RadiationHeatLosses,
    in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None),
)(final_state, x, t, params)
electron_parallel_heat_losses = jax.vmap(
    S.ElectronParallelHeatLosses,
    in_axes=(MirrorPlasmaState.vmap_axes(), 0, None, None),
)(final_state, x, t, params)

fig, ax = plt.subplots()
ax.plot(r, alpha_heating, label="alpha_heating")
# ax.plot(r, -radiation_heat_losses, label="radiation_heat_losses")
# ax.plot(r, -energy_exchange, label="energy_exchange")
# ax.plot(r, -electron_parallel_heat_losses, label="electron_parallel_heat_losses")
ax.legend()

plt.show()

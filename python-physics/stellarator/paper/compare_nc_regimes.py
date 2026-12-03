import matplotlib.pyplot as plt
import jax.numpy as jnp
import numpy as np
import netCDF4
from yancc import Field, UniformPitchAngleGrid, solve_mdke
from yancc.species import Electron, Species, _nustar, _Estar, LocalMaxwellian
import desc.io
from desc.grid import LinearGrid
import manta
import jax
from jax.sharding import PartitionSpec, NamedSharding
import equinox as eqx

P = PartitionSpec
devices = jax.devices()
print(devices)
mesh = jax.make_mesh(
    (jax.device_count(),), ("axis",), axis_types=(jax.sharding.AxisType.Auto,)
)
data_sharding = NamedSharding(
    mesh,
    P(
        "axis",
    ),
)


def load_and_rescale(name):
    eq = desc.examples.get(name)

    return desc.compat.rescale(
        eq, L=("a", 1.7), B=("<B>", 5.86), scale_pressure=False, copy=True, verbose=1
    )


# Magnetic field on a flux surface (here from a BOOZ_XFORM file).

eqs_high = desc.io.load("eq_aux_high_col_all_equilibria.h5")
eqs_low = desc.io.load("eq_aux_all_equilibria.h5")

# The MaNTA run behind each optimisation: its last objective evaluation, on
# the family's final equilibrium, which is therefore the one V' is taken
# from; and the Normalization it was run with (n0 in m^-3, T0 in eV)
manta_runs = {
    "A": ("stellarator_opteq_aux_high_col.nc", eqs_high[-1], {"n0": 1e20, "T0": 1000.0}),
    "B": ("stellarator_opteq_aux.nc", eqs_low[-1], {"n0": 1e19, "T0": 1000.0}),
}
# manta_runs = {}
plot_single_row = True

# The speeds x = v / v_th a heat flux samples. A species' energy flux driven
# by its temperature gradient is the Maxwellian integral of the
# monoenergetic D11, which in physical units goes as v^3, so in K = x^2 its
# weight is K^(1/2) e^-K K^2 K^(3/2) = K^4 e^-K: a Gamma(5) distribution,
# whose 10%, 50% and 90% points these are. nu* falls steeply with x (as x^-4
# at large x), so the shaded band runs from the 90% point's nu* to the 10%.
X_HEAT = np.sqrt([2.43259103, 4.67090888, 7.99358959])

# MaNTA's ion species, DeuteriumTritium in ion_species.py: mass 2.5, charge 1
Ion = Species(2.5, 1)


def manta_local_state(nc_file, eq, rho, normalization):
    """Density [m^-3], electron and ion temperatures [eV] and E_rho [V] at
    rho, last time slice.

    The transported variables are V' n and (3/2) V' n T_s, with
    V' = V_r(rho) / V(rho_last) and rho_last the last MaNTA node, as the
    drivers build it (objective_from_user_fun), so T_s needs no V' and n
    takes it from `eq`. Er is in T0/e per unit rho: under ErModel = Diffusive
    the variable V' Er (an "Er" group), otherwise the auxiliary Er itself (a
    top-level variable). It reaches yancc as Er * T0, as in dke_sol.py.
    """
    with netCDF4.Dataset(nc_file) as d:
        x = d["x"][:]
        Vn = np.interp(rho, x, d["Density/u"][-1, :])
        Vue = np.interp(rho, x, d["ElectronEnergy/u"][-1, :])
        Vui = np.interp(rho, x, d["IonEnergy/u"][-1, :])
        if "Er" in d.groups:
            Er, Er_has_Vp = np.interp(rho, x, d["Er/u"][-1, :]), True
        else:
            Er, Er_has_Vp = np.interp(rho, x, d["Er"][-1, :]), False
        nodes = manta.getNodes(
            np.asarray(d["Grid/CellBoundaries"][:]), int(d["Grid/PolyOrder"][...])
        )

    def at(rho_, key):
        grid = LinearGrid(rho=np.array([rho_]), M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
        return float(grid.compress(eq.compute(key, grid=grid)[key])[0])

    Vp = at(rho, "V_r(r)") / at(nodes[-1], "V(r)")
    n = Vn / Vp * normalization["n0"]
    Te = 2.0 / 3.0 * Vue / Vn * normalization["T0"]
    Ti = 2.0 / 3.0 * Vui / Vn * normalization["T0"]
    Erho = (Er / Vp if Er_has_Vp else Er) * normalization["T0"]
    return n, Te, Ti, Erho


# example_equilibria = ["precise_QH", "W7-X"]
example_equilibria = []

# eq_qh = load_and_rescale("precise_QH")

# eq_aries = desc.examples.get("ARIES-CS")


eq_w7x = load_and_rescale("W7-X")
#
example_eqs = []
for name in example_equilibria:
    example_eqs.append(load_and_rescale(name))

eq0 = eqs_low[0]
eq_low = eqs_low[-1]
eq_high = eqs_high[-1]

species = [
    LocalMaxwellian(
        Electron,
        temperature=15.0e3,  # eV
        density=1.0e20,  # 1/m^3
        dTdrho=-2.0e3,
        dndrho=-0.4e20,
    )
]


def compute_Dij(nu, field, species, Er=-1e3):
    # Uniform finite-difference grid in pitch angle.
    pitchgrid = UniformPitchAngleGrid(171)
    # Monoenergetic drives.
    erhohat = _Estar(species[0], field, Er, 1.0)  # E_rho / v   [V*s/m]

    sol, _ = solve_mdke(
        field,
        pitchgrid,
        erhohat,
        nu,
        verbose=0,
        rtol=1e-5,
        multigrid_options={"smooth_solver": "dense", "max_grids": 3},
    )

    Dij = sol.get("Dij")
    return Dij[0, 0], Dij[2, 0]


# The scan is in the monoenergetic nu* = nu R0 / (iota v); solve_mdke takes
# nuhat = nu / v [1/m], so each field converts with its own R0 / iota and every
# equilibrium and surface covers the same nu*. (This used to pass logspace(-5, 0)
# as nuhat and label it nu*, which put each curve off by R0 / iota, ~25 here.)
nustars = jnp.logspace(-4, 1, 20)
nustars_dev = jax.device_put(nustars, data_sharding)

fun = eqx.filter_jit(
    eqx.filter_vmap(compute_Dij, in_axes=(0, None, None, None), out_axes=(0, 0))
)

rhos = [0.1, 0.5, 0.8]
names = ["initial", "A", "B", "W7-X"] + example_equilibria
eqs = [eq0, eq_high, eq_low, eq_w7x] + example_eqs
colors = ["r", "b", "g", "c", "m"]

plt.rcParams.update({"font.family": "serif", "font.size": 10})

if plot_single_row:
    fig = plt.figure(figsize=(10.0, 4.0), layout="constrained")
else:
    fig = plt.figure(figsize=(5, 2.5 * len(rhos)), layout="constrained")
    subfigs = fig.subfigures(len(rhos), 1, wspace=0, hspace=0.1)

if plot_single_row:
    axs = fig.subplots(1, 3, sharex=True)
for rho, i in zip(rhos, range(0, len(rhos))):
    print(f"Solving at rho={rho}")
    if not plot_single_row:
        axs = subfigs[i].subplots(1, 2, sharex=True)

    for e, n, c in zip(eqs, names, colors):
        print(f"Solving mdke for {n}")
        field = Field.from_desc(e, rho, 43, 71)
        nuhats = nustars_dev * jnp.abs(field.iota) / field.R_major
        local = None
        if n in manta_runs:
            # the plasma MaNTA reached at this rho: its Er drives the mdke
            # (normalised with the electrons), and the electron and ion nu*
            # place the dashed and dotted lines. Neither reads the gradients
            nc_file, run_eq, normalization = manta_runs[n]
            ne, Te, Ti, Erho = manta_local_state(nc_file, run_eq, rho, normalization)
            local = LocalMaxwellian(
                Electron, temperature=Te, density=ne, dTdrho=0.0, dndrho=0.0
            )
            # quasineutral with Z = 1
            local_i = LocalMaxwellian(
                Ion, temperature=Ti, density=ne, dTdrho=0.0, dndrho=0.0
            )
            d11, d31 = fun(nuhats, field, [local], Erho)
        else:
            d11, d31 = fun(nuhats, field, species, -1e3)
        if plot_single_row:
            axs[i].loglog(nustars, d11, label=n, color=c)
        else:
            axs[0].loglog(nustars, d11, label=n, color=c)
            axs[1].loglog(nustars, jnp.abs(d31), label=n, color=c)
        if local is not None:
            # The nu* each species' heat flux samples: nu*(x) at the speeds
            # carrying the middle 80% of its energy weight (see X_HEAT),
            # pitch-angle scattering off both species
            nu_e = [float(_nustar(local, field, x, local_i)) for x in X_HEAT]
            nu_i = [float(_nustar(local_i, field, x, local)) for x in X_HEAT]
            print(
                f"{n}: n = {ne:.3e} m^-3, T_e = {Te:.1f} eV, T_i = {Ti:.1f} eV, "
                f"E_rho = {Erho:.3e} V at rho={rho}; heat-flux nu* "
                f"electrons {nu_e[2]:.3g}..{nu_e[0]:.3g} (peak {nu_e[1]:.3g}), "
                f"ions {nu_i[2]:.3g}..{nu_i[0]:.3g} (peak {nu_i[1]:.3g})"
            )
            # the electrons' band only: the curves are solved with Er
            # normalised at the electron speed, so theirs is the band the
            # curves describe (the ions' is printed above)
            for a in [axs[i]] if plot_single_row else axs:
                a.axvspan(nu_e[2], nu_e[0], color=c, alpha=0.15, lw=0)
                a.axvline(nu_e[1], color=c, linestyle="--", lw=0.8)

    if plot_single_row:
        axs[i].set_xlabel(r"$\nu^*$")
        axs[i].set_ylabel(r"$\hat{D}_{11}$")
        axs[i].legend()
        axs[i].set_box_aspect(1)
        axs[i].set_title(rf"$\rho={rho}$", x=0.5, fontsize=10)
    else:
        subfigs[i].suptitle(rf"$\rho={rho}$", x=0.5, fontsize=10)
        axs[0].set_ylabel(r"$\hat{D}_{11}$")
        axs[1].set_ylabel(r"$|\hat{D}_{31}|$")
        for a in axs:
            a.legend()
            a.set_box_aspect(1)

        if i == len(rhos) - 1:
            axs[0].set_xlabel(r"$\nu^*$")
            axs[1].set_xlabel(r"$\nu^*$")

print("done")

fig.savefig("figs/nc_mdke_compare.pdf", dpi=500)
plt.show()

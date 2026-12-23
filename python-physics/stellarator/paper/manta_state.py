"""The local plasma state of a MaNTA run, as the neoclassical comparison
scripts (compare_nc_regimes.py, compare_nc_regimes_resolution.py) read it."""

import netCDF4
import numpy as np
from desc.grid import LinearGrid
from yancc.species import Species

import manta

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


def manta_local_gradients(nc_file, eq, rho):
    """(n'/n, Te'/Te, Ti'/Ti) per unit rho at rho, last time slice: the
    gradients that go with `manta_local_state`.

    Of the run's own q = d(V' u)/drho. V' cancels from the temperatures; the
    density keeps V''/V', taken from `eq`.
    """
    with netCDF4.Dataset(nc_file) as d:
        x = d["x"][:]
        dln = {
            name: np.interp(rho, x, d[name + "/q"][-1, :])
            / np.interp(rho, x, d[name + "/u"][-1, :])
            for name in ("Density", "ElectronEnergy", "IonEnergy")
        }
    grid = LinearGrid(rho=np.array([rho]), M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
    data = eq.compute(["V_r(r)", "V_rr(r)"], grid=grid)
    Vp, Vpp = (float(grid.compress(data[k])[0]) for k in ("V_r(r)", "V_rr(r)"))
    n = dln["Density"]
    return (
        float(n - Vpp / Vp),
        float(dln["ElectronEnergy"] - n),
        float(dln["IonEnergy"] - n),
    )

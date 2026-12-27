import os
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import numpy as np
import desc.io
import paper_style

paper_style.use(font_size=8)


os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


def load(eq, fname):

    data = Dataset(fname)
    x = np.array(data.variables["x"][:])
    nv = np.array(data.groups["Density"].variables["u"][:])
    uiv = np.array(data.groups["IonEnergy"].variables["u"][:])
    uev = np.array(data.groups["ElectronEnergy"].variables["u"][:])

    Er = np.array(data.variables["Er"][:])
    data.close()

    desc_grid = desc.grid.LinearGrid(rho=x, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
    desc_data = eq.compute(["V(r)", "V_r(r)"], grid=desc_grid)
    V = desc_grid.compress(desc_data["V(r)"])
    Vp = desc_grid.compress(desc_data["V_r(r)"]) / V[-1]
    n = nv[-1, :] / Vp
    p_i = 2.0 / 3.0 * uiv[-1, :] / Vp
    p_e = 2.0 / 3.0 * uev[-1, :] / Vp
    Ti = p_i / n
    Te = p_e / n
    return x, n, Ti, Te, Er[-1, :]


# random eqs

eq_names = [f"eq_random{i}" for i in range(0, 5)]
fs = ["stellarator_opt" + _name + "_acc.nc" for _name in eq_names]

eqs = []
for _name in eq_names:
    eqs.append(desc.io.load(_name + "_all_equilibria.h5")[-1])

colors = paper_style.CYCLE
markers = paper_style.MARKERS
names = eq_names
# nc compare eqs

# _eqA = desc.io.load("eq_aux_high_col_all_equilibria.h5")
# _eqB = desc.io.load("eq_aux_all_equilibria.h5")
#
# fs = ["stellarator_opteq_aux_high_col_acc.nc", "stellarator_opteq_aux_acc.nc"]
# eqs = [_eqA[-1], _eqB[-1]]
norm = None
# norm = [20, 19]

# names = ["A", "B"]
# colors = ["r", "b"]

linspecs = ["--", "-"]
fig, ax = plt.subplots(1, 3, figsize=(5.0, 2.0), constrained_layout=True)

# if norm is not None:
#     nax = [ax[0], ax[0].twinx()]
# else:
#     nax = [ax[0], ax[0]]
nax = ax[0]
for i in range(0, len(eq_names)):
    x, n, Ti, Te, Er = load(eqs[i], fs[i])

    if norm is not None:
        nax[i].plot(x, n, color=colors[i], label=names[i], linewidth=1.5, **markers[i])
        nax[i].set_xlabel(r"$\rho$")
        nax[i].set_ylabel(rf"n $(10^{{{norm[i]}}} m^{-3})$", color=colors[i])
        nax[i].tick_params(axis="y", labelcolor=colors[i])
    else:
        nax.plot(x, n, color=colors[i], label=names[i], linewidth=1.5, **markers[i])
        nax.set_xlabel(r"$\rho$")
        nax.set_ylabel(r"n $(10^{20} m^{-3})$")
    ax[0].set_box_aspect(1)

    ax[1].plot(
        x,
        Ti,
        color=colors[i],
        linestyle=linspecs[0],
        label=rf"$T_i$, {names[i]}",
        linewidth=1.5,
        **markers[i],
    )
    ax[1].plot(
        x,
        Te,
        color=colors[i],
        linestyle=linspecs[1],
        label=rf"$T_e$, {names[i]}",
        linewidth=1.5,
        **markers[i],
    )
    ax[1].set_xlabel(r"$\rho$")
    ax[1].set_ylabel("T (keV)")
    ax[1].set_box_aspect(1)

    ax[2].plot(x, Er, color=colors[i], label=names[i], linewidth=1.5, **markers[i])
    ax[2].set_xlabel(r"$\rho$")
    ax[2].set_ylabel("Er (kV/m)")
    ax[2].set_box_aspect(1)

if norm is not None:
    handles1, labels1 = nax[0].get_legend_handles_labels()
    handles2, labels2 = nax[1].get_legend_handles_labels()

    # 2. Pass combined lists to the topmost axis legend
    nax[1].legend(handles1 + handles2, labels1 + labels2)
else:
    nax.legend()
ax[1].legend()

ax[2].legend()
# ax[2].set_ylim(bottom=-100)
fig.suptitle("Profiles from optimized stellarator")
fig.savefig("figs/optimized_profiles.pdf", dpi=500)
plt.show()

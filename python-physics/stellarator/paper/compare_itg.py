"""The ITG heat flux at the start and end of a desc-optimize.py run.

    python compare_itg.py <name> [stage] [--configs FILE] [--run-dir DIR]
                          [--manta final|acc]

The run is a configuration of the configs file (paper/configs.py by
default), as desc-optimize.py runs it: its physics (base_config's operating
point, through aux_setup.stellarator_config), its normalisation (n0_norm, and
a and B0 from the family's first equilibrium, as the optimiser takes them),
yancc's resolution and the field lines the ITG flux averages over. Its files
are in --run-dir (default here): the family <eq_name>_all_equilibria.h5, and
MaNTA's state from the final objective evaluation, stellarator_opt<eq_name>.nc
(--manta final, on the family's last equilibrium) or the accepted state,
..._acc.nc (--manta acc).

MaNTA's final ion temperature (and with evolve_density, its density,
electron temperature and Er) is put on the first and last equilibrium, and
the network's ITG flux plotted for each, so the change is the geometry's
alone. The ITG proxy is built once, on the first equilibrium, as the
optimiser builds it. Writes figs/<eq_name>_compare_itg.pdf.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import base_config

p = argparse.ArgumentParser(
    description=__doc__.split("\n\n")[0],
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
p.add_argument("name", help="a desc-optimize.py configuration, NAME or NAME:STAGE")
p.add_argument("index", nargs="?", type=int, help="the stage of a staged entry")
p.add_argument("--configs", help="the configs file (default paper/configs.py)")
p.add_argument("--run-dir", default=".", help="where the run's outputs are")
p.add_argument("--manta", choices=("final", "acc"), default="final")
p.add_argument("--nrho", type=int, default=37)
args = p.parse_args()

if args.configs:
    base_config.use_configs(args.configs)
name, index = (
    base_config.split_name(args.name) if args.index is None else (args.name, args.index)
)
cfg = base_config.get_config(name, index)
if not cfg["use_itg"]:
    sys.exit(f"{args.name} runs without the ITG term (use_itg)")
base_config.apply_test_flux(cfg)

import desc.io
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import paper_style
from interpax import Akima1DInterpolator
from netCDF4 import Dataset

import aux_setup
from config import (
    StellaratorConfig,
    StellaratorParams,
    field_norm_from_eq,
    normalization_args,
)
from itg_wrapper import itg_field_lines, make_itg_builder
from manta.jax import State
from stellarator_multichannel import vmap_axes_wfield
from stellarator_state import StellaratorState
from yancc_wrapper import yancc_data

out = aux_setup.outputs(cfg)
eq_name = out["eq_name"]
family_file = os.path.join(args.run_dir, out["family_file"])
manta_file = os.path.join(
    args.run_dir, out["fname"] + ("_acc" if args.manta == "acc" else "") + ".nc"
)
for f in (family_file, manta_file):
    if not os.path.exists(f):
        sys.exit(f"{args.name}: no {f} (see --run-dir)")
print(f"{args.name}: {family_file}, {manta_file}")

eqs = desc.io.load(family_file)
eq_initial, eq_final = eqs[0], eqs[-1]

st_config = aux_setup.stellarator_config(cfg)
evolve_density = cfg["evolve_density"]
rho_upper = cfg["grid"]["rho_upper"]
# the optimiser's normalisation: n0_norm, and a and B0 from the family's
# first equilibrium. The ITG flux takes its gyro-Bohm value at these a and
# B0, so this sets the flux itself, not only its units.
normalization = {"n0": cfg["n0_norm"], **field_norm_from_eq(eq_initial)}
# the state the optimiser's first solve saw (aux_setup.optimiser_start), not
# the family's raw first member: that is loosely solved at the surface's own
# resolution, ~1000x the start's force error, and its profiles come out noisy
eq_initial = aux_setup.optimiser_start(eq_initial, cfg, aux_setup.grid(cfg)[1])
params = StellaratorParams(
    StellaratorConfig(rhoUpper=rho_upper, **st_config),
    **normalization_args(normalization),
)
yancc_ntheta, yancc_nzeta, yancc_res = aux_setup.yancc_settings(cfg)

rho = jnp.linspace(0.01, rho_upper, args.nrho)


def make_state_from_output(rho):
    with Dataset(manta_file, "r") as data:
        x = jnp.array(data.variables["x"][:])

        def at(group, var):
            return Akima1DInterpolator(
                x, jnp.array(data.groups[group].variables[var][:][-1, :])
            )(rho)

        ui, duidx = at("IonEnergy", "u"), at("IonEnergy", "q")
        if evolve_density:
            n, dndx = at("Density", "u"), at("Density", "q")
            ue, duedx = at("ElectronEnergy", "u"), at("ElectronEnergy", "q")
            if "Er" in data.groups:
                Er = at("Er", "u")
            else:
                Er = Akima1DInterpolator(
                    x, jnp.array(data.variables["Er"][:][-1, :])
                )(rho)
            Variable = jnp.stack([n, ui, ue]).transpose()
            Derivative = jnp.stack([dndx, duidx, duedx]).transpose()
            Er = jnp.asarray(Er)[:, None]
        else:
            Variable = jnp.asarray(ui)[:, None]
            Derivative = jnp.asarray(duidx)[:, None]
            Er = jnp.zeros(Variable.shape)

    return State.from_manta(
        {
            "Variable": Variable,
            "Derivative": Derivative,
            "VariableDot": jnp.zeros(Variable.shape),
            "Flux": jnp.zeros(Variable.shape),
            "Aux": Er,
            "Scalars": [],
        }
    )


paper_style.use()
fig, ax = plt.subplots()
fig2, ax2 = plt.subplots()

state_ = make_state_from_output(rho)
# Built once, on the first equilibrium, as the driver builds it: the builder
# fixes the flux tubes' toroidal extent there, and MaNTA evaluated the final
# equilibrium with that extent, not one re-solved on it.
builder = make_itg_builder(
    st_config,
    eq_initial,
    rho_upper,
    alpha=itg_field_lines(cfg["itg_field_lines"]),
    gate_width=cfg["itg_gate_width"],
)

for eq, label, style in zip(
    [eq_initial, eq_final],
    ["Initial", "Optimized"],
    [paper_style.INITIAL, paper_style.final(cfg)],
):
    yancc_wrapper = yancc_data.from_eq(
        rho, eq=eq, nt=yancc_ntheta, nz=yancc_nzeta, **yancc_res
    )
    itg_wrapper = builder(eq.params_dict)
    fields, vp, vpp = yancc_wrapper.get_fields()
    state = jax.vmap(
        StellaratorState.from_state, in_axes=(State.vmap_axes(), 0, 0, 0, None)
    )(state_, rho, vp, vpp, params)

    Qi = jax.vmap(itg_wrapper, in_axes=vmap_axes_wfield)(
        state_,
        rho,
        0.0,
        fields,
        vp,
        vpp,
        yancc_wrapper.pitchgrid,
        yancc_wrapper.speedgrid,
        params,
        True,
    )[0][1]
    # Qi is MaNTA's normalised flux, -V' <q . grad rho> / HeatNorm; times
    # HeatNorm that is V' <q . grad rho> in W/m^3, and times a it is
    # V' <q . grad r> in W/m^2, r = a rho with the a the gyro-Bohm value used
    ax.semilogy(
        rho,
        -jnp.array(Qi)
        * params.constants.HeatEquationNormalization()
        * params.constants.a
        * 1e-6,
        label=label,
        **style,
    )

ax2.plot(rho, state.n, label="n")
ax2.plot(rho, state.Ti, label="Ti")
ax2.legend()

ax.set_xlabel(r"$\rho$")
ax.set_ylabel(r"$V'Q_{ITG}$ (MW/$m^2$)")
ax.legend()
ax.set_box_aspect(1)
fig.tight_layout()
os.makedirs("figs", exist_ok=True)
fig.savefig(f"figs/{eq_name}_compare_itg.pdf", dpi=500)
print(f"wrote figs/{eq_name}_compare_itg.pdf")
plt.show()

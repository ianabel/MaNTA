#!/usr/bin/env python
"""A LaTeX table of desc-optimize.py runs' sources: for each run, the content
its source scalars hold fixed (the stored energy, and with the density
evolving the particle content) as a header row, then the heating power --
in bold -- and the particle source at the start and at the end of the
optimisation.

    python sources_table.py eq_aux_high_col=A eq_aux_low_col=B \\
        --out tables/sources.tex
    python sources_table.py eq_random0 eq_random1 --run-dir runs/ --out random.tex

Each run is CONFIG[:STAGE][=LABEL], a configuration of the configs file
(--configs, default paper/configs.py); the label (default the name) heads
its block, and the stage (default the last) is only the configuration whose
physics is read -- every stage of a run writes the same files. --run-dir is
where the runs' outputs are (default here), once for all or once per run.

Where the values come from:

* final heights: the last slice of the run's stellarator_opt<eq_name>_acc.nc,
  the accepted point the optimisation ended on (its scalars NBIPower or
  ECHPower, and ParticleSourceHeight with the density evolving);
* initial heights: stellarator_opt<eq_name>_initial.nc, which desc-optimize.py
  keeps from its first solve; for a run made before it did, the initial
  solve is redone here, on the equilibrium the optimiser started from
  (aux_setup.optimiser_start, as compare_itg_gb.py does) -- one MaNTA solve
  per run, so run it where the runs ran. --no-recompute leaves them out;
* totals: a height h is the peak of a Gaussian source density, so the total
  is h ref * int shape(rho) V_r(rho) drho over that equilibrium (the first
  member of the family, prepared, or the last), ref being the physical value
  of the scalar's units (config.reference_values) at the run's normalisation
  -- n0_norm and a, B0 from the family's first member, as the optimiser
  takes them;
* the set content: the target profile the scalar constraint holds (the
  scalar's target, StellaratorTransport.scalar_target) integrated over the
  start's volume: W = int (3/2) n T dV summed over ions and electrons, in MJ, and
  N = int n dV, the particle content.

Prints every number as well, so the table can be checked against the logs.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # the stellarator modules

import base_config  # noqa: E402

p = argparse.ArgumentParser(
    description=__doc__.split("\n\n")[0],
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
p.add_argument("runs", nargs="+", help="CONFIG[:STAGE][=LABEL]")
p.add_argument("--configs", help="the configs file (default paper/configs.py)")
p.add_argument(
    "--run-dir",
    action="append",
    help="where the runs' outputs are: once for every run, or once per run",
)
p.add_argument("--out", default=None, help="write the table here (.tex)")
p.add_argument(
    "--no-recompute",
    action="store_true",
    help="leave out the initial values of a run without an _initial.nc",
)
p.add_argument("--caption", default="Source powers before and after optimisation.")
p.add_argument("--label", default="tab:sources")
args = p.parse_args()

run_dirs = args.run_dir or ["."]
if len(run_dirs) not in (1, len(args.runs)):
    p.error(f"--run-dir: once, or once per run ({len(args.runs)}), not {len(run_dirs)}")
run_dirs = run_dirs * len(args.runs) if len(run_dirs) == 1 else run_dirs

if args.configs:
    base_config.use_configs(args.configs)

import numpy as np  # noqa: E402
import desc.io  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import interpax  # noqa: E402
from desc.grid import LinearGrid  # noqa: E402
from netCDF4 import Dataset  # noqa: E402

import aux_setup  # noqa: E402
from config import (  # noqa: E402
    StellaratorConfig,
    StellaratorParams,
    field_norm_from_eq,
    normalization_args,
    reference_values,
)
from sources import SourceScalar, scalar_kinds, source_shape  # noqa: E402
from stellarator_multichannel import StellaratorTransport  # noqa: E402

N_QUAD = 64  # Gauss-Legendre points for the radial integrals

HEAT = {"Ion": "NBI, ions", "Electron": "ECH, electrons"}


def parse_run(arg):
    spec, _, label = arg.partition("=")
    name, index = base_config.split_name(spec)
    return name, index, label or spec


def last_scalars(path):
    """{scalar name: (value at the last slice, units kind)} of a MaNTA output."""
    out = {}
    with Dataset(path) as d:
        for name, v in d.variables.items():
            if v.dimensions == ("t",) and name != "t" and "units" in v.ncattrs():
                out[name] = (float(np.asarray(v[:])[-1]), v.getncattr("units"))
    return out


def quadrature(rho_upper):
    x, w = np.polynomial.legendre.leggauss(N_QUAD)
    return 0.5 * rho_upper * (x + 1.0), 0.5 * rho_upper * w


def volume_derivative(eq, rho):
    """DESC's dV/drho [m^3] at rho."""
    grid = LinearGrid(rho=rho, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
    return np.asarray(grid.compress(eq.compute("V_r(r)", grid=grid)["V_r(r)"]))


def scalar_name(kind, st_config):
    if kind == SourceScalar.ParticleSourceHeight:
        return "ParticleSourceHeight"
    return "NBIPower" if st_config["HeatingChannel"] == "Ion" else "ECHPower"


def initial_solve(cfg, st_config, nodes, eq_start, normalization):
    """The optimiser's first solve redone on eq_start, under names of its own;
    the path of its output."""
    from itg_wrapper import itg_at, itg_field_lines, itg_rho_at_nodes, make_itg_builder
    from yancc_wrapper import yancc_data

    _, points = aux_setup.grid(cfg)
    rho = jnp.array(points)
    nt, nz, res = aux_setup.yancc_settings(cfg)
    yw = yancc_data.from_eq(rho, eq=eq_start, nt=nt, nz=nz, **res)
    builder = make_itg_builder(
        st_config,
        eq_start,
        cfg["grid"]["rho_upper"],
        rho=itg_rho_at_nodes(points),
        alpha=itg_field_lines(cfg["itg_field_lines"]),
        gate_width=cfg["itg_gate_width"],
    )
    objective = base_config.objective_spec(cfg)["manta"]
    run_cfg = {**cfg, "eq_name": f"sources_{cfg['eq_name']}_initial"}
    aux_setup.ramp_solve(
        run_cfg,
        st_config,
        nodes,
        lambda c: StellaratorTransport(
            {**c, "Normalization": normalization, "Objective": objective},
            yancc_wrapper=yw,
            itg=itg_at(builder, eq_start.params_dict),
        ),
    )
    return aux_setup.outputs(run_cfg)["fname"] + "_acc.nc"


def run_table(name, index, label, run_dir):
    cfg = base_config.get_config(name, index)
    base_config.apply_test_flux(cfg)
    out = aux_setup.outputs(cfg)
    fam_file = os.path.join(run_dir, out["family_file"])
    final_file = os.path.join(run_dir, out["fname"] + "_acc.nc")
    initial_file = os.path.join(run_dir, out["fname"] + "_initial.nc")
    for f in (fam_file, final_file):
        if not os.path.exists(f):
            print(f"{label}: no {f}; left out")
            return None

    st_config = aux_setup.stellarator_config(cfg)
    rho_upper = cfg["grid"]["rho_upper"]
    nodes, points = aux_setup.grid(cfg)
    fam = desc.io.load(fam_file)
    normalization = {"n0": cfg["n0_norm"], **field_norm_from_eq(fam[0])}
    params = StellaratorParams(
        StellaratorConfig(rhoUpper=rho_upper, **st_config),
        **normalization_args(normalization),
    )
    ref = reference_values(params.constants)
    kinds = scalar_kinds(params)
    if not kinds:
        print(f"{label}: {name} has no source scalars; left out")
        return None

    eq_start = aux_setup.optimiser_start(fam[0], cfg, points)
    eq_final = fam[-1]
    x, w = quadrature(rho_upper)
    Vr = {"initial": volume_derivative(eq_start, x), "final": volume_derivative(eq_final, x)}

    # the set contents, on the start's volume
    vr_interp = interpax.Akima1DInterpolator(x, Vr["initial"], check=False)
    content = {}
    for s, kind in enumerate(kinds):
        integrand = np.asarray(
            StellaratorTransport.scalar_target(params, s, x, lambda r: vr_interp(r))
        )
        content[kind] = float(w @ integrand)  # in n0 T0 m^3, or n0 m^3

    values = {"final": last_scalars(final_file)}
    if os.path.exists(initial_file):
        values["initial"] = last_scalars(initial_file)
    elif not args.no_recompute:
        print(f"{label}: no {initial_file}; redoing the initial solve")
        values["initial"] = last_scalars(
            initial_solve(cfg, st_config, nodes, eq_start, normalization)
        )
    else:
        print(f"{label}: no {initial_file}; initial values left out")

    rows = []
    for kind in kinds:
        sname = scalar_name(kind, st_config)
        _, shape = source_shape(kind, x, params)
        shape = np.asarray(shape)
        totals = {}
        for when, vals in values.items():
            if sname not in vals:
                print(f"{label}: {sname} missing from the {when} output")
                continue
            h, units = vals[sname]
            totals[when] = h * ref[units] * float(w @ (shape * Vr[when]))
        rows.append((kind, totals))

    W = content.get(SourceScalar.HeatingPower)
    N = content.get(SourceScalar.ParticleSourceHeight)
    return {
        "label": label,
        "heating": st_config["HeatingChannel"],
        "W_MJ": None if W is None else W * params.constants.n0 * params.constants.T0 * 1e-6,
        "N": None if N is None else N * params.constants.n0,
        "rows": rows,
    }


def fmt(v, scale):
    return "--" if v is None else f"{v / scale:.3g}"


def change(t):
    if "initial" not in t or "final" not in t or t["initial"] == 0:
        return "--"
    return f"{100.0 * (t['final'] / t['initial'] - 1.0):+.1f}\\%"


def latex(blocks):
    lines = [
        r"\begin{table}",
        r"  \begin{center}",
        r"\def~{\hphantom{0}}",
        r"  \begin{tabular}{lcclccc}",
        r"    Config & Stored energy (MJ) & $N$ ($10^{20}$) & Source & Initial & Final & Change \\",
        r"    \hline",
    ]
    for i, b in enumerate(blocks):
        # the run's label and set content on its first row only
        head = [
            rf"\emph{{{b['label']}}}",
            "--" if b["W_MJ"] is None else f"{b['W_MJ']:.3g}",
            "--" if b["N"] is None else f"{b['N'] / 1e20:.3g}",
        ]
        for j, (kind, t) in enumerate(b["rows"]):
            if kind == SourceScalar.HeatingPower:
                cells = [
                    rf"Heating power ({HEAT[b['heating']]}, MW)",
                    fmt(t.get("initial"), 1e6),
                    fmt(t.get("final"), 1e6),
                    change(t),
                ]
                cells = [rf"\textbf{{{c}}}" for c in cells]
            else:
                cells = [
                    r"Particle source ($10^{20}$\,s$^{-1}$)",
                    fmt(t.get("initial"), 1e20),
                    fmt(t.get("final"), 1e20),
                    change(t),
                ]
            lead = head if j == 0 else ["", "", ""]
            lines.append("     " + " & ".join(lead + cells) + r" \\")
        if i < len(blocks) - 1:
            lines.append(r"    \hline")
    lines += [
        r"  \end{tabular}",
        rf"  \caption{{{args.caption}}}",
        rf"  \label{{{args.label}}}",
        r"  \end{center}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


blocks = []
for arg, run_dir in zip(args.runs, run_dirs):
    b = run_table(*parse_run(arg), run_dir)
    if b is not None:
        blocks.append(b)
if not blocks:
    sys.exit("no run had its outputs")

for b in blocks:
    print(f"\n{b['label']}:")
    if b["W_MJ"] is not None:
        print(f"  set stored energy W = {b['W_MJ']:.6g} MJ")
    if b["N"] is not None:
        print(f"  set particle content N = {b['N']:.6g}")
    for kind, t in b["rows"]:
        unit, scale = ("MW", 1e6) if kind == SourceScalar.HeatingPower else ("1e20/s", 1e20)
        print(
            f"  {kind.name:22s} initial {fmt(t.get('initial'), scale):>8s}  "
            f"final {fmt(t.get('final'), scale):>8s} {unit}  "
            f"change {change(t).replace(chr(92), '')}"
        )

table = latex(blocks)
if args.out:
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(table)
    print(f"\nwrote {args.out}")
else:
    print("\n" + table)

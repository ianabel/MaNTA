"""Time the MaNTA term's reverse-mode Jacobian with MaNTA replaced by a stand-in.

desc-optimize-stored-energy.py with consistency on differentiates its MaNTA term
with deriv_mode="rev", jac_chunk_size=1. This builds the same term -- DESC data
on the 27 x 33 yancc grid at MaNTA's 45 nodes, yancc Fields, a custom JVP that
contracts a G_p of the real shape with the field tangent, and the
[1/G, pressure, <J.B>] residual vector -- but the custom JVP's primal is a
random G_p rather than a MaNTA run, so what is timed is DESC's side alone:
building the Jacobian through the field data, at a given resolution and chunk
size.

    python diagnostics/time_desc_rev_jac.py [--desc-res 8] [--chunk 1 16 none]

No MaNTA or yancc solve is made.
"""

import argparse
import os
import resource
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import desc.io
import yancc
from desc.grid import LinearGrid
from desc.objectives import ObjectiveFromUser, ObjectiveFunction
from desc.profiles import PowerSeriesProfile

p = argparse.ArgumentParser()
p.add_argument("--eq", default=os.path.join(here, "..", "paper", "eq5_all_equilibria.h5"))
p.add_argument("--desc-res", type=int, nargs="+", default=[4, 8])
p.add_argument("--chunk", nargs="+", default=["1", "16"])
p.add_argument("--nt", type=int, default=27)
p.add_argument("--nz", type=int, default=33)
p.add_argument("--bootstrap", action="store_true", default=True)
p.add_argument("--proximal", action="store_true", help="also through ProximalProjection")
args = p.parse_args()


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


# desc-optimize-stored-energy.py's nodes: 9 cells, degree 4
rho_upper, npoints, degree = 0.9, 9, 4
nodes = np.concatenate(([0.0], np.linspace(0.05, 0.99 * rho_upper, npoints - 1), [rho_upper]))
import manta

points = np.asarray(manta.getNodes(nodes, degree))
npts = len(points)
print(f"{npts} MaNTA nodes")


RULE_CALLS = [0]


def make_stand_in(np_field, n_obj, seed=0):
    cache = {}

    def G_p_for(ncol):
        # sized from the tangent: the field's float leaves, as objective.py's
        # v_unstack has them
        if ncol not in cache:
            cache[ncol] = jnp.asarray(
                np.random.default_rng(seed).standard_normal((n_obj * npts, ncol)) * 1e-3
            )
        return cache[ncol]

    def unstack(fields):
        arrays = eqx.filter(fields, eqx.is_inexact_array)
        return jax.vmap(lambda f: jax.flatten_util.ravel_pytree(f)[0])(arrays)

    @eqx.filter_custom_jvp
    def manta_stand_in(fields):
        flat = unstack(fields)
        out = jnp.ones(n_obj) + 0.0 * jnp.sum(flat)
        return out[:1], out[1 : 1 + npts], out[1 + npts : 1 + 2 * npts]

    @manta_stand_in.def_jvp
    def manta_stand_in_jvp(primals, tangents):
        (fields,) = primals
        (v,) = tangents
        # one per execution of the rule, i.e. per MaNTA run + adjoint in the
        # real objective; a trace counts too, which is what we want to see
        RULE_CALLS[0] += 1
        out = manta_stand_in(fields)
        v_unstack = unstack(v)  # (npts, np_field)
        G_p = G_p_for(v_unstack.shape[1])

        def contract(rows):
            return jnp.dot(rows.flatten(), v_unstack.flatten())

        d = jnp.stack(
            [contract(G_p[j * npts : (j + 1) * npts]) for j in range(n_obj)]
        )
        return out, (d[:1], d[1 : 1 + npts], d[1 + npts : 1 + 2 * npts])

    return manta_stand_in


def build_term(eq, chunk):
    grid = LinearGrid(rho=points, theta=args.nt, zeta=args.nz, NFP=eq.NFP)

    probe = None

    def fields_of(grid, data):
        d = {
            "B_sup_t": data["B^theta"],
            "B_sup_z": data["B^zeta"],
            "B_sub_t": data["B_theta"],
            "B_sub_z": data["B_zeta"],
            "Bmag": data["|B|"],
            "dBdt": data["|B|_t"],
            "dBdz": data["|B|_z"],
            "sqrtg": data["sqrt(g)"],
        }
        d = {k: grid.meshgrid_reshape(v, "rtz") for k, v in d.items()}
        d["Psi"] = grid.compress(data["Psi"] / grid.nodes[:, 0] ** 2, surface_label="rho")
        d["a_minor"] = jnp.full(grid.num_rho, data["a"])
        d["R_major"] = jnp.full(grid.num_rho, data["R0"])
        d["iota"] = grid.compress(data["iota"], surface_label="rho")
        d["rho"] = grid.compress(grid.nodes[:, 0], surface_label="rho")
        return jax.vmap(lambda x: yancc.field.Field(**x, NFP=grid.NFP))(d)

    # np_field from one evaluation
    data = eq.compute(
        ["B^theta", "B^zeta", "B_theta", "B_zeta", "|B|", "|B|_t", "|B|_z",
         "sqrt(g)", "Psi", "a", "R0", "iota"],
        grid=grid,
    )
    f0 = fields_of(grid, data)
    np_field = jax.flatten_util.ravel_pytree(
        jax.tree.map(lambda a: a[0], eqx.filter(f0, eqx.is_inexact_array))
    )[0].size
    stand_in = make_stand_in(np_field, 1 + 2 * npts)
    print(f"  np_field = {np_field}, G_p {(1 + 2 * npts) * npts} x {np_field}")

    def fun(grid, data):
        # the data keys written out, as DESC reads them from the source
        dat = (
            data["B^theta"], data["B^zeta"], data["B_theta"], data["B_zeta"],
            data["|B|"], data["|B|_t"], data["|B|_z"], data["sqrt(g)"],
            data["Psi"], data["a"], data["R0"], data["iota"],
            data["V(r)"], data["V_r(r)"], data["V_rr(r)"], data["p"],
        )
        fields = fields_of(grid, data)
        g, pi, jb = stand_in(fields)
        desc_p = grid.compress(data["p"], surface_label="rho")
        desc_jb = grid.compress(data["<J*B>"], surface_label="rho") if args.bootstrap else 0.0
        return jnp.concatenate([1 / g, pi - desc_p, jb - desc_jb])

    kw = dict(deriv_mode="rev")
    if chunk != "none":
        kw["jac_chunk_size"] = int(chunk)
    obj = ObjectiveFromUser(fun, eq, target=0.0, grid=grid, **kw)
    of = ObjectiveFunction([obj], deriv_mode="blocked")
    of.build(use_jit=False, verbose=0)
    return of


for res in args.desc_res:
    eq = desc.io.load(args.eq)
    try:
        eq = eq[-1]
    except TypeError:
        pass
    eq = eq.copy()
    eq.change_resolution(L=res, M=res, N=res, L_grid=2 * res, M_grid=2 * res, N_grid=2 * res)
    eq.current = PowerSeriesProfile(np.zeros(eq.L + 1), sym=False)
    for chunk in args.chunk:
        print(f"L=M=N={res}, chunk {chunk}:", flush=True)
        of = build_term(eq, chunk)
        x = of.x(eq)
        t0 = time.perf_counter()
        f = of.compute_scaled(x)
        t1 = time.perf_counter()
        RULE_CALLS[0] = 0
        J = np.asarray(of.jac_scaled(x))
        t2 = time.perf_counter()
        print(
            f"  compute {t1 - t0:7.1f} s   jac {J.shape} {t2 - t1:7.1f} s   "
            f"peak RSS {rss_gb():.1f} GB   rule calls in jac: {RULE_CALLS[0]}",
            flush=True,
        )
        if args.proximal:
            from desc.objectives import ForceBalance
            from desc.optimize import ProximalProjection

            prox = ProximalProjection(of, ObjectiveFunction(ForceBalance(eq=eq)), eq)
            prox.build(verbose=0)
            xr = prox.x(eq)
            RULE_CALLS[0] = 0
            t0 = time.perf_counter()
            Jp = np.asarray(prox.jac_scaled_error(xr))
            print(
                f"  proximal jac {Jp.shape} {time.perf_counter() - t0:7.1f} s   "
                f"rule calls: {RULE_CALLS[0]}",
                flush=True,
            )
        RULE_CALLS[0] = 0

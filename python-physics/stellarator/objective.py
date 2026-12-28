from datetime import time

from stellarator_multichannel import StellaratorTransport
from desc.backend import tree_unstack

# what ObjectiveFromUser.compute calls; the subclass below has to match it
from desc.compute.utils import _compute as compute_fun
from desc.objectives import ObjectiveFromUser
from yancc_wrapper import yancc_data
import yancc
import functools
import numpy as np
import equinox as eqx
import jax.numpy as jnp
import jax
from jax.experimental import io_callback
from jax.flatten_util import ravel_pytree
from manta.jax.ffi_runner import cpu_fp_dtype
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

# The last JVP's three contributions -- the field's (incl. V', V''), the ITG
# geometry's, the Dirichlet edge's -- recorded so a check can tell whether a
# gradient it verified had any ITG content at all. STELLARATOR_JVP_DEBUG=1
# also prints them.
_JVP_DEBUG = bool(os.environ.get("STELLARATOR_JVP_DEBUG"))
LAST_JVP_PARTS = {}


def _record_jvp_parts(field, itg, boundary):
    LAST_JVP_PARTS.update(
        field=np.asarray(field), itg=np.asarray(itg), boundary=np.asarray(boundary)
    )
    if _JVP_DEBUG:
        print(f"objective JVP: field {field}  itg {itg}  boundary {boundary}")


def _release_if_concrete(st, outputs):
    """Free an evaluation's StellaratorTransport once its results exist.

    Each evaluation builds its own case, and a case is never collected unless
    released (StellaratorTransport.release), so an optimisation kept every
    one: a solver, a set of fields and an adjoint problem per evaluation.
    `outputs` are the values read from the runner. Under a trace they are
    tracers and the compiled program still calls the runner by address, so
    the case has to stay.
    """
    if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(outputs)):
        return
    jax.block_until_ready(outputs)
    st.release()
    # A concrete evaluation is between Jacobians (DESC's trust region
    # evaluates each trial point before differentiating at it), so at most
    # one Jacobian's eager compilations are ever held
    if _CLEAR_EAGER_CACHE:
        _drop_eager_compilations()


def _clear_eager_cache_default():
    """Whether `_release_if_concrete` empties JAX's eager primitive cache.

    STELLARATOR_CLEAR_EAGER_CACHE=0/1 decides; unset, it is on except on
    Perlmutter (NERSC_HOST). The clear is a trade, not a fix. It bounds the
    memory the per-evaluation programs hold (see _drop_eager_compilations),
    but it also drops every program that *would* be hit again: DESC's
    compute backward, the yancc Field ops and the ITG geometry's pullback,
    all dispatched op by op because the objective is built with
    use_jit=False. Since the Jacobian became one eager vmapped pullback
    (no scan), those are the bulk of it. Measured on DESC's side alone
    (diagnostics/time_desc_rev_jac.py's stand-in, L=M=N=4, 9x11 grid, A2000
    GPU): a warm Jacobian 1.5 s and 1 compile, after a clear 8.0 s and 279
    compiles. Perlmutter's nodes have the memory to keep them, and this
    laptop has not.
    """
    import os

    flag = os.environ.get("STELLARATOR_CLEAR_EAGER_CACHE")
    if flag is not None:
        return flag.strip().lower() not in ("0", "false", "no", "off", "")
    return os.environ.get("NERSC_HOST", "").lower() != "perlmutter"


_CLEAR_EAGER_CACHE = _clear_eager_cache_default()


def _drop_eager_compilations():
    """Empty JAX's cache of eagerly executed primitives.

    DESC evaluates this objective's Jacobian eagerly (the objective is built
    with use_jit=False), and in eager mode JAX compiles each control-flow and
    FFI primitive it meets -- the scan over tangent chunks, the conds, the
    ffi_calls -- into a small program kept in `xla_primitive_callable`. Those
    programs never come back: each evaluation's runner address is an ffi_call
    attribute and each case is closed over by the conds, so every Jacobian
    compiled ~240 new ones and kept them, 330-430 MB per Jacobian here at
    na=45, nx=7. Nothing is lost by dropping them, since nothing can hit them
    again; measured, the Jacobian takes as long with the clear as without.

    Private JAX API, so a JAX that moves it gets a warning, not a crash. The
    real fix is a traced program with no per-evaluation identities in it: the
    address as an operand rather than an attribute, and conds that close over
    nothing per case.
    """
    try:
        from jax._src import dispatch

        dispatch.xla_primitive_callable.cache_clear()
    except (ImportError, AttributeError) as e:
        import warnings

        warnings.warn(f"could not clear JAX's eager primitive cache: {e!r}")
    _return_freed_memory()


def _return_freed_memory():
    """Hand memory glibc is holding free back to the OS.

    Not a leak, but it grows like one: XLA's worker threads spread a
    Jacobian's ~2 GB of temporaries over many malloc arenas, and the freed
    space was neither returned nor reused, so the resident set rose ~1.5 GB
    per Jacobian with nothing live behind it. malloc_trim returns it; glibc
    only, so anywhere else this does nothing.
    """
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def abstract_eval(yin):
    boundary_field = yin.fields_unstacked[-1]

    flat, _ = jax.flatten_util.ravel_pytree((eqx.filter(boundary_field, eqx.is_array)))
    npoints = yin.grid.num_rho
    np = len(flat) - 1 + 1 + 1

    return (
        jax.ShapeDtypeStruct((), cpu_fp_dtype),
        jax.ShapeDtypeStruct((npoints, np), cpu_fp_dtype),
        jax.ShapeDtypeStruct((npoints,), cpu_fp_dtype),
    )


def _split_tree(tree_in):
    """(fields, Vp, Vpp) or (fields, Vp, Vpp, itg) -> the four, itg None if absent."""
    if len(tree_in) == 4:
        return tree_in
    fields, Vp, Vpp = tree_in
    return fields, Vp, Vpp, None


def _itg_node_tangent(itg, itg_tangent, points, n_itg):
    """The tangent of each node's ITG geometry, ravelled as the adjoint's
    columns are: (npoints, n_itg).

    `itg_tangent` is the ITGFlux-shaped tangent DESC hands the JVP; its leaves
    are None where nothing depends on the parameters (the weights, rho, a).
    Only the signals matter -- the transported flux is normalised to the
    constants' B0 and a, not the equilibrium's B_ref (`ITGFlux.local`).
    The interpolation is monotonic (PCHIP), whose slopes are nonlinear in the
    table, so the tangent is pushed through it by a jvp rather than by
    interpolating the tangent table.
    """
    points = jnp.asarray(points)
    sig_t = getattr(itg_tangent, "signals", None)
    if sig_t is None:
        return jnp.zeros((points.shape[0], n_itg))
    _, sig_nodes_t = jax.jvp(
        lambda s: itg.signals_at(points, signals=s), (itg.signals,), (sig_t,)
    )
    out = sig_nodes_t.reshape(points.shape[0], -1)
    assert out.shape[1] == n_itg, (out.shape, n_itg)
    return out


def make_objective(
    config, yancc_res=None, normalization=None, failure_value=1e-10, mode="rev"
):
    """Make an external (python) function work with JAX.

    The returned function takes `(tree_in, grid)`, where `tree_in` is
    `(fields, Vp, Vpp)`, or `(fields, Vp, Vpp, itg)` with `itg` the
    `itg_wrapper.ITGFlux` that `ITGFluxBuilder(params)` returns -- the second
    form needs `useITGProxy` in the config. Built from `params` outside this
    function, the ITGFlux carries its dependence on the equilibrium into the
    JVP as a tangent, which is contracted with the adjoint's ITG columns.

    `normalization` replaces config["Normalization"] if given. Keep it fixed
    over the optimisation (config.field_norm_from_eq at the initial
    equilibrium, say): one that followed the geometry would move the physical
    sources with it, through a path the gradient does not carry.

    `failure_value` is G when the steady solve fails. The default, 1e-10, is
    for a driver minimising 1/G (stored energy): a failure is then 1e10 and
    the step is rejected. A driver minimising G itself (the ITG heat flux)
    needs a large value instead.

    `mode` is how DESC may differentiate it: "rev" (the default) gives it a
    custom VJP, for `deriv_mode="rev"`; "fwd" a custom JVP, for
    `deriv_mode="fwd"` and for anything calling `jax.jvp` on it (the
    `fd_check_*` diagnostics, which also read LAST_JVP_PARTS -- recorded in
    "fwd" only). Each refuses the other direction. Both contract the same G_p
    the same way, so the Jacobians agree; "rev" also keeps the MaNTA run out
    of JAX's linearisation, which compiled every function it calls a second
    time (see the reverse-mode block below).
    """
    if mode not in ("fwd", "rev"):
        raise ValueError(f"mode must be 'fwd' or 'rev', not {mode!r}")
    if normalization is None:
        normalization = config.get("Normalization", {})
    # the primal, the time-march fallback and the gradient solve all carry it,
    # since the gradient solve restarts from the primal's restart file
    config = {**config, "Normalization": dict(normalization)}

    def StellaratorFun(config, yin, itg=None):
        st = StellaratorTransport(config, yancc_wrapper=yin, itg=itg)
        st.run()
        G, G_p = st.getAdjointGradients()

        pi = jnp.array(st.getPressure())

        return G, G_p, pi, st

    solver_config = config["Solver"]
    # BootstrapObjectives: the objective returns (G, p, <J||B>) rather than
    # (G, p), the bootstrap current at MaNTA's nodes in A T m^-2. Its values
    # come out of G and its tangent out of G_p, both traceable, rather than from
    # getBootstrapCurrent, which reads the runner on the host.
    bootstrap = bool(config.get("BootstrapObjectives", False))
    n_nodes = b0 = 0
    if bootstrap:
        # the grid is fixed (StellaratorTransport refuses otherwise)
        n_nodes = (len(solver_config["GridPoints"]) - 1) * (
            solver_config["PolynomialDegree"] + 1
        )
        b0 = 1 + (n_nodes if config.get("PressureObjectives", False) else 0)
    time_march_solver_config = solver_config.copy()
    time_march_solver_config["SteadyStateSolver"] = "PseudoTransient"
    time_march_solver_config["restart"] = False
    time_march_solver_config["MaxRejectedSteps"] = 5
    grad_solver_config = solver_config.copy()
    grad_solver_config["OutputFilename"] = solver_config["OutputFilename"] + "_acc"
    grad_solver_config["RestartFile"] = solver_config["OutputFilename"] + ".restart.nc"
    grad_solver_config["SteadyStateDiagnostics"] = False
    grad_solver_config["SteadyStateStepDiagnostics"] = False
    grad_solver_config["restart"] = True
    grad_solver_config["solveAdjoint"] = True
    grad_solver_config["SteadyStateSolver"] = "Newton"
    grad_solver_config["SteadyStateTest"] = "Residual"
    grad_solver_config["SteadyStateTolerance"] = (
        1e10  # assume the run it's reading is in steady-state
    )

    grad_config = {**config, "Solver": grad_solver_config}

    time_march_config = {**config, "Solver": time_march_solver_config}

    def _objective_base(tree_in, grid):
        fields, Vp, Vpp, itg = _split_tree(tree_in)
        yancc_wrapper = yancc_data.from_fields(fields, grid, Vp, Vpp, **yancc_res)

        st = StellaratorTransport(config, yancc_wrapper=yancc_wrapper, itg=itg)
        # st2 = StellaratorTransport(time_march_config, yancc_wrapper=yancc_wrapper)
        with jax.default_device(jax.local_devices(backend="cpu")[0]):
            ec = st.run()

            def true_fn():
                # the objective alone: with PressureObjectives the runner
                # carries the node pressures after it, and with
                # BootstrapObjectives the node bootstrap currents after those
                G_all = st.G()[0]
                if not bootstrap:
                    return G_all[:1]
                jnorm = st.params.constants.BootstrapCurrentNormalization()
                # lax.cond needs both branches in one dtype, and jnorm can
                # promote the product past false_fn's cpu_fp_dtype
                return jnp.concatenate(
                    [G_all[:1], G_all[b0 : b0 + n_nodes] * jnorm]
                ).astype(dtype=cpu_fp_dtype)

            def false_fn():
                out = jnp.array([failure_value], dtype=cpu_fp_dtype)
                if not bootstrap:
                    return out
                return jnp.concatenate([out, jnp.zeros(n_nodes, dtype=cpu_fp_dtype)])
                # ec = st2.run()
                #
                # return st2.G()[0]

            out = jax.lax.cond(ec, true_fn, false_fn)
            G = out[:1]

        pi = jnp.array(st.getPressure())
        if bootstrap:
            jbs = jnp.asarray(out[1:], dtype=cpu_fp_dtype)
            _release_if_concrete(st, (G, pi, jbs))
            return G, pi, jbs
        _release_if_concrete(st, (G, pi))
        return G, pi

    def _gradient_run(tree_in, grid):
        """MaNTA's gradient solve at `tree_in`: (G_all, G_p, pi, st, layout).

        `layout` is what the contraction needs to know about G_p's columns and
        rows, as plain numbers so it can cross into a custom_vjp's backward
        pass, which the case cannot.
        """
        fields, Vp, Vpp, itg = _split_tree(tree_in)
        yancc_wrapper = yancc_data.from_fields(fields, grid, Vp, Vpp, **yancc_res)

        # runs MaNTA and returns the adjoints + pressure profile
        G_all, G_p, pi, st = StellaratorFun(grad_config, yancc_wrapper, itg)

        # columns: the field's (np_field, incl. V' and V''), the ITG geometry's
        # (n_itg, zero without the ITG term), then one upper-boundary
        # sensitivity per variable. Rows: npoints per objective, G's first,
        # then (PressureObjectives) one objective per node's pressure.
        adj = st.adjointProblem
        layout = dict(
            np_field=adj.np_field,
            np_cell=adj.np_cell,
            npts=adj.npoints,
            n_itg=adj.n_itg,
            pad_width=1 + 2 * fields.nzeta + 2 * fields.ntheta,
            pressure_objectives=bool(st.pressure_objectives),
            pnorm=st.pnorm,
            jnorm=st.params.constants.BootstrapCurrentNormalization()
            if bootstrap
            else 1.0,
        )
        return G_all, G_p, pi, st, layout

    def _tangent_out(tree_in, v, G_all, G_p, points, boundary_tangent, layout):
        """The objective's tangent along `v`, linear in `v`: (dp, dpi, djbs).

        The JVP rule calls it with DESC's tangent; the custom_vjp's backward
        pass differentiates it in `v` (it is linear, so its VJP is its
        transpose). `boundary_tangent(v_Vp)` is g_D's tangent. dpi is None
        without PressureObjectives and djbs None without BootstrapObjectives.
        """
        fields, Vp, Vpp, itg = _split_tree(tree_in)
        if v is None:
            v = (None,) * len(tree_in)
        v_fields, v_Vp, v_Vpp, v_itg = _split_tree(v)
        v = (v_fields, v_Vp, v_Vpp)
        np_field, np_cell, npts = layout["np_field"], layout["np_cell"], layout["npts"]
        pad_width = layout["pad_width"]

        # no field tangent at all when only the ITG geometry moves (a
        # perturbation of what the builder sees with the fields held fixed)
        v_unstack = None
        if jax.tree.leaves(v):
            v_unstack = jax.vmap(
                lambda x: jnp.pad(
                    jax.flatten_util.ravel_pytree(x)[0],
                    pad_width=(pad_width, 0),
                    mode="constant",
                )
            )(v)
        v_itg_nodes = None
        if itg is not None and v_itg is not None:
            v_itg_nodes = _itg_node_tangent(itg, v_itg, points, layout["n_itg"])
        dgD = None
        if v_Vp is not None:
            dgD = boundary_tangent(v_Vp)

        def contract(rows):
            """One objective's directional derivative from its rows of G_p."""
            dp_field = jnp.zeros(())
            if v_unstack is not None:
                dp_field = jnp.dot(rows[:, :np_field].flatten(), v_unstack.flatten())
            # the ITG geometry at each node, through the table it is interpolated from
            dp_itg = jnp.zeros(())
            if v_itg_nodes is not None:
                dp_itg = jnp.dot(
                    rows[:, np_field:np_cell].flatten(), v_itg_nodes.flatten()
                )
            # the Dirichlet edge data depend on V': chain dG/dg_D (carried by the
            # edge cell's rows, so summed over rows) through g_D(V')
            dp_boundary = jnp.zeros(())
            if dgD is not None:
                dp_boundary = jnp.dot(rows[:, np_cell:].sum(axis=0), dgD)
            return dp_field, dp_itg, dp_boundary

        dp_field, dp_itg, dp_boundary = contract(G_p[:npts])
        if mode == "fwd":
            jax.debug.callback(_record_jvp_parts, dp_field, dp_itg, dp_boundary)
        dp = jnp.asarray(dp_field + dp_itg + dp_boundary, dtype=cpu_fp_dtype)

        dpi = None
        if layout["pressure_objectives"]:
            # node j's pressure is objective 1 + j; getPressure's units
            dpi = (
                jnp.stack(
                    [
                        sum(contract(G_p[(1 + j) * npts : (2 + j) * npts]))
                        for j in range(npts)
                    ]
                )
                * layout["pnorm"]
            )
            dpi = jnp.asarray(dpi, dtype=cpu_fp_dtype)

        djbs = None
        if bootstrap:
            # node j's bootstrap current is objective b0 + j
            djbs = (
                jnp.stack(
                    [
                        sum(contract(G_p[(b0 + j) * npts : (b0 + j + 1) * npts]))
                        for j in range(npts)
                    ]
                )
                * layout["jnorm"]
            )
            djbs = jnp.asarray(djbs, dtype=cpu_fp_dtype)
        return dp, dpi, djbs

    def _bootstrap_values(G_all, layout):
        # node j's bootstrap current is objective b0 + j
        return jnp.asarray(
            G_all[b0 : b0 + n_nodes] * layout["jnorm"], dtype=cpu_fp_dtype
        )

    if mode == "fwd":
        objective = eqx.filter_custom_jvp(_objective_base)

        @objective.def_jvp
        def _objective_jvp(primals, tangents):
            tree_in, grid = primals
            v, _ = tangents
            Vp = _split_tree(tree_in)[1]
            G_all, G_p, pi, st, layout = _gradient_run(tree_in, grid)
            G = G_all[0]

            def boundary_tangent(v_Vp):
                return jax.jvp(st.upper_boundary_values, (Vp,), (v_Vp,))[1]

            dp, dpi, djbs = _tangent_out(
                tree_in, v, G_all, G_p, st.points, boundary_tangent, layout
            )
            if dpi is not None:
                # a JVP's tangent has its primal's dtype, and getPressure's need
                # not be the FFI's
                dpi = dpi.astype(pi.dtype)
            # what was read from the runner; dp and dpi are tracers whenever the
            # tangent is (DESC's Jacobian), and say nothing about the runner
            _release_if_concrete(st, (G_all, G_p, pi))
            if bootstrap:
                return (G, pi, _bootstrap_values(G_all, layout)), (dp, dpi, djbs)
            return (G, pi), (dp, dpi)

        return objective

    # Reverse mode. A custom_jvp would be linearised by jax.vjp: its rule --
    # and with it the MaNTA run and every jitted function the run calls back
    # into, the adjoint's d(yancc)/d(field) included -- runs under JAX's
    # linearisation trace, which is a different jit cache entry from a plain
    # call, so each of them compiles a second time on the first reverse-mode
    # Jacobian (measured with diagnostics/time_field_jac.py --rule: 45 s
    # against 20 s at low yancc resolution, all of it the second compile of
    # dke_field_jac). A custom_vjp's forward pass runs as a plain call.
    objective = eqx.filter_custom_vjp(_objective_base)

    @objective.def_fwd
    def _objective_fwd(perturbed, tree_in, grid):
        G_all, G_p, pi, st, layout = _gradient_run(tree_in, grid)
        Vp = _split_tree(tree_in)[1]
        # g_D(V') as a matrix, so the backward pass needs no case; always,
        # since the backward pass transposes at a tangent with every leaf
        dgD_dVp = jax.jacfwd(st.upper_boundary_values)(Vp)
        points = jnp.asarray(st.points)
        G = jnp.asarray(G_all[:1], dtype=cpu_fp_dtype)
        out = (G, pi, _bootstrap_values(G_all, layout)) if bootstrap else (G, pi)
        _release_if_concrete(st, (G_all, G_p, pi))
        return out, (G_all, G_p, points, dgD_dVp, layout)

    @objective.def_bwd
    def _objective_bwd(residuals, grad_obj, perturbed, tree_in, grid):
        G_all, G_p, points, dgD_dVp, layout = residuals
        ct_G, ct_pi = grad_obj[0], grad_obj[1]
        ct_jbs = grad_obj[2] if bootstrap else None

        def boundary_tangent(v_Vp):
            return dgD_dVp @ v_Vp

        def tangent(v):
            dp, dpi, djbs = _tangent_out(
                tree_in, v, G_all, G_p, points, boundary_tangent, layout
            )
            return dp, dpi, djbs

        # the tangent's layout has to be the one the JVP rule is handed, since
        # G_p's columns follow it: a leaf nothing perturbs reaches the JVP as a
        # symbolic zero, i.e. None, and ravel_pytree drops it -- so the same
        # leaves are None here, not zeros
        v0 = jax.tree.map(
            lambda x, p: jnp.zeros_like(x) if (p and eqx.is_inexact_array(x)) else None,
            tree_in,
            perturbed,
        )
        outs, pullback = jax.vjp(tangent, v0)

        def cotangent(ct, o):
            if o is None:
                return None
            return (
                jnp.zeros_like(o)
                if ct is None
                else jnp.reshape(ct, o.shape).astype(o.dtype)
            )

        cts = (
            cotangent(ct_G, outs[0]),
            cotangent(ct_pi, outs[1]),
            cotangent(ct_jbs, outs[2]),
        )
        (g,) = pullback(cts)
        return jax.tree.map(
            lambda gl, p: gl if (gl is not None and p) else None,
            g,
            perturbed,
            is_leaf=lambda x: x is None,
        )

    return objective


class ObjectiveFromUserWithParams(ObjectiveFromUser):
    """`ObjectiveFromUser` whose function also receives `params`.

    `fun(grid, data, params)`: `data` as ObjectiveFromUser computes it, plus
    the parameter dictionary it was computed from -- which is what
    `ITGFluxBuilder` needs, and what ObjectiveFromUser never passes on. Works
    under ProximalProjection like its base: `compute(params)` is all DESC
    calls, and the gradient flows through `params` both ways.
    """

    def build(self, use_jit=True, verbose=1):
        # ObjectiveFromUser.build reads the data keys out of self._fun's source
        # and sizes the output by calling self._fun(grid, data); hand it a
        # two-argument shim bound to the equilibrium's own params, with
        # __wrapped__ so inspect.getsource reads the user's function
        user_fun = self._fun
        params0 = self.things[0].params_dict

        def shim(grid, data):
            return user_fun(grid, data, params0)

        shim.__wrapped__ = user_fun
        self._fun = shim
        try:
            super().build(use_jit=use_jit, verbose=verbose)
        finally:
            self._fun = user_fun

    def compute(self, params, constants=None):
        constants = self._get_deprecated_constants(constants)
        data = compute_fun(
            self._p,
            self._data_keys,
            params=params,
            transforms=constants["transforms"],
            profiles=constants["profiles"],
            **self._compute_kwargs,
        )
        return self._fun(constants["transforms"]["grid"], data, params)


def extend_history(path, values, append):
    """The objective history across runs: `values` (this run's, one per
    iteration) after the previous runs' when `append` and `path` exists, saved
    back to `path`. Returns (history, run_lengths), run_lengths the iterations
    each run contributed, kept beside it in `<path>.runs.npy` so a plot can
    mark where each run starts. A history from before the runs file existed
    counts as one run.
    """
    import os

    runs_path = os.path.splitext(path)[0] + ".runs.npy"
    values = np.atleast_1d(np.asarray(values, dtype=float))
    previous, runs = np.zeros(0), []
    if append and os.path.exists(path):
        previous = np.atleast_1d(np.load(path))
        runs = (
            list(np.load(runs_path).astype(int))
            if os.path.exists(runs_path)
            else [len(previous)]
        )
        if sum(runs) != len(previous):  # a runs file out of step with its history
            runs = [len(previous)]
    history = np.concatenate([previous, values])
    runs = runs + [len(values)]
    np.save(path, history)
    np.save(runs_path, np.asarray(runs))
    return history, runs


def plot_history(history, runs, ylabel, title="MaNTA objective over the optimisation"):
    """The objective per iteration across runs, a dashed line where each
    appended run starts."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot(np.arange(len(history)), history, "o-")
    for start in np.cumsum(runs)[:-1]:
        ax.axvline(start - 0.5, color="0.6", ls="--", lw=1)
    ax.set_xlabel("iteration (all runs)" if len(runs) > 1 else "iteration")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_ylabel(ylabel)
    ax.set_title(title + (f" ({len(runs)} runs)" if len(runs) > 1 else ""))
    return fig, ax


class ObjectiveHistory:
    """Record one sub-objective's value at every concrete evaluation.

    DESC's `optimize` returns the iterates (`result["history"]`) but not the
    objective at each one, and its own optimizer wrappers pass no callback.
    This wraps `term.compute` -- for an ObjectiveFromUser, the user function's
    return value, before target, weight and normalisation -- and keeps
    `(params, value)` whenever the value is concrete rather than a tracer, so
    the JVPs of a gradient are not counted. Every evaluation of the full
    objective reaches it, under ProximalProjection at the re-solved
    equilibrium. `_unjit` never replaces `compute`, so a rebuild by the
    projection keeps the wrapper.

    `evaluations` holds every evaluation, rejected trial steps included;
    `attach(result)` adds the accepted steps' values to an optimize result.
    Nothing is evaluated again: a MaNTA solve per iterate is the cost this
    exists to avoid.
    """

    def __init__(self, term):
        self.term = term
        self.evaluations = []
        inner = term.compute

        def compute(params, constants=None):
            f = inner(params, constants)
            # a PrimalCache hit underneath is a repeat of the evaluation
            # already recorded, not a new one
            if getattr(term, "_primal_cache_hit", False):
                return f
            if not isinstance(f, jax.core.Tracer):
                x = term.things[0].pack_params(params)
                self.evaluations.append((np.asarray(x), np.asarray(f)))
            return f

        term.compute = compute
        # as _unjit does for the methods it replaces: not a pytree leaf
        if "compute" not in term._static_attrs:
            term._static_attrs += ["compute"]

    def _value_at(self, params):
        """The latest recorded value at the parameters `params`."""
        x = np.asarray(self.term.things[0].pack_params(params))
        for xe, f in reversed(self.evaluations):
            if xe.shape == x.shape and np.allclose(xe, x, rtol=1e-12, atol=1e-14):
                return f
        return None

    def attach(self, result, key="objective_history"):
        """Add `result[key]`, one row per optimizer iteration, 0 the initial state.

        Each step holds one params dict per optimised thing, in an order
        `result` does not record, so the term's own is found by matching each
        against the evaluations. NaN where a step was never evaluated
        concretely (each accepted step is a trial step first, so it should
        have been). Returns `result`.
        """
        rows = []
        for step in result["history"]:
            f = None
            for params in step:
                try:
                    f = self._value_at(params)
                except (KeyError, ValueError, TypeError):
                    continue
                if f is not None:
                    break
            rows.append(f)
        # under a proximal optimizer history[0] is the equilibrium before the
        # projection's build re-solves it, which nothing evaluates; dropping
        # it makes entry i DESC's iteration i
        if len(rows) > 1 and rows[0] is None and rows[1] is not None:
            rows = rows[1:]
        width = next((np.size(f) for f in rows if f is not None), 1)
        result[key] = np.array(
            [np.full(width, np.nan) if f is None else np.ravel(f) for f in rows]
        ).squeeze()
        return result


class PrimalCache:
    """Return a sub-objective's last concrete value again at the same params.

    Under ProximalProjection, a scalar optimizer (fmintr, fmintr-bfgs, the
    scipy methods) evaluates each trial point and then, once it is accepted,
    calls `grad` there -- and `grad` evaluates the objective at that point a
    second time before its vjp (`g = compute_scaled_error(xg)`). The
    equilibrium solve is cached by the projection; the MaNTA run, the yancc
    fields and the ITG geometry are not. This wraps `term.compute` so that the
    second call returns the first's value.

    One entry, deliberately. The vjp's forward pass is the gradient run,
    which restarts from the restart file the last *primal* run wrote. A hit
    on anything older than the latest evaluation would hand the gradient run
    a restart file from another point; with one entry a hit is only ever at
    the point that wrote it. Keys are the packed params byte for byte: the
    projection hands `grad` the same stored state its trial evaluation saw,
    so the repeat is exact, and anything not exact is a different point.

    Tracer calls (Jacobians, vjps) pass straight through and leave the entry
    alone. `hits` counts the evaluations saved. ObjectiveHistory skips hits,
    in either wrapping order.
    """

    def __init__(self, term):
        self.term = term
        self.hits = 0
        self._key = None
        self._value = None
        inner = term.compute

        def compute(params, constants=None):
            term._primal_cache_hit = False
            leaves = jax.tree.leaves(params)
            if any(isinstance(leaf, jax.core.Tracer) for leaf in leaves):
                return inner(params, constants)
            x = np.asarray(term.things[0].pack_params(params))
            key = (x.shape, x.dtype.str, x.tobytes())
            if key == self._key:
                self.hits += 1
                term._primal_cache_hit = True
                return self._value
            f = inner(params, constants)
            if isinstance(f, jax.core.Tracer):
                return f
            self._key, self._value = key, f
            return f

        term.compute = compute
        if "compute" not in term._static_attrs:
            term._static_attrs += ["compute"]
        if "_primal_cache_hit" not in term._static_attrs:
            term._static_attrs += ["_primal_cache_hit"]
        term._primal_cache_hit = False

    def clear(self):
        """Forget the entry, e.g. when something outside DESC changed the case."""
        self._key = self._value = None

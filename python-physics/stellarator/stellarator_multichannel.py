"""Stellarator transport with density, ion energy and electron energy coupled.

The third generation of `stellarator.py` / `stellarator2.py`, and the one that
adds an ambipolar radial electric field: with `evolveDensity` on there are three
variables and two auxiliaries, and the drift-kinetic solve is done at an `Er` the
first aux row pins. The second carries the bootstrap current `<J||B>` from the
same solve, for output; nothing reads it back. With it off there is one
variable, the ion energy, and the case reduces to something close to
`stellarator2.py`.

It is a separate module rather than a new revision of `stellarator2.py` because
its parameters are not the same ones -- `stellarator_state.StellaratorParams`
splits the single source into a particle and a heat source -- so a config
written for one does not construct the other. `stellarator2.py` still has four
consumers configured its way (`objective2.py`, `desc_optimize.py`,
`scan_eq.py`, `desc_optimize_bfgs.py` and the notebook), and none of this can be
run here to check a conversion. `scan_eq_ambipolar.py` and
`stellarator_example.py` are this module's drivers.

Ported from `Stellarator2.py` on `origin/optimize-mode` by three-way merge
against the common ancestor, so it carries that branch's physics *and* main's
interface migration. What the port itself changed: `nVars`, `nAux` and the
boundary flags are no longer assigned in the constructor -- they are read-only
now, derived from the `SystemSpec` that `buildSpec` builds from the config. See
`buildSpec` for what that spec is and why the variable order matters.

Not run. `desc`, `yancc` and `interpax` are not installable in the environment
this repository is tested in; see the README.
"""

import itertools
import os

# These two used to be set by FFIRunner at import. They moved here when that
# module became library code inside the package: process-wide policy set as a
# side effect of importing a library applies to every caller, including ones
# that wanted the opposite.
# os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
# os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
os.environ["EQX_ON_ERROR"] = "off"

# Several nodes: no GPU autotuning. XLA splits the tuning between processes,
# and its scratch buffers -- largest for the jacrev through yancc -- stay with
# the allocator afterwards, so the processes that tuned the big kernels sit
# 4-12 GB above the rest (measured on 2 x 4 A100: 34 and 25.8 GB against
# 21.9; with the flag, 21.5 on every card). --xla_gpu_shard_autotuning=false
# is no help: every process then tunes everything, and every card goes to the
# higher figure. Appended, so flags already set
# survive, and skipped if XLA_FLAGS already names an autotune level.
# XLA reads XLA_FLAGS when a backend starts, so this only takes effect if
# nothing has touched a device yet -- true when a driver imports this module
# first, as they all do.
# if int(os.environ.get("SLURM_NNODES", "1")) > 1:
_xla_flags = os.environ.get("XLA_FLAGS", "")
#     if "xla_gpu_autotune_level" not in _xla_flags:
os.environ["XLA_FLAGS"] = (_xla_flags + " --xla_gpu_autotune_level=0").strip()

import jax

if int(os.environ.get("SLURM_NNODES", "1")) > 1:
    try:
        from jax._src.xla_bridge import backends_are_initialized

        if backends_are_initialized():
            print(
                "WARNING: a JAX backend started before stellarator_multichannel "
                "was imported, so XLA_FLAGS set here (no GPU autotuning on "
                "several nodes) is ignored. Import this module before anything "
                "that touches a device.",
                flush=True,
            )
    except ImportError:  # a private helper; not worth failing over
        pass

# check if we're running on multiple nodes
if "SLURM_NNODES" in os.environ:
    if int(os.environ["SLURM_NNODES"]) > 1:
        multinode = True
        # On Slurm, JAX assumes one process per GPU and gives each process
        # only the GPU numbered by its SLURM_LOCALID: with one task per node,
        # GPU 0 alone. Hand each task all of its node's GPUs instead.
        n_gpus = os.environ.get("SLURM_GPUS_ON_NODE")
        jax.distributed.initialize(
            local_device_ids=list(range(int(n_gpus))) if n_gpus else None
        )
        # Every process runs its own copy of MaNTA, and they must make the same
        # decisions step for step: one that takes an extra Newton iteration
        # makes a collective call the others never make, and the job hangs
        # without an error. A threaded MKL moves the last bits of the C++
        # solve from run to run, so pin it -- before manta, and MKL with it,
        # is imported below. setdefault, so a deterministic threaded setup
        # (MKL_CBWR) can still be asked for.
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

        # Always print this to verify correct setup
        print(
            f"[{jax.process_index()}/{jax.process_count()}] devices:",
            jax.devices(),
            flush=True,
        )
        print(
            f"[{jax.process_index()}/{jax.process_count()}] local devices:",
            jax.local_devices(),
            flush=True,
        )
        print(
            f"I will be running a calculation among {jax.process_count()} tasks, "
            f"using a total of {len(jax.devices())} devices "
            f"({len(jax.local_devices())} per slurm task). "
            f"If this does not match your expected number of total devices, "
            f"something is misconfigured",
            flush=True,
        )
    else:
        multinode = False
else:
    multinode = False

from functools import partial
from typing import Callable
import manta as MaNTA
from manta.jax import FFIRunner
from yancc_wrapper import yancc_data

# import a simple flux model for testing purposes
# STELLARATOR_TEST_FLUX=physical swaps in a mock written in SI units instead,
# which goes through the same normalisation as the real solve; see
# check_normalization.py.
if "TEST_STELLARATOR" in os.environ:
    if os.environ.get("STELLARATOR_TEST_FLUX") == "physical":
        from dke_sol import physical_test_flux as compute_dke_sol
        from dke_sol import physical_test_flux_field_jac as dke_field_jac
    else:
        from dke_sol import test_flux as compute_dke_sol
        from dke_sol import test_flux_field_jac as dke_field_jac

    print("Running stellarator model in test context")
else:
    from dke_sol import compute_dke_sol, dke_field_jac
# reuseF1's adaptors; they wrap whichever flux was chosen above
from dke_sol import WarmFlux, WarmJac

from itg_wrapper import ITGFlux, SumFlux

from manta.jax import State, Physics_Decorator, vmap_batched
from sources import compute_sources as _compute_sources
from sources import (
    SourceScalar,
    heated_channel,
    scalar_index,
    scalar_kinds,
    source_shape,
    variable_index,
)
from stellarator_state import (
    StellaratorState,
    Channel,
)
from config import StellaratorParams, StellaratorConfig, normalization_args
from desc.backend import tree_unstack
import interpax
from jax.sharding import PartitionSpec, NamedSharding
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np
import equinox as eqx

# os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".4"
# os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
# jax.config.update("jax_enable_compilation_cache", False)
jax.config.update("jax_cpu_enable_async_dispatch", False)
# jax.config.update("jax_log_compiles" ,True)
if "JAX_COMPILATION_CACHE_DIR" in os.environ:
    print("Using cache directory: " + os.environ["JAX_COMPILATION_CACHE_DIR"])
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update(
        "jax_persistent_cache_enable_xla_caches",
        "xla_gpu_per_fusion_autotune_cache_dir",
    )
# explain cache misses


P = PartitionSpec
devices = jax.devices()
print(devices)
# A 1-D mesh over every device, built directly rather than with jax.make_mesh:
# some jax versions refuse make_mesh when the devices span several slices,
# which is what GPUs on several nodes under jax.distributed look like, and its
# topology-aware ordering buys nothing on a single axis. jax.devices() is in
# the same global order on every process, as a mesh spanning them requires.
mesh = jax.sharding.Mesh(
    np.array(jax.devices()), ("axis",), axis_types=(jax.sharding.AxisType.Auto,)
)
data_sharding = NamedSharding(
    mesh,
    P(
        "axis",
    ),
)
static_sharding = NamedSharding(mesh, P())


def MaNTA_Decorator(func):
    """
    Converts from MaNTA to jax and vice versa, also performs sharding on inputs
    """

    def wrapper(self, index, states, positions, *args):
        states_, empty = eqx.partition(State.from_manta(states), lambda x: x.size > 0)
        states_ = _pad_state(states_, self.pad_width)

        positions_ = jnp.pad(jnp.array(positions), (0, self.pad_width), mode="edge")

        # Empty arrays causes issues with jax.lax.map, other operations, so we remove them and then add them back after
        def _wrap_shard(self, *args):
            if jax.process_count() > 1:
                # the objective hooks this wraps slice and unstack their
                # outputs, which a mesh spanning processes refuses (see
                # manta.jax.multihost); they are cheap, so run them locally
                return func(self, *args)
            args_s = tuple(
                jax.device_put(arg, data_sharding)
                if not jnp.isscalar(arg)
                else jax.device_put(arg, static_sharding)
                for arg in args
            )
            return func(self, *args_s)

        result = _wrap_shard(self, index, states_, positions_, *args)

        if isinstance(result, State):
            # Recombine with empty arrays and convert back to MaNTA format
            return eqx.combine(result, empty).to_manta()
        else:
            return result

    return wrapper


class FieldJac(eqx.Module):
    """`dke_field_jac` for any flux with `compute_dke_sol`'s signature.

    The jacobian over `(field, vp, vpp)` of the flux the case actually
    evaluates. With the ITG term on, that is `SumFlux`, which reads V' and V''
    as well as the neoclassical solve does; differentiating `compute_dke_sol`
    alone would drop that half. A module, not a closure, so `vmap_batched`'s
    `filter_jit` traces the ITG arrays rather than recompiling per run.
    """

    flux: Callable

    def __call__(
        self,
        states,
        positions,
        t,
        field,
        vp,
        vpp,
        pitchgrid,
        speedgrid,
        params,
        evolveDensity=False,
    ):
        def flux_of(tree_in):
            _field, _vp, _vpp = tree_in
            return self.flux(
                states,
                positions,
                t,
                _field,
                _vp,
                _vpp,
                pitchgrid,
                speedgrid,
                params,
                evolveDensity,
            )

        return eqx.filter_jacrev(flux_of)((field, vp, vpp))


class DiffusiveErFlux(eqx.Module):
    """Er as a transported variable, wrapped around any flux with
    `compute_dke_sol`'s signature.

    Under ErModel = "Diffusive" the fourth variable is V' Er, and its row is

        ErInertia d_t (V' Er) = d_rho(V' ErDiffusion d_rho Er) - V' J,

    J the normalised radial current the algebraic model drives to zero. In
    MaNTA's form a d_t u - d_rho sigma = S, with a = 1, that is a flux
    V' (D_E / eps) d_rho Er and a source -V' J / eps. Where J(Er) = 0 has
    several roots the diffusion chooses between them, and a root is stable
    only where dJ/dEr > 0.

    eps drops out of the exact steady equation but not out of the discrete
    one: MaNTA's HDG stabilisation adds tau (u - lambda) to this flux undivided
    by eps, so the steady row is D_E d^2 Er - J + eps * (tau jumps) = 0 and the
    inter-cell coupling has a floor of eps * tau that no D_E goes below.
    Measured on the SI mock, D_E = 1e-7: the gap to the algebraic Er fell from
    0.32 to 0.017 in the interior as eps went from 1 to 1e-4. So a small
    ErInertia is what lets a small ErDiffusion take effect.

    The current comes back in the first auxiliary slot, already multiplied by
    V', as the Er row's
    *source*, so the hooks move it from aux to sources; the bootstrap row
    behind it stays an aux. It stays a return of this function,
    rather than going into `compute_sources`, so that the drift-kinetic solve
    that produces J runs once and every derivative of it -- the forward
    Jacobian's and the adjoint's d/d(field, V', V'') -- goes through one
    function. Outermost around `SumFlux`, whose zip would otherwise drop the
    fourth flux.
    """

    flux: Callable

    def __call__(
        self,
        state,
        x,
        t,
        field,
        vp,
        vpp,
        pitchgrid,
        speedgrid,
        params,
        evolveDensity=False,
        f1=None,
    ):
        fluxes, aux, *warm = self.flux(
            state,
            x,
            t,
            field,
            vp,
            vpp,
            pitchgrid,
            speedgrid,
            params,
            evolveDensity,
            **({} if f1 is None else {"f1": f1}),
        )
        c = params.config
        dErdrho = StellaratorState.Vp_up_to_up(Channel.Er, state, x, vp, vpp)
        er_flux = vp * c.ErDiffusion / c.ErInertia * dErdrho
        # the flux's first aux is already V' J (dke_sol._normalized_fluxes), so
        # no V' here; one entry per point whatever shape the solve returned it in
        er_source = -1.0 / c.ErInertia * jnp.reshape(aux[0], jnp.shape(er_flux))
        return (list(fluxes) + [er_flux], [er_source] + list(aux[1:]), *warm)


def itg_geometry_jac(itg: ITGFlux, geometry, states, x, vp, vpp, params, evolveDensity):
    """d(ITG flux)/d(signals) at one point: the adjoint's ITG columns."""
    return eqx.filter_jacrev(
        lambda g: itg.local(g, states, x, 0.0, vp, vpp, params, evolveDensity)
    )(geometry)


# State.vmap_axes() with the scalars mapped too. The global scalars arrive as
# one (nScalars,) vector, which manta.jax maps with None; but vmap_batched pads,
# shards and chunks every leaf of a mapped argument along axis 0, so here they
# are broadcast to one row per point first (_pad_state) and mapped like the
# rest. Each point then sees its (nScalars,) vector, as an unmapped leaf would.
STATE_AXES = State(0, 0, 0, 0, 0, 0, 0)

vmap_axes_itg_geometry = (None, 0, STATE_AXES, 0, 0, 0, None, None)

# Magic tuple to make vmap work
vmap_axes = (STATE_AXES, 0)
vmap_axes_wfield = (STATE_AXES, 0, None, 0, 0, 0, None, None, None, None)
vmap_axes_sources = (STATE_AXES, 0, None, 0, 0, 0, None)

"""
class StellaratorTransport

Computes sources and neoclassical fluxes (returned from yancc) as required by MaNTA
"""


def buildSpec(params: StellaratorParams) -> MaNTA.SystemSpec:

    bcs = {"lower": MaNTA.Neumann, "upper": MaNTA.Dirichlet}

    # SourceScalars: the source heights as algebraic global scalars, in
    # sources.scalar_kinds's order
    heat = "NBIPower" if params.config.HeatingChannel == "Ion" else "ECHPower"
    declare = {
        SourceScalar.ParticleSourceHeight: MaNTA.Scalar(
            "ParticleSourceHeight",
            "particle source height, pinning the particle content",
            "particle_rate",
        ),
        SourceScalar.HeatingPower: MaNTA.Scalar(
            heat,
            "heating height, pinning the heated channel's energy content",
            "heat_rate",
        ),
    }
    scalars = [declare[kind] for kind in scalar_kinds(params)]

    if not params.config.evolveDensity:
        return MaNTA.SystemSpec(
            variables=[MaNTA.Field("IonEnergy", "ion energy density", "n0 T0", **bcs)],
            scalars=scalars,
        )

    transported = [
        MaNTA.Field("Density", "particle density", "n0", **bcs),
        MaNTA.Field("IonEnergy", "ion energy density", "n0 T0", **bcs),
        MaNTA.Field("ElectronEnergy", "electron energy density", "n0 T0", **bcs),
    ]

    # Carried, not solved for: its row sets it to the solve's <J||B> (see
    # dke_sol._normalized_fluxes), so it costs no extra solve and feeds nothing
    # back. Last among the aux, so Er keeps index 0 (AuxChannel).
    bootstrap = MaNTA.Aux(
        "BootstrapCurrent",
        "bootstrap current <J||B> from the drift-kinetic solve",
        "e n0 v_ti0 B0",
    )

    if params.config.diffusiveEr:
        # No boundary datum to give Er, so zero flux at both ends -- the
        # axis's symmetry condition, and at the edge whatever ambipolarity
        # alone chooses there. Order matters: Channel.Er indexes it.
        return MaNTA.SystemSpec(
            variables=transported
            + [
                MaNTA.Field(
                    "Er",
                    "V' times the radial electric field, by current balance",
                    "T0/e",
                    lower=MaNTA.Neumann,
                    upper=MaNTA.Neumann,
                )
            ],
            aux=[bootstrap],
            scalars=scalars,
        )

    return MaNTA.SystemSpec(
        variables=transported,
        aux=[
            MaNTA.Aux(
                "Er",
                "radial electric field enforcing ambipolarity",
                "T0/e",
            ),
            bootstrap,
        ],
        scalars=scalars,
    )


# The two batched entry points this case serves. Everything else MaNTA calls --
# InitialValue, the boundary values -- is pointwise and stays on the calling
# thread.
BATCHED = (
    MaNTA.EvaluationEntry.ComputePhysics,
    MaNTA.EvaluationEntry.ComputePhysicsDerivatives,
)


# STELLARATOR_CHECK_PROCESSES=1: compare every batch's input across processes
CHECK_PROCESSES_AGREE = (
    jax.process_count() > 1 and os.environ.get("STELLARATOR_CHECK_PROCESSES") == "1"
)


# STELLARATOR_MEMORY_REPORT=1: every process prints, for each of its own GPUs,
# the bytes in use and the peak so far, at each physics evaluation. The peak
# only ever rises, so the line at which a card's peak jumps names the phase
# that raised it; the first line (prepareEvaluation) carries whatever DESC and
# the field build reached before MaNTA asked for any physics. Printed from the
# physics hooks because those run eagerly -- a print in objective.py would run
# once, when DESC traces it.
MEMORY_REPORT = os.environ.get("STELLARATOR_MEMORY_REPORT") == "1"


def report_memory(tag):
    if not MEMORY_REPORT:
        return
    # what live jax.Arrays hold on each local device: the allocator's in-use
    # figure less scratch and caches, and the only number a CPU device has
    live = {}
    for a in jax.live_arrays():
        for shard in a.addressable_shards:
            live[shard.device.id] = live.get(shard.device.id, 0) + shard.data.nbytes
    cards = []
    for d in jax.local_devices():
        stats = d.memory_stats() or {}  # None on CPU
        cards.append(
            f"{d.id}:{live.get(d.id, 0) / 1e9:6.3f}"
            f"|{stats.get('bytes_in_use', 0) / 1e9:6.2f}"
            f"/{stats.get('peak_bytes_in_use', 0) / 1e9:6.2f}"
        )
    print(
        f"[mem p{jax.process_index()}] {tag:<34} device:live|in_use/peak GB  "
        + "  ".join(cards),
        flush=True,
    )


def lineax_ignores_sharding():
    """Make lineax compare array structures by shape and dtype alone.

    Needed for useShardMap. yancc's operators declare their structures as
    bare `jax.ShapeDtypeStruct(shape, dtype)`, with no sharding. Inside
    jax.shard_map every traced array's shape carries the Manual mesh it is
    traced over, and lineax compares shardings along with shapes and dtypes
    (`strip_weak_dtype` keeps them), so the first `IdentityLinearOperator.mv`
    of a Krylov solve raises "Vector and operator structures do not match"
    while tracing. Under a plain jit neither side has a sharding, which is
    why only shard_map ever saw it. Shapes and dtypes are still compared.

    Measured on jax 0.9.2 / lineax 0.1.0. Process-wide, idempotent, and
    refuses by name if a lineax lacks the function it replaces, rather than
    leaving the original failure to surface mid-trace. The real fix is
    upstream, in either yancc (structures from the arrays it holds) or
    lineax (shardings ignored, or None matching any).
    """
    import lineax._misc
    import lineax._operator
    import lineax._solve
    import lineax._solver.misc

    if getattr(lineax._misc, "_manta_ignores_sharding", False):
        return
    modules = (lineax._misc, lineax._operator, lineax._solve, lineax._solver.misc)
    missing = [m.__name__ for m in modules if not hasattr(m, "strip_weak_dtype")]
    if missing:
        raise RuntimeError(
            f"useShardMap: this lineax has no strip_weak_dtype in {missing}, so "
            "its structure comparison cannot be relaxed; see lineax_ignores_sharding"
        )

    def strip(tree):
        return jax.tree.map(
            lambda x: (
                jax.ShapeDtypeStruct(x.shape, x.dtype)
                if type(x) is jax.ShapeDtypeStruct
                else x
            ),
            tree,
        )

    for m in modules:
        m.strip_weak_dtype = strip
    lineax._misc._manta_ignores_sharding = True


def check_batch_size(batch_size, use_batching, ndevices=None):
    """Refuse a batch_size the device mesh cannot split evenly.

    Each round of a batched evaluation is `batch_size` points sharded over
    every device in the job -- on every node, not just this one -- so it has to
    be a multiple of the global device count. Left alone, the first evaluation
    dies in jax.device_put with a sharding error that names neither.
    Without batching every point goes at once and is padded to a multiple of
    the device count instead, so there is nothing to check.
    """
    if not use_batching:
        return
    n = len(jax.devices()) if ndevices is None else ndevices
    if batch_size <= 0 or batch_size % n != 0:
        lower = (batch_size // n) * n
        upper = lower + n
        options = " or ".join(
            f"{b} ({b // n} per device per round)" for b in (lower, upper) if b > 0
        )
        raise ValueError(
            f"batch_size = {batch_size} does not split over the {n} devices of "
            f"this job ({jax.process_count()} process(es)): each round shards "
            f"batch_size points over every device, so it must be a multiple of "
            f"{n}. Use {options}."
        )


# one barrier id per restart read: every process reads in the same order, so
# the counters agree, and no id is ever reused
_restart_barriers = itertools.count()

# how long a process waits at the barrier for the slowest one to finish the
# run before (the processes do the same work, so this is a hang detector)
RESTART_BARRIER_TIMEOUT_MS = 60 * 60 * 1000


def _restart_barrier():
    """Block until every process reaches the same restart read.

    A host-level barrier on jax.distributed's coordination service, not
    multihost_utils.sync_global_devices: that one is an all-gather of device
    arrays and fails on tracers, and the restart is read while DESC traces
    the objective (ObjectiveFromUser.build runs it under jax.eval_shape) as
    well as eagerly. The client is a private attribute of jax.distributed;
    a JAX without it fails here by name rather than racing the read.
    """
    from jax._src import distributed

    client = distributed.global_state.client
    if client is None:
        raise RuntimeError(
            "several JAX processes but no jax.distributed client to hold the "
            "restart barrier on"
        )
    client.wait_at_barrier(
        f"stellarator-restart-{next(_restart_barriers)}",
        RESTART_BARRIER_TIMEOUT_MS,
    )


def per_process_files(solver_config):
    """`solver_config` with each process past the first writing files of its
    own: `name_p<i>.nc` and so on.

    Every process runs MaNTA and writes its output, so on a shared filesystem
    they would all write one file. Process 0 keeps the configured names, so
    what a single-process run would write is where it always was.

    Every process *reads* its restart from process 0's file, the configured
    `RestartFile`, never from its own `_p<i>` copy. The processes run one
    solve redundantly and shard its physics batches between them, so they
    must start from one state; reading their own copies, a stale `_p<i>`
    file left by an earlier job (another equilibrium, a killed run) was
    preferred over the fresh shared one, and the processes fed different
    states into the same collectives -- a silently mixed run or a hang.

    Reading process 0's file needs process 0 to have finished writing it,
    which nothing else orders: a process that reaches its next run first
    would read the previous state or a half-written file. Hence the barrier,
    which every process reaches because every one builds and reconfigures
    the same cases in the same order (`_restart_barrier`, a host barrier, so
    it holds under DESC's tracing too).
    """
    if jax.process_count() == 1:
        return solver_config
    out = dict(solver_config)
    if out.get("restart"):
        # MaNTA falls back to OutputFilename + ".restart.nc" (PyRunner.cpp),
        # which below becomes this process's own copy: name process 0's
        if not out.get("RestartFile") and "OutputFilename" in out:
            out["RestartFile"] = out["OutputFilename"] + ".restart.nc"
        _restart_barrier()
    i = jax.process_index()
    if i == 0:
        return out
    if "OutputFilename" in out:
        out["OutputFilename"] = f"{out['OutputFilename']}_p{i}"
    return out


def padded_batch(m, batch_size, use_batching):
    """(rounds, padded size) of a batch of m points.

    useBatching splits it into rounds of batch_size points, each one vmap;
    without, it is one vmap over all m, padded only so the device mesh splits
    it evenly. Every array a batch is evaluated with -- fields, states,
    positions -- is padded to this one size, or the vmap refuses them.
    """
    if use_batching:
        rounds = -(-m // batch_size)
        return rounds, rounds * batch_size
    n = len(jax.devices())
    return 0, -(-m // n) * n


def _scalars_per_point(tree):
    """A State's (nScalars,) global scalars as one row per point, so that every
    leaf has the points on axis 0 (see STATE_AXES). Anything else unchanged."""
    if not isinstance(tree, State):
        return tree
    scalars = tree.Scalars
    if scalars is None or not eqx.is_array(scalars) or scalars.ndim != 1:
        return tree
    n = tree.Variable.shape[0]
    return eqx.tree_at(
        lambda st: st.Scalars,
        tree,
        jnp.broadcast_to(scalars, (n,) + scalars.shape),
    )


def _pad_state(tree, pad_width):
    """Pads all array leaves of a PyTree along axis 0 by repeating the last entry."""
    tree = _scalars_per_point(tree)
    dynamic, static = eqx.partition(tree, eqx.is_array)
    padded = jax.tree_util.tree_map(
        lambda leaf: jnp.pad(leaf, ((0, pad_width), (0, 0)), mode="edge"), dynamic
    )
    return eqx.combine(padded, static)


def _unpad_state(tree, length):
    """Slices all array leaves of a PyTree back to `length` along axis 0."""
    dynamic, static = eqx.partition(tree, eqx.is_array)
    return eqx.combine(
        jax.tree_util.tree_map(lambda leaf: leaf[:length, ...], dynamic), static
    )


class StellaratorTransport(MaNTA.TransportSystem):
    regrid = MaNTA.Regrid.InPlace

    def __init__(self, config, yancc_wrapper: yancc_data, itg: ITGFlux = None):
        """`itg`, an `itg_wrapper.ITGFlux`, adds the NN ITG heat flux to the
        neoclassical one; it is required when the config sets `useITGProxy`
        and refused otherwise, so the config says what physics a run had."""
        solver_config = per_process_files(config["Solver"])
        config = {**config, "Solver": solver_config}
        config_in = config
        st_config = config["Stellarator"]
        normalization = config.get("Normalization", {})
        # what the adjoint differentiates: the name of one of the objective
        # methods below (StoredEnergy, ITGHeatFlux, ...)
        objective = config.get("Objective", "StoredEnergy")

        # Built and passed rather than assigned: see buildSpec. params is a
        # local until the base class exists, because until then there is no
        # C++ object behind self to hang attributes on.

        self.xL = solver_config["LowerBoundary"]
        self.xR = solver_config["UpperBoundary"]

        config = StellaratorConfig(rhoUpper=self.xR, **st_config)

        # The reference values everything is normalised to; see
        # config.DEFAULT_NORMALIZATION. Changing one changes what the
        # normalised entries of config["Stellarator"] mean, so a physically
        # identical run needs config.rescale_config as well.
        self.params = StellaratorParams(config, **normalization_args(normalization))

        if self.params.config.useITGProxy and itg is None:
            raise ValueError("useITGProxy is set but no ITGFlux was passed")
        if itg is not None and not self.params.config.useITGProxy:
            raise ValueError("an ITGFlux was passed but useITGProxy is not set")
        self.itg = itg
        # what ComputePhysics evaluates: an eqx.Module when the ITG term is on,
        # so its arrays are traced, not baked in
        self.flux_fn = compute_dke_sol if itg is None else SumFlux(compute_dke_sol, itg)
        if self.params.config.diffusiveEr:
            self.flux_fn = DiffusiveErFlux(self.flux_fn)
        # if "Superconvergent" in solver_config and solver_config["Superconvergent"]:
        #     raise RuntimeError(
        #         "Superconvergent is not compatible with this physics case"
        #     )

        MaNTA.TransportSystem.__init__(self, buildSpec(self.params))
        self.batch_size = self.params.config.batch_size
        check_batch_size(self.batch_size, self.params.config.useBatching)
        if self.params.config.useShardMap:
            lineax_ignores_sharding()

        self.yancc_wrapper = yancc_wrapper
        self.points = MaNTA.getNodes(
            solver_config["GridPoints"],
            solver_config["PolynomialDegree"],
        )

        self.doTimeMarch = (
            True if solver_config.get("SteadyStateSolver") == "TimeMarch" else False
        )

        self.nchunks = self.params.config.nchunks
        self.max_batch = self.nchunks * self.batch_size

        self.pnorm = self.params.constants.T0 * self.params.constants.n0
        # self.field, self.vp, self.vpp = self.yancc_wrapper.get_fields()

        self.field, self.vp, self.vpp = self.yancc_wrapper.get_fields_at_rho(
            self.points
        )
        self.vp_interp = interpax.Akima1DInterpolator(self.points, self.vp, check=False)
        if self.params.config.SourceScalars:
            # The scalar constraints read u alone, so IDACalcIC -- which holds
            # every differential value fixed -- cannot reach them
            # (IDA_LINESEARCH_FAIL): a steady solve through start_steady only.
            # And the plain scheme on a fixed grid: ScalarG integrates on the
            # k+1 basis nodes, and the adjoint's scalar terms take those to be
            # the physics nodes the spatial parameters live on.
            if self.params.config.adaptiveGrid or self.doTimeMarch:
                raise ValueError(
                    "SourceScalars needs the sliced steady solve: not adaptiveGrid, "
                    "not SteadyStateSolver = 'TimeMarch'"
                )
            if solver_config.get("Superconvergent"):
                raise ValueError(
                    "SourceScalars needs the plain scheme, not Superconvergent"
                )
            # KINSOL under pseudo-transient damping rejects every step: the
            # constraints are algebraic and never read their scalars, so the
            # damping reaches u alone and the heights are free to jump, which
            # its ||F||-based acceptance refuses at every dt (measured under
            # TEST_STELLARATOR: 11 of 11 rejected, ||F|| growing as 1/dt). The
            # NewtonStep loop converges in as many steps as without the
            # scalars, and undamped KINSOL -- make_objective's gradient solve --
            # converges too.
            if (
                solver_config.get("SteadyStateTest") == "Residual"
                and solver_config.get("SteadyStateSolver", "PseudoTransient")
                == "PseudoTransient"
            ):
                raise ValueError(
                    "SourceScalars with SteadyStateTest = 'Residual' needs "
                    "SteadyStateSolver = 'Newton'; under 'PseudoTransient' use "
                    "the default NewtonStep test"
                )
        # the scalar constraints' targets, by (scalar, abscissae); see ScalarG
        self._scalar_targets = {}
        objectives = {
            "StoredEnergy": self.StoredEnergy,
            "HeatingPower": self.HeatingPower,
            "FusionPower": self.FusionPower,
            "tauE": self.tauE,
            "TripleProduct": self.TripleProduct,
            "ITGHeatFlux": self.ITGHeatFlux,
        }
        if objective not in objectives:
            raise ValueError(
                f"unknown Objective {objective!r}; expected one of {sorted(objectives)}"
            )
        if objective == "ITGHeatFlux" and self.itg is None:
            raise ValueError("Objective = ITGHeatFlux needs the ITG term (useITGProxy)")
        g = [objectives[objective]]
        # PressureObjectives: one more objective per physics node, whose value
        # is the pressure there, so the adjoint returns d p(x_j) / d(geometry)
        # beside dG/d(geometry). objective.py contracts those rows with the
        # tangent, which is what gives the pressure profile a derivative.
        # BootstrapObjectives: the same for the bootstrap current <J||B>, after
        # the pressures when both are on. objective.py reads the node values
        # back from G and their derivatives from G_p's rows, objective by
        # objective in this order: G, pressures, bootstrap currents.
        self.pressure_objectives = bool(config_in.get("PressureObjectives", False))
        self.bootstrap_objectives = bool(config_in.get("BootstrapObjectives", False))
        if self.bootstrap_objectives and not self.params.config.evolveDensity:
            raise ValueError(
                "BootstrapObjectives needs evolveDensity: without electrons the "
                "case carries no bootstrap current"
            )
        # the physics nodes' quadrature weights: what the adjoint integrates
        # dg/d(scalars) with, under SourceScalars
        node_weights = None
        if self.params.config.SourceScalars:
            node_weights = np.asarray(
                MaNTA.getPhysicsWeights(
                    list(solver_config["GridPoints"]), solver_config["PolynomialDegree"]
                )
            ).ravel()
            assert len(node_weights) == len(self.points)
        if self.pressure_objectives or self.bootstrap_objectives:
            if self.params.config.adaptiveGrid or solver_config.get("Superconvergent"):
                raise ValueError(
                    "PressureObjectives and BootstrapObjectives need a fixed grid "
                    "and the plain scheme: their objectives pick out the physics "
                    "nodes by position"
                )
            weights = np.asarray(
                MaNTA.getPhysicsWeights(
                    list(solver_config["GridPoints"]), solver_config["PolynomialDegree"]
                )
            ).ravel()
            assert len(weights) == len(self.points)
            nodes_and_weights = list(zip(map(float, self.points), map(float, weights)))
        if self.pressure_objectives:
            g += [partial(self.PressureAtNode, xj, wj) for xj, wj in nodes_and_weights]
        if self.bootstrap_objectives:
            g += [partial(self.BootstrapAtNode, xj, wj) for xj, wj in nodes_and_weights]

        self.levels = []  # (cells, k) of each plan MaNTA handed over
        ### for adaptive grid problems ###

        # batch size M -> (rounds, padded Params). Set by prepareEvaluation from
        # MaNTA's plan; see there.
        self.layout = {}
        # reuseF1: batch size M -> the last drift-kinetic solution at each of
        # its (padded) points, sharded as _evaluate's inputs are. Emptied with
        # the layout, since a new plan means new points.
        self._f1 = {}
        self._warm_flux = WarmFlux(self.flux_fn)
        self._warm_jac = WarmJac(self.flux_fn)

        self.rounds = 0  # rounds the machine ran

        if self.params.config.adaptiveGrid:
            solver_config["tauScaling"] = "Diffusive"
            solver_config["tauUpdate"] = "ContinuationStep"
            solver_config["MeshAdaptation"] = True
            solver_config["MeshAdaptationThreshold"] = 1.25
            solver_config["DegreeTolerance"] = 1e-6
            solver_config["PhysicsParallelism"] = self.batch_size
            if self.params.config.useBatching:
                # without it every batch is one vmap, of any size
                solver_config["MaxPhysicsBatch"] = self.max_batch
            solver_config.pop("GridPoints", None)

        self.adjointProblem = StellaratorAdjointProblem(
            self, g, self.yancc_wrapper, self.points, node_weights
        )

        self.runner = FFIRunner(
            self, self.points, len(g), self.adjointProblem.np, spatialParameters=True
        )

        self.runner.configure(solver_config)

    def release(self):
        """Drop the runner and the adjoint problem, so this case can be freed.

        The case holds its runner and the runner's C++ side holds the case
        through a shared_ptr, a cycle Python's collector cannot see: without
        this a StellaratorTransport -- its solver, its fields, the adjoint
        problem -- is never freed. Call it once every value read from the
        runner is concrete (jax.block_until_ready them first: the reads are
        FFI calls on the runner's address, and CPU dispatch can be
        asynchronous). Not under a trace, where the compiled program still
        refers to the runner. The case is unusable afterwards.
        """
        self.runner = None
        self.adjointProblem = None

    def reconfigure(self, solver_config):
        self.runner.configure(per_process_files(solver_config))
        return True

    def run(self, tFinal=None):
        # what getAdjointGradients hands the gradient read; only the sliced
        # steady solve below produces one
        self.steady_outcome = None
        if self.params.config.SourceScalars and tFinal is not None:
            raise ValueError("SourceScalars runs steady solves only; drop tFinal")
        if tFinal is not None:
            self.runner.Run(tFinal)
            return 0
        else:
            if self.params.config.adaptiveGrid or self.doTimeMarch:
                self.runner.Run_ss()
                return 1
            else:
                outcome = self.runner.start_steady()

                jax.debug.print(
                    "MaNTA returned steady-state outcome {val}", val=outcome
                )

                with jax.default_device(jax.local_devices(backend="cpu")[0]):
                    # each branch returns the outcome, so the value leaving
                    # the cond exists only once finish_steady (where the
                    # adjoint is solved) or abandon_steady has run: that is
                    # what orders a later gradient read after them
                    def true_fn():
                        self.runner.finish_steady()
                        return outcome

                    def false_fn():
                        self.runner.abandon_steady()
                        return outcome

                    self.steady_outcome = jax.lax.cond(
                        jnp.equal(outcome, MaNTA.SteadyOutcome.Converged),
                        true_fn,
                        false_fn,
                    )
                    ec = jnp.equal(self.steady_outcome, MaNTA.SteadyOutcome.Converged)
                    jax.debug.print("ec: {val}", val=ec)

                    # self._report_objective_estimate()
                    return ec

    def objectiveEstimate(self):
        """G, its first-order correction to the fixed point, and a bound.

        A steady solve stops when ||F|| is small, not when G is, so a scan
        differencing G between two configurations is reading the answer moving
        *plus* each solve stopping short. `uncertainty` is a bound on the
        second, and is the number that says whether a difference between two
        points means anything.

        Empty for a time-marching run, and for a run configured without
        solveAdjoint -- there is no objective to estimate.
        """
        return self.runner.objectiveEstimate()

    def _report_objective_estimate(self):
        estimate = self.objectiveEstimate()
        if not estimate:
            return
        for i, (value, corrected, uncertainty) in enumerate(
            zip(estimate["value"], estimate["corrected"], estimate["uncertainty"])
        ):
            print(
                f"  G[{i}] = {value:.6e}, corrected {corrected:.6e}, "
                f"uncertainty {uncertainty:.2e}"
            )

    def G(self):
        return self.runner.Get_G()

    def getAdjointGradients(self):
        G, G_p = self.runner.Get_adjoint_gradients(
            getattr(self, "steady_outcome", None)
        )
        return G, G_p

    def getPressure(self, points=None):
        """The pressure at the nodes, in Pa: ions and electrons with
        evolveDensity, which is what DESC's force balance needs; the ion energy,
        the one transported channel, without."""
        if self.params.config.evolveDensity:
            u = self.runner.Get_profile(Channel.IonEnergy) + self.runner.Get_profile(
                Channel.ElectronEnergy
            )
        else:
            u = self.runner.Get_profile(0)
        return 2.0 / 3.0 * u / self.vp * self.pnorm

    def getBootstrapCurrent(self, points=None):
        """The bootstrap current <J||B> [A T m^-2] after a run, at `points` or,
        if None, at the nodes. Read eagerly from the runner, so not under jit."""
        if not self.params.config.evolveDensity:
            raise ValueError(
                "the bootstrap current is carried only with evolveDensity: "
                "without electrons there is none to compute"
            )
        index = StellaratorState.bootstrap_aux_index(self.params)
        jbs = self.runner.getAuxiliary(
            index, None if points is None else [float(p) for p in points]
        )
        return jnp.asarray(jbs) * self.params.constants.BootstrapCurrentNormalization()

    def LowerBoundary(self, index, t):
        return 0.0

    def UpperBoundary(self, index, t):
        if self.params.config.diffusiveEr and index == Channel.Er:
            # Neumann: the datum is the edge flux, zero
            return 0.0
        return self.InitialValue(index, self.xR)

    @property
    def nDirichlet(self):
        """The variables with Dirichlet edge data: all but a diffusive Er."""
        return self.nVars - 1 if self.params.config.diffusiveEr else self.nVars

    # The sources live in sources.py, as pure functions registered per
    # channel; this is the loop over them. A static method, so the callable
    # _evaluate hands to filter_jit is one module-level function for every
    # case: a bound method would compile again for each StellaratorTransport
    # and leave it alive in JAX's cache.
    @staticmethod
    def compute_sources(state, x, t, field, vp, vpp, params: StellaratorParams):
        return _compute_sources(state, x, t, field, vp, vpp, params)

    def StoredEnergy(
        self, field, vp, vpp, geometry, state, x, params: StellaratorParams
    ):

        if self.params.config.evolveDensity:
            return (
                params.constants.n0
                * 1e-20
                * (
                    state.Variable[Channel.IonEnergy]
                    + state.Variable[Channel.ElectronEnergy]
                )
            )
        else:
            return params.constants.n0 * 1e-20 * state.Variable[0]

    def FusionPower(
        self, field, vp, vpp, geometry, state, x, params: StellaratorParams
    ):
        if self.params.config.evolveDensity:
            n = state.Variable[Channel.Density]
            pi = 2.0 / 3.0 * state.Variable[Channel.IonEnergy]
            Ti = pi / n
        else:
            n = StellaratorState.initial_profile(
                x,
                params.config.EdgeDensity,
                params.config.n0,
                params.config.rhoUpper,
                params.config.alpha,
            )
            Ti = 2.0 / 3.0 * state.Variable[0] / n

        return (
            params.constants.AlphaHeating(n, Ti)
            / params.constants.HeatEquationNormalization()
        )

    def HeatingPower(
        self, field, vp, vpp, geometry, state, x, params: StellaratorParams
    ):
        """V' times the auxiliary heating SourceScalar.HeatingPower stands for
        -- NBI with HeatingChannel = "Ion", ECH with "Electron" -- in MW m^-3
        times V''s units, so G is its integral: the volume-averaged heating
        density in MW m^-3 when V' is normalised by the total volume, as the
        drivers' objective functions do, and so proportional to the total
        power at a fixed volume. Under
        SourceScalars its height is the scalar unknown, read off the state, so
        the adjoint carries dG/d(height) through dg's Scalars entry; without,
        the config height."""
        _, shape = source_shape(SourceScalar.HeatingPower, x, params)
        c = params.config
        if c.SourceScalars:
            height = state.Scalars[scalar_index(SourceScalar.HeatingPower, params)]
        else:
            height = c.NBIPower if c.HeatingChannel == "Ion" else c.ECHPower
        return vp * height * shape * params.constants.HeatEquationNormalization() * 1e-6

    def tauE(self, field, vp, vpp, geometry, state, x, params: StellaratorParams):
        args = (field, vp, vpp, geometry, state, x, params)
        return self.StoredEnergy(*args) / self.FusionPower(*args)

    def TripleProduct(self, field, vp, vpp, geometry, state, x, params):
        if self.params.config.evolveDensity:
            n = state.Variable[Channel.Density]
            pi = 2.0 / 3.0 * state.Variable[Channel.IonEnergy]
            Ti = pi / n
        else:
            n = StellaratorState.initial_profile(
                x,
                params.config.EdgeDensity,
                params.config.n0,
                params.config.rhoUpper,
                params.config.alpha,
            )
            Ti = 2.0 / 3.0 * state.Variable[0] / n

        return n * Ti * self.tauE(field, vp, vpp, geometry, state, x, params)

    def PressureAtNode(self, xj, wj, field, vp, vpp, geometry, state, x, params):
        """The pressure at the physics node x_j, in units of n0 T0, as an
        objective: MaNTA reports sum_m w_m g(x_m), so g is p / w_j at x_j and
        zero at every other node. Physics nodes are interior, so V' > 0. The
        same pressure getPressure reports: ions and electrons with
        evolveDensity."""
        if params.config.evolveDensity:
            u = (
                state.Variable[Channel.IonEnergy]
                + state.Variable[Channel.ElectronEnergy]
            )
        else:
            u = state.Variable[0]
        p = 2.0 / 3.0 * u / vp
        return jnp.where(jnp.abs(x - xj) < 1e-12, p / wj, 0.0 * p)

    def BootstrapAtNode(self, xj, wj, field, vp, vpp, geometry, state, x, params):
        """The bootstrap current <J||B> at the physics node x_j, in
        BootstrapCurrentNormalization, as an objective: p/w_j at x_j and zero
        elsewhere, as PressureAtNode. It reads the aux variable, so its
        derivative reaches the adjoint through dG/d(phi)."""
        jbs = StellaratorState.bootstrap_of(state, params)
        return jnp.where(jnp.abs(x - xj) < 1e-12, jbs / wj, 0.0 * jbs)

    def ITGHeatFlux(self, field, vp, vpp, geometry, state, x, params):
        """V' <q_ITG . grad rho>, the NN ITG ion heat flux, in the units MaNTA
        transports it in and with the sign of an outward flux: G is then its
        integral over rho. Reads `geometry` (the ITG signals at this node), V'
        and V'' explicitly, so the adjoint's explicit term carries all three.
        """
        flux, _ = self.itg.local(
            geometry, state, x, 0.0, vp, vpp, params, params.config.evolveDensity
        )
        channel = Channel.IonEnergy if params.config.evolveDensity else 0
        # local's sign follows compute_dke_sol's, where the flux enters negated
        return -flux[channel]

    # Nothing is read off self inside the trace. params and vp_interp are
    # arguments: arrays closed over are captured from whichever call compiled
    # first, and JAX >= 0.9 hoists them into hidden executable arguments the
    # cached fast path then fails to supply ("Execution supplied 2 arguments
    # but compiled program expected 4"). And self is not a static argument
    # either: jit keeps its static arguments in its cache, so that compiled
    # once per case and kept every case alive. index and x go in as arrays,
    # since filter_jit would otherwise compile per value.
    def InitialValue(self, index, x):
        return self._initial_value_jit(
            self.params, jnp.asarray(index), jnp.asarray(x), self.vp_interp
        )

    @staticmethod
    @eqx.filter_jit
    def _initial_value_jit(params, index, x, vp_interp):
        return StellaratorTransport._initial_value(params, index, x, vp_interp)

    def upper_boundary_values(self, Vp):
        """The Dirichlet data at x_R, as a function of V' on the field's rho.

        `UpperBoundary` is `InitialValue(i, xR)`, and the evolved variables are
        V' times a profile, so the edge data move with V'. The adjoint returns
        dG/d(g_D) for each variable (the boundary sensitivities); this is the
        g_D(V') to chain it through. It repeats the two interpolations V' goes
        through on its way to `vp_interp`: onto the MaNTA nodes
        (`get_fields_at_rho`), then the Akima interpolant evaluated at x_R.
        """
        vp = interpax.interp1d(self.points, self.yancc_wrapper.rho, Vp, extrap=True)
        vp_interp = interpax.Akima1DInterpolator(self.points, vp, check=False)
        return jnp.stack(
            [
                self._initial_value(self.params, i, self.xR, vp_interp)
                for i in range(self.nDirichlet)
            ]
        )

    @staticmethod
    def _initial_value(params, index, x, vp_interp):
        def constant_density(index, x):
            n = StellaratorState.initial_profile(
                x,
                params.config.EdgeDensity,
                params.config.n0,
                params.config.rhoUpper,
                params.config.alpha,
            )
            # the same temperature profile as the evolving-density branch, so
            # that T0 (and, through _scalar_target, TTarget) mean the same in
            # both; T0 defaults to EdgeTemperature, the flat profile this was
            T = StellaratorState.initial_profile(
                x,
                params.config.EdgeTemperature,
                params.config.T0,
                params.config.rhoUpper,
                params.config.alpha,
            )

            return 1.5 * T * n * vp_interp(x)

        def ambipolar(index, x):
            def n0(x):
                return StellaratorState.initial_profile(
                    x,
                    params.config.EdgeDensity,
                    params.config.n0,
                    params.config.rhoUpper,
                    params.config.alpha,
                ) * vp_interp(x)

            def ui0(x):
                return (
                    3.0
                    / 2.0
                    * n0(x)
                    * StellaratorState.initial_profile(
                        x,
                        params.config.EdgeTemperature,
                        params.config.T0,
                        params.config.rhoUpper,
                        params.config.alpha,
                    )
                )

            def ue0(x):
                return (
                    3.0
                    / 2.0
                    * n0(x)
                    * StellaratorState.initial_profile(
                        x,
                        params.config.EdgeTemperature,
                        params.config.T0,
                        params.config.rhoUpper,
                        params.config.alpha,
                    )
                )

            def Er0(x):
                # V' Er = 0, as the algebraic model's InitialAuxValue starts
                # it; switch clamps an index past the last branch, so Er needs
                # a branch of its own even though it is only ever zero
                return 0.0 * x

            return jax.lax.switch(index, [n0, ui0, ue0, Er0], x)

        return jax.lax.cond(
            params.config.evolveDensity, ambipolar, constant_density, index, x
        )

    def InitialDerivative(self, index, x):
        return self._initial_derivative_jit(
            self.params, jnp.asarray(index), jnp.asarray(x, dtype=float), self.vp_interp
        )

    @staticmethod
    @eqx.filter_jit
    def _initial_derivative_jit(params, index, x, vp_interp):
        return jax.grad(StellaratorTransport._initial_value, argnums=2)(
            params, index, x, vp_interp
        )

    def InitialAuxValue(self, index, x):
        return 0.0

    # ------------------------------------------------------------------ #
    # Global scalars (SourceScalars)                                     #
    # ------------------------------------------------------------------ #
    #
    # Two algebraic unknowns, the particle source height and the heating
    # height (sources.SourceScalar), and two constraints:
    #
    #     G_s = sum_j w_j (u_c(x_j) - u_c,init(x_j)) = 0,
    #
    # c the density for the first and the heated channel's energy for the
    # second, u_init the initial profile (InitialValue). The variables are V'
    # times a density, so sum_j w_j u_c is the channel's content -- particles,
    # or energy in units of n0 T0 -- and the solve finds the source heights
    # that hold the content of the initial profile. Neither constraint reads
    # the scalars themselves: they act through the sources alone, and the
    # scalar block of the bordered Newton system is zero.

    @staticmethod
    def scalar_channel(s, params):
        """The solver's variable index scalar s constrains: the density for
        the particle source height, the heated channel for the heating."""
        kind = scalar_kinds(params)[s]
        if kind == SourceScalar.ParticleSourceHeight:
            return variable_index(Channel.Density, params)
        return variable_index(heated_channel(params), params)

    @staticmethod
    def scalar_target(params, s, x, vp_interp):
        """u_init of scalar s's channel at x under the targets: params with the
        initial profile's n0, T0 replaced by nTarget, TTarget. The one
        definition of G_s's target -- _scalar_target evaluates it, and
        dScalarG_dp differentiates it in V' with jax.grad."""
        params = eqx.tree_at(
            lambda p: (p.config.n0, p.config.T0),
            params,
            (params.config.nTarget, params.config.TTarget),
        )
        channel = StellaratorTransport.scalar_channel(s, params)
        return StellaratorTransport._initial_value(
            params, jnp.asarray(int(channel)), jnp.asarray(x, dtype=float), vp_interp
        )

    def _scalar_target(self, s, abscissae):
        """u_init of scalar s's channel at the abscissae; fixed for a case
        (the initial profile and V' do not move), so cached."""
        key = (int(s), tuple(float(x) for x in abscissae))
        if key not in self._scalar_targets:
            self._scalar_targets[key] = np.asarray(
                self.scalar_target(self.params, int(s), abscissae, self.vp_interp)
            )
        return self._scalar_targets[key]

    def InitialScalarValue(self, s):
        c = self.params.config
        if scalar_kinds(self.params)[s] == SourceScalar.ParticleSourceHeight:
            return float(c.ParticleSourceHeight)
        return float(c.NBIPower if c.HeatingChannel == "Ion" else c.ECHPower)

    def InitialScalarDerivative(self, s, states, states_dot, weights):
        # algebraic, and a steady solve never reads it
        return 0.0

    def ScalarG(self, s, states, states_dot, abscissae, weights, phi_boundary, t):
        c = self.scalar_channel(s, self.params)
        u = np.asarray(states["Variable"])[:, c]
        w = np.asarray(weights).ravel()
        return float(w @ (u - self._scalar_target(s, abscissae)))

    def ScalarGPrime(self, states, states_dot, abscissae, weights, phi_boundary, t):
        """dG_s/d(state): the weights in the channel's Variable column, nothing
        else; no time derivative anywhere. Each dict carries every key of the
        state's, as the caster reads them all."""
        w = np.asarray(weights).ravel()

        def zero():
            return {k: np.zeros_like(np.asarray(v)) for k, v in states.items()}

        dG, dGdot = [], []
        for s in range(self.nScalars):
            d = zero()
            d["Variable"][:, self.scalar_channel(s, self.params)] = w
            dG.append(d)
            dGdot.append(zero())
        return [dG, dGdot]

    def dSources_dScalars(self, i, state, x, t):
        """d(V' S_i)/d(scalar s) for every scalar s, at x: variable i's row of
        the coupling, (nScalars,) -- indexed by scalar, the variable fixed.
        Each scalar is the height of a Gaussian in one channel, so the entry is
        V' times that unit Gaussian where it feeds variable i and zero
        elsewhere. V' is the node's own -- what the sources are evaluated
        with -- where x is a node."""
        x = float(x)
        points = np.asarray(self.points)
        j = int(np.argmin(np.abs(points - x)))
        vp = (
            float(self.vp[j])
            if abs(points[j] - x) < 1e-12
            else float(self.vp_interp(x))
        )
        out = np.zeros(self.nScalars)
        for s, kind in enumerate(scalar_kinds(self.params)):
            channel, shape = source_shape(kind, x, self.params)
            if variable_index(channel, self.params) == i:
                out[s] = vp * float(shape)
        return out

    # yancc evaluations made by every instance in this process, by hook: what a
    # steady solve costs, counted where it is spent (diagnostics read it)
    evaluation_counts = {"ComputePhysics": 0, "ComputePhysicsDerivatives": 0}

    @Physics_Decorator
    def ComputePhysics(self, states, positions, t):
        StellaratorTransport.evaluation_counts["ComputePhysics"] += 1

        warm = self.params.config.reuseF1
        dke_data = self._evaluate(
            self._warm_flux if warm else self.flux_fn,
            states,
            positions,
            t,
            vmap_axes_wfield,
            self.yancc_wrapper.pitchgrid,
            self.yancc_wrapper.speedgrid,
            self.params,
            self.params.config.evolveDensity,
            warm=warm,
        )

        sources = self._evaluate(
            self.compute_sources, states, positions, t, vmap_axes_sources, self.params
        )

        if self.params.config.diffusiveEr:
            # the current is the Er row's source; see DiffusiveErFlux
            er_source, *aux = dke_data[1]
            return [dke_data[0], list(sources) + [er_source], aux]
        return [dke_data[0], sources, dke_data[1]]

    @Physics_Decorator
    def ComputePhysicsDerivatives(self, states, positions, t):
        StellaratorTransport.evaluation_counts["ComputePhysicsDerivatives"] += 1

        warm = self.params.config.reuseF1
        ddke_data = self._evaluate(
            self._warm_jac if warm else eqx.filter_jacrev(self.flux_fn),
            states,
            positions,
            t,
            vmap_axes_wfield,
            self.yancc_wrapper.pitchgrid,
            self.yancc_wrapper.speedgrid,
            self.params,
            self.params.config.evolveDensity,
            warm=warm,
        )

        dsources = self._evaluate(
            eqx.filter_jacrev(self.compute_sources),
            states,
            positions,
            t,
            vmap_axes_sources,
            self.params,
        )

        if self.params.config.diffusiveEr:
            der_source, *daux = ddke_data[1]
            return [ddke_data[0], list(dsources) + [der_source], daux]
        return [ddke_data[0], dsources, ddke_data[1]]

    def prepareEvaluation(self, plan):
        # called before physics are evaluated at a new set of points, generates field data at these points
        self.layout = {}
        self._f1 = {}
        points_of = {}

        for site in plan.sites:
            if site.entry not in BATCHED:
                continue
            points = jnp.asarray(site.points).ravel()
            m = len(points)
            if m in points_of:
                if not jnp.array_equal(points_of[m], points):
                    raise RuntimeError(
                        f"two batched sites of {m} points at different points; "
                        "Params cannot be keyed by batch size on this plan"
                    )
                continue
            if self.params.config.useBatching and m > self.max_batch:
                raise RuntimeError(
                    f"the plan announces a batch of {m} points, past the {
                        self.max_batch
                    } "
                    f"this case holds at once ({self.nchunks} rounds of {
                        self.batch_size
                    })"
                )
            points_of[m] = points

            rounds, size = padded_batch(
                m, self.batch_size, self.params.config.useBatching
            )
            pad_width = size - m

            # don't pad the field itself, just evaluate at the padded points
            fields_interp, vp_interp, vpp_interp = self.yancc_wrapper.get_fields_at_rho(
                jnp.pad(points, (0, pad_width), mode="edge")
            )
            self.layout[m] = (
                rounds,
                fields_interp,
                vp_interp,
                vpp_interp,
            )

        self.levels.append((plan.grid.getNCells(), plan.k))
        report_memory(f"prepareEvaluation k={plan.k}")

    def _f1_shape(self):
        """One point's drift-kinetic unknown: (species, nx, nalpha, ntheta,
        nzeta), as yancc's DKESolution.f1 holds it."""
        ns = 2 if self.params.config.evolveDensity else 1
        return (
            ns,
            self.yancc_wrapper.speedgrid.nx,
            self.yancc_wrapper.pitchgrid.nalpha,
            self.field.ntheta,
            self.field.nzeta,
        )

    def _evaluate(self, func, _states, _positions, t, vmap_axes, *args, warm=False):
        """
        Evaluate physics, add padding

        With `warm`, `func` takes the drift-kinetic warm start as a last
        argument and returns it as a carry (WarmFlux, WarmJac); the batch's
        cache entry goes in, and the new solutions replace it.
        """
        m = len(_positions)
        rounds = self.nchunks
        if CHECK_PROCESSES_AGREE:
            # raises at the first evaluation where the processes' solvers have
            # diverged, instead of hanging in the next collective
            multihost_utils.assert_equal(
                np.asarray(_positions), f"positions of a batch of {m}"
            )
            multihost_utils.assert_equal(
                np.asarray(_states.Variable), f"state of a batch of {m}"
            )
        if m not in self.layout:
            raise RuntimeError(
                f"a batch of {m} points that the evaluation plan did not announce"
            )

        # rounds is 0 without useBatching: one vmap over the whole batch
        rounds, fields, vp, vpp = self.layout[m]
        pad = padded_batch(m, self.batch_size, self.params.config.useBatching)[1] - m
        states = _pad_state(_states, pad)
        positions = jnp.pad(_positions, (0, pad), mode="edge")

        if warm:
            f1 = self._f1.get(m)
            if f1 is None:
                # zeros: the start a cold solve makes, built sharded rather
                # than on one device and copied out
                f1 = jax.jit(
                    lambda: jnp.zeros((len(positions),) + self._f1_shape()),
                    out_shardings=data_sharding,
                )()
            out, self._f1[m] = vmap_batched(
                func,
                tuple(vmap_axes) + (0,),
                chunk_size=self.batch_size,
                nchunks=rounds,
                sharding=data_sharding,
                has_carry=True,
                use_shard_map=self.params.config.useShardMap,
            )(states, positions, t, fields, vp, vpp, *args, f1)
        else:
            out = vmap_batched(
                func,
                vmap_axes,
                chunk_size=self.batch_size,
                nchunks=rounds,
                sharding=data_sharding,
                use_shard_map=self.params.config.useShardMap,
            )(states, positions, t, fields, vp, vpp, *args)

        self.rounds += rounds
        report_memory(f"{getattr(func, '__name__', type(func).__name__)} m={m}")
        return _unpad_state(out, m)

    """
    Create the adjoint problem associated with this transport system
    
    Returns
    -------
    MaNTA.AdjointProblem
        The adjoint problem object
    """

    def createAdjointProblem(self):
        return self.adjointProblem


def _sources_of_tree(tree, states, x, params):
    return StellaratorTransport.compute_sources(
        states, x, 0, tree[0], tree[1], tree[2], params
    )


# Module level, not a closure built per call: filter_jit keys its cache on the
# function, so a fresh closure compiled on every adjoint solve.
_sources_field_jac = eqx.filter_jit(
    eqx.filter_vmap(
        eqx.filter_jacrev(_sources_of_tree), in_axes=(0, STATE_AXES, 0, None)
    )
)


class StellaratorAdjointProblem(MaNTA.AdjointProblem):
    def __init__(
        self,
        transport_system: StellaratorTransport,
        g,
        yancc_data: yancc_data,
        points,
        node_weights=None,
    ):
        MaNTA.AdjointProblem.__init__(self)

        self.g = g
        self.ng = len(self.g)  # g functions passed in as an array
        self.yancc_wrapper = yancc_data
        boundary_field = yancc_data.fields_unstacked[-1]

        flat, _ = jax.flatten_util.ravel_pytree(
            (eqx.filter(boundary_field, eqx.is_array))
        )

        ###

        # perform padding of arrays
        npoints = len(points)

        self.batch_size = transport_system.batch_size
        self.use_batching = transport_system.params.config.useBatching
        # rounds is 0 without useBatching: one vmap over every node
        self.nrounds, size = padded_batch(npoints, self.batch_size, self.use_batching)
        self.pad_width = size - npoints
        self.field, self.vp, self.vpp = self.yancc_wrapper.get_fields_at_rho(
            jnp.pad(points, (0, self.pad_width), mode="edge")
        )

        ###

        self.npoints = npoints
        # add 1 for vp and 1 for vpp, which we also take gradients with respect to
        # -2 is for NFP and source, integer leaves which we don't get gradients of
        self.np_field = len(flat) - 2 + 1 + 1

        # The ITG geometry at each node -- its signals -- is a spatial
        # parameter block of its own after V'': n_itg columns, one node's
        # signals ravelled. objective.py contracts these columns with the
        # tangent of the same quantity.
        self.itg = transport_system.itg
        self.flux_fn = transport_system.flux_fn
        if self.itg is not None:
            self.itg_geometry = self.itg.geometry_at(
                jnp.pad(points, (0, self.pad_width), mode="edge")
            )
            node0 = jax.tree.map(lambda leaf: leaf[0], self.itg_geometry)
            self.n_itg = jax.flatten_util.ravel_pytree(node0)[0].size
        else:
            self.itg_geometry = None
            self.n_itg = 0

        self.np_cell = self.np_field + self.n_itg
        self.np = self.np_cell
        self.np_boundary = 0

        self.spatialParameters = True
        self.compute_sources = transport_system.compute_sources

        # SourceScalars: the physics nodes' quadrature weights, which dg's
        # Scalars entry is integrated with, and what dScalarG_dp needs of the
        # constraints. Values and staticmethods, not the case itself: the case
        # already holds this object.
        self.node_weights = None if node_weights is None else jnp.asarray(node_weights)
        self.vp_interp = transport_system.vp_interp
        self.points = transport_system.points

        self.params = transport_system.params
        # from the spec: 3 and 2 with evolveDensity, 4 and 1 when Er is
        # diffusive, 1 and 0 without evolveDensity
        self.nVars = transport_system.nVars
        self.nAux = transport_system.nAux

        self.UpperBoundarySensitivities = {}
        self.LowerBoundarySensitivities = {}

        # The Dirichlet edge data depend on V' (see upper_boundary_values), so
        # G also depends on them. One parameter per Dirichlet variable --
        # every one but a diffusive Er, whose edge condition is a zero flux --
        # appended after the np_cell spatial ones: columns np_cell ..
        # np_cell + nDirichlet - 1.
        for i in range(transport_system.nDirichlet):
            self.addUpperBoundarySensitivity(i)

    # each g is g(field, vp, vpp, geometry, state, x, params), geometry the ITG
    # signals at the node (None without the ITG term)
    _g_axes = (0, 0, 0, 0, STATE_AXES, 0, None)

    def _g_explicit(self):
        """What g reads besides the state: the parameters its explicit
        derivative is taken with respect to, in G_p's column order."""
        return (self.field, self.vp, self.vpp, self.itg_geometry)

    @MaNTA_Decorator
    def gFn(self, i, states, positions):
        out = _unpad_state(
            jax.vmap(self.g[i], in_axes=self._g_axes)(
                *self._g_explicit(), states, positions, self.params
            ),
            self.npoints,
        )
        return out

    @MaNTA_Decorator
    def dgFndp(self, i, states, positions):

        g = self.g[i]

        def g_of(explicit, state, x, params):
            return g(*explicit, state, x, params)

        fgrad_vmap = eqx.filter_vmap(
            eqx.filter_grad(g_of), in_axes=((0, 0, 0, 0), STATE_AXES, 0, None)
        )
        grad_out = fgrad_vmap(self._g_explicit(), states, positions, self.params)

        # ravelled per node as (field, V', V'', ITG geometry): the order of
        # G_p's columns, so no reordering is needed
        grad_unstack = tree_unstack(grad_out)[: self.npoints]
        grad_unraveled = jnp.stack(
            [jax.flatten_util.ravel_pytree(g)[0] for g in grad_unstack], axis=0
        )
        assert grad_unraveled.shape[1] == self.np_cell, (
            grad_unraveled.shape,
            self.np_cell,
        )
        # unweighted: PyAdjointProblem::explicitParameterDerivative applies
        # the quadrature weight w_i of each node itself
        # zero columns for the boundary sensitivities: g does not read them
        grad_w_vprime = jnp.pad(
            grad_unraveled,
            ((0, 0), (0, self.np_boundary)),
            mode="constant",
        )

        return grad_w_vprime.transpose()

    @MaNTA_Decorator
    def dg(self, i, states, positions):
        out = jax.vmap(jax.grad(self.g[i], argnums=4), in_axes=self._g_axes)(
            *self._g_explicit(), states, positions, self.params
        )
        out = _unpad_state(out, self.npoints)
        if self.node_weights is not None and getattr(out, "Scalars", None) is not None:
            # dG/d(scalars) is one integrated vector, and the vmapped gradient
            # carries it per node: weight and sum it here, or to_manta keeps
            # the first node's and drops the rest
            out = eqx.tree_at(
                lambda st: st.Scalars, out, self.node_weights @ out.Scalars
            )
        return out

    def dScalarG_dp(self, s, states, states_dot, abscissae, weights, phi_boundary, t):
        """dG_s/dp, (np, nPoints): G_s reads the parameters only through its
        target, sum_j w_j u_init(x_j) under nTarget, TTarget (scalar_target),
        and that only through V', so the only nonzero row is V''s: jax.grad of
        the target in the node V' -- derived, not written out, so it cannot
        drift from what ScalarG evaluates (a hand-written -w f once used the
        initial profile's n0, T0 and was ~7x off for aux_power). Column m is
        physics node m, which ScalarG's abscissae are on the plain scheme the
        case insists on."""
        x = np.asarray(abscissae, dtype=float)
        if len(x) != self.npoints:
            raise RuntimeError(
                f"ScalarG has {len(x)} abscissae against {self.npoints} physics "
                "nodes; dScalarG_dp takes them to be the same points"
            )
        w = jnp.asarray(weights).ravel()
        points = jnp.asarray(self.points)

        def G_of_vp(vp):
            # G_s = w . (u - target): only the target reads the parameters, and
            # only through V', interpolated as the case interpolates it
            vp_interp = interpax.Akima1DInterpolator(points, vp, check=False)
            target = StellaratorTransport.scalar_target(self.params, s, x, vp_interp)
            return -jnp.dot(w, target)

        dG_dvp = jax.grad(G_of_vp)(jnp.asarray(self.vp_interp(points)))
        out = np.zeros((self.np, len(x)))
        # per node the parameters ravel as (field, V', V'', ITG geometry); see
        # dgFndp. V' follows the field's np_field - 2 entries.
        out[self.np_field - 2, :] = np.asarray(dG_dvp)
        return out

    @Physics_Decorator
    def ComputePhysicsDerivatives(self, _states, _positions):

        positions = jnp.pad(_positions, (0, self.pad_width), mode="edge")
        states = _pad_state(_states, self.pad_width)

        nchunks = self.nrounds
        # dke_field_jac itself for the bare neoclassical flux, so the traced
        # function -- and with it JAX's persistent-cache key -- is what it
        # always was; anything wrapped (the ITG term, a diffusive Er) is
        # differentiated as a whole
        ddke_data = vmap_batched(
            (
                dke_field_jac
                if self.flux_fn is compute_dke_sol
                else FieldJac(self.flux_fn)
            ),
            vmap_axes=vmap_axes_wfield,
            chunk_size=self.batch_size,
            nchunks=nchunks,
            sharding=data_sharding,
            use_shard_map=self.params.config.useShardMap,
        )(
            states,
            positions,
            0,
            self.field,
            self.vp,
            self.vpp,
            self.yancc_wrapper.pitchgrid,
            self.yancc_wrapper.speedgrid,
            self.params,
            self.params.config.evolveDensity,
        )
        report_memory(f"adjoint flux jacobian m={self.npoints}")

        tree_in = (self.field, self.vp, self.vpp)

        dsources = _sources_field_jac(tree_in, states, positions, self.params)
        report_memory(f"adjoint sources jacobian m={self.npoints}")

        def unravel(grad_out):

            grad_unstack = tree_unstack(grad_out)[: self.npoints]
            grad_unraveled = jnp.stack(
                [jax.flatten_util.ravel_pytree(g)[0] for g in grad_unstack], axis=0
            )
            return grad_unraveled.transpose()

        if self.itg is not None:
            ditg = vmap_batched(
                itg_geometry_jac,
                vmap_axes=vmap_axes_itg_geometry,
                chunk_size=self.batch_size,
                nchunks=nchunks,
                sharding=data_sharding,
                use_shard_map=self.params.config.useShardMap,
            )(
                self.itg,
                self.itg_geometry,
                states,
                positions,
                self.vp,
                self.vpp,
                self.params,
                self.params.config.evolveDensity,
            )

        def with_itg(block, itg_block):
            # rows: the field's np_field, then the ITG geometry's n_itg
            if self.itg is None:
                return block
            if itg_block is None:  # the sources do not read the ITG geometry
                return jnp.concatenate(
                    [block, jnp.zeros((self.n_itg, block.shape[1]))], axis=0
                )
            return jnp.concatenate([block, unravel(itg_block)], axis=0)

        def itg_flux_part(i):
            # the ITG term has one flux per transport channel, none for Er
            if self.itg is None or i >= len(ditg[0]):
                return None
            return ditg[0][i]

        dsigma_out = []
        dsources_out = []
        daux_out = []
        for i in range(0, self.nVars):
            dsigma_out.append(with_itg(unravel(ddke_data[0][i]), itg_flux_part(i)))
        for i in range(0, len(dsources)):
            dsources_out.append(with_itg(unravel(dsources[i]), None))

        # the aux rows the flux returned, after any that are sources
        aux_rows = ddke_data[1]
        if self.params.config.diffusiveEr:
            # the Er row's source is the current, which came back in the
            # auxiliary slot (DiffusiveErFlux); SumFlux takes it from the
            # neoclassical solve alone, so it does not read the ITG geometry
            dsources_out.append(with_itg(unravel(aux_rows[0]), None))
            aux_rows = aux_rows[1:]

        def itg_aux_part(i):
            # the ITG term returns one aux, for the ambipolarity row; the
            # bootstrap row comes from the neoclassical solve alone
            if self.itg is None or self.params.config.diffusiveEr:
                return None
            return ditg[1][i] if i < len(ditg[1]) else None

        for i in range(0, self.nAux):
            daux_out.append(with_itg(unravel(aux_rows[i]), itg_aux_part(i)))

        return [dsigma_out, dsources_out, daux_out]

    def computeUpperBoundarySensitivity(self, i, pIndex):
        if (i, pIndex) in self.UpperBoundarySensitivities:
            return True
        else:
            return False

    def computeLowerBoundarySensitivity(self, i, pIndex):
        if (i, pIndex) in self.LowerBoundarySensitivities:
            return True
        else:
            return False

    def addUpperBoundarySensitivity(self, i):
        self.UpperBoundarySensitivities[(i, self.np)] = True
        self.np += 1
        self.np_boundary += 1

    def addLowerBoundarySensitivity(self, i):
        self.LowerBoundarySensitivities[(i, self.np)] = True
        self.np += 1
        self.np_boundary += 1

"""Process-wide setup for the stellarator case: environment variables,
jax.distributed on several nodes, JAX's configuration, and the device mesh.

All of it runs on import, once, and the order is the point of the file:

1. the environment JAX and XLA read, before jax is imported or a backend starts;
2. jax.distributed.initialize(), before anything touches a device;
3. the BLAS thread counts, before manta -- and MKL with it -- is imported;
4. the configuration and the mesh, which start the backends.

So import this before manta, desc, yancc or anything else that might touch a
device. `stellarator_multichannel` does, ahead of its other imports, and the
drivers get it by importing that module first. Nothing here may import them.
"""

import os

# These used to be set by FFIRunner at import. They moved out when that
# module became library code inside the package: process-wide policy set as a
# side effect of importing a library applies to every caller, including ones
# that wanted the opposite.
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
# os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
# os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".4"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
os.environ["EQX_ON_ERROR"] = "off"

# No GPU autotuning. On several nodes XLA splits the tuning between processes,
# and its scratch buffers -- largest for the jacrev through yancc -- stay with
# the allocator afterwards, so the processes that tuned the big kernels sit
# 4-12 GB above the rest (measured on 2 x 4 A100: 34 and 25.8 GB against
# 21.9; with the flag, 21.5 on every card). --xla_gpu_shard_autotuning=false
# is no help: every process then tunes everything, and every card goes to the
# higher figure. Set on a single node too, and appended, so other flags already
# set survive. XLA reads XLA_FLAGS when a backend starts, so this only takes
# effect if nothing has touched a device yet.
os.environ["XLA_FLAGS"] = (
    os.environ.get("XLA_FLAGS", "") + " --xla_gpu_autotune_level=0"
).strip()

import jax  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import NamedSharding, PartitionSpec  # noqa: E402

multinode = int(os.environ.get("SLURM_NNODES", "1")) > 1


def _warn_if_backend_started():
    try:
        from jax._src.xla_bridge import backends_are_initialized
    except ImportError:  # a private helper; not worth failing over
        return
    if backends_are_initialized():
        print(
            "WARNING: a JAX backend started before jax_setup was imported, so "
            "XLA_FLAGS set here (no GPU autotuning on several nodes) is "
            "ignored. Import stellarator_multichannel before anything that "
            "touches a device.",
            flush=True,
        )


def _initialize_distributed():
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
    # is imported. setdefault, so a deterministic threaded setup
    # (MKL_CBWR) can still be asked for.
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    # Always print this to verify correct setup
    rank = f"[{jax.process_index()}/{jax.process_count()}]"
    print(f"{rank} devices:", jax.devices(), flush=True)
    print(f"{rank} local devices:", jax.local_devices(), flush=True)
    print(
        f"I will be running a calculation among {jax.process_count()} tasks, "
        f"using a total of {len(jax.devices())} devices "
        f"({len(jax.local_devices())} per slurm task). "
        f"If this does not match your expected number of total devices, "
        f"something is misconfigured",
        flush=True,
    )


if multinode:
    _warn_if_backend_started()
    _initialize_distributed()

# A 1-D mesh over every device, built directly rather than with jax.make_mesh:
# some jax versions refuse make_mesh when the devices span several slices,
# which is what GPUs on several nodes under jax.distributed look like, and its
# topology-aware ordering buys nothing on a single axis. jax.devices() is in
# the same global order on every process, as a mesh spanning them requires.
devices = jax.devices()
print(devices)
mesh = jax.sharding.Mesh(
    np.array(devices), ("axis",), axis_types=(jax.sharding.AxisType.Auto,)
)
data_sharding = NamedSharding(mesh, PartitionSpec("axis"))
static_sharding = NamedSharding(mesh, PartitionSpec())

# jax.config.update("jax_enable_compilation_cache", False)
# jax.config.update("jax_log_compiles", True)
# JAX reads this one when the CPU backend starts, which it has by now, so it
# has no effect here. It had none where it used to be either, after manta.jax's
# import. To turn asynchronous dispatch off, set it before `if multinode` above.
jax.config.update("jax_cpu_enable_async_dispatch", False)
if "JAX_COMPILATION_CACHE_DIR" in os.environ:
    print("Using cache directory: " + os.environ["JAX_COMPILATION_CACHE_DIR"])
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update(
        "jax_persistent_cache_enable_xla_caches",
        "xla_gpu_per_fusion_autotune_cache_dir",
    )

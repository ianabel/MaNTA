"""Write a Slurm job script that runs a configuration's stages one after another.

    python make-job.py <name> [options] > job.sh
    python make-job.py eq_aux_low_col --multinode 2 --time 12:00:00 -o low_col.sh
    sbatch low_col.sh

Each stage of a staged (list) entry becomes one srun of the driver,
`<driver> <name> <k>`, in order, and the job stops at the first that fails
(set -e), so a later stage never appends onto a stage that did not finish. A
plain entry is one srun. Every stage's configuration is resolved here first,
so a typo fails now rather than hours into the job.

The job runs in the directory sbatch is called from (or --workdir): the
drivers write their outputs to the working directory, and a later stage reads
the earlier one's from there, so submit it from where the runs live (paper/
for the paper's). --configs is passed on to every stage.

By default a single node, one task with all its GPUs, as
paper/run_desc_opt.sh runs. --multinode N runs on N nodes with one task per
node, which is how the drivers expect a multi-node run
(stellarator_multichannel.py initialises jax.distributed when
SLURM_NNODES > 1). The environment is run_desc_opt.sh's (module load python,
the desc-env conda environment) unless --setup gives other lines.
"""

import argparse
import os
import shlex
import sys

import base_config

HERE = os.path.dirname(os.path.abspath(__file__))
# paper/run_desc_opt.sh's environment
DEFAULT_SETUP = [
    "module load python",
    "conda activate /global/cfs/cdirs/mp217/eatocco/desc-env",
]
DRIVERS = {
    "optimize": os.path.join(HERE, "desc-optimize.py"),
    "fixed-point": os.path.join(HERE, "desc-fixed-point.py"),
}


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("name", help="a key of the configs file's CONFIGS")
    p.add_argument("--configs", help="the configs file (default: paper/configs.py)")
    p.add_argument(
        "--driver", choices=sorted(DRIVERS), default="optimize", help="which script"
    )
    p.add_argument(
        "--stages",
        help="which stages, as first:last (inclusive) or a comma list; default all",
    )
    p.add_argument(
        "--resolve",
        action="store_true",
        help="pass --resolve to every stage after the first (desc-optimize.py): "
        "re-solve MaNTA's accepted state at the stage's own settings first",
    )
    p.add_argument(
        "--multinode",
        type=int,
        metavar="N",
        help="run on N nodes, one task per node (jax.distributed); default a "
        "single node, one task with all its GPUs, as run_desc_opt.sh does",
    )
    p.add_argument("--gpus-per-node", type=int, default=4)
    p.add_argument("--time", default="8:00:00")
    p.add_argument("--account", default="m4865")
    p.add_argument("--qos", default="regular")
    p.add_argument("--constraint", default="gpu")
    p.add_argument(
        "--hbm80g",
        action="store_true",
        help='request the 80 GB A100s: the constraint becomes "gpu&hbm80g"',
    )
    p.add_argument("--job-name", help="default: the configuration's name")
    p.add_argument("--workdir", help="cd here first (default: where sbatch runs)")
    p.add_argument("--python", default="python", help="the interpreter to run")
    p.add_argument(
        "--setup",
        action="append",
        help="a line to run before the stages; repeat for more. Default: "
        + "; ".join(DEFAULT_SETUP),
    )
    p.add_argument("-o", "--output", help="write here instead of stdout")
    args = p.parse_args()

    if args.configs:
        base_config.use_configs(args.configs)
    configs = base_config.all_configs()
    if args.name not in configs:
        sys.exit(f"no configuration {args.name!r} (python desc-optimize.py --list)")
    n = base_config.stage_count(configs[args.name])
    if n is None:
        stages = [None]
        if args.stages:
            sys.exit(f"{args.name} is not staged; drop --stages")
    elif args.stages is None:
        stages = list(range(n))
    elif ":" in args.stages:
        first, last = (int(v) for v in args.stages.split(":"))
        stages = list(range(first, last + 1))
    else:
        stages = [int(v) for v in args.stages.split(",")]
    for k in stages:
        if k is not None and not 0 <= k < n:
            sys.exit(f"{args.name} has stages 0..{n - 1}, not {k}")
        cfg = base_config.get_config(args.name, k)  # raises on a bad entry
        if cfg["test_flux"]:
            print(
                f"warning: {args.name}"
                + ("" if k is None else f" stage {k}")
                + " runs the test flux",
                file=sys.stderr,
            )
    if args.resolve and args.driver != "optimize":
        sys.exit("--resolve is desc-optimize.py's")

    configs_arg = (
        f" --configs {shlex.quote(os.path.abspath(args.configs))}"
        if args.configs
        else ""
    )
    driver = shlex.quote(DRIVERS[args.driver])
    job_name = args.job_name or args.name
    constraint = args.constraint + ("&hbm80g" if args.hbm80g else "")
    if any(c in constraint for c in "&|"):
        # quoted, as NERSC writes it: sbatch strips the quotes
        constraint = f'"{constraint}"'
    multinode = args.multinode is not None
    if multinode and args.multinode < 2:
        sys.exit("--multinode needs at least 2 nodes; leave it out for one")
    if multinode:
        resources = [
            f"#SBATCH --nodes={args.multinode}",
            "#SBATCH --ntasks-per-node=1",
            f"#SBATCH --gpus-per-node={args.gpus_per_node}",
        ]
        launch = (
            f"srun -u --nodes={args.multinode} --ntasks-per-node=1 "
            f"--gpus-per-node={args.gpus_per_node}"
        )
    else:
        resources = ["#SBATCH --nodes=1", f"#SBATCH --gpus={args.gpus_per_node}"]
        launch = "srun -u"
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH -A {args.account}",
        f"#SBATCH --qos={args.qos}",
        f"#SBATCH --constraint={constraint}",
        *resources,
        f"#SBATCH --time={args.time}",
        f"#SBATCH --output={job_name}-%j.out",
        "",
        "# written by make-job.py: "
        + " ".join(shlex.quote(a) for a in sys.argv[1:]),
        # not -u: module and conda scripts read unset variables
        "set -eo pipefail",
        "export OMP_NUM_THREADS=1",
    ]
    lines += DEFAULT_SETUP if args.setup is None else args.setup
    if args.workdir:
        lines.append(f"cd {shlex.quote(os.path.abspath(args.workdir))}")
    lines += [
        "export HDF5_USE_FILE_LOCKING=FALSE",
        "",
        f'run() {{ echo "=== $* ($(date))"; {launch} '
        f'{shlex.quote(args.python)} {driver} "$@"{configs_arg}; }}',
        "",
    ]
    for i, k in enumerate(stages):
        stage = "" if k is None else f" {k}"
        resolve = " --resolve" if args.resolve and i > 0 else ""
        lines.append(f"run {shlex.quote(args.name)}{stage}{resolve}")
    lines += ["", 'echo "=== done ($(date))"', ""]

    text = "\n".join(lines)
    if args.output:
        with open(args.output, "w") as f:
            f.write(text)
        os.chmod(args.output, 0o755)
        print(f"wrote {args.output}: {len(stages)} run(s)", file=sys.stderr)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()

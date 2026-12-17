# doublemdp

Strictly offline reinforcement learning with 16 baselines: BC, IQL, ReBRAC, DAC,
Diffusion-QL, IDQL, QSM offline port, BDPO, IFQL, FQL, [FBRAC](docs/fbrac.md),
[FAC](docs/fac.md), [MVP](docs/mvp.md), QAM, Q-Flow, and RQL, plus the custom
[Adjointer](docs/adjointer.md), [FIN](docs/fin.md), and [Shourcut](docs/shourcut.md) inner-value variants
the custom [CE_DMD, E_DMD, and Direct_DMD](docs/dmd.md) distribution-matching agents,
the custom [FM_DMD, Local_DMD, Paired_DMD, and Direct_QFlow_DMD](docs/qflow_dmd.md) Q-Flow distillation agents,
and the custom [FakeDMD](docs/fake_dmd.md) score-corrected fake-flow DMD agent.
Algorithm kernels retain their source-specific objectives. Controlled action
chunks, image encoders, and goal conditioning are explicitly named ports.
Full benchmark reproduction remains unfinished; see [RESULTS.md](RESULTS.md).

## Start here

```bash
bash scripts/setup.sh
source .doublemdp/activate.sh
python -m doublemdp --help
```

Setup discovers conda, reuses existing project environments, installs the editable
package, and supplies software rendering libraries. JAX and PyTorch retain their
separate pinned environments; the sweep launcher chooses the correct interpreter.
The generated activation helper selects the correct conda installation even when another conda base is active. No environment-variable exports are needed. `bash scripts/setup.sh --dry-run`
prints the installation commands without changing environments.

One configurable sweep, with training, evaluation, logging, plots, and videos:

```bash
python -m doublemdp data --suites toy
python -m doublemdp sweep \
  --study ~/doublemdp_outputs/my_study \
  --tasks toy:navigation3d toy:bandit3d \
  --agents bc iql rql --seeds 0 1 \
  --steps 100000 --batch-size 256 --action-chunk-length 5 \
  --eval-episodes 30 --record-video --gpus auto
```

`bash scripts/sweep.sh ...` accepts the same sweep arguments without activating
an environment. After setup, `doublemdp ...` is also available inside either
training environment. H=5 uses a shared SMDP port for sequential tasks; one-step
bandits remain H=1. Training runs until the configured step budgets finish,
without a wall-clock limit. Use `stop` to pause a study and `resume` to continue it.

```bash
python -m doublemdp resume ~/doublemdp_outputs/my_study --gpus auto
python -m doublemdp report ~/doublemdp_outputs/my_study
python -m doublemdp stop ~/doublemdp_outputs/my_study
```

Open `~/doublemdp_outputs/my_study/exports/index.html` for progress, per-task
plots, configuration comparisons, and the policy video gallery. Exact configs,
provenance, dataset fingerprints, source snapshots, checkpoints, runtime packages,
metrics, and CSV exports are saved alongside it.

Prepare whole suites without enumerating tasks:

```bash
python -m doublemdp data --suites ogbench toy --validation --exclude-100m
# All registered suites, including images and 100M datasets: inspect the scope first.
python -m doublemdp data --all --validation --extract --dry-run
```

Remove `--dry-run` to execute the full catalog. Missing releases and failed downloads
are recorded in `datasets/preparation.json`; verified dataset paths are indexed in
`datasets/catalog.json` for sweeps. See the guide for optional simulator extraction.

## Configuration and layout

- **[Command-line guide](docs/usage.md)**: environment setup, OGBench/toy examples,
  every configuration knob, Cartesian sweeps, evaluation, and resume.
- **[Architecture and migration](docs/architecture.md)**: package responsibilities,
  agent organization, compatibility, and test selection.
- [Method defaults](configs/methods): parameters and registered source variants.
- [Source/license ledger](PROVENANCE.md), [protocols](docs/expansion_protocol.md),
  [benchmark inventory](docs/benchmark_inventory.md), and
  [acceptance evidence](docs/expansion_acceptance.md).

Each agent has a package under `agents/simple/`, `agents/diffusion/`, or
`agents/flow/`, with an `agent.py` entry point. Training, evaluation, experiment
planning, runtime setup, and reporting have separate packages. Shared components
live beside the methods they serve. Historical reproduction/diagnostic tools are
in `scripts/legacy/`; they are not needed for the everyday workflow.

The older [fast-comparison protocol](docs/fast_comparison.md) and its small command
wrappers remain available for existing studies. Resume an existing study through
its saved plan to retain its frozen code and configuration.

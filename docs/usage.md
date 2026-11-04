# Command-line guide

Run commands from the checkout. After editable installation, `doublemdp` and
`python -m doublemdp` are equivalent. The command `python` below means Python in a
project conda environment. The shell entry points also work without activation.

## 1. Set up conda environments once

```bash
bash scripts/setup.sh
source .doublemdp/activate.sh
```

The script reuses existing environments. It creates missing JAX/PyTorch runtimes
from `environments/*-tested.yml`, installs this checkout, checks dependencies, and
adds OSMesa for headless rendering. It never changes GPU drivers. The setup writes `.doublemdp/activate.sh`, which loads the correct conda shell
hook and activates the absolute environment prefix. This works even when your
current `(base)` shell belongs to another conda installation. Use
`source .doublemdp/activate.sh torch` to activate the PyTorch environment.
A bare `conda activate doublemdp-jax` is not portable across separate conda installs.
For an already completed setup, `bash scripts/setup.sh --activation-only` creates
or refreshes the helper without installing anything.
The selected prefixes are saved in `.doublemdp/runtimes.json` (local, git-ignored).

```bash
# Review without installing.
bash scripts/setup.sh --dry-run
# Explicit conda location and custom environment directory.
bash scripts/setup.sh --conda /opt/miniforge/bin/conda --env-root /scratch/conda-envs
# Just one training backend.
bash scripts/setup.sh --backends jax
# Optional simulator runtimes, all through the same entry point.
bash scripts/setup.sh --runtimes ogbench110 robomimic legacy
# Pinned upstream repositories for numerical reference tests.
bash scripts/setup.sh --references
```

Default OGBench studies use 1.2.0 in the training environments. Native OGBench
1.1.0 protocols need `--runtimes ogbench110`. D4RL needs `legacy` and its MuJoCo
assets; optional legacy suites are `legacy-optional`. Robomimic needs `robomimic`.
Some benchmark inventory rows still require external simulator/hardware assets;
setup does not make those rows runnable. Existing environment versions are checked,
not silently upgraded to a different algorithm backend.

Use `--conda-root /opt/miniforge` on sweep/data/evaluate to override discovery
without shell exports. This flag denotes a conda installation with its `envs/`
folder; custom arbitrary prefixes are remembered by setup's `--env-root`.

## 2. Find tasks, agents, and parameters

```bash
python -m doublemdp list agents
python -m doublemdp list tasks --suite ogbench
python -m doublemdp list tasks --suite toy
python -m doublemdp config --agent rql --task toy:navigation3d --flat
python -m doublemdp config --agent iql \
  --task ogbench:antmaze-large-navigate-singletask-task2-v0 --flat
```

A task is a canonical ID such as `ogbench:scene-play-singletask-task2-v0` or
`toy:navigation3d`. `--tasks` accepts several IDs; `--env`, `--envs` are aliases.
An OGBench name without `ogbench:` is also accepted. `--agents all` selects all 14
registered methods (13 baselines plus [Adjointer](adjointer.md)).
No task is chosen using evaluation scores.

`config` prints the resolved defaults without loading datasets or initializing a
GPU. Inspect the actual keys for the chosen agent: parameter names differ between
source implementations. All saved JSON configuration fields can be overridden.

## 3. Prepare all data at once

Select entire suites; no task or goal IDs are needed:

```bash
# Every standard OGBench dataset (state and image), plus all three toys.
python -m doublemdp data --suites ogbench toy --validation --exclude-100m

# Every OGBench release, including all eleven 100M datasets, plus the toys.
python -m doublemdp data --suites ogbench toy --validation

# A smaller, still suite-wide selection for state-only experiments.
python -m doublemdp data --suites ogbench toy --validation --exclude-100m --modality state

# Entire pinned catalog: OGBench, toys, D4RL, and Robomimic.
python -m doublemdp data --all --validation --extract --dry-run
# Remove --dry-run to execute the full catalog.
```

`--all` includes image data and 100M releases. It does not mean only the seven
fast-comparison tasks. The standard OGBench release contains 85 distinct datasets;
all of its task/goal variants reuse those files. There are 11 additional 100M
releases. State-only standard OGBench selects 47 datasets. The downloader deduplicates
shared URLs, including registered aliases. Toy generation covers the three environments
under the selected `--condition`; choose another data root for other conditions.

`--dry-run` does not download, create directories, or contact the servers. It reports
the resource counts and unavailable releases. `--file-workers 2 --workers 4` controls
concurrent resources and range requests per OGBench file. Validation partners are
always included for 100M sources because the training adapter requires them; their
manifest is published only after all shards, partners, hashes, and counts verify.

The full catalog has 12 D4RL registrations without a released dataset. These are
reported as `blocked`; no fake URL is constructed. Some Robomimic image variants
need official raw-state extraction: use `--extract` after installing its runtime
with `bash scripts/setup.sh --runtimes robomimic`. Without `--extract`, those entries
are explicitly blocked. Data availability does not establish simulator/hardware
availability or compatibility with a continuous-action agent.

Progress and each error are saved in `<data-root>/preparation.json`; a nonzero exit
status means some requested resources remain failed or blocked. Other resources
continue after an individual failure. Rerun the same command to reuse verified
completed files and retry unfinished resources. OGBench HTTP ranges resume; a
partially streamed HDF5 file restarts while completed HDF5 files are reused.
`catalog.json` records prepared canonical task IDs and file/manifest paths, so
sweeps can locate prepared D4RL and Robomimic inputs automatically too.

Exact task selection remains available when useful:

```bash
python -m doublemdp data --tasks ogbench:scene-play-singletask-task2-v0 --validation
```

Default storage is `~/doublemdp_outputs/datasets/{ogbench,toys}`. Set `--data-root`
on both data and sweep commands to use another directory. Downloads resume verified
parts. Toy inputs use a fixed seed (20261102), 100 navigation trajectories or 50,000
bandit samples; these are generation defaults, not a claim of equivalence to a
previously deleted file. Existing toy inputs are checked against saved generation
settings and hashes before reuse. Use a new data root for another condition.

```bash
python -m doublemdp data --tasks toy:navigation3d \
  --data-root ~/doublemdp_outputs/data_gap \
  --count 200 --seed 17 --condition disconnected_support_control --stages 3
```

Use `data --help` for generation knobs. For existing files, no download is needed:

```bash
# A single task accepts a plain file path.
python -m doublemdp sweep --study ~/doublemdp_outputs/custom \
  --tasks toy:navigation3d --dataset /data/navigation.npz \
  --agents bc --steps 10000 --prepare-only
# Multiple tasks use repeatable canonical TASK=PATH mappings.
python -m doublemdp sweep --study ~/doublemdp_outputs/custom_multi \
  --tasks toy:navigation3d toy:bandit3d --agents bc \
  --dataset toy:navigation3d=/data/navigation.npz \
  --dataset toy:bandit3d=/data/bandit.npz --prepare-only
```

The sweep also recognizes the older `expansion/datasets/toys/*seed20261102.npz`
files. D4RL/Robomimic sweeps use the generated catalog, or explicit `--dataset TASK=PATH`
for externally prepared files. Special extraction is also documented in
[benchmark inventory](benchmark_inventory.md).

## 4. Train, evaluate, log, and plot in one command

```bash
bash scripts/sweep.sh \
  --study ~/doublemdp_outputs/h5_two_seeds \
  --tasks \
    ogbench:pointmaze-medium-navigate-singletask-task1-v0 \
    ogbench:antmaze-large-navigate-singletask-task2-v0 \
    ogbench:cube-double-play-singletask-task2-v0 \
    ogbench:scene-play-singletask-task2-v0 \
    toy:complex_maze2d toy:navigation3d toy:bandit3d \
  --agents all --seeds 0 1 --steps 100000 --batch-size 256 \
  --action-chunk-length 5 --eval-episodes 30 --record-video \
  --gpus auto --hours 12
```

This selects 182 jobs. `--gpus auto` uses all visible GPU indices, one trainer per
GPU. On a shared machine, choose your allocation, e.g. `--gpus 0,2,3`. Use
`--gpus cpu` for tiny validation runs. GPU allocation, rendering, library paths,
thread limits, and backend Python selection are handled in child processes.

`--hours` includes checkpoint grace (default 120 seconds). The launcher stops at
the limit and unfinished jobs remain resumable. H, network size, inner generation
steps, candidates, dataset size, and video evaluation all affect runtime; a
12-hour cap is not a completion estimate. `--render egl` opts into EGL on machines
with suitable device permissions; OSMesa is the default.

The default controlled budget is 100,000 outer updates, batch size 256, and 30
final evaluation episodes. BDPO splits its total budget into behavior pretraining
and RL updates; budget-dependent schedules are rescaled and saved. Each method
keeps its resolved task-specific defaults unless explicitly overridden. These
settings are not the earlier fast preset's additional FQL-table tuning. Equal
outer updates do not imply equal computation or a paper reproduction.

`--prepare-only` (alias `--dry-run`) writes configs, provenance, plan, and an empty
report without starting training. Inspect these before launching a large grid.
Preparation checks dataset files/hashes and interpreter paths; it does not certify
every benchmark/backend combination or initialize all simulators.

## 5. Set any configuration value or sweep it

| Mechanism | Purpose |
|---|---|
| `--steps`, `--batch-size`, `--eval-episodes`, `--eval-interval` | Common training/evaluation settings |
| `--save-interval`, `--log-interval`, `--evaluation-seed` | Checkpoint/log cadence and held-out episode seed |
| `--action-chunk-length H` (alias `--chunk-size`) | Joint action chunk horizon |
| `--set dotted.key=VALUE` | Repeatable setting applied to all selected agents |
| `--agent-set AGENT:dotted.key=VALUE` | Setting applied to one selected agent |
| `--grid 'dotted.key=[VALUES]'` | Cartesian sweep axis; repeat for multiple axes |
| `--config file.json` | Nested JSON overrides, including advanced options |
| `--allow-new-keys` | Explicitly allow keys absent from resolved defaults |

```bash
python -m doublemdp sweep --study ~/doublemdp_outputs/rql_grid \
  --tasks toy:navigation3d --agents rql --seeds 0 1 \
  --steps 20000 --eval-interval 5000 --batch-size 128 \
  --set 'agent.actor_hidden_dims=[128,128]' \
  --set 'agent.value_hidden_dims=[128,128]' \
  --set agent.flow_steps=5 \
  --grid 'agent.lr=[0.0001,0.0003]' \
  --grid 'action_chunk_length=[1,3,5]' \
  --gpus 0,1 --prepare-only

python -m doublemdp sweep --study ~/doublemdp_outputs/mixed \
  --tasks toy:navigation3d --agents iql rql --seeds 0 1 \
  --agent-set iql:agent.expectile=0.7 \
  --agent-set rql:agent.flow_steps=5 --action-chunk-length 5 --prepare-only
```

Values use JSON types: `true`, `false`, `null`, numbers, and arrays. Quote arrays
and strings containing spaces so the shell passes them unchanged. Plain strings
such as `agent.q_agg=min` also work. Unknown dotted keys fail early; inspect
`config --flat` for the correct spelling. For an advanced option missing from the
resolved defaults, use a JSON config or `--allow-new-keys`; the option must still
be supported by its consumer. Agent constructor validation is performed when the
job starts. This switch does not implement new algorithm capabilities.

Precedence: resolved method/task defaults → controlled budget adaptation → JSON
and named flags → `--set` → `--agent-set` → grid values. Primitive discounts are
converted to macro discounts after overrides when using the common chunk port.
Method, task, seed, output paths, and interpreter assignment belong to the plan;
use their dedicated options rather than changing experiment identity through
`--set`. The plan synchronizes mirrored top-level/protocol budget fields.

Common chunks jointly predict H actions and execute them in order. They sum
discounted rewards and bootstrap at gamma^H without crossing episode boundaries;
base kernels stay H1 with an H×A output. This is an explicit controlled variant.
It currently supports state, reward-single-task data, with H≥1. H=3/5 have direct
smoke/regression coverage; larger horizons are supported by the sampler but need
appropriate data and a runtime pilot. One-step bandits stay H1, and equivalent
bandit configurations in an H sweep are deduplicated.

For native objectives use `--profile native_reproduction --chunk-mode native`.
RQL's native horizon is `agent.h`; QAM-family methods use `agent.horizon_length`
and `agent.action_chunking`. The native RQL sampler is separate from the controlled
SMDP port. Methods without native chunks reject H>1 in native mode. Inner sampling
steps are separate parameters: inspect `agent.flow_steps`, `agent.T`,
`agent.n_timesteps`, or BDPO's nested diffusion settings with `config --flat`.
Native defaults retain their source budgets unless overridden; changed scientific
settings are recorded in `native_protocol_overrides`.

## 6. Resume, stop, reevaluate, and view results

```bash
python -m doublemdp resume ~/doublemdp_outputs/h5_two_seeds --gpus auto --hours 12
python -m doublemdp resume ~/doublemdp_outputs/h5_two_seeds --gpus 0,1 --retry-failed
python -m doublemdp stop ~/doublemdp_outputs/h5_two_seeds
python -m doublemdp report ~/doublemdp_outputs/h5_two_seeds
python -m doublemdp evaluate ~/doublemdp_outputs/h5_two_seeds \
  --gpu 0 --episodes 30 --record-video
```

Resume uses the frozen plan/source and checks runtime packages and dataset hashes.
Do not edit a launched study's configuration or source snapshot; use a new study
path for changed experiments. Completed runs are skipped. Failed jobs require
`--retry-failed`. Moving a Torch checkpoint between CPU and CUDA is not an automatic
checkpoint migration; keep the allocation compatible with its saved agent device.
Existing studies from before this refactor can be resumed through the same command.

`evaluate` works with an entire study, one run directory, or one checkpoint. It
uses each run's saved backend and refreshes the report after evaluation. Saved
reevaluations have their own `reevaluations/<id>/` directory, configuration,
runtime record, trajectories, and videos. The report includes separate reevaluation
plots and `reevaluations.csv`; a new score never silently replaces the original
protocol result or rollout artifacts. Single runs get a
`report/exports/index.html` report. `report` only reads run evidence and regenerates
exports; it does not load models or run environments.

Study outputs:

```text
plan.json, protocol.json       frozen selection and run matrix
configs/                      exact initial configs and parameter provenance
source/, source_snapshot/     code used by workers
runtime/                      actual interpreter/package records
runs/<task>/<agent>/<grid>/<seed>/
  config.json, checkpoint.pkl  effective config and complete optimizer/RNG state
  metrics.jsonl, status.json  training/evaluation progress
  evaluation_records/        individual evaluation evidence
  evaluation/                policy videos and verified manifests
  reevaluations/<id>/         separate manual evaluations and their configurations
exports/
  index.html, progress.md     per-task plots, grid labels, video gallery, progress
  results.csv                completed final scores and separate partial scores
  seed_aggregates.csv         groups only matching task/configuration/data
  hyperparameters.csv        flattened effective settings
  configurations.jsonl       initial/effective configurations and provenance
  learning_curves.csv, evaluation_records.jsonl, videos.csv
  reevaluations.csv           manual scores/seeds, separate from final certification
```

Training evaluation and reports run automatically during sweeps and at completion.
Use multiple evaluation intervals for curves with multiple points; final-only
runs correctly show a single measured point. Different tasks and grid settings
are not pooled into one score or connected into one learning curve.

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
An OGBench name without `ogbench:` is also accepted. `--agents all` selects 27
methods: 16 baselines and the custom Adjointer, FIN, Shourcut, CE_DMD (`ce_dmd`),
E_DMD (`e_dmd`), Direct_DMD (`direct_dmd`), FM_DMD (`fm_dmd`), Local_DMD
(`local_dmd`), Paired_DMD (`paired_dmd`), Direct_QFlow_DMD (`direct_qflow_dmd`), and
FakeDMD (`fake_dmd`) agents.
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
  --gpus auto
```

This selects 266 jobs. `--gpus auto` uses all visible GPU indices, one trainer per
GPU. On a shared machine, choose your allocation, e.g. `--gpus 0,2,3`. Use
`--gpus cpu` for tiny validation runs. GPU allocation, rendering, library paths,
thread limits, and backend Python selection are handled in child processes.

Training has no wall-clock limit: the launcher runs queued jobs until their
configured step budgets finish, unless explicitly stopped or interrupted.
`--hours` is no longer accepted; remove it from older commands.
`--grace-seconds` (default 120) only controls checkpoint grace after an explicit
stop or interrupt. H, network size, inner generation steps, candidates, dataset
size, and video evaluation all affect runtime. `--render egl` opts into EGL on
machines with suitable device permissions; OSMesa is the default.

Already-running launchers keep the code they started with. To apply this change
to an active study, request `stop`, wait for its launcher to exit, then `resume`
from the updated workspace without `--hours`.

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
| `--dataset-size 25` | Single dataset percentage; shortcut for `--set dataset_subset.percent=25` |
| `--dataset-sampling reward_softmax\|uniform`, `--dataset-seed N` | Trajectory selection rule and optional fixed subset seed |
| `--set dotted.key=VALUE` | Repeatable setting applied to all selected agents |
| `--agent-set AGENT:dotted.key=VALUE` | Setting applied to one selected agent |
| `--grid 'dotted.key=[VALUES]'` | Cartesian sweep axis; repeat for multiple axes. `agent.bootstrap_chain` applies only to FIN |
| `--config file.json` | Nested JSON overrides, including advanced options |
| `--allow-new-keys` | Explicitly allow keys absent from resolved defaults |

### Dataset-size ablations

Dataset size is an ordinary configuration field, `dataset_subset.percent`.
Set one value with `--set dataset_subset.percent=25` (or `--dataset-size 25`),
or include it as another axis in an existing grid:

```bash
bash scripts/sweep.sh \
  --study ~/doublemdp_outputs/dataset_size \
  --tasks ogbench:pointmaze-medium-navigate-singletask-task1-v0 \
  --agents fin rql qflow --seeds 0 1 \
  --grid 'dataset_subset.percent=[100,50,25,10]' \
  --steps 100000 --batch-size 256 --action-chunk-length 5 \
  --eval-interval 5000 --eval-episodes 30 --gpus auto
```

This creates 24 runs: three agents × two seeds × four dataset sizes. Add
`--prepare-only` to inspect the plan before training. The default is 100% when
the field is not overridden. It also works with toy, D4RL, and Robomimic data
with recorded episode boundaries. Download/prepare the complete source once;
training uses indexed views and never rewrites that source.

The axis combines normally with other `--grid` settings, including FIN's scoped
`agent.bootstrap_chain` axis. A single value applies to all existing combinations
without adding an axis. JSON files passed through `--config` use the same field:

```json
{"dataset_subset": {"percent": 25, "strategy": "reward_softmax", "seed": null}}
```

The older `--dataset-size 100 50 25 10` syntax is replaced by the ordinary grid
shown above; `--dataset-size` accepts exactly one value.

The default `--dataset-sampling reward_softmax` follows the selection rule in
[Value Forcing, Appendix D.1](https://arxiv.org/pdf/2611.02160): sample trajectories
without replacement, with softmax weights from their mean rewards, once per
training seed. Rewards are scored before agent-specific normalization/scaling.
Use `--dataset-sampling uniform` for equal-probability trajectory sampling.
Subsets are nested across percentages for the same source, sampling rule, and
seed; this implementation uses one seeded weighted ordering. Selection is
independent of agent initialization and minibatch RNGs. Agents using identical
source preprocessing share the selection. Native loaders with different row
filtering can differ; use the controlled profile for a shared data comparison.

By default the subset seed equals the training seed. Add `--dataset-seed 42` to
keep the same subset across training seeds too. The retained trajectory count is
`max(1, floor(total_trajectories * percent / 100))`; with unequal episode lengths,
the realized transition percentage differs. Entire trajectories are retained, so
action chunks never connect separate episodes. Fit normalization on the retained
training data. Update budgets stay unchanged; epoch-defined phases such as FAC's
behavior pretraining naturally become shorter on smaller data unless an explicit
step budget is set.

For every reduced-data run, `dataset_subset.json` saves actual counts, selection
settings, and checksums; `dataset_subset.npz` saves selected logical source-row
indices, trajectory IDs, and scores. Indices refer to the training source after
native filtering and before subsampling or IDQL's optional 95/5 split. The
complete source identity is saved in `dataset.json`. Membership is checked on
resume. The resolved `config.json` contains `dataset_subset.percent`, `.strategy`,
and `.seed`; dataset size is a separate sweep/report condition. These fields also
accept `--set`/`--grid`, for example `--grid 'dataset_subset.percent=[100,50]'`.
`config --set dataset_subset.percent=25` previews one size; multiple values use
`sweep --grid` just like other parameters.

Reduced-data runs currently require fixed rewards: use OGBench `singletask`
tasks rather than dynamic goal relabeling. Native cyclic shard replacement is
also rejected; use `--profile controlled_comparison` for global sampling across
the declared shards. Existing immutable studies keep their saved configurations;
use a new study directory for a dataset-size ablation.

### Other configuration grids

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

### MVP and Shourcut

```bash
bash scripts/sweep.sh --study ~/doublemdp_outputs/one_step_flows \
  --tasks ogbench:cube-double-play-singletask-task2-v0 \
  --agents mvp shourcut --seeds 0 1 --steps 100000 --action-chunk-length 5 \
  --grid 'dataset_subset.percent=[100,25]' --gpus auto
```

MVP trains its mean-velocity actor with the instantaneous velocity constraint and
ranks one-step action candidates with its critic. Shourcut trains one network
to predict endpoints at several step sizes and deploys its full step from noise
to action. To override settings per method, add e.g.
`--agent-set mvp:agent.actor_num_samples=16` or `--agent-set shourcut:agent.alpha=8`.
Preview any resolved configuration with `python -m doublemdp config --agent shourcut
--task ogbench:scene-play-singletask-task2-v0 --flat`.
The agent guides cover the reported MVP settings and the rationale for Shourcut’s
loss weights. [MVP](mvp.md) · [Shourcut](shourcut.md)

### Distribution-matching agents

`ce_dmd`, `e_dmd`, and `direct_dmd` train a one-step actor by distribution matching
toward `μ exp(Q/τ)`. They deploy one actor call with no candidates. They differ in
how they estimate the matching direction: a clean critic with an intermediate
energy and two scores, an energy with a behavior/student classifier, or one
log-ratio scalar. `agent.temperature` is their main task setting. Direct_DMD's
`agent.value_backup=intermediate` and the `agent.stochastic_dual` head of E_DMD and
Direct_DMD are explicit variants. See [DMD agents](dmd.md).

```bash
bash scripts/sweep.sh --study ~/doublemdp_outputs/dmd \
  --tasks ogbench:cube-double-play-singletask-task2-v0 \
  --agents ce_dmd e_dmd direct_dmd --seeds 0 1 --steps 100000 \
  --action-chunk-length 5 --grid 'agent.temperature=[1,3]' --gpus auto
```

### Q-Flow distillation agents

`fm_dmd`, `local_dmd`, `paired_dmd`, and `direct_qflow_dmd` train a multi-step
Q-Flow teacher and distill it into a one-call generator. They deploy one generator
call with no candidates. They differ in the student's target (a tilted behavior
score or one teacher step from the student's own marginal) and in the teacher's
value learning (Q-Flow's full rollouts, a paired bootstrap correction, or one shared
time-conditioned value). The first three train the `qflow` teacher unchanged. All
four read `agent.guidance_lambda` and `agent.q_agg` per task from Q-Flow. See
[Q-Flow distillation agents](qflow_dmd.md).

```bash
bash scripts/sweep.sh --study ~/doublemdp_outputs/qflow_dmd \
  --tasks ogbench:cube-double-play-singletask-task2-v0 \
  --agents local_dmd paired_dmd direct_qflow_dmd --seeds 0 1 --steps 500000 \
  --action-chunk-length 5 --grid 'agent.blur_sigma=[0.3,1.0]' --gpus auto
```

### FakeDMD

`fake_dmd` distills a one-call generator by DMD toward the behavior distribution tilted
by its own critic. It has no Q-Flow teacher, classifier or rollout. A scalar value is
learned along the generator's own fake flow, with a correction for the change in the
density ratio between the sampled time and the action. The tuned defaults keep training the
behavior flow after release and warm-start the generator on it; `--set
agent.freeze_behavior=true --set agent.actor_warmstart=false` restores the note's schedule.
See [FakeDMD](fake_dmd.md).

```bash
bash scripts/sweep.sh --study ~/doublemdp_outputs/fake_dmd \
  --tasks ogbench:cube-double-play-singletask-task2-v0 \
  --agents fake_dmd --seeds 0 1 --steps 500000 \
  --action-chunk-length 5 --grid 'agent.alpha=[1.0,3.0]' --gpus auto
```

### FAC and FIN flow agents

`fac` follows the [FAC paper](https://arxiv.org/pdf/2602.18015) and pinned author
kernel: behavior-flow pretraining, a frozen full-dataset density cache, then
conservative critic and one-step actor learning. `--steps` counts the final
actor/critic stage; pretraining and density estimation are additional work.
The reported task defaults, source discrepancies, phase accounting, and resume
details are documented in [FAC](fac.md).

`fin` uses FBRAC's architecture and RQL's matched task-specific `agent.alpha`
(general fallback `alpha=1`), preserving the other FBRAC settings. It adds time to its
critic, trains cross-transition inner-value TD using dataset actions reversed
through the current actor's ODE as in RQL, and improves its actor through one
local Euler step on forward flow-matching samples. The successor
latent comes from the current policy's actual chain. Current times are continuous
uniform; independent next times use `{0,1/F,...,(F-1)/F}`. Only this bootstrap
chain switches between SDE (default) and ODE; deployment keeps FBRAC's ODE.
See [FIN](fin.md) for equations and endpoint/ensemble conventions.

`--grid 'agent.bootstrap_chain=["ode","sde"]'` is scoped to FIN even when
multiple agents are selected. Other agents keep their original configurations
and run once per combination of the remaining axes, task, and seed. For example,
`--agents fin fbrac rql` with this grid produces two FIN runs, one FBRAC run,
and one RQL run per task and seed. Without FIN selected, this axis has no effect.
For a fixed FIN-only setting, use `--agent-set fin:agent.bootstrap_chain=ode`;
the general `--set` flag still applies to all selected agents.

```bash
# FAC with reported settings resolved for the selected task.
bash scripts/sweep.sh --study ~/doublemdp_outputs/fac \
  --tasks ogbench:cube-double-play-singletask-task2-v0 --agents fac \
  --profile native_reproduction --steps 1000000 --seeds 0 1 --gpus auto

# FIN: compare the two bootstrap chains with identical H5 settings.
bash scripts/sweep.sh --study ~/doublemdp_outputs/fin \
  --tasks toy:navigation3d --agents fin --seeds 0 1 \
  --steps 100000 --action-chunk-length 5 \
  --grid 'agent.bootstrap_chain=["ode","sde"]' --gpus auto
```

Both use the normal saved configs, checkpoints, evaluation, reports, and fixed
Bellman diagnostic. The shared `agent.target_learning.mode` switches also apply.
For an explicitly reduced FAC correctness check, set
`--set agent.bc_pretrain_steps=2`; reducing `--steps` alone retains the reported
BC epoch budget and full-data density calculation.

### PointMaze actor gradients and deployed inner values

To see the critic signal used by the **actor update**, open
`<run>/visualization/pointmaze/actor_update/index.html`. These plots appear
at each state-based PointMaze evaluation for agents with an action-space
value signal. For example, FBRAC shows the gradient through its remaining ODE
steps, while FQL has one panel for its one-step actor. Set
`--set visualization.pointmaze.actor_updates=false` to disable this gallery.
The objective, coordinates, supported steps and exclusions for every agent
are listed in the [PointMaze actor-gradient guide](pointmaze_actor_gradients.md).

For FIN, Q-Flow, and RQL on state-based OGBench `pointmaze-*` tasks, every evaluation also saves
three maze value heatmaps at flow times `k=0`, `0.5`, and `1`. Open
`<run>/visualization/pointmaze/index.html` to compare evaluation checkpoints;
each `step_XXXXXXXXX/` contains the three PNGs, numeric `values.npz`, and
`metadata.json`. The maps use the deployed policy's ODE trajectories and the
online inner-value ensemble mean:

| Agent | Policy trajectory | Inner-value network |
|---|---|---|
| FIN | Current `actor_flow`, configured best-of-N | `critic(s, a^k, k)` |
| Q-Flow standard | Current `actor_bc_flow`, one candidate | `tc_critic(s, a^k, time_features(k))` |
| Q-Flow advanced | Current `actor_bc_flow`, configured best-of-N | `tc_critic(s, a^k, time_features(k))` |
| RQL | Current EMA `target_actor`, as in evaluation | Online `value([s, a^k, k])` |

The same sampled path supplies all three times. Here `k=0` means Gaussian noise
and `k=1` means the generated, clipped action. Intermediate latents remain
unclipped; `k=0.5` uses interpolation within an Euler step when the step count
is odd. Full action chunks are passed to the inner critic. Values reflect each
method's own learning objective, with ensemble averaging for display.

Red arrows overlay each collision-free grid point at all three times. They show
the derivative of the online inner-value ensemble mean with respect to the
sampled action, averaged over the same policy draws as the heatmap. With action
chunks, the arrow uses the first primitive action's two coordinates while
holding the state, time, and remaining chunk coordinates fixed. Differentiation
is directly through the critic: at `k=1` it is evaluated at the clipped action,
without a clipping or policy-generator Jacobian. It is an action-value gradient,
not a spatial derivative of the map.

Arrow lengths use one linear scale across the three maps of a checkpoint,
preserving relative magnitudes; the scale may change between checkpoints.
The 95th percentile of nonzero gradient norms sets the display scale; larger
arrows remain proportional and are not clipped.
`values.npz` also saves full per-draw `action_gradients` with axes
`[time, free_point, draw, action_coordinate]`, plus `gradients` and `gradient_se`
with axes `[time, y, x, 2]`. Excluded grid points contain NaNs.

The default averages eight policy samples per position
on a 64-by-64 grid, with shared initial noise across times and checkpoints.
For goal-conditioned tasks, the first evaluation episode's goal is held fixed
across the map. Images and numeric samples are saved under every evaluation
step; the study report links to the checkpoint gallery. Other agents and
environments do not produce these maps.

```bash
# These optional overrides use the same unified configuration interface.
--set visualization.pointmaze.resolution=96 \
--set visualization.pointmaze.samples=16 \
--set visualization.pointmaze.batch_size=128
```

Set `visualization.pointmaze.enabled=false` to disable these maps. Their random
seed defaults to `evaluation_seed`; `visualization.pointmaze.seed` overrides it
without changing training or evaluation-rollout randomness.
Arrows default to `visualization.pointmaze.gradient_arrows=true` and
`visualization.pointmaze.gradient_stride=1` (every grid point). Increase the
stride to thin the displayed arrows; gradients are still calculated and saved
at every free point. Set `gradient_arrows=false` to hide the overlay. These
changes apply to newly generated evaluation plots; existing PNGs are unchanged.

### Value-target variants and fixed Bellman diagnostics

Every value-learning agent accepts the same `agent.target_learning` settings.
The default `mode=native` retains its original losses, target networks, optimizer,
and target update schedule. BC has no value learner and ignores this setting.
Actor losses, sampling/ranking procedures, and actor EMA schedules retain the
baseline's recipes. In non-native modes, policy guidance and ranking query the
online critics; FR's frozen reference is used exclusively for regularization.

| `agent.target_learning.mode` | Bootstrap and regularization |
|---|---|
| `native` | Original baseline implementation |
| `online` | Stop-gradient current value prediction, with no lagged critic |
| `self_regularized` | GRAC-style frozen online bootstrap; penalize changes at bootstrap inputs during repeated critic steps on the same batch |
| `functional_regularized` | Stop-gradient online bootstrap; penalize changes at current inputs against a periodically frozen value snapshot |
| `crossq` | No lagged critic; concatenate current and next inputs in one Batch Renormalization forward pass, then stop gradients through next predictions |

```bash
# One selected variant; standard sweep handles both conda backends.
bash scripts/sweep.sh --study ~/doublemdp_outputs/crossq_targets \
  --tasks toy:navigation3d --agents rql fbrac iql \
  --seeds 0 1 --steps 100000 --action-chunk-length 5 \
  --set agent.target_learning.mode=crossq --gpus auto

# Compare the native implementation and all four variants.
bash scripts/sweep.sh --study ~/doublemdp_outputs/target_ablation \
  --tasks toy:navigation3d --agents fbrac --seeds 0 1 \
  --steps 100000 --action-chunk-length 5 \
  --grid 'agent.target_learning.mode=["native","online","self_regularized","functional_regularized","crossq"]' \
  --gpus auto

# Inspect all resolved settings without loading a dataset.
python -m doublemdp config --agent rql --task toy:navigation3d --flat \
  --set agent.target_learning.mode=functional_regularized \
  --set agent.target_learning.kappa=0.75 \
  --set agent.target_learning.reference_period=1000
```

These fields also work with `--agent-set AGENT:agent.target_learning.KEY=VALUE`
and `--grid`; no shell exports or `--allow-new-keys` are needed.

| Setting under `agent.target_learning` | Default | Meaning |
|---|---:|---|
| `kappa` | 0.75 | FR coefficient on squared prediction change; native TD/expectile weighting is retained |
| `reference_period` | 1000 | FR hard refresh interval in value-learning outer updates |
| `self_regularized_steps` | 10 | Maximum critic steps per outer update; at least two execute |
| `self_regularized_alpha` | 0.7 | Stop when the post-step regularized loss falls below this fraction of its initial value |
| `self_regularized_weight` | 1.0 | Next-input anchoring coefficient |
| `normalization_momentum` | 0.99 | CrossQ running-statistics retention |
| `normalization_epsilon` | 0.001 | CrossQ normalization stabilizer |
| `normalization_warmup` | 100000 | Critic updates before BRN correction; uses batch normalization during warmup |

[GRAC, Section 3.1 and Algorithm 1](https://arxiv.org/pdf/2009.08973)
requires repeated steps against the same pre-update predictions: a single step
would give the self-regularizer zero gradient. Actors still follow their original
outer-update schedule. Logs and accounting include actual critic update counts;
equal outer budgets therefore do not imply equal computation.

For [functional regularization, Equation 5](https://openreview.net/forum?id=fEcbkaHqlur),
the prior is used at current inputs, not for the TD bootstrap. The default
κ=0.75 is the paper's selected Atari setting within its reported robust range;
1000 updates is an explicit shared reference-period choice, not a universal
paper optimum. A snapshot of the value system includes its ensemble heads and,
where applicable, multiple value functions. There is no extra ensemble beyond
the baseline's. Non-native modes are experimental adaptations, not source
reproductions; their settings and configuration identities are saved separately.

[CrossQ, Algorithm 1 and Appendix A](https://arxiv.org/pdf/1902.05605)
uses joint current/next normalization. This port adopts its BRN settings,
including correction limits r∈[1/3,3], d∈[-5,5], while retaining baseline critic
widths, ensemble size, actor, optimizer settings, and update schedule. It does
not turn an offline baseline into the full online SAC algorithm. Critic
normalization replaces hidden layer normalization; image encoders remain
trainable. Running statistics and counters are checkpointed; policy queries
use inference statistics without changing them.

IQL/IDQL/IFQL retain the Q→expectile-V→Q learning relationship; their adaptations
operate on both value functions. RQL/Adjointer retain their expanded flow-state
targets, and BDPO retains its outer and inner targets and KL terms. Q-Flow's
distilled inner critic keeps its source architecture because it has no paired
environment Bellman update. Non-native modes may retain compatibility names
such as `target_critic`, but these alias the online value learner; only FR
maintains a separate frozen value reference.

The fixed diagnostic is enabled by default for all agents with a critic:

```text
diagnostics/squared_bellman_error = mean((Qmean(s,a) − R_h − gamma^h mask Qmean(s',a'))^2)
diagnostics/q_mean               = mean(Qmean(s,a))
```

Both terms use the **current online ensemble mean**; `a'` is sampled from the
deployed policy using a fixed independent seed. No target-network prediction,
training regularizer, pessimistic ensemble penalty, or expectile weight enters
this diagnostic. RQL/Adjointer use the action endpoint at flow time 1 and BDPO
uses q0. Terminal-aware chunks use their recorded cumulative return and discount.
This is a sampled squared Bellman residual, as distinguished from true-value
error in [Figure 2(b)](https://openreview.net/forum?id=fEcbkaHqlur); successor/action
sampling noise remains, so it is not an unbiased estimate of the squared
conditional expectation.

The common residual is also distinct from each baseline's training loss. Critics
trained with behavior penalties, KL costs, or pessimistic objectives need not
have zero plain-reward residual at their own optimum.

Set `--set diagnostics.batch_size=256`, `--set diagnostics.seed=1729`, or
`--set diagnostics.interval=10000` to change the probe. A null interval, the
default, follows `eval_interval`; update 1 and the final update are also logged.
Use `--set diagnostics.enabled=false` to disable it. The exact batch, source row
indices, seed, and hash are saved under each run's `diagnostics/bellman_batch.*`
and reused on resume without advancing the training sampler. Metrics appear in
`metrics.jsonl`, CSV exports, and the report's learning-curve plots. All target
settings, optimizer states, FR snapshots, and BRN statistics are saved with the run.

The standalone plot script includes squared Bellman error and fixed-batch Q mean
in `STUDY/plots/diagnostics.png`, alongside training losses. It reads existing
logs, so retraining is unnecessary:

```bash
python scripts/plot_study.py ~/doublemdp_outputs/vis_test --smooth 1
```

`--smooth 1` shows unsmoothed seed means; the default averages over 10 logged
points. Bellman error uses a logarithmic y-axis when all plotted values are positive.

## 6. Resume, stop, reevaluate, and view results

```bash
python -m doublemdp resume ~/doublemdp_outputs/h5_two_seeds --gpus auto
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

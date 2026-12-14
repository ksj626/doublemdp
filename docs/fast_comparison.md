# Fast comparison preset

For new configurable studies, use the [unified CLI guide](usage.md). The commands below retain the earlier fixed fast-comparison preset and existing-study compatibility.
The previous long reproduction runs were stopped on November 3, 2026 KST. Their nine active trainers have paused checkpoints. The stop record is `/home/dmsdmswns/doublemdp_outputs/expansion/user_stop_20261103/verification.json`. This study uses a separate output directory and never resumes those queues.

## Run or resume the recommended study

Use the existing JAX and Torch environments; no installation is required.
The launcher also uses the OSMesa shared libraries already present in `doublemdp-ogbench110/lib`, while keeping training in the JAX/Torch environments. It sets this library path per worker and does not modify the environments or host graphics permissions.

```bash
cd /home/dmsdmswns/doublemdp
bash scripts/run_fast_comparison.sh \
  /home/dmsdmswns/doublemdp_outputs/fast_comparison_h5_2seeds
```

The wrapper prepares the plan if absent, then starts one worker per selected GPU (0–9 by default). Run it inside `tmux` if the terminal may disconnect. The identical command resumes interrupted checkpoints and skips validated completed runs. Failed jobs require inspection and an explicit `--retry-failed`.

A new plan contains **266 runs**: 19 registered methods × 7 tasks × training seeds **0 and 1**, with H=5 on sequential tasks and videos enabled. Existing 13-method plans keep their original 182 runs. The wrapper has **no wall-clock limit** and runs until the configured step budgets finish. Remove `--hours` from older commands. The previous H1/one-seed runtime estimate does not apply to these variants. Repeating the command continues interrupted work.

An explicit stop or interrupt allows two minutes for checkpointing by default (`--grace-seconds`). After that grace period, a worker stuck in evaluation is killed and retains its last durable checkpoint. Final report writing can add up to 30 seconds. Unfinished jobs remain visibly incomplete and resumable. The old `fast_comparison_1seed` plan is preserved; do not use its directory for H5.

## Exact comparison

| Setting | Default |
|---|---|
| Methods | BC, IQL, ReBRAC, DAC, Diffusion-QL, IDQL, QSM offline port, BDPO, IFQL, FQL, FBRAC, FAC, QAM, Q-Flow, RQL, Adjointer, FIN, MVP, Shourcut |
| Training seeds | 0 and 1: two independently trained policies, each evaluated on the same fixed held-out episodes |
| OGBench | Version 1.2.0, state observations, full released fixed training dataset |
| Updates | 100,000 total outer updates per task and method |
| BDPO accounting | 50,000 behavior-pretraining + 50,000 RL updates; RL warmup 1,250 |
| Action chunk length | **5 for every method on sequential tasks; 1 for the one-step bandit** |
| Batch size | 256 chunks; common uniform eligible chunk starts |
| Evaluation | Final checkpoint only, 30 episodes, identical fixed evaluation seeds across methods and training seeds |
| Model selection | No test-score peak selection or candidate-count sweep |
| Checkpoint/log interval | 10,000 / 1,000 updates |
| Videos | First fixed held-out episode for every baseline × task × seed, including OGBench and all toys |

Four task families are prespecified for varied dynamics. A reproducible random draw with seed `20261103` selects one of the five official task IDs within each family, without using any result:

| Dataset/task | Property |
|---|---|
| `pointmaze-medium-navigate-singletask-task1-v0` | Low-dimensional maze navigation |
| `antmaze-large-navigate-singletask-task2-v0` | Legged locomotion and long navigation |
| `cube-double-play-singletask-task2-v0` | Two-object manipulation |
| `scene-play-singletask-task2-v0` | Articulated and object manipulation |
| Toy `complex_maze2d` | Fixed supported-stitching sparse navigation |
| Toy `navigation3d` | Fixed supported-stitching sparse 3D navigation |
| Toy `bandit3d` | Secondary contextual multimodal diagnostic |

All methods receive the same saved dataset and outer-update budget within each task. Equal outer updates do not imply equal FLOPs or primitive transitions; actual actor/critic/value/behavior updates and sampled primitive transitions are saved separately. Budget-dependent learning-rate schedules are shortened to the declared budget.

### Meaning of H=5 in this comparison

`common_flat_smdp_v1` is an explicit new chunk variant for every sequential-task baseline. The existing H1 loss kernels operate on a jointly predicted flattened vector of **5 × action dimension**, which is reshaped into five distinct actions for deployment. The evaluator executes those actions in order before replanning; this is not repeating one action five times.

Training targets use `r_t + gamma*r_(t+1) + ... + gamma^4*r_(t+4)` and bootstrap with `gamma^5` at the chunk's successor. A true terminal retains its reward, zero-pads unused actions, and disables bootstrapping. Chunks never cross recorded episode boundaries. Bootstrapped starts must have a recorded successor chunk, so ReBRAC and every other method share the same eligibility rule; incomplete timeout suffixes are excluded.

The resolved configuration explicitly saves the deployment horizon in `action_chunk_port.horizon` and `metadata.action_chunk_length`. The internal kernel's `h`/`horizon_length` remains 1 because its action vector now represents the entire chunk. Both primitive and macro discounts are saved. This common port does **not** claim to reproduce native RQL/QAM H5 objectives. The one-step bandit retains its original H1 interpretation.

IQL/ReBRAC/IDQL OGBench coefficients come from [FQL Table 6](https://arxiv.org/html/2502.02538v2#A5.T6). Other base parameters come from the repository's pinned source profiles. Pointmaze uses an explicitly recorded transfer from the AntMaze family where no exact profile exists. Source URLs, original parameters, expanded action parameterization, discount conversion, and every override are saved per job.

**This is a shortened controlled comparison of new H5 ports.** Two seeds give a limited repeatability check. Sparse navigation or manipulation may still have low or zero success. These results do not certify paper reproduction or convergence. Keep the new results separate from the historical H1 study.

## View results while running

```bash
cd /home/dmsdmswns/doublemdp
PY=/home/dmsdmswns/miniforge3/envs/doublemdp-jax/bin/python
STUDY=/home/dmsdmswns/doublemdp_outputs/fast_comparison_h5_2seeds
"$PY" scripts/summarize_fast_comparison.py --plan "$STUDY/plan.json"
cat "$STUDY/exports/progress.md"
```

Open `exports/index.html` for per-task baseline score plots (one point per training seed), training-update plots, and an inline video gallery with task/baseline filters. Every planned experiment has a gallery card; pending videos remain labeled unavailable. Each video shows the first fixed held-out episode, not a selected best rollout. Open `exports/results.csv` in the IDE for numeric scores. The launcher refreshes the report about once per minute and after stopping. A missing or partial evaluation never becomes a final score.

Saved artifacts include:

- `plan.json`, `configs/*.json`, and `*.provenance.json`: all tasks, exact hyperparameters, source references, dataset SHA-256 values, and overrides.
- `source/`, `source_snapshot/`, and `runtime/`: a frozen source copy, verified source archive, and interpreter package inventories. Later IDE edits do not change this study's training code.
- `runs/`: training/evaluation logs, effective configurations, checkpoints, sampling/RNG state, update accounting, evaluation records, and per-attempt commands/GPU assignments.
- `exports/results.csv`, `hyperparameters.csv`, `configurations.jsonl`, `learning_curves.csv`, `evaluation_records.jsonl`, and `seed_aggregates.csv`: machine-readable results and exact configuration/provenance exports. Aggregation stays within a task and method; uncompleted seeds remain visible.
- `launcher_status.json`: pending/running/complete/failed/interrupted job states (older studies may also contain historical `time_limited` records).

## Explicit preparation and separate runs

Prepare without starting training, or inspect the prepared plan:

```bash
"$PY" scripts/prepare_fast_comparison.py --study-root "$STUDY" \
  --seeds 0 1 --action-chunk-length 5 --record-video
"$PY" scripts/run_fast_comparison.py --plan "$STUDY/plan.json" --dry-run
```

Run the remaining OGBench jobs or toys separately. Only one launcher may own a study at a time; use these sequentially:

```bash
"$PY" scripts/run_fast_comparison.py --plan "$STUDY/plan.json" \
  --suite ogbench --gpus 0,1,2,3,4,5,6,7
"$PY" scripts/run_fast_comparison.py --plan "$STUDY/plan.json" \
  --suite toy --gpus 0,1,2,3,4,5,6,7
```

For a method subset, add `--methods bc,iql,rebrac`. Each launcher invocation gets its own wall-time allowance; a resumed invocation adds time to the study rather than resetting training. Stop this study with Ctrl+C or:

```bash
"$PY" scripts/run_fast_comparison.py --plan "$STUDY/plan.json" --stop
```

To reproduce the older H1 settings in a separate directory, prepare them explicitly:

```bash
"$PY" scripts/prepare_fast_comparison.py \
  --study-root /home/dmsdmswns/doublemdp_outputs/fast_comparison_h1_new \
  --seeds 0 --action-chunk-length 1
```

To allocate more learning compute, prepare a new directory with `--ogbench-steps 250000 --toy-steps 100000`. Never edit an already prepared scientific configuration in place; use a new study directory. No full study is started by preparation alone.

## Registered custom methods

Newly prepared comparisons also include `adjointer` when using the default
registered-method selection: 19 methods, or 266 jobs for seven tasks and two
seeds. It inherits RQL settings and changes only the SDE bootstrap target;
see [Adjointer](adjointer.md). [FBRAC](fbrac.md), [FAC](fac.md), and [FIN](fin.md) are also registered. FAC additionally runs its reported behavior pretraining and full-data density cache before the AC budget; use the unified sweep to set a separately declared reduced pretraining budget when desired. Existing saved 13-baseline studies retain their
original methods and configurations. Prefer the unified [sweep command](usage.md)
for new experiments.


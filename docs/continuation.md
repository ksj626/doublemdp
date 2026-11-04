# Executable continuation

Work remains in `/home/dmsdmswns/doublemdp` on `expansion/offline-thirteen-baselines`. The existing environments and immutable artifacts are reused. `expansion/exports/coverage.csv` is the full task/method status inventory; `export_summary.json` remains provisional. No queue entry or command below constitutes a completed experiment.

## Download and data preparation

The two large-data downloaders use independent process locks, bounded HTTP ranges and saved parts. Current PIDs, commands and logs are in `/home/dmsdmswns/doublemdp_outputs/expansion/large_download_processes.json`. Actual progress is in each dataset directory's `download_status.json`. Check process liveness rather than trusting an old `running` flag. A second process exits when the dataset lock is held.

If either process stops, resume from the repository root with the same isolated interpreter:

```bash
/home/dmsdmswns/miniforge3/envs/doublemdp-jax/bin/python scripts/legacy/download_100m.py puzzle-4x4 --file-workers 2 --range-workers 4
/home/dmsdmswns/miniforge3/envs/doublemdp-jax/bin/python scripts/legacy/download_100m.py cube-quadruple --file-workers 2 --range-workers 4
```

These publish `datasets/ogbench/puzzle-4x4-100M-shards.json` and `cube-quadruple-100M-shards.json` only after every train/validation file and actual count passes. Before training, the loader freezes deterministic task labels for every shard. Subsequent shard changes cannot invoke a simulator or reward oracle. No incomplete directory may be substituted under a 100M task name.

Download/extract other required datasets with `scripts/legacy/prepare_benchmark_data.py`; the exact inventory URL and observation/controller requirements are in `configs/coverage_inventory.json`. Robomimic image extraction must preserve the official train/validation filters, camera geometry and done/reward mode. Real-robot or absolute-action commands require sourced finite physical bounds. CARLA requires its matching 0.9.8 server/API/assets; newer clients alone do not satisfy that dependency.

## Native anchors and worker execution

The user explicitly authorized all eight physical GPUs on November 2, 2026. GPU 0 completed the original BDPO continuation and now serves the gated BDPO/ReBRAC queues. The expansion queue and its recorded workers are under `/home/dmsdmswns/doublemdp_outputs/expansion/anchor_execution`; inspect their live PIDs before launching anything. Set `ALLOCATED_GPU_ID` below to a free authorized ID. CPU runs use `--gpu cpu`. The launcher chooses the tested Torch interpreter for Diffusion-QL and JAX for the remaining methods.

The main supervisor is already active on GPUs 1–7, using frozen training checkout
`/home/dmsdmswns/doublemdp_frozen/anchors-b9d77cb`. Its exact restart command,
controller revision, worker PIDs and resource admission policy are saved in
`expansion/anchor_execution/supervisor/{launch,supervisor}.json`. Its controller
may use a newer checkout; `--worker-root` keeps trainer imports at the original
frozen revision. SIGHUP detaches the controller while retaining running workers;
a replacement validates and adopts those exact queue/GPU PIDs. The status table
shows current logged optimizer progress separately from the last durable
checkpoint; a partial log line never establishes a resume checkpoint.

The original 100-seed plan is in `anchor_execution/full_jobs.json`. Ten unstarted
ReBRAC jobs were migrated to `rebrac_compiled_execution/queue.sqlite` and frozen
`/home/dmsdmswns/doublemdp_frozen/rebrac-compiled`; migration history preserves
their exact configurations and previous queue rows. Do not put them back into
the older worker checkout, which used eager actor inference. GPU source parity
and the new bounded integration gate precede their full execution.

```bash
cd /home/dmsdmswns/doublemdp
conda activate doublemdp-jax
python scripts/legacy/reproduce.py --method iql --task d4rl:halfcheetah-medium-v2 \
  --dataset /home/dmsdmswns/doublemdp_outputs/datasets/d4rl/halfcheetah_medium-v2.hdf5 \
  --profile native_reproduction --seed 0 --gpu ALLOCATED_GPU_ID \
  --output /home/dmsdmswns/doublemdp_outputs/expansion/native_anchors/iql-halfcheetah-seed0
```

Run the complete source seed list and source checkpoint-selection rule, not only seed 0. `resolve_config` records the authoritative native settings and expected hash before overrides; reduced budgets or changed scientific hyperparameters cannot pass native certification. Inspect source conflicts in the method ledgers, including the separate IDQL paper schedule, RQL 1M/2M budgets, Q-Flow variants and unresolved QAM historical benchmark version.

To enqueue an exact resolved job, add `--queue /absolute/path/expansion.sqlite` to the launcher command. Start a bounded worker explicitly:

```bash
python -m doublemdp.sweep work --queue /absolute/path/expansion.sqlite --gpu ALLOCATED_GPU_ID
python -m doublemdp.sweep status --queue /absolute/path/expansion.sqlite
```

Complete and inspect native anchors before widening the matrix. The declared controlled development search and independent locked final seeds remain unexecuted; do not relabel pilots as that search. Failed configurations remain recorded and require diagnosis. Queue leases, output identity checks and process liveness prevent duplicate workers/runs.

## Resume exact state

For a shared-harness run, preserve its configuration and use:

```bash
python scripts/legacy/reproduce.py --resume --output /absolute/path/existing-run
```

The launcher retains the recorded interpreter/allocation unless an explicit allocated device is supplied. A scientific run rejects changed active source. Restore its `source_start.tar.gz` into a new empty checkout directory, verify against `code_identity.start.json`, and run the original source with the same environment and output directory. Do not overwrite the current checkout or original snapshot. Archives contain the package, scripts, configs, tests and environment recipes; external source locks and dataset identities are separate. Historical runs without an original archive retain that limitation.

Model, targets/EMA, optimizers, schedules, all training RNGs, sampler/shard position and selection state restore together. Evaluation journals recover interrupted final-budget evaluations without repeating already committed episodes. Completed evaluations reference immutable configuration revisions, so extending an integration budget does not change earlier video identities. Online-trained checkpoints cannot enter the offline harness.

The prior RQL queue has 160 complete and 40 large-data-blocked jobs. After verified downloads, use a free authorized GPU to continue its existing queue rather than enqueueing duplicates:

```bash
python scripts/legacy/continue_reproduction.py \
  --queue /home/dmsdmswns/doublemdp_outputs/rql_sweep.sqlite \
  --gpus ALLOCATED_GPU_IDS \
  --output /home/dmsdmswns/doublemdp_outputs/rql_supervisor
```

Without `--gate-jobs`, the supervisor requires the prior RQL representatives. For another queue, supply its exact completed gate IDs with `--gate-jobs`; the expansion timing gates authorize full anchor execution only. Credible full-budget anchors remain the separate scientific gate for the wider matrix. Readiness checks validate bytes before releasing data-blocked jobs. The legacy large-data loader maps those unchanged blocked configurations onto the frozen numeric cyclic source; there are no existing 100M optimizer checkpoints to reinterpret.

The original BDPO HalfCheetah run completed 2M behavior and 2M RL updates on GPU 0. Its frozen checkout is `/home/dmsdmswns/doublemdp_frozen/bdpo-resume-e7f2004`; `resume_evidence_20261102/launch.json` preserves the successful continuation from 1.2M RL. The command below is the recovery command for that identity, not a request to restart the now-complete run:

```bash
CUDA_VISIBLE_DEVICES=ALLOCATED_GPU_ID XLA_PYTHON_CLIENT_PREALLOCATE=false \
  /home/dmsdmswns/miniforge3/envs/doublemdp-jax/bin/python -m doublemdp.agents.bdpo_experiment \
  --task halfcheetah-medium-v2 --seed 0 --resume \
  --data-path /home/dmsdmswns/doublemdp_outputs/datasets/d4rl/halfcheetah_medium-v2.hdf5 \
  --out /home/dmsdmswns/doublemdp_outputs/runs/bdpo-original-halfcheetah-medium-v2-official-code-seed0
```

Do not change its config/profile or replace its saved sampler. Its native ten-episode evaluation and separate fixed-episode video are complete, verified by `expansion/bdpo_source_execution/postprocess_verified.json`. `INTERRUPTION.json` records the earlier stop and does not override the completed run status.

The guarded postprocessor is frozen at
`/home/dmsdmswns/doublemdp_frozen/bdpo-postprocess-poll-safe`. Its `--wait` option
tolerates transient metadata writes and checks full counters and learner exit
before evaluating. It preserves training files, writes native ten-episode
quantitative evaluation, and separately records the first fixed v2 video.
`expansion/bdpo_source_execution` contains its persistent completion chain and
the separate five-seed source-loop queue. The latter uses frozen
`/home/dmsdmswns/doublemdp_frozen/bdpo-source-loop`, exact source XLA flags, a GPU
gate, then 2,000,001 BC + 2,000,001 RL updates per seed. The reported checkpoint
precedes the last RL update; the discarded diagnostic scan batches are retained.
The old seed 0 cannot substitute for this distinct source-loop seed 0.

Before restarting either secondary chain, inspect its saved PID, lock, stage
manifest and exact commands. Full jobs remain held until their measured GPU
gates pass; failures require diagnosis. Both gates passed and the first full
BDPO and ReBRAC seeds are now running on GPU 0. ReBRAC admission shares spare
capacity under the recorded limits; elapsed times include contention. The BDPO
verifier's rejected CLI-added `dataset_dir` default and its explicit correction
remain preserved; no training or evaluation was repeated for that correction.

## Regenerate evidence

The CPU-only watcher in `expansion/reporting_watch` owns the canonical exports.
It watches completed queue runs and verified original-run postprocessing, stages
and validates all tables, then atomically switches a pointer to a new immutable
generation. Earlier full copies remain available. Canonical CSV filenames are
stable symlinks; do not overwrite them directly. Inspect `launch.json`,
`state.json`, `heartbeat.json` and the process lock before restarting its exact
saved command. Failures stop for review instead of silently retrying.

For an independent manual export, use a separate review directory:

```bash
python scripts/legacy/export_experiments.py \
  --out /home/dmsdmswns/doublemdp_outputs/expansion/manual_exports_review
python -m doublemdp.visualization.comparisons --runs \
  /home/dmsdmswns/doublemdp_outputs/expansion/pilots \
  /home/dmsdmswns/doublemdp_outputs/expansion/shared_harness_simple_native1000 \
  /home/dmsdmswns/doublemdp_outputs/expansion/shared_harness_flow_native1000 \
  /home/dmsdmswns/doublemdp_outputs/expansion/shared_harness_simple_smoke20 \
  /home/dmsdmswns/doublemdp_outputs/expansion/shared_harness_smoke_v2 \
  /home/dmsdmswns/doublemdp_outputs/expansion/image_integrations \
  /home/dmsdmswns/doublemdp_outputs/expansion/anchors_flow/runs \
  /home/dmsdmswns/doublemdp_outputs/expansion/native_anchors/halfcheetah_medium_v2 \
  /home/dmsdmswns/doublemdp_outputs/expansion/gpu_calibration_cache_v2 \
  /home/dmsdmswns/doublemdp_outputs/expansion/anchors_flow/gpu_pilots \
  --output /home/dmsdmswns/doublemdp_outputs/expansion/gallery --movies
```

Use the explicit intended roots. Earlier smoke configurations remain preserved and will trigger the scientific-config grouping guard if pooled with changed hyperparameters. The gallery links all-method and family comparisons, synchronized real-rollout videos, source/selection metadata, sampler atlases and the five CSV exports. Historical video-only recordings stay separate from their original multi-episode quantitative evaluation.

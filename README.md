# doublemdp

Strictly offline RL with **13 implemented methods**: BC, IQL, ReBRAC, DAC, Diffusion-QL, IDQL, QSM (the explicit offline port), BDPO, IFQL, FQL, QAM, Q-Flow and RQL. One numeric-data trainer preserves method-specific JAX/PyTorch kernels, complete checkpoints, native source protocols and separately named controlled/image/goal ports.

The expansion includes state/image benchmark pipelines, 2D/3D sequential navigation, a secondary 3D bandit, fixed support controls, comparative figures and genuine learned-policy videos. **Full benchmark reproduction is unfinished.** Completed integrations, historical results, missing prerequisites and score limitations are in [RESULTS.md](RESULTS.md) and the [acceptance audit](docs/expansion_acceptance.md).

Open the local [comparison gallery](/home/dmsdmswns/doublemdp_outputs/expansion/gallery/index.html), [provisional hyperparameters](/home/dmsdmswns/doublemdp_outputs/expansion/exports/task_hyperparameters.csv), or [coverage table](/home/dmsdmswns/doublemdp_outputs/expansion/exports/coverage.csv). Output files remain outside the repository in `/home/dmsdmswns/doublemdp_outputs`.

## Setup and canonical commands

```bash
cd /home/dmsdmswns/doublemdp
bash scripts/setup.sh jax
bash scripts/setup.sh torch
bash scripts/setup_legacy.sh
bash scripts/setup_benchmark_runtimes.sh robomimic
bash scripts/setup_benchmark_runtimes.sh ogbench110
conda activate doublemdp-jax
bash scripts/test_all.sh
python scripts/inventory_benchmarks.py
python scripts/export_experiments.py --out /absolute/path/exports-review
```

Setup uses isolated project environments and pinned sources; it does not change host drivers or global Python. `scripts/setup_benchmark_runtimes.sh legacy-optional` installs the available optional legacy suites. Read [benchmark setup and data extraction](docs/benchmark_inventory.md) for exact assets, formats and runtime limits. The existing environments can be used directly through `~/miniforge3/envs/doublemdp-jax/bin/python` and `doublemdp-torch/bin/python`.

The running reporting watcher publishes the canonical CSVs after completed runs and preserves earlier snapshots. Use a separate output directory for manual exports; see [continuation instructions](docs/continuation.md).

A full native IQL anchor, using a free GPU from the authorized allocation:

```bash
python scripts/reproduce.py --method iql --task d4rl:halfcheetah-medium-v2 \
  --dataset /absolute/path/halfcheetah_medium-v2.hdf5 \
  --profile native_reproduction --seed 0 --gpu ALLOCATED_GPU_ID \
  --output /absolute/path/runs/iql-halfcheetah-native-seed0
python scripts/reproduce.py --resume \
  --output /absolute/path/runs/iql-halfcheetah-native-seed0
```

Use `--gpu cpu` for CPU execution. `--queue /absolute/path/queue.sqlite` records the resolved job for a worker instead of running immediately. Resume retains the recorded interpreter/allocation and all optimizer, target, sampler and RNG state. Scientific runs require their original source snapshot; see [continuation instructions](docs/continuation.md). Reduced budgets are integration or port evidence and cannot certify native reproduction.

## Read the evidence

- [Source and license ledger](PROVENANCE.md), [simple/diffusion details](docs/sources_simple_diffusion.md), [flow details](docs/sources_flow.md), [RQL](docs/rql_audit.md), [BDPO](docs/bdpo_audit.md).
- [Sampling, evaluation and comparison protocols](docs/expansion_protocol.md), [image ports](docs/image_ports.md), [inner-generation diagnostics](docs/inner_diagnostics.md).
- [Complete source-derived inventory](configs/coverage_inventory.json), [method defaults and task overrides](configs/methods), [exact reference lock](configs/reference_lock.json).

Historical removals are recorded in [docs/history.md](docs/history.md); raw prior artifacts remain preserved outside the active registry. No online training collector is part of an active method.

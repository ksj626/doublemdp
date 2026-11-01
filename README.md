# doublemdp

Strictly offline reinforcement learning for simple, diffusion and flow policies. The expansion targets BC, IQL, ReBRAC, DAC, Diffusion-QL, IDQL, QSM (the explicitly offline port), BDPO, IFQL, FQL, QAM, Q-Flow and RQL. Implementation and execution progress are tracked separately; a registered target is not a completed reproduction.

The existing native RQL/BDPO kernels, fidelity tests, immutable data and complete checkpoints are retained. Benchmark inventories, additional kernels, image ports and sequential diagnostics are being added on `expansion/offline-thirteen-baselines`.

## Environments and existing commands

```bash
cd /home/dmsdmswns/doublemdp
bash scripts/setup.sh jax
bash scripts/setup.sh torch
bash scripts/setup_legacy.sh
conda activate doublemdp-jax
python -m doublemdp.train --config configs/rql_maze.json
python -m doublemdp.train --config configs/rql_maze.json --resume
python scripts/summarize.py
python scripts/report_results.py
```

Setup reuses the existing project environments. No host drivers or global Python are changed. Choose allocated GPU IDs explicitly; the machine currently also runs unrelated users' jobs. CPU checks use `JAX_PLATFORMS=cpu`.

Read [RESULTS.md](RESULTS.md), [PROVENANCE.md](PROVENANCE.md), and the method/benchmark ledgers under `docs/`. Generated data, checkpoints, figures and videos stay in `/home/dmsdmswns/doublemdp_outputs`. Historical removals are recorded in [docs/history.md](docs/history.md); costly raw artifacts are preserved outside the active registry.

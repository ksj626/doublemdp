# Provenance and scope

The maintained implementation contains selected native kernels plus a small shared harness. Full upstream repositories are isolated under ignored `third_party/`; generated data, logs and media are under `/home/dmsdmswns/doublemdp_outputs`. All reference checkouts are detached at the commits below. `scripts/fetch_references.sh` verifies those commits and refuses to overwrite local reference edits.

| Reference | Paper / version | Frozen source | Maintained component | Configuration and deviations |
|---|---|---|---|---|
| RQL | [2606.17551v1](https://arxiv.org/abs/2606.17551v1) | [229c956](https://github.com/aoberai/rql/tree/229c956efb4494c2b9bb0bbddbd67b761c93f1cc) | `agents/rql.py`, `rql_flax.py`, `rql_networks.py` | `agents/rql.py`, `hyperparameters.sh`, Appendix C. Separate 1M `official_code` and 2M `paper_budget`; old-parameter EMA ordering and BC-interpolation actor retained. [Detailed audit](docs/rql_audit.md). |
| BDPO | [2502.04778v2](https://arxiv.org/abs/2502.04778v2) | [bae22f4](https://github.com/typoverflow/flow-rl/tree/bae22f4cad3f9ce0a220aceb877b0e979de89808) | `agents/bdpo.py`, `bdpo_diffusion.py`, `bdpo_nn.py` | Current author-linked modular code, including D4RL script overrides. Current code is later than the paper; history inspected. Behavior continues training. Toy eta .05/.06 and budgets have separate profiles. [Detailed audit](docs/bdpo_audit.md). |
| OGBench | Reward-based single-task benchmark | [v1.2.0 / 572788d](https://github.com/seohongpark/ogbench/tree/572788d97c2a6225b8edb7c420e304c04d1b3459) | `envs.py`, `data.py` | `ogbench.make_env_and_datasets`; Gymnasium .29.1. Reward/success use the current state before action. Masks and trajectory terminals remain separate. Actual installed MuJoCo version is in tested environments/runtime reports. |

Copied MIT notices are retained in [RQL license](docs/rql_LICENSE.md), [BDPO license](docs/bdpo_LICENSE.txt). The method audits map individual files and symbols, coefficients, optimizer order, sampler endpoints, normalization, and every extracted compatibility change.

## Shared infrastructure decisions

- Offline datasets are immutable, checksummed arrays. RQL uses the original trajectory-uniform/random-start sampler; BDPO original-task checks retain the source scan-and-reshuffle sampler. Shared new-task BDPO diagnostics use explicit transition-uniform sampling.
- A terminal-bandit adapter duplicates the single terminal row for RQL h=1, retains its one reward, and disables bootstrap. A separately named `transition_h1` adapter is required for the post-action-reward maze: it samples all saved transitions within uniformly selected episodes and provides their actual saved successor. This preserves terminal success rewards and timeout bootstrap. It changes the toy data interface, not the RQL loss. Early maze runs without this adapter are preserved with `SCIENTIFIC_LIMITATIONS.json` and excluded from credit-assignment claims.
- Maintained-runner checkpoints include all parameters, targets, optimizer state, RNGs, dataset/sampler identity, phase, counters, and shard position. Offline checkpoints are saved even though upstream RQL's saving gate excludes its offline phase. The unnecessary 100M-capacity mutable replay allocation is removed.
- Evaluation uses fixed independent seeds and never supplies training transitions. This differs from upstream shared global NumPy evaluation RNG and is disclosed. RQL retains the source per-environment-step chunk redraw/queue convention. Selection is the final checkpoint, never the best seed/test checkpoint.
- The large-data adapter verifies 100 distinct shard contents, byte hashes, actual processed transition counts and validation partners. Its sorted cyclic replacement before every 1000th update is source-faithful. Missing 100M data never falls back to 1M.
- Toy architectures, inner-step counts, reward scales, and budgets are diagnostic choices recorded in each configuration. These are not matched-compute or fidelity comparisons. BDPO OGBench is a new port. All active methods use fixed offline data.
- The maze's bounded geometric potential supplies extra goal information. Saved dense rewards are `r + gamma*Phi(next)-Phi(current)`, with zero potential at genuine success terminals; logging timeouts bootstrap and keep their potential. The discount must match the dataset's shaping discount.
- Native action latents are not physical positions. Traces retain actual times and unbounded latent ranges; only final decoded actions execute. RQL heads are expectile objectives; BDPO heads include regularization/pessimism. Unregularized continuation probes are separate and do not assert monotonic improvement. Conditional Monte Carlo errors are distinct from uncertainty across training seeds.

## Runtime evidence

Fresh `doublemdp-jax`, `doublemdp-torch`, and isolated legacy environments were created without changing host drivers or global installations. Actual GPU matrix multiplication, gradients, optimizer updates and synchronization were recorded independently for JAX and PyTorch. JAX preallocation is disabled. The inherited unavailable NVIDIA package index was bypassed only for project installs. Tested CUDA 12.4 wheels are pinned independently of the system toolkit and driver banner.

See `RESULTS.md` for measured completions, failed trials, exact artifact paths and outstanding runs. The existence of code, a passing smoke test or a launched job does not establish paper-score reproduction.

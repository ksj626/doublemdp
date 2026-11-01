# Sources, protocols and artifact identity

The maintained package combines pinned native kernels with small numeric-data adapters. Full reference checkouts stay under ignored `third_party/`; ordinary training does not import those checkouts. [reference_lock.json](configs/reference_lock.json) records full commits. `scripts/fetch_references.sh` verifies them and refuses to overwrite edited reference sources.

| Maintained methods | Primary source and exact revision | Detailed audit |
|---|---|---|
| Gaussian BC, IQL | [IQL](https://github.com/ikostrikov/implicit_q_learning/tree/09d700248117881a75cb21f0adb95c6c8a694cb2) | [Simple/diffusion ledger](docs/sources_simple_diffusion.md); BC is an explicit likelihood reference |
| ReBRAC | [ReBRAC](https://github.com/tinkoff-ai/ReBRAC/tree/694385b72fcef2ae318e3f0ff41ca36122355343) | Deterministic actor, source delayed updates and next-action regularization |
| DAC | [Diffusion Actor-Critic](https://github.com/Fang-Lin93/DAC/tree/e254357144e3a6a28554861f06fe3c69d16977c6) | Source noise-regression guidance, fixed/dual profiles, GPL-3.0 notice |
| Diffusion-QL | [Author PyTorch code](https://github.com/Zhendong-Wang/Diffusion-Policies-for-Offline-RL/tree/d871f5c6b4a3a3a19a10c662a54f32d5819dfcdb) | Source softmax-over-50 deployment, schedule and checkpoint selection |
| IDQL | [Corrected author source](https://github.com/philippe-eecs/IDQL/tree/7582571ce686c77b4ee0f592dd639ab8151295fa) | Independently written implementation; no unlicensed source files bundled |
| FQL, IFQL | [FQL](https://github.com/seohongpark/fql/tree/e8cd16eb490332924dfa2492097219f181765933) | [Flow ledger](docs/sources_flow.md); FQL deploys the one-step student |
| QAM, offline QSM | [QAM](https://github.com/ColinQiyangLi/qam/tree/2726d767c9a0a7a46d49693f0391f73dc2cf58ac) | Contains actual QSM fix `73135abd90e1b76944d68294314f2704c40725f0`; original online QSM is provenance only |
| Q-Flow | [Q-Flow](https://github.com/jaehyeokdoo2/qflow/tree/8b4517827a66400db41b938ac3f7316e30ec4011) | Standard and advanced protocols remain distinct |
| RQL | [RQL](https://github.com/aoberai/rql/tree/229c956efb4494c2b9bb0bbddbd67b761c93f1cc) | [RQL audit](docs/rql_audit.md), separate 1M code and 2M paper budgets |
| BDPO | [Project-linked FlowRL](https://github.com/typoverflow/flow-rl/tree/bae22f4cad3f9ce0a220aceb877b0e979de89808) | [BDPO audit](docs/bdpo_audit.md), behavior pretraining, Q0/Vt, native EMA and path objective |

Extracted license notices remain beside their kernels or in `docs/`. ReBRAC and Diffusion-QL use Apache-2.0, DAC uses GPL-3.0, and the other copied native kernels retain their MIT notices. Upstream IDQL has no declared license at the pin, so its architecture/equations were implemented independently and compared with the ignored reference. The method ledgers identify paper versions, source files, parameter keys, published score provenance and discrepancies. A benchmark author's port is labeled separately from a method author's native implementation.

## Benchmark revisions and semantics

[The benchmark ledger](docs/benchmark_inventory.md) records every source registration, dataset link, alias and runtime check. The inventory derives from OGBench `572788d97c2a6225b8edb7c420e304c04d1b3459` (1.2.0), D4RL `89141a689b0353b0dac3da5cba60da4b1b16254d`, and Robomimic `d309eaecc18acf4152a830a895a6984b8ac71b05`. The isolated historical OGBench 1.1.0 runtime uses actual commit `22ec8574276b962db5b5447c647508c522ba7ec9`; `3c817a55433862a28fe3cd2e8c4c7ed3baa09e7f` is its annotated tag object.

OGBench 1.2 single-task evaluation uses current-state reward/success; 1.1 uses successor timing. Actual goal-crossing and dataset API regressions verify the difference. Native FQL/IFQL and standard Q-Flow use the isolated 1.1 runtime. QAM/QSM/advanced Q-Flow did not pin their historical OGBench version; their source settings are preserved, but exact historical reproduction remains unresolved. Explicit current-runtime ports do not erase that gap.

D4RL datasets retain legacy version IDs, timeout semantics, official score constants and an explicit preprocessing profile. Modern Minari data are not substituted. The Flow/SUMO backend is a labeled compatibility integration, with schematic frames derived from actual live lane/vehicle state. CARLA 0.9.8 server/API/assets remain unavailable. Current core Robomimic links use robosuite 1.5 assets; they are not the original CoRL 2021 release. Real-robot recordings permit offline learning, while live rollout success requires hardware.

## Frozen data, evaluation and exact recovery

Training receives numeric batches from immutable, checksummed sources. Simulator-dependent labels for every training/validation shard are frozen before the first optimizer update. Later swaps load numeric caches only; missing or changed caches fail. Native large-data sampling keeps cyclic shard replacement; controlled sampling is a separate global transition distribution. Download manifests require all 100 distinct training shards, all validation partners, byte identities and actual processed counts. Incomplete directories never become a 100M dataset.

Training-only normalization, source scan/split rules, action bounds and inverse transforms are saved in dataset identity. Pixel policies receive declared cameras and legitimate proprioception; simulator/object state is excluded. Goal-conditioned and oracle-goal tasks are separately identified extensions. ReBRAC's next-action eligibility is shared by all methods in controlled comparisons. Native sequence samplers preserve source boundaries and chunk rules.

Checkpoints contain parameters, optimizers, targets/EMA, schedules, all training RNGs, sampler position, update counters and source/config/data identities. New runs archive the exact active source tree and immutable resolved configurations. Scientific resume refuses changed source; historical runs without archives retain that limitation explicitly. Evaluation uses independent RNGs and never enters training data, normalization or selection-model fitting. A durable evaluation journal recovers interrupted final-budget evaluation without duplicating completed episodes.

Native checkpoint rules include DAC's last-five mean, IDQL's separately reported candidate sweeps and Diffusion-QL's source BC-loss convention. Source-expression and corrected paper-intent variants are not pooled. Native budgets and algorithm settings are preserved before overrides; changing them blocks native-reproduction certification. Controlled/new-port final evaluation, development search and pilot evidence remain separate.

Videos identify the actual loaded checkpoint, immutable configuration, data, simulator, fixed rollout seed, selection rule, raw/normalized/executed actions and encoding. The first fixed held-out episode and first failure are retained. Cross-seed selection uses the median among available seeds and is provisional until the required seed set is complete. Comparison grouping checks scientific hyperparameters, reward convention, evaluation precision and seeds before pooling.

## Runtime and evidence limits

The existing isolated JAX, PyTorch, legacy D4RL, Robomimic and OGBench 1.1 environments are reused. Tested package exports are in `environments/`. Prior actual GPU matmul/gradient/optimizer/synchronization evidence is preserved in the runtime reports. Expansion training pilots and image integrations ran on CPU; no new full-matrix GPU throughput is inferred. No host driver or global Python was changed.

[RESULTS.md](RESULTS.md) separates historical completed experiments, new pilots, pending full budgets and genuine external blockers. [Expansion protocols](docs/expansion_protocol.md) describe accounting and toy controls; [inner diagnostics](docs/inner_diagnostics.md) keep native objectives separate from unregularized Monte Carlo continuations. A zero finite-horizon return with zero sample SE is not proof of zero true value, and conditional success near the goal is not initial-state planning success.

# Simple and diffusion baseline audit

These are six additional **strictly offline** identities. Their optimizers accept saved numeric batches. Evaluation has an independent RNG and supplies no data to training. Native state profiles and new trainable-CNN image ports are distinct. Passing parity or a 1,000-update integration does not reproduce a published score.

| Method | Reference / pinned commit | Maintained entry | Actor and deployment | License |
|---|---|---|---|---|
| BC | [IQL actor](https://github.com/ikostrikov/implicit_q_learning/tree/09d700248117881a75cb21f0adb95c6c8a694cb2) | `simple.bc:BCAgent` | Explicit Gaussian likelihood BC, tanh mean, learned global diagonal standard deviation; clipped mean at evaluation | MIT |
| IQL | [author source](https://github.com/ikostrikov/implicit_q_learning/tree/09d700248117881a75cb21f0adb95c6c8a694cb2), [paper v1](https://arxiv.org/abs/2110.06169v1) | `simple.iql:IQLAgent` | Gaussian advantage-weighted likelihood; clipped mean at temperature zero | MIT |
| ReBRAC | [author source](https://github.com/tinkoff-ai/ReBRAC/tree/694385b72fcef2ae318e3f0ff41ca36122355343), [paper v2](https://arxiv.org/abs/2305.09836v2) | `simple.rebrac:ReBRACAgent` | Deterministic TD3+BC actor; one deterministic action | Apache-2.0 |
| DAC | [author source](https://github.com/Fang-Lin93/DAC/tree/e254357144e3a6a28554861f06fe3c69d16977c6), [paper v3](https://arxiv.org/abs/2405.20555v3) | `diffusion.dac:DACAgent` | Noise-regression actor with soft Q-gradient guidance; greedy mean-ensemble Q over 10 actor candidates | GPL-3.0 |
| Diffusion-QL | [author source](https://github.com/Zhendong-Wang/Diffusion-Policies-for-Offline-RL/tree/d871f5c6b4a3a3a19a10c662a54f32d5819dfcdb), [paper v3](https://arxiv.org/abs/2208.06193v3) | `diffusion.diffusion_ql:DiffusionQLAgent` | Native PyTorch diffusion BC plus full-sampler Q guidance; stochastic softmax-min-Q selection over 50 candidates | Apache-2.0 |
| IDQL | [author source](https://github.com/philippe-eecs/IDQL/tree/7582571ce686c77b4ee0f592dd639ab8151295fa), [paper v2](https://arxiv.org/abs/2304.10573v2) | `diffusion.idql:IDQLAgent` | Independently implemented diffusion behavior + expectile critic; greedy target-min-Q selection over N candidates | Upstream declares no license; no unlicensed source file bundled |

Sources are detached under ignored `third_party/`. Full copies of declared notices are beside extracted modules. DAC's GPL notice is retained explicitly; it is not represented as MIT. IDQL's maintained equations and architecture were written independently and tested by loading the ignored reference files. Source scope names are retained only to enable parameter-by-parameter comparison. PDF copies and text conversions are under `/home/dmsdmswns/doublemdp_outputs/expansion/papers`; their SHA256 identities are in `configs/sources_simple_diffusion.json`.

## Native semantics and extraction boundaries

IQL retains the author Gaussian with **unsquashed density** and tanh mean, clipped global log standard deviation [-5,2], action-dimension-summed log probability, exponentiated `(Qmin−V)*temperature` clipped at100, and expectile weighting with `diff>0`. Each update fits V using target Q, then actor using **new V and old target Q**, then Q using new V, then EMA of new Q. Only the actor learning rate decays. MuJoCo uses expectile .7 / inverse-temperature3; AntMaze .9 /10; Kitchen and Adroit .7 /.5 with actor dropout .1. BC uses precisely the same Gaussian family with unit likelihood weights and its own optimizer; it is not diffusion BC.

ReBRAC remains deterministic, including PyTorch-style initialization, three-layer actor/critics, critic LayerNorm, sum-over-action-dimensions behavior penalties, clipped target policy noise, critic penalty on **recorded next action**, and source Q normalization without an invented epsilon. The actor updates at index0 of each source epoch and every2 updates thereafter. Source EMA uses the **pre-update actor** and newly updated critic, only on actor steps. The source HalfCheetah-medium config uses actor coefficient .001 and critic coefficient .01, not generic class defaults1/1. Invalid next actions on bootstrapped transitions raise rather than silently fabricate support. The original raw loader drops timeout transitions and final raw row, uses raw i+1 observations/actions, and masks actual terminals. Recorded terminal next actions are irrelevant after multiplication by zero.

DAC is the Fang et al. Diffusion Actor-Critic, not DACER or D2AC. Its actor loss is `eta*mean((epsilon_pred−epsilon)^2) + mean(sqrt(1−alpha_bar)*grad_a Qmean/Qnorm*epsilon_pred)`. Q gradients are evaluated at **forward-noised data actions**, with stop-gradients inherited from closure boundaries; they are not backpropagated through a complete sampler in the canonical soft variant. Critic update and target EMA occur before actor update. The dual uses the old actor's post-update-in-code evaluation expression, clipped dual increment, and eta bounds; source behavior is retained. Actor EMA starts strictly after1000 and every5 steps. Candidate aggregation occurs before ensemble aggregation. The fixed-eta AntMaze and dual-eta locomotion variants are separately resolved. Native DDPM and DDIM are retained; optional `ddpm_qg`/`act_with_q_guid` paths with cached-bound-state/signature hazards are rejected, not mislabeled canonical. Scalar training counters restore as Python integers so JAX static EMA flags remain hashable.

Diffusion-QL retains original Mish networks, variance-preserving5-step schedule, posterior variance sampler, clean-action clipping, random choice of which Q head supplies actor numerator, opposite-head absolute-Q denominator with stop-gradient, both critic MSEs summed, norm clipping, actor EMA gate, and source softmax candidate selection. Actor and critic both update each iteration. Max-Q backup takes the maximum within each head before the minimum across heads. Native PyTorch Adam/EMA/gradients are preserved. Training NumPy/Torch CPU/CUDA RNGs are private and fully checkpointed; seeded evaluation temporarily uses independent RNGs and restores training state. The numeric-batch interface advances optional cosine schedules every50,000 updates, matching a source `train()` call, **not** every optimizer update or epoch.

IDQL revision7582571 is titled “Bug Fixes and Simplification.” The package exports `ddpm_iql_simple`, although its README links the older `ddpm_iql` file. The corrected identity uses Swish LN-ResNet with3 residual blocks, learnable128-dimensional Fourier features, dropout .1, AdamW (including its default1e-4 weight decay), target score EMA .001, target critic EMA .005, diffusion-loss **sum over action dimensions**, actor→V→Q update order, and source beta-variance sampler with clipping at every step. Deployment uses target behavior and greedy target-min-Q, not the older weighted `sample_implicit_policy` routine. The independently implemented maintained kernels match initial parameters, losses, AdamW/Adam states and target updates, sampled actions, and resumed next updates against the corrected author source.

The IQL compatibility changes are only `tree_multimap→tree_util.tree_map`, modern Flax parameter extraction, and removal of an obsolete nonexistent static-argument name. Unused loggers, environments and weights-only save utilities are excluded from extracted kernels. Ordinary runs never import an upstream checkout.

## Protocol ledger and unresolved source differences

`configs/sources_simple_diffusion.json` contains127 task profiles with resolved algorithm settings and parameter-level source file/key/commit provenance:26 original IQL task settings,36 ReBRAC D4RL YAMLs,20 Diffusion-QL author task dictionaries,15 DAC author commands, and15 IDQL current-code plus15 separate paper-budget profiles. Missing reference scores remain null with a reason. BC is an explicit controlled reference and has no invented BC-paper score. New OGBench/Robomimic/image tasks are ports until separately executed under declared settings.

The machine-readable ledger preserves these conflicts:

- IDQL paper AppendixD/E specifies3M actor updates /1.5M critic updates, actor batch1024 / critic256, N128 locomotion / N32 AntMaze. The corrected current launcher instead performs3,000,001 joint updates with batch512 and evaluation N16/64/256, with AntMaze-v2 tasks versus paper-v0. These are separate profiles; the paper's separate-batch scheduler is pending integration. The paper table's Adam label also differs from current AdamW. The source95/5 shuffled dataset split needs an explicit split seed for reproducibility.
- Diffusion-QL's paper describes choosing second/third lowest BC-loss checkpoints with early stopping. Current source uses `np.argsort(bc_loss)==top_k`, which selects the *position* of an index within the sorted permutation, rather than `np.argsort(bc_loss)[top_k]`. Source-expression, intended-paper-rank and controlled-final-checkpoint protocols must stay distinct. Current cosine schedule cadence is also per50k-update call with `T_max` expressed in epochs; it is not silently corrected.
- DAC AppendixB uses8 independent training seeds,10 episodes every10k updates, averaging evaluations in the final50k updates. CLI defaults5 seeds but `runs.sh --num_seed 8` overrides via argparse abbreviation. These task commands take priority. The CLI's broad reward-tuning default requires explicit task resolution before native AntMaze launches.
- ReBRAC's reported D4RL evaluations use10 unseen training seeds10–19, final evaluation, and10 episodes. Its original V-D4RL PyTorch visual implementation is a separate native visual protocol; the common CNN ports here do not claim to reproduce it.

## Image ports and input isolation

All six methods accept `{'pixels': uint8 HWC/BHWC, 'state': optional legitimate vector}`. The new image port packs those declared inputs losslessly and puts a **trainable** three-layer CNN (16/32/32 channels,3×3,stride2),64-dimensional projection, LayerNorm and tanh **inside each actor, critic and value module**. Targets contain their corresponding encoder parameters and follow the method's own EMA. Critic heads share their critic's encoder; actor/value encoders are independent. No random or fixed feature projection is claimed as image RL. No privileged state or unknown dictionary key is accepted. Pixel scaling `/255` happens exactly once inside the network. These ports have no original-paper image parity claim; actual encoder-gradient, target serialization and exact-resume tests pass.

## Validation evidence

CPU was used because all GPUs were occupied by unrelated jobs. No unrelated process or driver was changed. Existing JAX and Torch isolated environments were reused; the Torch pilot required the isolated addition `h5py==3.12.1`.

- `tests/test_bc.py`, `test_iql.py`, `test_rebrac.py`, `test_dac.py`, `test_idql.py`, `test_bc_image_ports.py`: **10 passed**,115.29s, log `expansion/simple_diffusion_image_tests.log`.
- `tests/test_diffusion_ql.py`: **2 passed**,18.53s, log `expansion/dql_image_tests.log`.
- Independent IDQL rewrite parity alone: **1 passed**,18.07s, log `expansion/idql_independent_parity.log`.

Tests execute pinned upstream kernels on fixed inputs and compare actual losses, optimizer first/second gradient moments, parameters, target/EMA values, RNGs and candidate samplers. BC additionally compares an explicitly differentiated upstream Gaussian likelihood and Adam update. ReBRAC tests old-actor EMA and delayed updates plus invalid-next-action rejection. Every method tests the actual next update after complete-state restore. Image tests require encoder parameters to change under their own loss, then test next-update equality after restore. BC's reward field is an unusable oracle callable in its isolation test; it must never read it.

The earlier DAC resume test exposed an integer counter restored as a JAX scalar; it failed a static-bool hash check. This was fixed and the full suite rerun. The original failure log is retained. No numerical learning objective was changed by that fix.

## Bounded native integrations

`python -m doublemdp.agents.simple.native_pilot --method <name> --out <run>` uses the complete immutable original HalfCheetah-medium-v2 HDF5, each method's original architecture/task settings, and an explicitly short1,000-update budget. The sampler and all optimizer/RNG states are checkpointed. DAC retains scan sampling; IDQL retains its95% train split with a fixed split seed. Native training/evaluation RNG coupling is intentionally removed by the shared offline contract and recorded independently from source numerical parity.

`python -m doublemdp.agents.simple.pilot_evaluate --out <run>` evaluates3 fixed held-out seeds starting20261102 through the actual legacy Gym0.22/MuJoCo2.1 D4RL bridge. It records the **first** fixed episode as a learned-policy MP4 before seeing scores, actual simulator steps, native candidate/NFE costs, checkpoint/config/data hashes and runtime versions. HalfCheetah has no official binary success label; raw return and official normalized score are reported separately. Figures regenerate with `--regenerate-only` from saved JSON/JSONL, without model inference.

Runs are under `/home/dmsdmswns/doublemdp_outputs/expansion/pilots/<method>_halfcheetah_seed0`. At this audit stage integrations are executing; their `run.json` is authoritative. The full13-method benchmark matrix, paper-budget anchors and multiple-seed reproductions remain unfinished until actual corresponding results exist.

Completed CPU pilot evidence (all native architectures,1,000 iterations, one trained seed,3 fixed episodes; **not paper reproduction**):

| Method | Actor / critic / V updates | Mean D4RL score ×100 | Training seconds | Actual evaluation steps |
|---|---:|---:|---:|---:|
| BC |1000 /0 /0 |1.90269 |6.46 |3000 |
| IQL |1000 /1000 /1000 |2.20933 |20.85 |3000 |
| ReBRAC |500 /1000 /0 |-2.47037 |34.52 |3000 |
| DAC |1000 /1000 /0 |3.92924 |208.34 |3000 |
| Diffusion-QL |1000 /1000 /0 |6.26716 |47.06 |3000 |
| IDQL |1000 /1000 /1000 |4.31595 |47.41 |3000 |

All6 checkpoint/video hashes were verified. Each gallery contains the500-frame320×240 MP4, training-loss figure, raw episode return/normalized-score panels, real evaluation trajectory NPZ, full configuration and provenance, checkpoint, and sidecar. Aggregate evidence: `/home/dmsdmswns/doublemdp_outputs/expansion/simple_diffusion_pilots.json`. There were18,000 evaluation interactions and zero training environment interactions. ReBRAC's initial per-step logs included zero placeholders on inactive actor steps; corrected logs omit those fields and the original file plus explanation are retained. No checkpoint or learning update changed.

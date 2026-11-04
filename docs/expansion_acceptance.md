# Expansion acceptance audit

Audited on 2026-11-02 against the seven mandatory user requirements in
`/home/dmsdmswns/doublemdp_expansion_coding_prompt.txt`. **The expansion is not
complete.** Implemented interfaces, passing tests, generated datasets and
queued jobs are not counted as completed benchmark reproductions.

The current [export summary](/home/dmsdmswns/doublemdp_outputs/expansion/exports/export_summary.json)
has `final=false`: **892 inventory rows × 13 methods = 11,596 matrix rows**.
There are **11,206 continuous-action execution targets**, 65 discrete-policy
incompatibilities and 325 non-training/source-only rows. **0/11,206 target
conditions have a complete final protocol.** The November 2 10:47 KST export contains 321
measured run records, including historical experiments, and 426 verified video
records; videos at different checkpoints are not additional completed conditions.
It flags 165 completed-budget runs with evaluation but no verified per-run video;
the final condition rule requires the declared median representative, rather than
pretending every training seed has its own selected video.

| User requirement | Concrete implementation and executed evidence | Acceptance / remaining work |
|---|---|---|
| **1. Remove the retired online baseline** | [registry.py](../doublemdp/registry.py) contains exactly the 13 requested identities. Active package/config/test/command search found no retired-baseline reference outside the removal note. [history.md](history.md) identifies the preserved external historical archive. PyTorch remains for Diffusion-QL. | **Implemented.** Historical raw artifacts remain preserved and are not registered as an active baseline. |
| **2. Full benchmark support, curves and rollout videos** | [coverage_inventory.json](../configs/coverage_inventory.json), [benchmark_inventory.md](benchmark_inventory.md), [benchmarks/](../doublemdp/benchmarks/) and [runtime evidence](../configs/benchmark_runtime_evidence.json): OGBench 654 rows, D4RL 195 registrations, core Robomimic 43 entries. Runtime probes cover 12 continuous OGBench families and 9/10 D4RL suites. All 13 methods completed real Lift-PH image training/resume/evaluation integrations; each used only 58 training transitions and one 400-step evaluation. [gallery](/home/dmsdmswns/doublemdp_outputs/expansion/gallery/index.html) and CSVs retain actual videos and raw curve inputs. | **Partial.** Inventory coverage is not execution coverage. Full datasets, all task/modality combinations, final seeds and videos remain unfinished. CARLA 0.9.8 assets/runtime and real-robot live evaluation are external blockers. Missing image extraction/data acquisition and combination validation remain work, not scientific incompatibility. |
| **3. All 13 faithful baselines** | [agents/simple/](../doublemdp/agents/simple/), [agents/diffusion/](../doublemdp/agents/diffusion/), [agents/flow/](../doublemdp/agents/flow/), retained RQL/BDPO kernels and [image_ports.py](../doublemdp/agents/image_ports.py). [Simple/diffusion](sources_simple_diffusion.md), [flow](sources_flow.md), [RQL](rql_audit.md) and [BDPO](bdpo_audit.md) ledgers identify pinned sources, licenses, conflicts and native-vs-port behavior. Fixed-input loss/gradient/update/sampler checks and actual state/image updates ran. FQL deploys its student; QSM is the corrected strict-offline port; ReBRAC remains deterministic. | **Implemented and integration-tested.** This does not certify every benchmark combination or reproduce all published scores. Q-Flow advanced is a separate protocol, not a fourteenth baseline. New CNN extensions remain explicitly labeled ports. |
| **4. Informative sequential 2D/3D toys and common comparisons** | [toys/](../doublemdp/toys/), [sampling.py](../doublemdp/sampling.py), [comparisons.py](../doublemdp/visualization/comparisons.py), [inner.py](../doublemdp/visualization/inner.py). Exact segment collision checks, sparse terminal rewards, fragment/support controls, three-resolution planning and feasible-controller references are implemented. **39 matched step-20 runs = 13 methods × three toys**, with three all-method figures and synchronized videos. Twenty additional 1,000-update toy pilots include the separate advanced protocol. [Inner diagnostics](inner_diagnostics.md) contain 39 trace records, 1,080 independent endpoint comparisons and 233,870 actual physical continuation transitions. | **Partial scientific execution.** All canonical 1,000-update maze pilots had zero final initial-state success; they do not demonstrate improved credit assignment. Eighty scarcity/overlap/path-length datasets are generated, but their training sweeps, five-seed comparisons, shaping/support controls and declared development searches remain unexecuted. Bandit and late-junction conditional successes are not evidence of end-to-end planning. |
| **5. Published results with task-specific protocols** | [configs/methods/](../configs/methods/), source ledgers, [configuration.py](../doublemdp/experiments/configuration.py), [selection.py](../doublemdp/experiments/selection.py) and [expansion_protocol.md](expansion_protocol.md) separate native reproduction, new ports and controlled comparisons. Native reward timing, source samplers, candidate sweeps, selection schedules, pretraining and budget conflicts are recorded. Actual OGBench 1.1 data/evaluation parity was checked in its isolated runtime. Seven full-budget anchors are advancing; the original BDPO continuation completed its requested 2M BC + 2M RL budget and native evaluation. | **Not completed. No new full-budget paper reproduction is claimed.** The new plan has 105 seeded anchors, with exact-source-loop BDPO and corrected compiled ReBRAC gated separately. Intermediate scores and source-protocol completion are distinct from numerical agreement. Historical public-code RQL 1M runs are prior evidence, not new 2M paper-budget reproductions. Full anchor seed sets, development searches and final held-out evaluations remain outstanding. QAM's historical OGBench version remains unresolved. |
| **6. Exact machine-readable hyperparameters and provenance** | [exports.py](../doublemdp/experiments/exports.py), [export_experiments.py](../scripts/legacy/export_experiments.py), and actual [exports directory](/home/dmsdmswns/doublemdp_outputs/expansion/exports): `task_hyperparameters.csv`, `hyperparameter_provenance.csv`, `results.csv`, `coverage.csv`, `videos.csv`, plus resolved JSONL. Exports derive from configs/logs, validate CSV uniqueness/round trips and artifact hashes, distinguish planned and measured rows, and retain failed/superseded configurations. | **Provisional exports implemented and executed. Final export is pending** all required executable experiments and protocol-qualified results. A CSV populated with reference settings is not a reproduced-result table; absent scores remain null. |
| **7. Compact, categorized, extensible code** | One [registry](../doublemdp/registry.py), shared [trainer](../doublemdp/train.py), [evaluation layer](../doublemdp/evaluate.py), small benchmark adapters, grouped native kernels, config/selection/export modules, and local static visualization. [Reference lock](../configs/reference_lock.json), isolated [environments/](../environments/), complete checkpoints and existing queue/recovery tests preserve source/runtime identity without changing shared drivers. | **Implemented organization and infrastructure.** Continue targeted validation as final task ports are exercised. Large-scale queue throughput, complete 100M execution and every backend/task pair have not been demonstrated merely by providing this infrastructure. |

## Execution evidence and distinctions

- **New pilots:** 39 canonical matched toy runs at 20 updates, three additional
  Q-Flow advanced toy runs, 13 real-image integrations at 20 updates, twenty
  native-architecture toy pilots at 1,000 updates, and six D4RL HalfCheetah
  1,000-update integrations. These groups have different purposes and evaluation
  settings; they are not pooled into one final comparison.
- **Historical evidence:** prior-directory RQL/BDPO logs/checkpoints are included
  in the export. Their saved budgets, source revisions, dataset identities and
  limitations remain authoritative. Their presence does not satisfy newly
  requested baselines, modalities, redesigned toys or final seed counts.
- **Historical policy recordings:** 40/40 RQL task representatives now have
  first fixed-episode videos, plus 11 first-failure clips. Their 150,770
  interactions are video-only; all original quantitative artifacts stayed
  unchanged. One failure-search gap remains explicitly recorded after the
  locked 50-episode cap. The latest gallery contains 98 runs, 25 groups and 21
  synchronized movies, with four all-13 comparisons.
- **GPU execution:** 12 initial timing pilots and six cached-data pilots passed
  full-horizon evaluation and artifact checks. Native full-budget jobs continue
  from frozen source. Ten unstarted ReBRAC jobs moved to their corrected
  deployment revision, and five exact-source-loop BDPO jobs have a separate
  validated schedule. The cache preserves all audited batches; cross-process
  GPU parameter differences in three methods remain a documented numerical
  reproducibility limitation.
- **Tests:** the latest complete test script passed 329 shared/JAX tests and
  three Torch tests. It includes the selection/export, preprocessing, recovery,
  source-loop scheduling and postprocessing changes. The log is
  [full_suite_gpu_expansion_final.log](/home/dmsdmswns/doublemdp_outputs/expansion/full_suite_gpu_expansion_final.log).
  The additional goal suite passed nine checks. These overlap and must not be
  summed as a unique test count. Logs live in
  `/home/dmsdmswns/doublemdp_outputs/expansion/`.
- **Goal readiness fixed during this audit:** all 13 methods now resolve to the
  named `common_gciql_value_goals_v1` extension, with a separately named oracle-goal
  variant. Pinned OGBench goal-index draws, rewards and next RNG match exactly.
  One goal is retained across each current/successor pair; H1 and common sampling
  are enforced after overrides, preventing invalid independently relabeled
  multi-step chunks. Image goals use image channels; explicit oracle goals do not
  expose current privileged simulator state. Multi-shard random goals are drawn
  from the selected shard, not globally from all shards. A real PointMaze BC
  checkpoint resumed from two to four updates and passed standalone `load_run`
  evaluation/video verification. [Evidence](/home/dmsdmswns/doublemdp_outputs/expansion/goal_protocol_integration/verified_manifest.json)
  is an integration check, not completion of the 2,418 goal/oracle target rows.
- **Frozen evaluation inputs fixed during this audit:** Robomimic evaluation
  now preserves the saved ordered observation keys, selected cameras, RGB
  dimensions, action representation and dataset path. Conflicting evaluation
  overrides fail; OGBench frame stacking and runtime release are also tied to
  frozen metadata. Existing checkpoint/source identities and native defaults
  remain unchanged. Nineteen focused benchmark/evaluation checks passed, and an
  actual isolated Robomimic rollout with reordered proprioception and only the
  wrist camera returned the expected `84×84×3` pixels and five state features.
  [Tests](/home/dmsdmswns/doublemdp_outputs/expansion/frozen_evaluation_inputs_tests.log)
  and [runtime evidence](/home/dmsdmswns/doublemdp_outputs/expansion/frozen_evaluation_inputs_runtime.json)
  cover this correction; the probe is not an additional trained-policy result.

## Remaining blockers and acceptance gates

All eight GPUs have now been explicitly authorized. Eighteen GPU
timing/cache pilots completed; seven full anchor jobs remain active. The original
BDPO continuation completed 2M BC + 2M RL updates and scored 69.706 normalized
points over ten native episodes. Its separate source-loop seed set remains
unfinished and follows its own GPU gate.
Authorization and pilot completion are not evidence of full-budget reproduction.
Dataset downloads are incomplete; both 100M downloaders are running under their
saved process locks with two file workers and four range workers each.
Download counts in older runtime documents are snapshots,
not proof of current completion. No partial 100M directory qualifies as its
full dataset. CARLA requires its matching historical server/assets; real-robot
rollout evaluation requires the actual hardware. Other unfinished combination
validation, goal/image integrations, tuning and experiment scheduling are
implementation/execution work, not external scientific incompatibility.

Acceptance still requires native anchors at their full budgets and seed counts,
the complete compatible matrix, five-seed controlled/new-port final evaluations
where specified, missing selected videos, final score-gap analysis and a final
CSV regeneration. Preserve the explicit pending/blocked/incompatible distinctions
and the `final=false` flag until those gates are met.

# Expansion results and remaining work

**The implementation and bounded integrations are complete enough to run the expanded benchmark; full reproduction is not complete.** No new expansion pilot is a published-score reproduction. The [acceptance audit](docs/expansion_acceptance.md) maps each requirement to concrete evidence and remaining work.

Open the [comparison gallery](/home/dmsdmswns/doublemdp_outputs/expansion/gallery/index.html), [physical continuation figure](/home/dmsdmswns/doublemdp_outputs/expansion/inner_diagnostics20/complex_maze2d_physical_mc_all13.png), and [provisional exports](/home/dmsdmswns/doublemdp_outputs/expansion/exports/export_summary.json). The export's `final` flag is false.

## What actually ran

| Execution | Completed evidence | Scientific limit |
|---|---|---|
| All 13 methods × three redesigned toys | 39 canonical 20-update runs; checkpoint continuation after 10; two fixed-seed episodes and real videos per run | One training seed, reduced networks/budgets; three advanced Q-Flow runs are separate variants |
| Real Robomimic Lift image path | 13/13 methods; 20 updates each, 10→20 resume, one 400-step learned-policy rollout/video each | One 58-transition training demo from official two-demo extraction; held-out demo excluded; all observed rollout successes zero |
| Native-size simple/diffusion HalfCheetah pilots | 6/6 methods, 1,000 updates each, three real legacy-environment episodes each; 18,000 evaluation interactions | Native architecture integration, not full source budget or source selection protocol |
| Native-size toy pilots | 12 simple/diffusion runs and eight flow/double-MDP profiles, including advanced Q-Flow; 1,000 updates each | Evaluation counts differ (three versus two); these groups are kept separate; observed maze success zero |
| Native sampler diagnostics | 39 records, 1,080 deployment/trace endpoint comparisons, genuine latents or explicitly non-multistep outcomes | Supplementary 20-update diagnostics, not planning evidence |
| Physical Monte Carlo continuations | 13 method batches; 233,870 real transitions, 130 masked terminal samples; three fixed junction probes × 12 particles × 500 steps | Finite-horizon conditional results with tail bounds; not initial-state evaluation |
| Frozen toy controls | Ten main datasets and 80 scarcity/overlap/path-length datasets across five dataset seeds | Data construction/audit completed; full learning sweep pending |
| Backend verification | 12/12 continuous OGBench families, 9/10 D4RL suites, Robomimic state/image reset/step/render | Backend probes are not learned-policy performance; CARLA remains externally blocked |

All expansion optimization used saved offline data; evaluation interactions are counted separately. HalfCheetah normalized scores after only 1,000 updates were BC **1.903**, IQL **2.209**, ReBRAC **−2.470**, DAC **3.929**, Diffusion-QL **6.267**, IDQL **4.316** (official D4RL score ×100). These are three-episode, one-training-seed pilots and cannot establish a ranking or a paper-score gap.

All twelve additional GPU timing pilots completed 256 updates, two real full-horizon episodes and verified policy videos. The six flow/RQL variants took roughly 4.3–11.2 milliseconds per steady update. Small D4RL raw numeric fields now use a bounded 256 MiB RAM cache: actual HalfCheetah sampled batches and resumed samplers remain bit-identical to streaming. DAC's measured full training loop improved from 1.0255 to 0.01187 seconds per update; the 164 MB cache leaves larger fields on the streaming path. These measurements gate execution, not scientific reproduction.

Both 2D and 3D feasible reference controllers solved 100/100 held-out resets. Resolution-refined collision-safe paths are geometric references, not exact continuous optima. In the physical continuation diagnostic, Diffusion-QL succeeded in 2/12 particles from the fixed late-stage junction; its discounted mean was 0.002367 with conditional SE 0.001772. All other method/probe samples returned zero. This neither establishes start-to-goal stitching nor proves their infinite-horizon values are zero.

## Denominators and pending experiments

The pinned inventory contains **892 rows**: 654 OGBench, 195 D4RL, 43 core-Robomimic entries. Of these, **862** are continuous training targets. Across 13 methods this means **11,206 execution conditions**: 8,788 reward-only, 1,209 goal-conditioned and 1,209 explicitly oracle-goal conditions. Another **65** matrix rows are mathematically incompatible discrete tasks; **325** are non-training sources/aliases. Missing image encoders, datasets or hardware are not reclassified as incompatibility.

The current resolved matrix plans **57,676 training-seed runs**. Full-budget anchor execution is now active; the wider matrix, declared development search, required independent final seeds and locked final evaluations remain unfinished. A count of configurations is not a count of completed experiments. The latest [export summary](/home/dmsdmswns/doublemdp_outputs/expansion/exports/export_summary.json) is authoritative for changing actual-run, video and CSV row counts.

Measured CPU pilot rates exist for all 13 methods. Multiplying these heterogeneous rates by planned budgets gives only workload proxies: about 412,758 CPU hours using the six HalfCheetah rates, and 4,306,490 CPU hours using mixed-task rates. They are **not calibrated matrix or GPU estimates**: image sizes, dimensions, batches, chunks, pretraining phases and native sampler costs differ. Full-matrix runtime and storage estimates remain null until representative matching data/device pilots exist.

The user explicitly authorized all eight GPUs on November 2, 2026; [resource_allocation.json](/home/dmsdmswns/doublemdp_outputs/expansion/resource_allocation.json) records that authorization. Actual JAX and PyTorch GPU gradient/optimizer probes passed. GPU 0 is continuing the original BDPO checkpoint, while the remaining devices run native parity checks and measured anchor pilots before full seeded execution. Matching CARLA 0.9.8 server/API/Town assets and hardware for live evaluation of three real-robot dataset rows (39 method conditions) remain external prerequisites. The two 100M downloads are independently resumable and remain incomplete until all 200 files per family are verified. QAM/QSM/advanced Q-Flow historical OGBench version ambiguity also prevents an exact historical-reproduction claim.

## Preserved earlier experiments

The prior RQL sweep completed **160/200 seeded source-code runs**: 40 standard tasks × four seeds at 1M updates; ten large-data tasks × four seeds remain unfinished. The paper's 2M budget is a separate profile. Per-task scores, training-seed intervals and published references remain in [the prior results snapshot](docs/prior_reproduction_results.md); their budget mismatch remains explicit. Historical runs lack the new source-tree archive and cannot acquire that provenance retroactively.

The original BDPO 8-Gaussians source-budget run completed 100k behavior + 100k RL updates for one seed: mean reward 0.988351 and grid JS 0.035301 against its stated endpoint reference, from 8,192 samples. The original HalfCheetah run resumed on GPU 0 from its complete saved state after 2M behavior + 1.2M RL updates, targeting the full 2M RL budget. The exact resume command and frozen source snapshot are in its `resume_evidence_20261102` directory; its earlier interruption record remains historical evidence. This is running work, not a completed reproduction. Old failed or scientifically superseded toy trials remain available and excluded from new planning claims.

## Validation and exports

The complete test script passed **232 shared/JAX tests and 3 PyTorch tests**. Targeted checks cover later review fixes, including 44 evaluation/artifact/queue tests and the cache/evaluation-input regressions. Source loss/gradient/optimizer/EMA/sampler parity, image encoder gradients, exact resume, timeout/next-action semantics, bounds inversion, selection protocols, cache concurrency and figure grouping have focused regressions. Test logs and failed attempts remain under `doublemdp_outputs/expansion`; overlapping test runs are not added into an invented unique-test count.

GPU-specific checks exposed reference-compilation mismatches in three tests. Matching the upstream JIT boundaries gives bit-identical BC, ReBRAC and FQL results; production kernels and tolerances were not loosened. Focused reruns passed. The raw D4RL cache passed 27 data/preprocessing checks and eight training/snapshot/recovery checks. Native RQL/FQL/IFQL/Q-Flow first-update evaluation timing now follows the pinned source and has 20 focused schedule/profile checks; this initial evaluation never enters the final-checkpoint aggregate.

[task_hyperparameters.csv](/home/dmsdmswns/doublemdp_outputs/expansion/exports/task_hyperparameters.csv), [hyperparameter_provenance.csv](/home/dmsdmswns/doublemdp_outputs/expansion/exports/hyperparameter_provenance.csv), [results.csv](/home/dmsdmswns/doublemdp_outputs/expansion/exports/results.csv), [coverage.csv](/home/dmsdmswns/doublemdp_outputs/expansion/exports/coverage.csv), and [videos.csv](/home/dmsdmswns/doublemdp_outputs/expansion/exports/videos.csv) are generated from resolved configs and actual artifacts. Every result joins an immutable configuration hash. Planned, failed, superseded, integration, historical and protocol-complete states remain distinct; absent results stay null. Tables will remain provisional until the requested experiments and video coverage finish.

See [continuation instructions](docs/continuation.md) for exact commands and recovery boundaries.

# Expansion protocols and reproducibility

The active registry has 13 identities. Q-Flow's standard and advanced source variants have separate configurations and evaluation groups; they remain one requested baseline. QSM denotes the pinned strict-offline QAM port. Optimization receives fixed numeric batches, never evaluation transitions or simulator state.

## Distinct scientific claims

`native_reproduction` requires the exact task, dataset release, modality, source configuration, sampler, preprocessing, update budget, seed list and source evaluation rule. A source-size 1,000-update pilot is integration evidence only. `established_or_new_port` and `controlled_comparison` default to five final training seeds, 100 fixed held-out evaluation episodes and a final-budget checkpoint. Their declared development allocation is three configurations × two separate development seeds × 100,000 updates; failures consume this budget. Resolving a configuration does not certify that this search or final experiment ran.

Paper/code disagreements remain separate, including RQL's 1M public-code and 2M paper budgets, IDQL's paper and released-launcher schedules, Q-Flow's advanced profile and inner width, and OGBench 1.1 versus 1.2 reward timing. Unsupported required semantics stop before training rather than silently substituting a port. Source selection is checkpointed: DAC's final-five evaluation mean, IDQL's candidate sweep, and Diffusion-QL's offline BC-loss selection/early stopping are separate protocols. Candidate sweeps do not create an undeclared best-of-test winner.

## Numeric data and sampling

Observations are vectors or dictionaries containing raw `uint8` HWC pixels and optional legitimate state. Benchmark adapters concatenate declared camera channels and permissible state keys in a fixed order. Simulator state is used only during frozen preprocessing and evaluation. Native FQL/IFQL pixel encoders remain native; CNN fusion extensions have explicit port identities. Every encoder follows its owning network's optimizer and target/EMA updates.

Bootstrap masks encode true termination; sequence boundaries also include timeouts and fragment ends. ReBRAC needs a recorded next action whenever its target bootstraps. The controlled track therefore samples uniformly from rows satisfying `mask == 0 OR next_action_valid`, for **every** method. This excludes bootstrapped fragment endpoints without a recorded next action while retaining terminal success rewards. The eligibility rule changes the distribution relative to the entire saved file and is part of the declared protocol.

Controlled RQL uses horizon 1, the actual saved next observation and one terminal reward. Controlled QAM-family chunks also have horizon 1. Native RQL keeps episode-uniform sampling and native longer chunks. Native QAM starts, cumulative returns, validity suffixes and boundary handling match the pinned upstream sampler. Source-specific crop augmentation, scan/reshuffle order and shard rotation use checkpointed data RNG. Example reads, preprocessing and evaluation do not advance the training stream.

## Accounting

Logs record outer updates, optimized actor/critic/value/behavior components, sampled starts and loss transitions, source rows read, terminal/positive-reward exposure, synchronized update time, compilation time, host/device memory and zero training environment interactions. Joint optimizers can update several components in one call. EMA copies are not gradient updates. Source rows include bootstrap/padded rows and rejected sampling proposals; loss transitions exclude the extra RQL bootstrap row. They are not counts of unique data.

BDPO pretraining and delayed actor/behavior branches are counted as executed. FQL's behavior teacher and deployed student are distinct; IFQL's behavior flow is counted as behavior rather than as another actor head. QAM's slow behavior flow is distinct from its fast actor. Q-Flow and BDPO also update intermediate value components. IDQL's paper schedule samples actor and critic batches separately and records both exposures.

Inference sidecars report candidates, actor calls, NFE, critic work and action chunks where an audited cost model exists. Evaluation RNG is independent of training. Shared environment seeds do not imply shared generative noise across algorithms. Raw deployed outputs and clipped executed actions remain distinct from intermediate latents.

## Toy controls and reference limits

The navigation family uses fixed maps, normalized observed position, whole-segment collision checks, sequential short/narrow versus long/wide routes, and deceptive dead ends. Actions are clipped to [-1,1] and move by at most 0.12 per coordinate. Success terminates with one sparse reward; the default 500-step evaluation cutoff truncates. Saved dense shaping is a separate control using `r + gamma Phi(next) - Phi(current)`, with zero terminal potential and matching gamma.

Versioned generators save geometry, reset jitter, route probabilities, controller/noise, counts, trajectory quality, seeds and hashes. `stitching_supported` contains independent overlapping fragments and no complete successful start-to-goal episode. `detour_supported_gap` removes shortcut support while retaining an alternative. `disconnected_support_control` removes a required connector. The fragment graph is approximate, with a recorded tolerance checked against known geometry. Eighty additional frozen datasets span scarcity, overlap and path length across five dataset seeds.

The secondary 3D bandit uses eight finite-support balls. Both behavior masses and reward heights rotate with context, keeping the high-reward region rare. Its analytic behavior density and exact support gap are evaluation references. A one-step bandit result is not evidence of sequential planning.

Planning references use three grid resolutions, exact collision checks on edges and feasible path simplification. Their geometric objective and resolution limits are explicit; they are not an exact continuous optimum. A separate feasible controller is evaluated on the held-out reset distribution.

## Artifacts

The trainer atomically saves optimizer/target/EMA/RNG/sampler and selection state before evaluation. Evaluations save episode trajectories, raw/executed actions, termination/truncation flags, interactions, timings, costs and simulator metadata. Videos use the first fixed held-out episode plus the first failure when one exists; a failed first episode can satisfy both roles. Cross-seed galleries sort the source-selected score then training seed and choose index `n // 2` (the upper median for even counts); this is provisional until the required seed set is complete. Stale native selection records and multiple run directories for the same training seed are rejected. Synchronized videos share environment steps, not incompatible inner-generation timesteps.

CSV exports derive from resolved configurations and actual files. Missing runs and metrics stay null with reasons. Every result joins to an exact configuration hash. Planned references, completed update budgets, completed evaluation protocols and reproduced paper scores are separate states. The final-export flag stays false while requested executable conditions remain unfinished.

`results.csv` retains the frozen reference, its URL/table/key, uncertainty definition, and matching source-ledger hashes for each run and training-seed aggregate. `score_gap` is measured score minus matched reference score: percentage points for OGBench success, unchanged D4RL normalized-score points on the x100 scale, or environment return units. It is not a relative percentage. Gaps require an audited completed checkpoint/evaluation selection and matching metric/protocol; incomplete evidence leaves a null gap with a reason. RQL public-code1M versus paper2M and QAM/QSM current-runtime ports keep their closest references in contextual fields, with null exact reference/gap. Missing saved scores are never backfilled from a newer ledger. Published uncertainty remains separate from locally measured training-seed SD/SEM/CI.

`training_protocol_complete` describes a run's checkpoint/evaluation selection; `protocol_complete` additionally requires its exact saved condition, declared training seeds, frozen data/code and representative/failure videos. Each executed source profile is assessed independently of the broader default coverage plan, so a complete RQL paper2M condition does not complete its public-code1M coverage row. None of these flags establishes numerical reproduction. No preregistered numerical tolerance was found in the inspected source ledgers: `numerical_match_status` stays `numerical_match_unassessed`, the tolerance stays null, and both `numerical_reproduction_complete` and the legacy `paper_reproduction_complete` stay false. A descriptive zero gap or overlapping intervals cannot silently create an acceptance rule after results are observed.

An extra undeclared training seed invalidates the matching final condition. All measured rows remain visible, but that condition receives no training-seed aggregate; the exporter never silently drops extra seeds or chooses a favorable subset. Duplicate seed identifiers also cannot satisfy an independent-seed requirement.

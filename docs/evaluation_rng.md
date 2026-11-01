# Evaluation randomness

New sequential rollouts record `evaluation_rng_protocol=isolated_all_domains_v2`.
The evaluator saves, seeds and restores global NumPy, Python `random`, and the
environment action-space RNG, including its original object and an initially
uninitialized state. Environment resets use the declared episode seed; policy
action seeds come from a separate private NumPy tape. Creation, close and
exception paths restore caller globals. Legacy D4RL, Robomimic and OGBench 1.1
workers apply the same scope inside their subprocess through paired begin/end
RPCs. Evaluation never resets the training sampler or agent RNG.

This corrects a real OGBench reset issue: pinned
`ogbench/locomaze/maze.py` draws task/start/goal noise from global NumPy before
the underlying seeded reset, then samples the separately seeded action space
during warmup. Calling only `reset(seed=...)` did not determine initial states.
The original RQL and FQL evaluation utilities also use training-global NumPy and
unseeded `reset()` calls. V2 is therefore an explicit held-out evaluation
extension, not a claim to reproduce their exact coupled random streams.

Historical quantitative records are preserved. Their existing seed-only labels,
or missing RNG-version fields, do not imply V2 determinism. In particular,
historical 50-episode scores are not replaced by a later V2 video search or
reevaluation. First-failure replay requires saved private policy-tape and
simulator reset-domain states. A parent-only reset snapshot is rejected for a
subprocess environment because it cannot restore worker-local state. The new
vectorized navigation-toy evaluator retains its separately declared fixed-batch
RNG protocol.

Validation: 25 focused checks passed, including caller restoration after
constructor, rollout, cleanup and close failures; None, Generator and legacy
RandomState action spaces; and genuine repeated AntMaze observation/action
equality. Actual two-episode, four-step repeated probes passed on OGBench 1.2
AntMaze, isolated OGBench 1.1 AntMaze, isolated D4RL HalfCheetah and isolated
Robomimic. An additional Robomimic probe compared both raw RGB cameras and
proprioception exactly. These deliberately short probes test execution, not
policy performance. Evidence lives in
`/home/dmsdmswns/doublemdp_outputs/expansion/evaluation_rng_v2_tests.log` and
`evaluation_rng_v2_probe/` under that directory.

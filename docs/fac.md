# Flow Actor-Critic (FAC)

`fac` implements [Flow Actor-Critic for Offline Reinforcement Learning](https://arxiv.org/abs/2602.18015v1),
using the [authors' released implementation](https://github.com/JongseongChae/FAC/tree/c05939f1c21fa6bba7a5225e1845cbcc407ba559).
The source is pinned at `c05939f1c21fa6bba7a5225e1845cbcc407ba559`.
The local native algorithm class is unchanged apart from import relocation;
the shared FQL MLP, actor, and critic definitions are AST-identical to FAC's.
The MIT license is retained beside the native kernel.

FAC has a separate behavior-density stage. It does **not** train a behavior flow
jointly with the offline actor and critic:

1. Train the behavior flow with conditional flow matching, using its own Adam
   state and the declared number of dataset epochs.
2. Freeze that flow and estimate the log density of every offline dataset action.
   Cache each estimate, including Hutchinson draws, and the dataset minimum.
3. Train the twin critics and the one-step noise-conditioned actor. The frozen
   flow supplies both the actor's distillation target and the critic's density
   penalty. BC optimizer state and weights remain unchanged during this stage.

The density evaluation integrates the vector field backward from the queried
action to Gaussian noise while accumulating its action-Jacobian divergence.
It uses the exact Jacobian trace by default; `hutch-rade` and `hutch-gaus` use
the released vector-Jacobian-product estimator. The Euler discretization and
its direction, time points, signs, random-key allocation, and unclipped inverse
latents match the source. “Exact” describes the divergence trace, not an exact
continuous-time integral or a discrete Euler-map determinant.

The conservative weight is
`w = clip(1 - exp(log_beta(policy_action) - log_epsilon), 0, 1)`.
The critic minimizes its squared TD loss plus `fac_alpha * mean(w * Q)`.
`fac_threshold=batch_adaptive` uses the cached behavior density of the paired
dataset action; `dataset_wide_constant` uses the full cached minimum.
The released optional `batch_wide_constant` scheme is also available.
The weight and density estimates are stopped gradients. The actor minimizes
`fac_lambda * distillation_MSE - mean(Q)/stop_gradient(mean(abs(Q)))` under
the default Q normalization. Its teacher and student share the same Gaussian
noise. Deployment samples one action from the one-step student, with no ranking
or hidden multi-step policy rollout.

Unlike some other flow sources, FAC updates its target critic from the
**post-update** online critic. Its separate BC/AC optimizer states, target
parameters, stage counters, and training RNG are restored by checkpoints.

## Reported defaults

| Setting | Value |
|---|---|
| Actor, critic, behavior networks | Four hidden layers of 512, GELU |
| Layer normalization | Critic only |
| Optimizers / learning rates | Adam; AC and BC both 0.0003 |
| AC batch size | 256 |
| Critics | 2 |
| Discount / target coefficient | 0.995 / 0.005 |
| Flow integration | 10 Euler steps |
| Behavior pretraining | 250 epochs; 125 for D4RL MuJoCo and OGBench pixels |
| Density | Exact; 8 Rademacher probes for Adroit and Humanoidmaze |
| AC budget | 1,000,000; 500,000 for OGBench pixels |
| Native evaluation | Every 100,000 AC updates and update 1; 25 episodes, final checkpoint |

The BC batch is the AC batch multiplied by 1 for datasets below 100,000 rows,
4 below 500,000 rows, or 16 otherwise. Pixel tasks use the AC batch size.
An epoch is `ceil(dataset_size / bc_batch_size)` uniformly sampled updates,
matching the released loop. The actor/critic budget is additional to BC
pretraining and full-data density preprocessing. Both stages are accounted for
separately; reducing `--steps` alone does not reduce the behavior pretraining.

The registry contains the paper's 78 task profiles: 50 state OGBench tasks,
5 visual tasks, and 23 D4RL tasks. Their `fac_alpha`, `fac_lambda`, aggregation,
threshold, and density estimator are taken from the author commands and
Tables 7–8. OGBench source protocols use version 1.1.0. Visual native profiles
use IMPALA, three-frame stacking, and paired random shifts with probability 0.5.
The explicit CNN port also supports pixel/state dictionaries.

Two discrepancies are recorded rather than hidden: the released `main.py` uses
250 BC epochs for every domain and defaults to 50 evaluation episodes, while
the paper specifies 125 BC epochs for MuJoCo/pixels and 25 evaluation episodes.
Registered reported profiles follow the paper for these protocol settings and
the pinned author implementation for the algorithm. Source seed counts are
8 for state tasks and 4 for pixels; exact released seed IDs were not specified.
No published score is synthesized or borrowed from another method.

## Commands and overrides

```bash
python -m doublemdp config --agent fac \
  --task ogbench:cube-double-play-singletask-task2-v0 --flat

bash scripts/sweep.sh --study ~/doublemdp_outputs/fac \
  --tasks ogbench:cube-double-play-singletask-task2-v0 \
  --agents fac --seeds 0 1 --profile native_reproduction \
  --steps 1000000 --eval-episodes 25 --gpus auto
```

The unified flags include `agent.fac_alpha`, `agent.fac_lambda`,
`agent.fac_threshold`, `agent.logp_method`, `agent.logp_hutch_probes`,
`agent.epoch_flow_proxy`, and all network/optimizer settings.
`agent.bc_batch_size` and `agent.density_batch_size` override the automatic
batch rules. `agent.bc_pretrain_steps` explicitly overrides epoch-based BC
pretraining for a controlled experiment or a small correctness check; it is
not the paper protocol. `agent.density_cache_seed=null` uses the frozen
behavior agent's RNG as the local density stream, without advancing it.

`--action-chunk-length 5` is supported through the common SMDP port, which treats
the entire flattened chunk as the flow action. This is a declared extension;
native FAC uses H=1. The existing `agent.target_learning.mode` options preserve
the FAC conservative penalty and frozen behavior model while changing value
target learning. Such choices are ablations, not FAC source reproductions.
For the self-regularized variant, the relative critic stopping rule uses the
nonnegative TD and anchor losses; FAC's signed conservative penalty remains in
the optimized loss but is excluded from that stopping ratio.

The same fixed Bellman diagnostic, study exports, policy trace, and reporting
interfaces apply to FAC. Its policy trace shows the actual one-step decision;
the behavior flow used during training is not mislabeled as the deployed actor.

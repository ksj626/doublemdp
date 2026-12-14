# FBRAC

`fbrac` implements flow behavior-regularized actor-critic: one flow actor trained
with behavior flow matching and Q maximization through its entire Euler rollout.
It deploys that multistep actor and has no distilled one-step student.

## Sources and exact objective

The method is described in [Flow Q-Learning](https://arxiv.org/pdf/2502.02538)
and in [QAM, page 19, equations 37–41](https://arxiv.org/pdf/2601.14234).
The pinned FQL checkout (`e8cd16eb490332924dfa2492097219f181765933`) has no
standalone FBRAC agent. This implementation follows the QAM authors'
[released FBRAC kernel](https://github.com/ColinQiyangLi/qam/blob/2726d767c9a0a7a46d49693f0391f73dc2cf58ac/agents/fbrac.py),
which uses the same flow-matching and Euler construction as FQL. The local
native class differs only in imports, sharing existing network and optimizer
utilities. MIT attribution is retained in `agents/flow/QAM_LICENSE.txt`.

```text
x_0 ~ N(0, I)
x_(i+1) = x_i + v_theta(s, x_i, i/F) / F,   i = 0,...,F-1
a_theta = clip(x_F, -1, 1)
actor_loss = flow_matching_loss - mean_j Q_j(s, a_theta) / alpha
next_Q = mean_j target_Q_j(s_next, a_next)
         - rho * std_j target_Q_j(s_next, a_next)
target = accumulated_reward + discount^H * mask * next_Q
```

Actor gradients pass through **every** flow step and the online critic's action
input; critic parameters stay fixed for this actor objective. Target construction
does not update the actor or target critic. Inner latents are unclipped; only the
final action is clipped. Native sequence validity masks, RNG ordering, Adam,
and pre-update-parameter target EMA follow the released code.

The paper writes `alpha * L_FM - Q`; the source implements `L_FM - Q/alpha`.
We preserve the source scaling, rather than claiming identical optimizer
trajectories under a rescaled actor objective. `alpha` must be positive.

Defaults are four 512-unit hidden layers, 10 critics, 10 flow steps, learning
rate 0.0003, batch size 256, discount 0.99, target rate 0.005, `rho=0.5`, and
`best_of_n=1`. `num_qs` must be at least two because the source network drops
the ensemble axis for a single critic. Optional `best_of_n>1` uses the author's critic ranking at both
deployment and the TD target. No target actor is introduced.

All 50 OGBench task settings come from the pinned QAM reproduction script.
Its BC coefficients by domain are:

| Domain | `alpha` |
|---|---:|
| antmaze-large, antmaze-giant | 0.1 |
| humanoidmaze-medium | 30 |
| humanoidmaze-large | 10 |
| scene | 100 |
| cube-double | 0.1 |
| cube-triple | 0.03 |
| cube-quadruple | 1 |
| puzzle-3x3 | 0.03 |
| puzzle-4x4 | 0.3 |

These are the QAM study's FBRAC settings, not FQL's separately tuned study.
Native manipulation tasks use H=5; locomotion uses H=1. Giant antmaze and
humanoid tasks use discount 0.995; humanoid uses `rho=0`. The matching 100M
dataset is required for native cube-quadruple and puzzle-4x4 protocols. Native
offline training is 1M updates. Published FBRAC scores have not been imported;
their reference fields remain null. The author's historical OGBench version is
unresolved, as recorded for the other QAM-source methods.

## Use the existing environment and CLI

```bash
cd ~/doublemdp
source .doublemdp/activate.sh
python -m doublemdp config --agent fbrac --task toy:navigation3d --flat

python -m doublemdp sweep \
  --study ~/doublemdp_outputs/fbrac_comparison \
  --tasks toy:navigation3d ogbench:pointmaze-medium-navigate-singletask-task1-v0 \
  --agents fql fbrac rql adjointer --seeds 0 1 \
  --steps 100000 --batch-size 256 --action-chunk-length 5 \
  --set agent.flow_steps=10 --record-video --gpus auto
```

Use already prepared data, or run the suite-wide data command in the
[usage guide](usage.md). `--agent-set fbrac:agent.alpha=0.1` overrides only
FBRAC. `--grid 'agent.alpha=[0.1,1,10]'` is useful in an FBRAC-only sweep.
Configurations, training metrics, checkpoints, evaluations, plots, and videos
use the same workflow as other agents. Resume restores the sampler, optimizer,
target critic, and RNG exactly.

The default controlled comparison uses the common joint-action SMDP adapter:
`--action-chunk-length 5` gives deployment H=5 with H=1 internal kernels.
`--profile native_reproduction --chunk-mode native` selects author chunk
objectives and task settings where available. The single-step toy bandit stays
H=1. `agent.flow_steps` controls Euler integration separately from action chunks.
Image dictionaries use the existing per-network trainable CNN port, explicitly
labeled as an extension; extra privileged simulator inputs are rejected.

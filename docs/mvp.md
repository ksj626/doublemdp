# Mean Velocity Policy (MVP)

`--agents mvp` trains the offline phase of *Mean Flow Policy with Instantaneous Velocity Constraint for One-step Action Generation*. The actor learns from dataset actions. The critic improves the deployed policy by ranking samples from that actor. This port follows Algorithm 1's offline stage and the authors' public JAX kernel at commit `54289ec32f3b0c59cb5b719b8e08382bc242267e`. [Paper](https://arxiv.org/pdf/2602.13810) · [Author code](https://github.com/molumitu/MVP_Generative_RL/blob/54289ec32f3b0c59cb5b719b8e08382bc242267e/agents/mvp.py)

The released code puts data at time 0 and Gaussian noise at time 1. For action `a`, noise `z`, velocity `v=z-a`, and two sorted sigmoid-normal times `r≤t`, the model predicts a mean velocity `u(s,x,t,r)` at `x=a+t*v`. Its two training examples share the same state, action, noise, and start time.

| Loss | Endpoint | Detached velocity target |
|---|---|---|
| Mean flow | `r` | `v − (t−r) * (∂u/∂t + (∂u/∂x)v)` |
| Instantaneous velocity constraint | `t` | `v` |

Both losses use the elementwise residual `e² * stopgrad(1/sqrt(e²+0.001))` and share the valid-action mask for native chunks. The actor minimizes `mean_flow_loss + ivc_weight * ivc_loss`. Both coefficients default to 1. The release implements this full-batch version of the instantaneous constraint.

To act, MVP evaluates the actor once per candidate at `(t,r)=(1,0)`, clips `z−u(s,z,1,0)` to the action bounds, and returns the candidate with the highest aggregate online Q. All candidates run in parallel. The same rule supplies the successor action for the ensemble critic's TD target. A native H-step chunk uses its cumulative reward, `discount**H`, successor bootstrap mask, and final validity mask. The source EMA uses the critic parameters from immediately before the optimizer update.

| Setting | Default |
|---|---|
| Optimizer | Adam, learning rate 0.0003, batch 256 |
| Actor and each critic | Four hidden layers of width 512, GELU. Critic uses LayerNorm |
| Critic | Two heads, mean aggregation, discount 0.99, target rate 0.005 |
| Interval times | Sort two independent sigmoid transforms of Normal(−0.4, 1) |
| Native source chunk | H=5 |
| Native reported evaluation | Every 5,000 steps, 50 episodes, 1M offline updates |
| Candidate count on Robomimic lift/can/square | 16 on the reported multi-human low-dimensional datasets |
| Candidate count on OGBench cube-double/triple | 32 on reported state play singletask tasks 2, 3 and 4 |
| Additional tasks | 32 candidates, shared controlled comparison horizon unless overridden |

The paper's Table 6 sets two critic heads and a 5,000-step evaluation interval. The updated release defaults to five heads and a 50,000-step interval. The port selects the paper settings and allows both fields to be overridden. Protocol-specific training budgets and evaluation schedules follow the chosen scientific profile. The author's OGBench requirements pin 1.1.2. The standard controlled command below uses the workspace OGBench runtime. Native offline score comparisons require matching task data, preprocessing, and environment versions. Paper curves beyond the offline phase include online fine-tuning. [Hyperparameters and benchmark details](https://arxiv.org/pdf/2602.13810#page=22) · [Release settings](https://github.com/molumitu/MVP_Generative_RL/blob/54289ec32f3b0c59cb5b719b8e08382bc242267e/main.py)

For the six reported cube tasks, the current benchmark loader supports OGBench
1.1.0 and 1.2.0. The default controlled sweep runs on 1.2.0. Running the exact
1.1.2 native profile would also require a 1.1.2 benchmark adapter.

```bash
bash scripts/sweep.sh --study ~/doublemdp_outputs/mvp_cubes \
  --tasks ogbench:cube-double-play-singletask-task2-v0 \
  --agents mvp --seeds 0 1 --steps 100000 --action-chunk-length 5 --gpus auto

python -m doublemdp config --agent mvp --task robomimic:square/mh/low_dim --flat
```

Use `--agent-set mvp:agent.actor_num_samples=16` to change inference and bootstrap ranking together. Use `--set agent.ivc_weight=0` in an MVP-only study for the mean-flow-only ablation. Training logs report both loss components.

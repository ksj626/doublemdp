# Shourcut

`shourcut` is a custom offline agent. Its actor conditions on the observation, noisy action `x`, flow time `t`, and requested duration `h`. A velocity network defines the endpoint `S(s,x,t,h) = x + h v(s,x,t,h)`. At deployment the online actor draws Gaussian `z` and returns `clip(S(s,z,0,1), -1, 1)` in one network evaluation. With action chunking the output covers the full chunk. [Shortcut Models](https://arxiv.org/abs/2410.12557)

## Actor training and loss balance

With `K=agent.flow_steps` and `δ=1/K`, draw a recorded action `a` and Gaussian `z`. Use `x=(1−t)z+ta`, with `t` uniform on the grid from `0` through `1−h` at spacing `h`. The default `K=8` gives `h ∈ {1/8, 1/4, 1/2, 1}`.

- **Smallest step.** For `h=δ`, let `y=S(s,x,t,δ)`. Minimize `−mean_j Q_j(s,y,t+δ) + (alpha/δ) MSE(y, x+δ(a−z))`. The actor differentiates through `y` while holding the critic weights fixed. MSE averages over action coordinates, including all coordinates of a chunk.
- **Larger steps.** Sample equally among the larger dyadic durations. Starting at `(x,t)`, apply the EMA actor twice, each time advancing by `h/2`. Detach the final endpoint and regress the online actor's `S(s,x,t,h)` onto it using position MSE. For `h=1`, this directly trains the policy used during evaluation.

By default the actor loss is `0.75 L_small + 0.25 shortcut_weight L_large`. The larger share of local examples anchors learning to replay actions and the critic. The remaining examples teach longer shortcuts using the current teacher. `shortcut_weight=1` assigns each large-step example its raw endpoint MSE. `actor_ema=0.999` is the fraction of the previous teacher retained after an actor update. The empirical/bootstrap split and EMA retention follow the shortcut paper. The critic term, replay-action anchor and task weights follow the local design. [Shortcut Models, §3 and Appendix B](https://arxiv.org/html/2410.12557v3)

`agent.alpha` is the literal coefficient in `alpha/δ`. Since `y=x+δv`, the position penalty equals `alpha·δ·MSE(v,a−z)`. FIN's local actor tradeoff uses `alpha_FIN·MSE(v,a−z) − Q`. We therefore chose `alpha=8·alpha_FIN` for the default eight-step grid. This matches the coefficient on velocity error for the same local step. A larger `alpha` pulls the smallest step more strongly toward replay actions. Increasing `shortcut_weight` increases the teacher-fitting gradient without changing the relative coefficients of Q and replay anchoring within the smallest step. Changing `flow_steps` changes `δ`; to preserve the same velocity penalty, multiply alpha by `K_new/K_old`.

The training metrics `actor/weighted_position_penalty` and `actor/local_q` give the two parts of the smallest-step objective. `actor/consistency_mse` measures coarse endpoint error. `actor/weighted_small` and `actor/weighted_consistency` report both contributions after applying the mixture weights.

| Exact OGBench profile | `agent.alpha` | Effective velocity penalty at `K=8` |
|---|---:|---:|
| AntMaze large or giant | 0.8 | 0.1 |
| HumanoidMaze medium or large | 2.4 | 0.3 |
| Scene play | 24 | 3 |
| Cube double play | 80 | 10 |
| Cube triple play, Cube quadruple play 100M, Puzzle 3x3 play, Puzzle 4x4 play 100M | 8 | 1 |
| Fallback, including PointMaze and toys | 8 | 1 |

The discount and pessimism coefficient `rho` follow FIN on matched datasets. The general defaults are `0.99` and `0.5`. The table gives initial settings chosen by algebraic transfer. No benchmark return measurements were used to select them. [FIN task profiles](fin.md)

## Critic and architecture

The critic learns FIN's cross-transition inner-value TD loss. It samples a continuous `t`, starts from the replay action at time one, and integrates the **current actor's minimum-step velocity** backward to `t`. At the successor observation it independently samples `t′=k/K`, `k∈{0,…,K−1}`, and advances a fresh Gaussian by the current actor's minimum-step ODE or SDE chain. Both latent constructions are detached. Native critic learning bootstraps from the target ensemble's `mean − rho·std`, multiplied by the recorded mask and discount. The full-span online shortcut serves as the deployed policy. [FIN critic and integrators](fin.md)

The actor and twin critic use four 512-unit hidden layers, critic LayerNorm, Adam at `3e-4`, batch size 256 and critic target rate `0.005`. These widths and the twin critic follow the repository's FQL setup. The critic also takes flow time and the actor takes step duration. [FQL configuration](../configs/methods/fql.json)

```bash
python -m doublemdp config --agent shourcut \
  --task ogbench:scene-play-singletask-task2-v0 --flat

bash scripts/sweep.sh --study ~/doublemdp_outputs/shourcut_balance \
  --tasks toy:navigation3d --agents shourcut --seeds 0 1 \
  --action-chunk-length 5 --steps 100000 \
  --grid 'agent.shortcut_weight=[0.5,1,2]' --gpus auto
```

Use `--agent-set shourcut:agent.bootstrap_chain=ode` for an ODE bootstrap, or `sde` for the default. The existing `agent.bootstrap_chain` grid selects FIN variants. Explicit overrides of `agent.alpha`, `agent.shortcut_weight`, `agent.small_step_fraction`, and `agent.actor_ema` are recorded in the resolved run configuration.

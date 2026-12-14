# FIN: flow inner value

FIN is a custom FBRAC variant with a time-conditioned critic and a local actor
improvement step. It inherits FBRAC's architecture and uses RQL's task-specific
`alpha` for its local actor update, with a general fallback of `alpha=1`;
the critic additionally receives one scalar flow-time input. It has no claimed
published benchmark score or equivalence to a published algorithm.

## Cross-transition inner-value learning

For a dataset transition `(s, a, r, s_next)`, draw continuous uniform `t` in
`[0,1)`. Construct the current critic input by reversing the **current online
actor** ODE from the dataset action at time 1, following RQL's reverse Euler
construction. With `F=flow_steps`, each transition takes F steps:

```text
x = a; u = 1; delta_reverse = (1 − t) / F
repeat F times:
    x = x − delta_reverse v_actor(s, x, u)
    u = u − delta_reverse
x_t = stopgrad(x)
```

The reverse trajectory is unclipped and receives no critic gradient. FIN keeps
its continuous time distribution rather than RQL's mixture of continuous and
discrete times. For an action chunk, `a` is the full flattened chunk, and the
ordinary sequence sampler supplies its cumulative return and discount.

Independently draw `k` uniformly from `{0,...,F−1}`, where `F=flow_steps`, and
initialize `x'_0` from Gaussian noise. Integrate the **current online actor**
conditioned on `s_next` to `t'=k/F`. The next critic input is the actual policy
chain state `(s_next, x'_k, t')`; it is not a fresh flow-matching interpolation
of a completed policy action. Initial noise, stopping time, and SDE increments
use independent random keys. The entire bootstrap construction is detached.

With critic heads `Q_j`, the native target and loss are

```text
y = stopgrad(R_H + gamma^H mask [mean_j Q_target,j(s_next, x'_k, t')
                                − rho std_j Q_target,j(s_next, x'_k, t')])
L_critic = mean(valid · (Q_j(s, x_t, t) − y)^2)
```

The current and next times are independent. Current time is continuous;
bootstrap time uses the discrete grid selected for Adjointer. FIN keeps
FBRAC's squared loss, ensemble reduction, and critic EMA update convention.
It does not import RQL's expectile objective or EMA actor.

## Local actor improvement

Use an independent flow-matching sample `(z, a, t)`, with forward interpolation
`x_t=(1−t)z+t a` and target velocity `a−z`. This actor input remains a
flow-matching sample. Define one local Euler step

```text
delta = min(1/F, 1−t)
x_plus = x_t + delta v_actor(s, x_t, t)
t_plus = t + delta
L_actor = mean(valid · mean_action_dims((v_actor(s, x_t, t) − (a−z))^2))
          − mean(valid · mean_j Q_j(s, x_plus, t_plus)) / alpha
```

The critic weights are fixed for actor differentiation, while gradients flow
through `x_plus` to the actor. This follows RQL/Adjointer's local value-based
actor update, with FBRAC's released loss scaling `L_FM − Q/alpha`. It replaces
FBRAC's backpropagation through the full action-generation chain. Neither the
local critic query nor intermediate bootstrap states are clipped.

## Bootstrap ODE or SDE

`agent.bootstrap_chain` selects only the next-state bootstrap construction:

| Value | One step with `h=1/F` |
|---|---|
| `ode` | `x += h v(s_next,x,t)` |
| `sde` (default) | `x += h [2v(s_next,x,t)−x/(t+h)] + sqrt(h) sqrt(2(1−t+h)/(t+h)) noise` |

The SDE is the regularized QAM Euler–Maruyama construction already used by
[Adjointer](adjointer.md), using the current FIN actor. Bootstrap stops exclude
time 1, so the final interval is normally unnecessary. If `best_of_n>1`, FIN
completes candidate trajectories, ranks their clipped endpoint actions with
the online critic at time 1, and uses the intermediate state of that same
selected trajectory. SDE trajectories use QAM's final ODE interval for this
endpoint selection. Prefix and endpoint integrations share their Brownian keys.

Deployment retains FBRAC's full ODE flow, final action clipping, and optional
best-of-N selection. Thus switching `bootstrap_chain` does not silently change
the evaluation sampler. Endpoint queries use `Q(s,a,1)`, including candidate
ranking and the fixed-batch squared Bellman diagnostic.

## Configuration and use

FIN retains [FBRAC](fbrac.md) settings except for `alpha`: matched task profiles
take RQL's alpha directly through `task_parameter_sources` in the method config.
This transfers RQL's relative task scaling to FIN's local actor improvement;
it is a chosen FIN default, not a published or independently tuned FIN result.
General defaults are four 512-unit hidden layers, critic LayerNorm, 10 critic
heads, `rho=0.5`, learning rate `0.0003`, batch size 256, discount `0.99`,
critic target update rate `0.005`, 10 flow steps, `best_of_n=1`, and `alpha=1`.
Across the 50 registered task profiles, FBRAC and RQL's shared non-alpha
hyperparameters already agree. Discount, chunk horizon, pessimism, architecture,
optimizer, and flow-step settings are preserved. In particular, unmatched tasks
keep FIN's existing `rho=0.5` even though RQL's fallback is `rho=0`.

| Task family (all registered task IDs) | FIN alpha |
|---|---:|
| AntMaze large / giant | 0.1 |
| HumanoidMaze medium / large | 0.3 |
| Scene | 3 |
| Cube double | 10 |
| Cube triple / quadruple | 1 |
| Puzzle 3x3 / 4x4 | 1 |
| Unmatched tasks, including PointMaze and toys | 1 |

Cube quadruple and Puzzle 4x4 source profiles require their `100m` dataset IDs;
the ordinary smaller releases keep the fallback settings.

Explicit settings still take precedence, e.g. `--agent-set fin:agent.alpha=2`.
Resolved provenance identifies RQL as the source of the task alpha. Existing
saved run configurations/checkpoints retain their original values; these defaults
apply when resolving new configurations.

```bash
python -m doublemdp config --agent fin --task toy:navigation3d --flat

# Compare the two bootstrap chains using the usual backend-aware launcher.
bash scripts/sweep.sh --study ~/doublemdp_outputs/fin_chains \
  --tasks toy:navigation3d --agents fin --seeds 0 1 \
  --steps 100000 --action-chunk-length 5 \
  --grid 'agent.bootstrap_chain=["ode","sde"]' --gpus auto
```

The common action-chunk port, image encoders, checkpoint/resume, reporting,
fixed-batch diagnostics, and `agent.target_learning.mode` switches use the
existing workflow. Target-learning variants operate on the same inner states
and preserve the selected ODE/SDE bootstrap construction. `native` retains the
FIN loss above; the other target modes are additional experimental adaptations.
All resolved settings and random/optimizer states are saved with the run.

The reverse-ODE version is recorded as `custom_fbrac_reverse_inner_td_v2`.
Use a new study for these runs: checkpoints from the earlier forward-noising
version have a different source identity and cannot resume with this version.

## Pointmaze value heatmaps

FIN automatically produces three spatial heatmaps at each evaluation on
state-based OGBench `pointmaze-*` tasks. Pointmaze observations and primitive
actions are two-dimensional. Each traversable map position supplies the state
`s=(x,y)`; the color is the current inner critic's ensemble mean, averaged over
sampled policy trajectories:

```text
V_k(s) = mean_samples mean_critics Q(s, a^k, k)
k = 0, 0.5, 1
```

Here `k` is FIN's flow time: zero is Gaussian noise and one is the generated
action. The current actor's deployed ODE defines the trajectory, including its
configured flow steps and best-of-N endpoint selection. The same selected
trajectory is used at all three times. Intermediate actions remain unclipped;
the time-one action is clipped as in deployment. With action chunking, the
critic receives the full flattened chunk at each time. Changing the training
bootstrap's `agent.bootstrap_chain` does not change these deployed-policy maps.

Each heatmap also overlays red arrows for the action-value gradient:

```text
g_k(s) = mean_samples [d(mean_critics Q(s, a^k, k)) / d a^k][:2]
```

The state, time, and other action coordinates are held fixed. For chunks, the
two displayed coordinates belong to the first primitive action. The derivative
is taken directly through the critic at the sampled latent, including the
clipped endpoint at `k=1`; it excludes policy-generator and clipping Jacobians.
It is the local action-value gradient rather than a spatial map derivative.
All three maps share a linear arrow scale within each checkpoint, so relative
gradient magnitudes are preserved. The scale can vary across checkpoints.
It is set by the 95th percentile of nonzero gradient norms, without clipping
larger arrows.

Maps use the environment's actual wall layout and world coordinates, mask
obstacles, and mark the goal. Goal-conditioned policies use the first fixed
evaluation episode's goal throughout the map; frame stacking and fitted
observation normalization follow the evaluation observation contract. The
diagnostic does not step the simulator to estimate values.

The default is a 64-by-64 grid with eight independent policy samples at each
position, processed in batches of 128 positions. Initial Gaussian draws are
shared across the three times and evaluation checkpoints to make changes in
the learned values easier to compare. The diagnostic uses its own random key
and does not advance the training or rollout random streams.

```text
<run>/visualization/pointmaze/
  index.html
  step_000100000/
    index.html
    k_0.png
    k_0.5.png
    k_1.png
    values.npz
    metadata.json
```

All three heatmaps at a checkpoint share a color scale. Numeric plot inputs,
sampling settings, state/goal conditioning, and checkpoint references are saved
alongside the images. `values.npz` includes full per-draw `action_gradients`
with axes `[time, free_point, draw, action_coordinate]`, and the two-dimensional
mean `gradients` and `gradient_se` grids with axes `[time, y, x, 2]` (NaNs at
excluded points). Configure the feature through the unified CLI:

```bash
bash scripts/sweep.sh --study ~/doublemdp_outputs/fin_pointmaze \
  --tasks ogbench:pointmaze-medium-navigate-singletask-task1-v0 \
  --agents fin --seeds 0 1 --steps 100000 --eval-interval 10000 \
  --set visualization.pointmaze.resolution=64 \
  --set visualization.pointmaze.samples=8 --gpus auto
```

Additional keys are `visualization.pointmaze.batch_size` (default 128),
`visualization.pointmaze.seed` (defaults to `evaluation_seed`), and
`visualization.pointmaze.enabled` (default `true`). Set `samples=1` to show one
sampled trajectory per position. Arrows default to
`visualization.pointmaze.gradient_arrows=true` and
`visualization.pointmaze.gradient_stride=1`. A larger stride thins only the
display; gradients are still saved for every free point. Set
`gradient_arrows=false` to hide arrows. New evaluation plots include this
overlay; existing PNGs are not regenerated automatically.

The same pointmaze visualization is available
for Q-Flow and RQL with their own inner-value networks and deployed policies;
see [usage](usage.md). Other environments do not generate these maps.

The construction reuses the FBRAC flow architecture from
[Q-learning with Adjoint Matching](https://arxiv.org/pdf/2601.14234), its
[released FBRAC code](https://github.com/ColinQiyangLi/qam/blob/2726d767c9a0a7a46d49693f0391f73dc2cf58ac/agents/fbrac.py),
and the local update style of [RQL](https://arxiv.org/pdf/2606.17551).

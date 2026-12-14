# What the PointMaze actor gradients show

At each evaluation on a state-based OGBench `pointmaze-*` task, open
`<run>/visualization/pointmaze/actor_update/index.html` or use the link in the run's top-level PointMaze gallery to see how the critic
guides the actor at different maze positions. Each image title identifies the
action-generation step. Color gives the scalar value used by the actor
objective. The red arrow shows the corresponding critic signal in the action
coordinates specified below. With action chunks, the arrow shows the first
primitive action's two coordinates. For example, FBRAC arrows show how changing
the actor's velocity at the labeled step would change its final action value.

`<run>/visualization/pointmaze/index.html` also contains the existing FIN,
RQL and Q-Flow policy plots. Those follow the deployed policy at
`k = 0, 0.5, 1` and take the direct derivative of its inner critic with respect
to each sampled action. The actor-update gallery follows the training objective
and uses its actor, critic, input distribution, clipping and supported times.
For example, RQL deploys an EMA actor but trains its online actor against an
inner value one Euler step ahead.

## How to read a panel

The background and vectors are averages over diagnostic draws at a fixed
state. For a differentiable value objective, the vector is the ascent
derivative with respect to the indicated output or latent, before parameter
backpropagation and optimizer updates. For a matching loss, the arrow is the
change in the output's ascent direction supplied by the critic in that loss.
The Q-Flow, QAM and QSM archives also record the critic-induced shift of the regression target as
`target_corrections`. The sign and units follow the predicted quantity, such
as velocity or diffusion noise. Imitation,
distillation, consistency and behavior penalties can also influence the actual
update. The maze axes locate the state. Arrows use action coordinates and can
point in a different direction from the spatial slope of the background.

The field uses checkpoint weights and fixed diagnostic samples. It describes
what the current actor objective would receive on those inputs. For delayed
actor updates, including ReBRAC, an evaluation at a critic-only step still
shows the signal available for the next eligible actor update. The diagnostic
uses the policy critic selected by each run's configured target-learning mode.

## Flow agents

Here `F` is the number of flow steps, `z` is Gaussian noise and `a` is a local
replay action or joint chunk. `Q̄` denotes the actor loss's ensemble mean and
`D` is the action dimension after flattening the full chunk. An
arrow labeled as a velocity is in the units of the predicted velocity.

| Registered agent | Background | Arrow and displayed steps |
|---|---|---|
| `fbrac` | Terminal online Q̄ on one unranked actor-training ODE trajectory, after clipping. The same endpoint colors each panel. | BPTT through the rest of the trajectory and terminal clip. For Euler node `i`, the velocity signal is `∂(Q̄/alpha)/∂v_i = (1/F) ∂(Q̄/alpha)/∂x_(i+1)`. Panels use first, middle and last emitting steps. The archive also contains gradients at their input latents. |
| `fin` | Online inner Q̄ at the one-step endpoint `y=x_t+dt·v` and arrival time. | Velocity signal `(dt/alpha) ∇y Q̄` on `x_t=(1−t)z+t·a`. Here `dt=min(1/F,1−t)`. FIN's ODE/SDE bootstrap choice trains the critic and influences the learned field. |
| `rql`, `adjointer` | Online inner value at the same one-step endpoint, using the online actor's modal velocity. | `dt ∇y V̄`. For these agents `alpha` weights BC. Adjointer's SDE changes its critic target. Both agents use the same local actor objective. |
| `shourcut` | Online inner Q̄ after the minimum dyadic step. | `small_step_fraction · (1/F) · ∇y Q̄` in the predicted minimum-step velocity. Larger shortcut steps train on detached teacher endpoints. |
| `fql`, `fac` | Online Q̄ on the clipped one-step student's generated action. | One panel shows the derivative through the clip with respect to the **raw student output**. Optional `normalize_q_loss` divides by detached mean absolute Q̄. The teacher and BC modules supply other losses. FAC evaluates this objective in its actor–critic phase after behavior pretraining and density preparation. |
| `qflow` (standard and advanced) | Online time-conditioned inner Q̄ at `x_t=(1−t)z+t·a`, using the configured time embedding. | Let `c = ∇x Q̄/(guidance_lambda+1e−8)`. The velocity target is `a−z+c`. The mean squared loss gives an arrow of `2c/D` at the velocity prediction. The slices `t=0,0.5,1` include boundary values of the continuous objective. |
| `qam` | Endpoint mean Q on a sampled adjoint-matching training path, with the configured critic and endpoint clipping. That endpoint colors every panel. | Native backward slow-drift adjoint from `−inv_temp ∇Q̄`. The fast-velocity arrow at node `i` is `−4 adj_i`. The velocity target shift is `−(sigma_i²/2) adj_i`, relative to the slow velocity in non-residual mode. Panels use actual SDE nodes `0, floor(F/2), F−1` divided by `F`. Zero inverse temperature disables the field. |

For the local FIN, RQL and Adjointer objectives, panels label the departure and
arrival times. The nominal departures are zero, one half and the last full-step
start. Shourcut uses grid-aligned departures. The last local panel queries the
value at the clean-time endpoint. Duplicate times on short schedules appear
once. The public QAM adapter trains the slow and fast fields with its one-step student and edit heads disabled. A multi-step chain can share a terminal background across all panels
while transporting a different vector to each step.

## Deterministic and diffusion agents

For the DDPM objectives, training time counts down toward the clean action.
Panel labels identify the native timestep or generation node. Forward-noised
replay probes use `x_t = sqrt(alpha_hat_t) a + sqrt(1−alpha_hat_t) z`.

| Registered agent | Background | Arrow and displayed steps |
|---|---|---|
| `rebrac` | Minimum online Q at the deterministic actor output. | One generated-action panel, `∇a min Q`, divided by detached mean absolute minimum Q when `normalize_q` is enabled. |
| `diffusion_ql` | The selected online Q head at the final generated action. A fixed diagnostic seed selects the actor-loss head. | BPTT through the remaining DDPM sampler at first, middle and final action nodes. Head choice, clipping, `eta`, and the detached mean absolute other-head Q follow the actor objective. The endpoint arrow is in final action coordinates. |
| `dac` | Soft/hard guidance uses mean policy-critic Q at forward-noised replay actions. Denoised guidance uses the generated endpoint Q. | Soft/hard arrows show ascent on the **predicted noise**, `−w ∇x Q̄ / (D · (mean_abs_replay_Q + 1e−6))`. Soft guidance uses `w=sqrt(1−alpha_hat_t)` and hard guidance uses `w=1`. With disabled soft/hard guidance the actor has no value field. Denoised guidance uses BPTT through the configured DDPM/DDIM actor decoder. |
| `qsm_offline_port` | Mean configured policy critic at forward-noised replay actions. | For signed **predicted-noise** target `c=−inv_temp ∇x Q̄`, the arrow is `2c/D`. BC contributes a separate gradient. Panels use actual indices `T, max(1,floor(T/2)), 1`, with generation progress `1−t/T`. Training ends this objective at index 1. Zero inverse temperature disables the field. |
| `bdpo` | Successor inner value after one sampled denoising step from noised replay, or `Q0` for the last transition. Samples are averaged within each head before the configured ensemble reduction. | Gradient with respect to a common displacement of the sampled one-step outputs. The archived action is their average. The value term becomes eligible after behavior pretraining and the RL actor warmup. The actor also uses a separate behavior penalty. |

## Agents without an action-value gradient in their actor update

| Registered agent | Actor training |
|---|---|
| `bc` | Fits replay actions directly. There is no learned critic. |
| `iql` | Weights replay log likelihood by a detached advantage. The scalar weight depends on value, while the action-space derivative comes from policy likelihood. |
| `idql` | Fits a diffusion behavior model with noise regression. The policy uses critic scores to select among generated actions. |
| `ifql` | Fits a behavior flow. The policy ranks flow-generated candidates using its critic. |
| `mvp` | Fits replay mean velocity and instantaneous velocity consistency. Value enters candidate selection. |

These five agents produce no actor-update gallery. A single-output agent such
as ReBRAC has one meaningful panel. When Diffusion-QL has `eta=0`, its value term is inactive and the gallery is skipped. Each active stochastic multi-step objective uses
up to three distinct slices from its supported schedule.

## Sampling, outputs and configuration

Only collision-free grid points enter the statistics. The grid stays in
physical maze coordinates and model observations receive their normal
evaluation preprocessing. Goal-conditioned runs hold the evaluation goal
fixed. Objectives that need replay use actions from nearby training states in
physical `(x,y)`, selected from a fixed, seeded pool. For chunk length `H`,
eligible anchors contain all `H` real actions in one episode. The spatial
match approximates the conditional replay distribution at a grid point.

When training divides its value term by a detached batch statistic, the map
computes that scalar over the diagnostic grid and draws as a whole. The
denominator is recorded with the checkpoint. A zero denominator in an objective
with no stabilizing offset leaves the normalized signal undefined. The
evaluation records that status and skips the actor plot for that checkpoint.
Colors remain in the critic's value units. A shared color scale and a shared arrow scale apply across a
checkpoint's panels. Arrow lengths across checkpoints or different actor
objectives need to be read against their own scale and units.

Each `actor_update/step_XXXXXXXXX/` holds `index.html`, `panel_0.png` and any
additional numbered panels, `metadata.json` and `values.npz`. The metadata
identifies the panel times, critic and arrow meaning. The numeric archive
includes the free-space mask, per-draw `q_samples` and `action_gradients`,
and spatial averages (`values`, `gradients`). Replay-based probes save
`replay_indices`, `replay_xy`, `replay_distances` and the matched actions,
so the proximity of supporting data can be checked. Spatial maps index `[panel, y, x]`,
with two trailing vector coordinates for arrows. Per-draw action arrays index
`[panel, free point, draw, joint action coordinate]`.

```bash
bash scripts/sweep.sh --study ~/doublemdp_outputs/pointmaze_actor \
  --tasks ogbench:pointmaze-medium-navigate-singletask-task1-v0 \
  --agents fbrac fin qflow --seeds 0 --steps 100000 --eval-interval 5000 \
  --set visualization.pointmaze.actor_updates=true \
  --set visualization.pointmaze.samples=8 \
  --set visualization.pointmaze.replay_pool_size=4096 --gpus auto
```

`visualization.pointmaze.actor_updates` defaults to `true`. Set it to `false`
to disable the actor-update gallery only. `visualization.pointmaze.enabled=false`
disables both galleries. Shared options in the same namespace control
`resolution` (64), `samples` (8), `batch_size` (128), `seed` (the evaluation
seed), `gradient_arrows` (true) and `gradient_stride` (1). The replay pool
defaults to 4096 samples. Arrow visibility and stride affect rendering. The
numeric archive retains every computed free-point vector.

In a mixed-task or mixed-agent sweep, the same `--set visualization.pointmaze.*`
flags can be supplied once. Only eligible PointMaze jobs use them.

# Q-Flow distillation agents: FM_DMD, Local_DMD, Paired_DMD, Direct_QFlow_DMD

`--agents fm_dmd local_dmd paired_dmd direct_qflow_dmd` select four custom offline agents. Each trains a multi-step Q-Flow teacher and a one-step generator. At evaluation the generator runs once per decision on Gaussian `z`. Its clipped output is deployed with no solver, critic, score model or candidates. The four agents follow design notes 01–04. No published code or scores exist for them.

| Agent | Design note | Teacher value learning | Student target | Next-state bootstrap |
|---|---|---|---|---|
| [`fm_dmd`](#fm_dmd) | 01. Flow-map value DMD | Q-Flow: separate Q and U, full rollouts | Behavior score tilted by `∇U/α` | Full K-step teacher rollout |
| [`local_dmd`](#local_dmd) | 02. Local DMD with full Q-Flow targets | Q-Flow: separate Q and U, full rollouts | One teacher step from the student's marginal | Full K-step teacher rollout |
| [`paired_dmd`](#paired_dmd) | 03. Local DMD with a corrected bootstrap | Q-Flow: separate Q and U, full suffix rollouts | As `local_dmd` | Student plug-in plus paired correction (P5) |
| [`direct_qflow_dmd`](#direct_qflow_dmd) | 04. Direct Bellman learning with local Q-Flow DMD | One time-conditioned U with `Q = U_K`, logged-bridge correction (A2) | As `local_dmd` | P5 |

## Shared conventions

Time runs from noise to action. With `K = flow_steps = 10` and `t_i = i/K`, one teacher step is `T_i(s,x) = P_{i+1}(x + v(s,x,t_i)/K)`, where `P_i` clips to `[−1,1]` only at `i = K`. `L_i = T_{K−1}∘…∘T_i` is the rest of the teacher rollout, and the teacher policy is `L_0(s,z)`. A logged bridge is `X_i = (1−t_i)ε + t_i a`.

The generator is one time-conditioned network `g(s,z,t)`:

`G_i(s,z) = P_i((1−t_i)z + t_i g(s,z,t_i))`.

So `G_0 = z` exactly, and deployment is `G_K(s,z) = clip(g(s,z,1), −1, 1)`, one network call. `fm_dmd` uses only `G_K`. The other three also train the interior `G_i`.

The distillation state `c` is `s′` on continuing rows and `s` on terminal rows. Every label and the local pair are computed from the networks before the update.

## The Q-Flow teacher (`fm_dmd`, `local_dmd`, `paired_dmd`)

These three agents train the repository's `qflow` agent (`actor_loss_type='grad'`) unchanged inside their own update. The teacher has the same networks, losses, single Adam step over Q, U and v, target updates and random-key splits. `tests/agents/test_qflow_dmd.py` starts `local_dmd` and `QFlowAgent` from equal weights and keys and checks that their teacher parameters agree after three updates. The losses are:

| Network | Objective |
|---|---|
| Q (`critic`, 2 replicas) | `(Q(s,a) − sg[R + Γ Q̄(s′, L_0(s′,z_b))])²`, with Q̄ aggregated by `q_agg` |
| U (`tc_critic`, 16 Fourier time features) | At `t ~ U[0,1]` on the logged bridge, regress the `q_agg` of U's replicas on `Q̄(s, clip(x_1))`, where `x_1` continues Euler steps of size `min(1−t, 1/K)` from `X_t` |
| v (`actor_bc_flow`) | `‖v(s,X_t,t) − sg[a − ε + ∇ₓU(s,X_t,t)/λ]‖²` |

The design notes describe this teacher on the grid `t_i` with a per-replica inner loss. The agents keep Q-Flow's continuous time and aggregated inner loss instead, so that their teacher is the tuned Q-Flow baseline with its per-task `guidance_lambda` and `q_agg`. Q-Flow's `target_update` averages toward the online weights from before the step, and the copy keeps that one-step lag.

In `fm_dmd` and `local_dmd` the student never enters a critic target.

<a id="fm_dmd"></a>

## 01. FM_DMD

| Step | Objective |
|---|---|
| Behavior noise, first `behavior_pretrain_steps` updates | `‖n_μ(s, t_i a + (1−t_i)ξ_D, t_i) − ξ_D‖²` at `i ~ U{1..K−1}`; then frozen |
| Student noise | `‖n_q(c, sg y_G, t_i) − ξ_G‖²`, `y_G = t_i G_K(c,z) + (1−t_i)ξ_G` |
| Generator, every `actor_interval`-th update | Minimize `mean(y_Gᵀ sg d)` with `d = (n_μ − n_q)/(1−t_i) − ∇ₓU(c,y_G,t_i)/α` |

With `S = −n/(1−t_i)`, `d = S_q − S_μ − ∇U/α` is the reverse-KL direction toward the proxy `μ_i exp(U_i/α)`. All three terms are evaluated at the same detached point. U is the pre-update online `tc_critic`, its replica mean. The live `y_G` supplies the factor `t_i` through the chain rule. At the first update after pretraining, `n_q` is copied from `n_μ` and gets a fresh Adam state. Controlled sweeps set `behavior_pretrain_steps` to one fifth of `--steps`, and the teacher trains throughout. `accounting/behavior_updates` and `accounting/actor_updates` count the two phases.

<a id="local_dmd"></a>

## 02. Local_DMD

For `J ~ U{0..K−1}` per row and one seed `z`, the agent forms `A = T_J(c, G_J(c,z))` and `B = G_{J+1}(c,z)`. Both are detached and both live at `t_{J+1}`. Independent blur gives `y± = sg[A or B] + σξ±`, with `σ = blur_sigma`.

| Step | Objective |
|---|---|
| Teacher | Q-Flow, as above |
| Noise predictors `n₊` (`score_teacher`), `n₋` (`score_student`) | `‖n₊(c,y₊,t_{J+1}) − ξ₊‖² + ‖n₋(c,y₋,t_{J+1}) − ξ₋‖²` |
| Generator, every `actor_interval`-th update | Minimize `mean(B_liveᵀ d)`, `d = sg[(n₊(y₋) − n₋(y₋))/σ]` |

`d = S₋ − S₊` at the noisy student point `y₋` is the gradient of `KL(C_σ q_{J+1} ‖ C_σ ν_{J+1})` with respect to the student sample. The generator update uses the updated noise predictors and recomputes `B_live` from the original `z` and `J`. If every local KL is zero, then `q_i = p_i` at every `i` by induction from `G_0 = z`.

<a id="paired_dmd"></a>

## 03. Paired_DMD

Paired_DMD is `local_dmd` with one change: Q's Bellman target. It reuses the pair at `c = s′`:

`Y_K = R + Γ (Q̄(s′, G_K(s′,z_b)) + K[Ū_{J+1}(s′,A) − Ū_{J+1}(s′,B)])`  (P5)

Here `z_b` is independent of `(J,z)`. `Ū_i` is the target `tc_critic` at `t_i` for `i < K` and `Q̄` at `K`. Both are aggregated by `q_agg`. Blur and scores do not enter the target. In expectation over `J` and the seeds, the correction turns the student's plug-in value into the full rollout value `Q̄(L_0(z_b))` when `Ū` is exact. `bootstrap/plugin`, `bootstrap/correction` and `bootstrap/correction_std` are logged. U's suffix rollouts and the velocity loss are unchanged.

<a id="direct_qflow_dmd"></a>

## 04. Direct_QFlow_DMD

One time-conditioned value `U(s,x,t_i)` with two replicas, 16 Fourier features and a Polyak target serves every time. `Q(s,a) = U_K(s,a)`. There is no clean critic and no suffix rollout. Two detached labels need two teacher steps per row:

- P5 at `s′`, as in `paired_dmd`, with `Ū_K` as `Q̄`.
- A2 at `s`: `Y_k = Y_K + (K−k)[Ū_{I+1}(s, T_I(s,X_I)) − Ū_{I+1}(s, X_{I+1})]`, where `k ~ U{0..K−1}` and `I ~ U{k..K−1}`. `X_k`, `X_I` and `X_{I+1}` share one logged action and one bridge seed. The correction lies outside `Γ`, so terminal rows keep it.

U regresses `U_K(s,a)` on `Y_K` and `U_k(s,X_k)` on `Y_k` as one `2N` batch, with each replica fitted to the same label. The velocity regresses on `a − ε + ∇ₓU_k(s,X_k)/λ` at the grid point `X_k`, using the pre-update U. The target value takes a Polyak step after the update. Local distillation is as in `local_dmd`. The harness's Bellman diagnostic reads `U_K`.

## Implementation choices

| Choice | Setting |
|---|---|
| Networks | Q-Flow's: `Value` and `TimeConditionedCritic` for scalars, with LayerNorm; `ActorVectorField` with a scalar time input for v, g and the noise predictors. Four 512-unit GELU layers |
| Optimizers | Adam `3e-4`, one state per group: teacher (Q, U and v jointly, as in Q-Flow), noise predictors, generator. FM_DMD has separate states for `n_μ` and `n_q`. Direct_QFlow_DMD has separate states for U and v. Adam is per parameter, so separate states change nothing for jointly summed losses |
| Generator schedule | One generator step per score update (`actor_interval=1`). The notes and [DMD2](https://arxiv.org/abs/2405.14867) prescribe 5, but the generator then trails a teacher that keeps moving (see Settings) |
| Noise-predictor start | `score_copy_init=true` (default): `n₋` starts as a copy of `n₊`, as DMD2 starts its fake score from the real one. With independent random starts, the initial difference `(n₊ − n₋)/σ` acts as a constant push. At `blur_sigma` 0.1 and 0.3 it drove every humanoidmaze generator to the action bounds within 3k updates |
| Local regression | `regression_weight=10` (default) adds `10·‖G_{J+1}(c,z) − sg A‖²` for the same seed to the generator loss. It is the local form of DMD's paired regression, which the notes omit (weight 0). Its zero is `G_{J+1} = T_J∘G_J` at every `J`, so `G_K = L_0`. It does not move the reverse-KL optimum, but it removes reverse KL's mode collapse (see Settings) |
| Actor EMA | Off (`actor_ema=0`), as in the notes' primary comparison. A positive value deploys a Polyak average with rate `1 − actor_ema` |
| Diagnostics | `actor/saturation` is the share of raw `g(s,z,1)` coordinates with magnitude at least 1. `actor/mse` is the squared distance from the deployed action to the logged one. Score losses, surrogate values, guidance norms and bootstrap terms are logged per update |
| Chunking | With `--action-chunk-length H`, the shared SMDP port flattens `H×A` actions and bootstraps at `γ^H`. Native chunk mode and `agent.target_learning` variants are rejected |
| Images | Pixel observations use the per-network CNN port, with one encoder per network |

## Settings

`agent.guidance_lambda` and `agent.q_agg` set the teacher. All four agents take Q-Flow's per-task values: `q_agg` through `task_parameter_sources`, and `guidance_lambda` written per task with Q-Flow's provenance. The one exception is antsoccer. There, at H=5, the `qflow` teacher on task 2 scored 0, 20, 0 and 0% at λ = 0.5 (Q-Flow's value), 2, 10 and 30 (seed 0, 300k), and the same sweep confirmed Q-Flow's λ=2 on cube-double. The discount follows FQL, as for the other one-step agents:

| Domain | `guidance_lambda` | `q_agg` | Discount (before `^H`) |
|---|---|---|---|
| antmaze-medium, humanoidmaze | 1 | mean | 0.99 / 0.995 (humanoidmaze) |
| antsoccer-arena | 2 | mean | 0.995 |
| cube-double | 2 | mean | 0.99 |
| scene | 5 | mean | 0.99 |
| puzzle-3x3, puzzle-4x4 | 20 | min | 0.99 |

The student settings depart from the notes' starting values. Each change rests on a seed-0 screen under the final protocol (H=5; success over 30 episodes):

| Setting | Notes | Used | Evidence |
|---|---|---|---|
| `blur_sigma` (02–04) | 0.1 | 1.0 | At 0.1 every humanoidmaze generator saturated (all coordinates at the bounds) within 5–10k updates, because the direction divides score error by σ. At 0.3 it also saturated unless `n₋` started as a copy of `n₊`. At 1.0 none saturated. With regression on, Local_DMD at 1.0 matched or beat 0.3 at 200k: antmaze t2/t3 80/80 vs 77/67%, scene 77/63 vs 67/67%, puzzle-4x4 t3 23 vs 7% |
| `score_copy_init` (02–04) | off | on | See Noise-predictor start |
| `regression_weight` (02–04) | 0 | 10 | Without it the students collapsed onto a mode. On antmaze t2 at 110k, the energy distance from the student's actions to the teacher's was 3.6–5.3 (teacher-vs-teacher floor 0.09), and the action spread was 0.07 vs the teacher's 0.31. At 10 the distance fell to 0.39–0.45 by 40k. A weight of 100 gave the same distance and success within noise |
| `actor_interval` (all) | 5 | 1 | On scene t2 at 25k the energy distance to the teacher was 0.10 at 1 and 0.17–0.18 at 5. Summed success of Local_DMD over five tasks (antmaze t3, cube t2, puzzle-4x4 t3, scene t2/t3) at 50k, 100k and 150k was 431 and 467 at 1 (weights 10 and 100), and 314 and 317 at 5. Throughput was unchanged, because the host loop bounds it |
| `alpha` (01) | 1 | 3 | Summed success of FM_DMD at 100k and 150k (antmaze t3, cube t2, puzzle-4x4 t3, scene t2; 300k runs, so pretraining ends at 60k) was 23, 152, 240, 33 and 9 at α = 0.3, 1, 3, 10 and 30. At 0.3 the value term `‖∇U/α‖` was 0.9–3.4 times the score gap `‖S_q − S_μ‖`, and at 3 it was 0.1–0.9 times. At 10 and above, success fell to 0–23%. At 300k, α = 3 scored scene 73%, antmaze 57% and puzzle-4x4 t3 53%. Cube stayed at 0% for every α |

The teacher bounds what a student can reach. At 100k the Q-Flow teacher inside two Local_DMD runs scored 67% and 70% on scene t2, and their students 17% and 40%. The students still came within 0.10 energy distance of it (floor 0.03), at equal Q.

```bash
python -m doublemdp config --agent paired_dmd \
  --task ogbench:cube-double-play-singletask-task2-v0 --action-chunk-length 5 --flat

bash scripts/sweep.sh --study ~/doublemdp_outputs/qflow_dmd \
  --tasks ogbench:cube-double-play-singletask-task2-v0 \
  --agents fm_dmd local_dmd paired_dmd direct_qflow_dmd --seeds 0 1 2 --steps 500000 \
  --action-chunk-length 5 --gpus auto
```

[Q-Flow](https://arxiv.org/html/2605.13435v2#S4) · [DMD](https://arxiv.org/abs/2311.18828) · [DMD2](https://arxiv.org/abs/2405.14867) · [Diff-Instruct](https://arxiv.org/html/2305.18455v2#S3) · [CEP](https://arxiv.org/pdf/2304.12824)

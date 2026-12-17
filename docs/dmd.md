# Distribution-matching agents: CE_DMD, E_DMD, Direct_DMD

`--agents ce_dmd e_dmd direct_dmd` select three custom offline agents. Each trains a one-step actor `a=G(s,z)` by distribution matching distillation (DMD) toward the KL-regularized teacher `p(a|s) ∝ μ(a|s) exp(Q(s,a)/τ)`. At evaluation the actor runs once per decision on Gaussian `z`. The clipped output is deployed with no candidates and no critic ranking. The three agents differ in how they estimate the DMD direction `τ ∇_x log(p_t/q_t)` at noised student actions. They follow design notes A, B and C. No published code or scores exist for them.

| Agent | Design note | Networks | Estimate of the DMD direction | Targets |
|---|---|---|---|---|
| `ce_dmd` | A. Clean Q, intermediate energy | Q, V, U, S_β, S_ξ, G | `∇U + τ(S_β − S_ξ)` | Stochastic or deterministic |
| `e_dmd` | B. Energy and density-ratio classifier | V, U, D, G | `∇(U + τD)` | Deterministic; optional dual head |
| `direct_dmd` | C. Direct Bellman distribution matching | V, F, G | `∇F` | Deterministic; optional dual head |

## Shared setup

For an offline transition `(s,a,r,s′,d)`, `Y = r + γ(1−d) V̄(s′)`. With temperature `τ = agent.temperature`, maximizing `E_π Q − τ KL(π‖μ)` gives the soft backup `T V̄ = τ log E_μ exp(Q/τ)` and the teacher `p`. Data sit at `t=0` and noise at `t=1`. For the same `s`, `t ~ ρ = Uniform(t_min, t_max)` and independent Gaussians `z, ε_D, ε_G`, the agents form

`x_D = (1−t)a + tε_D`, `x_G = (1−t)G(s,z) + tε_G`.

The exponential regression `ℓ(h,y) = h + τ(exp((y−h)/τ) − 1)` has the conditional minimizer `h* = τ log E[exp(y/τ) | input]`. It is the Gumbel regression of XQL written in reward units.

## A. CE_DMD

The critic fits the conditional mean before any exponentiation. It therefore remains valid for stochastic transitions.

| Step | Objective |
|---|---|
| 1. Clean Q | `E (Q(s,a) − Y)²` |
| 2. Soft V and energy | `E ℓ(V(s), Q̂)` and `E ℓ(U(s,x_D,t), Q̂)`, with `Q̂` read from the updated, detached Q |
| Behavior score | `E ‖tS_β(x_D,t) + ε_D‖²`, during pretraining only; then frozen |
| 3. Student score | `E ‖tS_ξ(sg x_G,t) + ε_G‖²` |
| 4. Actor | `−E[x_Gᵀ sg(g)]`, `g = ∇_x U + τ(S_β − S_ξ)` at the same student samples, after steps 2–3 |

At the optimum, `g = τ∇_x log(p_t/q_t)`. The first `behavior_pretrain_steps` outer updates train only the behavior score, together with Q, V and U, which do not depend on it. Then the behavior score is frozen and the student score and actor train. Controlled sweeps set this phase to one fifth of `--steps`. Training logs count `behavior_updates` and `actor_updates` separately.

## B. E_DMD

| Step | Objective |
|---|---|
| 2. Energy and value | `E ℓ(U(s,x_D,t), Y)` and `E ℓ(V(s), Y)` |
| 3. Classifier | `−E log σ(D(x_D,t)) − E log σ(−D(sg x_G,t))`, real and student examples from the same states |
| 4. Actor | `−E[U(x_G,t) + τD(x_G,t)]` with the energy and classifier fixed |

The optima are `U_t = τ log(Z p_t/μ_t)` and `D_t = log(μ_t/q_t)`. Their sum `T V̄ + τ log(p_t/q_t)` has the DMD input gradient. As the student moves, only the classifier target changes. The energy and classifier do not share an encoder.

## C. Direct_DMD

One scalar `F(s,x,t)` fits the unnormalized teacher-to-student log ratio in reward units. With the student fixed, minimize `E ℓ_F`, where `ℓ_F = F(x_G,t) + τ(exp((Y − F(x_D,t))/τ) − 1)`. Its optimum is `F_t = T V̄ + τ log(p_t/q_t)`. The actor then minimizes `−E F(x_G,t)` through `x_G` with `F` fixed. `agent.value_backup` selects the state value:

- `pure_noise` (C1, default): `E ℓ(V(s), Y)`. At `t=1`, `F_1 = T V̄` for every actor.
- `intermediate` (C2): regress `V(s)` onto the detached `ℓ_F`, keeping its `−τ`. Both scalar outputs are recomputed after the ratio update, on an independently sampled batch. The target is `T V̄ − τ E_t KL(q_t‖p_t)`. The harness draws the second batch through the agent's `batch_requirements`, so C2 reads twice as many transitions per update.

Direct_DMD has no action value. Its fixed Bellman diagnostic is therefore skipped. E_DMD reports the diagnostic with `U(s,a,0)`, which equals `Q(s,a)` for deterministic targets. CE_DMD uses its clean Q.

## Stochastic targets

B and C exponentiate `Y` directly, so they require `Y = Q(s,a)` almost surely. OGBench and the toy tasks have deterministic transitions given an action or action chunk. Setting `agent.stochastic_dual=true` replaces every exponential TD term with its conditional dual

`τ exp((Q−H)/τ) = max_{w>0} E[w(Y − H − τ log w + τ) | s,a,x_D,t]`.

A positive head `w(s,a,x_D,t)` sees the action but not the outcome. It has one output per energy or ratio head and one for the state value, which it evaluates at `t=1` with `x=ε_D`. Each update first takes one ascent step on `w` and then one descent step on `H` with `w` fixed. The identity holds only for exact inner maximization.

## Implementation choices

These choices fill in details that the design notes leave open. They do not change any population optimum.

| Choice | Setting |
|---|---|
| Target value `V̄` | Polyak copy of V at the shared rate `tau=0.005`. `tau=1` recovers a hard refresh after every update |
| Update order | One Adam state per network group. Each outer update runs the listed steps in order with the updated outputs |
| Score parameterization | `S(s,x,t) = −ε̂(s,x,t)/t`. CE_DMD's score networks output the velocity `v̂` (`score_parameterization='velocity'`) and use `ε̂ = x + (1−t)v̂`, the flow-matching form of FQL's behavior flow. With the `'epsilon'` output, the pretrained behavior score sampled poorly (best-of-32 success 5% against 90% on scene task 3) |
| Exponential stabilizer | `exp(z)` is continued linearly above `z = exp_clip = 5`. This bounds per-sample gradients by `e⁵` |
| Direct_DMD's `F` fit | With the clip on `(Y−F_D)/τ`, the data term's slope stops at `e⁵`, while the student term's slope stays 1. Wherever `q_t/μ_t > e⁵`, `F_G → −∞` then lowers `L_F` without bound. A probe classifier on trained actors put more than 84% of student samples at `t ≤ 0.1` above `e⁵`, against at most 4% at `t ≥ 0.5`. `F` is therefore fitted with `τ·ELU((F_G−b)/τ) + τ·e^{min((Y−b)/τ, clip)}·exp_linear((b−F_D)/τ, 0)`, where `b = V(s)` is held fixed (`ratio_fit`). The clip then acts only on the advantage over `V`, which does not depend on `F`. The two slopes keep the ratio `e^{(Y′−F)/τ}` with `Y′ = min(Y, b+τ·clip)`, so the unique minimizer is `l_F`'s `τ·log(m_t/q_t)` for every ratio, and per-example slopes stay below `e⁵`. In a test on cube-double task 2 with τ=3, a trained actor was frozen and `F` refitted for 20k steps. At `t = 0.02`, the clipped loss ran `F_G−F_D` to −526, and its `∇ₓF` was 23 times the size of `τ∇ₓ log(μ_t/q_t)` at cosine 0.57. `ratio_fit` reached −44, 0.9 times the size, at cosine 0.80. `l_F` itself is still logged and is still the C2 target. The stochastic dual keeps `l_F`, because its optimal `w` grows with `Y−F_D` |
| Time distribution | `ρ = Uniform(t_min, t_max)`, by default `(0.02, 0.98)`. Some task families lower `t_max` (see Settings). Any range with `t_max > t_min > 0` keeps every `KL_t` optimum |
| Ensembles | Q, U and F have `num_qs=2` heads, combined as FQL's `q_agg`: their mean by default, or `'min'`. V, D and the scores have one |
| Architecture | Four 512-unit GELU layers. LayerNorm on scalar networks only. Adam `3e-4`, batch 256, discount 0.99 |
| Actor range | CE_DMD and E_DMD use `G(s,z) = tanh(g(s,z))` (`actor_squash='tanh'`). Without the bound, E_DMD's actor left `[−1,1]`, where `U` extrapolates upward and the saturated logistic `D` cannot hold it back. Direct_DMD uses a linear head (`'none'`) by default and tanh in manipulation (see Settings). Under the clipped `l_F`, tanh let `F(x_G)` run to about −4e6 and the saturated actor never returned. With `ratio_fit`, tanh still pinned the actor to the bounds at `temperature` 3 on puzzle-4x4 and on 1 of 2 antmaze seeds at 0.3. At 10 in manipulation it held, while the linear head drifted back down after 200k |
| Actor schedule | CE_DMD's actor starts after `behavior_pretrain_steps = steps // 5` and steps on every update. E_DMD and Direct_DMD start their actor at once and step on every `actor_interval=5`-th update. Their KL direction comes from a co-trained network (`D` or `F`) rather than a fixed behavior score. With one Adam step each, the actor overshot to the action bounds within about 1k updates, before that network could follow. Several critic updates per generator update is the two-time-scale rule of [DMD2](https://arxiv.org/abs/2405.14867), and it adds no compute. Neither gets a warm-up (`actor_warmup_steps=0`). During a warm-up, `D` learns to separate the data from the untrained actor and `F(x_G)` runs off. At release the actor then jumped to the action bounds. In 25 of 48 tuning runs with a warm-up, E_DMD's actor saturated at release, and in 8 of them the tanh actor never recovered. In 28 runs without a warm-up, none did |
| Time weight | Each actor example is weighted by `t^actor_time_power` (default 0, unweighted). Any positive weight keeps every `KL_t` optimum |
| Actor EMA | The deployed actor is a Polyak average of `G` with rate `1 − actor_ema = 0.001`. The DMD student keeps moving with the co-trained critic, and the average removed most evaluation-to-evaluation swings |
| Deployment | `clip(G(s,z), −1, 1)` with the EMA parameters, one network call |

The width, depth, LayerNorm placement, optimizer, batch size, discount, target rate and twin-head mean follow the repository's FQL and MVP settings. With `--action-chunk-length H`, every agent uses the shared SMDP port. A single flattened `H×A` action earns the discounted chunk reward and bootstraps at `γ^H`. Native chunk mode and the opt-in `agent.target_learning` variants are rejected, because these kernels define their own value objectives.

## Settings

`agent.temperature` is the main task-dependent parameter. It sets both the softness of the value backup and the weight of `KL(π‖μ)` against Q. A larger value keeps the actor closer to the data. The second is `agent.t_max`, the top of `ρ` for every time-conditioned loss. With `t_max=0.5`, student and teacher are compared only at low noise. That helped where the student had landed off the behavior manifold (manipulation) and hurt E_DMD and CE_DMD on antmaze. Task-family defaults are recorded under `task_overrides` in `configs/methods/{ce_dmd,e_dmd,direct_dmd}.json`, with discounts from FQL's:

| `temperature` / `t_max` | antmaze, antsoccer, humanoidmaze | cube, scene, puzzle |
|---|---|---|
| CE_DMD | 1 / 0.98 | 1 / 0.5 |
| E_DMD | 0.3 / 0.98 | 3 / 0.5 |
| Direct_DMD | 0.3 / 0.5 | 10 / 0.5, tanh head |

Evidence from tuning runs at 500k steps, H=5, with success in % averaged over 2 seeds unless marked:

- `t_max` 0.98 → 0.5 in manipulation:
  - E_DMD (interval 3): cube-double t2 0 → 20, puzzle-4x4 t3 22 → 37, scene t3 68 → 75.
  - CE_DMD (0.98 is seed 0 only): puzzle-4x4 t3 10 → 35, scene t3 30 → 58.
- `t_max` 0.98 → 0.5 on antmaze-medium t2 / t3:
  - E_DMD: 68 / 18 → 8 / 0.
  - CE_DMD: 62 / 0 → 7 / 0.
  - Direct_DMD under the clipped `l_F`: 22 / 2 → 45 / 18. With `ratio_fit`: 32 / 2 → 45 / 10.
- E_DMD at `temperature=1` on antmaze peaked at 80–90% around 200–300k, then fell to 3–10% by 500k in all 3 runs. At 0.3 it held.
- In manipulation, `temperature` 0.1–0.3 saturated E_DMD's tanh actor (0–17%). At 10 or above with `t_max` 0.98 it scored 0–3% by 200k. The behavior flow alone scores 0% on scene t3.
- Under the clipped `l_F`, Direct_DMD stayed at or below 3% in manipulation for every `temperature` and `t_max` tried. With `ratio_fit`, at interval 5, scene t3 / puzzle-4x4 t3 at 500k:
  - `temperature` 1 (interval 10, 300k): 0 / 0. `temperature` 3 with `t_max` 0.98, or with the C2 backup: 0 / 0 at 200k (stopped), with the C2 actor and the puzzle actor saturated.
  - `temperature` 3, `t_max` 0.5: linear 10 / 0; tanh 8.5 / 0, puzzle saturated.
  - `temperature` 10, `t_max` 0.5: linear 5 / 3.5, down from 27 / 10 at 200k; tanh 16.5 / 1.5, 19 / 2 averaged over 300–500k.
  - `temperature` 30, linear: 0–7 at 200k (stopped).

  `F` sees Q only through the data weights `e^{(Y−V)/τ}`, whereas E_DMD regresses `U` on `Y` directly. Both agents train V identically. The effective sample share of those weights, `(Σw)²/(NΣw²)`, is 5% on scene, 1.6% on puzzle-4x4 and 13% on cube at `temperature` 3, against 70%, 34% and 87% at 10.
- On antsoccer and humanoidmaze, no DMD setting tried scored above 10% (E_DMD at `temperature=1`, antsoccer t2, seed 0), so those domains reuse the antmaze values.

```bash
python -m doublemdp config --agent e_dmd \
  --task ogbench:cube-double-play-singletask-task2-v0 --action-chunk-length 5 --flat

bash scripts/sweep.sh --study ~/doublemdp_outputs/dmd \
  --tasks ogbench:cube-double-play-singletask-task2-v0 \
  --agents ce_dmd e_dmd direct_dmd --seeds 0 1 2 --steps 500000 \
  --action-chunk-length 5 --gpus auto

# Direct_DMD's C2 backup and the stochastic-target dual, as explicit variants.
bash scripts/sweep.sh --study ~/doublemdp_outputs/dmd_variants \
  --tasks ogbench:scene-play-singletask-task2-v0 --agents direct_dmd e_dmd \
  --agent-set direct_dmd:agent.value_backup=intermediate \
  --grid 'agent.stochastic_dual=[false,true]' --steps 100000 --gpus auto
```

[XQL](https://arxiv.org/abs/2301.02328) · [CEP](https://arxiv.org/abs/2304.12824) · [DMD](https://arxiv.org/abs/2311.18828) · [Diffusion-DICE](https://proceedings.neurips.cc/paper_files/paper/2024/file/b2fea79b1137d917e8b7cce9434ab5fa-Paper-Conference.pdf) · [DIDR](https://arxiv.org/abs/2605.24001) · [DMAD](https://arxiv.org/abs/2610.02188) · [DualHeads](https://arxiv.org/abs/2610.28858) · [DiffRatio](https://wenlin-chen.github.io/publication/chen2026diffratio/)

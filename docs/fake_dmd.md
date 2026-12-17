# FakeDMD: fake-flow DMD with a score-corrected value

`--agents fake_dmd` selects a custom offline agent. It trains a one-call generator `G(s,z)` by distribution matching distillation (DMD) toward the behavior distribution tilted by its own critic, `μ e^{Q/α}`. Evaluation runs the generator once per decision on Gaussian `z` and deploys its clipped output, with no solver, critic, score model or candidates. The agent follows the score-correction addendum to the flow-map value DMD baseline (design note 01, [`fm_dmd`](qflow_dmd.md#fm_dmd)). It has no Q-Flow teacher, classifier, behavior rollout or endpoint-map network. No published code or scores exist for it.

## Conventions

Time runs from Gaussian noise at 0 to the action at 1: `x_t = t a + (1 − t) ε`, with grid `t_i = i/K`, `h = 1/K` and `K = flow_steps`. A velocity field `v_p` fitted by flow matching gives the noisy score `S_p(x,t) = (t v_p(x,t) − x)/(1 − t)` for `0 < t < 1`. The generator is the Q-Flow actor network called at time 1, `G(s,z) = clip(g(s,z,1), −1, 1)`, as in `fm_dmd`. With `--action-chunk-length H`, the shared SMDP port flattens `H×A` actions and bootstraps at `γ^H`.

## Networks

| Module | Inputs → output | Trained by |
|---|---|---|
| `critic` `Q`, `target_critic` `Q̄` | `(s,a) → ℝ`, 2 heads | Clean TD on logged actions through the student: `r + γ m Q̄(s', G(s',z'))` with a fresh `z'` |
| `behavior_velocity` `v_μ` | `(s,x,t) → ℝ^d` | Flow matching on logged actions, `‖v_μ(s,x_t,t) − (a − ε)‖²` at `t ~ U(0,1)`, alone for the first `behavior_pretrain_steps` updates and then alongside the other steps (`freeze_behavior=true` freezes it at release, as in the note) |
| `fake_velocity` `v_q` | `(s,x,t) → ℝ^d` | The same loss on detached student actions `a_G = G(s,z)`. Starts as a copy of `v_μ` with a fresh Adam state |
| `value` `W`, `target_value` `W̄` | `(s,x,t_i) → ℝ`, 2 heads | Midpoint consistency along the fake flow, below |
| `actor` `g` | `(s,z,t) → ℝ^d` | During pretraining, regression of `g(s,z,1)` on the K-step Euler endpoint of `v_μ` from `z` (`actor_warmstart`); afterwards the DMD surrogate, below |

Network sizes, LayerNorm on the scalar critics, Fourier time features for `W`, Adam `3e-4`, batch 256, two critic heads with mean aggregation and target rate `0.005` are those of the other one-step agents. Each named group has its own Adam state (`dmd.train_state`).

## One update

During the first `behavior_pretrain_steps` updates only `v_μ` and the generator's warm start train. Each later update draws `i ~ U{1..K−1}`, `t = t_i`, and independent `z`, `ξ`, `z'` per row. With `a_G = sg G(s,z)` and `x = t a_G + (1 − t) ξ`, it runs these steps against one snapshot of the networks:

1. **Value label.** `mid = x + (h/2) v_q(s,x,t)` and `u = t + h/2`. Then `b = v_q(s,mid,u)`, `δ = b − v_μ(s,mid,u)` and

   `c = div δ(mid) + δ · S_μ(mid,u)`, `x⁺ = x + h b`,

   `Y_W = sg[ Q̄(s, clip x⁺) + α h c ]` when `i = K−1`, otherwise `sg[ W̄(s, x⁺, t + h) + α h c ]`.

   Each head of `W(s,x,t)` regresses on `Y_W`. `W = V + αB` combines the flow-map value `V_t(x) = Q(C_t(x))` of the fake flow's completion `C_t` with `B_t = r_t(x) − r_1(C_t(x))`, the change in the log ratio `r = log q/μ` from `t` to the action. The divergence is Hutchinson's estimate `eᵀ J_δ e`, with one Rademacher `e` per row and one JVP (`divergence='hutchinson'`). `divergence='exact'` takes the trace with one JVP per coordinate.
2. **Generator, every `actor_interval`-th update.** Minimize `mean((t G(s,z) + (1 − t) ξ) · d)` with `d = sg[S_q(x,t) − S_μ(x,t) − ∇ₓW(s,x,t)/α]` from the snapshot, which equals `∇(r_1∘C_t) − ∇V_t/α`. The live input supplies the factor `t` once.
3. **Critic and flows.** One TD step of `Q`, one flow-matching step of `v_q` on this iteration's `a_G`, and one of `v_μ` on the logged actions.
4. **Targets.** Polyak averages of `Q̄` and `W̄`.

The agent reports `accounting/behavior_updates`, `accounting/actor_updates`, `target_learning/critic_steps` and `target_learning/inner_value_steps`, so the runner counts the phases. Diagnostics include `value/correction_mean` and `value/correction_std` (of `α h c`), `actor/score_gap_norm` (`‖S_q − S_μ‖`), `actor/value_grad_norm` (`‖∇W‖/α`), `actor/saturation` and `actor/mse`.

## Implementation choices

| Choice | Setting |
|---|---|
| Velocity parameterization | Both fields predict velocity directly, avoiding the `1/t` of a noise predictor, as the addendum recommends. They train at continuous `t`, which covers the midpoint queries |
| Snapshot | The label, the actor direction and the critic target all use the networks from the start of the update, including `W` before its own step |
| Endpoint | The final label evaluates `Q̄` at the clipped `x⁺`, the same box projection as deployment |
| Head reduction | Labels use the `q_agg` reduction of `Q̄` and `W̄` (mean). The actor uses the head mean of `∇W` |
| Pretraining | `behavior_pretrain_steps` is one fifth of `--steps` in controlled sweeps, inside the budget, as for CE_DMD and FM_DMD. The critic, value, fake flow and the DMD generator step start afterwards |
| Behavior flow after release | Kept training (`freeze_behavior=false`). The note freezes it; Settings gives the evidence. `v_μ` is a fixed target in expectation, so this only refines `S_μ` |
| Generator warm start | `actor_warmstart=true`: during pretraining, one regression step per update of `g(s,z,1)` on `clip(Euler_K(v_μ, z))`, as FQL distills its BC flow. At release the student is then close to `μ`, which the copy `v_q ← v_μ` already assumes, as DMD and DMD2 start the generator from the teacher |
| Two heads `V`, `B` | Not built; the addendum notes that one combined scalar suffices for the DMD gradient |

## Tests

`tests/agents/test_fake_dmd.py` checks the addendum's Gaussian case: `μ = N(0,1)`, `π = N(m,1)`, `Q(a) = a`, `α = 1`. Chaining `midpoint_step` from `t` to 1 with `K = 10` gives `∇W_t = 1/l + t m/l² − m/l`, with `l² = t² + (1 − t)²`, within 0.02 for `m ∈ {0.5, 1, 2}` and `t ∈ {0.3, 0.5, 0.8}`. At `m = 1`, `t = 0.5` the uncorrected gap is `1 − √2` and the corrected one is within 0.01 of zero. Other tests cover the exact and Hutchinson traces, the pretraining phases and their accounting (with and without the warm start and the frozen behavior flow), the critic's dependence on the student, configs, EMA deployment, the image port and restore.

## Settings

The tuned settings are the code and JSON defaults. All 60 task overrides set only the FQL discount.

| Setting | Value | Evidence |
|---|---|---|
| `alpha` | 1.0 | `α = 0.1` scored 0 on every screen task. At `α = 0.3`, antmaze t2 peaked at 53% and fell to 7% (interval 5), or stayed at 0–20% (interval 1). At `α = 1` with interval 2 and a frozen `v_μ`, antmaze t2 held 57–70% and scene t2 80–83% from 200k to 300k. `α = 3` was slower (antmaze t2 37–43% at 100–150k) |
| `actor_interval` | 2 | Interval 1 drove antsoccer to the action bounds within about 5k updates of release at `α ≥ 0.3` (saturation 1.0; the clip then zeroes the gradient). Interval 5 learned more slowly and was noisier at `α = 0.3`. Interval 2 neither saturated nor slowed |
| `freeze_behavior` | false | Cube t2, 30 episodes. FQL's BC flow, best of 32 by FQL's critic: 43%; by our critic: 40–47%, so the critic ranks well. Our `v_μ`, best of 32 by FQL's critic: 0% after 50–60k flow-matching steps and 6.7% after 150k, so the behavior flow needs the whole run. With `v_μ` unfrozen, puzzle-4x4 t3 reached 17–30% between 100k and 300k (0–7% frozen), and antmaze and scene were unchanged |
| `actor_warmstart` | true | At 150k with `v_μ` unfrozen: antsoccer saturation 0.23 vs 1.00 without the warm start (seed 0), scene t2 33/83% at 100/150k, puzzle-4x4 t3 37% at 150k |
| `behavior_pretrain_steps` | `steps/5` | `steps/10` showed no consistent change at 300k |
| Straight-through clip | not used | Passing the surrogate's gradient through the clip let saturated coordinates run away. Puzzle-4x4 Q fell to −750 (−450 without), and scene t2 fell to 3–13% |
| `divergence` | `hutchinson` | One JVP per update; `exact` is for checks |

The screens used 7 tasks: antmaze-medium t2, antsoccer-arena t2, humanoidmaze-medium t2, cube-double t2, scene t2, puzzle-3x3 t2 and puzzle-4x4 t3. Runs had seed 0 (plus seed-1 replicates), `--action-chunk-length 5`, 300k steps, and 30 evaluation episodes every 50k. The studies are `~/doublemdp_outputs/fk_s{1,2,3,4}_*`. Cube, puzzle-3x3 and humanoidmaze stayed near 0 in every screen setting.

```bash
python -m doublemdp config --agent fake_dmd \
  --task ogbench:cube-double-play-singletask-task2-v0 --action-chunk-length 5 --flat
```

[DMD](https://arxiv.org/abs/2311.18828) · [Diff-Instruct](https://arxiv.org/html/2305.18455v2#S3) · [FFJORD](https://arxiv.org/pdf/1810.01367) · [Flow Matching](https://arxiv.org/html/2210.02747v2) · [Consistency models](https://arxiv.org/html/2505.18825v1#S2.SS2)

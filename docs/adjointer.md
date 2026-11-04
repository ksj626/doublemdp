# Adjointer: RQL with an intermediate SDE bootstrap

`adjointer` is a custom variant of RQL. It inherits the networks, optimizer,
target updates, reverse-flow critic inputs, expectile loss, BC loss, local actor
loss, action chunks, and EMA ODE deployment from RQL. Only the next-state
bootstrap input changes. It does not train an adjoint-matching actor.

## Exact target

RQL evaluates its target value network at `(s_next, x_0, 0)`, with Gaussian
`x_0`. This is the bootstrap in [RQL, equation 14](https://arxiv.org/pdf/2606.17551).
Adjointer evaluates that same network at `(s_next, x_k, k/F)` instead.

For each transition independently:

1. Let `F = agent.flow_steps` and `dt = 1/F`.
2. Sample `k` uniformly from the integers `{0, ..., F-1}` and `x_0 ~ N(0,I)`.
3. Starting at `t=0`, take exactly `k` Euler–Maruyama steps, conditioned on the
   successor observation and using RQL's **EMA target actor** as the velocity.
4. Stop gradients through this target state. Evaluate `target_value` at the
   resulting latent and its actual time, then apply RQL's original ensemble
   mean-minus-`rho`-standard-deviation reduction, discounted reward backup,
   masks, and expectile loss.

At step `i`, with `t_i=i/F` and fresh standard-normal `z_i`:

```text
v_i     = target_actor(s_next, x_i, t_i).mode()
sigma_i = sqrt(2 * (1 - t_i + dt) / (t_i + dt))
x_(i+1) = x_i + dt * (2*v_i - x_i/(t_i + dt))
                + sqrt(dt) * sigma_i * z_i
```

These are the regularized forward-step equations in the repository's
`agents/flow/qam/native.py::adj_matching`, based on
[QAM's memoryless SDE and discretization, equations 19 and 24](https://arxiv.org/pdf/2601.14234).
The code's `t+dt` denominators and shifted diffusion coefficient avoid the
singularity at zero. Latents are never clipped. QAM's final ODE step is not
entered: the latest sampled time is `(F-1)/F`, not `1`.

The discrete grid and EMA actor were explicitly selected for this variant.
Consequently `k=0` retains the original noise-only target with probability
`1/F`; `F=1` is exactly RQL. Stopping times, initial noise, and Brownian
increments use separate PRNG streams. Other loss RNG streams retain their RQL
ordering. A batch executes up to its largest sampled `k`; finished rows freeze.

This is a target ablation, not an implementation of QAM's adjoint objective or a
claim of either paper's guarantees. Its metadata records the equations and
custom identity; published RQL scores are not assigned to Adjointer.

## Run through the usual workflow

No new environment or dataset preparation is needed if RQL already runs:

```bash
cd ~/doublemdp
source .doublemdp/activate.sh
python -m doublemdp config --agent adjointer --task toy:navigation3d --flat

python -m doublemdp sweep \
  --study ~/doublemdp_outputs/rql_adjointer_h5 \
  --tasks toy:navigation3d ogbench:pointmaze-medium-navigate-singletask-task1-v0 \
  --agents rql adjointer --seeds 0 1 \
  --steps 100000 --batch-size 256 --action-chunk-length 5 \
  --set agent.flow_steps=10 \
  --eval-episodes 30 --record-video --gpus auto --hours 12
```

Use an existing prepared task or prepare these suites with
`python -m doublemdp data --suites ogbench toy --validation --exclude-100m --modality state`.
All normal `--set`, `--agent-set`, `--grid`, `--prepare-only`, resume, and reporting
options apply. The command above uses the shared H=5 SMDP chunk setting for both
methods. `flow_steps` is the inner SDE/ODE discretization count, not the action
chunk length.

The `native_reproduction` profile, when a matching RQL task exists, selects
RQL's source hyperparameters and evaluation schedule for this ablation. Adjointer
still has a custom source identity and no published reference score. Controlled
comparisons use the same shared protocol as RQL. State and RQL's existing CNN
image ports both use the new target; checkpoint continuation saves the optimizer,
targets, RNG, and all resolved settings. Deployment traces show the unchanged
RQL ODE policy, not the training-only SDE bootstrap.

Implementation: `doublemdp/agents/flow/adjointer/{agent,sde,images}.py`.
Defaults inherit `configs/methods/rql.json` via `configs/methods/adjointer.json`;
the saved run config expands all inherited values.

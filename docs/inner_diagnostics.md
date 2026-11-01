# Frozen toy sampler and continuation diagnostics

`python -m doublemdp.visualization.inner` reads the prespecified final checkpoint
at step 20 from the matched integration smoke runs. It performs no optimization,
data augmentation, checkpoint selection, or feedback into a training dataset.
The output is diagnostic evidence from minimally trained policies, not a
converged comparison or full-budget reproduction.

The executed collection uses all 13 canonical methods on each of the three
new toys. There are three fixed bandit contexts, or three physical stage-junction
states at `(0.4, 0, ...)`, `(3.4, 0, ...)`, and `(6.4, 0, ...)`. Navigation states
are checked to be valid and nonterminal. Each state has 12 deployment draws,
identified by a saved particle ID and seed. Particle 0 is chosen before drawing
or evaluating rewards; it is not a selected success or a representative chosen
after inspecting the cloud.

The sampler panels retain the actual native time coordinate, candidate identity,
and generation trajectory. All original numerical trace arrays are saved in
`sampler_traces.npz`, together with normalized plot arrays. Gray curves contain
all particle/candidate action-0 trajectories; colored curves follow the selected
candidate of fixed particle 0. The endpoint cloud shows the first two executed
action coordinates, with all coordinates retained in the archive. Candidate IDs
within one deployment draw are distinct from independent deployment particle
IDs. Selected best-of-N paths are descriptive; no Markov-state or path-KL
identity is asserted for a selected path alone.

RQL and flow trajectories retain unclipped latents. Diffusion trajectories retain
the states actually produced by their native kernels, including any native
intermediate clipping; the diagnostic adds no latent clipping. These states
are not relabeled as preclip proposals when the sampler did not expose them.
Final deployed sampler outputs and environment-clipped executed actions are
saved separately. Each traced endpoint is checked against the native deployment
sampler at the same observation and seed (`rtol=atol=2e-5`), including native
candidate selection. BC, IQL and ReBRAC are single-step deployed policies. FQL
deploys its one-step student, so its noise, raw student output and action are
retained without drawing a teacher flow as though it were deployed.

Native RQL value, BDPO Vt/Q0 and Q-Flow inner-head curves are displayed separately
with their native objective labels. The scalar display averages native ensemble
members. RQL expectiles, BDPO path-regularized values and Q-Flow target-Q
distillation have different meanings. They are not treated as common
unregularized returns, and no cross-objective head calibration is computed.
Other native candidate scores remain in the raw trace when available.

The common physical figure estimates **unregularized sparse `V^pi(s)`** by
calling the frozen deployed policy and the actual `Navigation.transition`
function. It is not a head prediction, Q-value at a fixed action, behavior-policy
value, or optimal value. The executed budget is 3 states × 12 policy-randomness
replicates × at most 500 steps × 13 methods: at most 234,000 physical transitions.
All 36 states per method are batched, and terminal paths freeze. Policy calls on
masked terminal entries are counted separately from actual transitions. The
default uses the 2D maze; `--mc-3d` explicitly adds the corresponding 3D budget.

The discount is the fixed task's gamma, 0.99 for these runs. Navigation has at
most one future unit success reward, so an unfinished trajectory at horizon
`H` has discounted return in `[observed_return, observed_return + gamma**H]`.
The figure shows observed means with Monte Carlo standard errors and a separate
censored-tail bound. No success before the cutoff is not evidence of exact zero
infinite-horizon value. Standard errors describe policy randomness conditional
on one checkpoint, not variation across training seeds; deterministic policies
can produce zero MC standard error.

Every record includes checkpoint, configuration, offline dataset, trace and
continuation hashes. Frozen checkpoint and configuration bytes are checked
again after collection. The shared loader validates the frozen sampler's numeric
and semantic dataset identity, and the dataset sidecar hash is also checked on
reuse. The raw continuation archive retains physical paths,
raw and executed actions, rewards, active-transition masks, lengths, particle IDs
and action seeds. PNG and PDF figures are generated from these numeric records.

The bounded collection command is:

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/dmsdmswns/miniforge3/envs/doublemdp-jax/bin/python \
  -m doublemdp.visualization.inner \
  --roots /home/dmsdmswns/doublemdp_outputs/expansion/shared_harness_smoke_v2 \
          /home/dmsdmswns/doublemdp_outputs/expansion/shared_harness_simple_smoke20 \
  --output /home/dmsdmswns/doublemdp_outputs/expansion/inner_diagnostics20 \
  --particles 12 --horizon 500 --workers 2
```

The orchestrator uses the isolated Torch interpreter for Diffusion-QL and the
JAX interpreter for the other methods. Existing records are reused only if their
frozen identities and requested diagnostic budgets agree.

The completed collection contains 39 method/task sampler records, 1,080
independent native trace/deployment endpoint comparisons, and nine direct
single-step-policy records. The 13 continuation batches used 233,870 active
physical transitions and 234,000 policy-state samples, including 130 masked
terminal samples. Diffusion-QL reached the goal in two of twelve continuations
from the third-stage junction, with observed discounted mean 0.0023674 and MC
SE 0.0017719; every other method/probe combination had zero observed success
within the cutoff. This conditional late-junction result is not initial-state
success or evidence of end-to-end stitching. Censored future rewards remain
bounded in the artifacts, and the pathwise bound averages are not confidence
intervals for the true expectation.

`inner_diagnostics20/index.json` links all records;
`verification.json` records the artifact, return and endpoint checks;
`dataset_identity_audit.json` records the completed 39-run frozen-data audit.
The all-method physical figure is `complex_maze2d_physical_mc_all13.png` and its
PDF counterpart. Each method/task directory also contains `native_sampler.png`,
`native_sampler.pdf` and numeric trace archives. No 3D physical MC budget was
executed in this bounded collection; 3D sampler traces were collected.

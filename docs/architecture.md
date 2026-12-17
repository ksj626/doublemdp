# Architecture and migration

## Responsibilities

```text
doublemdp/
  cli.py, __main__.py       one user-facing command dispatcher
  registry.py              method identity, source variant, backend selection
  agents/
    simple/{bc,iql,rebrac}/
    diffusion/{dac,diffusion_ql,idql,qsm_offline_port,bdpo}/
    flow/{fql,fbrac,ifql,qam,qflow,rql,adjointer,ce_dmd,e_dmd,direct_dmd,fm_dmd,...}/
      agent.py             each method's public entry point
      native.py, ...       method-specific kernels/networks where applicable
    common/                shared action-chunk and image ports
    _compat/               aliases for pre-refactor checkpoint import names
  training/
    runner.py              optimizer loop, sampler/checkpoint recovery, accounting
    validation.py          backend-independent experiment invariants
  evaluation/
    runner.py              policy rollout, RNG isolation, checkpoint loading
    navigation.py          vectorized sequential-toy evaluation
  experiments/
    planning.py            task × method × seed × parameter-grid resolution
    overrides.py           typed dotted configuration assignments
    configuration.py       source/task defaults and parameter provenance
    budgets.py             explicit controlled-budget schedule adaptation
    storage.py             immutable study publication
    launcher.py            resource allocation, frozen source, explicit stop/resume
    datasets.py, download.py  fixed input acquisition
    presets/fast.py        historical fast-comparison protocol preparation
    selection.py           final-protocol evaluation selection
    preprocessing.py       fixed-data preprocessing
    code_identity.py       source fingerprints and archives
  runtime/
    setup.py               one conda setup orchestrator
    environments.py        discovery and child-process environment construction
    testing.py             backend-aware test selection
  reporting/
    study.py               CSV exports, progress, plots, policy video gallery
    run.py                 single-run adapter to the same reporting pipeline
  benchmarks/              OGBench, D4RL/HDF5, Robomimic adapters and simulators
  toys/                    fixed toy definitions, datasets, support diagnostics
  visualization/           scientific figures and inner-generation diagnostics
  data.py, sampling.py      numeric offline-source contracts and samplers
  logging.py               atomic metric/checkpoint persistence
```

Each agent has the same public `agent.py` entry point. Small adapters may use shared
networks; larger methods have additional local modules. The flow methods and QSM offline port share
`flow/adapters.py` for the trainer API while retaining separate native objectives.
BDPO's diffusion/network/schedule/probe components live in its diffusion package;
RQL's flow implementation and networks live in its flow package. Source-specific
kernels are relocated with import changes, not rewritten into a different loss.
Licenses and upstream source records are retained.

Adjointer subclasses RQL and overrides only its bootstrap-state construction.
Its method JSON uses `"extends": "rql"` to inherit defaults and task settings;
resolved configurations store the expanded values and custom method identity.
See [the exact SDE specification](adjointer.md).

FBRAC uses the shared flow adapter and QAM network definitions, with its own
source-preserving BC-plus-BPTT kernel. [Its guide](fbrac.md) records the source
loss scaling and native versus shared chunk configurations.

FIN subclasses FBRAC's update and deployment kernel. It adds a scalar time input
to the same critic architecture and defines cross-transition TD with reverse-ODE
dataset latents and a local Euler actor loss. `fin/chain.py` owns the reverse
ODE and its ODE/SDE bootstrap prefixes.
Its JSON inherits FBRAC settings without assigning FBRAC scores to FIN.

FAC owns a separate adapter because the published algorithm has two optimizer
states and a frozen behavior-flow stage. The runner's FAC lifecycle handles
behavior pretraining, the full-data density cache, and AC learning with separate
phase counters/checkpoints. Its native class remains source-identical.

The three DMD agents (`ce_dmd`, `e_dmd`, `direct_dmd`) share `flow/dmd.py`. It holds
the exponential regression loss, the noising and time sampler, per-group Adam states,
and one-call deployment. Each `native.py` runs its sub-updates in the documented order
within one jitted update. CE_DMD keeps behavior pretraining inside the outer budget
and reports its phase counts to the runner. Direct_DMD's intermediate backup requests
a second batch through `batch_requirements`. [DMD agents](dmd.md)

The four Q-Flow distillation agents (`fm_dmd`, `local_dmd`, `paired_dmd`,
`direct_qflow_dmd`) share `flow/qflow_dmd.py`. It holds a copy of Q-Flow's critic and
velocity losses and target update, the time-conditioned generator and teacher step,
the local DMD pair and its score update, the paired bootstrap correction, and one-call
deployment. It reuses `dmd.py`'s per-group Adam states. `paired_dmd` subclasses
`local_dmd` and overrides only the Bellman label. FM_DMD reports its behavior
pretraining phase to the runner as CE_DMD does. [Q-Flow distillation agents](qflow_dmd.md)

`fake_dmd` reuses those Q-Flow networks, the generator and the deployment from
`qflow_dmd.py`, but has no teacher. `midpoint_step` in `flow/fake_dmd/native.py` is a pure
function of two velocity callables, so the tests check its label against closed-form
Gaussian flows. The agent reports behavior, critic and inner-value steps per phase
through `accounting/*` and `target_learning/*` metrics. [FakeDMD](fake_dmd.md)

The CLI does not initialize JAX or Torch for help, config inspection, planning,
status reporting, or setup. A worker imports only its chosen backend. Runtime
configuration is passed to subprocesses, so users need no CUDA, Python path,
rendering, or conda-prefix exports in their shell.

## Public workflow

Use `doublemdp setup`, `data`, `config`, `sweep`, `resume`, `stop`, `evaluate`,
`report`, and `test`. The two routine shell entry points are `scripts/setup.sh`
and `scripts/sweep.sh`. The [usage guide](usage.md) defines the command scheme.

New studies reuse the existing freeze/resume/completion checks. Reporting
reads only jobs declared in a plan and only marks a final result valid after the
training budget and saved evaluation protocol complete. Grid settings have distinct
curve labels and output paths; equivalent bandit H settings are deduplicated.

`configs/methods/*.json` remains the single registry of agent defaults and source
variants. The installed workflow currently expects an editable source checkout,
which setup performs. A relocatable standalone wheel with embedded reference
manifests is outside this refactor.

## Compatibility

- `python -m doublemdp.train`, `python -m doublemdp.evaluate`, the previous console
  entry points, and the three Python fast-comparison scripts remain thin aliases.
- Older agent import names resolve through compatibility aliases. This includes
  pickle global names; canonical new code imports the family/method package.
- Old `_dac`/`_dql` module paths contain compatibility aliases to the new method
  packages. They contain no duplicate algorithm implementation.
- Historical reproduction, one-off profiling, old queue construction, and reporting
  utilities moved to `scripts/legacy/`. Their filenames and arguments are retained
  there; guides and tests reference the new location. Ordinary sweeps do not need
  those utilities. External scripts using an old historical file path must update
  that path to `scripts/legacy/`.
- Existing output directories and frozen study sources are not rewritten. Resume
  existing experiments through their saved plan; the launcher runs the archived
  source, independently of the edited working tree. A source-identity check is not
  bypassed to make an old checkpoint appear trained by the new code.

## Tests by responsibility

Tests are grouped by the behavior they protect rather than accumulated in one flat
folder. Historical tests remain available; none were deleted merely for being old.
Shared upstream loaders live in `tests/helpers/` and are not disguised as test files.
Numerical source parity, optimizer/RNG resume, correct terminal/chunk sampling,
fixed-data integrity, actual video artifacts, and forced-stop cleanup guard main
functionality. Cross-folder helpers use explicit imports rather than relying on
pytest collection order.

| Directory | What it protects |
|---|---|
| `tests/agents` | Native numerical parity, adapter behavior, image encoders, checkpoint import compatibility |
| `tests/training` | Sampling, action chunks, resume, frozen preprocessing, evaluation recovery/RNG isolation |
| `tests/data` | Dataset layouts, preprocessing, support geometry, benchmark wrappers |
| `tests/experiments` | Configuration grids, source/data identity, queues, unlimited launcher lifetime and explicit stops |
| `tests/reporting` | Valid score grouping, exports, figures, video evidence |
| `tests/historical` | Archived postprocessing and historical-video workflows |

```bash
python -m doublemdp test                    # core workflow contracts
python -m doublemdp test --suite agents     # JAX parity + separate Torch tests
python -m doublemdp test --suite historical
bash scripts/test_all.sh                   # all groups in the correct runtimes
```

Agent parity tests require the pinned reference checkouts: install them with
`bash scripts/setup.sh --references`. They are slower than configuration tests
because they compile actual objectives. Small integration runs are correctness
checks, not meaningful learned-policy performance measurements.

# Historical and specialized utilities

These tools preserve earlier reproduction, profiling, extraction, and diagnostic
workflows. The routine interface is now `python -m doublemdp` and
[`docs/usage.md`](../../docs/usage.md). Do not copy a historical controller into a
new experiment recipe; use the configurable `sweep` command.

Scripts retain their original filenames here. Run them from the repository root,
e.g. `python scripts/legacy/reproduce.py --help`. Some old one-off commands use
historical output paths by design; inspect their arguments before use.

The setup orchestrator calls the legacy simulator installers when those optional
runtimes are selected. Benchmark extraction is implemented in
`doublemdp/benchmarks/preparation.py`; its historical script is a thin entry point.

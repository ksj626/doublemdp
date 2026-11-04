#!/usr/bin/env bash
set -euo pipefail

# A new independent study. Re-running resumes it; existing settings are immutable.
# Usage: bash scripts/run_fast_comparison.sh [study-directory] [launcher-options...]
# Example: bash scripts/run_fast_comparison.sh "$HOME/doublemdp_outputs/fast_h5_2seeds" --hours 18
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
study_dir="$HOME/doublemdp_outputs/fast_comparison_h5_2seeds"
if (($#)) && [[ "$1" != --* ]]; then
  study_dir="$1"
  shift
fi
python_bin="${DOUBLEMDP_JAX_PYTHON:-$HOME/miniforge3/envs/doublemdp-jax/bin/python}"
if [[ ! -f "$study_dir/plan.json" ]]; then
  "$python_bin" "$repo_dir/scripts/prepare_fast_comparison.py" \
    --study-root "$study_dir" --source-root "$repo_dir" --seeds 0 1 \
    --action-chunk-length 5 --record-video
fi
exec "$python_bin" "$repo_dir/scripts/run_fast_comparison.py" \
  --plan "$study_dir/plan.json" --gpus 0,1,2,3,4,5,6,7,8,9 --hours 18 "$@"

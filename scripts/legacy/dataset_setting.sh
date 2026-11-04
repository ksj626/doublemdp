set -euo pipefail
cd /home/dmsdmswns/doublemdp

PY="$HOME/miniforge3/envs/doublemdp-jax/bin/python"
OG="$HOME/doublemdp_outputs/datasets/ogbench"
TOY="$HOME/doublemdp_outputs/expansion/datasets/toys"
mkdir -p "$OG" "$TOY"

# Re-download OGBench training and validation files.
for dataset in \
  pointmaze-medium-navigate-v0 \
  antmaze-large-navigate-v0 \
  cube-double-play-v0 \
  scene-play-v0
do
  for suffix in "" "-val"; do
    "$PY" scripts/download_dataset.py \
      "https://rail.eecs.berkeley.edu/datasets/ogbench/${dataset}${suffix}.npz" \
      "$OG/${dataset}${suffix}.npz" --workers 4
  done
done

# Regenerate fixed-seed toy datasets.
for task in complex_maze2d navigation3d; do
  "$PY" -m doublemdp.toys.datasets "$task" \
    --seed 20261102 --count 100 --stages 3 --overlap-steps 6 \
    --condition stitching_supported \
    --output "$TOY/${task}_stitching_supported_seed20261102.npz"
done

"$PY" -m doublemdp.toys.datasets bandit3d \
  --seed 20261102 --count 50000 \
  --output "$TOY/bandit3d_main_seed20261102.npz"

# Prepare the replacement study and record the recovered dataset hashes.
"$PY" scripts/prepare_fast_comparison.py \
  --study-root "$HOME/doublemdp_outputs/fast_comparison_h5_2seeds" \
  --seeds 0 1 --action-chunk-length 5 --record-video

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu
jax_python="${DOUBLEMDP_JAX_PYTHON:-$HOME/miniforge3/envs/doublemdp-jax/bin/python}"
torch_python="${DOUBLEMDP_TORCH_PYTHON:-$HOME/miniforge3/envs/doublemdp-torch/bin/python}"
"$jax_python" -m pytest -q --ignore=tests/test_diffusion_ql.py
"$torch_python" -m pytest -q tests/test_diffusion_ql.py

#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
CONDA=${DOUBLEMDP_CONDA:-$HOME/miniforge3/bin/conda}
ROBO_ENV=${DOUBLEMDP_ROBOMIMIC_ENV:-$HOME/miniforge3/envs/doublemdp-robomimic}
LEGACY_ENV=${DOUBLEMDP_LEGACY_ENV:-$HOME/miniforge3/envs/doublemdp-legacy}
export PIP_CONFIG_FILE=/dev/null
fetch_source() {
  local name=$1 repository=$2 revision=$3
  mkdir -p "$ROOT/third_party"
  if [[ ! -e "$ROOT/third_party/$name/.git" ]]; then git clone "$repository" "$ROOT/third_party/$name"; fi
  git -C "$ROOT/third_party/$name" checkout "$revision"
}
MODE=${1:-robomimic}
if [[ "$MODE" == robomimic ]]; then
  fetch_source robomimic https://github.com/ARISE-Initiative/robomimic d309eaecc18acf4152a830a895a6984b8ac71b05
  if [[ ! -x "$ROBO_ENV/bin/python" ]]; then
    "$CONDA" create -y -p "$ROBO_ENV" --solver libmamba --override-channels -c conda-forge python=3.10 pip numpy=1.26 h5py mesalib=17.3.9
  fi
  "$ROBO_ENV/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu torchvision==0.21.0+cpu
  "$ROBO_ENV/bin/python" -m pip install numpy==1.26.4 opencv-python==4.11.0.86 robosuite==1.5.1 mujoco==3.3.7 gymnasium==0.29.1 imageio imageio-ffmpeg pytest termcolor psutil egl_probe==1.0.2 huggingface_hub==0.23.4 matplotlib tensorboard tensorboardX transformers==4.41.2 diffusers==0.11.1
  "$CONDA" install -y -p "$ROBO_ENV" --solver libmamba --override-channels -c conda-forge mesalib=17.3.9
  if [[ -e "$ROBO_ENV/lib/libOSMesa32.so" && ! -e "$ROBO_ENV/lib/libOSMesa.so" ]]; then ln -s libOSMesa32.so "$ROBO_ENV/lib/libOSMesa.so"; fi
  "$ROBO_ENV/bin/python" -m pip install --no-deps -e "$ROOT/third_party/robomimic"
elif [[ "$MODE" == ogbench110 ]]; then
  NATIVE_ENV=${DOUBLEMDP_OGBENCH110_ENV:-$HOME/miniforge3/envs/doublemdp-ogbench110}
  fetch_source ogbench110 https://github.com/seohongpark/ogbench 22ec8574276b962db5b5447c647508c522ba7ec9
  if [[ ! -x "$NATIVE_ENV/bin/python" ]]; then
    "$CONDA" create -y -p "$NATIVE_ENV" --solver libmamba --override-channels -c conda-forge python=3.10 pip numpy=1.26 mesalib=17.3.9
  fi
  "$NATIVE_ENV/bin/python" -m pip install numpy==1.26.4 mujoco==3.3.7 dm-control==1.0.31 gymnasium==0.29.1 imageio imageio-ffmpeg h5py
  "$NATIVE_ENV/bin/python" -m pip install --no-deps -e "$ROOT/third_party/ogbench110"
  if [[ -e "$NATIVE_ENV/lib/libOSMesa32.so" && ! -e "$NATIVE_ENV/lib/libOSMesa.so" ]]; then ln -s libOSMesa32.so "$NATIVE_ENV/lib/libOSMesa.so"; fi
elif [[ "$MODE" == legacy-optional ]]; then
  fetch_source mjrl https://github.com/aravindr93/mjrl 3871d93763d3b49c4741e6daeaebbc605fe140dc
  [[ -x "$LEGACY_ENV/bin/python" ]] || { echo 'Run scripts/legacy/setup_legacy.sh first.' >&2; exit 1; }
  "$LEGACY_ENV/bin/python" -m pip install pybullet==3.2.7 gym-minigrid==1.0.3 dm-control==1.0.11 mujoco==2.3.3 eclipse-sumo==1.20.0 traci==1.20.0 sumolib==1.20.0 pyglet==1.5.27 opencv-python==4.11.0.86 dill lz4 networkx python-dateutil cached_property pyprind joblib imutils setproctitle
  "$LEGACY_ENV/bin/python" -m pip install --no-deps -e "$ROOT/third_party/mjrl"
  # Flow is imported from its pinned checkout. Its setup.py runs an external
  # python3 pip hook; the adapter does not execute that unscoped installer.
  if [[ ! -d "$ROOT/third_party/flow" ]]; then git clone https://github.com/flow-project/flow.git "$ROOT/third_party/flow"; fi
  git -C "$ROOT/third_party/flow" checkout a511c41c48e6b928bb2060de8ad1ef3c3e3d9554
else
  echo 'Usage: setup_benchmark_runtimes.sh [robomimic|ogbench110|legacy-optional]' >&2; exit 2
fi

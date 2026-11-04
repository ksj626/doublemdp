"""Resolve runtimes once; users do not need to export backend variables."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess

from doublemdp.registry import ROOT

SETTINGS = ROOT / '.doublemdp' / 'runtimes.json'


def conda_executable(explicit=None):
    roots = [Path.home() / name for name in ('miniforge3', 'miniconda3', 'anaconda3')]
    # Prefer the installation already hosting this project over an unrelated
    # shell-active base environment. An explicit --conda always wins.
    existing = [str(root / 'bin/conda') for root in roots
                if (root / 'envs/doublemdp-jax/bin/python').is_file()]
    candidates = [explicit, *existing, os.environ.get('CONDA_EXE'), shutil.which('conda')]
    candidates += [str(root / 'bin/conda') for root in roots]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    raise FileNotFoundError('Conda not found. Install conda, or pass --conda /path/to/conda.')


def load_runtimes(path=SETTINGS, conda_root=None):
    path = Path(path)
    saved = json.loads(path.read_text()) if path.exists() else {}
    root = Path(conda_root or saved.get('conda_root') or
                Path.home() / 'miniforge3').expanduser().resolve()
    if not conda_root and not saved:
        existing = next((Path.home() / name for name in ('miniforge3', 'miniconda3', 'anaconda3')
                         if (Path.home() / name / 'envs/doublemdp-jax/bin/python').is_file()), None)
        root = existing or Path(subprocess.check_output(
            [conda_executable(), 'info', '--base'], text=True).strip())
    result = {name: str(root / 'envs' / f'doublemdp-{name}')
              for name in ('jax', 'torch', 'robomimic', 'ogbench110', 'legacy')}
    if not conda_root:
        result.update(saved.get('prefixes', {}))
    return result


def interpreter(backend, runtimes):
    path = Path(runtimes[backend]) / 'bin/python'
    if not path.is_file():
        raise FileNotFoundError(f'{backend} runtime missing: {path}. Run bash scripts/setup.sh.')
    return str(path)


def worker_environment(python, gpu, source, *, render='osmesa', runtimes=None,
                       outputs=None):
    """Build an isolated child environment without changing the caller's shell."""
    runtimes = runtimes or load_runtimes()
    cpu = str(gpu) == 'cpu'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if cpu else str(gpu),
               JAX_PLATFORMS='cpu' if cpu else 'cuda',
               XLA_PYTHON_CLIENT_PREALLOCATE='false', OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               PYTHONPATH=str(source), PYTHONUNBUFFERED='1',
               MUJOCO_GL=render, PYOPENGL_PLATFORM=render)
    for name in ('robomimic', 'ogbench110', 'legacy'):
        env[f'DOUBLEMDP_{name.upper()}_ENV'] = runtimes[name]
    if outputs:
        env['DOUBLEMDP_OUTPUTS'] = str(outputs)
    libraries = [Path(python).resolve().parents[1] / 'lib']
    if render == 'osmesa':
        override = os.environ.get('DOUBLEMDP_OSMESA_LIB_DIR')
        candidates = ([Path(override)] if override else []) + libraries + [
            Path(runtimes[name]) / 'lib' for name in ('ogbench110', 'robomimic')]
        mesa = next((p for p in candidates if list(p.glob('libOSMesa*.so*'))), None)
        if mesa is not None:
            libraries.insert(0, mesa)
    env['LD_LIBRARY_PATH'] = os.pathsep.join(dict.fromkeys(
        [str(p) for p in libraries] + ([os.environ['LD_LIBRARY_PATH']]
                                     if os.environ.get('LD_LIBRARY_PATH') else [])))
    return env

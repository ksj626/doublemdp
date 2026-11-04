"""Run behavior-focused tests in the backend they actually exercise."""
import argparse
import subprocess

from doublemdp.registry import ROOT
from .environments import load_runtimes, interpreter, worker_environment


def main(argv=None):
    parser = argparse.ArgumentParser(prog='doublemdp test', description=__doc__)
    parser.add_argument('--suite', choices=['core', 'agents', 'historical', 'all'], default='core')
    parser.add_argument('--conda-root')
    args = parser.parse_args(argv)
    runtimes = load_runtimes(conda_root=args.conda_root)
    groups = {'core': ['tests/experiments', 'tests/training', 'tests/data', 'tests/reporting'],
              'agents': ['tests/agents'], 'historical': ['tests/historical'], 'all': ['tests']}
    python = interpreter('jax', runtimes)
    torch_test = 'tests/agents/test_diffusion_ql.py'
    subprocess.run([python, '-m', 'pytest', '-q', *groups[args.suite], '--ignore=' + torch_test],
                   cwd=ROOT, check=True, env=worker_environment(python, 'cpu', ROOT, runtimes=runtimes))
    if args.suite in ('agents', 'all'):
        python = interpreter('torch', runtimes)
        subprocess.run([python, '-m', 'pytest', '-q', torch_test], cwd=ROOT, check=True,
                       env=worker_environment(python, 'cpu', ROOT, runtimes=runtimes))
    return 0

#!/usr/bin/env bash
# Example: bash scripts/sweep.sh --study ~/runs/demo --tasks toy:navigation3d --agents bc iql --steps 10000
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -m doublemdp sweep "$@"

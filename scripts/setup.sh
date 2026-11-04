#!/usr/bin/env bash
# One setup entry point; no shell activation or exported variables required.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" == jax || "${1:-}" == torch ]]; then
  backend="$1"
  shift
  set -- --backends "$backend" "$@"
fi
exec python3 -m doublemdp setup "$@"

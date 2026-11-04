#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p third_party
fetch() {
  local name="$1" url="$2" commit="$3"
  if ! git -C "third_party/$name" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git clone "$url" "third_party/$name"
  fi
  if [[ -n "$(git -C "third_party/$name" status --porcelain)" ]]; then
    echo "Reference $name has local changes; preserve and review them before checkout." >&2
    return 1
  fi
  git -C "third_party/$name" fetch origin "$commit"
  git -C "third_party/$name" checkout --detach "$commit"
  test "$(git -C "third_party/$name" rev-parse HEAD)" = "$commit"
}
while IFS=$'\t' read -r name repository commit; do
  fetch "$name" "$repository" "$commit"
done < <(python3 - <<'PY'
import json
from pathlib import Path
for name, record in json.loads(Path('configs/reference_lock.json').read_text()).items():
    print(name, record['repository'], record['commit'], sep='\t')
PY
)

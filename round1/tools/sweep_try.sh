#!/usr/bin/env bash
# Sweep each attempt folder with the OFF and SWEEP specs its agy.md ends with, one process at a time (8 GB RAM).
# usage: sweep_try.sh ID [ID ...]   → $SIITEC_WORK/try/ID/sweep.txt
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$HERE PYTHONUTF8=1 PYTHONIOENCODING=utf-8 SIITEC_ORG=${SIITEC_ORG:-/c/Users/zcban/siitec-org}
PY=/c/Users/zcban/siitec-venv/Scripts/python
for ID in "$@"; do
  DIR=$SIITEC_WORK/try/$ID
  mapfile -t SPECS < <($PY - "$DIR/agy.md" <<'EOF'
import sys
lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
get = lambda k: next((l[len(k):].strip() for l in reversed(lines) if l.startswith(k)), "")
print(get("OFF:")); print("")
for s in get("SWEEP:").split("|"):
    if s.strip(): print(s.strip())
EOF
) ; SPECS=("${SPECS[@]%$''}")
  echo "== $ID $(date +%H:%M) ${#SPECS[@]} specs"
  $PY "$HERE/sweep2.py" "$DIR" "${SPECS[@]}" 2>&1 | grep -v -i "symlink\|developer mode\|userwarning\|warnings.warn" | tee "$DIR/sweep.txt"
done
echo "== all done $(date +%H:%M)"

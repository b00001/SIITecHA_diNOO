#!/usr/bin/env bash
# Wait for a branch to appear on origin, then copy its fp16/*.json and fp16/*.txt into $SIITEC_WORK/analysis.
# usage: branch_wait.sh BRANCH [MAX_MINUTES]   (polls every 2 minutes; never checks the branch out)
set -uo pipefail
B=$1; MAX=${2:-240}
R=/c/Users/zcban/SIITecHA_diNOO; A=/c/Users/zcban/siitec-work/analysis
for i in $(seq 1 $((MAX / 2))); do
  if git -C "$R" ls-remote --exit-code --heads origin "$B" > /dev/null 2>&1; then
    git -C "$R" fetch -q origin "$B"
    for f in $(git -C "$R" ls-tree --name-only "origin/$B" fp16/); do
      git -C "$R" show "origin/$B:$f" > "$A/$(basename "$f")" && echo "pulled $(basename "$f")"
    done
    exit 0
  fi
  sleep 120
done
echo "branch $B did not appear within $MAX minutes"

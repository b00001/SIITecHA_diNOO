#!/usr/bin/env bash
# Wait for a Kaggle notebook run, then download its output and put the fp16 candidates where offline_sim.py looks.
# usage: kaggle_wait.sh OWNER/SLUG OUT_DIR [MAX_MINUTES]
# Uses the CLI's own OAuth login (kaggle auth login) through KAGGLE_API_TOKEN; the token is never printed.
set -uo pipefail
K=/c/Users/zcban/AppData/Local/Programs/Python/Python313/Scripts/kaggle.exe
REF=$1; OUT=$2; MAX=${3:-60}
kg() { KAGGLE_API_TOKEN="$($K auth print-access-token 2>/dev/null | tail -1)" "$K" "$@"; }
for i in $(seq 1 "$MAX"); do
  ST=$(kg kernels status "$REF" 2>&1 | tail -1)
  echo "$(date +%H:%M:%S) $ST"
  case "$ST" in
    *[Cc][Oo][Mm][Pp][Ll][Ee][Tt][Ee]*) break ;;
    *[Ee][Rr][Rr][Oo][Rr]*|*[Cc][Aa][Nn][Cc][Ee][Ll]*|*[Ff][Aa][Ii][Ll]*) echo "kaggle run ended without success"; break ;;
  esac
  sleep 60
done
mkdir -p "$OUT"
kg kernels output "$REF" -p "$OUT" 2>&1 | tail -3
ls -la "$OUT" "$OUT/out" 2>/dev/null
for f in "$OUT"/out/cands_*_16.json "$OUT"/cands_*_16.json; do [ -f "$f" ] && cp "$f" /c/Users/zcban/siitec-work/analysis/ && echo "copied $(basename "$f")"; done
cat "$OUT"/out/fp16_scores.json "$OUT"/fp16_scores.json 2>/dev/null
tail -25 "$OUT"/out/log.txt "$OUT"/log.txt 2>/dev/null

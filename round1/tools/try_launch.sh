#!/usr/bin/env bash
# One hillclimb attempt written by Gemini Neon (medium): copy BASE into $SIITEC_WORK/try/ID, let agy edit only that folder.
# usage: try_launch.sh ID BASE_FOLDER HYPOTHESIS_FILE [MODEL]
set -euo pipefail
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
ID=$1; BASE=$2; HYP=$3; MODEL=${4:-gemini-4-neon-medium}
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=$SIITEC_WORK/try/$ID
mkdir -p "$DIR"
cp "$BASE/script.py" "$BASE/prompts.txt" "$DIR/"
cp "$DIR/script.py" "$DIR/script.base.py"
WIN=$(cygpath -w "$DIR")
JWIN=${WIN//\\/\\\\}
printf '{"permissions":{"allow":["read_file(C:\\\\Users\\\\zcban\\\\SIITecHA_diNOO)","read_file(C:\\\\Users\\\\zcban\\\\siitec-org)","read_file(C:\\\\Users\\\\zcban\\\\siitec-work)","read_file(%s)","write_file(%s)","edit_file(%s)"]}}\n' "$JWIN" "$JWIN" "$JWIN" > "$DIR/agy_settings.json"
PROMPT=$(python - "$HERE/try_brief.md" "$HYP" "$WIN" <<'EOF'
import sys
b = open(sys.argv[1], encoding="utf-8").read()
h = open(sys.argv[2], encoding="utf-8").read()
print(b.replace("{FOLDER}", sys.argv[3]).replace("{HYPOTHESIS}", h))
EOF
)
cd "$DIR"
/c/Users/zcban/AppData/Local/agy/bin/agy.exe -p "$PROMPT" --model "$MODEL" --settings "$DIR/agy_settings.json" --print-timeout 1500s > "$DIR/agy.md" 2> "$DIR/agy.err" &
APID=$!
# agy sometimes finishes writing its answer and then never exits (seen: 33 min); kill it 60 s after the SUMMARY line,
# or after 25 min in any case, so the next step never waits on it
kill_agy() { WP=$(cat /proc/$APID/winpid 2>/dev/null || true); kill -9 "$APID" 2>/dev/null || true
             [ -n "$WP" ] && taskkill //F //T //PID "$WP" > /dev/null 2>&1 || true; }
START=$(date +%s); SEEN=0
while kill -0 "$APID" 2>/dev/null; do
  NOW=$(date +%s)
  if grep -q '^SUMMARY:' "$DIR/agy.md" 2>/dev/null; then
    [ "$SEEN" -eq 0 ] && SEEN=$NOW
    if [ $((NOW - SEEN)) -ge 60 ]; then echo "agy wrote SUMMARY but did not exit within 60 s: killed" >> "$DIR/agy.err"; kill_agy; break; fi
  fi
  if [ $((NOW - START)) -ge 1500 ]; then echo "agy ran 1500 s: killed" >> "$DIR/agy.err"; kill_agy; break; fi
  sleep 5
done
wait "$APID" 2>/dev/null || true
echo "$ID done ($(( $(date +%s) - START )) s): $(tail -3 "$DIR/agy.md" | tr '\n' ' ' | cut -c1-300)"

#!/usr/bin/env bash
# Ask Gemini (via agy) one read-only question and save the answer; never hangs the loop.
# usage: agy_run.sh OUT.md PROMPT_FILE [MODEL]   the prompt must ask the model to end with a line "END OF REPORT"
# agy may finish writing and never exit: it is killed 60 s after "END OF REPORT" appears, or after 40 min in any case.
set -uo pipefail
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
OUT=$1; PF=$2; MODEL=${3:-gemini-4-neon-xhigh}
SET=$(mktemp --suffix=.json)
printf '{"permissions":{"allow":["read_file(C:\\\\Users\\\\zcban\\\\SIITecHA_diNOO)","read_file(C:\\\\Users\\\\zcban\\\\siitec-org)","read_file(C:\\\\Users\\\\zcban\\\\siitec-work)"]}}\n' > "$SET"
cd /c/Users/zcban/SIITecHA_diNOO
/c/Users/zcban/AppData/Local/agy/bin/agy.exe -p "$(cat "$PF")" --model "$MODEL" --settings "$(cygpath -w "$SET")" --print-timeout 2400s > "$OUT" 2> "$OUT.err" &
APID=$!
kill_agy() { WP=$(cat /proc/$APID/winpid 2>/dev/null || true); kill -9 "$APID" 2>/dev/null || true
             [ -n "$WP" ] && taskkill //F //T //PID "$WP" > /dev/null 2>&1 || true; }
START=$(date +%s); SEEN=0
while kill -0 "$APID" 2>/dev/null; do
  NOW=$(date +%s)
  if grep -q 'END OF REPORT' "$OUT" 2>/dev/null; then
    [ "$SEEN" -eq 0 ] && SEEN=$NOW
    if [ $((NOW - SEEN)) -ge 60 ]; then echo "finished but did not exit within 60 s: killed" >> "$OUT.err"; kill_agy; break; fi
  fi
  if [ $((NOW - START)) -ge 2400 ]; then echo "ran 2400 s: killed" >> "$OUT.err"; kill_agy; break; fi
  sleep 5
done
wait "$APID" 2>/dev/null || true
echo "agy $MODEL done ($(( $(date +%s) - START )) s): $(wc -c < "$OUT") bytes, err: $(head -c 300 "$OUT.err")"

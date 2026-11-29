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
printf '{"permissions":{"allow":["read_file(C:\\\\Users\\\\zcban\\\\SIITecHA_diNOO)","read_file(C:\\\\Users\\\\zcban\\\\siitec-org)","read_file(%s)","write_file(%s)","edit_file(%s)"]}}\n' "$JWIN" "$JWIN" "$JWIN" > "$DIR/agy_settings.json"
PROMPT=$(python - "$HERE/try_brief.md" "$HYP" "$WIN" <<'EOF'
import sys
b = open(sys.argv[1], encoding="utf-8").read()
h = open(sys.argv[2], encoding="utf-8").read()
print(b.replace("{FOLDER}", sys.argv[3]).replace("{HYPOTHESIS}", h))
EOF
)
cd "$DIR"
/c/Users/zcban/AppData/Local/agy/bin/agy.exe -p "$PROMPT" --model "$MODEL" --settings "$DIR/agy_settings.json" --print-timeout 1500s > "$DIR/agy.md" 2> "$DIR/agy.err" || echo "agy exit $?" >> "$DIR/agy.err"
echo "$ID done: $(tail -3 "$DIR/agy.md" | tr '\n' ' ' | cut -c1-300)"

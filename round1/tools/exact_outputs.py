"""Exact outputs of a folder's my_filter on every saved candidate set, for refactors that must change nothing.
usage: python exact_outputs.py FOLDER OUT.json [--compare BASE.json]
Sets: train and rot (fp32 + fp16 candidates) and the held-out variant set (fp32 + fp16) = 712 runs.
Checks rule 1 exactly: every returned box must equal one of OWLv2's input boxes float for float (no rounding).
With --compare, prints every picture whose output differs from BASE.json and exits 1 if any does."""
import hashlib, json, os, sys
from pathlib import Path
import cv2, numpy as np

W = Path(os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work"))
F, OUT = Path(sys.argv[1]), sys.argv[2]
BASE = sys.argv[sys.argv.index("--compare") + 1] if "--compare" in sys.argv else None
tag = hashlib.sha1((F / "prompts.txt").read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:10]
RUNS = [("train", "siitec_round1_train", f"cands_{tag}.json"), ("rot", "siitec_round1_rot", f"cands_{tag}.json"),
        ("train16", "siitec_round1_train", f"cands_{tag}_16.json"), ("rot16", "siitec_round1_rot", f"cands_{tag}_16.json"),
        ("var", "siitec_round1_var", "var_cands.json"), ("var16", "siitec_round1_var", "var_cands_16.json")]
ns = {"np": np, "cv2": cv2}
exec(compile(open(F / "script.py", encoding="utf-8").read(), "<script>", "exec"), ns)
ns["_STORE"] = {}
result, outside, n = {}, [], 0
for name, st, cf in RUNS:
    cands = json.load(open(W / "analysis" / cf))
    cands = cands[st] if st in cands else next(iter(cands.values()))
    recs = json.load(open(W / st / "labels.json"))["images"]
    for r in recs:
        img = cv2.cvtColor(cv2.imread(str(W / st / "images" / r["file"])), cv2.COLOR_BGR2RGB)
        ds = cands.get(r["file"], [])
        given = {tuple(float(v) for v in d["box"]) for d in ds}
        out = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in ds])
        for d in out:
            if tuple(float(v) for v in d["box"]) not in given:
                outside.append(f"{name} {r['file']} {d['label']} {d['box']}")
        result[f"{name}/{r['file']}"] = sorted([d["label"], round(float(d["score"]), 6), [float(v) for v in d["box"]]] for d in out)
        n += 1
json.dump(result, open(OUT, "w"), sort_keys=True)
print(f"{n} runs, {sum(map(len, result.values()))} boxes returned, boxes not exactly an OWLv2 input box: {len(outside)}")
for line in outside[:10]:
    print("  NOT OWLv2:", line)
if BASE:
    base = json.load(open(BASE))
    diff = [k for k in sorted(set(base) | set(result)) if base.get(k) != result.get(k)]
    print(f"compared with {BASE}: {len(diff)} pictures differ")
    for k in diff[:20]:
        print("  DIFF", k, "base:", base.get(k), "now:", result.get(k))
    sys.exit(1 if diff or outside else 0)
sys.exit(1 if outside else 0)

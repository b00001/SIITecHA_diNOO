"""Sample pictures for the DINO-VII walkthrough → $SIITEC_WORK/explain_samples.pkl (what trace_v7.py reads).
Keeps the 7 pictures of the DINO-VI page and adds two that run DINO-VII's new rules:
  hole    : a hole picture where the hole spot removes a crack box (the picture where the rule removes the most errors)
  scratch : a scratch picture where a large container box is replaced by its children (same test)
usage: python samples_dino7.py      (needs SIITEC_WORK with siitec_round1_train + cache.pt, SIITEC_ORG)"""
import json, os, pickle, sys
from pathlib import Path
import numpy as np, cv2, torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = Path(os.environ["SIITEC_WORK"])
sys.path.insert(0, os.environ["SIITEC_ORG"])
sys.path.insert(0, str(ROOT / "round1" / "tools"))
import siitec_owl as so, siitec_ui as ui

V = ROOT / "round1" / "dino_vii"
top = WORK / "siitec_round1_train"
lab = json.load(open(top / "labels.json"))
recs, classes = lab["images"], lab["classes"]
F = so.Finder()
cands = F.find(torch.load(WORK / "cache.pt"), recs, ui.parse_prompts((V / "prompts.txt").read_text(encoding="utf-8"), classes)[0])
src = (V / "script.py").read_text(encoding="utf-8")


def run(i, **over):
    ns = {"np": np, "cv2": cv2}
    exec(compile(src, "script.py", "exec"), ns)
    ns.update(over)
    img = so.read_rgb(top / "images" / recs[i]["file"])
    return ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in cands[i]])


def errors(out, r):
    hit, ans = so.match(out, r["boxes"])
    return (len(hit) - sum(hit)) + (len(ans) - sum(ans))


def right(out, r):
    return errors(out, r) == 0


old = json.load(open(HERE / "page" / "trace.json", encoding="utf-8"))["samples"]
pick = {k: next(i for i, r in enumerate(recs) if r["file"] == v["file"]) for k, v in old.items()}
for key, label, off in (("hole", "hazelnut_hole", {"HOLE_SUPPRESS_SCORE": None}),
                        ("scratch", "metal_nut_scratch", {"CONT_AREA": None})):
    gain = [(errors(run(i, **off), r) - errors(run(i), r), right(run(i), r), -i) for i, r in enumerate(recs)
            if any(b["label"] == label for b in r["boxes"])]
    best = max(gain)
    if best[0] <= 0:
        sys.exit(f"no picture where the {key} rule removes an error")
    pick[key] = -best[2]
save = {}
for k, i in pick.items():
    r = recs[i]
    save[k] = {"i": i, "file": r["file"], "cat": r["category"], "gt": [b["label"] for b in r["boxes"]],
               "cands": cands[i], "answers": r["boxes"]}
    print(k, r["file"], "->", [(o["label"], round(o["score"], 3)) for o in run(i)], "right" if right(run(i), r) else "WRONG")
pickle.dump(save, open(WORK / "explain_samples.pkl", "wb"))
print("saved", WORK / "explain_samples.pkl")

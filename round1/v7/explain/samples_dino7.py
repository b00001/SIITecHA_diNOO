"""Sample pictures for the DINO-VII walkthrough → $SIITEC_WORK/explain_samples.pkl (what trace_v7.py reads).
Keeps the pictures already on the page and adds one per DINO-VII rule, chosen as the picture of that kind
where switching the rule off adds the most errors (ties: a fully right picture, then the first file):
  hole     : hole pictures   · the hole spot removes a crack box            (HOLE_SUPPRESS_SCORE)
  scratch  : scratch pictures · a large container box replaced by its children (CONT_AREA)
  polar    : small-chip bottles · polar fallback keeps a chip box on an empty bottle (POLAR_TIER, v3)
  line     : scratch pictures · a confident scratch vouches for a box on its band (LINE_SUP, v2)
  fissure  : any hazelnut · a large crack box needs a local dark fissure (CRACK_LOC_MIN, v3)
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


STORE = {}


def run(i, **over):
    ns = {"np": np, "cv2": cv2}
    exec(compile(src, "script.py", "exec"), ns)
    ns["_STORE"] = STORE          # image maps depend only on the picture and their own parameters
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
has = lambda label: (lambda r: any(b["label"] == label for b in r["boxes"]))
RULES = (("hole", has("hazelnut_hole"), {"HOLE_SUPPRESS_SCORE": None}),
         ("scratch", has("metal_nut_scratch"), {"CONT_AREA": None}),
         ("polar", has("bottle_broken_small"), {"POLAR_TIER": {}}),
         ("line", has("metal_nut_scratch"), {"LINE_SUP": None}),
         ("fissure", lambda r: r["category"] == "hazelnut", {"CRACK_LOC_MIN": None}))
for key, want, off in RULES:
    gain = [(errors(run(i, **off), r) - errors(run(i), r), right(run(i), r), -i) for i, r in enumerate(recs) if want(r)]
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

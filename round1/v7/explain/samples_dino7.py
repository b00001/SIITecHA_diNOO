"""Sample pictures for the DINO-VII walkthrough → $SIITEC_WORK/explain_samples.pkl (what trace_v7.py reads).
Keeps the pictures already on the page and adds one per DINO-VII rule, chosen as the picture of that kind
where switching the rule off adds the most errors (ties: a fully right picture, then the first file).
The upright train set is searched first; the rotated/mirrored copy only when no upright picture gains:
  hole     : hole pictures   · the hole spot removes a crack box            (HOLE_SUPPRESS_SCORE)
  scratch  : scratch pictures · a large container box replaced by its children (CONT_AREA)
  polar    : small-chip bottles · polar fallback keeps a chip box on an empty bottle (POLAR_TIER, v3)
  line     : scratch pictures · a confident scratch vouches for a box on its band (LINE_SUP, v2)
  fissure  : any hazelnut · a large crack box needs a local dark fissure (CRACK_LOC_MIN, v3)
  ink      : colour-stain nuts · a dark-ink stain gets the colour boost and is not a bent tab (DARK_INK_FRAC, v4)
Each sample records its set ("siitec_round1_train" or "siitec_round1_rot"): both sets use the same file names.
usage: python samples_dino7.py      (needs SIITEC_WORK with both sets + cache.pt / cache_rot.pt, SIITEC_ORG)"""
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
TRAIN, ROT = "siitec_round1_train", "siitec_round1_rot"
CACHE = {TRAIN: "cache.pt", ROT: "cache_rot.pt"}
classes = json.load(open(WORK / TRAIN / "labels.json"))["classes"]
prompts = ui.parse_prompts((V / "prompts.txt").read_text(encoding="utf-8"), classes)[0]
src = (V / "script.py").read_text(encoding="utf-8")
F = so.Finder()
SETS = {}


def load(name):
    """records and OWLv2 candidates of one picture set (the 1.3 GB cache is loaded once, on first use)"""
    if name not in SETS:
        recs = json.load(open(WORK / name / "labels.json"))["images"]
        SETS[name] = (recs, F.find(torch.load(WORK / CACHE[name]), recs, prompts))
    return SETS[name]


STORE = {}


def run(name, i, **over):
    ns = {"np": np, "cv2": cv2}
    exec(compile(src, "script.py", "exec"), ns)
    ns["_STORE"] = STORE          # image maps depend only on the picture and their own parameters
    ns.update(over)
    recs, cands = load(name)
    img = so.read_rgb(WORK / name / "images" / recs[i]["file"])
    return ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in cands[i]])


def errors(out, r):
    hit, ans = so.match(out, r["boxes"])
    return (len(hit) - sum(hit)) + (len(ans) - sum(ans))


def right(out, r):
    return errors(out, r) == 0


has = lambda label: (lambda r: any(b["label"] == label for b in r["boxes"]))
RULES = (("hole", has("hazelnut_hole"), {"HOLE_SUPPRESS_SCORE": None}),
         ("scratch", has("metal_nut_scratch"), {"CONT_AREA": None}),
         ("polar", has("bottle_broken_small"), {"POLAR_TIER": {}}),
         ("line", has("metal_nut_scratch"), {"LINE_SUP": None}),
         ("fissure", lambda r: r["category"] == "hazelnut", {"CRACK_LOC_MIN": None}),
         ("ink", has("metal_nut_color"), {"DARK_INK_FRAC": None}))

old = json.load(open(HERE / "page" / "trace.json", encoding="utf-8"))["samples"]
pick = {}
for k, v in old.items():
    if k not in dict((r[0], 0) for r in RULES):
        name = v.get("set", TRAIN)
        pick[k] = (name, next(i for i, r in enumerate(load(name)[0]) if r["file"] == v["file"]))
for key, want, off in RULES:
    for name in (TRAIN, ROT):
        recs = load(name)[0]
        gain = [(errors(run(name, i, **off), r) - errors(run(name, i), r), right(run(name, i), r), -i)
                for i, r in enumerate(recs) if want(r)]
        best = max(gain)
        if best[0] > 0:
            pick[key] = (name, -best[2])
            break
    else:
        sys.exit(f"no picture in either set where the {key} rule removes an error")
save = {}
for k, (name, i) in pick.items():
    recs, cands = load(name)
    r = recs[i]
    save[k] = {"i": i, "set": name, "file": r["file"], "cat": r["category"], "gt": [b["label"] for b in r["boxes"]],
               "cands": cands[i], "answers": r["boxes"]}
    out = run(name, i)
    print(k, name, r["file"], "->", [(o["label"], round(o["score"], 3)) for o in out], "right" if right(out, r) else "WRONG")
pickle.dump(save, open(WORK / "explain_samples.pkl", "wb"))
print("saved", WORK / "explain_samples.pkl")

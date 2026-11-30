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
  stain    : colour-stain nuts · no colour box passed, the OWLv2 box over a clear stain blob is kept (STAIN_MIN_PX, v5)
  amber    : any bottle · a weak broken_large box on an unbroken amber ring is dropped (BL_WEAK_MAX, v5)
  shatter  : any bottle · chip/contamination boxes inside a wide amber-ring gap are dropped (SHATTER_AMBER_DEG, v5)
  shoulder : any bottle · a bright line across the shoulder backs contamination over a weak chip (CONTAM_SHLDR_LO, v6)
  notch    : bent nuts · on a nut with no box left, a bent box bright in the notch outside the nut (EXT_DELTA, DINO-VIII)
  liquid   : contaminated bottles · bore brighter and warmer than the lip ring keeps the centre box (LIQ_INV_DL, DINO-VIII)
A rule is tried only when the walkthrough's script has its setting. WALK=vii / viii (walk_config.py) picks the
script, the sample file and the page whose pictures are kept (DINO-VIII starts from the DINO-VII page).
Each sample records its set ("siitec_round1_train" or "siitec_round1_rot"): both sets use the same file names.
usage: python samples_dino7.py      (needs SIITEC_WORK with both sets + cache.pt / cache_rot.pt, SIITEC_ORG)"""
import hashlib, json, os, pickle, re, sys
from pathlib import Path
import numpy as np, cv2, torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = Path(os.environ["SIITEC_WORK"])
sys.path.insert(0, os.environ["SIITEC_ORG"])
sys.path.insert(0, str(ROOT / "round1" / "tools"))
import siitec_owl as so, siitec_ui as ui
sys.path.insert(0, str(HERE))
from walk_config import C

V = C["script"]
TRAIN, ROT = "siitec_round1_train", "siitec_round1_rot"
CACHE = {TRAIN: "cache.pt", ROT: "cache_rot.pt"}
classes = json.load(open(WORK / TRAIN / "labels.json"))["classes"]
prompts = ui.parse_prompts((V / "prompts.txt").read_text(encoding="utf-8"), classes)[0]
src = (V / "script.py").read_text(encoding="utf-8")
F = so.Finder()
SETS = {}
# float16 candidates (what Colab's T4 sees) come from the dump made by round1/tools/set_cands.py for these prompts
TAG = hashlib.sha1((V / "prompts.txt").read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:10]
DUMP16 = WORK / "analysis" / f"cands_{TAG}_16.json"
SOURCES = [(TRAIN, False), (ROT, False)] + ([(TRAIN, True), (ROT, True)] if DUMP16.exists() else [])


def load(name, fp16=False):
    """records and OWLv2 candidates of one picture set (fp32 from the 1.3 GB cache, fp16 from the dump), loaded once"""
    if (name, fp16) not in SETS:
        recs = json.load(open(WORK / name / "labels.json"))["images"]
        if fp16:
            dump = json.load(open(DUMP16))[name]
            SETS[(name, fp16)] = (recs, [dump[r["file"]] for r in recs])
        else:
            SETS[(name, fp16)] = (recs, F.find(torch.load(WORK / CACHE[name]), recs, prompts))
    return SETS[(name, fp16)]


STORE = {}


def run(name, fp16, i, **over):
    ns = {"np": np, "cv2": cv2}
    exec(compile(src, "script.py", "exec"), ns)
    ns["_STORE"] = STORE          # image maps depend only on the picture and their own parameters
    ns.update(over)
    recs, cands = load(name, fp16)
    img = so.read_rgb(WORK / name / "images" / recs[i]["file"])
    return ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in cands[i]])


def errors(out, r):
    hit, ans = so.match(out, r["boxes"])
    return (len(hit) - sum(hit)) + (len(ans) - sum(ans))


def right(out, r):
    return errors(out, r) == 0


def boxes(out):
    return sorted((d["label"], tuple(round(float(v), 1) for v in d["box"])) for d in out)


has = lambda label: (lambda r: any(b["label"] == label for b in r["boxes"]))
part = lambda name: (lambda r: r["category"] == name)
RULES = (("hole", has("hazelnut_hole"), {"HOLE_SUPPRESS_SCORE": None}),
         ("scratch", has("metal_nut_scratch"), {"CONT_AREA": None}),
         ("polar", has("bottle_broken_small"), {"POLAR_TIER": {}}),
         ("line", has("metal_nut_scratch"), {"LINE_SUP": None}),
         ("fissure", part("hazelnut"), {"CRACK_LOC_MIN": None}),
         ("ink", has("metal_nut_color"), {"DARK_INK_FRAC": None}),
         ("stain", has("metal_nut_color"), {"STAIN_MIN_PX": None}),
         ("amber", part("bottle"), {"BL_WEAK_MAX": None}),
         ("shatter", part("bottle"), {"SHATTER_AMBER_DEG": None}),
         ("shoulder", part("bottle"), {"CONTAM_SHLDR_LO": None}),
         ("notch", has("metal_nut_bent"), {"EXT_DELTA": None}),
         ("liquid", has("bottle_contamination"), {"LIQ_INV_DL": None}),
         ("lipchip", has("bottle_broken_small"), {"LIP_EDGE_Z": None}),
         ("holelo", has("hazelnut_hole"), {"HOLE_SPOT_LO": None}),
         ("hairline", has("hazelnut_hole"), {"HOLE_EXT_MIN_PX": None}),
         ("pair", has("metal_nut_scratch"), {"LINE_PAIR_LO": None}),
         ("wide", part("bottle"), {"WIDE_ARC_MIN": None}),
         ("crackgate", part("hazelnut"), {"CRACK_LOC_GATE_LO": None}),
         ("bore", part("bottle"), {"CONTAM_BORE_GRAD_MIN": None}))
RULES = tuple(r for r in RULES if all(re.search(rf"^{k} = ", src, re.M) for k in r[2]))

old_page = C["page"] / "trace.json" if (C["page"] / "trace.json").exists() else HERE / "page" / "trace.json"
old = json.load(open(old_page, encoding="utf-8"))["samples"]


def old_pick(v):
    name, fp16 = v.get("set", TRAIN), bool(v.get("fp16"))
    return (name, fp16, next(i for i, r in enumerate(load(name, fp16)[0]) if r["file"] == v["file"]))


pick = {k: old_pick(v) for k, v in old.items() if k not in dict((r[0], 0) for r in RULES)}
for key, want, off in RULES:
    found = {}
    for name, fp16 in SOURCES:
        rows = []
        for i, r in enumerate(load(name, fp16)[0]):
            if want(r):
                on_out, off_out = run(name, fp16, i), run(name, fp16, i, **off)
                rows.append((errors(off_out, r) - errors(on_out, r), boxes(off_out) != boxes(on_out), right(on_out, r), -i))
        best = max(rows)
        found[(name, fp16)] = best
        if best[0] > 0:
            chosen = (name, fp16, -best[3])
            break
    else:
        # a later rule can cover the same picture (v5's stain rescue also fixes v4's ink picture): show a picture where
        # switching the rule off still changes the boxes, or keep the one already on the page, or leave the rule out
        changed = [(f[2], src_ == (TRAIN, False), src_, -f[3]) for src_, f in found.items() if f[1]]
        if changed:
            best = max(changed)
            chosen = (*best[2], best[3])
            print(f"{key}: no picture where the rule removes an error any more; showing one where it changes the boxes")
        elif key in old:
            chosen = old_pick(old[key])
            print(f"{key}: the rule no longer changes any picture; keeping the picture already on the page")
        else:
            print(f"{key}: the rule changes no picture in any set or precision; no sample for it")
            continue
    same = next((k for k, v in pick.items() if v == chosen), None)
    if same:                     # the rule's picture is already a sample: its functions run there, no second copy
        print(f"{key}: same picture as sample '{same}'")
        continue
    pick[key] = chosen
save = {}
for k, (name, fp16, i) in pick.items():
    recs, cands = load(name, fp16)
    r = recs[i]
    save[k] = {"i": i, "set": name, "fp16": fp16, "file": r["file"], "cat": r["category"],
               "gt": [b["label"] for b in r["boxes"]], "cands": cands[i], "answers": r["boxes"]}
    out = run(name, fp16, i)
    print(k, name, "fp16" if fp16 else "fp32", r["file"], "->", [(o["label"], round(o["score"], 3)) for o in out],
          "right" if right(out, r) else "WRONG")
pickle.dump(save, open(WORK / C["pkl"], "wb"))
print("saved", WORK / C["pkl"])

"""Pass 1: run v7 on every training picture, pick one sample picture per code path, save their OWLv2 candidates."""
import sys, json, pickle, numpy as np, cv2
sys.path.insert(0, "/home/user/work")
from harness import *          # FOLDER, RECS, CLASSES, IMGS, candidates(), load_script(), parse()
V7 = "/home/user/siteckm/round1/v7/"
ns = load_script(open(V7 + "script.py").read())
cands = candidates(parse(open(V7 + "prompts.txt").read()))
iou = ns["iou"]
rows = []
for i, (r, img, ds) in enumerate(zip(RECS, IMGS, cands)):
    out = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in ds])
    gt = r["boxes"]
    tp = [o for o in out if any(g["label"] == o["label"] and iou(o["box"], g["box"]) >= 0.3 for g in gt)]
    cand_boxes = [d["box"] for d in ds]
    rows.append(dict(i=i, file=r["file"], cat=r["category"], gt=[g["label"] for g in gt], out=[(o["label"], round(o["score"], 4)) for o in out],
                     ok=len(tp) == len(out) == len(gt),
                     low=[o["label"] for o in out if o["score"] < ns["THRESHOLD"][o["label"]]],
                     moved=[o["label"] for o in out if not any(np.allclose(o["box"], b) for b in cand_boxes)]))
def first(pred):
    return next(x for x in rows if pred(x))
pick = {
 "bent":   first(lambda x: x["gt"] and x["gt"][0] == "metal_nut_bent" and x["ok"] and "metal_nut_bent" in x["low"] or False) if any(x["gt"] and x["gt"][0] == "metal_nut_bent" and x["ok"] and "metal_nut_bent" in x["low"] for x in rows) else first(lambda x: x["gt"] and x["gt"][0] == "metal_nut_bent" and x["ok"]),
 "flip":   first(lambda x: x["gt"] and x["gt"][0] == "metal_nut_flip"),
 "color":  first(lambda x: x["gt"] and x["gt"][0] == "metal_nut_color" and x["ok"] and "metal_nut_color" in x["low"]),
 "crack":  first(lambda x: x["gt"] and x["gt"][0] == "hazelnut_crack" and x["ok"] and "hazelnut_crack" in x["moved"]),
 "print":  first(lambda x: x["gt"] and x["gt"][0] == "hazelnut_print" and x["ok"]),
 "small":  first(lambda x: x["gt"] and x["gt"][0] == "bottle_broken_small" and x["ok"] and "bottle_broken_small" in x["low"]),
 "good":   first(lambda x: not x["gt"] and x["cat"] == "hazelnut" and not x["out"]),
}
for k, v in pick.items(): print(k, v)
save = {k: dict(v, cands=cands[v["i"]], answers=RECS[v["i"]]["boxes"]) for k, v in pick.items()}
pickle.dump(save, open("/home/user/work/explain_samples.pkl", "wb"))
print("stats: low-accepted", sum(bool(x["low"]) for x in rows), "wbf-moved", sum(bool(x["moved"]) for x in rows))

import sys, pickle, json, numpy as np
sys.path.insert(0, "/home/user/work"); sys.path.insert(0, "/home/user/siitec-hackathon-2026/round1")
from blobs import blobs_from
import siitec_owl as so
cat, pkl = sys.argv[1], sys.argv[2]; norm = sys.argv[4] == "1" if len(sys.argv) > 4 else False
AN = pickle.load(open(pkl, "rb"))
sets = [json.load(open(f"/home/user/work/{n}/labels.json"))["images"] for n in ("siitec_round1_train", "siitec_round1_rot")]
for thr in [float(x) for x in sys.argv[3].split(",")]:
  for k in (9, 15, 25):
    res = []
    for si, recs in enumerate(sets):
        for i, r in enumerate(recs):
            if r["category"] != cat: continue
            bl = blobs_from(AN[(si, i)], r["width"], thr, k, norm=norm)
            if not bl: res.append((0, bool(r["boxes"]), False)); continue
            b = max(bl, key=lambda b: b["mass"])
            hit = any(so._iou(b["box"], g["box"]) >= 0.3 for g in r["boxes"])
            res.append((b["mass"], bool(r["boxes"]), hit))
    # class-agnostic: keep top blob if mass > t ; F1 over defect boxes ~ images
    ngt = sum(1 for _, d, _ in res if d); best = (0,)
    for t in sorted(set(m for m, _, _ in res)):
        tp = sum(1 for m, d, h in res if m >= t and h); fp = sum(1 for m, d, h in res if m >= t and not h)
        f = 2*tp/(2*tp+fp+ngt-tp)
        if f > best[0]: best = (round(f, 3), round(t, 1), tp, fp, ngt - tp)
    print(f"thr={thr} k={k}: top-blob hits {sum(h for _,_,h in res)}/{ngt}  best agnostic F1 {best}")

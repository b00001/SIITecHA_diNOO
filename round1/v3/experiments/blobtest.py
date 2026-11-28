import sys, pickle, json, numpy as np
sys.path.insert(0, "/home/user/work"); sys.path.insert(0, "/home/user/siitec-hackathon-2026/round1")
from blobs import blobs_from
import siitec_owl as so
cat, pkl = sys.argv[1], sys.argv[2]
AN = pickle.load(open(pkl, "rb"))
sets = [json.load(open(f"/home/user/work/{n}/labels.json"))["images"] for n in ("siitec_round1_train", "siitec_round1_rot")]
for thr in [float(x) for x in sys.argv[3].split(",")]:
  for k in (5, 9, 15):
    hit = tot = 0; fp_good = 0; nb = 0; fp_all = 0
    for si, recs in enumerate(sets):
        for i, r in enumerate(recs):
            if r["category"] != cat: continue
            bl = blobs_from(AN[(si, i)], r["width"], thr, k)
            nb += len(bl); gts = r["boxes"]; tot += len(gts)
            hit += sum(any(so._iou(b["box"], g["box"]) >= 0.3 for b in bl) for g in gts)
            fp_all += sum(1 for b in bl if not any(so._iou(b["box"], g["box"]) >= 0.3 for g in gts))
            if not gts: fp_good += len(bl)
    print(f"thr={thr} k={k}: recall {hit}/{tot}  blobs={nb}  unmatched={fp_all} (on good imgs {fp_good})")

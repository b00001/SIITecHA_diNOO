import sys, numpy as np, collections
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = "/home/user/siteckm/round1/v3/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read())); fd = h2.run(ns, cds)
for c in sys.argv[1].split(","):
    print(c)
    for S, found in zip(h2.SETS, fd):
        for r, f in zip(S["recs"], found):
            mine = [d for d in f if d["label"] == c]
            if not mine: continue
            fh, _ = so.match(mine, [g for g in r["boxes"] if g["label"] == c])
            W = r["width"]
            for d, h in zip(mine, fh):
                if h: continue
                x1, y1, x2, y2 = d["box"]; sz = (x2-x1)*(y2-y1)/W/W; rr = np.hypot((x1+x2)/2/W-.5, (y1+y2)/2/W-.5)
                truth = r["boxes"][0]["label"] if r["boxes"] else "good"
                best_iou = max([so._iou(d["box"], g["box"]) for g in r["boxes"]] or [0])
                print(f"   FP on {truth:22s} score={d['score']:.3f} size={sz:.3f} r={rr:.2f} iou_any_gt={best_iou:.2f}")

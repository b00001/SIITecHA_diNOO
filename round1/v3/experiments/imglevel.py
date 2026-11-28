import sys, numpy as np, collections
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v3/"
cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
for part in ("bottle", "hazelnut", "metal_nut"):
    classes = [c for c in h2.CLASSES if c.startswith(part) and c not in ("metal_nut_flip", "hazelnut_print")]
    # per image: whole-object score per class = max score of boxes with size > 0.3
    data = []
    for S, cd in zip(h2.SETS, cds):
        for r, ds in zip(S["recs"], cd):
            if r["category"] != part: continue
            W = r["width"]; truth = r["boxes"][0]["label"] if r["boxes"] else "good"
            if truth in ("metal_nut_flip", "hazelnut_print"): continue
            v = {}
            for c in classes:
                big = [d["score"] for d in ds if d["label"] == c and (d["box"][2]-d["box"][0])*(d["box"][3]-d["box"][1])/W/W > 0.3]
                v[c] = max(big) if big else 0.0
            data.append((truth, v))
    print(part)
    for c in classes:
        # AUROC of whole-box score for "image has class c" vs rest
        pos = [v[c] for t, v in data if t == c]; neg = [v[c] for t, v in data if t != c]
        auc = np.mean([[p > n for n in neg] for p in pos]) if pos else 0
        print(f"   {c:22s} AUROC={auc:.3f}  pos med={np.median(pos):.3f}  neg med={np.median(neg):.3f}")
    # argmax classification among defect images
    ok = sum(1 for t, v in data if t != "good" and max(v, key=v.get) == t); n = sum(1 for t, _ in data if t != "good")
    print(f"   argmax accuracy on defect images: {ok}/{n}")

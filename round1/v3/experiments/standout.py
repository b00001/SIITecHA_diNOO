import sys, numpy as np
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = "/home/user/siteckm/round1/v3/"
CDS = h2.cands(h2.parse(open(P + "prompts.txt").read()))
RAD = {"metal_nut_scratch": (0.12, 0.5), "metal_nut_bent": (0.18, 0.5), "metal_nut_color": (0.12, 0.5), "bottle_broken_small": (0.12, 0.45)}
SZ = {"metal_nut_scratch": (0.02, 0.5), "bottle_broken_large": (0.05, 0.9)}
TOPK = {"metal_nut_scratch": 2}
def rows(c):
    out = []
    for S, cd in zip(h2.SETS, CDS):
        for r, ds in zip(S["recs"], cd):
            if not c.startswith(r["category"]): continue
            W = r["width"]; gts = [b for b in r["boxes"] if b["label"] == c]
            allc = sorted([d["score"] for d in ds if d["label"] == c], reverse=True)
            med = float(np.median(allc[1:])) if len(allc) > 1 else 1e-3
            mine = []
            for d in ds:
                if d["label"] != c: continue
                x1, y1, x2, y2 = d["box"]; rr = np.hypot((x1+x2)/2/W-.5, (y1+y2)/2/W-.5); sz = (x2-x1)*(y2-y1)/W/W
                lo, hi = RAD.get(c, (0, 1)); a, b = SZ.get(c, (0.0005, 0.5))
                if lo <= rr <= hi and a <= sz <= b: mine.append(dict(d, med=med, gap=(d["score"] - (allc[1] if len(allc) > 1 else 0))))
            out.append((mine, gts))
    return out
def best(rs, key, k):
    pts = []; ngt = 0
    for mine, gts in rs:
        ngt += len(gts); sel = sorted(mine, key=lambda d: -key(d))[:k]
        fh, _ = so.match([dict(d, score=key(d)) for d in sel], gts); pts += [(key(d), h) for d, h in zip(sel, fh)]
    pts.sort(key=lambda x: -x[0]); tp = fp = 0; b = (0,)
    for s, h in pts:
        tp += h; fp += not h; f = 2*tp/(2*tp+fp+ngt-tp)
        if f > b[0]: b = (round(f, 3), round(float(s), 4), tp, fp, ngt-tp)
    return b
K = [("s", lambda d: d["score"]), ("s/med", lambda d: d["score"]/(d["med"]+1e-4)), ("s-med", lambda d: d["score"]-d["med"]),
     ("s*sqrt(s/med)", lambda d: d["score"]*np.sqrt(d["score"]/(d["med"]+1e-4))), ("log s + .5log(s/med)", lambda d: np.log(d["score"]) + 0.5*np.log(d["score"]/(d["med"]+1e-4)))]
for c in h2.CLASSES:
    if c in ("metal_nut_flip", "hazelnut_print"): continue
    rs = rows(c); print(f"{c:22s}", "  ".join(f"{n}={best(rs, k, TOPK.get(c, 1))[0]:.3f}" for n, k in K))

import sys, numpy as np, pickle
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
AN = pickle.load(open("/home/user/work/nut_anom.pkl", "rb"))
v2 = "/home/user/siteckm/round1/v2/"
prompts = h2.parse(open(v2 + "prompts.txt").read())
CDS = h2.cands(prompts)
RADIUS = {"metal_nut_bent": (0.18, 0.5), "metal_nut_color": (0.12, 0.5), "metal_nut_scratch": (0.12, 0.5)}
def box_feats(c):
    rows = []   # per picture: list of (owl, anom_mean, anom_p90, size, hit) + ngt
    for si, (S, cd) in enumerate(zip(h2.SETS, CDS)):
        for i, (r, ds) in enumerate(zip(S["recs"], cd)):
            if r["category"] != "metal_nut": continue
            an = AN[(si, i)].astype(np.float32); W = r["width"]; k = 256 / W
            base = np.median(an[an > 0]) + 1e-6
            gts = [b for b in r["boxes"] if b["label"] == c]
            mine = []
            for d in ds:
                if d["label"] != c: continue
                x1, y1, x2, y2 = d["box"]; cx, cy = (x1+x2)/2/W - .5, (y1+y2)/2/W - .5
                rr = np.hypot(cx, cy); lo, hi = RADIUS[c]
                size = (x2-x1)*(y2-y1)/W/W
                if not (lo <= rr <= hi) or size > 0.5: continue
                a = an[max(0,int(y1*k)):int(y2*k)+1, max(0,int(x1*k)):int(x2*k)+1]
                mine.append(dict(d, am=float(a.mean())/base if a.size else 0, ap=float(np.percentile(a, 90))/base if a.size else 0, size=size))
            rows.append((mine, gts))
    return rows
def best_f1(rows, key, topk=1):
    pts = []; ngt = 0
    for mine, gts in rows:
        ngt += len(gts)
        sel = sorted(mine, key=lambda d: -key(d))[:topk]
        fh, _ = so.match([dict(d, score=key(d)) for d in sel], gts)
        pts += [(key(d), h) for d, h in zip(sel, fh)]
    pts.sort(key=lambda x: -x[0]); tp = fp = 0; best = (0, 0)
    for s, h in pts:
        tp += h; fp += not h; f = 2*tp/(2*tp+fp+ngt-tp)
        if f > best[0]: best = (round(f, 3), round(s, 4), tp, fp, ngt - tp)
    return best
for c in ["metal_nut_bent", "metal_nut_color", "metal_nut_scratch"]:
    rows = box_feats(c); print(c)
    for name, key in [("owl", lambda d: d["score"]), ("anom_mean", lambda d: d["am"]), ("anom_p90", lambda d: d["ap"]),
                      ("owl*am", lambda d: d["score"]*d["am"]), ("owl*am^2", lambda d: d["score"]*d["am"]**2),
                      ("owl*ap", lambda d: d["score"]*d["ap"]), ("owl*ap^2", lambda d: d["score"]*d["ap"]**2), ("owl^.5*ap", lambda d: d["score"]**.5*d["ap"])]:
        print(f"   {name:10s}", best_f1(rows, key), " top2:", best_f1(rows, key, 2))

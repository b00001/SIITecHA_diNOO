import sys, numpy as np, pickle
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
v2 = "/home/user/siteckm/round1/v2/"
CDS = h2.cands(h2.parse(open(v2 + "prompts.txt").read()))
def rows_for(c, an_map, part, radius=(0, 1), size_rng=(0.0005, 0.9), mask_r=0.48):
    rows = []
    for si, (S, cd) in enumerate(zip(h2.SETS, CDS)):
        for i, (r, ds) in enumerate(zip(S["recs"], cd)):
            if r["category"] != part: continue
            an = an_map[(si, i)].astype(np.float32); W = r["width"]; k = 256 / W
            yy, xx = np.mgrid[:256, :256]; an[(xx-128)**2 + (yy-128)**2 > (mask_r*256)**2] = 0
            base = np.median(an[an > 0]) + 1e-6
            gts = [b for b in r["boxes"] if b["label"] == c]; mine = []
            for d in ds:
                if d["label"] != c: continue
                x1, y1, x2, y2 = d["box"]; rr = np.hypot((x1+x2)/2/W-.5, (y1+y2)/2/W-.5); size = (x2-x1)*(y2-y1)/W/W
                if not (radius[0] <= rr <= radius[1]) or not (size_rng[0] <= size <= size_rng[1]): continue
                a = an[max(0,int(y1*k)):int(y2*k)+1, max(0,int(x1*k)):int(x2*k)+1]
                if not a.size: continue
                mine.append(dict(d, am=float(a.mean())/base, ap=float(np.percentile(a, 90))/base, amax=float(a.max())/base, size=size))
            rows.append((mine, gts))
    return rows
def best_f1(rows, key, topk=1):
    pts = []; ngt = 0
    for mine, gts in rows:
        ngt += len(gts); sel = sorted(mine, key=lambda d: -key(d))[:topk]
        fh, _ = so.match([dict(d, score=key(d)) for d in sel], gts); pts += [(key(d), h) for d, h in zip(sel, fh)]
    pts.sort(key=lambda x: -x[0]); tp = fp = 0; best = (0,)
    for s, h in pts:
        tp += h; fp += not h; f = 2*tp/(2*tp+fp+ngt-tp)
        if f > best[0]: best = (round(f, 3), round(float(s), 4), tp, fp, ngt - tp)
    return best
KEYS = [("owl", lambda d: d["score"]), ("ap", lambda d: d["ap"]), ("amax", lambda d: d["amax"]),
        ("owl*am", lambda d: d["score"]*d["am"]), ("owl*ap", lambda d: d["score"]*d["ap"]), ("owl*amax", lambda d: d["score"]*d["amax"]),
        ("owl^.5*ap", lambda d: d["score"]**.5*d["ap"]), ("owl*ap^2", lambda d: d["score"]*d["ap"]**2)]
if __name__ == "__main__":
    AN = pickle.load(open("/home/user/work/bottle_anom.pkl", "rb"))
    for c, kw in [("bottle_broken_large", dict(size_rng=(0.05, 0.9))), ("bottle_broken_small", dict(radius=(0.12, 0.45))), ("bottle_contamination", {})]:
        rows = rows_for(c, AN, "bottle", **kw); print(c)
        for n, k in KEYS: print(f"   {n:10s}", best_f1(rows, k), " top2:", best_f1(rows, k, 2))

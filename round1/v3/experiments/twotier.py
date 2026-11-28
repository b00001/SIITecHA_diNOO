import sys, pickle, numpy as np
sys.path.insert(0, "/home/user/work")
from boxan2 import rows_for, best_f1
import siitec_owl as so
def f1_rule(rows, th_hi, th_lo, feat, A, topk=1):
    ngt = tp = fp = 0
    for mine, gts in rows:
        ngt += len(gts)
        ok = [d for d in mine if d["score"] >= th_hi or (d["score"] >= th_lo and d[feat] >= A)]
        sel = sorted(ok, key=lambda d: -d["score"])[:topk]
        fh, _ = so.match(sel, gts); tp += sum(fh); fp += len(fh) - sum(fh)
    return 2*tp/(2*tp+fp+ngt-tp), tp, fp, ngt-tp
def search(rows, topk=1):
    sc = np.array([d["score"] for m, _ in rows for d in m])
    his = np.quantile(sc, [0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995]) if len(sc) else [1]
    base = max((f1_rule(rows, h, h, "am", 0, topk) + (h,) for h in his), key=lambda x: x[0])
    best = (base[0], "single", round(base[4], 4), base[1:4])
    for feat in ("am", "ap", "amax"):
        fv = np.array([d[feat] for m, _ in rows for d in m])
        for h in his:
            for lo_m in (0.15, 0.3, 0.5, 0.7):
                for A in np.quantile(fv, [0.5, 0.7, 0.8, 0.9, 0.95, 0.98]):
                    r = f1_rule(rows, h, h*lo_m, feat, A, topk)
                    if r[0] > best[0] + 1e-9: best = (r[0], feat, (round(h, 4), round(h*lo_m, 4), round(float(A), 2)), r[1:])
    return best
if __name__ == "__main__":
    B = pickle.load(open("/home/user/work/bottle_anom.pkl", "rb")); N = pickle.load(open("/home/user/work/nut_anom.pkl", "rb"))
    jobs = [("bottle_broken_large", B, "bottle", dict(size_rng=(0.05, 0.9)), 1), ("bottle_broken_small", B, "bottle", dict(radius=(0.12, 0.45), size_rng=(0.0005, 0.5)), 1),
            ("bottle_contamination", B, "bottle", dict(size_rng=(0.0005, 0.5)), 1),
            ("metal_nut_bent", N, "metal_nut", dict(radius=(0.18, 0.5), size_rng=(0.0005, 0.5), mask_r=0.5), 1),
            ("metal_nut_color", N, "metal_nut", dict(radius=(0.12, 0.5), size_rng=(0.0005, 0.5), mask_r=0.5), 1),
            ("metal_nut_scratch", N, "metal_nut", dict(radius=(0.12, 0.5), size_rng=(0.02, 0.5), mask_r=0.5), 2)]
    for c, AN, part, kw, k in jobs:
        rows = rows_for(c, AN, part, **kw); print(c, search(rows, k), flush=True)

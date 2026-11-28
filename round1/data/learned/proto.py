"""Offline prototype: per-class logistic regression on the explain values decides which OWLv2 boxes to keep.
Train on pictures of one half (both sets, float32 + float16), test on the other half (2-fold, same split as cv.py)."""
import sys, pickle, json, numpy as np
sys.path.insert(0, "/home/user/work"); sys.path.insert(0, "/home/user/siitec-hackathon-2026/round1")
import siitec_owl as so
CL = json.load(open("/home/user/work/siitec_round1_train/labels.json"))["classes"]
OPENCV = ("metal_nut_flip", "hazelnut_print")
TOP_K = {"metal_nut_scratch": 2, "hazelnut_cut": 2}
BOX_SCALE = {"bottle_contamination": 1.4, "metal_nut_bent": 1.4}
YIELD_TO = {"hazelnut_crack": ["hazelnut_print", "hazelnut_hole", "hazelnut_cut"], "metal_nut_scratch": ["metal_nut_bent", "metal_nut_color"],
            "bottle_contamination": ["bottle_broken_small"], "metal_nut_bent": ["metal_nut_color"]}
REASONS = ["score < need", "size", "radius", "off the shell", "cap", "anom", "dark", "TOP_K", "same place", "bent", "overlaps", "yields"]
RAW = "--raw" in sys.argv
rows32 = pickle.load(open("/home/user/work/feat32.pkl", "rb")); rows16 = pickle.load(open("/home/user/work/feat16.pkl", "rb"))
sys.path.insert(0, "/home/user/work"); import cv as cvmod
FOLD = cvmod.FOLD

def feats(e, top, pic):
    v = e.get("values", {}); s = e["score"]; why = e.get("why") or ""
    f = [np.log(s), np.log(s / top), 1.0 / e["rank"], float(e["rank"] == 1), np.log(s / e.get("need", s)),
         float(e.get("why") is None), np.log(v.get("area", 1e-4) + 1e-4), v.get("rad", 0), np.log1p(v.get("anom", 0)),
         v.get("dark", 0), v.get("cap", 0), np.sqrt(v.get("col", 0)),
         float(pic.get("shape_blobs", 0) > 0), np.log1p(1000 * pic.get("colour_px", 0)), pic.get("texture", 0) / 10, 100 * pic.get("white", 0)]
    f += [float(why.startswith(k) or (k in why)) for k in REASONS]
    if RAW:                                     # drop everything that comes from DINO-VI's tuned thresholds
        f = [x for i, x in enumerate(f) if i not in (4, 5) and i < 16]
    return f

def table(rows):
    X, y, ref = [], [], []
    for ri, r in enumerate(rows):
        boxes = [e for e in r["log"]["boxes"] if e["label"] not in OPENCV and "values" in e]
        tops = {}
        for e in boxes: tops[e["label"]] = max(tops.get(e["label"], 0), e["score"])
        for e in boxes:
            X.append(feats(e, tops[e["label"]], r["log"]["picture"]))
            y.append(any(a["label"] == e["label"] and so._iou(e["box"], a["box"]) >= 0.3 for a in r["answers"]))
            ref.append((ri, e))
    return np.array(X), np.array(y, float), ref

def fit(X, y, lam=1.0, iters=300):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Z = np.c_[(X - mu) / sd, np.ones(len(X))]
    w = np.zeros(Z.shape[1])
    for _ in range(iters):                      # Newton steps with L2
        p = 1 / (1 + np.exp(-Z @ w)); g = Z.T @ (p - y) + lam * np.r_[w[:-1], 0]
        H = (Z * (p * (1 - p))[:, None]).T @ Z + lam * np.diag(np.r_[np.ones(len(w) - 1), 0])
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-6: break
    return mu, sd, w

def prob(m, X):
    mu, sd, w = m; return 1 / (1 + np.exp(-(np.c_[(X - mu) / sd, np.ones(len(X))] @ w)))

def scale(box, k, wh):
    if k == 1.0: return box
    x1, y1, x2, y2 = box; cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2 * k, (y2 - y1) / 2 * k
    return [max(0, cx - hw), max(0, cy - hh), min(wh[0], cx + hw), min(wh[1], cy + hh)]

def decide(rows, ref, P, tau):
    """per picture: keep boxes by probability (>= tau, TOP_K, no duplicates), OpenCV classes as DINO-VI, then YIELD_TO"""
    per = [dict() for _ in rows]
    order = sorted(range(len(ref)), key=lambda k: -P[k])
    for k in order:
        ri, e = ref[k]; c = e["label"]
        if P[k] < tau[c]: continue
        kept = per[ri].setdefault(c, [])
        if len(kept) < TOP_K.get(c, 1) and not any(so._iou(e["box"], x["box"]) > 0.3 for x in kept):
            kept.append(dict(label=c, score=float(P[k]), box=e.get("final_box") or scale(e["box"], BOX_SCALE.get(c, 1.0), rows[ri]["wh"])))
    outs = []
    for r, bc in zip(rows, per):
        for d in r["out"]:
            if d["label"] in OPENCV: bc.setdefault(d["label"], []).append(d)
        for weak, strong in YIELD_TO.items():
            if weak in bc and any(bc.get(s) for s in strong): del bc[weak]
        outs.append([d for v in bc.values() for d in v])
    return outs

def score(rows, outs):
    res = {}
    for si in (0, 1):
        idx = [i for i, r in enumerate(rows) if r["set"] == si]
        res[si] = so.evaluate([{"boxes": rows[i]["answers"]} for i in idx], [outs[i] for i in idx], CL)
    return res

def train(rows_list, lam):
    allX, ally, models, tau = {}, {}, {}, {}
    tabs = [table(rows) for rows in rows_list]
    for X, y, ref in tabs:
        for c in CL:
            if c in OPENCV: continue
            m = np.array([e["label"] == c for _, e in ref])
            allX.setdefault(c, []).append(X[m]); ally.setdefault(c, []).append(y[m])
    for c in allX:
        models[c] = fit(np.vstack(allX[c]), np.concatenate(ally[c]), lam)
    # tau per class: best F1 over the training rows (search grid)
    for c in models:
        best = (-1, 0.5)
        for t in np.linspace(0.05, 0.95, 37):
            f = 0
            for rows, (X, y, ref) in zip(rows_list, tabs):
                P = np.zeros(len(ref))
                for cc in models:
                    m = np.array([e["label"] == cc for _, e in ref]); P[m] = prob(models[cc], X[m])
                tt = {cc: (t if cc == c else 0.5) for cc in models}
                outs = decide(rows, ref, P, tt)
                rs = score(rows, outs); f += rs[0][1][c]["f1"] + rs[1][1][c]["f1"]
            if f > best[0] + 1e-9: best = (f, t)
        tau[c] = best[1]
    return models, tau

def apply(rows, models, tau):
    X, y, ref = table(rows); P = np.zeros(len(ref))
    for c in models:
        m = np.array([e["label"] == c for _, e in ref]); P[m] = prob(models[c], X[m])
    return decide(rows, ref, P, tau)

if __name__ == "__main__":
    lam = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    base = {p: score(r, [x["out"] for x in r]) for p, r in (("fp32", rows32), ("fp16", rows16))}
    print("DINO-VI  " + " ".join(f"{p} train={base[p][0][0]:.4f} rot={base[p][1][0]:.4f}" for p in base), flush=True)
    models, tau = train([rows32, rows16], lam)
    full = {p: score(r, apply(r, models, tau)) for p, r in (("fp32", rows32), ("fp16", rows16))}
    print(f"model fit on all (lam {lam}) " + " ".join(f"{p} train={full[p][0][0]:.4f} rot={full[p][1][0]:.4f}" for p in full), flush=True)
    # 2-fold CV by picture (rotated copy in the same half)
    outs = {p: [None] * len(r) for p, r in (("fp32", rows32), ("fp16", rows16))}
    for k in (0, 1):
        tr = lambda rows: [r for r in rows if FOLD[r["idx"]] == k]; te = lambda rows: [r for r in rows if FOLD[r["idx"]] != k]
        m, t = train([tr(rows32), tr(rows16)], lam)
        for p, rows in (("fp32", rows32), ("fp16", rows16)):
            sub = te(rows); o = apply(sub, m, t)
            for r, oo in zip(sub, o): outs[p][rows.index(r)] = oo
    for p, rows in (("fp32", rows32), ("fp16", rows16)):
        allr = [{"boxes": r["answers"]} for r in rows]
        cvs = so.evaluate(allr, outs[p], CL)[0]
        dino = so.evaluate(allr, [r["out"] for r in rows], CL)[0]
        print(f"CV {p}: model {cvs:.4f} (held-out, both sets pooled) · DINO-VI full-data rules on same pictures {dino:.4f}", flush=True)
    print("tau", {c[:14]: round(t, 2) for c, t in tau.items()})

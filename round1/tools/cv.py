"""2-fold cross-validation of the *tuning procedure*: tune thresholds on half the pictures (upright + rotated copies),
score the other half. Held-out predictions of both folds are pooled and scored once."""
import os
WORK = os.environ.get("SIITEC_WORK", "/home/user/work")          # folder with the picture sets and caches
ORG = os.environ.get("SIITEC_ORG", "/home/user/siitec-hackathon-2026/round1")   # organizer code (siitec_owl.py)
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, numpy as np
sys.path.insert(0, HERE)
import h2, siitec_owl as so
GRID = sorted(set(np.round(np.geomspace(0.005, 0.6, 30), 4)))
def folds():
    recs = h2.SETS[0]["recs"]
    order = sorted(range(len(recs)), key=lambda i: (recs[i]["category"], recs[i]["boxes"][0]["label"] if recs[i]["boxes"] else "good", recs[i]["file"]))
    f = [0] * len(recs)
    for j, i in enumerate(order): f[i] = j % 2
    return f
FOLD = folds()
def run_idx(ns, cds, idx):
    out_r, out_f = [], []
    for S, cd in zip(h2.SETS, cds):
        for i in idx:
            r, im, ds = S["recs"][i], S["imgs"][i], cd[i]
            out_r.append(r); out_f.append(so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), r["file"]))
    return out_r, out_f
def tune(ns, cds, idx):
    for c in h2.CLASSES:
        if c in ("metal_nut_flip", "hazelnut_print"): continue
        base = ns["THRESHOLD"][c]; tt = ns.get("TWO_TIER", {}).get(c); res = []
        for t in GRID:
            ns["THRESHOLD"][c] = t
            if tt: ns["TWO_TIER"][c] = (tt[0] * t / base, tt[1])
            r, f = run_idx(ns, cds, idx); s, per, _ = so.evaluate(r, f, h2.CLASSES); res.append(per[c]["f1"])
        best = max(res); good = [v >= best - 0.01 for v in res]
        runs, i = [], 0
        while i < len(res):
            if good[i]:
                j = i
                while j + 1 < len(res) and good[j + 1]: j += 1
                runs.append((i, j)); i = j + 1
            else: i += 1
        i, j = max(runs, key=lambda r: r[1] - r[0]); t = GRID[(i + j) // 2]
        ns["THRESHOLD"][c] = t
        if tt: ns["TWO_TIER"][c] = (tt[0] * t / base, tt[1])
def cv_score(P, verbose=True):
    src = open(P + "script.py").read(); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
    allr, allf = [], []
    for k in (0, 1):
        tr = [i for i, f in enumerate(FOLD) if f == k]; te = [i for i, f in enumerate(FOLD) if f != k]
        ns = h2.load_script(src); tune(ns, cds, tr)
        r, f = run_idx(ns, cds, te); allr += r; allf += f
        if verbose: print(f"  fold {k}: held-out {so.evaluate(r, f, h2.CLASSES)[0]:.4f}", flush=True)
    s, per, _ = so.evaluate(allr, allf, h2.CLASSES)
    # also: the script's own (full-data) thresholds on the same pooled data
    ns = h2.load_script(src); r, f = run_idx(ns, cds, range(len(FOLD)))
    return s, so.evaluate(r, f, h2.CLASSES)[0], per
if __name__ == "__main__":
    for P in sys.argv[1:]:
        cv, full, per = cv_score(P)
        print(f"{P}: CV (tuned on other half) = {cv:.4f}   vs   full-data thresholds = {full:.4f}", flush=True)
        print("   " + " ".join(f"{c.split('_',1)[1][:8]}={per[c]['f1']:.2f}" for c in h2.CLASSES))

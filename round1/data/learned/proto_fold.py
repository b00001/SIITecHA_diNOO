"""Leak-free CV of the stacked model: in half k, features come from rules tuned on half k only; the model is
trained on half k's pictures and tested on the other half. Compared with the rules alone (= cv.py)."""
import sys, pickle, numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]
import proto as pr
import siitec_owl as so
F = pickle.load(open("/home/user/work/featfold32.pkl", "rb"))
for lam in [float(x) for x in sys.argv[1].split(",")]:
    outs_m, outs_r, recs = [], [], []
    for k in (0, 1):
        rows = F[k]
        tr = [r for r in rows if pr.FOLD[r["idx"]] == k]; te = [r for r in rows if pr.FOLD[r["idx"]] != k]
        m, t = pr.train([tr], lam)
        outs_m += pr.apply(te, m, t); outs_r += [r["out"] for r in te]; recs += [{"boxes": r["answers"]} for r in te]
    sm = so.evaluate(recs, outs_m, pr.CL)[0]; sr = so.evaluate(recs, outs_r, pr.CL)[0]
    print(f"lam {lam}: held-out  rules alone {sr:.4f}  ·  rules + model {sm:.4f}  ({sm - sr:+.4f})", flush=True)

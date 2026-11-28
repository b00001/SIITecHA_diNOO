import sys
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = "/home/user/siteckm/round1/v6/"
S = h2.SETS[0]; ns = h2.load_script(open(P + "script.py").read())
cd = h2.F.find(S["cache"], S["recs"], h2.parse(open(P + "prompts.txt").read()))
def ev():
    f = [so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), r["file"]) for im, r, ds in zip(S["imgs"], S["recs"], cd)]
    s, per, _ = so.evaluate(S["recs"], f, h2.CLASSES); return s, per
s0, p0 = ev(); print("base", round(s0, 4), flush=True)
for c in [c for c in h2.CLASSES if c not in ("metal_nut_flip", "hazelnut_print")]:
    t0 = ns["THRESHOLD"][c]; best = (s0, None)
    for k in (0.25, 0.5, 1.0, 2.0):
        for m in (0.5, 0.7, 0.85, 1.0):
            ns["STANDOUT"] = {c: k}; ns["THRESHOLD"][c] = t0 * m; s, p = ev()
            if s > best[0] + 1e-9: best = (s, (k, m), round(p[c]["f1"], 3))
    ns["STANDOUT"] = {}; ns["THRESHOLD"][c] = t0
    print(f"{c:22s} {best}", flush=True)

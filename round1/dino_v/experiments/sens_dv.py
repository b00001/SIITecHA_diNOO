"""Threshold sensitivity: multiply every OWLv2 threshold (and two-tier low threshold) by 0.85 / 1.0 / 1.18 at once.
usage: python sens_dv.py FOLDER [FOLDER ...]  -> train / rotated / pooled for each folder and multiplier"""
import sys
sys.path.insert(0, "/home/user/work")
import h2
for P in sys.argv[1:]:
    P = P.rstrip("/") + "/"; src = open(P + "script.py").read(); cd = h2.cands(h2.parse(open(P + "prompts.txt").read()))
    for m in (0.85, 1.0, 1.18):
        ns = h2.load_script(src)
        for c in list(ns["THRESHOLD"]):
            if c in ("metal_nut_flip", "hazelnut_print"): continue
            ns["THRESHOLD"][c] *= m
            if c in ns["TWO_TIER"]: lo, a = ns["TWO_TIER"][c]; ns["TWO_TIER"][c] = (lo * m, a)
        (s0, _), (s1, _), (sp, _) = h2.scores(h2.run(ns, cd))
        print(f"{P:40s} x{m:<5} train={s0:.4f} rot={s1:.4f} pooled={sp:.4f}", flush=True)

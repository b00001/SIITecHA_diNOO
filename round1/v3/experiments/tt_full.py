import sys, numpy as np
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v3/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
def pooled(): return h2.scores(h2.run(ns, cds))
(_, _), (_, _), (s0, p0) = pooled(); print("start", round(s0, 4), flush=True)
for c in sys.argv[1].split(","):
    thr = ns["THRESHOLD"][c]; best = (p0[c]["f1"], None)
    for lo_m in (0.3, 0.5, 0.7):
        for amin in (3, 4, 6, 8, 11, 15):
            ns["TWO_TIER"][c] = (thr * lo_m, amin)
            (a, pa), (b, pb), (sp, pp) = pooled()
            if pp[c]["f1"] > best[0] + 1e-9: best = (pp[c]["f1"], (round(thr * lo_m, 4), amin), round(pa[c]["f1"], 2), round(pb[c]["f1"], 2), round(sp, 4))
    ns["TWO_TIER"].pop(c, None)
    print(f"{c:22s} single F1 {p0[c]['f1']:.3f} -> best two-tier {best}", flush=True)

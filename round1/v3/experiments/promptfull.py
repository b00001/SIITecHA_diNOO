import sys, numpy as np, re
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v3/"
src = open(P + "script.py").read(); base_prompts = h2.parse(open(P + "prompts.txt").read())
c = sys.argv[1]; plist = sys.argv[2].split("|")
for p in plist:
    pr = dict(base_prompts); pr[c] = [p]; cds = h2.cands(pr)
    ns = h2.load_script(src); t0 = ns["THRESHOLD"][c]; tt = ns["TWO_TIER"].get(c)
    for m in (0.6, 0.75, 0.9, 1.0, 1.15, 1.35, 1.6, 2.0, 2.5):
        t = round(t0 * m, 4); ns["THRESHOLD"][c] = t
        if tt: ns["TWO_TIER"][c] = (tt[0] * m, tt[1])
        (a, pa), (b, pb), (sp, pp) = h2.scores(h2.run(ns, cds)); v = pp[c]
        print(f"{p[:28]:28s} t={t:<7} pooled={sp:.4f} {c}={v['f1']:.3f} ({pa[c]['f1']:.2f}/{pb[c]['f1']:.2f}) tp={v['tp']} fp={v['fp']}", flush=True)

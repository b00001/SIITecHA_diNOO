import sys
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v4/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
c = "metal_nut_scratch"; t0 = ns["THRESHOLD"][c]; res = []
for hi_m in (1.0, 1.3, 1.7):
    for lo_m in (0.5, 0.7, 0.85):
        for am in (0.6, 0.8, 1.0, 1.3, 1.7):
            ns["THRESHOLD"][c] = t0 * hi_m; ns["LINE_GATE"] = (t0 * lo_m, am)
            (a, pa), (b, pb), (sp, pp) = h2.scores(h2.run(ns, cds))
            res.append((round(sp, 4), hi_m, lo_m, am, round(a, 4), round(b, 4), round(pp[c]["f1"], 3), round(pa[c]["f1"], 2), round(pb[c]["f1"], 2)))
ns["THRESHOLD"][c] = t0; ns["LINE_GATE"] = None
(a, pa), (b, pb), (sp, pp) = h2.scores(h2.run(ns, cds)); print("baseline", round(sp, 4), round(pp[c]["f1"], 3), round(pa[c]["f1"], 2), round(pb[c]["f1"], 2))
for r in sorted(res, reverse=True)[:8]: print(r)

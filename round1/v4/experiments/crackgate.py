import sys
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v4/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
c = "hazelnut_crack"; t0 = ns["THRESHOLD"][c]; res = []
for dd in (25, 40, 60):
    ns["DARK_DELTA"] = dd
    for lo_m in (0.5, 0.7, 0.85):
        for f in (0.02, 0.05, 0.1, 0.2):
            ns["CRACK_GATE"] = (t0 * lo_m, f); (a, pa), (b, pb), (sp, pp) = h2.scores(h2.run(ns, cds))
            res.append((round(sp, 4), dd, lo_m, f, round(pp[c]["f1"], 3), round(pa[c]["f1"], 2), round(pb[c]["f1"], 2), round(pp["hazelnut_hole"]["f1"], 2)))
for r in sorted(res, reverse=True)[:6]: print(r)

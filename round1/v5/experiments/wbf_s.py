import sys
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v5/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
(a0, pa0), (b0, pb0), (s0, p0) = h2.scores(h2.run(ns, cds))
OWL = [c for c in h2.CLASSES if c not in ("metal_nut_flip", "hazelnut_print")]
bs0 = dict(ns["BOX_SCALE"])
for c in OWL:
    best = []
    for mode in ("avg", "union"):
        for t in (0.0, 0.1, 0.3, 0.5):
            for m in (0.3, 0.5, 0.7):
                for noscale in ((False, True) if c in bs0 else (False,)):
                    ns["WBF_MODE"], ns["WBF_IOU"], ns["WBF_MIN"], ns["WBF_CLASSES"] = mode, t, m, (c,)
                    ns["BOX_SCALE"].clear(); ns["BOX_SCALE"].update(bs0)
                    if noscale: ns["BOX_SCALE"].pop(c)
                    (a, pa), (b, pb), (sp, pp) = h2.scores(h2.run(ns, cds))
                    best.append((round(pp[c]["f1"], 3), mode, t, m, "noscale" if noscale else "", round(pa[c]["f1"], 2), round(pb[c]["f1"], 2), round(sp, 4)))
    ns["WBF_MODE"] = None; ns["BOX_SCALE"].clear(); ns["BOX_SCALE"].update(bs0)
    best.sort(reverse=True)
    print(f"{c:22s} base {p0[c]['f1']:.3f} ({pa0[c]['f1']:.2f}/{pb0[c]['f1']:.2f}) | " + " ; ".join(str(x) for x in best[:3]), flush=True)

import sys
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v3/"
src = open(P + "script.py").read(); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
for name, as_hole, rng in [("none", 0.0, (0.0005, 0.5)), ("min .025", 0.0, (0.025, 0.5)), ("min .025 max .45", 0.0, (0.025, 0.45)),
                            ("min .025 max .40", 0.0, (0.025, 0.40)), ("max .45", 0.0, (0.0005, 0.45)), ("max .40", 0.0, (0.0005, 0.40))]:
    ns = h2.load_script(src); ns["CRACK_AS_HOLE"] = as_hole; ns["SIZE_RANGE"]["hazelnut_crack"] = rng
    for t in (0.20, 0.24, 0.28, 0.32):
        ns["THRESHOLD"]["hazelnut_crack"] = t
        (a, pa), (b, pb), (sp, pp) = h2.scores(h2.run(ns, cds)); v = pp["hazelnut_crack"]
        print(f"{name:18s} t={t}  pooled={sp:.4f} crack={v['f1']:.3f} ({pa['hazelnut_crack']['f1']:.2f}/{pb['hazelnut_crack']['f1']:.2f}) tp={v['tp']} fp={v['fp']} hole={pp['hazelnut_hole']['f1']:.2f}", flush=True)

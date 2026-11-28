import sys
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v3/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
for mode in (None, "ratio", "raw"):
    for t in ((0.3,) if mode is None else (0.1, 0.2, 0.3, 0.5)):
        ns["ARBITRATE"] = mode; ns["ARB_IOU"] = t
        (a, pa), (b, pb), (sp, pp) = h2.scores(h2.run(ns, cds))
        print(f"{str(mode):6s} iou>{t}: train={a:.4f} rot={b:.4f} pooled={sp:.4f}  " + " ".join(f"{c.split('_',1)[1][:8]}={pp[c]['f1']:.2f}" for c in h2.CLASSES if c not in ('metal_nut_flip','hazelnut_print')), flush=True)

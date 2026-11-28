import sys, numpy as np
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v3/"
src0 = open(P + "script.py").read(); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
Y0 = '''    "bottle_contamination": ["bottle_broken_small", "bottle_broken_large"],'''
variants = {
 "A current": src0,
 "B no yield (contam)": src0.replace(Y0, ""),
 "C contam->small only": src0.replace(Y0, '''    "bottle_contamination": ["bottle_broken_small"],'''),
 "D large->contam": src0.replace(Y0, '''    "bottle_broken_large": ["bottle_contamination"],'''),
 "E crack no yield": src0.replace('''    "hazelnut_crack":       ["hazelnut_print", "hazelnut_hole", "hazelnut_cut"],''', ""),
 "F scratch no yield": src0.replace('''    "metal_nut_scratch":    ["metal_nut_bent", "metal_nut_color"],''', ""),
}
for name, src in variants.items():
    ns = h2.load_script(src)
    best = None
    sweep_c = "bottle_contamination" if "contam" in name or "large" in name or name.startswith("A") else None
    vals = [None] if sweep_c is None else [0.012, 0.016, 0.02, 0.024, 0.027, 0.032, 0.04, 0.05]
    for t in vals:
        if t is not None: ns["THRESHOLD"][sweep_c] = t
        (s0, p0), (s1, p1), (sp, pp) = h2.scores(h2.run(ns, cds))
        row = f"{name:22s} thr={t}  train={s0:.4f} rot={s1:.4f} pooled={sp:.4f}  contam={pp['bottle_contamination']['f1']:.2f} large={pp['bottle_broken_large']['f1']:.2f} small={pp['bottle_broken_small']['f1']:.2f} crack={pp['hazelnut_crack']['f1']:.2f} scratch={pp['metal_nut_scratch']['f1']:.2f}"
        print(row, flush=True)

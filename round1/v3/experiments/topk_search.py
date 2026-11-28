import sys
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v3/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
def pooled(): r = h2.scores(h2.run(ns, cds)); return r[2][0], r[2][1], r[0][0], r[1][0]
base = pooled(); print("start", [round(x, 4) for x in (base[0], base[2], base[3])], flush=True)
for c in h2.CLASSES:
    if c in ("metal_nut_flip", "hazelnut_print"): continue
    k0 = ns["TOP_K"].get(c, 1); res = []
    for k in (1, 2, 3):
        for m in (1.0, 1.5, 2.5):
            if k == 1 and m != 1.0: continue
            ns["TOP_K"][c] = k; ns["SECOND_MULT"][c] = m
            s, per, a, b = pooled(); res.append((round(per[c]["f1"], 3), k, m, round(s, 4), round(a, 4), round(b, 4)))
    ns["TOP_K"][c] = k0; ns["SECOND_MULT"].pop(c, None)
    res.sort(reverse=True); print(f"{c:22s} now k={k0}: " + "  ".join(f"k{k}m{m}:{f}" for f, k, m, *_ in res[:4]), flush=True)

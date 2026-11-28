import sys, itertools
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v3/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
def ev(): return h2.scores(h2.run(ns, cds))
base = ev(); print("base", round(base[2][0], 4), flush=True)
for c in h2.CLASSES:
    if c in ("metal_nut_flip", "hazelnut_print"): continue
    s0 = dict(ns["SIZE_RANGE"]); r0 = dict(ns["RADIUS"]); res = []
    for lo, hi in itertools.product((0.0005, 0.002, 0.005, 0.01, 0.02, 0.03), (0.15, 0.25, 0.35, 0.5, 0.9)):
        if c == "bottle_broken_large" and lo < 0.03: lo = max(lo, 0.03)
        ns["SIZE_RANGE"][c] = (lo, hi); r = ev()
        res.append((round(r[2][1][c]["f1"], 3), "size", lo, hi, round(r[0][1][c]["f1"], 2), round(r[1][1][c]["f1"], 2), round(r[2][0], 4)))
    ns["SIZE_RANGE"].clear(); ns["SIZE_RANGE"].update(s0)
    for lo, hi in itertools.product((0, 0.06, 0.12, 0.18, 0.24), (0.3, 0.38, 0.45, 0.5, 1.0)):
        ns["RADIUS"][c] = (lo, hi); r = ev()
        res.append((round(r[2][1][c]["f1"], 3), "radius", lo, hi, round(r[0][1][c]["f1"], 2), round(r[1][1][c]["f1"], 2), round(r[2][0], 4)))
    ns["RADIUS"].clear(); ns["RADIUS"].update(r0)
    cur = base[2][1][c]["f1"]
    top = sorted(res, reverse=True)[:3]
    print(f"{c:22s} now {cur:.3f} size={s0.get(c)} radius={r0.get(c)} | best: {top}", flush=True)

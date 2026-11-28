import sys, itertools
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v3/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
def ev(): r = h2.scores(h2.run(ns, cds)); return r[2][0], r[0][0], r[1][0]
cur = ev(); print("start", [round(x, 4) for x in cur], flush=True)
pairs = list(itertools.combinations(["metal_nut_bent", "metal_nut_color", "metal_nut_scratch"], 2)) + \
        list(itertools.combinations(["hazelnut_crack", "hazelnut_cut", "hazelnut_hole", "hazelnut_print"], 2))
for it in range(3):
    best = (cur, None)
    for p in pairs:
        if p in ns["ARB_PAIRS"]: continue
        ns["ARB_PAIRS"].append(p); v = ev(); ns["ARB_PAIRS"].remove(p)
        print("   try", p, [round(x, 4) for x in v], flush=True)
        if v[0] > best[0][0] + 0.002: best = (v, p)
    if best[1] is None: break
    ns["ARB_PAIRS"].append(best[1]); cur = best[0]; print("ADD", best[1], [round(x, 4) for x in cur], flush=True)
print("final", ns["ARB_PAIRS"])

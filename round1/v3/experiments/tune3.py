import sys, re, numpy as np
sys.path.insert(0, "/home/user/work")
import h2
P = sys.argv[1]
src = open(P + "script.py").read(); ns = h2.load_script(src)
cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
base = dict(ns["THRESHOLD"])
def pooled(): return h2.scores(h2.run(ns, cds))[2]
s0, per0 = pooled(); print("start pooled", round(s0, 4))
grid = sorted(set(np.round(np.geomspace(0.005, 0.6, 45), 4)))
new = dict(base)
for c in h2.CLASSES:
    if c == "metal_nut_flip" or (c == "hazelnut_print"): continue
    res = []
    for t in grid:
        ns["THRESHOLD"].update(new); ns["THRESHOLD"][c] = t
        s, per = pooled(); res.append((round(per[c]["f1"], 4), t, round(s, 4)))
    best = max(r[0] for r in res)
    # plateau: values within 0.01 of best; take the geometric middle of the longest run
    good = [r[0] >= best - 0.01 for r in res]
    runs, i = [], 0
    while i < len(res):
        if good[i]:
            j = i
            while j + 1 < len(res) and good[j + 1]: j += 1
            runs.append((i, j)); i = j + 1
        else: i += 1
    i, j = max(runs, key=lambda r: (r[1] - r[0], max(res[k][0] for k in range(r[0], r[1] + 1))))
    pick = res[(i + j) // 2]
    cur = [r for r in res if abs(r[1] - min(grid, key=lambda g: abs(g - base[c]))) < 1e-9][0]
    print(f"{c:22s} old={base[c]} (F1 {per0[c]['f1']:.3f}) best={best:.3f} plateau {res[i][1]}..{res[j][1]} -> pick {pick[1]} F1 {pick[0]:.3f}")
    if pick[0] > per0[c]["f1"] + 0.005: new[c] = float(pick[1])
ns["THRESHOLD"].update(new); s, per = pooled(); print("end pooled", round(s, 4)); print("NEW", new)

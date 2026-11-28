import sys, numpy as np
from harness import *
P = "/home/user/siteckm/round1/v2/"
prompts = parse(open(P + "prompts.txt").read())
src = open(P + "script.py").read()
cd = candidates(prompts)
ns = load_script(src)
memo = {}
om = ns["object_mask"]
ns["object_mask"] = lambda im: memo.setdefault(id(im), om(im))
base = dict(ns["THRESHOLD"])
grid = sorted(set(np.round(np.geomspace(0.008, 0.5, 26), 3)))
for c in CLASSES:
    if c == "metal_nut_flip": continue
    res = []
    for t in grid:
        ns["THRESHOLD"].update(base); ns["THRESHOLD"][c] = t
        s, per = score(run_filter(cd, ns["my_filter"]))
        res.append((per[c]["f1"], t, per[c]["tp"], per[c]["fp"], per[c]["fn"]))
    best = max(r[0] for r in res)
    ok = [r for r in res if r[0] >= best - 1e-9]
    # plateau of equally-good thresholds: take the middle (less fragile than the edge)
    mid = ok[len(ok) // 2]
    print(f"{c:22s} now={base[c]:.3f} F1={[r for r in res if r[1]==min(grid,key=lambda g:abs(g-base[c]))][0][0]:.3f} -> best F1={best:.3f} plateau={ok[0][1]}..{ok[-1][1]} pick={mid[1]} tp/fp/fn={mid[2:]}")

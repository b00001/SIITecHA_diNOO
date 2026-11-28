import sys, numpy as np
sys.path.insert(0, "/home/user/work")
import h2
P = sys.argv[1]; classes = sys.argv[2].split(",")
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
def pooled(): return h2.scores(h2.run(ns, cds))
r = pooled(); h2.show(r, "start")
grid = sorted(set(np.round(np.geomspace(0.01, 0.6, 30), 4)))
for c in classes:
    base = ns["THRESHOLD"][c]; res = []
    for t in grid:
        ns["THRESHOLD"][c] = t; (s0, p0), (s1, p1), (sp, pp) = pooled(); res.append((round(pp[c]["f1"], 3), t, round(p0[c]["f1"], 2), round(p1[c]["f1"], 2)))
    ns["THRESHOLD"][c] = base
    print(c, "base", base); [print("   ", x) for x in res if x[0] > 0]

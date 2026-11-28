import sys
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v3/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
def ev(): r = h2.scores(h2.run(ns, cds)); return r
base = ev(); print("base pooled", round(base[2][0], 4), flush=True)
for c in h2.CLASSES:
    if c in ("metal_nut_flip",): continue
    row = []
    for k in (0.7, 0.85, 1.0, 1.2, 1.4, 1.7):
        ns["BOX_SCALE"][c] = k; r = ev(); row.append(f"{k}:{r[2][1][c]['f1']:.2f}({r[0][1][c]['f1']:.2f}/{r[1][1][c]['f1']:.2f})")
    ns["BOX_SCALE"].pop(c, None); print(f"{c:22s}", " ".join(row), flush=True)

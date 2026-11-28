from harness import *
P = "/home/user/siteckm/round1/"
base = parse(open(P + "prompts.txt").read())
ns = load_script(open(P + "script.py").read())
memo = {}; om = ns["object_mask"]; ns["object_mask"] = lambda im: memo.setdefault(id(im), om(im))
import numpy as np
grid = sorted(set(np.round(np.geomspace(0.008, 0.3, 22), 3)))
def best_f1(prompts, c):
    cd = candidates(prompts); out = []
    t0 = ns["THRESHOLD"][c]
    for t in grid:
        ns["THRESHOLD"][c] = t
        s, per = score(run_filter(cd, ns["my_filter"])); out.append((round(per[c]["f1"],3), t, per[c]["tp"], per[c]["fp"], per[c]["fn"]))
    ns["THRESHOLD"][c] = t0
    return max(out)

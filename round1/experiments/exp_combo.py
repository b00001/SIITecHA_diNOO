import json
from harness import *
from exp_prompts import class_curve
from cands import CANDS, NEGS
rank = json.load(open("prompt_rank.json"))
best = {}
for c in CANDS:
    if c == "metal_nut_flip": continue
    pool = [x[1] for x in rank[c][:5]]
    chosen = [pool[0]]; cur = class_curve(candidates({c: chosen}), c)
    for p in pool[1:]:
        r = class_curve(candidates({c: chosen + [p]}), c)
        if r[0] > cur[0] + 0.02: chosen.append(p); cur = r
    # negatives of this part, one at a time
    part = so.CLASS_INFO[c][0]; negs = []
    for n in NEGS[part]:
        r = class_curve(candidates({c: chosen + ["- " + x for x in negs + [n]]}), c)
        if r[0] > cur[0] + 0.02: negs.append(n); cur = r
    best[c] = {"pos": chosen, "neg": negs, "f1": round(cur[0], 3), "thr": round(cur[1], 3), "tp": cur[2], "fp": cur[3], "fn": cur[4]}
    print(c, best[c], flush=True)
json.dump(best, open("combo.json", "w"), indent=1)

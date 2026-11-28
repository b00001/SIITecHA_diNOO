# Rank candidate prompts per class: best F1 if we keep the top-k boxes per picture above one threshold
import json, itertools
from harness import *
from cands import CANDS, NEGS

def class_curve(cands, c, k=1, size_ok=None):
    """best F1 for class c using top-k boxes/picture; returns (f1, thr, tp, fp, fn)"""
    rows = []; ngt = 0
    for r, ds in zip(RECS, cands):
        gts = [b for b in r["boxes"] if b["label"] == c]; ngt += len(gts)
        mine = sorted([d for d in ds if d["label"] == c and (size_ok is None or size_ok(d, r))], key=lambda d: -d["score"])[:k]
        fh, _ = so.match(mine, gts)
        rows += [(d["score"], h) for d, h in zip(mine, fh)]
    rows.sort(key=lambda x: -x[0])
    best = (0, 1.0, 0, 0, ngt); tp = fp = 0
    for s, h in rows:
        tp += h; fp += (not h)
        f1 = 2 * tp / (2 * tp + fp + (ngt - tp))
        if f1 > best[0]: best = (f1, s, tp, fp, ngt - tp)
    return best

if __name__ == "__main__":
    res = {}
    for c, ps in CANDS.items():
        res[c] = []
        for p in ps:
            cd = candidates({c: [p]})
            f1, t, tp, fp, fn = class_curve(cd, c)
            res[c].append((round(f1, 3), p, round(t, 3), tp, fp, fn))
        res[c].sort(reverse=True)
        print(c); [print("   ", x) for x in res[c]]
    json.dump(res, open("prompt_rank.json", "w"), indent=1)

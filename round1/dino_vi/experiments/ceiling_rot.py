"""Where does DINO-V lose points on the rotated/mirrored set?
For each class: answers, hits, misses (and for each miss the rank/score of the best matching OWLv2 candidate),
false alarms; plus the F1 we'd get if every miss with a hit candidate in the top-k were fixed.
usage: python ceiling_rot.py FOLDER"""
import sys, json
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = sys.argv[1].rstrip("/") + "/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
fd = h2.run(ns, cds)
S, cd, found = h2.SETS[1], cds[1], fd[1]
thr = ns["THRESHOLD"]
rows = {}
for c in h2.CLASSES:
    tp = fp = fn = 0; misses = []; fps = []
    for r, ds, f in zip(S["recs"], cd, found):
        fc = [d for d in f if d["label"] == c]; gc = [g for g in r["boxes"] if g["label"] == c]
        fh, ah = so.match(fc, gc)
        tp += sum(fh); fp += len(fh) - sum(fh); fn += len(ah) - sum(ah)
        for d, h in zip(fc, fh):
            if not h: fps.append((r["file"], round(d["score"], 3), [g["label"] for g in r["boxes"]] or ["good"]))
        cand = sorted([d for d in ds if d["label"] == c], key=lambda d: -d["score"])
        for g, h in zip(gc, ah):
            if h: continue
            best = None
            for k, d in enumerate(cand):
                if so._iou(d["box"], g["box"]) >= 0.3: best = (k + 1, round(d["score"], 3), round(so._iou(d["box"], g["box"]), 2)); break
            misses.append((r["file"], best))
    rows[c] = dict(tp=tp, fp=fp, fn=fn, f1=round(2 * tp / max(1, 2 * tp + fp + fn), 3), thr=thr.get(c), misses=misses, false_alarms=fps)
tot_f1 = sum(v["f1"] for v in rows.values()) / len(rows)
print(f"rotated set F1 = {tot_f1:.4f}")
for c, v in rows.items():
    top1 = sum(1 for _, b in v["misses"] if b and b[0] == 1); top3 = sum(1 for _, b in v["misses"] if b and b[0] <= 3)
    none = sum(1 for _, b in v["misses"] if not b)
    print(f"{c:22s} F1 {v['f1']:.3f}  tp {v['tp']:2d} fp {v['fp']:2d} fn {v['fn']:2d} | misses: rank1 {top1}, rank<=3 {top3}, no candidate {none} | thr {v['thr']}")
    for m in v["misses"]: print("     miss", m)
    for m in v["false_alarms"]: print("     false", m)
# what-if: fix every miss whose correct candidate is ranked <=k, and remove all false alarms
for k in (1, 3, 10):
    s = 0
    for v in rows.values():
        fixed = sum(1 for _, b in v["misses"] if b and b[0] <= k)
        tp, fn = v["tp"] + fixed, v["fn"] - fixed
        s += 2 * tp / max(1, 2 * tp + fn)
    print(f"ceiling if every miss ranked <= {k} were kept and no false alarms: {s / len(rows):.4f}")

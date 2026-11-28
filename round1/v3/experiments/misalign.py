import sys, numpy as np, collections
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = "/home/user/siteckm/round1/v3/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read())); fd = h2.run(ns, cds)
stat = collections.defaultdict(lambda: collections.Counter())
for S, cd, found in zip(h2.SETS, cds, fd):
    for r, ds, f in zip(S["recs"], cd, found):
        for d in f:   # kept boxes that are wrong: are they misaligned on a real defect of the same class?
            gts = [g for g in r["boxes"] if g["label"] == d["label"]]
            ious = [so._iou(d["box"], g["box"]) for g in gts]
            if ious and max(ious) >= 0.3: continue
            cx, cy = (d["box"][0]+d["box"][2])/2, (d["box"][1]+d["box"][3])/2
            on = any(g["box"][0] <= cx <= g["box"][2] and g["box"][1] <= cy <= g["box"][3] for g in gts)
            g_any = any(g["box"][0] <= cx <= g["box"][2] and g["box"][1] <= cy <= g["box"][3] for g in r["boxes"])
            if on:
                g = gts[int(np.argmax(ious))]; ag = (g["box"][2]-g["box"][0])*(g["box"][3]-g["box"][1]); ad = (d["box"][2]-d["box"][0])*(d["box"][3]-d["box"][1])
                stat[d["label"]]["FP centred on same-class GT (box/gt area " + ("bigger" if ad > ag else "smaller") + ")"] += 1
            elif g_any: stat[d["label"]]["FP centred on other-class GT"] += 1
            elif r["boxes"]: stat[d["label"]]["FP elsewhere on defective img"] += 1
            else: stat[d["label"]]["FP on good img"] += 1
for c in h2.CLASSES:
    if stat[c]: print(f"{c:22s}", dict(stat[c]))

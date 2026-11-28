import sys; sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = "/home/user/siteckm/round1/v3/"
cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
ns = h2.load_script(open(P + "script.py").read())
fd = h2.run(ns, cds)
for c in h2.CLASSES:
    tot = anyc = kept = 0
    for S, cd, found in zip(h2.SETS, cds, fd):
        for r, ds, f in zip(S["recs"], cd, found):
            for g in r["boxes"]:
                if g["label"] != c: continue
                tot += 1
                anyc += any(d["label"] == c and so._iou(d["box"], g["box"]) >= 0.3 for d in ds)
                kept += any(d["label"] == c and so._iou(d["box"], g["box"]) >= 0.3 for d in f)
    print(f"{c:22s} GT={tot:3d}  some candidate hits={anyc:3d}  kept & hit={kept:3d}")

"""Draw every wrongly checked training picture with my_draw (as the Colab picture pane does) into OUT/."""
import sys, os, numpy as np, cv2
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = sys.argv[1].rstrip("/") + "/"; OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
S = h2.SETS[0]; n = 0
for r, im, ds in zip(S["recs"], S["imgs"], cds[0]):
    f = so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), r["file"])
    fh, ah = so.match(f, r["boxes"])
    if all(fh) and all(ah): continue
    img = ns["my_draw"](im.copy(), [dict(d, box=list(d["box"])) for d in f], [dict(a, box=list(a["box"])) for a in r["boxes"]])
    cv2.imwrite(f"{OUT}/{r['file'][:-4]}_{r['category']}.jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR)); n += 1
print("wrong pictures drawn:", n)

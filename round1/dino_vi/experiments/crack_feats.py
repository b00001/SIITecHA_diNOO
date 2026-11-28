"""Crack boxes the filter keeps (train + rotated): features of true hits vs false alarms."""
import sys
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so, numpy as np
P = sys.argv[1].rstrip("/") + "/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
fd = h2.run(ns, cds)
C = "hazelnut_crack"
for si, (S, found) in enumerate(zip(h2.SETS, fd)):
    for r, im, f in zip(S["recs"], S["imgs"], found):
        fc = [d for d in f if d["label"] == C]
        if not fc: continue
        H, W = im.shape[:2]
        gc = [g for g in r["boxes"] if g["label"] == C]
        fh, _ = so.match(fc, gc)
        dark = ns["cached"](ns["dark_map"], im, ns["DARK_DELTA"])
        an = ns["cached"](ns["_anomaly256"], im, "hazelnut", 0.5)
        cap = ns["cached"](ns["cap_mask"], im, *ns["CAP_PARAMS"])
        for d, h in zip(fc, fh):
            x1, y1, x2, y2 = d["box"]; area = (x2 - x1) * (y2 - y1) / (W * H)
            print(f"{'TP' if h else 'FP'} set{si} {r['file']} gt={[g['label'][9:] for g in r['boxes']] or ['good']} score={d['score']:.3f} "
                  f"area={area:.3f} dark={ns['box_mean'](dark, d['box'], W, H):.3f} anom={ns['box_anomaly'](an, d['box'], W, H):.2f} cap={ns['box_mean'](cap, d['box'], W, H):.2f}")

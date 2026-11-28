"""Boxes the filter keeps for one part (train + rotated): TP / FP with evidence values."""
import sys
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = sys.argv[1].rstrip("/") + "/"; PART = sys.argv[2]
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
fd = h2.run(ns, cds)
for si, (S, found) in enumerate(zip(h2.SETS, fd)):
    for r, im, f in zip(S["recs"], S["imgs"], found):
        if r["category"] != PART: continue
        H, W = im.shape[:2]
        col = ns["cached"](ns["_colour"], im, ns["COLOR_S"]) if PART == "metal_nut" else None
        an = ns["cached"](ns["_anomaly256"], im, PART, ns["ANOM_MASK_R"].get(PART, 0.5))
        for c in sorted({d["label"] for d in f}):
            fc = [d for d in f if d["label"] == c]; fh, _ = so.match(fc, [g for g in r["boxes"] if g["label"] == c])
            for d, h in zip(fc, fh):
                x1, y1, x2, y2 = d["box"]
                print(f"{c:22s} {'TP' if h else 'FP'} set{si} {r['file']} gt={[g['label'].split('_')[-1] for g in r['boxes']] or ['good']} s={d['score']:.3f} "
                      f"col={ns['colour_in_box'](col, d['box']) if col is not None else 0:.3f} anom={ns['box_anomaly'](an, d['box'], W, H):.1f} area={(x2-x1)*(y2-y1)/(W*H):.3f}")

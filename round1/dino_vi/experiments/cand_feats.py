"""All candidates of one class with score >= MIN (train + rotated): hit or not, and evidence values,
to look for a rule that separates low-scored true boxes from false ones."""
import sys
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = sys.argv[1].rstrip("/") + "/"; C = sys.argv[2]; MIN = float(sys.argv[3])
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
part = ns["part_of"](C)
for si, (S, cd) in enumerate(zip(h2.SETS, cds)):
    for r, im, ds in zip(S["recs"], S["imgs"], cd):
        if r["category"] != part: continue
        H, W = im.shape[:2]
        an = ns["cached"](ns["_anomaly256"], im, part, ns["ANOM_MASK_R"].get(part, 0.5))
        dark = ns["cached"](ns["dark_map"], im, ns["DARK_DELTA"]) if part == "hazelnut" else None
        out = ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds])
        for k, d in enumerate(sorted([d for d in ds if d["label"] == C], key=lambda d: -d["score"])):
            if d["score"] < MIN: break
            hit = any(so._iou(d["box"], g["box"]) >= 0.3 for g in r["boxes"] if g["label"] == C)
            kept = any(o["label"] == C and o["score"] == d["score"] for o in out)
            x1, y1, x2, y2 = d["box"]
            print(f"{'HIT' if hit else '---'} {'KEPT' if kept else '    '} set{si} {r['file']} gt={[g['label'].split('_')[-1] for g in r['boxes']] or ['good']} "
                  f"#{k+1} s={d['score']:.3f} anom={ns['box_anomaly'](an, d['box'], W, H):.1f} area={(x2-x1)*(y2-y1)/(W*H):.3f}"
                  + (f" dark={ns['box_mean'](dark, d['box'], W, H):.3f}" if dark is not None else ""))

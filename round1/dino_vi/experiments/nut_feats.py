"""Metal nut pictures: top bent / color / scratch candidates with evidence values (train + rotated)."""
import sys
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = sys.argv[1].rstrip("/") + "/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
files = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
for si, (S, cd) in enumerate(zip(h2.SETS, cds)):
    for r, im, ds in zip(S["recs"], S["imgs"], cd):
        if r["category"] != "metal_nut" or (files and r["file"] not in files): continue
        H, W = im.shape[:2]
        col = ns["cached"](ns["_colour"], im, ns["COLOR_S"]); an = ns["cached"](ns["_anomaly256"], im, "metal_nut", 0.5)
        sil = ns["cached"](ns["silhouette_blobs"], im)
        out = ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds])
        print(f"set{si} {r['file']} gt={[g['label'][10:] for g in r['boxes']]} kept={[(d['label'][10:], round(d['score'], 3)) for d in out]} "
              f"colour_px={col.mean() if col is not None else 0:.4f} sil={len(sil)}")
        for c in ("metal_nut_bent", "metal_nut_color", "metal_nut_scratch"):
            for k, d in enumerate(sorted([d for d in ds if d["label"] == c], key=lambda d: -d["score"])[:4]):
                hit = any(so._iou(d["box"], g["box"]) >= 0.3 for g in r["boxes"] if g["label"] == c)
                x1, y1, x2, y2 = d["box"]
                rad = ((((x1 + x2) / 2 / W - 0.5) ** 2 + ((y1 + y2) / 2 / H - 0.5) ** 2) ** 0.5)
                print(f"    {c[10:]:8s} #{k+1} {'HIT' if hit else '   '} s={d['score']:.3f} col={ns['colour_in_box'](col, d['box']):.3f} "
                      f"anom={ns['box_anomaly'](an, d['box'], W, H):.1f} area={(x2-x1)*(y2-y1)/(W*H):.3f} rad={rad:.2f} "
                      f"sil={any(ns['_touches'](d['box'], b) for b in sil)}")

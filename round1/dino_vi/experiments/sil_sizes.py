"""Silhouette evidence for bent tabs: biggest 'differs from itself rotated' blob on every metal nut picture."""
import sys, numpy as np, cv2
sys.path.insert(0, "/home/user/work")
import h2
P = sys.argv[1].rstrip("/") + "/"
ns = h2.load_script(open(P + "script.py").read())
def blobs(image, thr, size=512):
    im = ns["_shrink"](image, size)
    filled, _ = ns["_fill_largest"](ns["_otsu"](cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), 5))
    f = filled.astype(np.float32) / 255
    c = ns["_refine_center"](f, ns["_centroid"](filled), np.ones_like(f, bool), 90, (2, 1, 0.5))
    d = np.min([np.abs(f - ns["_rot"](f, c, a, cv2.BORDER_CONSTANT)) for a in (90, 180, 270)], axis=0)
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    d = cv2.resize(d, (256, 256), interpolation=cv2.INTER_AREA)
    differs = (d > thr).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(differs, np.ones((7, 7), np.uint8)))
    return sorted([int(differs[cc == j].sum()) for j in range(1, n)], reverse=True)[:3]
rows = {}
for si, S in enumerate(h2.SETS):
    for r, im in zip(S["recs"], S["imgs"]):
        if r["category"] != "metal_nut": continue
        g = r["boxes"][0]["label"].split("_")[-1] if r["boxes"] else "good"
        rows.setdefault(g, []).append((si, r["file"], blobs(im, 0.5), blobs(im, 0.3)))
for g, v in rows.items():
    print(g)
    for x in v: print("   ", x)

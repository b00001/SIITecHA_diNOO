"""Premise test, hypothesis A (team lead: "unwrap the bottle to R vs theta and the defect shows more clearly").
DINO-VII already unwraps (bottle_anomaly: 720 angles x R, each ring minus its median / MAD) but maps the result back
and takes the p90 inside the box, which is noisy for a small chip. Here the box is read in polar space instead:
  P(theta) = mean of the ring deviation d(theta, r) over the radii the box covers (a 1-D angular profile)
  z = (max of P over the box's angle range - median of P over all 720 angles) / MAD of P
A chip on the rim should be a sharp peak of P at its angles. Compared with the current feature (p90 of the box).
usage: python polar_rim.py"""
import json, os
from pathlib import Path
import numpy as np, cv2

W = Path(os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work"))
HERE = Path(__file__).resolve().parent
ns = {"np": np, "cv2": cv2}
exec(open(HERE.parent / "script.py", encoding="utf-8").read(), ns)
SIZE = 384


def polar(image):
    im = ns["_shrink"](image, SIZE)
    s = im.shape[1] / image.shape[1]
    lab = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 1.5)
    g = lab[..., 0]
    h, w = g.shape
    ys, xs = np.mgrid[:h, :w]
    disk = (xs - w / 2) ** 2 + (ys - h / 2) ** 2 < (0.45 * w) ** 2
    c = ns["_refine_center"](g, np.array([w / 2, h / 2], float), disk, 33, (8, 4, 2, 1))
    R = SIZE / 2
    pol = cv2.warpPolar(lab, (int(R), 720), (float(c[0]), float(c[1])), R, cv2.WARP_POLAR_LINEAR)
    med = np.median(pol, axis=0, keepdims=True)
    mad = np.median(np.abs(pol - med), axis=0, keepdims=True) + 2
    d = np.sqrt((((pol - med) / mad) ** 2).sum(-1))
    return s, c, R, d                                   # d: 720 angles x R radii


def box_polar(box, s, c, R):
    """angle indices (0..719) and radius range the box covers, from its 4 corners and edge midpoints"""
    x1, y1, x2, y2 = [v * s for v in box]
    xs = np.linspace(x1, x2, 15); ys = np.linspace(y1, y2, 15)
    gx, gy = np.meshgrid(xs, ys)
    dx, dy = gx - c[0], gy - c[1]
    ang = (np.degrees(np.arctan2(dy, dx)) % 360) * 2
    rad = np.hypot(dx, dy)
    a = np.unique(ang.astype(int) % 720)
    inside = x1 <= c[0] <= x2 and y1 <= c[1] <= y2
    return (np.arange(720) if inside else a), max(0, int(rad.min())), min(int(R) - 1, int(np.ceil(rad.max())))


def features(d, box, s, c, R, p90):
    a, r1, r2 = box_polar(box, s, c, R)
    if r2 <= r1:
        return None
    P = d[:, r1:r2 + 1].mean(1)
    med = np.median(P); mad = np.median(np.abs(P - med)) + 1e-6
    return dict(z=float((P[a].max() - med) / mad), p90=p90, r_mid=(r1 + r2) / 2 / R)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def main():
    cands = json.load(open(W / "analysis" / "dino_vii_cands.json"))
    rows = []
    for st in ("siitec_round1_train", "siitec_round1_rot"):
        for r in json.load(open(W / st / "labels.json"))["images"]:
            if r["category"] != "bottle":
                continue
            cs = [d for d in cands[st].get(r["file"], []) if d["label"] == "bottle_broken_small" and d["score"] >= 0.02]
            if not cs:
                continue
            img = cv2.cvtColor(cv2.imread(str(W / st / "images" / r["file"])), cv2.COLOR_BGR2RGB)
            s, c, R, d = polar(img)
            an = ns["_anomaly256"](img, "bottle", 0.48)
            h, w = img.shape[:2]
            gt = [g["box"] for g in r["boxes"] if g["label"] == "bottle_broken_small"]
            truth = "+".join(sorted({g["label"][7:] for g in r["boxes"]})) or "good"
            for k, dd in enumerate(sorted(cs, key=lambda x: -x["score"])):
                f = features(d, dd["box"], s, c, R, ns["box_anomaly"](an, dd["box"], w, h))
                if f:
                    rows.append(dict(set=st[14:], file=r["file"], truth=truth, rank=k + 1, score=dd["score"],
                                     hit=max((iou(dd["box"], g) for g in gt), default=0) >= 0.3, **f))
    json.dump(rows, open(W / "analysis" / "polar_rim_rows.json", "w"), indent=0)
    for key in ("z", "p90"):
        for lab, sel in (("hit", lambda x: x["hit"]), ("miss on good", lambda x: not x["hit"] and x["truth"] == "good"),
                         ("miss other", lambda x: not x["hit"] and x["truth"] != "good")):
            v = sorted(x[key] for x in rows if sel(x)); n = len(v)
            print(f"{key:4s} {lab:13s} n={n:3d} p10={v[n//10]:.1f} p25={v[n//4]:.1f} med={v[n//2]:.1f} p75={v[3*n//4]:.1f} max={v[-1]:.1f}")
    print("-- target misses (hit rows below the 0.176 threshold) --")
    for x in rows:
        if x["hit"]:
            print(f"{x['set']:5s} {x['file']} #{x['rank']} s={x['score']:.3f} z={x['z']:.1f} p90={x['p90']:.1f} r={x['r_mid']:.2f}")


if __name__ == "__main__":
    main()

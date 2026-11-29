"""Premise test for a scratch-line rule on metal nuts, one row per OWLv2 scratch candidate.
A scratch here is a straight band where the coating is ground off: grey/tan and much smoother than the coating.
  band map  = smoothness ratio: the nut's median fine texture |L - blur(L)| / the local one (2 = twice as smooth)
  band box  = mean band map in the box (1 = an ordinary bit of nut)
  line      = the anchor box's band pixels (band map > BAND_T) → principal axis (PCA on pixel coordinates),
              width w = sqrt(12 λ_minor) (variance of a uniform strip of width w is w²/12)
  support   = fraction of the anchor's strip (|n·(p − μ)| <= w/2) inside another box that is band
The anchor is the highest-scoring scratch candidate (what the rule would see); answers only label the rows.
usage: python scratch_line.py   (needs $SIITEC_WORK/analysis/dino_vii_cands.json from tools/errors.py)"""
import json, os
from pathlib import Path
import numpy as np, cv2

W = Path(os.environ.get("SIITEC_WORK", "/home/user/work"))
HERE = Path(__file__).resolve().parent
ns = {"np": np, "cv2": cv2}
exec(open(HERE.parent / "script.py", encoding="utf-8").read(), ns)
SIZE, BAND_T, FLOOR = 512, 2.0, 0.03
REFINE = os.environ.get("REFINE", "1") == "1"


def band_map(image):
    """(scale, nut mask, smoothness map / its median on the nut) at SIZE px."""
    im = ns["_shrink"](image, SIZE)
    s = im.shape[1] / image.shape[1]
    filled, _ = ns["_fill_largest"](ns["_otsu"](cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), 9))
    m = cv2.erode(filled, np.ones((11, 11), np.uint8)) > 0
    L = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    t = cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 2)), (0, 0), 4)
    lit = L > 0.5 * np.median(L[m])                     # the dark centre hole is smooth too: not a band
    return s, m, (np.median(t[m]) / np.maximum(t, 1e-3)) * m * lit


def region(shape, box, s, m):
    bm = np.zeros(shape, bool)
    x1, y1, x2, y2 = [int(round(v * s)) for v in box]
    bm[max(0, y1):y2, max(0, x1):x2] = True
    return bm & m


def band_line(E, m, box, s):
    """(μ, unit normal n, width w, elongation sqrt(λ1/λ2)) of the band pixels in box, or None."""
    ys, xs = np.nonzero(region(E.shape, box, s, m) & (E > BAND_T))
    if xs.size < 50:
        return None
    p = np.stack([xs, ys], 1).astype(np.float64)
    mu = p.mean(0)
    lam, vec = np.linalg.eigh(np.cov((p - mu).T))
    return mu, vec[:, 0], float(np.sqrt(12 * max(lam[0], 1e-6))), float(np.sqrt(lam[1] / max(lam[0], 1e-6)))


def refine(E, m, line, span=20, step=1.0):
    """Long-baseline fit: around the PCA line, the line through the anchor whose strip over the whole nut has the
    highest band fraction (angles ±span°, offsets ±w). A short piece of band gives a noisy angle; the whole band
    gives a precise one, and the error of an extended line grows with distance."""
    mu, n, w, el = line
    ys, xs = np.nonzero(m)
    band = E[ys, xs] > BAND_T
    t0 = np.arctan2(n[1], n[0])
    best = (-1.0, n, mu)
    for dt in np.deg2rad(np.arange(-span, span + step, step)):
        nn = np.array([np.cos(t0 + dt), np.sin(t0 + dt)])
        d0 = (xs - mu[0]) * nn[0] + (ys - mu[1]) * nn[1]
        for off in np.arange(-w, w + 1, 2.0):
            on = np.abs(d0 - off) <= w / 2
            if on.sum() > 0:
                f = float(band[on].mean())
                if f > best[0]:
                    best = (f, nn, mu + off * nn)
    return best[2], best[1], w, el


def support(E, m, line, box, s):
    """Fraction of the line's strip inside box that is band (None if the strip barely enters the box)."""
    mu, n, w, _ = line
    ys, xs = np.nonzero(region(E.shape, box, s, m))
    if xs.size == 0:
        return None
    on = np.abs((xs - mu[0]) * n[0] + (ys - mu[1]) * n[1]) <= w / 2
    x1, y1, x2, y2 = [v * s for v in box]
    if on.sum() < 0.25 * min(x2 - x1, y2 - y1) * w:
        return None
    return float((E[ys[on], xs[on]] > BAND_T).mean())


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def main():
    cands = json.load(open(W / "analysis" / "dino_vii_cands.json"))
    rows = []
    for setname in ("siitec_round1_train", "siitec_round1_rot"):
        for r in json.load(open(W / setname / "labels.json"))["images"]:
            if r["category"] != "metal_nut":
                continue
            gt = [g["box"] for g in r["boxes"] if g["label"] == "metal_nut_scratch"]
            truth = sorted({g["label"][10:] for g in r["boxes"]}) or ["good"]
            cs = sorted([d for d in cands[setname].get(r["file"], []) if d["label"] == "metal_nut_scratch"
                         and d["score"] >= FLOOR], key=lambda d: -d["score"])
            if not cs:
                continue
            img = cv2.cvtColor(cv2.imread(str(W / setname / "images" / r["file"])), cv2.COLOR_BGR2RGB)
            s, m, E = band_map(img)
            line = band_line(E, m, cs[0]["box"], s)
            if line is not None and REFINE:
                line = refine(E, m, line)
            for k, d in enumerate(cs):
                bm = region(E.shape, d["box"], s, m)
                rows.append(dict(set=setname[14:], file=r["file"], truth="+".join(truth), rank=k + 1,
                                 score=d["score"], hit=max((iou(d["box"], g) for g in gt), default=0.0) >= 0.3,
                                 band=round(float(E[bm].mean()) if bm.any() else 0.0, 2),
                                 frac=round(float((E[bm] > BAND_T).mean()) if bm.any() else 0.0, 2),
                                 elong=None if line is None or k else round(line[3], 1),
                                 sup=None if line is None or k == 0 else support(E, m, line, d["box"], s)))
    json.dump(rows, open(W / "analysis" / f"scratch_line_rows{int(REFINE)}.json", "w"), indent=0)
    for r in rows:
        if "scratch" in r["truth"] and (r["score"] >= 0.045 or r["hit"]) or r["score"] >= 0.075:
            sup = "-" if r["sup"] is None else f"{r['sup']:.2f}"
            print(f"{r['set']:5s} {r['file']} {r['truth']:14s} #{r['rank']:<2d} s={r['score']:.3f} "
                  f"{'HIT ' if r['hit'] else 'miss'} band={r['band']:5.2f} frac={r['frac']:.2f} "
                  f"elong={r['elong']} sup={sup}")
    for name, key in (("band (box mean)", "band"), ("band fraction", "frac")):
        for lab, sel in (("hit", True), ("miss", False)):
            v = sorted(r[key] for r in rows if r["hit"] == sel and r["score"] >= 0.045)
            print(f"{name:16s} {lab:4s} n={len(v):3d} min={v[0]:.2f} p10={v[len(v)//10]:.2f} med={v[len(v)//2]:.2f} max={v[-1]:.2f}")
    for lab, sel in (("hit", True), ("miss", False)):
        v = sorted(r["sup"] for r in rows if r["hit"] == sel and r["rank"] > 1 and r["sup"] is not None)
        n = sum(1 for r in rows if r["hit"] == sel and r["rank"] > 1)
        print(f"line support {lab:4s} on the line {len(v)}/{n}" + (f" min={v[0]:.2f} med={v[len(v)//2]:.2f} max={v[-1]:.2f}" if v else ""))


if __name__ == "__main__":
    main()

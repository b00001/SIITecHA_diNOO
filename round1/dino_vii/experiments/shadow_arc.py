"""Premise test, hypothesis D (team lead): a shadow on a good nut follows the nut's rings, so in polar coordinates
around the nut centre it is a band of constant r (an arc in the picture); a real scratch is a straight line in the
picture (a curve r = d / cos(theta - phi) in polar). For the anomalous pixels inside each OWLv2 scratch box:
  sigma_line = sqrt(lambda_minor) of their coordinates (spread across the best straight line)
  sigma_circ = std of their distance to the nut centre (spread across the best circle around the centre)
  rho = sigma_circ / sigma_line   (> 1: more line-like = scratch, < 1: more arc-like = ring/shadow)
Anomalous pixels: DINO-VII's 4-fold anomaly map (nut_anomaly) above P_ANOM of the box, at 512 px.
The centre is DINO-VII's _refine_center (the point the nut turns about). Answers only label the rows.
usage: python shadow_arc.py"""
import json, os
from pathlib import Path
import numpy as np, cv2

W = Path(os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work"))
HERE = Path(__file__).resolve().parent
ns = {"np": np, "cv2": cv2}
exec(open(HERE.parent / "script.py", encoding="utf-8").read(), ns)
P_ANOM, FLOOR = 80, 0.06


def centre_and_map(image):
    im = ns["_shrink"](image, 512)
    filled, _ = ns["_fill_largest"](ns["_otsu"](cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), 9))
    lab = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 2)
    c = ns["_refine_center"](lab[..., 0], ns["_centroid"](filled), cv2.erode(filled, np.ones((5, 5), np.uint8)) > 0, 90, (2, 1, 0.5))
    an = np.min([np.sqrt(((lab - ns["_rot"](lab, c, a)) ** 2).sum(-1)) for a in (90, 180, 270)], axis=0)
    an[cv2.erode(filled, np.ones((9, 9), np.uint8)) == 0] = 0
    return im.shape[1] / image.shape[1], c, an


def rho(an, c, box, s):
    x1, y1, x2, y2 = [int(round(v * s)) for v in box]
    sub = an[max(0, y1):y2, max(0, x1):x2]
    if sub.size == 0 or not (sub > 0).any():
        return None
    t = np.percentile(sub[sub > 0], P_ANOM)
    ys, xs = np.nonzero(sub >= t)
    if xs.size < 30:
        return None
    p = np.stack([xs + max(0, x1), ys + max(0, y1)], 1).astype(np.float64)
    lam = np.linalg.eigvalsh(np.cov((p - p.mean(0)).T))
    r = np.hypot(p[:, 0] - c[0], p[:, 1] - c[1])
    return float(r.std() / np.sqrt(max(lam[0], 1e-6)))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def main():
    cands = json.load(open(W / "analysis" / "dino_vii_cands.json"))
    rows = []
    for st in ("siitec_round1_train", "siitec_round1_rot"):
        for r in json.load(open(W / st / "labels.json"))["images"]:
            if r["category"] != "metal_nut":
                continue
            cs = [d for d in cands[st].get(r["file"], []) if d["label"] == "metal_nut_scratch" and d["score"] >= FLOOR]
            if not cs:
                continue
            gt = [g["box"] for g in r["boxes"] if g["label"] == "metal_nut_scratch"]
            img = cv2.cvtColor(cv2.imread(str(W / st / "images" / r["file"])), cv2.COLOR_BGR2RGB)
            s, c, an = centre_and_map(img)
            truth = sorted({g["label"][10:] for g in r["boxes"]}) or ["good"]
            for d in cs:
                rows.append(dict(set=st[14:], file=r["file"], truth="+".join(truth), score=d["score"],
                                 hit=max((iou(d["box"], g) for g in gt), default=0) >= 0.3, rho=rho(an, c, d["box"], s)))
    json.dump(rows, open(W / "analysis" / "shadow_arc_rows.json", "w"), indent=0)
    for lab, sel in (("scratch hit", lambda r: r["hit"]), ("box on good nut", lambda r: r["truth"] == "good"),
                     ("other miss", lambda r: not r["hit"] and r["truth"] != "good")):
        v = sorted(r["rho"] for r in rows if sel(r) and r["rho"] is not None)
        q = lambda f: v[min(len(v) - 1, int(f * len(v)))]
        print(f"{lab:16s} n={len(v):4d} rho p10={q(0.1):.2f} p25={q(0.25):.2f} med={q(0.5):.2f} p75={q(0.75):.2f}")
    print("-- the lead's pictures (score >= 0.075) and every hit --")
    for r in rows:
        if r["file"] in ("train_0112.jpg", "train_0130.jpg", "train_0146.jpg") and r["score"] >= 0.075 or r["hit"] and r["score"] >= 0.075:
            print(f"{r['set']:5s} {r['file']} {r['truth']:8s} s={r['score']:.3f} {'HIT ' if r['hit'] else 'miss'} rho={r['rho']}")


if __name__ == "__main__":
    main()

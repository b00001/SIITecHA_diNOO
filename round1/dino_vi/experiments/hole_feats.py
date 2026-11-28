"""Hole candidates on hazelnut pictures (train + rotated): does a dark round spot inside the box separate real holes?
For each hazelnut picture: hole candidates with score >= 0.015, whether they hit a hole answer, and features."""
import sys, numpy as np, cv2
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = sys.argv[1].rstrip("/") + "/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
C = "hazelnut_hole"
def spots(im, delta, size=384):
    """dark, roundish connected components on the shell -> list of (cx, cy, r, circularity) in picture coords"""
    H, W = im.shape[:2]; small = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    L = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    shell = cv2.resize(ns["cached"](ns["shell_mask"], im), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    inner = cv2.erode(shell.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    med = np.median(L[inner]) if inner.any() else 128
    m = ((L < med - delta) & inner).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out = []
    for cnt in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        a = cv2.contourArea(cnt); per = cv2.arcLength(cnt, True)
        if a < 6 or per == 0: continue
        (x, y), rad = cv2.minEnclosingCircle(cnt)
        out.append((x * W / size, y * H / size, rad * W / size, 4 * np.pi * a / per ** 2, a / (np.pi * rad * rad + 1e-9)))
    return out
for si, (S, cd) in enumerate(zip(h2.SETS, cds)):
    for r, im, ds in zip(S["recs"], S["imgs"], cd):
        if r["category"] != "hazelnut": continue
        H, W = im.shape[:2]; sp = spots(im, 40)
        gh = [g for g in r["boxes"] if g["label"] == C]
        hc = sorted([d for d in ds if d["label"] == C], key=lambda d: -d["score"])[:10]
        for k, d in enumerate(hc):
            if d["score"] < 0.015: break
            x1, y1, x2, y2 = d["box"]; hit = any(so._iou(d["box"], g["box"]) >= 0.3 for g in gh)
            inside = [s for s in sp if x1 <= s[0] <= x2 and y1 <= s[1] <= y2]
            best = max(inside, key=lambda s: s[2], default=None)
            area = (x2 - x1) * (y2 - y1) / (W * H)
            f = f"r/box={best[2] / max(1, min(x2 - x1, y2 - y1)):.2f} circ={best[3]:.2f} fill={best[4]:.2f}" if best else "no-spot"
            print(f"{'HIT ' if hit else 'miss'} set{si} {r['file']} gt={[g['label'][9:] for g in r['boxes']] or ['good']} rank={k+1} score={d['score']:.3f} area={area:.4f} {f}")

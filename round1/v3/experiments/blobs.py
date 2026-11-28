import numpy as np, cv2
def blobs_from(an, W, thr, k=9, min_px=12, mask_r=0.47, norm=True):
    """an: 256x256 anomaly map -> list of (box in W-pixel coords, peak, mean, area_frac, radius)"""
    a = an.astype(np.float32).copy()
    yy, xx = np.mgrid[:256, :256]; a[(xx-128)**2 + (yy-128)**2 > (mask_r*256)**2] = 0
    base = (np.median(a[a > 0]) + 1e-6) if norm else 1.0; a = a / base
    m = (a > thr).astype(np.uint8)
    m = cv2.dilate(m, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    out = []; s = W / 256
    for j in range(1, n):
        x, y, w, h, area = st[j]
        core = (lab == j) & (a > thr)
        if core.sum() < min_px: continue
        x1, y1, x2, y2 = x + k//2, y + k//2, x + w - k//2, y + h - k//2
        r = np.hypot((x1+x2)/2/256 - .5, (y1+y2)/2/256 - .5)
        out.append(dict(box=[x1*s, y1*s, x2*s, y2*s], peak=float(a[core].max()), mean=float(a[core].mean()), mass=float(a[core].sum()),
                        npx=int(core.sum()), size=(x2-x1)*(y2-y1)/65536, r=float(r)))
    return out

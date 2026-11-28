import cv2, numpy as np
def _rot(img, c, ang):
    R = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, 1.0)
    return cv2.warpAffine(img, R, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
def bottle_center(g):
    h, w = g.shape; c = np.array([w / 2, h / 2], float)
    ys, xs = np.mgrid[:h, :w]; disk = (xs - w/2) ** 2 + (ys - h/2) ** 2 < (0.45 * w) ** 2
    def cost(cc):
        return float(np.abs(g - _rot(g, cc, 33))[disk].mean())
    cur = cost(c)
    for s in (8, 4, 2, 1):
        improved = True
        while improved:
            improved = False
            for dx, dy in ((s,0),(-s,0),(0,s),(0,-s)):
                v = cost(c + [dx, dy])
                if v < cur: cur, c, improved = v, c + [dx, dy], True
    return c
def bottle_anomaly(image, size=384):
    s = size / max(image.shape[:2])
    im = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 1.5)
    c = bottle_center(lab[..., 0])
    R = size / 2
    pol = cv2.warpPolar(lab, (int(R), 720), (float(c[0]), float(c[1])), R, cv2.WARP_POLAR_LINEAR)   # rows=angle, cols=radius
    med = np.median(pol, axis=0, keepdims=True)
    # spread per radius so that busy rings (rim glints) need a bigger difference
    mad = np.median(np.abs(pol - med), axis=0, keepdims=True) + 2
    d = np.sqrt((((pol - med) / mad) ** 2).sum(-1))
    an = cv2.warpPolar(d.astype(np.float32), (im.shape[1], im.shape[0]), (float(c[0]), float(c[1])), R,
                       cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP)
    return cv2.resize(an, (image.shape[1], image.shape[0])), c / s

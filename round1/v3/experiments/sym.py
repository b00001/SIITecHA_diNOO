import cv2, numpy as np
def nut_center(image):
    g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, m = cv2.threshold(cv2.GaussianBlur(g, (9, 9), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = max(cs, key=cv2.contourArea)
    filled = np.zeros_like(m); cv2.drawContours(filled, [big], -1, 255, -1)
    M = cv2.moments(filled, True)
    return np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]]), filled
def rot(img, c, ang):
    R = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, 1.0)
    return cv2.warpAffine(img, R, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
def refine(g, c, mask, step=(2, 1, 0.5)):
    best = c.copy()
    def cost(cc):
        r = rot(g, cc, 90); return float(np.abs(g - r)[mask].mean())
    cur = cost(best)
    for s in step:
        improved = True
        while improved:
            improved = False
            for dx, dy in ((s,0),(-s,0),(0,s),(0,-s)):
                cc = best + [dx, dy]; v = cost(cc)
                if v < cur: cur, best, improved = v, cc, True
    return best, cur
def nut_anomaly(image, size=512):
    s = size / max(image.shape[:2])
    im = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    c, filled = nut_center(im)
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (0, 0), 2)
    g = lab[..., 0]
    mask = cv2.erode(filled, np.ones((5, 5), np.uint8)) > 0
    c, _ = refine(g, c, mask)
    diffs = []
    for a in (90, 180, 270):
        r = rot(lab, c, a)
        diffs.append(np.sqrt(((lab - r) ** 2).sum(-1)))
    an = np.min(diffs, axis=0)
    # union of masks so that missing material (bent tab outside) also counts
    union = (filled > 0)
    for a in (90, 180, 270):
        union |= rot(filled, c, a) > 0
    an[~union] = 0
    return cv2.resize(an, (image.shape[1], image.shape[0])), c / s

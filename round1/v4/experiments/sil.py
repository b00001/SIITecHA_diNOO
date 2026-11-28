import sys, numpy as np, cv2, pickle
sys.path.insert(0, "/home/user/work")
def _rot(img, c, ang):
    R = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, 1.0)
    return cv2.warpAffine(img, R, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
def sil_anomaly(image, size=512):
    s = size / max(image.shape[:2])
    im = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m); cv2.drawContours(filled, [max(cs, key=cv2.contourArea)], -1, 255, -1)
    f = filled.astype(np.float32) / 255
    M = cv2.moments(filled, True); c = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
    # refine centre on silhouette agreement
    def cost(cc): return float(np.abs(f - _rot(f, cc, 90)).mean())
    cur = cost(c)
    for st in (2, 1, 0.5):
        imp = True
        while imp:
            imp = False
            for dx, dy in ((st,0),(-st,0),(0,st),(0,-st)):
                v = cost(c + [dx, dy])
                if v < cur: cur, c, imp = v, c + [dx, dy], True
    d = np.min([np.abs(f - _rot(f, c, a)) for a in (90, 180, 270)], axis=0)
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))   # drop 1-2 px edge jitter
    return d
if __name__ == "__main__":
    import h2
    out = {}
    for si, S in enumerate(h2.SETS):
        for i, (r, im) in enumerate(zip(S["recs"], S["imgs"])):
            if r["category"] != "metal_nut": continue
            out[(si, i)] = cv2.resize(sil_anomaly(im), (256, 256), interpolation=cv2.INTER_AREA).astype(np.float16)
    pickle.dump(out, open("/home/user/work/sil_anom.pkl", "wb")); print(len(out))

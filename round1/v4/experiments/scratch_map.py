import sys, numpy as np, cv2, pickle
sys.path.insert(0, "/home/user/work")
import h2
def line_map(image, size=512):
    s = size / max(image.shape[:2])
    g = cv2.cvtColor(cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    _, m = cv2.threshold(cv2.GaussianBlur(g, (9, 9), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inner = cv2.erode(m, np.ones((9, 9), np.uint8)) > 0
    gb = cv2.GaussianBlur(g, (0, 0), 1.2)
    out = np.zeros(g.shape, np.float32)
    L = 21
    for ang in range(0, 180, 15):
        k = np.zeros((L, L), np.uint8); c = L // 2
        dx, dy = np.cos(np.deg2rad(ang)) * c, np.sin(np.deg2rad(ang)) * c
        cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
        # dark line: closing with a line kernel fills it only along its direction -> black-hat strongest when aligned
        bh = cv2.morphologyEx(gb, cv2.MORPH_BLACKHAT, k).astype(np.float32)
        out = np.maximum(out, bh)
    # subtract isotropic black-hat (speckle texture responds to every direction)
    iso = cv2.morphologyEx(gb, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(np.float32)
    out = np.clip(out - iso, 0, None); out[~inner] = 0
    return out
out = {}
for si, S in enumerate(h2.SETS):
    for i, (r, im) in enumerate(zip(S["recs"], S["imgs"])):
        if r["category"] != "metal_nut": continue
        out[(si, i)] = cv2.resize(line_map(im), (256, 256), interpolation=cv2.INTER_AREA).astype(np.float16)
pickle.dump(out, open("/home/user/work/line_anom.pkl", "wb")); print(len(out))

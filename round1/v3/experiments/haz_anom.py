import sys, numpy as np, cv2, pickle
sys.path.insert(0, "/home/user/work")
import h2
def haz_anomaly(image, size=384):
    s = size / max(image.shape[:2])
    im = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
    bg = cv2.medianBlur(lab, 31).astype(np.float32)
    d = np.sqrt(((cv2.GaussianBlur(lab.astype(np.float32), (0, 0), 1.5) - bg) ** 2).sum(-1))
    fg = cv2.erode((lab[..., 0] > 50).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    d[~fg] = 0
    return d
out = {}
for si, S in enumerate(h2.SETS):
    for i, (r, im) in enumerate(zip(S["recs"], S["imgs"])):
        if r["category"] != "hazelnut": continue
        out[(si, i)] = cv2.resize(haz_anomaly(im), (256, 256), interpolation=cv2.INTER_AREA).astype(np.float16)
pickle.dump(out, open("/home/user/work/haz_anom.pkl", "wb")); print(len(out))

# per-picture anomaly maps (metal_nut) for both sets, saved small
import sys, numpy as np, cv2, pickle
sys.path.insert(0, "/home/user/work")
from sym import nut_anomaly
import h2
out = {}
for si, S in enumerate(h2.SETS):
    for i, (r, im) in enumerate(zip(S["recs"], S["imgs"])):
        if r["category"] != "metal_nut": continue
        an, c = nut_anomaly(im)
        out[(si, i)] = cv2.resize(an, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float16)
pickle.dump(out, open("/home/user/work/nut_anom.pkl", "wb")); print(len(out))

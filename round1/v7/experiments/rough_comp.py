import sys, json, numpy as np, cv2
sys.path.insert(0, "/home/user/work")
from rough import rough_map
d = json.load(open("siitec_round1_train/labels.json"))
rows = []
for r in d["images"]:
    if r["category"] != "hazelnut": continue
    im = cv2.cvtColor(cv2.imread("siitec_round1_train/images/" + r["file"]), cv2.COLOR_BGR2RGB)
    e, sh, small = rough_map(im)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32); lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    m = ((cv2.GaussianBlur(e, (0, 0), 2) > 5.5) & sh).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(m)
    edge = (sh & ~(cv2.erode(sh.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0))
    k = 384 / r["width"]; gtm = np.zeros(m.shape, bool)
    for b in r["boxes"]:
        x1, y1, x2, y2 = [int(v * k) for v in b["box"]]; gtm[y1:y2, x1:x2] = True
    shell_s = np.median(hsv[..., 1][sh]); shell_v = np.median(hsv[..., 2][sh])
    for j in range(1, n):
        comp = cc == j; area = comp.sum() / sh.sum()
        if area < 0.01: continue
        rows.append(dict(img=r["file"], cls=(r["boxes"][0]["label"][9:] if r["boxes"] else "good"), defect=float((comp & gtm).sum() / comp.sum()),
                         area=round(float(area), 3), touch=round(float((comp & edge).sum() / comp.sum()), 2), e=round(float(e[comp].mean()), 1),
                         e90=round(float(np.percentile(e[comp], 90)), 1),
                         s_rel=round(float(np.median(hsv[..., 1][comp]) / shell_s), 2), v_rel=round(float(np.median(hsv[..., 2][comp]) / shell_v), 2),
                         Lstd=round(float(lab[..., 0][comp].std()), 1)))
import collections
grp = collections.defaultdict(list)
for x in rows: grp["defect" if x["defect"] > 0.5 else "normal"].append(x)
for g, v in grp.items():
    print(g, len(v))
    for key in ("area", "touch", "e", "e90", "s_rel", "v_rel", "Lstd"):
        a = np.array([x[key] for x in v]); print(f"   {key:6s} p10={np.percentile(a,10):.2f} med={np.median(a):.2f} p90={np.percentile(a,90):.2f}")
json.dump(rows, open("/home/user/work/rough_comp.json", "w"))

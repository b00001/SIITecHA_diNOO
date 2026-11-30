"""Build <page>/transforms.json for the walkthrough chosen by WALK (walk_config.py: vii → DINO-VII, viii → DINO-VIII),
starting from the DINO-VI file, in place.
- every "used at" reference [function, line] moves to DINO-VII's line numbers (line map, checked against the function's range)
- t24 / t26 / t40 now make reference regions that only pick an OWLv2 box; their text says so
- hole_spots is added where it uses an existing transform; two new transforms with pictures from the DINO-VII samples
usage: python transforms_dino7.py     (needs SIITEC_WORK with explain_samples.pkl and siitec_round1_train; rerun-safe)"""
import ast, base64, json, os, pickle, subprocess
from pathlib import Path
import numpy as np, cv2
from linemap import line_map, func_keys, R1
from walk_config import C, encode, put, put_bytes, save_inline

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ["SIITEC_WORK"])
OLD, NEW = R1 / "dino_vi" / "script.py", C["script"] / "script.py"
SRC = NEW.read_text(encoding="utf-8")
LINES = SRC.splitlines()
RANGE = func_keys(SRC)                 # nested repeats are "<parent>.<name>"
M = line_map(OLD, NEW)
ns = {"np": np, "cv2": cv2}
exec(compile(SRC, "script.py", "exec"), ns)
SM = pickle.load(open(WORK / C["pkl"], "rb"))


def at(func, snippet):
    a, b = RANGE[func]
    hits = [k for k in range(a, b + 1) if snippet in LINES[k - 1]]
    assert len(hits) == 1, (func, snippet, hits)
    return [func, hits[0]]


def at_any(func, *snippets):
    """the first snippet found in the function (a later version may have rewritten the line)"""
    for s_ in snippets:
        a_, b_ = RANGE[func]
        if any(s_ in LINES[k - 1] for k in range(a_, b_ + 1)):
            return at(func, s_)
    raise AssertionError((func, snippets))


def rd(f, picture_set="siitec_round1_train"):
    return cv2.cvtColor(cv2.imread(str(WORK / picture_set / "images" / f)), cv2.COLOR_BGR2RGB)


def uri(a, side=None):
    side = side or C["tf_side"]
    a = np.asarray(a)
    if a.dtype == bool:
        a = a.astype(np.uint8) * 255
    s = side / max(a.shape[:2])
    a = cv2.resize(a, (max(1, int(a.shape[1] * s)), max(1, int(a.shape[0] * s))),
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
    png = a.ndim == 2 and len(np.unique(a[::3, ::3])) <= 3
    b = cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if a.ndim == 3 else a
    return put(b, "png" if png else C["tf_fmt"], C["tf_q"])


def I(a, cap):
    if not C["files"]:
        return {"src": uri(a), "cap": cap}
    h, w = np.asarray(a).shape[:2]           # files: about twice the pixels, shown at the DINO-VII size (220 px side)
    return {"src": uri(a), "cap": cap, "w": round(w * 220 / max(h, w))}


def draw(img, boxes):
    o = img.copy(); t = max(2, img.shape[0] // 150)
    for b, c in boxes:
        cv2.rectangle(o, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), c, t)
    return o


GT_C, KEEP_C, EVID_C, OLD_C = (40, 200, 120), (255, 140, 0), (120, 100, 230), (220, 50, 50)
iou = ns["iou"]

BASE = "0947bb0"   # last commit whose page/transforms.json is the DINO-VI one: start from it, so a rerun gives the same file
T = json.loads(subprocess.run(["git", "show", f"{BASE}:round1/v7/explain/page/transforms.json"], cwd=HERE,
                              capture_output=True, check=True).stdout.decode("utf-8"))
items = {it["id"]: it for it in T["items"]}
if C["files"]:                 # DINO-VIII: the DINO-VI pictures kept in git become files byte for byte (never re-encoded)
    for it in T["items"]:
        for im in it["imgs"]:
            if im["src"].startswith("data:image/"):
                mime, b64 = im["src"][len("data:image/"):].split(";base64,", 1)
                im["src"] = put_bytes(base64.b64decode(b64), "png" if mime == "png" else "jpg", im["src"])

# ---------------------------------------------------------------- 1. line numbers DINO-VI -> DINO-VII
dropped = []
for it in T["items"]:
    new = []
    for f, k in it["where"]:
        if k in M and RANGE[f][0] <= M[k] <= RANGE[f][1]:
            new.append([f, M[k]])
        else:
            dropped.append((it["id"], f, k))
    it["where"] = new
print("references moved; dropped (line rewritten in DINO-VII):", dropped)

# ---------------------------------------------------------------- 2. regions that only pick an OWLv2 box
t = items["t24"]
t["use"] = ("DINO-VII: เป็นบริเวณตัวน็อต ใช้เลือกกรอบ OWLv2 ที่ทับมากสุดเป็นคำตอบน็อตคว่ำ (pick_owl ไม่ส่งกรอบนี้คืนเอง) "
            "· และใช้คำนวณอัตราปรับขนาดเป็น 600 px")
t["where"].append(at("my_filter", 'd = pick_owl(detections, region, "metal_nut_flip")'))
t = items["t26"]
t["use"] = ("DINO-VII: บริเวณตัวพิมพ์ใช้เลือกกรอบ OWLv2 ที่ทับมากสุดเป็นคำตอบ hazelnut_print (pick_owl) "
            "· print ยังได้ 1.00 ทั้งชุดฝึกและชุดหมุน (เดิม v2 ใช้กรอบนี้เป็นคำตอบเอง: 0.53 → 1.00)")
t["where"].append(at_any("my_filter", 'd = pick_owl(detections, p["box"], "hazelnut_print")',
                        'd = pick_owl(detections, p, "hazelnut_print")'))
t = items["t40"]
t["title"] = "กรอบอ้างอิง: เฉลี่ยกรอบที่ซ้อนกัน (WBF) และขยายรอบจุดกลาง"
t["what"] = ("WBF: พิกัดแต่ละด้าน = ค่าเฉลี่ยของกรอบที่ซ้อนกันถ่วงด้วยคะแนน · ขยาย: 1.45 เท่ารอบจุดกลาง (ไม่ให้ล้นภาพ) "
             "· DINO-VII ใช้ทั้งสองเป็นกรอบอ้างอิงเท่านั้น")
t["use"] = ("เฉลยวาดคลุมทั้งบริเวณ ส่วนกรอบอันดับ 1 ของ OWLv2 มักจับแค่บางส่วน กรอบอ้างอิงบอกว่าควรคลุมแค่ไหน "
            "แล้วเลือกกรอบ OWLv2 ที่ตรงกับมันที่สุด (การแปลงถัดไป) · DINO-VI ส่งกรอบนี้คืนเอง ซึ่งสร้างพิกัดใหม่")
t["facts"] = ["DINO-VI (ส่งกรอบนี้คืนเอง) · " + t["facts"][0], t["facts"][1],
              "DINO-VII ปิดทั้งสองแล้วชุดฝึกตก 0.874 → 0.848 · ใช้เป็นกรอบอ้างอิงแทน: กลับมา 0.866 (ชุดหมุน 0.834 → 0.843)"]
t["where"] = [w for w in t["where"] if w[0] == "wbf_refine"] + [
    at_any("_rule_finish", 'ref = wbf_refine(d, detections)["box"]', "ref = wbf_refine(d, detections)"),
    at("_rule_finish", "ref = [max(0, cx - hw)")]

# ---------------------------------------------------------------- 3. hole_spots in existing transforms
for tid, snip in (("t3", "COLOR_RGB2LAB"), ("t6", "small = cv2.resize"), ("t8", "shell = cv2.resize"),
                  ("t17", "m = ((L < med - delta)"), ("t20", "MORPH_OPEN"), ("t21", "inner = cv2.erode")):
    items[tid]["where"].append(at("hole_spots", snip))
def add_ref(tid, ref):
    if ref not in items[tid]["where"]:
        items[tid]["where"].append(ref)


add_ref("t39", at_any("_rule_plausible", "is_large = (x2 - x1) * (y2 - y1) / (w * h) > split", "is_large = area > split"))
# lines the line map could not carry (rewritten in DINO-VII v3 / DINO-VIII v3) are found again by their code
for tid, fn, snips in (("t39", "_rule_plausible", ("area = (x2 - x1) * (y2 - y1) / (w * h)",)),
                       ("t39", "_rule_plausible", ("r_center = np.hypot(cx / w - 0.5, cy / h - 0.5)", "np.hypot(cx / w - 0.5, cy / h - 0.5)")),
                       ("t31", "bottle_anomaly", ("pol = cv2.warpPolar(",)),
                       ("t31", "bottle_anomaly", ("return cv2.warpPolar(d",))):
    if any(any(s_ in LINES[k - 1] for k in range(RANGE[fn][0], RANGE[fn][1] + 1)) for s_ in snips):
        add_ref(tid, at_any(fn, *snips))
# DINO-VII v2/v3 functions that reuse an existing transform
for tid, fn, snip in (("t3", "local_dark_map", "COLOR_RGB2LAB"), ("t11", "local_dark_map", "bg = cv2.medianBlur"),
                      ("t17", "local_dark_map", "(L < med - deep_delta)"), ("t21", "local_dark_map", "inner = cv2.erode"),
                      ("t13", "_bottle_polar", "lab = cv2.GaussianBlur(cv2.cvtColor"), ("t30", "_bottle_polar", "c = _refine_center"),
                      ("t31", "_bottle_polar", "pol = cv2.warpPolar"), ("t35", "_bottle_polar", "med = np.median(pol, axis=0"),
                      ("t3", "_band_map", "COLOR_RGB2LAB"), ("t10", "_band_map", "t = cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur"),
                      ("t21", "_band_map", "m = cv2.erode(filled"),
                      ("t3", "dark_ink_mask", "lab = cv2.GaussianBlur(cv2.cvtColor"),
                      ("t13", "dark_ink_mask", "lab = cv2.GaussianBlur(cv2.cvtColor"),
                      ("t21", "dark_ink_mask", "inner = cv2.erode(filled"), ("t30", "dark_ink_mask", "c = _refine_center("),
                      ("t32", "dark_ink_mask", "dl = np.min([_rot(L, c, ang) - L"),
                      ("t33", "dark_ink_mask", "union |= _rot(filled, c, ang) > 0")):
    if fn == "_bottle_polar" and "_bottle_polar_lab" in RANGE and not any(
            snip in LINES[k - 1] for k in range(RANGE[fn][0], RANGE[fn][1] + 1)):
        continue                     # DINO-VIII v3: the line moved into _bottle_polar_lab (referenced in section 8)
    items[tid]["where"].append(at(fn, snip))

# ---------------------------------------------------------------- 4. new: roundness and fill of each dark spot
hz = SM["hole"]
img = rd(hz["file"])
spots = ns["hole_spots"](img, ns["HOLE_SPOT_DELTA"])
rbox, circ, fill = ns["HOLE_SUPPRESS_SPOT"]
hole_boxes = [d for d in hz["cands"] if d["label"] == "hazelnut_hole" and d["score"] >= ns["HOLE_SUPPRESS_SCORE"]]
o = img.copy()
for cx, cy, r, c, fl in spots:
    good = any(ns["_has_hole_spot"]([(cx, cy, r, c, fl)], d["box"], rbox, circ, fill) for d in hole_boxes)
    cv2.circle(o, (int(cx), int(cy)), max(2, int(r)), GT_C if good else OLD_C, max(2, img.shape[0] // 200))
o = draw(o, [(d["box"], KEEP_C) for d in hole_boxes])
small = cv2.resize(img, (384, 384), interpolation=cv2.INTER_AREA)
L = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
shell = cv2.resize(ns["shell_mask"](img), (384, 384), interpolation=cv2.INTER_NEAREST) > 0
inner = cv2.erode(shell.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
dark = (L < np.median(L[inner]) - ns["HOLE_SPOT_DELTA"]) & inner
best = max(spots, key=lambda s: s[2], default=None)
new_shape = {
    "id": "t43", "cat": "shape", "title": "วัดรูปทรงก้อน: ความกลมและความเต็มวงกลม",
    "code": "a = cv2.contourArea(cnt) · per = cv2.arcLength(cnt, True)\n(x, y), r = cv2.minEnclosingCircle(cnt)\n"
            "ความกลม = 4πa / per² · ความเต็ม = a / πr²",
    "where": [at("hole_spots", "cv2.findContours"), at("hole_spots", "a = cv2.contourArea"),
              at("hole_spots", "per = cv2.arcLength"), at("hole_spots", "cv2.minEnclosingCircle"),
              at("_has_hole_spot", "r / side >= rbox_min")],
    "what": ("ทุกก้อนในภาพขาวดำ: พื้นที่, ความยาวเส้นรอบรูป, วงกลมเล็กสุดที่ล้อมก้อน "
             "ความกลม = 1 เมื่อเป็นวงกลมพอดี (เส้นหยักหรือยาวได้ค่าต่ำ) · ความเต็ม = ก้อนเต็มวงกลมที่ล้อมมันแค่ไหน"),
    "use": ("DINO-VII: รูเจาะต้องมีจุดมืดที่กลมและเต็มวงกลม (รอยแตกเป็นเส้นยาว ความเต็มต่ำ) "
            "ใช้กรองกรอบรูเจาะ และตัดรอยแตกเมื่อเจอรูเจาะชัด · ทั้งสามค่าไม่เปลี่ยนเมื่อหมุน กลับด้าน หรือย่อขยายภาพ"),
    "imgs": [I(dark, f"จุดมืด (L < ค่ากลางเปลือก − {ns['HOLE_SPOT_DELTA']}) · {len(spots)} ก้อน"),
             I(o, "เขียว = จุดที่ผ่าน (r/กรอบ ≥ 0.20, กลม ≥ 0.38, เต็ม ≥ 0.40) · แดง = ไม่ผ่าน · ส้ม = กรอบรูเจาะ ≥ 0.17")],
    "facts": [f"{hz['file']}: จุดใหญ่สุด r = {best[2]:.0f} px · ความกลม {best[3]:.2f} · ความเต็ม {best[4]:.2f}" if best else "",
              "รูเจาะจริง 12/12 มีจุดแบบนี้ · ภาพรอยแตก 0/18 มี (นับจาก dino_vi/experiments/hole_feats.txt)"],
    "table": None}

# ---------------------------------------------------------------- 5. new: pick the OWLv2 box nearest a reference
ck = SM["crack"]
cimg = rd(ck["file"])
cands = [dict(d, box=list(d["box"])) for d in ck["cands"]]
out = ns["my_filter"](cimg, [dict(d, box=list(d["box"])) for d in cands])
kept = next(d for d in sorted(cands, key=lambda d: -d["score"]) if d["label"] == "hazelnut_crack")
ref = ns["wbf_refine"](kept, cands)
ref = list(ref["box"] if isinstance(ref, dict) else ref)      # DINO-VIII v3 returns the box list itself
pick = out[0]["box"]
gt = ck["answers"][0]["box"]
fp = SM["flip"]
fimg = rd(fp["file"])
_, region = ns["is_flipped"](fimg)
fpick = ns["pick_owl"](fp["cands"], region, "metal_nut_flip")["box"]
new_pick = {
    "id": "t44", "cat": "measure", "title": "เลือกกรอบ OWLv2 ที่ตรงกับกรอบอ้างอิงที่สุด",
    "code": "best = max(detections, key=lambda d: iou(d['box'], ref))\nreturn dict(best, label=label)   # พิกัดเดิมของ OWLv2",
    "where": [at("pick_owl", "best = max("), at("_rule_finish", 'best = max(cands, key=lambda g: iou(g["box"], ref)'),
              at("_rule_finish", 'return dict(best, label=d["label"])')],
    "what": ("กรอบอ้างอิงมาจาก OpenCV (ตัวน็อต, ตัวพิมพ์) หรือจาก WBF / การขยาย แล้วไล่ทุกกรอบที่ OWLv2 เสนอในภาพนั้น "
             "เลือกกรอบที่ IoU กับกรอบอ้างอิงสูงสุด เปลี่ยนแค่ป้าย ไม่แก้พิกัด"),
    "use": ("DINO-VII: กติกาของทีม ทุกกรอบที่ส่งคืนต้องเป็นกรอบของ OWLv2 · น็อตคว่ำและตัวพิมพ์ยังได้ 1.00 "
            "· รอยแตกและสิ่งปนเปื้อนได้คะแนนที่ WBF/การขยายเคยให้กลับมาเกือบหมด (ชุดฝึก 0.848 → 0.866)"),
    "imgs": [I(draw(cimg, [(kept["box"], OLD_C), (ref, EVID_C), (pick, KEEP_C), (gt, GT_C)]),
               f"{ck['file']}: แดง = อันดับ 1 IoU {iou(kept['box'], gt):.2f} · ม่วง = WBF (อ้างอิง) · "
               f"ส้ม = กรอบ OWLv2 ที่เลือก IoU {iou(pick, gt):.2f} · เขียว = เฉลย"),
             I(draw(fimg, [(region, EVID_C), (fpick, KEEP_C)]),
               f"{fp['file']}: ม่วง = ตัวน็อตจาก OpenCV · ส้ม = กรอบ OWLv2 ที่เลือก (IoU {iou(region, fpick):.2f})")],
    "facts": ["ตรวจทุกภาพด้วย round1/tools/evaluate.py: กรอบที่ไม่ใช่กรอบของ OWLv2 = 0 (DINO-VI = 85 กรอบ)"],
    "table": None}

def heat(x, hi):
    u = (np.clip(np.nan_to_num(np.asarray(x, np.float32)) / hi, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(u, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- 6. new (v2): band line by PCA, refined on the whole band
ln = SM["line"]
limg = rd(ln["file"])
lout = ns["my_filter"](limg, [dict(d, box=list(d["box"])) for d in ln["cands"]])
anchor, second = sorted([d for d in lout if d["label"] == "metal_nut_scratch"], key=lambda d: -d["score"])[:2]
s, m, E = ns["_band_map"](limg, 512)
bt = ns["LINE_BAND_T"]
pca = ns["band_line"](E, m, anchor["box"], s, bt, ns["LINE_MIN_PX"])
ref = ns["band_refine"](E, m, pca, bt, ns["LINE_REFINE"])
small = ns["_shrink"](limg, 512)


def seg(o, mu, n, off, col, t):
    dv = np.array([-n[1], n[0]])
    p = mu + off * n
    a, b = p - 800 * dv, p + 800 * dv
    cv2.line(o, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), col, t)


o = small.copy()
o = draw(o, [([v * s for v in anchor["box"]], KEEP_C), ([v * s for v in second["box"]], GT_C)])
seg(o, pca[0], pca[1], 0, OLD_C, 2)
for off in (-ref[2] / 2, ref[2] / 2):
    seg(o, ref[0], ref[1], off, EVID_C, 2)
turn = abs(np.degrees(np.arctan2(pca[1][1], pca[1][0]) - np.arctan2(ref[1][1], ref[1][0])))
turn = min(turn % 180, 180 - turn % 180)
sup = ns["line_support"](E, m, ref, second["box"], s, bt)
new_line = {
    "id": "t45", "cat": "geom", "title": "แนวแถบด้วย PCA แล้วปรับด้วยแถบทั้งเส้น",
    "code": "p = พิกัดพิกเซลแถบในกรอบ · μ = p.mean(0)\nλ, v = np.linalg.eigh(np.cov((p - μ).T))   # n = v[:, 0] ตั้งฉากแถบ\n"
            "w = √(12 λ_min) · แล้วหมุน ±20° / เลื่อน ±w หาแนวที่แถบทั้งตัวน็อตเป็นแถบมากสุด",
    "where": [at("band_line", "lam, vec = np.linalg.eigh"), at("band_refine", "for dt in np.deg2rad(np.arange(-span"),
              at("line_support", "on = np.abs((xs - mu[0]) * n[0]"), at("_rule_scratch_line", "line = band_refine(E, m, line")],
    "what": ("PCA ของพิกัดพิกเซลแถบ: แกนที่ความแปรปรวนมากสุดคือทิศของแถบ แกนที่น้อยสุดคือความกว้าง "
             "(แถบกว้าง w สม่ำเสมอมีความแปรปรวนขวาง w²/12) · ชิ้นสั้นในกรอบเดียวให้มุมคลาดได้ จึงหมุนและเลื่อนหาแนว "
             "ที่แถบกว้าง w ตลอดตัวน็อตเป็นพิกเซลแถบมากที่สุด"),
    "use": ("v2: กรอบรอยขีดที่มั่นใจ 1 กรอบลากแนวแถบ แล้วรับกรอบ OWLv2 อีกกรอบที่อยู่บนแนวนั้น (แถบในแนว ≥ 18%) "
            "· เฉลยแบ่งแถบเดียวเป็นหลายกรอบเมื่อรูกลางตัดแถบ · ทิศและความกว้างไม่ขึ้นกับการหมุนภาพ"),
    "imgs": [I(heat(E * (E > 0), 4.0), f"แผนที่ความเรียบ (สว่าง = เรียบกว่าผิวปกติ · แถบ = เกิน {bt:g})"),
             I(o, f"{ln['file']}: ส้ม = กรอบที่มั่นใจ · แดง = แนว PCA · ม่วง = แถบหลังปรับ (กว้าง {ref[2]:.0f} px) "
                  f"· เขียว = กรอบที่สองที่รับ")],
    "facts": [f"ปรับแล้วมุมเปลี่ยน {turn:.1f}° · กรอบที่สองมีแถบในแนว {sup:.2f} (ขั้นต่ำ {ns['LINE_SUP']:g}) "
              f"คะแนน {second['score']:.3f} (ขั้นต่ำ {ns['THRESHOLD']['metal_nut_scratch'] * ns['LINE_MULT']:.3f})",
              "ทดสอบก่อนเขียนโค้ด: กรอบรอยขีดที่ถูก 14/24 อยู่บนแนว กรอบผิด 109/1273"],
    "table": None}

# ---------------------------------------------------------------- 7. new (v3): angular profile of the polar deviation and its z
pl = SM["polar"]
pimg = rd(pl["file"])
pbox = ns["my_filter"](pimg, [dict(d, box=list(d["box"])) for d in pl["cands"]])[0]["box"]
s, c, R, d = ns["_bottle_polar"](pimg, 384)
z = ns["polar_z"](d, pbox, s, c, R)
x1, y1, x2, y2 = [v * s for v in pbox]
gx, gy = np.meshgrid(np.linspace(x1, x2, 15), np.linspace(y1, y2, 15))
angs = np.unique(((np.degrees(np.arctan2(gy - c[1], gx - c[0])) % 360) * 2).astype(int) % 720)
rad = np.hypot(gx - c[0], gy - c[1])
r1, r2 = max(0, int(rad.min())), min(int(R) - 1, int(np.ceil(rad.max())))
P = d[:, r1:r2 + 1].mean(1)
pm = heat(d.T, float(np.percentile(d, 99.5)))
pm[:, angs] = (0.55 * pm[:, angs] + 0.45 * np.array(KEEP_C)).astype(np.uint8)
pm[[r1, r2], :] = GT_C
plot = np.full((180, 720, 3), 250, np.uint8)
y = 170 - (P - P.min()) / max(P.max() - P.min(), 1e-6) * 160
plot[:, angs] = (235, 205, 160)
cv2.polylines(plot, [np.stack([np.arange(720), y], 1).astype(np.int32)], False, (40, 40, 60), 1)
ym = int(170 - (np.median(P) - P.min()) / max(P.max() - P.min(), 1e-6) * 160)
cv2.line(plot, (0, ym), (719, ym), GT_C, 1)
new_polar = {
    "id": "t46", "cat": "self", "title": "โปรไฟล์ตามมุม P(θ) และความโดดของยอด z",
    "code": "P = d[:, r1:r2 + 1].mean(1)     # เฉลี่ยตามรัศมีในช่วงของกรอบ → 720 ค่า\n"
            "z = (P[มุมของกรอบ].max() − median(P)) / MAD(P)",
    "where": [at("polar_z", "P = d[:, r1:r2 + 1].mean(1)"), at("polar_z", "return float((P[a].max() - med) / mad)"),
              at("_rule_polar_fallback", "z = polar_z(pol")],
    "what": ("ขวดที่คลี่เป็นพิกัดเชิงขั้วแล้ว (การแปลงคลี่เป็นพิกัดเชิงขั้ว) แต่ละวงรัศมีควรเหมือนกันทุกมุม · เฉลี่ยความเบี่ยงเบนตามรัศมี "
             "ในช่วงที่กรอบคลุม ได้เส้นโปรไฟล์ 720 มุม · z = ยอดในช่วงมุมของกรอบโดดกว่าค่ากลางกี่ MAD"),
    "use": ("v3: ใช้เฉพาะขวดที่กฎอื่นไม่เหลือกรอบ · กรอบ broken_small คะแนน ≥ 0.055 ที่ z ≥ 20 ถูกเก็บ "
            "· หมุนภาพ = เลื่อน θ, กลับด้าน = กลับ θ ค่า z ไม่เปลี่ยน"),
    "imgs": [I(pm, f"ความเบี่ยงเบน d: แนวนอน = 720 มุม · แนวตั้ง = รัศมี · ส้ม = มุมของกรอบ · เขียว = ช่วงรัศมี {r1}–{r2}"),
             I(plot, f"P(θ) ในช่วงรัศมีนั้น · เขียว = ค่ากลาง · ส้ม = มุมของกรอบ · z = {z:.1f}"),
             I(draw(pimg, [(pbox, KEEP_C)] + [(b["box"], GT_C) for b in pl["answers"]]),
               f"{pl['file']}: ส้ม = กรอบ OWLv2 ที่เก็บ · เขียว = เฉลย")],
    "facts": [f"z ของกรอบนี้ {z:.1f} (ขั้นต่ำ {ns['POLAR_TIER']['bottle_broken_small'][1]:g})",
              "ทดสอบก่อนเขียนโค้ด: z ของกรอบที่ถูก มัธยฐาน 24.6 · กรอบผิดบนขวดปกติ 5.8"],
    "table": None}


def put_after(after, item):
    T["items"].insert(next(k for k, it in enumerate(T["items"]) if it["id"] == after) + 1, item)


put_after("t25", new_shape)
put_after("t40", new_pick)
put_after("t31", new_line)
put_after("t35", new_polar)

# ---------------------------------------------------------------- 8. new (v4): dark-ink stain = darker than every 90-degree turn and redder
ik = SM["ink"]
iset = ik.get("set", "siitec_round1_train")
iimg = rd(ik["file"], iset)
im = ns["_shrink"](iimg, 512)
k = im.shape[1] / iimg.shape[1]
filled, _ = ns["_fill_largest"](ns["_otsu"](cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), 9))
inner = cv2.erode(filled, np.ones((5, 5), np.uint8)) > 0
lab = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 2)
cc = ns["_refine_center"](lab[..., 0], ns["_centroid"](filled), inner, 90, (2, 1, 0.5))
dl = np.min([ns["_rot"](lab[..., 0], cc, a) - lab[..., 0] for a in (90, 180, 270)], axis=0)
ink = ns["dark_ink_mask"](iimg, ns["DARK_INK_DL"], ns["DARK_INK_DA"]) > 0
iout = ns["my_filter"](iimg, [dict(d, box=list(d["box"])) for d in ik["cands"]])
ov = im.copy()
ov[ink] = (0.4 * ov[ink] + 0.6 * np.array((60, 200, 255))).astype(np.uint8)
ov = draw(ov, [([v * k for v in d["box"]], KEEP_C) for d in iout] + [([v * k for v in b["box"]], GT_C) for b in ik["answers"]])
ns2 = {"np": np, "cv2": cv2}
exec(compile(SRC, "script.py", "exec"), ns2)
ns2["DARK_INK_FRAC"] = None
off = [(o["label"].split("_", 2)[-1], round(o["score"], 3)) for o in ns2["my_filter"](iimg, [dict(d, box=list(d["box"])) for d in ik["cands"]])]
on = [(o["label"].split("_", 2)[-1], round(o["score"], 3)) for o in iout]
where_set = "ชุดหมุน/กลับด้าน" if iset.endswith("rot") else "ชุดฝึก"
new_ink = {
    "id": "t47", "cat": "self", "title": "คราบหมึกเข้ม: มืดกว่าตัวเองทุกมุม 90° และแดงกว่าปกติ",
    "code": "dl = np.min([rot(L, c, a) - L for a in (90, 180, 270)], axis=0)\n"
            "ink = (dl > 50) & (a* − median(a*) > 8) & union",
    "where": [at("dark_ink_mask", "dl = np.min([_rot(L, c, ang) - L"), at("dark_ink_mask", "return ((dl > dl_min)"),
              at("_rule_need", 'or (ev["dark_ink"] is not None and box_mean(ev["dark_ink"], d["box"]'),
              at("_rule_bent_evidence", 'and (ev["dark_ink"] is None or box_mean(ev["dark_ink"], _expand_box(b, pad, w, h)')],
    "what": ("น็อตสมมาตร 90° ตรงไหนที่มืดกว่าตำแหน่งเดียวกันของขาอื่นทุกขา (ค่าน้อยสุดของสามมุมยังมืดกว่า) และ a* สูงกว่าค่ากลาง "
             "คือคราบที่ไม่ได้มาจากรูปทรงหรือแสง · คราบดำ/แดงเข้มมี S ต่ำ การหาพิกเซลสีด้วย HSV จึงมองไม่เห็น"),
    "use": ("v4: กรอบสีเปื้อนที่มีคราบหมึก ≥ 7% ได้เกณฑ์ × 0.5 แบบเดียวกับกรอบที่มีสี · ก้อนรูปทรงที่ติดคราบหมึกไม่นับเป็นหลักฐานขางอ "
            "(Otsu ตัดคราบมืดออกจนน็อตดูแหว่ง) · เทียบกับตัวเองจึงไม่ขึ้นกับการหมุนภาพ"),
    "imgs": [I(heat(np.clip(dl, 0, None) * inner, 100.0), "dl: มืดกว่าขาอื่นทุกขากี่หน่วย L (สว่าง = มาก)"),
             I(ov, f"{ik['file']} ({where_set}): ฟ้า = คราบหมึก · ส้ม = กรอบที่เก็บ · เขียว = เฉลย")],
    "facts": [f"ภาพนี้ ปิดกฎ: {off or 'ไม่มีกรอบ'} · เปิดกฎ: {on or 'ไม่มีกรอบ'}",
              "ชุดหมุน 0.8630 → 0.8710 · GPU float16 0.8717 / 0.8388 → 0.8778 / 0.8469 · CV 0.8010 → 0.8048 · ชุดฝึกเท่าเดิม 0.8853"],
    "table": None}
put_after("t33", new_ink)

# ---------------------------------------------------------------- DINO-VII v5 functions that reuse an existing transform
for tid, fn, snip in (("t3", "nut_stain_bbox", "lab = cv2.GaussianBlur(cv2.cvtColor"),
                      ("t30", "nut_stain_bbox", "c = _refine_center("), ("t32", "nut_stain_bbox", "d_ab = np.min([np.hypot("),
                      ("t19", "nut_stain_bbox", "closed = cv2.morphologyEx("),
                      ("t26", "nut_stain_bbox", "n, _, st, _ = cv2.connectedComponentsWithStats(closed)"),
                      ("t13", "_bottle_polar_lab", "lab = cv2.GaussianBlur(cv2.cvtColor"),
                      ("t30", "_bottle_polar_lab", "c = _refine_center"), ("t31", "_bottle_polar_lab", "pol = cv2.warpPolar")):
    items[tid]["where"].append(at(fn, snip))

# ---------------------------------------------------------------- 9. new (v5): longest gap in the amber glass ring
sh = SM["shatter"]
sset = sh.get("set", "siitec_round1_train")
simg = rd(sh["file"], sset)
gap_deg, gap_mask, s_, c_ = ns["bottle_amber_gap"](simg, tuple(ns["AMBER_R_BAND"]), ns["AMBER_THR"], ns["AMBER_L_MIN"])
_, _, R_, pol_ = ns["_bottle_polar_lab"](simg, 384)
r1 = max(0, int(round(ns["AMBER_R_BAND"][0] * 2 * R_)))
r2 = min(int(R_), int(round(ns["AMBER_R_BAND"][1] * 2 * R_)))
band = pol_[:, r1:r2, :]
amber = np.where(band[..., 0] > ns["AMBER_L_MIN"], (band[..., 1] - 128.0) + (band[..., 2] - 128.0), -1e9).max(axis=1)
unwrapped = cv2.cvtColor(np.clip(pol_, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).transpose(1, 0, 2).copy()
unwrapped[[r1, r2 - 1], :] = GT_C
unwrapped[:, gap_mask] = (0.5 * unwrapped[:, gap_mask] + 0.5 * np.array(OLD_C)).astype(np.uint8)
plot = np.full((160, 720, 3), 250, np.uint8)
plot[:, gap_mask] = (250, 215, 215)
av = np.clip(amber, -10, 60)
yy = (150 - (av + 10) / 70 * 140).astype(int)
cv2.polylines(plot, [np.stack([np.arange(720), yy], 1).astype(np.int32)], False, (40, 40, 60), 1)
yt = int(150 - (ns["AMBER_THR"] + 10) / 70 * 140)
cv2.line(plot, (0, yt), (719, yt), GT_C, 1)
sns = {"np": np, "cv2": cv2}
exec(compile(SRC, "script.py", "exec"), sns)
sns["SHATTER_AMBER_DEG"] = None
off_out = sns["my_filter"](simg, [dict(d, box=list(d["box"])) for d in sh["cands"]])
on_out = ns["my_filter"](simg, [dict(d, box=list(d["box"])) for d in sh["cands"]])
on_boxes = {tuple(d["box"]) for d in on_out}
dropped = [d for d in off_out if tuple(d["box"]) not in on_boxes]
bimg = draw(simg, [(d["box"], KEEP_C) for d in on_out] + [(d["box"], OLD_C) for d in dropped] + [(b["box"], GT_C) for b in sh["answers"]])
short = lambda ds: [(d["label"].split("_", 1)[1], round(d["score"], 3)) for d in ds] or "ไม่มีกรอบ"
sw = "ชุดหมุน/กลับด้าน" if sset.endswith("rot") else "ชุดฝึก"
new_amber = {
    "id": "t48", "cat": "geom", "title": "ช่วงมุมที่วงแก้วสีส้มขาดยาวที่สุด",
    "code": "amber[θ] = max ในแถบรัศมี 0.30–0.36 ของ (a* − 128) + (b* − 128)   (เฉพาะ L > 37.5)\n"
            "missing = amber < 15 → ช่วงต่อเนื่องที่ยาวที่สุดแบบวนรอบ (720 มุม × 0.5°)",
    "where": [at("bottle_amber_gap", "missing = amber < amber_thr"), at("bottle_amber_gap", "best = int(np.argmax(ends - starts))"),
              at("_rule_plausible", "and ev[\"amber\"][0] < BL_AMBER_MIN_DEG):"),
              at("_rule_amber_prune", "arc = _pad_circular_mask(gap_mask, AMBER_PAD_DEG)")],
    "what": ("ขวดที่คลี่เป็นพิกัดเชิงขั้ว (มุม × รัศมี) แต่ละมุมดูว่าในแถบรัศมีของวงแก้วสีส้มรอบนอกยังมีพิกเซลสีอุ่นไหม "
             "แล้วหาช่วงมุมที่ไม่มีต่อเนื่องยาวที่สุด (เริ่มนับจากมุมที่ยังมีแก้ว ช่วงที่ขาดจึงไม่ถูกตัดที่ 0°)"),
    "use": ("v5: broken_large คะแนนต่ำบนวงที่ขาดไม่ถึง 37.5° ถูกตัด (คอขวดยังดี) · เมื่อเก็บ broken_large และวงขาด ≥ 77.5° "
            "กรอบบิ่น/ปนเปื้อนในช่วงที่ขาด ±15° เป็นเศษของรอยแตกเดียวกัน ถูกตัด · นับเป็นองศา ไม่ขึ้นกับการหมุนภาพ"),
    "imgs": [I(unwrapped, f"คลี่แล้ว: แนวนอน = 720 มุม · แนวตั้ง = รัศมี · เขียว = แถบวงแก้ว · แดง = มุมที่ขาด ({gap_deg:.0f}°)"),
             I(plot, f"amber[θ] ตามมุม · เขียว = เกณฑ์ {ns['AMBER_THR']:g} · ชมพู = ช่วงที่ขาด"),
             I(bimg, f"{sh['file']} ({sw}): ส้ม = กรอบที่เก็บ · แดง = กรอบที่กฎนี้ตัด · เขียว = เฉลย")],
    "facts": [f"ภาพนี้ วงขาด {gap_deg:.1f}° · ปิดกฎ: {short(off_out)} · เปิดกฎ: {short(on_out)}",
              "v5 ทั้งสองกฎ (วงแก้ว + กู้สีเปื้อน): ชุดฝึก 0.8853 → 0.8939 · ชุดหมุน 0.8710 → 0.8823 · CV 0.8048 → 0.8264"],
    "table": None}
put_after("t31", new_amber)

# ---------------------------------------------------------------- DINO-VII v6: refs + bright line across the bottle shoulder
for tid, snip in (("t35", "med = np.median(L_band, axis=0"), ("t31", "cart = cv2.warpPolar(pol_mask")):
    items[tid]["where"].append(at("bottle_shoulder_bridge", snip))
so_ = SM["shoulder"]
oset = so_.get("set", "siitec_round1_train")
oimg = rd(so_["file"], oset)
s6, c6, R6, pol6 = ns["_bottle_polar_lab"](oimg, 384)
rb = tuple(ns["SHLDR_R_BAND"])
q1, q2 = max(0, int(round(rb[0] * 2 * R6))), min(int(R6), int(round(rb[1] * 2 * R6)))
Lb = pol6[:, q1:q2, 0]
bright6 = Lb > (np.median(Lb, axis=0, keepdims=True) + ns["SHLDR_DL"])
line6 = ns["bottle_shoulder_bridge"](oimg, rb, ns["SHLDR_DL"], ns["SHLDR_MAX_DEG"]) > 0
uw = cv2.cvtColor(np.clip(pol6, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).transpose(1, 0, 2).copy()
uw[[q1, q2 - 1], :] = GT_C
bt_ = np.zeros_like(uw[:, :, 0], bool)
bt_[q1:q2, :] = bright6.T
uw[bt_] = OLD_C
sm6 = ns["_shrink"](oimg, 384)
ov6 = sm6.copy()
ov6[line6] = (60, 200, 255)
k6 = sm6.shape[1] / oimg.shape[1]
ns6 = {"np": np, "cv2": cv2}
exec(compile(SRC, "script.py", "exec"), ns6)
ns6["CONTAM_SHLDR_LO"] = None
off6 = ns6["my_filter"](oimg, [dict(d, box=list(d["box"])) for d in so_["cands"]])
on6 = ns["my_filter"](oimg, [dict(d, box=list(d["box"])) for d in so_["cands"]])
ov6 = draw(ov6, [([v * k6 for v in d["box"]], OLD_C) for d in off6 if d not in on6] + [([v * k6 for v in d["box"]], KEEP_C) for d in on6]
           + [([v * k6 for v in b["box"]], GT_C) for b in so_["answers"]])
ow = "ชุดหมุน/กลับด้าน" if oset.endswith("rot") else "ชุดฝึก"
new_shoulder = {
    "id": "t49", "cat": "geom", "title": "เส้นสว่างแคบในแถบไหล่ขวด (พิกัดเชิงขั้ว)",
    "code": "bright = L[แถบรัศมี 0.36–0.45] > ค่ากลางของวง + 57.5\n"
            "เก็บช่วงมุมที่แคบ ≤ 27.5° และพาดข้ามแถบ ≥ ครึ่ง → warpPolar(..., WARP_INVERSE_MAP) กลับเป็นภาพ",
    "where": [at("bottle_shoulder_bridge", "bright = L_band > (med + dl_thr)"),
              at("bottle_shoulder_bridge", "if (en - st) <= max_bins and b_roll[st:en].any(axis=0).mean() >= 0.5:"),
              at("bottle_shoulder_bridge", "cart = cv2.warpPolar(pol_mask"),
              at("_rule_has_shoulder_bridge", "_box_region(ev[\"shoulder\"], d[\"box\"], w, h).sum()")],
    "what": ("ในพิกัดเชิงขั้ว แต่ละวงรัศมีเทียบกับค่ากลางของวงตัวเอง พิกเซลที่สว่างกว่ามากคือแสงสะท้อนหรือวัตถุ · "
             "วัตถุที่พาดข้ามไหล่ขวดเป็นช่วงมุมแคบที่ยาวตลอดแถบรัศมี ส่วนแสงสะท้อนปกติกว้างหรือสั้น · "
             "เลือกได้ในพิกัดเชิงขั้วแล้วม้วนกลับด้วย warpPolar ย้อนกลับ"),
    "use": ("v6: กรอบสิ่งปนเปื้อนที่มีเส้นนี้ ≥ 21 px และผิดปกติ ≥ 10 ผ่านเกณฑ์ที่ 0.0215 และตัดกรอบบิ่นคะแนนต่ำที่ทับกัน "
            "· นับตามมุม ไม่ขึ้นกับการหมุนภาพ"),
    "imgs": [I(uw, "คลี่แล้ว: แนวนอน = 720 มุม · เขียว = แถบไหล่ขวด · แดง = สว่างกว่าวงของตัวเอง"),
             I(ov6, f"{so_['file']} ({ow}): ฟ้า = เส้นที่เก็บ · ส้ม = กรอบที่เก็บ · แดง = กรอบที่กฎนี้ตัด · เขียว = เฉลย")],
    "facts": [f"ภาพนี้ ปิดกฎ: {[(d['label'].split('_', 1)[1], round(d['score'], 3)) for d in off6] or 'ไม่มีกรอบ'} · "
              f"เปิดกฎ: {[(d['label'].split('_', 1)[1], round(d['score'], 3)) for d in on6] or 'ไม่มีกรอบ'}",
              "v6: ชุดหมุน 0.8823 → 0.8910 · float16 ชุดหมุน 0.8577 → 0.8662 · CV 0.8264 → 0.8313 · ชุดฝึกเท่าเดิม 0.8939"],
    "table": None}
put_after("t48", new_shoulder)

# ---------------------------------------------------------------- DINO-VIII (only when the script has its functions)
if "nut_exterior_map" in RANGE:
    for tid, fn, snip in (("t14", "nut_exterior_map", "filled_u8, _ = _fill_largest(_otsu(gray, 5))"),
                          ("t15", "nut_exterior_map", "bg_med = float(np.median(border))"),
                          ("t22", "nut_exterior_map", "ext_mask = cv2.dilate(filled_u8, kernel) == 0"),
                          ("t30", "nut_exterior_map", "c = _refine_center("),
                          ("t29", "_rule_bent_exterior_fallback", "rot_bright = [_rot(bright_f, center_c, a, cv2.BORDER_CONSTANT)"),
                          ("t35", "bottle_bore_inversion", "inv_dL = float(np.median(L_bore) - np.median(lip[..., 0]))")):
        items[tid]["where"].append(at(fn, snip))
    nt = SM["notch"]
    nset = nt.get("set", "siitec_round1_train")
    nimg = rd(nt["file"], nset)
    s8, c8, gab, filled8, ext8 = ns["nut_exterior_map"](nimg, ns["EXT_K_MARGIN"])
    br = ((gab > ns["EXT_DELTA"]) & ext8).astype(np.float32)
    rot_any = np.zeros(br.shape, bool)
    for a_ in (90, 180, 270):
        rot_any |= ns["_rot"](br, c8, a_, cv2.BORDER_CONSTANT) > 0.5
    sm8 = ns["_shrink"](nimg, 512)
    ov8 = sm8.copy()
    ov8[filled8] = (0.55 * ov8[filled8]).astype(np.uint8)
    ov8[rot_any & ~(br > 0)] = (150, 90, 220)
    ov8[br > 0] = (60, 200, 255)
    ns8 = {"np": np, "cv2": cv2}
    exec(compile(SRC, "script.py", "exec"), ns8)
    ns8["EXT_DELTA"] = None
    off8 = ns8["my_filter"](nimg, [dict(d, box=list(d["box"])) for d in nt["cands"]])
    on8 = ns["my_filter"](nimg, [dict(d, box=list(d["box"])) for d in nt["cands"]])
    ov8 = draw(ov8, [([v * s8 for v in d["box"]], KEEP_C) for d in on8] + [([v * s8 for v in b["box"]], GT_C) for b in nt["answers"]])
    nw = "ชุดหมุน/กลับด้าน" if nset.endswith("rot") else "ชุดฝึก"
    lab8 = lambda ds: [(d["label"].split("_", 2)[-1], round(d["score"], 3)) for d in ds] or "ไม่มีกรอบ"
    new_notch = {
        "id": "t50", "cat": "self", "title": "ส่วนสว่างในร่องขาที่ไม่มีเมื่อหมุน 90°",
        "code": "bright = (สว่างกว่าพื้นหลังขอบภาพ > 40) & นอกตัวน็อต (ขยายเงา Otsu 15 px)\n"
                "ขางอ: ในกรอบ bright ≥ 50 px, p95 ≥ 45 และหมุน 90/180/270° แล้วอย่างน้อยสองมุมแทบไม่มี bright ตรงนั้น",
        "where": [at("nut_exterior_map", "ext_mask = cv2.dilate(filled_u8, kernel) == 0"),
                  at("_rule_bent_exterior_fallback", "bright_f = ((gray_above_bg > EXT_DELTA) & ext_mask)"),
                  at("ok", "return sum(int(_box_region(rb, d[\"box\"], w, h)[e_sub].sum()) < EXT_SYM_RATIO * ext_px")],
        "what": ("ขาที่งอออกนอกระนาบตกอยู่ในร่องระหว่างขา Otsu นับเป็นเงาจึงตัดออกจากตัวน็อต · แต่ยังสว่างกว่าพื้นหลังสีดำ "
                 "· ร่องปกติเหมือนกันทุกขา ส่วนสว่างที่ไม่มีในมุมหมุนอื่นจึงเป็นขาที่งอ"),
        "use": ("DINO-VIII: ใช้เฉพาะน็อตที่กฎอื่นไม่เหลือกรอบ · เก็บกรอบขางอของ OWLv2 ที่ผ่านหนึ่งกรอบ และกรอบที่สองที่ไม่ทับกัน "
                "· เทียบกับตัวเองที่หมุน จึงไม่ขึ้นกับการหมุนภาพ"),
        "imgs": [I(ov8, f"{nt['file']} ({nw}): ฟ้า = ส่วนสว่างนอกตัวน็อต · ม่วง = ส่วนสว่างของมุมหมุนอื่น · "
                        "ส้ม = กรอบที่เก็บ · เขียว = เฉลย")],
        "facts": [f"ภาพนี้ ปิดกฎ: {lab8(off8)} · เปิดกฎ: {lab8(on8)}",
                  "DINO-VIII ทั้งสามกฎ: ชุดฝึก 0.8939 → 0.9147 · ชุดหมุน 0.8910 → 0.9166 · CV 0.8313 → 0.8559 · ไม่มีกรอบถูกตัด"],
        "table": None}
    put_after("t33", new_notch)

# ---------------------------------------------------------------- DINO-VIII v2/v3 (only when the script has them)
if "_hole_bh_map" in RANGE:
    for tid, fn, snip in (("t22", "_hole_bh_map", "low_br = cv2.dilate(low.astype(np.uint8), disk7)"),
                          ("t3", "bottle_bore_grad", "L = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)"),
                          ("t35", "bottle_wide_crescent", "L_base = np.percentile(L_band, 35, axis=0"),
                          ("t35", "bottle_lip_fracture", "edge_z = (g - med_g) / mad_g")):
        items[tid]["where"].append(at(fn, snip))
    hs = SM["hole"]                                   # the hairline rule shares this picture
    hset = hs.get("set", "siitec_round1_train")
    himg = rd(hs["file"], hset)
    bh_data = ns["_hole_bh_map"](himg, ns["HOLE_BH_K"], ns["HOLE_BH_HIGH"], ns["HOLE_BH_LOW"],
                                 ns["CAP_PARAMS"] if ns["CAP_CLASSES"] else None)
    L8 = cv2.cvtColor(himg, cv2.COLOR_RGB2LAB)[..., 0]
    k_ = max(3, int(ns["HOLE_BH_K"]) | 1)
    bh = cv2.morphologyEx(L8, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_, k_)))
    ovh = himg.copy()
    if bh_data is not None:
        _, _, low_h, cc_h, valid_h = bh_data
        keep_h = valid_h[cc_h] & low_h
        ovh[low_h & ~keep_h] = (150, 90, 220)
        ovh[keep_h] = (60, 200, 255)
    ext = ns["hole_crack_ext_bbox"](himg, ns["HOLE_SPOT_DELTA"], ns["HOLE_BH_K"], ns["HOLE_BH_HIGH"], ns["HOLE_BH_LOW"],
                                    ns["HOLE_EXT_MIN_PX"], ns["CAP_PARAMS"] if ns["CAP_CLASSES"] else None)
    hout = ns["my_filter"](himg, [dict(d, box=list(d["box"])) for d in hs["cands"]])
    ovh = draw(ovh, [(e[6], EVID_C) for e in ext] + [(d["box"], KEEP_C) for d in hout] + [(b["box"], GT_C) for b in hs["answers"]])
    crop = lambda a: a[int(0.15 * a.shape[0]):int(0.85 * a.shape[0]), int(0.15 * a.shape[1]):int(0.85 * a.shape[1])]
    new_bh = {
        "id": "t51", "cat": "morph", "title": "Black-hat: เส้นบางที่มืดกว่ารอบข้าง",
        "code": "bh = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, วงรี 7 px)     # = Close(L) − L\n"
                "hysteresis: ก้อนที่ bh ≥ 11.5 เก็บเมื่อมีจุด bh ≥ 21",
        "where": [at("_hole_bh_map", "bh = cv2.morphologyEx(L8, cv2.MORPH_BLACKHAT, disk)"),
                  at("_hole_bh_map", "valid[cc[high]] = True"), at("_trace_hole_hairline", "hits = np.unique(")],
        "what": ("Close แล้วลบภาพเดิม: เหลือเฉพาะส่วนที่มืดกว่ารอบข้างและแคบกว่าเคอร์เนล (เส้นบาง จุดเล็ก) "
                 "ส่วนมืดกว้างอย่างเงาโค้งหายไป · ตัดสองระดับแบบ hysteresis ให้เส้นจางที่ต่อกับจุดชัดยังอยู่ครบ"),
        "use": ("DINO-VIII v2: ลากรอยร้าวเส้นผมจากรูเจาะ ได้กรอบอ้างอิงรู + รอยร้าว แล้วเลือกกรอบรูเจาะของ OWLv2 ที่ตรงกับกรอบนั้น "
                "· ทำที่ความละเอียดจริงเพราะเส้นบางมาก"),
        "imgs": [I(crop(bh), "black-hat ของความสว่าง (สว่าง = มืดกว่ารอบข้างมาก)"),
                 I(crop(ovh), f"{hs['file']}: ฟ้า = รอยร้าวที่ผ่าน hysteresis · ม่วง = ระดับต่ำที่ไม่ต่อกับจุดชัด · "
                              "ม่วงกรอบ = รู + รอยร้าว (อ้างอิง) · ส้ม = กรอบ OWLv2 ที่เก็บ · เขียว = เฉลย")],
        "facts": [f"ภาพนี้: กรอบที่เก็บ {[(d['label'].split('_', 1)[1], round(d['score'], 3)) for d in hout] or 'ไม่มี'} "
                  f"· จุดรูเจาะที่มีรอยร้าวยื่นพอ {len(ext)} จุด",
                  "DINO-VIII v3: ชุดฝึก 0.9479 · ชุดหมุน 0.9436 · float16 0.9460 / 0.9415 · CV 0.9046"],
        "table": None}
    put_after("t22", new_bh)



for it in T["items"]:
    for f, k in it["where"]:
        assert RANGE[f][0] <= k <= RANGE[f][1], (it["id"], f, k)
C["page"].mkdir(exist_ok=True)
if C["files"]:
    save_inline("tf")
json.dump(T, open(C["page"] / "transforms.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
print("ok:", len(T["items"]), "transforms ·", sum(len(it["where"]) for it in T["items"]), "references")

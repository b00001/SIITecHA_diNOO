"""Bring page/transforms.json (built for DINO-VI) to DINO-VII in place.
- every "used at" reference [function, line] moves to DINO-VII's line numbers (line map, checked against the function's range)
- t24 / t26 / t40 now make reference regions that only pick an OWLv2 box; their text says so
- hole_spots is added where it uses an existing transform; two new transforms with pictures from the DINO-VII samples
usage: python transforms_dino7.py     (needs SIITEC_WORK with explain_samples.pkl and siitec_round1_train; rerun-safe)"""
import ast, base64, json, os, pickle, subprocess
from pathlib import Path
import numpy as np, cv2
from linemap import line_map, R1

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ["SIITEC_WORK"])
OLD, NEW = R1 / "dino_vi" / "script.py", R1 / "dino_vii" / "script.py"
SRC = NEW.read_text(encoding="utf-8")
LINES = SRC.splitlines()
RANGE = {n.name: (n.lineno, n.end_lineno) for n in ast.walk(ast.parse(SRC)) if isinstance(n, ast.FunctionDef)}
M = line_map(OLD, NEW)
ns = {"np": np, "cv2": cv2}
exec(compile(SRC, "script.py", "exec"), ns)
SM = pickle.load(open(WORK / "explain_samples.pkl", "rb"))


def at(func, snippet):
    a, b = RANGE[func]
    hits = [k for k in range(a, b + 1) if snippet in LINES[k - 1]]
    assert len(hits) == 1, (func, snippet, hits)
    return [func, hits[0]]


def rd(f):
    return cv2.cvtColor(cv2.imread(str(WORK / "siitec_round1_train" / "images" / f)), cv2.COLOR_BGR2RGB)


def uri(a, side=220):
    a = np.asarray(a)
    if a.dtype == bool:
        a = a.astype(np.uint8) * 255
    s = side / max(a.shape[:2])
    a = cv2.resize(a, (max(1, int(a.shape[1] * s)), max(1, int(a.shape[0] * s))),
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
    png = a.ndim == 2 and len(np.unique(a[::3, ::3])) <= 3
    b = cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if a.ndim == 3 else a
    ok, buf = cv2.imencode(".png" if png else ".jpg", b, [] if png else [cv2.IMWRITE_JPEG_QUALITY, 82])
    return f"data:image/{'png' if png else 'jpeg'};base64," + base64.b64encode(buf.tobytes()).decode()


def I(a, cap):
    return {"src": uri(a), "cap": cap}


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
t["where"].append(at("my_filter", 'd = pick_owl(detections, p["box"], "hazelnut_print")'))
t = items["t40"]
t["title"] = "กรอบอ้างอิง: เฉลี่ยกรอบที่ซ้อนกัน (WBF) และขยายรอบจุดกลาง"
t["what"] = ("WBF: พิกัดแต่ละด้าน = ค่าเฉลี่ยของกรอบที่ซ้อนกันถ่วงด้วยคะแนน · ขยาย: 1.45 เท่ารอบจุดกลาง (ไม่ให้ล้นภาพ) "
             "· DINO-VII ใช้ทั้งสองเป็นกรอบอ้างอิงเท่านั้น")
t["use"] = ("เฉลยวาดคลุมทั้งบริเวณ ส่วนกรอบอันดับ 1 ของ OWLv2 มักจับแค่บางส่วน กรอบอ้างอิงบอกว่าควรคลุมแค่ไหน "
            "แล้วเลือกกรอบ OWLv2 ที่ตรงกับมันที่สุด (การแปลงถัดไป) · DINO-VI ส่งกรอบนี้คืนเอง ซึ่งสร้างพิกัดใหม่")
t["facts"] = ["DINO-VI (ส่งกรอบนี้คืนเอง) · " + t["facts"][0], t["facts"][1],
              "DINO-VII ปิดทั้งสองแล้วชุดฝึกตก 0.874 → 0.848 · ใช้เป็นกรอบอ้างอิงแทน: กลับมา 0.866 (ชุดหมุน 0.834 → 0.843)"]
t["where"] = [w for w in t["where"] if w[0] == "wbf_refine"] + [
    at("_rule_finish", 'ref = wbf_refine(d, detections)["box"]'), at("_rule_finish", "ref = [max(0, cx - hw)")]

# ---------------------------------------------------------------- 3. hole_spots in existing transforms
for tid, snip in (("t3", "COLOR_RGB2LAB"), ("t6", "small = cv2.resize"), ("t8", "shell = cv2.resize"),
                  ("t17", "m = ((L < med - delta)"), ("t20", "MORPH_OPEN"), ("t21", "inner = cv2.erode")):
    items[tid]["where"].append(at("hole_spots", snip))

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
ref = ns["wbf_refine"](kept, cands)["box"]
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

order = [it["id"] for it in T["items"]]
T["items"].insert(order.index("t25") + 1, new_shape)
T["items"].insert(order.index("t40") + 2, new_pick)
for it in T["items"]:
    for f, k in it["where"]:
        assert RANGE[f][0] <= k <= RANGE[f][1], (it["id"], f, k)
json.dump(T, open(HERE / "page" / "transforms.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
print("ok:", len(T["items"]), "transforms ·", sum(len(it["where"]) for it in T["items"]), "references")

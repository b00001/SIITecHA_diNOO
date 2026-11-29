# Thai explanations for round1/dino_vii/script.py (line numbers = that file's line numbers).
# DINO-VII = DINO-VI with every returned box an unchanged OWLv2 box + three new rules. Every note of
# explain_dino6.py is carried over through a line map; notes for new or changed lines are keyed by a code
# snippet (at()), so a later edit of script.py fails loudly here instead of pointing at the wrong line.
import ast
import copy
from linemap import line_map, R1
from explain_dino6 import GROUPS, EXPL as _VI

OLD, NEW = R1 / "dino_vi" / "script.py", R1 / "dino_vii" / "script.py"
_M = line_map(OLD, NEW)
SRC = open(NEW, encoding="utf-8").read().splitlines()
_RANGE = {n.name: (n.lineno, n.end_lineno) for n in ast.walk(ast.parse("\n".join(SRC))) if isinstance(n, ast.FunctionDef)}


def at(func, snippet):
    a, b = _RANGE[func]
    hits = [k for k in range(a, b + 1) if snippet in SRC[k - 1]]
    assert len(hits) == 1, (func, snippet, hits)
    return hits[0]


EXPL = {}
for _f, _e in _VI.items():
    _e = copy.deepcopy(_e)
    _e["lines"] = {_M[k]: v for k, v in _e["lines"].items() if k in _M}   # 7 notes sat on lines DINO-VII rewrote
    EXPL[_f] = _e


def notes(func, pairs):
    EXPL[func]["lines"].update({at(func, s): t for s, t in pairs})


# ---------------------------------------------------------------- my_filter
m = EXPL["my_filter"]
m["why"] = ("ระบบของผู้จัดเรียกฟังก์ชันนี้กับทุกภาพเมื่อกด Run ตั้งแต่ตั้งต้น (0.123) ถึง DINO-VII "
            "(ชุดฝึก 0.875 · ภาพหมุน 0.855 · cross-validation 0.777) · DINO-VII: ทุกกรอบที่คืนเป็นกรอบของ OWLv2 ตามพิกัดเดิม "
            "OpenCV แค่ตัดสินว่าเก็บกรอบไหนและติดป้ายอะไร")
notes("my_filter", [
    ("flipped, region = is_flipped(image)", "วัดความหยาบผิวด้วย OpenCV (OWLv2 หาน็อตคว่ำไม่ได้เลย) · region = บริเวณตัวน็อต"),
    ('d = pick_owl(detections, region, "metal_nut_flip")', "DINO-VII: เลือกกรอบ OWLv2 ที่ทับตัวน็อตมากสุด ติดป้ายน็อตคว่ำ"),
    ("return [d] if d else []", "คว่ำ: คืนกรอบนั้นกรอบเดียวแล้วจบ"),
    ("_rule_drop_containers(by_class, detections, ev, w, h)", "DINO-VII: กรอบรอยขีดใหญ่ที่ครอบรอยขีดย่อย ≥ 2 กรอบ แทนด้วยกรอบย่อย"),
    ('d = pick_owl(detections, p["box"], "hazelnut_print")', "DINO-VII: บริเวณพิกเซลขาวจาก OpenCV ใช้เลือกกรอบ OWLv2 ที่ทับมากสุด"),
    ('by_class["hazelnut_print"] = [d]', "กรอบ OWLv2 นั้นเป็นคำตอบ print"),
    ("_rule_hole_suppresses_crack(by_class, detections, ev)", "DINO-VII: รูเจาะที่มีจุดมืดทรงกลมชัด ตัดรอยแตกในภาพเดียวกัน"),
    ("return [_rule_finish(d, detections, w, h)", "ขั้น 8: เลือกกรอบ OWLv2 ที่คลุมกว่า (COVER) แล้วส่งคืนทุกกรอบ"),
])

# ---------------------------------------------------------------- choosing the final box
f = EXPL["_rule_finish"]
f["title"] = "เลือกกรอบที่คลุมกว่า (COVER)"
f["what"] = ("สร้างกรอบอ้างอิง (รอยแตก: WBF · สิ่งปนเปื้อน: ขยาย 1.45 เท่ารอบจุดกลาง) แล้วเลือกกรอบ OWLv2 ใน detections "
             "ที่ IoU กับกรอบอ้างอิงสูงสุด ถ้าดีกว่ากรอบเดิมใช้กรอบนั้น (ติดป้ายเดิม) · กรอบอ้างอิงไม่ถูกส่งคืน")
f["io"] = "รับ d, detections, w, h · คืนกรอบ OWLv2 (กรอบเดิม หรือกรอบอื่นที่ OWLv2 เสนอ พิกัดไม่ถูกแก้)"
f["why"] = ("DINO-VI เฉลี่ยพิกัด (WBF) และขยายกรอบ 1.4 เท่า ซึ่งสร้างพิกัดใหม่ ผิดกติกาของทีม ปิดแล้วคะแนนตก 0.874 → 0.848 · "
            "COVER ใช้กรอบเหล่านั้นแค่เลือก ได้คืน: ชุดฝึก 0.848 → 0.866 · ชุดหมุน 0.834 → 0.843 · ขยายได้ผลที่ 1.4–1.5 ขางอไม่มีผล")
notes("_rule_finish", [
    ("ref = list(d[\"box\"])", "เริ่มจากกรอบเดิม"),
    ("if d[\"label\"] in COVER_WBF:", "รอยแตก: กรอบอ้างอิงจาก WBF"),
    ("ref = wbf_refine(d, detections)[\"box\"]", "ค่าเฉลี่ยถ่วงคะแนนของกรอบที่ซ้อนกัน (ใช้เลือกเท่านั้น)"),
    ("k = COVER_SCALE.get(d[\"label\"], 1.0)", "อัตราขยายของกรอบอ้างอิง (สิ่งปนเปื้อน 1.45)"),
    ("ref = [max(0, cx - hw)", "กรอบอ้างอิงที่ขยายแล้ว ไม่ให้ล้นขอบภาพ"),
    ("if ref == d[\"box\"]:", "แบบนี้ไม่มีกรอบอ้างอิง"),
    ("cands = [g for g in detections", "ทุกกรอบที่ OWLv2 เสนอในภาพนี้ (ทุกแบบของชิ้นงานนี้)"),
    ("best = max(cands, key=lambda g: iou(g[\"box\"], ref)", "กรอบที่ตรงกับกรอบอ้างอิงที่สุด"),
    ("base = iou(d[\"box\"], ref)", "กรอบเดิมตรงกับกรอบอ้างอิงแค่ไหน"),
    ("if best_iou > base and best_iou - base >= COVER_GAIN:", "กรอบใหม่ตรงกว่ากรอบเดิม"),
    ("return dict(best, label=d[\"label\"])", "คืนกรอบ OWLv2 นั้น ติดป้ายเดิม (พิกัดไม่แก้)"),
])
w = EXPL["wbf_refine"]
w["what"] = ("รวมกรอบแบบเดียวกันที่ซ้อนกับกรอบที่เลือก (IoU > 0.1 และคะแนน ≥ 0.5 เท่า) แล้วเฉลี่ยพิกัดถ่วงด้วยคะแนน "
             "DINO-VII ใช้ผลเป็นกรอบอ้างอิงใน _rule_finish เท่านั้น ไม่ส่งคืน")
w["io"] = "รับกรอบที่เลือก d และ detections ทั้งหมด · คืนกรอบอ้างอิง"
w["why"] = ("v5: ไอเดียจากผู้ชนะ Kaggle Global Wheat Detection 2020 ช่วยรอยแตก · DINO-VII: แค่ชี้ว่ากรอบ OWLv2 กรอบไหนคลุมรอยแตกดีกว่า "
            "(ชุดฝึก 0.857 → 0.866 เมื่อเปิด)")

# ---------------------------------------------------------------- OpenCV regions that only pick an OWLv2 box
EXPL["is_flipped"]["io"] = "รับ image · คืน (True/False, บริเวณรอบตัวน็อต) · DINO-VII ใช้บริเวณนี้เลือกกรอบ OWLv2 ไม่ส่งคืนเอง"
EXPL["object_mask"]["why"] = ("กรอบรอบชิ้นงานตรงกับเฉลยน็อตคว่ำ (IoU ≥ 0.96) DINO-VII ใช้เป็นบริเวณสำหรับเลือกกรอบ OWLv2 · "
                              "mask ถมเต็มมาจากบทเรียน v1: Otsu นับรูเจาะสีเข้มเป็นพื้นหลัง ทำให้ hole ตก 0.80 → 0.20")
EXPL["find_print"]["io"] = "รับ image, mask เปลือก, white_frac · คืนบริเวณตัวพิมพ์ หรือ None · DINO-VII ใช้บริเวณนี้เลือกกรอบ OWLv2"

EXPL["pick_owl"] = {
    "group": "box", "title": "เลือกกรอบ OWLv2 แทนบริเวณจาก OpenCV",
    "what": "หากรอบใน detections ที่ IoU กับบริเวณจาก OpenCV สูงสุด แล้วคืนกรอบนั้นโดยเปลี่ยนแค่ป้าย",
    "io": "รับ detections, region [x1, y1, x2, y2], label · คืนกรอบ OWLv2 ติดป้าย label หรือ None",
    "why": ("DINO-VII: กติกาของทีม ทุกกรอบต้องมาจาก OWLv2 · น็อตคว่ำและตัวพิมพ์ยังได้ 1.00 ทั้งสองชุด "
            "(คำค้นใต้ [metal_nut_flip] 'a polished metal part' มีไว้ให้ OWLv2 เสนอกรอบทั้งตัวน็อต)"),
    "lines": {at("pick_owl", "best = max("): "กรอบที่ทับบริเวณนั้นมากสุด (ทุกแบบของชิ้นงานนี้)",
              at("pick_owl", "<= PICK_MIN_IOU"): "ไม่ทับเลย = ไม่มีกรอบให้ใช้",
              at("pick_owl", "return dict(best, label=label)"): "คืนกรอบ OWLv2 พิกัดเดิม เปลี่ยนแค่ป้าย"}}

# ---------------------------------------------------------------- hole spots
EXPL["hole_spots"] = {
    "group": "hazel", "title": "จุดมืดทรงกลม (รูเจาะ)",
    "what": ("ย่อภาพเป็น 384×384 หาพิกเซลบนเปลือกที่มืดกว่าค่ากลางของเปลือกเกิน 40 (L ใน Lab) แล้ววัดแต่ละก้อน: "
             "จุดกลาง, รัศมีวงกลมที่ล้อมก้อน, ความกลม 4πA/P² และความเต็มวงกลม A/πr²"),
    "io": "รับ image, delta, size · คืน list ของ (cx, cy, r, ความกลม, ความเต็ม) ในพิกัดภาพเดิม",
    "why": ("DINO-VII จากไอเดียของ Gemini Neon: รูเจาะจริงทุกรูมีจุดมืดกลม (r/กรอบ 0.22–0.45, กลม 0.38–0.75, เต็ม 0.47–0.71) "
            "รอยแตกไม่มี · ค่าทั้งสามไม่เปลี่ยนเมื่อหมุนหรือกลับด้านภาพ"),
    "lines": {at("hole_spots", "small = cv2.resize"): "ย่อเป็น 384×384 ทุกภาพ",
              at("hole_spots", "COLOR_RGB2LAB"): "ความสว่าง L ใน Lab",
              at("hole_spots", "shell = cv2.resize"): "mask เปลือก ย่อตาม",
              at("hole_spots", "inner = cv2.erode"): "หดขอบเปลือก 9 px ไม่ให้เงาขอบปน",
              at("hole_spots", "med = np.median"): "ค่ากลางความสว่างของเปลือก",
              at("hole_spots", "m = ((L < med - delta)"): "มืดกว่าค่ากลางเกิน delta = จุดมืด",
              at("hole_spots", "MORPH_OPEN"): "ลบจุดเล็กมาก (Open 3×3)",
              at("hole_spots", "cv2.findContours"): "เส้นรอบรูปของแต่ละก้อน",
              at("hole_spots", "a = cv2.contourArea"): "พื้นที่ก้อน",
              at("hole_spots", "per = cv2.arcLength"): "เส้นรอบรูป",
              at("hole_spots", "if a < 6 or per == 0"): "ก้อนจิ๋ว ข้าม",
              at("hole_spots", "cv2.minEnclosingCircle"): "วงกลมเล็กสุดที่ล้อมก้อน",
              at("hole_spots", "4 * np.pi * a / per ** 2"): "ความกลม (วงกลม = 1) และความเต็มวงกลม"}}
EXPL["_has_hole_spot"] = {
    "group": "hazel", "title": "ในกรอบมีจุดมืดทรงกลมไหม",
    "what": "มีจุดมืดที่จุดกลางอยู่ในกรอบ และรัศมีเทียบด้านสั้นของกรอบ, ความกลม, ความเต็ม ถึงขั้นต่ำทั้งสามไหม",
    "io": "รับ spots, box, ขั้นต่ำสามค่า · คืน True/False",
    "why": "ใช้สองที่: กรองกรอบรูเจาะ (_rule_plausible) และตัดรอยแตกเมื่อเจอรูเจาะชัด (_rule_hole_suppresses_crack)",
    "lines": {at("_has_hole_spot", "side = max("): "ด้านสั้นของกรอบ",
              at("_has_hole_spot", "return any("): "จุดกลางอยู่ในกรอบ",
              at("_has_hole_spot", "r / side >= rbox_min"): "ขนาด, ความกลม, ความเต็ม ถึงขั้นต่ำ"}}
p = EXPL["_rule_plausible"]
p["what"] += " · (DINO-VII) รูเจาะต้องมีจุดมืดทรงกลมในกรอบ"
p["why"] += " · DINO-VII: กรองรูเจาะด้วยจุดมืด ร่วมกับตัดรอยแตก: ชุดฝึก +0.004 · ชุดหมุน +0.004"
notes("_rule_plausible", [
    ('if c == "hazelnut_hole" and HOLE_SPOT_DELTA', "DINO-VII: รูเจาะ"),
    ("if not _has_hole_spot(cached(hole_spots", "ต้องมีจุดมืดเต็มวงกลมพอ (≥ 0.38) ขนาด ≥ 0.16 ของด้านสั้นกรอบ"),
    ("return False                                # รูเจาะ", "ไม่มี = เงาหรือผิวขรุขระ ตัดทิ้ง"),
])
EXPL["_rule_hole_suppresses_crack"] = {
    "group": "rules", "title": "รูเจาะตัดรอยแตก",
    "what": ("ถ้า OWLv2 เสนอกรอบรูเจาะคะแนน ≥ 0.17 ที่มีจุดมืดกลมชัด (r/กรอบ ≥ 0.20, กลม ≥ 0.38, เต็ม ≥ 0.40) "
             "ตัดกรอบรอยแตกทั้งหมดของภาพนั้น"),
    "io": "รับ by_class, detections, ev · แก้ by_class ในที่",
    "why": ("OWLv2 มักทักรอยแตกรอบรูเจาะ (เฉลยวาดรูเจาะคลุมรอยร้าวรอบรู) · ไม่มีภาพรอยแตกภาพไหนมีจุดแบบนี้ "
            "· ช่วงที่ได้ผล 0.15–0.185 เลือกกลาง 0.17"),
    "lines": {at("_rule_hole_suppresses_crack", "if not HOLE_SPOT_DELTA"): "ปิดกฎ หรือไม่มีรอยแตกให้ตัด",
              at("_rule_hole_suppresses_crack", "spots = cached(hole_spots"): "จุดมืดของภาพนี้ (คำนวณครั้งเดียว)",
              at("_rule_hole_suppresses_crack", 'if any(d["label"] == "hazelnut_hole"'): "มีกรอบรูเจาะคะแนนพอ",
              at("_rule_hole_suppresses_crack", "*HOLE_SUPPRESS_SPOT"): "และมีจุดมืดกลมชัดในกรอบนั้น",
              at("_rule_hole_suppresses_crack", "by_class.pop"): "ตัดรอยแตกทิ้ง"}}

# ---------------------------------------------------------------- scratch containers
EXPL["_rule_drop_containers"] = {
    "group": "rules", "title": "กรอบรอยขีดที่ครอบกรอบย่อย",
    "what": ("กรอบรอยขีดที่เก็บไว้ซึ่งใหญ่ ≥ 20.5% ของภาพ ถ้ามีกรอบรอยขีดย่อยของ OWLv2 ≥ 2 กรอบที่แยกกัน อยู่ในกรอบใหญ่ ≥ 75%, "
             "คะแนน ≥ 0.4 เท่า, ผ่าน _rule_plausible และผิดปกติไม่น้อยกว่ากรอบใหญ่ → ใช้กรอบย่อยแทน (ไม่เกิน TOP_K)"),
    "io": "รับ by_class, detections, ev, w, h · แก้ by_class ในที่",
    "why": ("ผู้จัดตัดกรอบที่ซ้อนกันเกิน IoU 0.3 แต่กรอบใหญ่ที่ครอบรอยขีดสองเส้นซ้อนกรอบย่อยแค่ราว 0.2 จึงรอด "
            "แล้วกินที่ TOP_K · DINO-VII: ชุดฝึก +0.005 · ชุดหมุน +0.008 (ช่วงที่ได้ผล 0.19–0.22, 0.38–0.42)"),
    "lines": {at("_rule_drop_containers", "if not CONT_AREA:"): "ปิดกฎ",
              at("_rule_drop_containers", 'kept = by_class.get("metal_nut_scratch")'): "กรอบรอยขีดที่เก็บไว้จากขั้น 3",
              at("_rule_drop_containers", "def contain(p, c):"): "สัดส่วนพื้นที่กรอบย่อยที่อยู่ในกรอบแม่",
              at("_rule_drop_containers", "if pa / img_area < CONT_AREA:"): "กรอบเล็ก ไม่ต้องตรวจ",
              at("_rule_drop_containers", "anom_map = (ev"): "แผนที่ความไม่สมมาตรของน็อต",
              at("_rule_drop_containers", "p_anom = box_anomaly"): "กรอบแม่ผิดปกติแค่ไหน",
              at("_rule_drop_containers", "for c in cands_all:"): "ไล่กรอบรอยขีดของ OWLv2 จากคะแนนสูง",
              at("_rule_drop_containers", "contain(p[\"box\"], c[\"box\"]) < CONT_CONTAIN"): "ต้องเล็กกว่าครึ่งและอยู่ในกรอบแม่ ≥ 75%",
              at("_rule_drop_containers", "box_anomaly(anom_map, c[\"box\"], w, h) < p_anom"): "ต้องเป็นไปได้และผิดปกติไม่น้อยกว่ากรอบแม่",
              at("_rule_drop_containers", "children.append(c)"): "กรอบย่อยที่ไม่ทับกัน",
              at("_rule_drop_containers", "if len(children) >= 2:"): "≥ 2 กรอบ = กรอบแม่คลุมรอยขีดหลายเส้น",
              at("_rule_drop_containers", "pool.extend(children)"): "ใช้กรอบย่อยแทนกรอบแม่",
              at("_rule_drop_containers", 'by_class["metal_nut_scratch"] = new_kept'): "เก็บไม่เกิน TOP_K เรียงตามคะแนน"}}

EXPL["area"] = {
    "group": "box", "title": "พื้นที่กรอบ (ใน _rule_drop_containers)",
    "what": "กว้าง × สูงของกรอบ เป็นพิกเซล (ด้านติดลบนับเป็น 0)",
    "io": "รับกรอบ [x1, y1, x2, y2] · คืนพื้นที่", "why": "ฟังก์ชันย่อยของกฎกรอบรอยขีดที่ครอบกรอบย่อย",
    "lines": {at("area", "return max(0.0"): "กว้าง × สูง"}}
EXPL["contain"] = {
    "group": "box", "title": "กรอบย่อยอยู่ในกรอบแม่แค่ไหน",
    "what": "พื้นที่ส่วนที่ซ้อนกัน ÷ พื้นที่กรอบย่อย (1 = อยู่ในกรอบแม่ทั้งหมด) ต่างจาก IoU ที่หารด้วยพื้นที่รวม",
    "io": "รับกรอบแม่ p, กรอบย่อย c · คืน 0–1",
    "why": "กรอบย่อยในกรอบใหญ่มี IoU ต่ำ (เช่น 0.2) แม้อยู่ข้างในทั้งหมด จึงต้องวัดแบบนี้",
    "lines": {at("contain", "iw = min(p[2], c[2])"): "ความกว้างของส่วนที่ซ้อนกัน",
              at("contain", "ih = min(p[3], c[3])"): "ความสูงของส่วนที่ซ้อนกัน",
              at("contain", "return (iw * ih / ca)"): "สัดส่วนของกรอบย่อยที่อยู่ในกรอบแม่"}}

if __name__ == "__main__":
    for fn in sorted(EXPL):
        for k in sorted(EXPL[fn]["lines"]):
            print(f"{fn:28s} {k:4d} {SRC[k - 1].strip()[:55]:55s} | {EXPL[fn]['lines'][k][:45]}")

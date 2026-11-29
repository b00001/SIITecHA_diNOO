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
m["why"] = ("ระบบของผู้จัดเรียกฟังก์ชันนี้กับทุกภาพเมื่อกด Run ตั้งแต่ตั้งต้น (0.123) ถึง DINO-VII v3 "
            "(ชุดฝึก 0.885 · ภาพหมุน 0.863 · cross-validation 0.801 · GPU float16 0.872 / 0.839) · "
            "DINO-VII: ทุกกรอบที่คืนเป็นกรอบของ OWLv2 ตามพิกัดเดิม OpenCV แค่ตัดสินว่าเก็บกรอบไหนและติดป้ายอะไร")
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

# ---------------------------------------------------------------- DINO-VII v2/v3 (ลูป hillclimb กับ Gemini Neon)
notes("my_filter", [
    ("_rule_polar_fallback(by_class, detections, ev, w, h)",
     "v3: ขวดที่ไม่เหลือกรอบใดเลย ลองหาปากขวดบิ่นจากขอบที่คลี่เป็นพิกัดเชิงขั้ว"),
    ("_rule_scratch_line(by_class, detections, ev, w, h)",
     "v2: รอยขีดที่มั่นใจ 1 กรอบ ลากแนวแถบแล้วรับกรอบ OWLv2 ที่อยู่แนวเดียวกัน"),
])
notes("_rule_evidence", [
    ('ev["polar"] = cached(_bottle_polar, image, 384)', "v3: ขวด: แผนที่ขอบที่คลี่เป็นพิกัดเชิงขั้ว (คำนวณครั้งเดียวต่อภาพ)"),
])
notes("_rule_plausible", [
    ("if is_large and CRACK_LOC_MIN is not None:", "v3: รอยแตกกรอบใหญ่ต้องมีรอยแยก/โพรงมืดเฉพาะที่"),
    ("box_mean(cached(local_dark_map", "สัดส่วนพิกเซลมืดเฉพาะที่ในกรอบ น้อยกว่า CRACK_LOC_MIN = เปลือกปกติที่แค่มีเงาโค้ง"),
])

EXPL["local_dark_map"] = {
    "group": "hazel", "title": "รอยแยก/โพรงมืดเฉพาะที่ (รอยแตก)",
    "what": ("ย่อภาพ เทียบความสว่างแต่ละจุดกับค่ามัธยฐานรอบข้าง (medianBlur) ถ้ามืดกว่ารอบข้างเกิน loc_delta "
             "หรือมืดกว่าค่ากลางเปลือกเกิน deep_delta และอยู่บนเปลือก = รอยแยก/โพรง"),
    "io": "รับ image, loc_delta, deep_delta, size · คืนแผนที่ 0/1 ขนาด size×size",
    "why": ("v3 (H5 จาก Gemini Neon): กรอบรอยแตกใหญ่บนเฮเซลนัทปกติ (train_0070) มีแค่เงาโค้งของเปลือก ไม่มีรอยแยก · "
            "เงาโค้งมืดลงทีละน้อย ไม่ต่างจากรอบข้างมาก แต่รอยแยกจริงมืดกว่าข้างๆ ทันที · ชุดฝึก 0.8805 → 0.8853, CV รอยแตก 0.74 → 0.92"),
    "lines": {at("local_dark_map", "im = cv2.resize(image, (size, size)"): "ย่อเป็นขนาดคงที่",
              at("local_dark_map", "bg = cv2.medianBlur"): "ความสว่างของรอบข้าง (มัธยฐานในหน้าต่างใหญ่)",
              at("local_dark_map", "inner = cv2.erode"): "หดขอบเปลือก ไม่ให้ขอบมืดของลูกปน",
              at("local_dark_map", "med = np.median(L[inner])"): "ค่ากลางความสว่างของเปลือก",
              at("local_dark_map", "return ((((bg - L) > loc_delta)"): "มืดกว่ารอบข้าง หรือมืดลึก และอยู่บนเปลือก"}}

EXPL["_bottle_polar"] = {
    "group": "sym", "title": "คลี่ขวดเป็นพิกัดเชิงขั้ว (มุม × รัศมี)",
    "what": ("หาจุดกลางขวด แล้วคลี่ภาพเป็นตาราง 720 มุม × R รัศมี (cv2.warpPolar) · แต่ละวงรัศมีควรเหมือนกันทุกมุม "
             "ความเบี่ยงเบน = ระยะสี Lab จากค่ามัธยฐานของวงนั้น หารด้วย MAD ของวง"),
    "io": "รับ image, size · คืน (สเกลย่อ, จุดกลาง, R, แผนที่ความเบี่ยงเบน 720×R)",
    "why": ("v3 จากความเห็นหัวหน้าทีม: 'แปลงเชิงขั้วเป็น R ต่อ θ น่าจะเห็นจุดผิดปกติชัดขึ้น' · ต่างจาก bottle_anomaly ที่ม้วนกลับเป็นภาพ "
            "ตรงนี้เก็บไว้ในพิกัดเชิงขั้วเพื่อวัดยอดตามมุม"),
    "lines": {at("_bottle_polar", "c = _refine_center"): "จุดกลางขวด: จุดที่หมุนแล้วภาพทับตัวเองดีที่สุด",
              at("_bottle_polar", "pol = cv2.warpPolar"): "คลี่เป็น 720 มุม × R รัศมี (มุมละครึ่งองศา)",
              at("_bottle_polar", "med = np.median(pol, axis=0"): "ค่าปกติของแต่ละวงรัศมี",
              at("_bottle_polar", "mad = np.median(np.abs(pol - med)"): "ความกระจายของแต่ละวง (MAD) + 2 กันหารด้วยศูนย์",
              at("_bottle_polar", "d = np.sqrt((((pol - med) / mad)"): "ความเบี่ยงเบนจากวงของตัวเอง (หน่วย MAD)"}}

EXPL["polar_z"] = {
    "group": "sym", "title": "ยอดของโปรไฟล์ตามมุมในช่วงของกรอบ",
    "what": ("หาช่วงมุมและช่วงรัศมีที่กรอบคลุม เฉลี่ยความเบี่ยงเบนตามรัศมีได้โปรไฟล์ P(θ) 720 ค่า · "
             "z = (ค่าสูงสุดของ P ในช่วงมุมของกรอบ − มัธยฐานของ P) ÷ MAD ของ P"),
    "io": "รับแผนที่เชิงขั้ว, กรอบ, สเกล, จุดกลาง, R · คืน z หรือ None",
    "why": ("ปากขวดบิ่น = ยอดแหลมของ P ที่มุมนั้น · ทดสอบก่อนเขียนโค้ด: z ของกรอบที่ถูก มัธยฐาน 24.6 กรอบผิดบนขวดปกติ 5.8 "
            "(ตัวเดิม p90 แยกได้แย่กว่า) · หมุนภาพ = เลื่อน θ, กลับด้าน = กลับ θ ค่า max/มัธยฐาน/MAD ไม่เปลี่ยน"),
    "lines": {at("polar_z", "ang = (np.degrees(np.arctan2"): "มุมของจุดในกรอบ (0–719 ครึ่งองศา)",
              at("polar_z", "inside = x1 <= c[0] <= x2"): "กรอบคลุมจุดกลาง = ใช้ทุกมุม",
              at("polar_z", "r1, r2 = max(0, int(rad.min()))"): "ช่วงรัศมีที่กรอบคลุม",
              at("polar_z", "P = d[:, r1:r2 + 1].mean(1)"): "โปรไฟล์ตามมุม: เฉลี่ยตามรัศมีในช่วงนั้น",
              at("polar_z", "return float((P[a].max() - med) / mad)"): "ยอดในช่วงมุมของกรอบ โดดกว่าปกติกี่ MAD"}}

EXPL["_rule_polar_fallback"] = {
    "group": "rules", "title": "ขวดไม่เหลือกรอบ: หาปากขวดบิ่นจากพิกัดเชิงขั้ว",
    "what": ("ใช้เฉพาะขวดที่กฎอื่นไม่เหลือกรอบใดเลย · ไล่กรอบ OWLv2 ของแบบใน POLAR_TIER จากคะแนนสูง "
             "ผ่านเกณฑ์ต่ำ (0.055) + ผ่านขนาด/ระยะ + z ≥ 20 → เก็บกรอบนั้นหนึ่งกรอบ"),
    "io": "รับ by_class, detections, ev, w, h · แก้ by_class ในที่",
    "why": ("ครั้งแรกใช้ z กับทุกภาพ คะแนนชุดฝึกตกทุกค่า เพราะ z จับความเสียหายจริงแต่บอกชนิดไม่ได้ (ไปทักบนภาพปากขวดแตกใหญ่และสิ่งปนเปื้อน) "
            "· จำกัดเฉพาะขวดที่ว่าง: ชุดหมุน 0.8575 → 0.8630 แก้ train_0124 ทั้งสองชุด · plateau เกณฑ์ 0.05–0.06 × z 18–22"),
    "lines": {at("_rule_polar_fallback", "if ev[\"polar\"] is None or any(by_class.values()):"): "มีกรอบอื่นอยู่แล้ว = ไม่ยุ่ง",
              at("_rule_polar_fallback", "if c not in POLAR_TIER or d[\"score\"] < POLAR_TIER[c][0]"): "เฉพาะแบบใน POLAR_TIER ที่คะแนนถึงเกณฑ์ต่ำและเป็นไปได้",
              at("_rule_polar_fallback", "z = polar_z(pol"): "ยอดตามมุมในช่วงของกรอบนี้",
              at("_rule_polar_fallback", "by_class[c] = [d]"): "เก็บกรอบ OWLv2 นี้ (พิกัดเดิม) แล้วจบ"}}

EXPL["_band_map"] = {
    "group": "sym", "title": "แผนที่แถบเรียบ (รอยขีดบนน็อต)",
    "what": ("ความละเอียดผิว = |L − เบลอ(L)| แล้วเบลออีกชั้น · ความเรียบ = มัธยฐานบนตัวน็อต ÷ ค่าตรงนั้น (2 = เรียบกว่าปกติสองเท่า) "
             "ตัดรูกลางที่มืด (มืดและเรียบเหมือนกันแต่ไม่ใช่รอยขีด)"),
    "io": "รับ image, size · คืน (สเกล, mask ตัวน็อตหดขอบ, แผนที่ความเรียบ)",
    "why": ("v2 จากความเห็นหัวหน้าทีม: รอยขีดในชุดนี้คือแถบตรงที่ผิวเคลือบถูกขูดออก สีเทาและเรียบกว่าผิวเคลือบมาก · "
            "ไม่ใช้แผนที่ความไม่สมมาตรเพราะแถบที่ผ่านกลางน็อตหมุน 180° แล้วทับตัวเอง ค่าจะหักล้างกันหาย"),
    "lines": {at("_band_map", "m = cv2.erode(filled"): "ตัวน็อตหดขอบ 11 px ไม่ให้ขอบนอกปน",
              at("_band_map", "t = cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur"): "ความละเอียดผิวเฉพาะที่",
              at("_band_map", "lit = L > 0.5 * np.median"): "ตัดรูกลาง (มืด) ออก",
              at("_band_map", "return s, m, (np.median(t[m])"): "ความเรียบเทียบกับผิวปกติของน็อตนี้"}}

EXPL["_band_region"] = {
    "group": "box", "title": "พิกเซลบนตัวน็อตในกรอบ",
    "what": "แปลงกรอบเป็นพิกัดของแผนที่ แล้วเอาเฉพาะพิกเซลที่อยู่บนตัวน็อต",
    "io": "รับขนาดแผนที่, กรอบ, สเกล, mask · คืน mask จริง/เท็จ",
    "why": "ฟังก์ชันย่อยของกฎแนวรอยขีด",
    "lines": {at("_band_region", "return bm & m"): "ในกรอบ และอยู่บนตัวน็อต"}}

EXPL["band_line"] = {
    "group": "sym", "title": "แนวแถบในกรอบ (PCA)",
    "what": ("พิกเซลแถบ (ความเรียบ > band_t) ในกรอบ → แกนหลักด้วย PCA: จุดกลาง μ, เวกเตอร์ตั้งฉาก n · "
             "ความกว้างแถบ w = √(12 λ_minor) (แถบกว้าง w สม่ำเสมอมีความแปรปรวนขวาง w²/12)"),
    "io": "รับแผนที่, mask, กรอบ, สเกล, band_t, min_px · คืน (μ, n, w, ความยาว/ความกว้าง) หรือ None",
    "why": "จุดเริ่มของแนวเส้น ก่อนปรับด้วยแถบทั้งเส้นใน band_refine",
    "lines": {at("band_line", "ys, xs = np.nonzero(_band_region"): "พิกเซลแถบในกรอบ",
              at("band_line", "lam, vec = np.linalg.eigh"): "ค่าเฉพาะ/เวกเตอร์เฉพาะของความแปรปรวนร่วม",
              at("band_line", "return mu, vec[:, 0]"): "เวกเตอร์ที่ค่าเฉพาะเล็กสุด = ทิศตั้งฉากกับแถบ"}}

EXPL["band_refine"] = {
    "group": "sym", "title": "ปรับแนวเส้นด้วยแถบทั้งเส้น (ฐานยาว)",
    "what": ("รอบแนว PCA หมุน ±span องศาทีละ 1° และเลื่อน ±w · เลือกเส้นที่แถบกว้าง w ตลอดตัวน็อตเป็นพิกเซลแถบมากที่สุด"),
    "io": "รับแผนที่, mask, แนวเส้น, band_t, span · คืนแนวเส้นที่ปรับแล้ว",
    "why": ("แถบชิ้นสั้นในกรอบเดียวให้มุมคลาดได้ (train_0120 คลาด 8° → ไกลออกไป 350 px คลาด 50 px เกินครึ่งความกว้างแถบ) "
            "· วัดมุมจากแถบทั้งเส้นแม่นกว่ามาก: กฎนี้ทำให้ชุดฝึก 0.8753 → 0.8805, ชุดหมุน 0.8549 → 0.8575"),
    "lines": {at("band_refine", "for dt in np.deg2rad(np.arange(-span"): "ลองมุมรอบแนวเดิม",
              at("band_refine", "for off in np.arange(-w, w + 1, 2.0):"): "ลองเลื่อนขนานทีละ 2 px",
              at("band_refine", "f = float(band[on].mean())"): "สัดส่วนพิกเซลแถบในแนวนี้ทั้งตัวน็อต",
              at("band_refine", "best = (f, nn, mu + off * nn)"): "เก็บแนวที่ดีที่สุด"}}

EXPL["line_support"] = {
    "group": "sym", "title": "กรอบอื่นอยู่บนแนวแถบแค่ไหน",
    "what": "ภายในกรอบ: เฉพาะพิกเซลที่ห่างจากแนวไม่เกิน w/2 · สัดส่วนที่เป็นแถบเรียบ",
    "io": "รับแผนที่, mask, แนวเส้น, กรอบ, สเกล, band_t · คืน 0–1 หรือ None ถ้าแนวแทบไม่เข้ากรอบ",
    "why": "ทดสอบก่อนเขียนโค้ด: กรอบรอยขีดที่ถูก 14/24 อยู่บนแนว (มัธยฐาน 0.22) กรอบผิด 109/1273 (มัธยฐาน 0.01)",
    "lines": {at("line_support", "on = np.abs((xs - mu[0]) * n[0]"): "พิกเซลในแถบรอบแนวเส้น",
              at("line_support", "if on.sum() < 0.25"): "แนวผ่านกรอบน้อยเกินไป = ไม่นับ",
              at("line_support", "return float((E[ys[on], xs[on]] > band_t).mean())"): "สัดส่วนที่เป็นแถบเรียบ"}}

EXPL["_rule_scratch_line"] = {
    "group": "rules", "title": "รอยขีดแนวเดียวกัน (ไอเดียหัวหน้าทีม)",
    "what": ("ถ้ามีกรอบรอยขีดที่เก็บไว้ 1 กรอบ: ลากแนวแถบเรียบของกรอบนั้น (PCA แล้วปรับด้วยแถบทั้งเส้น) "
             "แล้วรับกรอบรอยขีด OWLv2 ที่คะแนน ≥ 0.60 × เกณฑ์ และแถบบนแนวในกรอบ ≥ 18% หนึ่งกรอบ"),
    "io": "รับ by_class, detections, ev, w, h · แก้ by_class ในที่",
    "why": ("หัวหน้าทีม: 'พอมั่นใจแล้วว่าเป็นรอยขีด ลองลากเส้นตามรอยไปอีกกล่อง ถ้ามีเส้นต่อกันอาจมีสองกล่อง' · "
            "เฉลยแบ่งแถบเดียวเป็นหลายกรอบ โดยเฉพาะที่รูกลางตัดแถบ (train_0120, 0140, 0038) · รอยขีด F1 0.821 → 0.878"),
    "lines": {at("_rule_scratch_line", "if not kept or len(kept) != 1:"): "ใช้เฉพาะเมื่อมีกรอบรอยขีดพอดี 1 กรอบ",
              at("_rule_scratch_line", "s, m, E = cached(_band_map"): "แผนที่แถบเรียบของภาพนี้",
              at("_rule_scratch_line", "line = band_line(E, m, anchor"): "แนวแถบในกรอบที่มั่นใจ",
              at("_rule_scratch_line", "line = band_refine(E, m, line"): "ปรับมุมด้วยแถบทั้งเส้น",
              at("_rule_scratch_line", "min_score = THRESHOLD"): "เกณฑ์ของกรอบที่สอง = 0.60 × เกณฑ์ปกติ",
              at("_rule_scratch_line", "sup = line_support("): "กรอบนี้อยู่บนแนวแถบแค่ไหน",
              at("_rule_scratch_line", "kept.append(d)"): "อยู่บนแนวพอ (≥ 18%) = รอยขีดเส้นเดียวกัน เก็บกรอบ OWLv2 นี้เพิ่ม"}}

# ---------------------------------------------------------------- DINO-VII v4: dark-ink stains
EXPL["dark_ink_mask"] = {
    "group": "color", "title": "คราบหมึกเข้ม (สีเปื้อนที่ HSV มองไม่เห็น)",
    "what": ("น็อตย่อเป็น 512 px · หาจุดศูนย์กลางที่หมุนแล้วทับตัวเองดีที่สุด · พิกเซลที่มืดกว่าตำแหน่งเดียวกันของขาอื่นทุกมุม 90° "
             "เกิน dl_min (L ใน Lab) และแดงกว่าค่ากลาง a* ของน็อตเกิน da_min = คราบหมึก"),
    "io": "รับ image, dl_min, da_min, size · คืนแผนที่ 0/1 ขนาดภาพย่อ",
    "why": ("v4 (H6 จาก Gemini Neon): คราบสีดำ/แดงเข้มมีความอิ่มสี S ต่ำ colour_pixels จึงนับว่าไม่มีสี และ Otsu ตัดคราบมืดออก "
            "จนรูปทรงน็อตดูแหว่งเหมือนขางอ · เทียบกับตัวเองที่หมุน 90° ไม่ขึ้นกับการหมุนภาพ · "
            "train_0020 บนชุดหมุน: ขางอที่ทักผิดกลายเป็นสีเปื้อนที่ถูก · ชุดหมุน 0.8630 → 0.8710 · CV 0.8010 → 0.8048"),
    "lines": {at("dark_ink_mask", "im = _shrink(image, size)"): "ย่อให้ด้านยาว 512 px",
              at("dark_ink_mask", "filled, _ = _fill_largest(_otsu("): "ตัวน็อตถมเต็ม (Otsu แล้วถมเส้นรอบรูปที่ใหญ่สุด)",
              at("dark_ink_mask", "inner = cv2.erode(filled"): "หดขอบ 5 px",
              at("dark_ink_mask", "lab = cv2.GaussianBlur(cv2.cvtColor"): "Lab เบลอเล็กน้อย ลดสัญญาณรบกวน",
              at("dark_ink_mask", "c = _refine_center("): "จุดศูนย์กลางที่หมุน 90° แล้วทับตัวเองดีที่สุด",
              at("dark_ink_mask", "dl = np.min([_rot(L, c, ang) - L"): "มืดกว่าขาอื่นแค่ไหน (ค่าน้อยสุดของสามมุม: ต้องมืดกว่าทุกขา)",
              at("dark_ink_mask", "med_a = float(np.median(a_ch[inner]))"): "ค่ากลางความแดง a* ของน็อตนี้",
              at("dark_ink_mask", "union |= _rot(filled, c, ang) > 0"): "รวมตัวน็อตที่หมุนทุกมุม (ส่วนที่แหว่งไปก็ยังนับ)",
              at("dark_ink_mask", "return ((dl > dl_min)"): "มืดกว่าทุกขาและแดงกว่าปกติ = คราบหมึก"}}
EXPL["_expand_box"] = {
    "group": "box", "title": "ขยายกรอบรอบทุกด้าน",
    "what": "เพิ่มขอบ pad พิกเซลทุกด้าน แล้วตัดให้อยู่ในภาพ",
    "io": "รับกรอบ, pad, w, h · คืนกรอบที่ขยายแล้ว",
    "why": "ใช้เฉพาะตรวจว่าก้อนรูปทรงอยู่ติดคราบหมึกไหม (ก้อนที่ Otsu ตัดออกมักอยู่ข้างคราบ ไม่ทับพอดี) ไม่ได้ส่งคืนเป็นคำตอบ",
    "lines": {at("_expand_box", "return [max(0.0, b[0] - pad)"): "ขยายทุกด้าน ไม่ให้ล้นภาพ"}}
notes("_rule_evidence", [
    ("if DARK_INK_FRAC:", "v4: น็อต: แผนที่คราบหมึกเข้ม (DARK_INK_FRAC = None ปิดกฎนี้)"),
    ('ev["dark_ink"] = cached(dark_ink_mask', "มืดกว่าขาอื่นเกิน 50 และแดงกว่าค่ากลางเกิน 8 (คำนวณครั้งเดียวต่อภาพ)"),
])
EXPL["_rule_need"]["what"] += " · (DINO-VII v4) คราบหมึกเข้มในกรอบนับเป็นหลักฐานสีเปื้อนด้วย"
notes("_rule_need", [
    ('col_frac = colour_in_box(ev["color"], d["box"])', "สัดส่วนพิกเซลที่มีสีในกรอบ"),
    ("if (col_frac >= COLOR_BOX_FRAC", "มีพิกเซลสีจริง ≥ 1% ของกรอบ"),
    ('or (ev["dark_ink"] is not None and box_mean(ev["dark_ink"], d["box"]', "v4: หรือคราบหมึกเข้ม ≥ 7% ของกรอบ (คราบดำ/แดงเข้มที่ HSV นับเป็นไม่มีสี)"),
    ("need = need * COLOR_BOOST", "มีหลักฐาน: เกณฑ์ × 0.5"),
])
EXPL["_rule_bent_evidence"]["what"] += " · (DINO-VII v4) ก้อนที่ติดคราบหมึกเข้มไม่นับเป็นหลักฐานขางอ"
notes("_rule_bent_evidence", [
    ("pad = 0.02 * max(w, h)", "v4: ขยายก้อนรูปทรง 2% ของภาพก่อนดูว่าติดคราบหมึกไหม"),
    ('and (ev["dark_ink"] is None or box_mean(ev["dark_ink"], _expand_box(b, pad, w, h)',
     "v4: ก้อนที่ติดคราบหมึกเข้ม ≥ 7% คือรอยที่ Otsu ตัดคราบออก ไม่ใช่ขางอ"),
])

# ---------------------------------------------------------------- DINO-VII v5: colour stain rescue + bottle amber ring
EXPL["nut_stain_bbox"] = {
    "group": "color", "title": "กรอบรอบก้อนคราบที่ไม่สมมาตร",
    "what": ("แบบเดียวกับ dark_ink_mask (มืดกว่าขาอื่นทุกมุม 90° และแดงกว่าปกติ) รวมกับสีที่ต่างจากขาอื่นทุกมุม 90° "
             "(ระยะ a*b* ≥ 16) · ปิดช่องเล็ก แยกก้อน เอาก้อนใหญ่สุด ถ้า ≥ 250 px คืนกรอบรอบก้อนนั้น"),
    "io": "รับ image, dl_min, da_min, dab_min, min_px, size · คืนกรอบ (พิกัดภาพเดิม) หรือ None",
    "why": ("v5 (H4 จาก Gemini Neon รอบ 3): สีเปื้อนที่ OWLv2 ให้คะแนนต่ำจนไม่ผ่านเกณฑ์ แต่ภาพเห็นคราบชัด "
            "· กรอบนี้ใช้แค่เลือกกรอบ OWLv2 (pick_owl) ไม่ถูกส่งคืน · train_0020 ตั้งตรงถูกแล้วทั้งสองชุด"),
    "lines": {at("nut_stain_bbox", "dl = np.min([_rot(L, c, ang) - L"): "มืดกว่าขาอื่นทุกขา (แบบ dark_ink_mask)",
              at("nut_stain_bbox", "stain = (dl > dl_min)"): "คราบหมึกเข้ม",
              at("nut_stain_bbox", "d_ab = np.min([np.hypot(a_ch - _rot(a_ch"): "สีต่างจากขาอื่นแค่ไหน (ค่าน้อยสุดของสามมุม)",
              at("nut_stain_bbox", "stain |= (d_ab > dab_min) & inner"): "หรือสีต่างจากขาอื่นทุกขา = คราบสี",
              at("nut_stain_bbox", "closed = cv2.morphologyEx("): "ปิดช่องเล็ก (Close 7×7) ให้คราบเป็นก้อนเดียว",
              at("nut_stain_bbox", "n, _, st, _ = cv2.connectedComponentsWithStats(closed)"): "แยกก้อน",
              at("nut_stain_bbox", "best = 1 + int(np.argmax("): "ก้อนที่ใหญ่สุด",
              at("nut_stain_bbox", "if st[best, cv2.CC_STAT_AREA] < min_px:"): "เล็กกว่า 250 px = ไม่ใช่คราบชัด",
              at("nut_stain_bbox", "return [x * kx, y * ky"): "กรอบรอบก้อนในพิกัดภาพเดิม (ใช้เลือกเท่านั้น)"}}
EXPL["_rule_stain_rescue"] = {
    "group": "rules", "title": "กู้สีเปื้อนจากก้อนคราบ",
    "what": ("ถ้ายังไม่มีกรอบสีเปื้อนผ่าน และมีก้อนคราบชัด → pick_owl เลือกกรอบ OWLv2 ที่ทับก้อนมากสุด "
             "รับเมื่อ IoU กับก้อน ≥ 0.375 และคะแนน OWLv2 ≥ 0.0125"),
    "io": "รับ by_class, detections, ev · แก้ by_class ในที่",
    "why": "v5: train_0020 (คราบสีที่ OWLv2 ให้คะแนนต่ำ) · กรอบที่ส่งคืนเป็นกรอบของ OWLv2 ตามพิกัดเดิม",
    "lines": {at("_rule_stain_rescue", "if not STAIN_MIN_PX or by_class.get"): "ปิดกฎ หรือมีกรอบสีเปื้อนอยู่แล้ว",
              at("_rule_stain_rescue", "sb = cached(nut_stain_bbox"): "กรอบรอบก้อนคราบของภาพนี้",
              at("_rule_stain_rescue", 'd = pick_owl(detections, sb, "metal_nut_color")'): "กรอบ OWLv2 ที่ทับก้อนมากสุด ติดป้ายสีเปื้อน",
              at("_rule_stain_rescue", "if d is not None and iou(d[\"box\"], sb) >= STAIN_PICK_IOU"): "ทับพอและคะแนนไม่ต่ำเกิน",
              at("_rule_stain_rescue", 'by_class["metal_nut_color"] = [d]'): "เก็บเป็นคำตอบสีเปื้อน"}}
EXPL["_bottle_polar_lab"] = {
    "group": "sym", "title": "คลี่ขวดเป็นพิกัดเชิงขั้ว (ค่าสี Lab)",
    "what": "แบบเดียวกับ _bottle_polar แต่คืนภาพ Lab ที่คลี่แล้ว (720 มุม × R) ไม่ใช่ความเบี่ยงเบน",
    "io": "รับ image, size · คืน (สเกลย่อ, จุดกลาง, R, ภาพ Lab เชิงขั้ว)",
    "why": "v5: วงแก้วสีส้มต้องดูค่าสีจริงในแต่ละมุม",
    "lines": {at("_bottle_polar_lab", "c = _refine_center"): "จุดกลางขวด: จุดที่หมุนแล้วทับตัวเองดีที่สุด",
              at("_bottle_polar_lab", "pol = cv2.warpPolar"): "คลี่เป็น 720 มุม × R รัศมี"}}
EXPL["bottle_amber_gap"] = {
    "group": "sym", "title": "วงแก้วสีส้มขาดกว้างกี่องศา",
    "what": ("ในแถบรัศมี 0.30–0.36 ของภาพ แต่ละมุมดูว่ายังมีพิกเซลแก้วสีส้ม (L > 37.5 และ (a*−128)+(b*−128) ≥ 15) ไหม "
             "· หาช่วงมุมที่ขาดต่อเนื่องยาวที่สุด (วนรอบได้)"),
    "io": "รับ image, r_band, amber_thr, l_min · คืน (องศาที่ขาด, mask 720 มุม, สเกล, จุดกลาง)",
    "why": ("v5 (H3 จาก Gemini Neon รอบ 3): คอขวดแตกใหญ่ทำให้วงแก้วสีส้มรอบนอกขาดเป็นช่วงกว้าง ขวดบิ่นเล็กแทบไม่ขาด "
            "· นับเป็นองศาจึงไม่ขึ้นกับการหมุนภาพ"),
    "lines": {at("bottle_amber_gap", "band = pol[:, r1:r2, :]"): "แถบรัศมีของวงแก้วสีส้ม",
              at("bottle_amber_gap", "warm = (band[..., 1] - 128.0)"): "ความอุ่นของสี (แดง + เหลือง)",
              at("bottle_amber_gap", "amber = np.where(band[..., 0] > l_min"): "แต่ละมุม: สีอุ่นที่สุดในแถบ (เฉพาะพิกเซลที่ไม่มืด)",
              at("bottle_amber_gap", "missing = amber < amber_thr"): "มุมที่ไม่มีแก้วสีส้ม",
              at("bottle_amber_gap", "k0 = int(np.argmin(missing))"): "เริ่มนับจากมุมที่ยังมีแก้ว ช่วงที่ขาดจะไม่ถูกตัดที่ 0°",
              at("bottle_amber_gap", "best = int(np.argmax(ends - starts))"): "ช่วงที่ขาดยาวที่สุด",
              at("bottle_amber_gap", "return float((ends[best] - starts[best]) * 0.5)"): "ความยาวเป็นองศา (ช่องละ 0.5°)"}}
EXPL["_pad_circular_mask"] = {
    "group": "box", "title": "ขยายช่วงมุมแบบวนรอบ",
    "what": "ขยาย mask 720 มุมออกทั้งสองข้าง ±pad องศา โดยปลายต่อกับต้น (0° = 360°)",
    "io": "รับ mask, pad_deg · คืน mask ที่ขยายแล้ว",
    "why": "ใช้ใน _rule_amber_prune: กรอบบิ่นที่อยู่ติดปลายรอยแตกใหญ่ก็ตัดด้วย",
    "lines": {at("_pad_circular_mask", "ext = np.concatenate((mask[-pad:]"): "ต่อปลายทั้งสองข้างให้วนรอบ",
              at("_pad_circular_mask", "return (cs[2 * pad + 1:]"): "มีมุมที่ขาดในหน้าต่าง ±pad = อยู่ในช่วง"}}
EXPL["_box_angle_bins"] = {
    "group": "box", "title": "กรอบครอบมุมไหนบ้าง",
    "what": "สุ่มจุด 15×15 ในกรอบ คำนวณมุมรอบจุดกลางขวด (0–719 ครึ่งองศา) · กรอบที่คลุมจุดกลางได้ทุกมุม",
    "io": "รับกรอบ, สเกล, จุดกลาง · คืนดัชนีมุม",
    "why": "ใช้ใน _rule_amber_prune เทียบกรอบกับช่วงมุมที่วงแก้วขาด",
    "lines": {at("_box_angle_bins", "if x1 <= c[0] <= x2 and y1 <= c[1] <= y2:"): "กรอบคลุมจุดกลาง = ทุกมุม",
              at("_box_angle_bins", "ang = (np.degrees(np.arctan2("): "มุมของแต่ละจุดในกรอบ"}}
EXPL["_rule_amber_prune"] = {
    "group": "rules", "title": "ตัดเศษปลายรอยแตกใหญ่ (วงแก้วสีส้ม)",
    "what": ("ถ้าเก็บ broken_large ไว้ และวงแก้วสีส้มขาด ≥ 77.5° → กรอบบิ่น/ปนเปื้อนที่อยู่ในช่วงมุมที่ขาด (±15°) "
             "คือเศษของรอยแตกเดียวกัน ตัดทิ้ง"),
    "io": "รับ by_class, ev · แก้ by_class ในที่",
    "why": "v5: ชุดหมุน train_0019 / 0062 / 0150 (กรอบบิ่นซ้อนบนคอขวดที่แตกใหญ่) · ภาพที่หัวหน้าทีมบอกว่า 'ถูกก่อนกลับด้าน'",
    "lines": {at("_rule_amber_prune", "if SHATTER_AMBER_DEG is None"): "ปิดกฎ หรือไม่มี broken_large",
              at("_rule_amber_prune", "if gap_deg < SHATTER_AMBER_DEG:"): "วงขาดไม่กว้างพอ = ไม่ยุ่ง",
              at("_rule_amber_prune", "arc = _pad_circular_mask(gap_mask, AMBER_PAD_DEG)"): "ช่วงมุมที่ขาด ขยาย ±15°",
              at("_rule_amber_prune", "kept = [d for d in by_class[cls] if not arc[_box_angle_bins"): "เก็บเฉพาะกรอบที่อยู่นอกช่วงนั้น"}}
notes("_rule_evidence", [
    ('ev["amber"] = cached(bottle_amber_gap', "v5: ขวด: วงแก้วสีส้มขาดกว้างแค่ไหน (คำนวณครั้งเดียวต่อภาพ)"),
])
notes("_rule_plausible", [
    ('if (c == "bottle_broken_large" and BL_WEAK_MAX is not None', "v5: broken_large คะแนนต่ำ (< 0.0185)"),
    ('and ev["amber"][0] < BL_AMBER_MIN_DEG):', "และวงแก้วสีส้มขาดไม่ถึง 37.5° = คอขวดยังดี"),
    ("return False                                    # วงแก้วสีส้มยังครบ", "ไม่ใช่คอขวดแตกใหญ่ ตัดทิ้ง (train_0059)"),
])
notes("my_filter", [
    ("_rule_stain_rescue(by_class, detections, ev)", "v5 (ขั้น 4.5): ยังไม่มีสีเปื้อน แต่มีก้อนคราบชัด เลือกกรอบ OWLv2 ที่ทับก้อน"),
    ("_rule_amber_prune(by_class, ev)", "v5: คอขวดแตกใหญ่ ตัดกรอบบิ่น/ปนเปื้อนที่อยู่ในช่วงวงแก้วที่ขาด"),
])

# ---------------------------------------------------------------- DINO-VII v6: bright line across the bottle shoulder
EXPL["bottle_shoulder_bridge"] = {
    "group": "sym", "title": "เส้นสว่างแคบพาดข้ามไหล่ขวด",
    "what": ("คลี่ขวดเป็นพิกัดเชิงขั้ว ดูแถบรัศมี 0.36–0.45 ของภาพ (ไหล่ขวดด้านนอก นอกวงแก้วสีส้ม) · พิกเซลที่สว่างกว่าค่ากลางของวงรัศมีนั้น "
             "เกิน 57.5 · เก็บเฉพาะช่วงมุมต่อเนื่องที่แคบ (≤ 27.5°) และพาดข้ามแถบอย่างน้อยครึ่งหนึ่ง แล้วม้วนกลับเป็นภาพ"),
    "io": "รับ image, r_band, dl_thr, max_deg, size · คืนแผนที่ 0/1 ขนาดภาพย่อ",
    "why": ("v6 (Gemini Neon รอบ 3): วัตถุแปลกปลอมที่พาดข้ามไหล่ขวดเห็นเป็นเส้นสว่างแคบตามแนวรัศมี ส่วนแสงสะท้อนปกติกว้างกว่า "
            "หรืออยู่ทุกมุม · นับตามมุมจึงไม่ขึ้นกับการหมุนภาพ · ชุดหมุน train_0048: ปากขวดบิ่นที่ทักผิดกลายเป็นสิ่งปนเปื้อนที่ถูก"),
    "lines": {at("bottle_shoulder_bridge", "s, c, R, pol = cached(_bottle_polar_lab"): "ขวดที่คลี่แล้ว (ใช้ร่วมกับกฎวงแก้วสีส้ม)",
              at("bottle_shoulder_bridge", "L_band = pol[:, r1:r2, 0]"): "ความสว่างในแถบไหล่ขวด (720 มุม × รัศมี)",
              at("bottle_shoulder_bridge", "med = np.median(L_band, axis=0"): "ค่ากลางของแต่ละวงรัศมี",
              at("bottle_shoulder_bridge", "bright = L_band > (med + dl_thr)"): "สว่างกว่าวงของตัวเองเกิน 57.5",
              at("bottle_shoulder_bridge", "ang_any = bright.any(axis=1)"): "มุมที่มีพิกเซลสว่าง",
              at("bottle_shoulder_bridge", "if not ang_any.any() or ang_any.all():"): "ไม่มีเลย หรือสว่างทุกมุม = ไม่ใช่เส้นแคบ",
              at("bottle_shoulder_bridge", "k0 = int(np.argmin(ang_any))"): "เริ่มนับจากมุมที่ไม่สว่าง ช่วงจะไม่ถูกตัดที่ 0°",
              at("bottle_shoulder_bridge", "if (en - st) <= max_bins and b_roll[st:en].any(axis=0).mean() >= 0.5:"):
                  "ช่วงแคบ ≤ 27.5° และพาดข้ามแถบรัศมีอย่างน้อยครึ่ง = เส้นที่พาดข้าม",
              at("bottle_shoulder_bridge", "cart = cv2.warpPolar(pol_mask"): "ม้วนกลับเป็นภาพปกติ (warpPolar ย้อนกลับ)",
              at("bottle_shoulder_bridge", "return (cart > 0.5).astype(np.float32)"): "แผนที่เส้นสว่าง 0/1"}}
EXPL["_rule_has_shoulder_bridge"] = {
    "group": "rules", "title": "กรอบปนเปื้อนมีเส้นพาดไหล่ขวดไหม",
    "what": "กรอบสิ่งปนเปื้อนคะแนน ≥ 0.0215 ที่มีพิกเซลเส้นสว่าง ≥ 21 (ที่ 384 px) และผิดปกติ (p90) ≥ 10",
    "io": "รับ d, ev, w, h · คืน True/False",
    "why": "ใช้สองที่: ผ่อนเกณฑ์สิ่งปนเปื้อน (_rule_need) และตัดกรอบบิ่นที่ทับกัน (_rule_shoulder_bridge)",
    "lines": {at("_rule_has_shoulder_bridge", "and d[\"score\"] >= CONTAM_SHLDR_LO"): "คะแนนไม่ต่ำกว่า 0.0215",
              at("_rule_has_shoulder_bridge", "_box_region(ev[\"shoulder\"], d[\"box\"], w, h).sum()"): "มีพิกเซลเส้นสว่างในกรอบพอ",
              at("_rule_has_shoulder_bridge", "box_anomaly(ev[\"anomaly\"], d[\"box\"], w, h) >= SHLDR_ANOM_MIN"): "และตรงนั้นผิดปกติชัด"}}
EXPL["_rule_shoulder_bridge"] = {
    "group": "rules", "title": "เส้นพาดไหล่ขวดตัดกรอบบิ่นที่ทับกัน",
    "what": ("ถ้ามีกรอบสิ่งปนเปื้อนที่มีเส้นพาดไหล่ขวด: กรอบบิ่นที่คะแนนต่ำกว่าเกณฑ์ ทับกรอบนั้น (IoU > 0.1) "
             "และคะแนน÷เกณฑ์ต่ำกว่าของสิ่งปนเปื้อน ถูกตัด"),
    "io": "รับ by_class, ev, w, h · แก้ by_class ในที่",
    "why": ("เกณฑ์ของสองแบบต่างกันมาก (บิ่น 0.176 · ปนเปื้อน 0.027) เทียบคะแนนดิบไม่ได้ จึงเทียบคะแนน÷เกณฑ์ · "
            "v6: ชุดหมุน 0.8823 → 0.8910 · float16 ชุดหมุน 0.8577 → 0.8662 · CV 0.8264 → 0.8313"),
    "lines": {at("_rule_shoulder_bridge", "contams = [d for d in by_class.get(\"bottle_contamination\""): "กรอบปนเปื้อนที่มีเส้นพาดไหล่ขวด",
              at("_rule_shoulder_bridge", "t_c, t_s = THRESHOLD"): "เกณฑ์ของสองแบบ ใช้หารคะแนน",
              at("_rule_shoulder_bridge", "if not (d_s[\"score\"] < t_s and any("): "กรอบบิ่นต่ำกว่าเกณฑ์ของตัวเอง",
              at("_rule_shoulder_bridge", "iou(d_c[\"box\"], d_s[\"box\"]) > ARB_IOU and d_c[\"score\"] / t_c > d_s[\"score\"] / t_s"):
                  "ทับกรอบปนเปื้อน และเด่นน้อยกว่าเมื่อเทียบกับเกณฑ์ = ตัด"}}
notes("_rule_evidence", [
    ('ev["shoulder"] = cached(bottle_shoulder_bridge', "v6: ขวดที่มีกรอบปนเปื้อน ≥ 0.0215: แผนที่เส้นสว่างพาดไหล่ขวด"),
])
notes("_rule_need", [
    ('if c == "bottle_contamination" and score < need and _rule_has_shoulder_bridge', "v6: สิ่งปนเปื้อนไม่ถึงเกณฑ์ แต่มีเส้นพาดไหล่ขวด"),
    ("need = CONTAM_SHLDR_LO", "ผ่อนเกณฑ์เหลือ 0.0215"),
])
notes("my_filter", [
    ("_rule_shoulder_bridge(by_class, ev, w, h)", "v6: เส้นพาดไหล่ขวดตัดกรอบบิ่นคะแนนต่ำที่ทับกรอบปนเปื้อน"),
])


if __name__ == "__main__":
    for fn in sorted(EXPL):
        for k in sorted(EXPL[fn]["lines"]):
            print(f"{fn:28s} {k:4d} {SRC[k - 1].strip()[:55]:55s} | {EXPL[fn]['lines'][k][:45]}")

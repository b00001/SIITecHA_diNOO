# Thai explanations for round1/dino_viii/script.py (line numbers = that file's line numbers).
# DINO-VIII = DINO-VII v6 + three rules from Gemini Neon round 4. Every note of explain_dino7.py is carried over through a
# line map; notes for new or changed lines are keyed by a code snippet (at()), so an edit of script.py fails loudly here.
import ast
import copy
from linemap import line_map, R1
from explain_dino7 import GROUPS, EXPL as _VII

OLD, NEW = R1 / "dino_vii" / "script.py", R1 / "dino_viii" / "script.py"
_M = line_map(OLD, NEW)
SRC = open(NEW, encoding="utf-8").read().splitlines()
_RANGE = {n.name: (n.lineno, n.end_lineno) for n in ast.walk(ast.parse("\n".join(SRC))) if isinstance(n, ast.FunctionDef)}


def at(func, snippet):
    a, b = _RANGE[func]
    hits = [k for k in range(a, b + 1) if snippet in SRC[k - 1]]
    assert len(hits) == 1, (func, snippet, hits)
    return hits[0]


EXPL = {}
for _f, _e in _VII.items():
    _e = copy.deepcopy(_e)
    _e["lines"] = {_M[k]: v for k, v in _e["lines"].items() if k in _M}   # notes on lines DINO-VIII rewrote are dropped
    EXPL[_f] = _e


def notes(func, pairs):
    EXPL[func]["lines"].update({at(func, s): t for s, t in pairs})


m = EXPL["my_filter"]
m["why"] = ("ระบบของผู้จัดเรียกฟังก์ชันนี้กับทุกภาพเมื่อกด Run ตั้งแต่ตั้งต้น (0.123) ถึง DINO-VIII "
            "(ชุดฝึก 0.915 · ภาพหมุน 0.917 · cross-validation 0.856 · GPU float16 0.903 / 0.892) · "
            "ทุกกรอบที่คืนเป็นกรอบของ OWLv2 ตามพิกัดเดิม OpenCV แค่ตัดสินว่าเก็บกรอบไหนและติดป้ายอะไร")
notes("my_filter", [
    ("_rule_liquid_bore(by_class, detections, ev, w, h)", "DINO-VIII (ขั้น 6.7): ขวดที่ไม่เหลือกรอบ ช่องกลางสว่างและอุ่นกว่าวงขอบปาก = มีของเหลว"),
    ("_rule_bent_exterior_fallback(by_class, detections, ev, w, h)", "DINO-VIII (ขั้น 7.7): น็อตที่ไม่เหลือกรอบ กู้ขางอที่ยื่นออกในร่องขา"),
])

# ---------------------------------------------------------------- 3. stain rescue: score first, then the best overlap
s = EXPL["_rule_stain_rescue"]
s["what"] = ("ถ้ายังไม่มีกรอบสีเปื้อนผ่าน และมีก้อนคราบชัด → คัดกรอบ OWLv2 ที่คะแนน ≥ 0.0125 ก่อน แล้วเลือกกรอบที่ IoU กับก้อนสูงสุด "
             "(เท่ากันเลือกคะแนนสูงกว่า) รับเมื่อ IoU ≥ 0.375 และติดป้ายสีเปื้อน")
s["why"] = ("v5: train_0020 · DINO-VIII: เดิมเลือกกรอบที่ทับก้อนมากสุดก่อนแล้วค่อยตรวจคะแนน กรอบคะแนนต่ำมากที่ทับพอดีจึงบังกรอบที่ใช้ได้ "
            "· ย้ายการตรวจคะแนนมาก่อน แก้ train_0122 บนชุดหมุน")
notes("_rule_stain_rescue", [
    ("cands = [g for g in detections if g[\"score\"] >= STAIN_MIN_SCORE]", "DINO-VIII: คัดกรอบที่คะแนนถึง 0.0125 ก่อน"),
    ("best = max(cands, key=lambda g: (iou(g[\"box\"], sb), g[\"score\"])", "แล้วเลือกกรอบที่ทับก้อนมากสุด (เท่ากันเอาคะแนนสูงกว่า)"),
    ("if best is not None and iou(best[\"box\"], sb) >= STAIN_PICK_IOU:", "ทับพอ (IoU ≥ 0.375)"),
    ("by_class[\"metal_nut_color\"] = [dict(best, label=\"metal_nut_color\")]", "เก็บกรอบ OWLv2 นั้น (พิกัดเดิม) ติดป้ายสีเปื้อน"),
])

# ---------------------------------------------------------------- 2. liquid-filled bottle
EXPL["bottle_bore_inversion"] = {
    "group": "sym", "title": "ช่องกลางขวดเทียบวงขอบปาก (ของเหลว)",
    "what": ("จากขวดที่คลี่เป็นพิกัดเชิงขั้ว: ช่องกลาง (รัศมี 0.02–0.15), วงขอบปากมืด (0.22–0.27), วงแก้วสีส้ม (0.30–0.36) · "
             "วัดช่องกลางสว่างกว่าวงขอบปากเท่าไร, อุ่นกว่าแค่ไหนเทียบความอุ่นของวงแก้วสีส้ม และความสว่างในช่องกลางเรียบแค่ไหน"),
    "io": "รับภาพ Lab เชิงขั้ว, R · คืน (ช่องกลางสว่างกว่าวงขอบปาก, อัตราความอุ่น, ส่วนเบี่ยงเบนมาตรฐาน L ในช่องกลาง)",
    "why": ("DINO-VIII (Gemini Neon รอบ 4): ขวดที่มีของเหลวเห็นช่องกลางสว่างและเป็นสีอุ่น ขวดปกติช่องกลางมืดกว่าขอบปาก "
            "· ค่ากลางตามวงรอบไม่ขึ้นกับการหมุนภาพ"),
    "lines": {at("bottle_bore_inversion", "bore = _band(0.02, 0.15)"): "ช่องกลางขวด",
              at("bottle_bore_inversion", "lip = _band(0.22, 0.27)"): "วงขอบปากที่มืด",
              at("bottle_bore_inversion", "amber = _band(0.30, 0.36)"): "วงแก้วสีส้มรอบนอก (ใช้เป็นระดับสีอุ่นอ้างอิง)",
              at("bottle_bore_inversion", "inv_dL = float(np.median(L_bore) - np.median(lip[..., 0]))"): "ช่องกลางสว่างกว่าวงขอบปากเท่าไร",
              at("bottle_bore_inversion", "std_bore = float(np.std(L_bore))"): "ความสว่างในช่องกลางกระจายแค่ไหน (แสงสะท้อนจะสูง)",
              at("bottle_bore_inversion", "warm_bore = "): "ช่องกลางอุ่นกว่าวงขอบปากเท่าไร (a* + b*)",
              at("bottle_bore_inversion", "warm_amber = "): "ความอุ่นของวงแก้วสีส้ม (p75) เป็นตัวหาร",
              at("bottle_bore_inversion", "warm_ratio = warm_bore / max(warm_amber, 15.0)"): "อุ่นแค่ไหนเทียบแก้วสีส้ม"}}
EXPL["_band"] = {
    "group": "base", "title": "แถบรัศมีของขวดที่คลี่แล้ว (ใน bottle_bore_inversion)",
    "what": "ตัดแถบรัศมี lo–hi (สัดส่วนของขนาดภาพ) จากภาพ Lab เชิงขั้ว ทุกมุม",
    "io": "รับ lo, hi · คืนส่วนของภาพเชิงขั้ว (720 มุม × รัศมีในช่วง × 3 ช่องสี)",
    "why": "ฟังก์ชันย่อยของ bottle_bore_inversion",
    "lines": {at("_band", "r1 = max(0, int(round(lo * 2 * R)))"): "รัศมีเริ่ม (พิกเซลในภาพย่อ)",
              at("_band", "return pol[:, r1:r2, :]"): "ทุกมุม ช่วงรัศมีนั้น"}}
EXPL["_rule_liquid_bore"] = {
    "group": "rules", "title": "ขวดที่ไม่เหลือกรอบ: มีของเหลว",
    "what": ("ขวดที่กฎอื่นไม่เหลือกรอบ: ถ้าช่องกลางสว่างกว่าวงขอบปาก ≥ 1, อุ่น ≥ 0.25 เท่าของวงแก้วสีส้ม และเรียบ (std ≤ 17) "
             "→ เก็บกรอบสิ่งปนเปื้อนของ OWLv2 คะแนน ≥ 0.0075 ที่คลุมกลางขวด (จุดกลางห่างกลางภาพ ≤ 0.06, พื้นที่ 12–28%, เกือบจัตุรัส)"),
    "io": "รับ by_class, detections, ev, w, h · แก้ by_class ในที่",
    "why": "DINO-VIII: train_0092 และ train_0064 (ทั้งสองชุด) ของเหลวเต็มขวดที่ OWLv2 ให้คะแนนต่ำมาก",
    "lines": {at("_rule_liquid_bore", "if LIQ_INV_DL is None or any(by_class.values()):"): "ปิดกฎ หรือมีกรอบอื่นแล้ว",
              at("_rule_liquid_bore", "inv_dL, warm_ratio, std_bore = bottle_bore_inversion(pol, R)"): "วัดช่องกลางเทียบวงขอบปาก",
              at("_rule_liquid_bore", "if inv_dL < LIQ_INV_DL or warm_ratio < LIQ_WARM_RATIO"): "ไม่สว่าง/ไม่อุ่น/ไม่เรียบพอ = ไม่ใช่ของเหลว",
              at("_rule_liquid_bore", "area = (bw * bh) / (w * h)"): "พื้นที่กรอบเทียบภาพ",
              at("_rule_liquid_bore", "r_center = np.hypot("): "จุดกลางกรอบห่างกลางภาพแค่ไหน",
              at("_rule_liquid_bore", "if r_center <= 0.06 and 0.12 <= area <= 0.28"): "กรอบคลุมกลางขวด ขนาดพอดี เกือบจัตุรัส",
              at("_rule_liquid_bore", "by_class[\"bottle_contamination\"] = [d]"): "เก็บกรอบ OWLv2 นั้นเป็นสิ่งปนเปื้อน"}}

# ---------------------------------------------------------------- 1. bent tab in the notch
EXPL["nut_exterior_map"] = {
    "group": "flip", "title": "พื้นที่นอกตัวน็อตและความสว่างเหนือพื้นหลัง",
    "what": ("ย่อเป็น 512 px · ตัวน็อตจาก Otsu (ถมเต็ม) · จุดกลางที่หมุน 90° แล้วทับตัวเอง · ความสว่างเหนือค่ากลางของขอบภาพ · "
             "พื้นที่นอกตัวน็อต = ห่างจากเงา Otsu เกินเคอร์เนลวงรี 15 px"),
    "io": "รับ image, k_margin, size · คืน (สเกล, จุดกลาง, ความสว่างเหนือพื้นหลัง, mask ตัวน็อต, mask นอกตัวน็อต)",
    "why": ("DINO-VIII: ขาที่งอออกนอกระนาบอยู่ในร่องระหว่างขา Otsu ตัดออกจากตัวน็อตเพราะเป็นเงา ทำให้หลักฐานรูปทรงไม่เห็น "
            "แต่ยังสว่างกว่าพื้นหลังสีดำ"),
    "lines": {at("nut_exterior_map", "filled_u8, _ = _fill_largest(_otsu(gray, 5))"): "ตัวน็อต (Otsu แล้วถมเส้นรอบรูปที่ใหญ่สุด)",
              at("nut_exterior_map", "c = _refine_center("): "จุดกลางที่หมุน 90° แล้วทับตัวเองดีที่สุด",
              at("nut_exterior_map", "bg_med = float(np.median(border))"): "ความสว่างพื้นหลัง (แถบขอบภาพ 8 px)",
              at("nut_exterior_map", "kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE"): "เคอร์เนลวงรี 15 px",
              at("nut_exterior_map", "ext_mask = cv2.dilate(filled_u8, kernel) == 0"): "นอกตัวน็อตที่ขยายแล้ว = ร่องและพื้นหลัง",
              at("nut_exterior_map", "return s, c, gb - bg_med"): "ความสว่างเหนือพื้นหลังทุกพิกเซล"}}
EXPL["_rule_bent_exterior_fallback"] = {
    "group": "rules", "title": "น็อตที่ไม่เหลือกรอบ: ขางอในร่องขา",
    "what": ("น็อตที่กฎอื่นไม่เหลือกรอบ: กรอบขางอของ OWLv2 คะแนน ≥ 0.033 ที่ผ่าน ok() (ส่วนในร่องสว่างกว่าพื้นหลังพอ "
             "และไม่สมมาตรเมื่อหมุน 90/180/270°) ถูกเก็บ · แล้วหากรอบที่สอง (คะแนน ≥ 0.0195) ที่ไม่ทับกรอบแรกและผ่าน ok() อีกกรอบ"),
    "io": "รับ by_class, detections, ev, w, h · แก้ by_class ในที่",
    "why": ("DINO-VIII (Gemini Neon รอบ 4): train_0090 ขางอสองขา (ได้สองกรอบทั้งภาพตั้งตรงและภาพหมุน) และ train_0055 "
            "ที่หลักฐานรูปทรงเดิมไม่เห็น · สมมาตรเทียบกับตัวเองที่หมุน จึงไม่ขึ้นกับการหมุนภาพ"),
    "lines": {at("_rule_bent_exterior_fallback", "if EXT_DELTA is None or any(by_class.values()):"): "ปิดกฎ หรือมีกรอบอื่นแล้ว",
              at("_rule_bent_exterior_fallback", "cands_first = sorted("): "กรอบขางอคะแนน ≥ 0.033 ที่ขนาด/ตำแหน่งเป็นไปได้",
              at("_rule_bent_exterior_fallback", "_, center_c, gray_above_bg, filled, ext_mask = cached(nut_exterior_map"): "แผนที่นอกตัวน็อต",
              at("_rule_bent_exterior_fallback", "bright_f = ((gray_above_bg > EXT_DELTA) & ext_mask)"): "ส่วนสว่างนอกตัวน็อต (สว่างกว่าพื้นหลังเกิน 40)",
              at("_rule_bent_exterior_fallback", "rot_bright = [_rot(bright_f, center_c, a, cv2.BORDER_CONSTANT)"): "ส่วนสว่างนั้นเมื่อหมุน 90/180/270°",
              at("_rule_bent_exterior_fallback", "first = next((d for d in cands_first if ok(d)), None)"): "กรอบแรกที่ผ่าน ok()",
              at("_rule_bent_exterior_fallback", "if iou(d[\"box\"], first[\"box\"]) >= EXT_SECOND_IOU"): "กรอบที่สองต้องไม่ทับกรอบแรก",
              at("_rule_bent_exterior_fallback", "kept.append(d)"): "ขางอขาที่สอง",
              at("_rule_bent_exterior_fallback", "by_class[\"metal_nut_bent\"] = kept"): "เก็บกรอบ OWLv2 ที่ผ่าน (พิกัดเดิม)"}}
EXPL["ok"] = {
    "group": "rules", "title": "กรอบนี้มีขางอในร่องไหม (ใน _rule_bent_exterior_fallback)",
    "what": ("กรอบต้องเป็นตัวน็อตไม่เกิน 45% · ส่วนนอกตัวน็อตในกรอบมีพิกเซลสว่าง ≥ 50 และ p95 ≥ 45 · "
             "เมื่อหมุน 90/180/270° อย่างน้อยสองมุมต้องแทบไม่มีส่วนสว่างตรงนั้น (< 15%)"),
    "io": "รับกรอบ d · คืน True/False",
    "why": "ร่องปกติเหมือนกันทุกขา ส่วนสว่างที่ไม่มีในมุมหมุนอื่นจึงเป็นขาที่งอ",
    "lines": {at("ok", "if box_mean(filled, d[\"box\"], w, h) > EXT_FILL_MAX:"): "กรอบเป็นตัวน็อตเกิน 45% = ไม่ใช่ขาในร่อง",
              at("ok", "e_sub = _box_region(ext_mask, d[\"box\"], w, h)"): "ส่วนนอกตัวน็อตในกรอบ",
              at("ok", "ext_px = int((g_sub > EXT_DELTA).sum())"): "พิกเซลสว่างในร่อง",
              at("ok", "if ext_px < EXT_MIN_PX or float(np.percentile(g_sub, 95)) < EXT_PEAK_MIN:"): "สว่างไม่พอ = ไม่มีขาในร่อง",
              at("ok", "return sum(int(_box_region(rb, d[\"box\"], w, h)[e_sub].sum()) < EXT_SYM_RATIO * ext_px"):
                  "มุมหมุนอย่างน้อยสองมุมไม่มีส่วนสว่างตรงนี้ = ไม่สมมาตร = ขางอ"}}

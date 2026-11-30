# Thai explanations for round1/dino_viii/script.py (line numbers = that file's line numbers).
# DINO-VIII = DINO-VII v6 + three rules from Gemini Neon round 4. Every note of explain_dino7.py is carried over through a
# line map; notes for new or changed lines are keyed by a code snippet (at()), so an edit of script.py fails loudly here.
import ast
import copy
from linemap import line_map, func_keys, R1
from explain_dino7 import GROUPS, EXPL as _VII

OLD, NEW = R1 / "dino_vii" / "script.py", R1 / "dino_viii" / "script.py"
_M = line_map(OLD, NEW)
SRC = open(NEW, encoding="utf-8").read().splitlines()
_RANGE = func_keys("\n".join(SRC))     # nested repeats are "<parent>.<name>"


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

# ================================================================ DINO-VIII v2 / v3 (Gemini Neon rounds 5-6)
m["why"] = ("ระบบของผู้จัดเรียกฟังก์ชันนี้กับทุกภาพเมื่อกด Run ตั้งแต่ตั้งต้น (0.123) ถึง DINO-VIII v3 "
            "(ชุดฝึก 0.948 · ภาพหมุน 0.944 · cross-validation 0.905 · GPU float16 0.946 / 0.942) · "
            "ทุกกรอบที่คืนเป็นกรอบของ OWLv2 ตามพิกัดเดิม OpenCV แค่ตัดสินว่าเก็บกรอบไหนและติดป้ายอะไร")
notes("my_filter", [
    ("_rule_wide_lip_crescent(by_class, detections, ev, w, h)", "v3 (ขั้น 6.45): รอยบิ่นเสี้ยวกว้างบนขอบปาก เลือกกรอบบิ่นที่ครอบช่วงมุมนั้น"),
    ("_rule_lip_fracture_fallback(by_class, detections, ev, w, h)", "v2 (ขั้น 6.8): ขวดที่ไม่เหลือกรอบ รอยบิ่นสีเข้มบนขอบปากมืด"),
    ("_rule_hole_hairline_rescue(by_class, detections, ev, w, h)", "v2 (ขั้น 7.1): เฮเซลนัทที่ไม่เหลือกรอบ รูเจาะที่มีรอยร้าวเส้นผมต่อออกไป"),
])
notes("_rule_scratch_line", [
    ("_rule_scratch_pair(by_class, detections, ev, w, h)", "v2: น็อตที่ยังไม่มีกรอบเลย ลองกู้คู่รอยขีดแนวเดียวกันแทน"),
])

# ---------------------------------------------------------------- rewritten lines of _rule_need / _rule_plausible
notes("_rule_need", [
    ("if score >= lo:", "คะแนนถึงเกณฑ์ต่ำของรอยแตก (0.21)"),
    ("if dm >= dark_min:", "เนื้อในมืด ≥ 10% ของกรอบ"),
    ("need = lo                               # v4", "รับที่เกณฑ์ต่ำ 0.21"),
    ("if score < need and CRACK_LOC_GATE_LO is not None", "v3 สะพานเกณฑ์: คะแนน ≥ 0.25 แต่ไม่ถึงเกณฑ์ปกติ 0.28"),
    ("if (dm >= (CRACK_DARK[2] if CRACK_DARK else 0.0)", "เนื้อในมืด ≥ 7% (เท่าที่รอยแตกกรอบใหญ่ต้องมี) และ"),
    ("d[\"box\"], w, h) >= CRACK_LOC_GATE_MIN):", "รอยแยก/โพรงมืดเฉพาะที่ ≥ 2%"),
    ("need = CRACK_LOC_GATE_LO", "ผ่านที่ 0.25 · train_0098 ใน float16 คะแนนตกใต้ 0.28 พอดี"),
    ("if c == \"hazelnut_hole\" and HOLE_SPOT_DELTA and HOLE_SPOT_LO is not None", "v2: รูเจาะคะแนน 0.2565 ขึ้นไปแต่ไม่ถึงเกณฑ์ปกติ"),
    ("max(0.0, x2 - x1) * max(0.0, y2 - y1) / (w * h) >= HOLE_SPOT_MIN_AREA", "กรอบไม่เล็กเกิน (≥ 0.65% ของภาพ) และ"),
    ("and _has_hole_spot(cached(hole_spots, ev[\"image\"], HOLE_SPOT_DELTA), d[\"box\"], *HOLE_SUPPRESS_SPOT)):",
     "มีจุดมืดกลมชัดแบบรูเจาะในกรอบ"),
    ("need = HOLE_SPOT_LO", "ผ่านที่ 0.2565 · ช่วยภาพที่ float16 ทำคะแนนรูเจาะตกเล็กน้อย (train_0041)"),
])
notes("_rule_plausible", [
    ("area = (x2 - x1) * (y2 - y1) / (w * h)", "พื้นที่กรอบเทียบภาพ"),
    ("if not lo <= area <= hi:", "ขนาดนอกช่วงที่เป็นไปได้ของแบบนี้"),
    ("r_center = np.hypot(cx / w - 0.5, cy / h - 0.5)", "ระยะจากกลางภาพถึงกลางกรอบ (ไม่เปลี่ยนเมื่อหมุนภาพ)"),
    ("if not r_lo <= r_center <= r_hi:", "อยู่นอกวงที่จุดเสียแบบนี้อยู่"),
    ("if (c == \"bottle_contamination\" and CONTAM_BORE_GRAD_MIN is not None", "v3: กรอบปนเปื้อนคะแนนต่ำ (< 0.046) กลางขวด กรอบเล็ก"),
    ("grad, inv_dL = cached(bottle_bore_grad", "ขอบคมในภาพ และช่องกลางสว่างกว่าวงขอบปากไหม"),
    ("if inv_dL < liq_thr:", "ไม่มีของเหลว (ช่องกลางมืด)"),
    ("g_p98 = float(np.percentile(g_sub, 98))", "ขอบคมที่สุดในกรอบ (p98)"),
    ("if box_anomaly(anom, d[\"box\"], w, h) < CONTAM_BORE_ANOM_MIN:", "ไม่มีขอบคม และสมมาตรรอบขวด"),
    ("return False                        # ช่องในขวดว่าง", "= เงาสะท้อนก้นขวด ไม่ใช่สิ่งปนเปื้อน (train_0076 ใน float16)"),
])

# ---------------------------------------------------------------- v2: hole with a hairline crack
EXPL["_hole_bh_map"] = {
    "group": "hazel", "title": "แผนที่รอยร้าวเส้นผม (black-hat)",
    "what": ("ที่ความละเอียดจริง: black-hat ของความสว่าง (มืดกว่ารอบข้างในเคอร์เนลเล็ก 7 px) บนเปลือกที่ไม่ใช่ขั้ว · "
             "ตัดสองระดับแบบ hysteresis: ก้อนที่มีจุดเกิน 21 อย่างน้อยหนึ่งจุด เก็บทั้งก้อนที่ระดับ 11.5"),
    "io": "รับ image, ขนาดเคอร์เนล, เกณฑ์สูง, เกณฑ์ต่ำ, ค่าขั้ว · คืน (L, เปลือก, ระดับต่ำ, ป้ายก้อน, ก้อนที่ผ่าน) หรือ None",
    "why": ("v2 (Gemini Neon รอบ 5): เฉลยรูเจาะวาดคลุมรอยร้าวเส้นผมรอบรู รอยร้าวบางมากจนต้องดูที่ความละเอียดจริง "
            "· v3 ปรับเกณฑ์เป็น 21 / 11.5"),
    "lines": {at("_hole_bh_map", "bh = cv2.morphologyEx(L8, cv2.MORPH_BLACKHAT, disk)"): "black-hat: มืดกว่ารอบข้าง (เส้นบาง)",
              at("_hole_bh_map", "low = (bh >= bh_low) & smooth"): "ระดับต่ำ 11.5 (ต่อเส้น)",
              at("_hole_bh_map", "high = (bh >= bh_high) & smooth"): "ระดับสูง 21 (จุดที่มั่นใจ)",
              at("_hole_bh_map", "low_br = cv2.dilate(low.astype(np.uint8), disk7)"): "ขยายเล็กน้อยให้เส้นที่ขาดต่อกัน",
              at("_hole_bh_map", "n, cc = cv2.connectedComponents(low_br)"): "แยกก้อน",
              at("_hole_bh_map", "valid[cc[high]] = True"): "เก็บเฉพาะก้อนที่มีจุดระดับสูง (hysteresis)"}}
EXPL["_trace_hole_hairline"] = {
    "group": "hazel", "title": "ลากรอยร้าวจากรูเจาะ",
    "what": ("รอบจุดรูเจาะ (cx, cy, r) ขยายวงออก · ก้อนรอยร้าวที่แตะวงนั้นทั้งก้อนคือรอยร้าวที่ต่อจากรู · "
             "วัดระยะที่ยื่นออกไกลสุด (ที่ 1024 px) ถ้าถึงขั้นต่ำคืนกรอบรวมรู + รอยร้าว"),
    "io": "รับข้อมูลจาก _hole_bh_map, cx, cy, r, ระยะขั้นต่ำ · คืน (ระยะที่ยื่น, กรอบอ้างอิง) หรือ (ระยะ, None)",
    "why": "กรอบที่ได้ใช้เลือกกรอบ OWLv2 เท่านั้น (_pick_ext) ไม่ถูกส่งคืน",
    "lines": {at("_trace_hole_hairline", "in_dil = (xx - cx) ** 2"): "วงรอบรูเจาะที่ขยายแล้ว",
              at("_trace_hole_hairline", "hits = np.unique(sub_cc[in_dil & valid[sub_cc]])"): "ก้อนรอยร้าวที่แตะวงรอบรู",
              at("_trace_hole_hairline", "ys, xs = np.nonzero(low & reached[cc])"): "ทุกพิกเซลของก้อนเหล่านั้น (ทั้งเส้น)",
              at("_trace_hole_hairline", "ext_px = float(np.sqrt("): "ยื่นออกจากรูไกลสุดเท่าไร (หน่วย 1024 px)",
              at("_trace_hole_hairline", "if ext_px < min_ext_px:"): "สั้นเกิน = ไม่ใช่รอยร้าวที่เฉลยวาดคลุม",
              at("_trace_hole_hairline", "bbox = ["): "กรอบอ้างอิงคลุมรู + รอยร้าว"}}
EXPL["hole_crack_ext_bbox"] = {
    "group": "hazel", "title": "กรอบรูเจาะรวมรอยร้าว (ทุกจุดรูเจาะ)",
    "what": "ทุกจุดมืดทรงกลมในภาพ (hole_spots) ลากรอยร้าวด้วย _trace_hole_hairline เก็บจุดที่ได้กรอบรวม",
    "io": "รับ image และค่าตั้ง · คืน list ของ (cx, cy, r, ความกลม, ความเต็ม, ระยะที่ยื่น, กรอบอ้างอิง)",
    "why": "คำนวณครั้งเดียวต่อภาพผ่าน cache",
    "lines": {at("hole_crack_ext_bbox", "bh_data = cached(_hole_bh_map"): "แผนที่รอยร้าวเส้นผมของภาพนี้",
              at("hole_crack_ext_bbox", "ext_px, bbox = _trace_hole_hairline("): "ลากรอยร้าวจากจุดนี้",
              at("hole_crack_ext_bbox", "out.append((cx, cy, r, circ, fill, ext_px, bbox))"): "จุดที่มีรอยร้าวยื่นพอ"}}
EXPL["_rule_hole_hairline_rescue"] = {
    "group": "rules", "title": "เฮเซลนัทที่ไม่เหลือกรอบ: รูเจาะกับรอยร้าวเส้นผม",
    "what": ("เฮเซลนัทที่กฎอื่นไม่เหลือกรอบ และมีกรอบรูเจาะคะแนน ≥ 0.17 ที่มีจุดมืดกลมชัด → ลากรอยร้าวจากจุดนั้น "
             "แล้วเลือกกรอบรูเจาะของ OWLv2 (คะแนน ≥ 0.018) ที่ IoU กับกรอบรู + รอยร้าว ≥ 0.375"),
    "io": "รับ by_class, detections, ev, w, h · แก้ by_class ในที่",
    "why": ("v2: train_0089 · กรอบรูเจาะที่ตรงตัวรูพอดีไม่ผ่าน IoU 0.3 กับเฉลยที่วาดคลุมรอยร้าว จึงเลือกกรอบ OWLv2 ที่ใหญ่กว่า"),
    "lines": {at("_rule_hole_hairline_rescue", "or any(by_class.values())):"): "ปิดกฎ หรือมีกรอบอื่นแล้ว",
              at("_rule_hole_hairline_rescue", "hole_cands = [d for d in detections if d[\"label\"] == \"hazelnut_hole\""): "กรอบรูเจาะคะแนน ≥ 0.018",
              at("_rule_hole_hairline_rescue", "if any(d[\"score\"] >= HOLE_SUPPRESS_SCORE and _has_hole_spot("): "มีรูเจาะที่ชัด (คะแนน + จุดมืดกลม)",
              at("_rule_hole_hairline_rescue", "ext_spots = cached(hole_crack_ext_bbox"): "จุดรูเจาะที่มีรอยร้าวยื่นออก",
              at("_rule_hole_hairline_rescue", "picked = _pick_ext(b_ext)"): "เลือกกรอบ OWLv2 ที่ตรงกับรู + รอยร้าว"}}
EXPL["_pick_ext"] = {
    "group": "box", "title": "เลือกกรอบรูเจาะที่ตรงกับรู + รอยร้าว (ใน _rule_hole_hairline_rescue)",
    "what": "กรอบรูเจาะของ OWLv2 ที่ IoU กับกรอบอ้างอิงสูงสุด (เท่ากันเอาคะแนนสูงกว่า) ถ้า IoU ≥ 0.375",
    "io": "รับกรอบอ้างอิง · คืนกรอบ OWLv2 หรือ None",
    "why": "กรอบอ้างอิงใช้เลือกเท่านั้น คำตอบเป็นกรอบ OWLv2 พิกัดเดิม",
    "lines": {at("_pick_ext", "best = max(hole_cands"): "กรอบที่ตรงที่สุด",
              at("_pick_ext", "return best if"): "ตรงพอ (IoU ≥ 0.375) จึงใช้"}}

# ---------------------------------------------------------------- v2: dark-lip chip / v3: wide lip crescent / v3: bore
EXPL["bottle_lip_fracture"] = {
    "group": "sym", "title": "รอยบิ่นบนขอบปากมืด (ตามมุม)",
    "what": ("จากขวดที่คลี่แล้ว แถบขอบปากมืด (รัศมี 0.17–0.25): ความต่างของ L และ b* ข้ามมุม ±4° → ยอดที่โดด (z) "
             "· รัศมีขอบช่องกลางขวดแต่ละมุม: ช่องที่เว้าออกด้านนอก = เนื้อแก้วหาย · คืนช่วงมุมรอบยอดและกรอบอ้างอิงของช่วงนั้น"),
    "io": "รับ image, รัศมีแถบ, ระยะก้าวมุม, L สูงสุดของช่องมืด · คืน (z สูงสุด, ระยะเว้า px, กรอบอ้างอิง, ช่วงมุม)",
    "why": "v2 (Gemini Neon รอบ 5): รอยบิ่นเล็กบนขอบปากมืดที่วงแก้วสีส้มยังครบ (train_0059, train_0095) · วัดตามมุม ไม่ขึ้นกับการหมุน",
    "lines": {at("bottle_lip_fracture", "dL = np.abs(np.roll(L_lip, -half, axis=0)"): "ความสว่างต่างกันข้ามมุม ±4°",
              at("bottle_lip_fracture", "g = np.percentile(dL + db, 90, axis=1)"): "ความคมของขอบตามมุม (p90 ในแถบ)",
              at("bottle_lip_fracture", "edge_z = (g - med_g) / mad_g"): "โดดกว่ามุมอื่นกี่ MAD",
              at("bottle_lip_fracture", "r_bore = np.where(has_above"): "รัศมีขอบช่องกลางขวดแต่ละมุม",
              at("bottle_lip_fracture", "dr_out = (rb_med - float(np.median(rb_med)))"): "ช่องกลางเว้าออกด้านนอกเท่าไร (px ที่ 512)",
              at("bottle_lip_fracture", "bore_excision_px = float(dr_out[idx].max())"): "เว้ามากสุดใกล้ยอด",
              at("bottle_lip_fracture", "sector_bbox = ["): "กรอบอ้างอิงของช่วงมุมนั้น (ใช้เลือกเท่านั้น)"}}
EXPL["_sector_bins_mask"] = {
    "group": "box", "title": "ช่วงมุมเป็นหน้ากาก 720 ช่อง",
    "what": "ช่วงมุม [θ1, θ2] (องศา วนรอบได้) → หน้ากาก 720 ช่อง ช่องละ 0.5°",
    "io": "รับมุมเริ่ม มุมจบ · คืน mask 720", "why": "ใช้ใน _rule_lip_fracture_fallback เทียบช่วงมุมกับกรอบ",
    "lines": {at("_sector_bins_mask", "if b1 <= b2:"): "ไม่ข้าม 0°",
              at("_sector_bins_mask", "mask[b1:] = True"): "ข้าม 0°: สองช่วง"}}
EXPL["_rule_lip_fracture_fallback"] = {
    "group": "rules", "title": "ขวดที่ไม่เหลือกรอบ: รอยบิ่นบนขอบปากมืด",
    "what": ("ขวดที่กฎอื่นไม่เหลือกรอบและวงแก้วสีส้มขาดไม่ถึง 37.5° · ถ้าขอบปากมียอด z ≥ 7.5 พร้อมช่องกลางเว้า ≥ 6 px "
             "(หรือ z ≥ 12 อย่างเดียว) → เลือกกรอบบิ่นของ OWLv2 (คะแนน ≥ 0.030, เล็ก) ที่ทับช่วงมุมนั้นมากสุด"),
    "io": "รับ by_class, detections, ev, w, h · แก้ by_class ในที่",
    "why": "v2: train_0059 (ภาพที่ v5 ตัด broken_large ที่ทักผิดแล้วแต่ยังพลาดรอยบิ่น)",
    "lines": {at("_rule_lip_fracture_fallback", "if LIP_EDGE_Z is None or any(by_class.values()):"): "ปิดกฎ หรือมีกรอบอื่นแล้ว",
              at("_rule_lip_fracture_fallback", "edge_z_max, bore_excision_px, sector_bbox, sector_theta_span = cached("): "วัดขอบปากของภาพนี้",
              at("_rule_lip_fracture_fallback", "triggered = (edge_z_max >= LIP_EDGE_Z"): "ยอดชัด + ช่องเว้า หรือยอดชัดมาก",
              at("_rule_lip_fracture_fallback", "ang_ov = inter / max(1, sec_n + len(bins) - inter)"): "กรอบทับช่วงมุมแค่ไหน",
              at("_rule_lip_fracture_fallback", "by_class[\"bottle_broken_small\"] = [best]"): "เก็บกรอบ OWLv2 ที่ตรงที่สุด"}}
EXPL["bottle_wide_crescent"] = {
    "group": "sym", "title": "รอยบิ่นเสี้ยวกว้างบนขอบปาก",
    "what": ("แถบรัศมี 0.23–0.31 (ขอบปากและร่องนอก): แต่ละมุมสว่างเกินระดับ p35 ของวงเฉลี่ยเท่าไร · มุมที่เกิน 14 = เสียหาย "
             "· ปิดช่องว่างเล็ก ≤ 6° แล้วหาช่วงต่อเนื่องที่ยาวสุด"),
    "io": "รับ image, แถบรัศมี, เกณฑ์, ช่องว่างที่ปิด · คืน (องศา, mask, ความสว่างสูงสุด, กรอบอ้างอิง, สเกล, จุดกลาง)",
    "why": "v3 (Gemini Neon รอบ 6): ปากขวดบิ่นกว้างที่เป็นเสี้ยวยาว แต่ไม่ขาดถึงวงแก้วสีส้ม (train_0121, train_0150)",
    "lines": {at("bottle_wide_crescent", "L_base = np.percentile(L_band, 35, axis=0"): "ระดับพื้นของแต่ละวงรัศมี (p35)",
              at("bottle_wide_crescent", "ex = np.mean(np.maximum(0.0, L_band - L_base), axis=1)"): "สว่างเกินพื้นเฉลี่ยแต่ละมุม",
              at("bottle_wide_crescent", "damaged = ex >= dl_min"): "มุมที่เสียหาย",
              at("bottle_wide_crescent", "closed = ~_pad_circular_mask(~_pad_circular_mask(damaged, half_deg), half_deg)"): "ปิดช่องว่างเล็ก (morphology ตามมุม)",
              at("bottle_wide_crescent", "best = int(np.argmax(ends - starts))"): "ช่วงที่ยาวที่สุด",
              at("bottle_wide_crescent", "arc_bbox = ["): "กรอบอ้างอิงของช่วงนั้น"}}
EXPL["_rule_wide_lip_crescent"] = {
    "group": "rules", "title": "ปากขวดบิ่นเสี้ยวกว้าง",
    "what": ("ขวดที่ว่างหรือมีแค่สิ่งปนเปื้อนแถวขอบ และวงแก้วสีส้มไม่ขาด · ถ้ารอยเสี้ยวกว้าง ≥ 65° มีแสงสะท้อนรอยแตก (L ≥ 140) "
             "→ เลือกกรอบบิ่นของ OWLv2 (คะแนน ≥ 0.0925, พื้นที่ 10–50%) ที่ครอบช่วงมุม ≥ 72.5% และตรงกรอบอ้างอิงที่สุด"),
    "io": "รับ by_class, detections, ev, w, h · แก้ by_class ในที่",
    "why": "v3: ปากขวดบิ่นที่ OWLv2 ให้กรอบ แต่กรอบอื่นหรือเกณฑ์ตัดทิ้ง · กรอบที่ส่งคืนเป็นกรอบ OWLv2",
    "lines": {at("_rule_wide_lip_crescent", "if active_cls != {\"bottle_contamination\"}:"): "มีกรอบแบบอื่นอยู่ = ไม่ยุ่ง",
              at("_rule_wide_lip_crescent", "arc_deg, arc_mask, arc_max_L, arc_bbox, s, c = cached("): "รอยเสี้ยวของภาพนี้",
              at("_rule_wide_lip_crescent", "if arc_deg < WIDE_ARC_MIN or arc_max_L < WIDE_GLINT_L:"): "แคบไป หรือไม่มีแสงสะท้อนรอยแตก",
              at("_rule_wide_lip_crescent", "arc_cov = float(arc_mask[bins].sum()) / arc_n"): "กรอบครอบช่วงมุมแค่ไหน",
              at("_rule_wide_lip_crescent", "by_class[\"bottle_broken_small\"] = [best]"): "แทนด้วยกรอบบิ่นของ OWLv2"}}
EXPL["bottle_bore_grad"] = {
    "group": "sym", "title": "ขอบคมในขวด (Scharr) และช่องกลาง",
    "what": "ขนาดเกรเดียนต์ของ L ด้วย Scharr ทั้งภาพ และค่าช่องกลางสว่างกว่าวงขอบปาก (จาก bottle_bore_inversion)",
    "io": "รับ image, size · คืน (แผนที่เกรเดียนต์, ช่องกลางสว่างกว่าวงขอบปาก)",
    "why": "v3: สิ่งปนเปื้อนจริงมีขอบคม เงาสะท้อนก้นขวดว่างเรียบ",
    "lines": {at("bottle_bore_grad", "gx = cv2.Scharr(L, cv2.CV_32F, 1, 0)"): "อนุพันธ์แนวนอน (Scharr)",
              at("bottle_bore_grad", "grad = np.hypot(gx, gy) / 16.0"): "ขนาดเกรเดียนต์",
              at("bottle_bore_grad", "return grad, bottle_bore_inversion(pol, R)[0]"): "พร้อมค่าช่องกลาง"}}

# ---------------------------------------------------------------- v2: collinear scratch pair
EXPL["_rule_scratch_pair"] = {
    "group": "rules", "title": "น็อตที่ไม่เหลือกรอบ: คู่รอยขีดแนวเดียวกัน",
    "what": ("น็อตที่ยังไม่มีกรอบเลย: กรอบรอยขีดใหญ่ (กรอบแม่) ที่ผิดปกติพอ ถ้ามีกรอบย่อย ≥ 2 กรอบข้างใน และคู่หนึ่งอยู่บน "
             "แถบเรียบแนวเดียวกัน (แถบในแนวทั้งสองกรอบ ≥ 18%) → เก็บคู่นั้นเป็นรอยขีดสองกรอบ"),
    "io": "รับ by_class, detections, ev, w, h · แก้ by_class ในที่",
    "why": "v2: train_0144 บนชุดหมุนใน float16 กรอบแม่ไม่ผ่านเกณฑ์ กฎกรอบที่ครอบกรอบย่อยจึงไม่ได้ทำงาน",
    "lines": {at("_rule_scratch_pair", "if LINE_PAIR_LO is None or not CONT_AREA or any(by_class.values()):"): "ปิดกฎ หรือมีกรอบแล้ว",
              at("_rule_scratch_pair", "if pa / img_area < CONT_AREA or not _rule_plausible(p, ev, w, h):"): "กรอบแม่ต้องใหญ่ (≥ 20.5%) และเป็นไปได้",
              at("_rule_scratch_pair", "if p_anom < LINE_PAIR_CONT_ANOM:"): "กรอบแม่ต้องผิดปกติพอ",
              at("_rule_scratch_pair", "children.append((idx, c))"): "กรอบย่อยที่อยู่ในกรอบแม่",
              at("_rule_scratch_pair", "if iou(c1[\"box\"], c2[\"box\"]) >= CONT_DISJOINT_IOU:"): "คู่ต้องแยกกัน",
              at("_rule_scratch_pair", "ln = get_line(idx_seed, seed[\"box\"])"): "แนวแถบจากกรอบหนึ่งของคู่",
              at("_rule_scratch_pair", "if s1 is not None and s2 is not None and s1 >= LINE_PAIR_SUP"): "ทั้งสองกรอบอยู่บนแนวเดียวกัน",
              at("_rule_scratch_pair", "by_class[\"metal_nut_scratch\"] = [c1, c2]"): "เก็บคู่กรอบ OWLv2"}}
EXPL["_rule_scratch_pair.area"] = {
    "group": "box", "title": "พื้นที่กรอบ (ใน _rule_scratch_pair)",
    "what": "กว้าง × สูงของกรอบ (ด้านติดลบนับเป็น 0)", "io": "รับกรอบ · คืนพื้นที่",
    "why": "ฟังก์ชันย่อยชื่อซ้ำกับใน _rule_drop_containers จึงแสดงชื่อเต็ม",
    "lines": {at("_rule_scratch_pair.area", "return max(0.0"): "กว้าง × สูง"}}
EXPL["_rule_scratch_pair.contain"] = {
    "group": "box", "title": "กรอบย่อยอยู่ในกรอบแม่แค่ไหน (ใน _rule_scratch_pair)",
    "what": "พื้นที่ส่วนที่ซ้อน ÷ พื้นที่กรอบย่อย", "io": "รับกรอบแม่ p, กรอบย่อย c · คืน 0–1",
    "why": "ฟังก์ชันย่อยชื่อซ้ำกับใน _rule_drop_containers จึงแสดงชื่อเต็ม",
    "lines": {at("_rule_scratch_pair.contain", "return (iw * ih / ca)"): "สัดส่วนของกรอบย่อยที่อยู่ในกรอบแม่"}}
EXPL["get_line"] = {
    "group": "sym", "title": "แนวแถบของกรอบ (เก็บไว้ใช้ซ้ำ)",
    "what": "แนวแถบเรียบของกรอบด้วย PCA แล้วปรับด้วยแถบทั้งเส้น (band_line + band_refine) คำนวณครั้งเดียวต่อกรอบ",
    "io": "รับลำดับกรอบ, กรอบ · คืนแนวเส้น หรือ None", "why": "ฟังก์ชันย่อยของ _rule_scratch_pair",
    "lines": {at("get_line", "ln = band_line(E, m, box, s, LINE_BAND_T, LINE_MIN_PX)"): "แนวจาก PCA",
              at("get_line", "ln = band_refine(E, m, ln, LINE_BAND_T, LINE_REFINE)"): "ปรับด้วยแถบทั้งเส้น"}}

# ================================================================ DINO-VIII v3 cleanup (1589f43): same outputs, simpler code
EXPL["find_print"]["io"] = "รับ image, mask เปลือก, white_frac · คืนบริเวณตัวพิมพ์ [x1, y1, x2, y2] หรือ None · ใช้เลือกกรอบ OWLv2 (pick_owl)"
notes("find_print", [("return [x + k // 2, y + k // 2", "บริเวณรอบกลุ่มที่ใหญ่สุด หดกลับเท่าที่ขยาย (ใช้เลือกเท่านั้น)")])
notes("my_filter", [('d = pick_owl(detections, p, "hazelnut_print")', "บริเวณพิกเซลขาวจาก OpenCV ใช้เลือกกรอบ OWLv2 ที่ทับมากสุด")])
w8 = EXPL["wbf_refine"]
w8["io"] = "รับกรอบที่เลือก d และ detections ทั้งหมด · คืนกรอบอ้างอิง [x1, y1, x2, y2] (ใช้เลือกเท่านั้น)"
notes("wbf_refine", [("return list(d[\"box\"])", "ไม่มีกรอบอื่นซ้อน: กรอบอ้างอิง = กรอบเดิม"),
                     ("return [sum(g[\"box\"][i] * g[\"score\"] for g in group) / wsum", "ค่าเฉลี่ยพิกัดถ่วงด้วยคะแนน = กรอบอ้างอิง")])
notes("_rule_finish", [("ref = wbf_refine(d, detections)", "รอยแตก: กรอบอ้างอิงจาก WBF (ใช้เลือกเท่านั้น)")])
notes("bottle_anomaly", [("h, w = _shrink(image, size).shape[:2]", "ขนาดภาพย่อ (ใช้ม้วนกลับ)"),
                         ("_, c, R, d = cached(_bottle_polar, image, size)", "ใช้ขวดที่คลี่แล้วและความเบี่ยงเบนจาก _bottle_polar (คำนวณครั้งเดียว)")])
notes("_bottle_polar", [("s, c, R, pol = cached(_bottle_polar_lab, image, size)", "ขวดที่คลี่เป็น Lab เชิงขั้ว (ใช้ร่วมกับกฎวงแก้วสีส้ม)")])

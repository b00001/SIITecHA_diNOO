"""SIITec Hackathon 2569 รอบคัดเลือก: ตัวกรองกรอบของ OWLv2
DINO-VIII (ต่อจาก DINO-VII v6): ทุกกรอบที่ส่งคืนเป็นกรอบของ OWLv2 ตามพิกัดเดิม (OpenCV แค่ตัดสินว่าเก็บกรอบไหน ติดป้ายอะไร)
  - น็อตคว่ำ / ตัวพิมพ์: OpenCV บอกว่ามีและอยู่ตรงไหน แล้วเลือกกรอบ OWLv2 ที่ทับบริเวณนั้นมากสุด (pick_owl)
  - ไม่เฉลี่ยหรือขยายกรอบ: กรอบ WBF (รอยแตก) และกรอบขยาย 1.45 เท่า (สิ่งปนเปื้อน) เป็นแค่กรอบอ้างอิง
    แล้วเลือกกรอบ OWLv2 ที่ IoU กับกรอบอ้างอิงสูงสุด (COVER)
  - รูเจาะต้องมีจุดมืดทรงกลมในกรอบ และรูเจาะที่ชัดตัดรอยแตกในภาพเดียวกัน (HOLE_*)
  - กรอบรอยขีดใหญ่ที่ครอบกรอบรอยขีดย่อย ≥ 2 กรอบ ถูกแทนด้วยกรอบย่อย (CONT_*)
  ชุดฝึก 0.8753 · ชุดหมุน 0.8549 · cross-validation 0.7774 (CPU float32) · กรอบนอก OWLv2 0 กรอบ
DINO-VI: DINO-V + กฎใหม่ 3 ข้อที่ไม่ขึ้นกับการหมุนภาพ (ดู NOTE.md)
  - รอยแตกกรอบใหญ่ต้องเห็นเนื้อในสีมืด (CRACK_DARK)
  - สีเปื้อน/รอยขีด ตรงนั้นต้องผิดปกติอย่างน้อยระดับหนึ่ง (ANOM_MIN)
  - ขางอยอมให้สีเปื้อน (YIELD_TO)
  ทุกกฎรับเมื่อชุดหมุนหรือชุดฝึกขึ้น และไม่มีชุดไหนรวมทั้ง cross-validation ลด

ระบบของผู้จัดเรียก my_filter(image, detections) ทีละภาพ
  image       ภาพ RGB ขนาดจริง (numpy H×W×3 uint8)
  detections  กรอบที่ OWLv2 เสนอ [{"label", "score", "box": [x1, y1, x2, y2]}, ...]
              มีเฉพาะแบบของชิ้นงานในภาพนั้น (น็อต / เฮเซลนัท / ขวด)
คืน list ของกรอบที่เก็บไว้ ในรูปแบบเดียวกัน ([] = ภาพปกติ)

ขั้นตอนใน my_filter
  1. น็อตคว่ำ: OWLv2 หาไม่ได้ จึงวัดความหยาบผิวด้วย OpenCV ถ้าคว่ำ คืนกรอบ OWLv2 ที่ทับตัวน็อตมากสุดแล้วจบ
  2. หลักฐานจากภาพ: พิกเซลสี + คราบหมึกเข้ม (น็อต, DARK_INK), แผนที่ความไม่สมมาตร, ขั้วผิวหยาบและเปลือก (เฮเซลนัท)
  3. ไล่กรอบจากคะแนนสูงไปต่ำ: ผ่านเกณฑ์ (หลักฐานช่วยลดเกณฑ์ได้) → ขนาด → ระยะจากกลางภาพ (รอยแตกกรอบใหญ่ต้องมีรอยแยก/โพรงมืดเฉพาะที่: CRACK_LOC_MIN)
     → อยู่บนเปลือก → ไม่อยู่บนขั้ว → (รูเจาะ) มีจุดมืดทรงกลม → เก็บไม่เกิน TOP_K กรอบต่อแบบ · รูเจาะที่มีจุดมืดทรงกลมชัดผ่านที่ HOLE_SPOT_LO (กันคะแนนตกใน float16)
  3.5 น็อต: กรอบรอยขีดใหญ่ที่ครอบกรอบย่อย ≥ 2 กรอบ แทนด้วยกรอบย่อย
  4. ตัวพิมพ์บนเฮเซลนัท: OpenCV หาพิกเซลขาว แล้วเลือกกรอบ OWLv2 ที่ทับบริเวณนั้นมากสุด
  4.5 สีเปื้อน: ไม่มีกรอบสีที่ผ่าน แต่มีก้อนคราบสี/หมึกชัด → คัดกรอบ OWLv2 ที่คะแนนถึงเกณฑ์ก่อน แล้วเลือกอันที่ทับก้อนนั้นมากสุด (STAIN_*, CHROMA_SYM_MIN)
  5. ขางอ: ต้องมีหลักฐานจากรูปทรงน็อต
  6. ขวด: เส้นสว่างแคบพาดข้ามไหล่ขวดด้านนอก (วัตถุแปลกปลอม) ผ่อนเกณฑ์ปนเปื้อนและตัดกรอบบิ่นคะแนนต่ำที่ทับกัน (CONTAM_SHLDR_LO, SHLDR_*) · กรอบต่างแบบที่ทับกัน เก็บอันที่คะแนนสูงกว่า
  6.45 ขวด: รอยบิ่นเสี้ยวพระจันทร์กว้างบนวงขอบปากและร่องนอก (r ∈ WIDE_LIP_R) → กู้กรอบปากขวดบิ่นและตัดกรอบปนเปื้อนขอบปาก (WIDE_*)
  6.5 ขวดที่ไม่เหลือกรอบ: คลี่ขอบเป็นพิกัดเชิงขั้ว ยอดความเบี่ยงเบนตามมุม (z) ชัด → กรอบ OWLv2 ปากขวดบิ่น (POLAR_TIER)
  6.6 ขวด: วงแก้วสีส้มขาดเป็นช่วงกว้างแค่ไหน แยก broken_large กับ broken_small และตัดกรอบที่ปลายรอยแตกใหญ่ (AMBER_*, BL_*, SHATTER_*)
  6.7 ขวดที่ไม่เหลือกรอบ: ช่องกลางขวดสว่างและอุ่นกว่าวงขอบปาก (ของเหลวขุ่นเต็มคอขวด) → กรอบ OWLv2 ปนเปื้อนที่คลุมช่องกลาง (LIQ_*)
  6.8 ขวดที่ไม่เหลือกรอบ: ขอบปากมืดมีรอยหักตามมุมชัดร่วมกับช่องในขวดเว้าออกด้านนอก → เลือกกรอบ OWLv2 ปากขวดบิ่นที่ตรงช่วงมุม (LIP_*, BORE_EXC_MIN)
  7. รูเจาะที่ชัดตัดรอยแตก แล้วแบบที่ทักผิดบ่อยยอมให้แบบที่แม่น (YIELD_TO)
  7.1 เฮเซลนัทที่ไม่เหลือกรอบ: รูเจาะชัดที่มีรอยแตกเส้นผมยื่นออก (black-hat ที่ 1024px) → กรอบ OWLv2 รูเจาะที่คลุมทั้งรูและรอย (HOLE_BH_*, HOLE_EXT_*)
  7.5 รอยขีด: กรอบรอยขีดที่มั่นใจ 1 กรอบ ลากแนวแถบเรียบ (PCA แล้วปรับด้วยแถบทั้งเส้น) รับกรอบ OWLv2 ที่อยู่แนวเดียวกัน
      น็อตที่ไม่เหลือกรอบ: กรอบรอยขีดสองกรอบที่อยู่แนวแถบเรียบเดียวกันในกรอบแม่ → เก็บทั้งคู่ (LINE_PAIR_*)
  7.7 น็อตที่ไม่เหลือกรอบ: กู้กรอบขางอที่ยื่นออกนอกเงาตัวน็อตในร่องระหว่างขา (EXT_*)
  8. เลือกกรอบ OWLv2 ที่คลุมจุดเสียกว่าด้วยกรอบอ้างอิง (COVER) โดยไม่แก้พิกัดกรอบ

ที่มาของทุกค่า: round1/EXPERIMENTS.md, v2–v5/EXPERIMENTS_v*.md, v6/NOTE.md, v7/NOTE.md, ALL_DATA.md,
               dino_v/NOTE.md, dino_vi/NOTE.md · DINO-VII/VIII: ไอเดียจาก Gemini 4 Neon (xhigh) วัดด้วย round1/tools/
"""
import numpy as np
import cv2


# =============================================================================
# ค่าตั้ง: ค่าที่ใช้จริงทั้งหมดอยู่ที่นี่ที่เดียว ไม่มีส่วนไหนเขียนทับภายหลัง
# =============================================================================
PARTS = ("metal_nut", "hazelnut", "bottle")
OPENCV_CLASSES = ("metal_nut_flip", "hazelnut_print")   # OpenCV ตัดสินว่ามีไหม แล้วเลือกกรอบ OWLv2 ที่ตรงที่สุด

# เกณฑ์คะแนน OWLv2 ของแต่ละแบบ (v5: จูนบนชุดฝึก + ชุดหมุน)
THRESHOLD = {
    "bottle_broken_large":  0.013,
    "bottle_broken_small":  0.176,
    "bottle_contamination": 0.027,
    "hazelnut_crack":       0.28,
    "hazelnut_cut":         0.28,
    "hazelnut_hole":        0.27,
    "metal_nut_bent":       0.03888,         # DINO-V: v5 × 0.8 (ชุดหมุน +0.0045)
    "metal_nut_color":      0.052,
    "metal_nut_scratch":    0.0762,
}
# v6: เกณฑ์ += k × ระดับคะแนนพื้นหลังของภาพ (มัธยฐานของกรอบแบบนั้นที่ไม่ใช่อันดับ 1)
#     DINO-V ไม่ใช้: ชุดฝึกขึ้นแต่ cross-validation ตก
STANDOUT = {}

# กฎสองชั้น (v3): คะแนนไม่ถึงเกณฑ์ แต่ ≥ เกณฑ์ต่ำ และตรงนั้นไม่สมมาตรชัด → รับ
#   แบบ: (เกณฑ์ต่ำ, ค่าผิดปกติขั้นต่ำ) · ค่าผิดปกติ = p90 ของแผนที่ในกรอบ โดย 1 = ระดับปกติของภาพนั้น
TWO_TIER = {
    "metal_nut_bent":      (0.01168, 6),        # DINO-V: v5 × 0.8 ตามเกณฑ์
    "metal_nut_color":     (0.0364, 11),
    "bottle_broken_small": (0.119, 10.1),
    "hazelnut_cut":        (0.196, 6),
}
# ขวดบิ่นในพิกัดเชิงขั้ว: ใช้เฉพาะภาพขวดที่กฎอื่นไม่เหลือกรอบเลย (ความเสียหายที่ z เห็นอาจเป็นแบบอื่น ถ้าภาพมีกรอบอื่นอยู่แล้ว)
#   คะแนน ≥ เกณฑ์ต่ำ และยอดความเบี่ยงเบนตามมุม z ≥ z_min → รับกรอบที่คะแนนสูงสุดหนึ่งกรอบ ({} = ปิด)
POLAR_TIER = {
    "bottle_broken_small": (0.055, 20.0),     # กลาง plateau: เกณฑ์ต่ำ 0.05–0.06 × z 18–22 (train เท่าเดิม, rot +0.0055)
}
ANOM_MASK_R = {"metal_nut": 0.5, "bottle": 0.48, "hazelnut": 0.5}   # รัศมีวงกลมที่เก็บไว้ในแผนที่
# DINO-VI: กรอบที่ตรงนั้นแทบไม่ต่างจากส่วนอื่นของชิ้นงานเลย (ค่าผิดปกติต่ำกว่านี้) ไม่ใช่จุดเสีย
#   สีเปื้อน: กรอบถูกต่ำสุด 3.9 / ทักผิด 1.0 · รอยขีด: กรอบถูกต่ำสุด 1.7 / ทักผิด 0.7 (ชุดฝึก + ชุดหมุน)
ANOM_MIN = {"metal_nut_color": 2.5, "metal_nut_scratch": 1.2}

# รอยแตก (v4): คะแนน ≥ เกณฑ์ต่ำ และในกรอบมีบริเวณมืดกว่าเปลือก (เนื้อในที่เผยออก) มากพอ → รับ
CRACK_GATE = (0.21, 0.1)    # (เกณฑ์ต่ำ, สัดส่วนมืดขั้นต่ำในกรอบ)
# DINO-VI: รอยแตกจริงเผยเนื้อในสีมืดเสมอ กรอบที่แทบไม่มีบริเวณมืด = เปลือกปกติ (ไม่ขึ้นกับการหมุน)
#   (พื้นที่กรอบที่แบ่ง, สัดส่วนมืดขั้นต่ำของกรอบเล็ก, ของกรอบใหญ่) · None = ไม่ใช้
CRACK_DARK = (0.3, 0.0, 0.07)
DARK_DELTA = 25             # มืดกว่าค่ากลางของเปลือกกี่หน่วย (L ใน Lab)
CRACK_LOC_MIN = 0.009       # รอยแตกกรอบใหญ่: สัดส่วนรอยแยก/โพรงมืดเฉพาะที่ขั้นต่ำ (None = ปิด)
LOC_DARK_DELTA = 23.5       # มืดกว่าผิวรอบข้าง (medianBlur 31 px) กี่หน่วย (L ใน Lab)
DEEP_DARK_DELTA = 48.0      # หรือมืดลึกกว่าค่ากลางเปลือกกี่หน่วย (ลึกกว่าเงาโค้งปกติ)
CRACK_LOC_GATE_LO = 0.25    # สะพานเกณฑ์รอยแตก (เห็นเนื้อเมล็ด): คะแนนขั้นต่ำเมื่อมีรอยแยกมืดเฉพาะที่ชัด (None = ปิด)
CRACK_LOC_GATE_MIN = 0.020  # สะพานเกณฑ์รอยแตก: สัดส่วนรอยแยก/โพรงมืดเฉพาะที่ขั้นต่ำในกรอบ

# สีเปื้อน (v2): กรอบที่มีพิกเซลสีจริงใช้เกณฑ์ต่ำลง
COLOR_S = 90                # ความอิ่มสี (S ใน HSV) เกินนี้ = มีสี (ผิวโลหะปกติ S ต่ำ)
COLOR_BOX_FRAC = 0.01       # สัดส่วนพิกเซลสีในกรอบ ที่ถือว่ากรอบมีสีจริง
COLOR_BOOST = 0.5           # กรอบที่มีสีจริงใช้เกณฑ์ × ค่านี้
DARK_INK_DL = 50.0          # คราบหมึกเข้ม: มืดกว่าขาอื่นทุกมุม 90° อย่างน้อยกี่หน่วย L
DARK_INK_DA = 8.0           # คราบหมึกเข้ม: ค่า a* สูงกว่าค่ากลางน็อตอย่างน้อยกี่หน่วย
DARK_INK_FRAC = 0.07        # คราบหมึกเข้ม: สัดส่วนพิกเซลหมึกในกรอบขั้นต่ำ (None = ปิด) · ทุกชุดเท่ากันที่ DL 35–55, FRAC 0.04–0.08 · CV ผ่านที่ DL ≥ 45 หรือ FRAC ≥ 0.06 → กลางช่วงที่ผ่านทุกด่าน
STAIN_MIN_PX = 250          # กู้สีเปื้อนด้วย pick_owl: พื้นที่ก้อนคราบขั้นต่ำที่ 512×512 (None = ปิด)
CHROMA_SYM_MIN = 16.0       # กู้สีเปื้อน: ระยะสี (a*, b*) เทียบขาอื่นทุกมุม 90° ขั้นต่ำ (None = ใช้เฉพาะคราบหมึกเข้ม)
STAIN_PICK_IOU = 0.375      # กู้สีเปื้อน: IoU ขั้นต่ำระหว่างกรอบ OWLv2 กับกรอบก้อนคราบ
STAIN_MIN_SCORE = 0.0125    # กู้สีเปื้อน: คะแนน OWLv2 ขั้นต่ำของกรอบที่เลือก

# ขนาดกรอบที่เป็นไปได้ (สัดส่วนพื้นที่ภาพ จากเฉลยชุดฝึก) · แบบที่ไม่ระบุใช้ (MIN_SIZE, MAX_SIZE)
MIN_SIZE, MAX_SIZE = 0.0005, 0.5
SIZE_RANGE = {
    "hazelnut_crack":       (0.025, 0.9),   # ขั้นต่ำ: กรอบจิ๋วคือรูเจาะ (ทักผิด)
    "bottle_broken_large":  (0.03, 0.9),
    "bottle_contamination": (0.03, 0.5),    # สิ่งปนเปื้อนจริงเล็กสุด 4%
    "metal_nut_color":      (0.01, 0.5),    # สีเปื้อนจริงเล็กสุด 1.6%
    "metal_nut_scratch":    (0.02, 0.5),    # รอยขีดเล็กสุด 2.6% · กรอบจิ๋วคือเงาหรือขอบขา
}
# ระยะจากกลางภาพถึงกลางกรอบ (หารด้วยขนาดภาพ) ไม่เปลี่ยนเมื่อหมุนหรือกลับด้านภาพ
RADIUS = {
    "bottle_broken_small": (0.12, 0.45),    # ขอบปากขวด
    "metal_nut_bent":      (0.18, 0.50),    # ขาน็อตอยู่วงนอก
    "metal_nut_color":     (0.0, 0.40),     # DINO-V: ไม่มีขั้นต่ำ (ชุดฝึก +0.0039, ชุดหมุน +0.0035)
    "metal_nut_scratch":   (0.12, 0.50),    # รูกลางน็อตไม่ใช่จุดเสีย
}
TOP_K = {"metal_nut_scratch": 2, "hazelnut_cut": 2}   # กรอบต่อแบบต่อภาพ (แบบอื่นเก็บ 1)
DUP_IOU = 0.3               # กรอบแบบเดียวกันที่ทับกรอบที่เก็บแล้วเกินนี้ = ซ้ำ

# เฮเซลนัท
CAP_CLASSES = ("hazelnut_crack", "hazelnut_cut", "hazelnut_hole")   # v7: ตัดกรอบที่อยู่บนขั้วผิวหยาบ
CAP_PARAMS = (5.5, 8.5, 18, 0.95)   # (เกณฑ์ผิวหยาบ, หยาบเฉลี่ยสูงสุด, std ความสว่างสูงสุด, ความอิ่มสีเทียบเปลือกสูงสุด)
CAP_MAX = 0.5               # กรอบอยู่บนขั้วเกินสัดส่วนนี้ = ผิวปกติ
PRINT_WHITE = 0.004         # สัดส่วนพิกเซลขาวบนเปลือกเกินนี้ = มีตัวพิมพ์ (print ≥ 0.71%, อื่นๆ ≤ 0.28%)
HOLE_SPOT_DELTA = 40        # รูเจาะ: มืดกว่าค่ากลางเปลือกกี่หน่วย (L ใน Lab) · None = ปิดกฎจุดมืดรูเจาะทั้งหมด
HOLE_RBOX_MIN = 0.16        # รูเจาะ: รัศมีจุดมืดเทียบด้านสั้นกรอบขั้นต่ำ
HOLE_FILL_MIN = 0.38        # รูเจาะ: ความเต็มวงกลม (A/πr²) ขั้นต่ำ · None = ไม่กรองใน _rule_plausible
HOLE_SUPPRESS_SCORE = 0.17  # รูเจาะตัดรอยแตก: คะแนนรูเจาะขั้นต่ำ · None = ไม่ตัดรอยแตก
HOLE_SUPPRESS_SPOT = (0.20, 0.38, 0.40)   # รูเจาะตัดรอยแตก: (r/box, ความกลม, fill) ขั้นต่ำของจุดมืด
HOLE_SPOT_LO = 0.2565       # รูเจาะมีจุดมืดทรงกลมชัด: คะแนนขั้นต่ำที่ยอมให้ผ่าน (None = ปิด)
HOLE_SPOT_MIN_AREA = 0.0065 # รูเจาะมีจุดมืดทรงกลมชัด: สัดส่วนพื้นที่กรอบขั้นต่ำ (กันกรอบรูพรุนจิ๋ว)
HOLE_BH_K = 7               # กู้รูเจาะ+รอยแตกร้าวเส้นผม (1024px): ขนาดเคอร์เนลวงกลม black-hat
HOLE_BH_HIGH = 22.0         # กู้รูเจาะ+รอยแตกร้าวเส้นผม: เกณฑ์ยอดสัน black-hat ขั้นสูง (หน่วย L)
HOLE_BH_LOW = 12.0          # กู้รูเจาะ+รอยแตกร้าวเส้นผม: เกณฑ์ต่อเนื่อง black-hat ขั้นต่ำ (หน่วย L)
HOLE_BRIDGE_K = 7          # กู้รูเจาะ+รอยแตกร้าวเส้นผม: ขนาดเคอร์เนลวงกลมเชื่อมรอยแตกเส้นผมขาดช่วง (7 = เดิม)
HOLE_SEED_BOX_PAD = 14.0    # กู้รูเจาะ+รอยแตกร้าวเส้นผม: ขยายกรอบรูเจาะเป็นจุดเริ่มลากรอยแตกที่ 1024px (None = ปิด, ใช้วงกลมเดิม)
HOLE_EXT_MIN_PX = 120       # กู้รูเจาะ+รอยแตกร้าวเส้นผม: ระยะยื่นของรอยแตกจากจุดรูเจาะที่ 1024px ขั้นต่ำ (None = ปิด)
HOLE_EXT_LO = 0.018         # กู้รูเจาะ+รอยแตกร้าวเส้นผม: คะแนน OWLv2 ขั้นต่ำของกรอบรูเจาะที่เลือก
HOLE_EXT_IOU = 0.40         # กู้รูเจาะ+รอยแตกร้าวเส้นผม: IoU ขั้นต่ำระหว่างกรอบ OWLv2 กับกรอบรวมรู+รอยแตก
HOLE_KERNEL_ANCHOR = True   # กู้รูเจาะ+รอยแตกร้าวเส้นผม: ยอมรับรูเจาะที่เห็นเนื้อเมล็ด (คะแนน ≥ 0.14 + ขอบครีมสว่าง) เป็นจุดเริ่มด้วย
HOLE_KERNEL_EXT_MIN = 150   # กู้รูเจาะ+รอยแตกร้าวเส้นผม (เนื้อเมล็ด): ระยะยื่นรอยแตกขั้นต่ำที่ 1024px
HOLE_KERNEL_ASPECT = 2.0    # กู้รูเจาะ+รอยแตกร้าวเส้นผม (เนื้อเมล็ด): อัตราส่วนกว้าง/ยาวสูงสุดของกรอบจุดเริ่ม (None = ไม่จำกัด)
HOLE_KERNEL_CRACK_MAX = 0.28 # กู้รูเจาะ+รอยแตกร้าวเส้นผม (เนื้อเมล็ด): งดกู้ถ้ามีกรอบรอยแตกคะแนนถึงค่านี้ (None = ไม่ตรวจ)

# น็อต
FLIP_TEXTURE = 3.35         # ผิวเรียบกว่านี้ = คว่ำ (วัดหลังปรับให้น็อตกว้าง NUT_SIZE px)
NUT_SIZE = 600              # v2: ปรับขนาดก่อนวัด ทนภาพย่อ/ขยาย 0.6–1.5 เท่า
SIL_LOW = 0.8               # v4: มีหลักฐานรูปทรง → กรอบขางอที่แตะหลักฐานผ่านได้ที่เกณฑ์ × ค่านี้
CONT_AREA = 0.205           # ตัดกรอบรอยขีดใหญ่ที่ครอบกรอบย่อย ≥ 2 กรอบ (พื้นที่ขั้นต่ำ · None = ปิด)
CONT_CHILD_FRAC = 0.40      # คะแนนกรอบย่อยขั้นต่ำเทียบคะแนนกรอบแม่ (ช่วงที่ได้ผล 0.38–0.42)
CONT_CHILD_AREA = 0.5       # พื้นที่กรอบย่อยสูงสุดเทียบพื้นที่กรอบแม่
CONT_CONTAIN = 0.75         # สัดส่วนพื้นที่กรอบย่อยที่ต้องอยู่ในกรอบแม่
CONT_DISJOINT_IOU = 0.2     # กรอบย่อยต้องทับกันน้อยกว่านี้จึงนับว่าแยกกัน
CONT_MAX_FILL = None        # สัดส่วนเนื้อโลหะสูงสุดในกรอบแม่ (None = ไม่จำกัด, เช่น 0.65 เพื่อกันรอยขีดใหญ่จริง)
LINE_SUP = 0.18             # รอยขีดแนวเดียวกัน: สัดส่วนแถบเรียบตามแนวกรอบแรกขั้นต่ำ (None = ปิด)
LINE_MULT = 0.60            # คะแนนขั้นต่ำของกรอบรอยขีดที่สอง (เทียบเกณฑ์ปกติ)
LINE_BAND_T = 2.0           # เกณฑ์ความเรียบผิวที่นับเป็นแถบรอยขีด (เทียบค่ากลางของน็อต)
LINE_REFINE = 20            # ปรับแนวเส้นด้วยแถบทั้งเส้น: หมุนหาได้ ±องศา (0 = ไม่ปรับ)
LINE_MIN_PX = 50            # พิกเซลแถบเรียบขั้นต่ำในกรอบแรกที่จะสร้างแนวเส้นได้
LINE_PAIR_LO = 0.038       # กู้คู่รอยขีดแนวเดียวกันในกรอบแม่ (น็อตว่าง): คะแนนขั้นต่ำกรอบย่อย (None = ปิด)
LINE_PAIR_CONT_LO = 0.038   # กู้คู่รอยขีดแนวเดียวกัน: คะแนนขั้นต่ำของกรอบแม่ (พื้นที่ ≥ CONT_AREA)
LINE_PAIR_CONT_ANOM = 1.5   # กู้คู่รอยขีดแนวเดียวกัน: ค่าผิดปกติขั้นต่ำของกรอบแม่
LINE_PAIR_SUP = 0.18        # กู้คู่รอยขีดแนวเดียวกัน: สัดส่วนแถบเรียบตามแนวเส้นขั้นต่ำของทั้งสองกรอบย่อย
EXT_K_MARGIN = 15           # กู้ขางอในร่องนอกตัวน็อต: ขนาดเคอร์เนลขยายเงา Otsu ที่ 512×512 (ตัดขอบขา)
EXT_DELTA = 40.0            # กู้ขางอในร่อง: สว่างกว่าพื้นหลังขอบภาพขั้นต่ำ (None = ปิดกฎนี้)
EXT_PEAK_MIN = 45.0         # กู้ขางอในร่อง: ค่า p95 ความสว่างเหนือพื้นหลังในส่วนร่องของกรอบขั้นต่ำ
EXT_MIN_PX = 50             # กู้ขางอในร่อง: พิกเซลสว่างในส่วนร่องของกรอบขั้นต่ำที่ 512×512
EXT_BENT_LO = 0.033         # กู้ขางอในร่อง: คะแนน OWLv2 ขั้นต่ำของกรอบแรก
EXT_SECOND_LO = 0.0195      # กู้ขางอในร่อง: คะแนน OWLv2 ขั้นต่ำของกรอบที่สองที่ไม่ทับกัน (None = เก็บเฉพาะกรอบแรก)
EXT_FILL_MAX = 0.45         # กู้ขางอในร่อง: สัดส่วนเงา Otsu สูงสุดในกรอบ (ยืนยันว่าอยู่ในร่องนอกขา)
EXT_SYM_RATIO = 0.15        # กู้ขางอในร่อง: มุมหมุน 90°/180°/270° อย่างน้อย 2 มุมต้องมีพิกเซลสว่างน้อยกว่าสัดส่วนนี้
EXT_SECOND_IOU = 0.1        # กู้ขางอในร่อง: IoU สูงสุดระหว่างกรอบที่สองกับกรอบแรก

# ขวด (v3): กรอบต่างแบบที่ทับกันเกิน ARB_IOU = จุดเสียเดียวกัน → เก็บอันคะแนนสูงกว่า
#           (ใช้กับน็อตและเฮเซลนัทแล้วคะแนนตก)
ARB_PARTS = ("bottle",)
ARB_IOU = 0.1
# ขวด: ความต่อเนื่องของวงแก้วสีส้มรอบนอก (แยกคอขวดแตกใหญ่กับขวดบิ่น และตัดกรอบปลายรอยแตก)
AMBER_R_BAND = (0.30, 0.36)     # ช่วงรัศมีวงแก้วสีส้มเทียบขนาดภาพ (None = ปิดกฎวงแก้วสีส้มทั้งหมด)
AMBER_THR = 15.0                # ค่าความอุ่นสี (a*−128)+(b*−128) ขั้นต่ำที่นับว่ายังมีแก้วสีส้ม
AMBER_L_MIN = 37.5              # ความสว่าง L ขั้นต่ำของพิกเซลแก้วสีส้ม
BL_WEAK_MAX = 0.0185            # broken_large คะแนนต่ำกว่านี้และวงสีส้มยังครบ → ปฏิเสธ (None = ปิดกฎ A)
BL_AMBER_MIN_DEG = 37.5         # ช่องว่างวงสีส้มขั้นต่ำ (องศา) ที่ยอมให้ broken_large คะแนนต่ำผ่าน
SHATTER_AMBER_DEG = 77.5        # ช่องว่างวงสีส้มขั้นต่ำ (องศา) ที่ตัดกรอบบิ่น/ปนเปื้อนปลายรอยแตก (None = ปิดกฎ B)
AMBER_PAD_DEG = 15.0            # ขยายช่วงมุมช่องว่างวงสีส้มทั้งสองข้าง (±องศา) สำหรับตัดกรอบปลายรอยแตก
# ขวด: เส้นสว่างแคบพาดข้ามไหล่ขวดด้านนอก (วัตถุแปลกปลอม) และเทียบคะแนนหารเกณฑ์กับกรอบบิ่นที่ทับกัน
CONTAM_SHLDR_LO = 0.0215        # ปนเปื้อนคะแนนต่ำสุดที่ยอมให้ผ่านเมื่อมีเส้นสว่างพาดข้ามไหล่ขวด (None = ปิดกฎนี้)
SHLDR_R_BAND = (0.36, 0.45)     # ช่วงรัศมีไหล่ขวดด้านนอกเทียบขนาดภาพ (นอกวงแก้วสีส้ม)
SHLDR_DL = 57.5                 # สว่างกว่าค่ากลางของวงรัศมีนั้นอย่างน้อยกี่หน่วย L
SHLDR_MAX_DEG = 27.5            # ความกว้างเชิงมุมสูงสุดของเส้นสว่าง (องศา · กันแสงสะท้อนกว้าง)
SHLDR_MIN_PX = 21               # พิกเซลเส้นสว่างขั้นต่ำในกรอบที่ขนาด 384×384
SHLDR_ANOM_MIN = 10.0           # ค่าผิดปกติขั้นต่ำในกรอบ (p90 ของแผนที่ความไม่สมมาตร)
# ขวด: ของเหลวขุ่นเต็มช่องกลางขวด (ช่องกลางสว่างกว่าวงขอบปากมืด สม่ำเสมอ และมีสีอุ่นเทียบวงแก้วสีส้ม)
LIQ_INV_DL = 1.0                # ช่องกลางสว่างกว่าวงขอบปากมืดอย่างน้อยกี่หน่วย L (None = ปิดกฎนี้)
LIQ_WARM_RATIO = 0.25           # ความอุ่นสีช่องกลางเทียบวงแก้วสีส้มรอบนอกขั้นต่ำ
LIQ_STD_MAX = 17.0              # ส่วนเบี่ยงเบนมาตรฐาน L ในช่องกลางสูงสุด (กันแสงสะท้อนเศษแก้ว/ลวด)
LIQ_SCORE_LO = 0.0075           # คะแนน OWLv2 ขั้นต่ำของกรอบปนเปื้อนที่คลุมช่องกลางขวด
# ขวด: รอยบิ่นสีเข้มบนวงขอบปากมืด (อนุพันธ์ตามมุม G_θ + ขอบช่องในขวดเว้าออก ΔR_out + เลือกกรอบตามช่วงมุม)
LIP_EDGE_Z = 7.5                # ยอดความต่างตามมุม (z-score) ขั้นต่ำเมื่อมีรอยเว้าช่องในขวด (None = ปิดกฎนี้)
BORE_EXC_MIN = 6.0              # รอยเว้าขอบช่องในขวดออกด้านนอกขั้นต่ำ (พิกเซลที่ขนาด 512×512)
LIP_EDGE_STRONG = 12.0          # ยอดความต่างตามมุม (z-score) ที่ชัดพอโดยไม่ต้องพึ่งรอยเว้าช่องในขวด (None = ต้องมีทั้งคู่)
LIP_CHIP_LO = 0.030             # คะแนน OWLv2 ขั้นต่ำของกรอบปากขวดบิ่นที่เลือก
LIP_CHIP_IOU = 0.25             # IoU ขั้นต่ำระหว่างกรอบ OWLv2 กับกรอบช่วงมุมรอยบิ่น
LIP_R_BAND = (0.17, 0.25)       # ช่วงรัศมีวงขอบปากมืดเทียบขนาดภาพ
LIP_DTHETA_DEG = 4.0            # ระยะก้าวเชิงมุม (องศา) สำหรับคำนวณอนุพันธ์ตามมุม
LIP_BORE_L_MAX = 40.0           # เกณฑ์ความสว่าง L สูงสุดของช่องมืดกลางขวด สำหรับหาเส้นขอบช่องในขวด
# ขวด: รอยบิ่นเสี้ยวพระจันทร์กว้างบนวงขอบปากและร่องนอก (เทียบฐาน p35 ของส่วนที่สมบูรณ์)
WIDE_ARC_MIN = 70.0             # ความกว้างเชิงมุมขั้นต่ำของรอยบิ่นเสี้ยวกว้าง (องศา · None = ปิดกฎนี้)
WIDE_LIP_R = (0.23, 0.31)       # ช่วงรัศมีวงขอบปากและร่องนอกเทียบขนาดภาพ
WIDE_DL_MIN = 13.0              # ความสว่างเฉลี่ยเหนือฐาน p35 ขั้นต่ำ (หน่วย L)
WIDE_GLINT_L = 140.0            # ความสว่างสูงสุดของแสงสะท้อนรอยแตกในช่วงมุมขั้นต่ำ (หน่วย L)
WIDE_BS_LO = 0.0925             # คะแนน OWLv2 ขั้นต่ำของกรอบปากขวดบิ่นที่เลือก
WIDE_ARC_COV = 0.725            # สัดส่วนช่วงมุมรอยบิ่นที่กรอบต้องครอบคลุมขั้นต่ำ
WIDE_CLOSE_DEG = 6.0            # ปิดช่องว่างเล็กๆ ในช่วงมุมรอยบิ่นแบบวนรอบ (องศา)
WIDE_AREA_RANGE = (0.10, 0.50)  # ช่วงสัดส่วนพื้นที่กรอบปากขวดบิ่นที่ยอมรับ (ยกเว้นเกณฑ์ RADIUS r_lo)
WIDE_CONTAM_R_MIN = 0.10        # ระยะจากกลางภาพขั้นต่ำของกรอบปนเปื้อนที่ยอมให้กฎนี้ทำงานทับได้
# ขวด: กรองกรอบปนเปื้อนคะแนนต่ำกลางช่องในขวดที่ว่าง เรียบ และสมมาตร (กันเงาสะท้อนก้นขวดนอกระยะโฟกัส)
CONTAM_BORE_GRAD_MIN = 10.0     # เกรเดียนต์ความสว่าง L (p98 ของ Scharr) ขั้นต่ำในกรอบกลางช่องขวด (None = ปิดกฎนี้)
CONTAM_BORE_ANOM_MIN = 4.5      # ค่าความไม่สมมาตร (p90) ขั้นต่ำในกรอบกลางช่องขวด (ต้องต่ำทั้งคู่จึงตัดทิ้ง)
CONTAM_BORE_HI = 0.046          # คะแนน OWLv2 สูงสุดที่เข้าเกณฑ์ตรวจสอบกรอบกลางช่องขวด

# แบบที่ทักผิดบ่อย ถูกตัดทิ้งเมื่อในภาพเดียวกันเจอแบบที่แม่นแล้ว (v2)
YIELD_TO = {
    "hazelnut_crack":       ["hazelnut_print", "hazelnut_hole", "hazelnut_cut"],
    "metal_nut_scratch":    ["metal_nut_bent", "metal_nut_color"],
    "bottle_contamination": ["bottle_broken_small"],   # ไม่ยอม broken_large (ทักผิดบนภาพสิ่งปนเปื้อนบ่อย)
    "metal_nut_bent":       ["metal_nut_color"],       # DINO-VI: บนภาพสีเปื้อน OWLv2 ทักขางอข้างคราบสี
}

# เลือกกรอบก่อนส่งคืน (DINO-VII): กรอบอ้างอิงใช้เลือกกรอบ OWLv2 เท่านั้น ไม่ถูกส่งคืน
WBF_IOU = 0.1               # กรอบอ้างอิง WBF: เฉลี่ยกรอบที่ซ้อนกันเกินนี้ (ผู้จัดตัดกรอบที่ซ้อนกันเกิน 0.3 ไปก่อนแล้ว)
WBF_MIN = 0.5               # เฉพาะกรอบที่คะแนน ≥ ค่านี้ × คะแนนกรอบที่เลือก
PICK_MIN_IOU = 0.0         # กรอบ OWLv2 ที่เลือกแทนบริเวณจาก OpenCV ต้องทับอย่างน้อยเท่านี้
COVER_SCALE = {"bottle_contamination": 1.45}   # ขยายเป็นกรอบอ้างอิงเพื่อเลือกกรอบ OWLv2 ที่คลุมกว่า (ได้ผล 1.4–1.5 · ขางอไม่มีผล)
COVER_WBF = ("hazelnut_crack",)   # ใช้ WBF เป็นกรอบอ้างอิงเพื่อเลือกกรอบ OWLv2 ที่คลุมกว่า
COVER_GAIN = 0.0            # กรอบใหม่ต้องมี IoU กับกรอบอ้างอิงสูงกว่ากรอบเดิมอย่างน้อยเท่านี้
COVER_MIN_SCORE = 0.0       # รับเฉพาะกรอบ OWLv2 ที่มีคะแนน ≥ ค่านี้ × คะแนนกรอบเดิม


# =============================================================================
# เครื่องมือพื้นฐาน
# =============================================================================
def part_of(label):
    """ชื่อชิ้นงานของแบบ เช่น metal_nut_bent → metal_nut"""
    return next((p for p in PARTS if label.startswith(p + "_")), "")


def iou(a, b):
    """IoU ของกรอบ [x1, y1, x2, y2] สองกรอบ (0 = ไม่ทับ, 1 = ทับสนิท)"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _shrink(image, size):
    """ย่อภาพให้ด้านยาวเท่ากับ size"""
    s = size / max(image.shape[:2])
    return cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def _otsu(gray, blur):
    """แยกชิ้นงานสว่างจากพื้นหลังมืด: เบลอ blur×blur แล้วให้ Otsu เลือกเส้นแบ่งเอง"""
    _, m = cv2.threshold(cv2.GaussianBlur(gray, (blur, blur), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return m


def _fill_largest(m):
    """ถมเส้นรอบรูปที่ใหญ่ที่สุดของ mask → (mask ทึบ, เส้นรอบรูป) · ไม่มีเส้นเลย → (mask ว่าง, None)"""
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    if not cs:
        return filled, None
    big = max(cs, key=cv2.contourArea)
    cv2.drawContours(filled, [big], -1, 255, -1)
    return filled, big


def _centroid(mask):
    """จุดถ่วงของ mask (mask ว่าง → กลางภาพ)"""
    M = cv2.moments(mask, True)
    if M["m00"] == 0:
        return np.array([mask.shape[1] / 2, mask.shape[0] / 2])
    return np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])


def _box_region(arr, box, W, H):
    """ส่วนของแผนที่ (ขนาดใดก็ได้) ที่ตรงกับกรอบในพิกัดภาพเดิม W×H"""
    mh, mw = arr.shape[:2]
    x1, y1, x2, y2 = box
    return arr[max(0, int(y1 * mh / H)):int(y2 * mh / H) + 1, max(0, int(x1 * mw / W)):int(x2 * mw / W) + 1]


def box_mean(arr, box, W, H):
    """ค่าเฉลี่ยของแผนที่ในกรอบ (mask 0/1 → สัดส่วนพื้นที่กรอบที่อยู่บน mask)"""
    a = _box_region(arr, box, W, H)
    return float(a.mean()) if a.size else 0.0


def box_anomaly(arr, box, W, H):
    """เปอร์เซ็นไทล์ที่ 90 ของแผนที่ในกรอบ (จุดเสียมักเล็กกว่ากรอบ ค่าเฉลี่ยจะจางไป)"""
    a = _box_region(arr, box, W, H)
    return float(np.percentile(a, 90)) if a.size else 0.0


def _rot(img, c, ang, border=cv2.BORDER_REPLICATE):
    """หมุนภาพรอบจุด c เป็นมุม ang องศา"""
    R = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, 1.0)
    return cv2.warpAffine(img, R, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=border)


def _refine_center(g, c, mask, ang, steps):
    """ขยับจุดศูนย์กลางทีละ step ใน 4 ทิศ จนหมุน ang องศาแล้วภาพทับตัวเองดีที่สุด (ใน mask)"""
    def cost(cc):
        return float(np.abs(g - _rot(g, cc, ang))[mask].mean())
    cur = cost(c)
    for s in steps:
        improved = True
        while improved:
            improved = False
            for dx, dy in ((s, 0), (-s, 0), (0, s), (0, -s)):
                v = cost(c + [dx, dy])
                if v < cur:
                    cur, c, improved = v, c + [dx, dy], True
    return c


# =============================================================================
# หลักฐานจากภาพด้วย OpenCV: ผลขึ้นกับภาพอย่างเดียว จึงเก็บใน cache ได้
# กติกา: ค่าที่มีผลกับผลลัพธ์ต้องรับเป็นพารามิเตอร์ ห้ามอ่านค่าตั้งด้านบนเอง (ไม่งั้น cache จะคืนผลเก่า)
# =============================================================================
def object_mask(image):
    """น็อต: แยกจากพื้นหลังมืดด้วย Otsu แล้วปิดช่องเล็ก → (mask, กรอบรอบชิ้นงาน)"""
    m = cv2.morphologyEx(_otsu(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), 9), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    _, big = _fill_largest(m)
    if big is None:
        return m, [0, 0, image.shape[1], image.shape[0]]
    x, y, w, h = cv2.boundingRect(big)
    return m, [x, y, x + w, y + h]


def nut_texture(image, mask):
    """ความหยาบผิว = ค่าเฉลี่ยของ |ภาพ − ภาพเบลอ| ในตัวน็อต (หดขอบ 25 px ไม่ให้ขอบปน)"""
    g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    inner = cv2.erode(mask, np.ones((25, 25), np.uint8)) > 0
    if not inner.any():
        return float("inf")          # หาน็อตไม่เจอ → ไม่นับว่าคว่ำ
    hf = np.abs(g - cv2.GaussianBlur(g, (0, 0), 3))
    return float(hf[inner].mean())


def _flip_info(image, nut_size):
    """ความหยาบผิวหลังปรับให้น็อตกว้าง nut_size px + กรอบรอบน็อต (พิกัดภาพเดิม)"""
    mask, box = object_mask(image)
    s = nut_size / max(box[2] - box[0], box[3] - box[1])
    img = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    msk = cv2.resize(mask, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    return nut_texture(img, msk), box


def is_flipped(image):
    """น็อตคว่ำไหม (ด้านหลังเรียบกว่าด้านหน้าชัดเจน) → (True/False, กรอบรอบน็อต)"""
    texture, box = cached(_flip_info, image, NUT_SIZE)
    return texture < FLIP_TEXTURE, box


def colour_pixels(image, mask, s_min):
    """พิกเซลที่มีสี (S > s_min และไม่มืด) บนน็อต หดขอบ 9 px"""
    inner = cv2.erode(mask, np.ones((9, 9), np.uint8)) > 0
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    return (hsv[..., 1] > s_min) & (hsv[..., 2] > 40) & inner


def _colour(image, s_min):
    return colour_pixels(image, object_mask(image)[0], s_min)


def colour_in_box(col, box):
    """สัดส่วนพิกเซลสีในกรอบ (col มีขนาดเท่าภาพ)"""
    x1, y1, x2, y2 = [int(v) for v in box]
    return float(col[max(0, y1):y2, max(0, x1):x2].mean()) if x2 > x1 and y2 > y1 else 0.0


def _expand_box(b, pad, w, h):
    """ขยายกรอบรอบทุกด้านเพิ่ม pad พิกเซล ให้อยู่ในขอบภาพ w×h"""
    return [max(0.0, b[0] - pad), max(0.0, b[1] - pad), min(float(w), b[2] + pad), min(float(h), b[3] + pad)]


def shell_mask(image, diff=25):
    """เฮเซลนัท: พิกเซลที่สีต่างจากพื้นหลัง (ค่ากลางของแถบขอบภาพ 8 px) เกิน diff แล้วถมเส้นรอบรูปที่ใหญ่สุด
    (ไม่ใช้ Otsu เพราะตัวพิมพ์สีขาวดึงเส้นแบ่งขึ้นจนเปลือกกลายเป็นพื้นหลัง)"""
    b = cv2.GaussianBlur(image, (9, 9), 0).astype(np.int16)
    border = np.concatenate([b[:8].reshape(-1, 3), b[-8:].reshape(-1, 3),
                             b[:, :8].reshape(-1, 3), b[:, -8:].reshape(-1, 3)])
    m = (np.abs(b - np.median(border, 0)).max(-1) > diff).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return _fill_largest(m)[0]


def find_print(image, shell, white_frac):
    """ตัวพิมพ์ = พิกเซลขาว (S < 60, V > 170) บนเปลือกเกิน white_frac → กรอบรอบกลุ่มที่ใหญ่สุด หรือ None"""
    inner = cv2.erode(shell, np.ones((15, 15), np.uint8)) > 0
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    white = ((hsv[..., 1] < 60) & (hsv[..., 2] > 170) & inner).astype(np.uint8) * 255
    frac = (white > 0).sum() / max(1, inner.sum())
    if frac < white_frac:
        return None
    k = max(3, image.shape[0] // 40)                    # ขยายให้ตัวอักษรใกล้กันรวมเป็นกลุ่มเดียว
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(white, np.ones((k, k), np.uint8)))
    if n < 2:
        return None
    x, y, w, h = st[1 + np.argmax(st[1:, cv2.CC_STAT_AREA]), :4]
    return {"label": "hazelnut_print", "score": float(min(1.0, frac * 20)),
            "box": [x + k // 2, y + k // 2, x + w - k // 2, y + h - k // 2]}


def _print(image, white_frac):
    return find_print(image, cached(shell_mask, image), white_frac)


def pick_owl(detections, region, label):
    """กรอบ OWLv2 ที่ทับบริเวณจาก OpenCV มากสุด ติดป้าย label (พิกัดเป็นของ OWLv2 ทุกค่า) หรือ None"""
    best = max(detections, key=lambda d: iou(d["box"], region), default=None)
    if best is None or iou(best["box"], region) <= PICK_MIN_IOU:
        return None
    return dict(best, label=label)


def dark_map(image, delta, size=256):
    """บริเวณมืดกว่าค่ากลางของเปลือกเกิน delta (เนื้อในที่เผยออกจากรอยแตก) → แผนที่ size×size ค่า 0/1"""
    im = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    L = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    shell = cv2.resize(cached(shell_mask, image), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    inner = cv2.erode(shell.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    med = np.median(L[inner]) if inner.any() else 128
    return ((L < med - delta) & inner).astype(np.float32)


def local_dark_map(image, loc_delta, deep_delta, ksize=31, size=256):
    """บริเวณมืดเฉพาะที่หรือมืดลึกบนเปลือก (รอยแตก/โพรงจริง ไม่ใช่เงาโค้งปกติ) → แผนที่ size×size ค่า 0/1"""
    im = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    L8 = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0]
    L = L8.astype(np.float32)
    bg = cv2.medianBlur(L8, ksize).astype(np.float32)
    shell = cv2.resize(cached(shell_mask, image), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    inner = cv2.erode(shell.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    med = np.median(L[inner]) if inner.any() else 128.0
    return ((((bg - L) > loc_delta) | (L < med - deep_delta)) & inner).astype(np.float32)


def hole_spots(image, delta=40, size=384):
    """จุดมืดบนเปลือกเฮเซลนัท (L < ค่ากลางเปลือก − delta) → list ของ (cx, cy, r, circ, fill) ในพิกัดภาพเดิม"""
    H, W = image.shape[:2]
    small = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    L = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    shell = cv2.resize(cached(shell_mask, image), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    inner = cv2.erode(shell.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    med = np.median(L[inner]) if inner.any() else 128
    m = ((L < med - delta) & inner).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out = []
    for cnt in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        a = cv2.contourArea(cnt)
        per = cv2.arcLength(cnt, True)
        if a < 6 or per == 0:
            continue
        (x, y), rad = cv2.minEnclosingCircle(cnt)
        out.append((x * W / size, y * H / size, rad * min(W, H) / size,
                    4 * np.pi * a / per ** 2, a / (np.pi * rad * rad + 1e-9)))
    return out


def _has_hole_spot(spots, box, rbox_min, circ_min, fill_min):
    """มีจุดมืดในกรอบที่ขนาดเทียบกรอบ (r/box), ความกลม (circ) และความเต็มวง (fill) ถึงเกณฑ์ไหม"""
    x1, y1, x2, y2 = box
    side = max(1.0, min(x2 - x1, y2 - y1))
    return any(x1 <= cx <= x2 and y1 <= cy <= y2
               and r / side >= rbox_min and circ >= circ_min and fill >= fill_min
               for cx, cy, r, circ, fill in spots)


def _hole_bh_map(image, bh_ksize, bh_high, bh_low, bridge_k=7, cap_params=None):
    """เฮเซลนัท (ความละเอียดจริง): แผนที่ black-hat แคบ + ก้อนรอยแตกร้าวเส้นผมที่ผ่าน hysteresis"""
    H, W = image.shape[:2]
    L8 = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[..., 0]
    shell = cached(shell_mask, image)
    k = max(3, int(bh_ksize) | 1)
    ek = k + 10
    inner = cv2.erode(shell, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek, ek))) > 0
    if not inner.any():
        return None
    if cap_params:
        cap = cached(cap_mask, image, *cap_params)
        cap_full = cv2.resize(cap.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        smooth = inner & ~cap_full
    else:
        smooth = inner
    if not smooth.any():
        return None
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bh = cv2.morphologyEx(L8, cv2.MORPH_BLACKHAT, disk)
    low = (bh >= bh_low) & smooth
    high = (bh >= bh_high) & smooth
    if not high.any():
        return None
    bk = max(3, int(bridge_k) | 1)
    disk_br = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bk, bk))
    low_br = cv2.dilate(low.astype(np.uint8), disk_br) & smooth.astype(np.uint8)
    n, cc = cv2.connectedComponents(low_br)
    valid = np.zeros(n, bool)
    valid[cc[high]] = True
    valid[0] = False
    if not valid.any():
        return None
    return L8, inner, low, cc, valid


def _trace_hole_hairline(bh_data, cx, cy, r, min_ext_px, seed_box=None, seed_pad=0.0):
    """ลากรอยแตกร้าวเส้นผมจากจุดรูเจาะ (cx, cy, r) ด้วย geodesic hysteresis → (ext_px, bbox) หรือ (0.0, None)"""
    _, _, low, cc, valid = bh_data
    H, W = low.shape
    rad_dil = int(round(r + max(18.0, 0.5 * r)))
    cx0, cx1 = max(0, int(cx) - rad_dil), min(W, int(cx) + rad_dil + 1)
    cy0, cy1 = max(0, int(cy) - rad_dil), min(H, int(cy) + rad_dil + 1)
    if seed_box is not None:
        pad = float(seed_pad) * (max(W, H) / 1024.0)
        bx0, by0, bx1, by1 = _expand_box(seed_box, pad, W, H)
        sb_x0, sb_y0 = max(0, int(np.floor(bx0))), max(0, int(np.floor(by0)))
        sb_x1, sb_y1 = min(W, int(np.ceil(bx1))), min(H, int(np.ceil(by1)))
        x0, x1 = min(cx0, sb_x0), max(cx1, sb_x1)
        y0, y1 = min(cy0, sb_y0), max(cy1, sb_y1)
    else:
        x0, x1, y0, y1 = cx0, cx1, cy0, cy1
    if x1 <= x0 or y1 <= y0:
        return 0.0, None
    yy, xx = np.ogrid[y0:y1, x0:x1]
    in_dil = (xx - cx) ** 2 + (yy - cy) ** 2 <= rad_dil * rad_dil
    if seed_box is not None:
        in_dil = in_dil | ((xx >= sb_x0) & (xx < sb_x1) & (yy >= sb_y0) & (yy < sb_y1))
    sub_cc = cc[y0:y1, x0:x1]
    hits = np.unique(sub_cc[in_dil & valid[sub_cc]])
    hits = hits[hits > 0]
    if hits.size == 0:
        return 0.0, None
    reached = np.zeros(len(valid), bool)
    reached[hits] = True
    ys, xs = np.nonzero(low & reached[cc])
    if xs.size == 0:
        return 0.0, None
    ext_px = float(np.sqrt(((xs - cx) ** 2 + (ys - cy) ** 2).max())) * (1024.0 / max(W, H))
    if ext_px < min_ext_px:
        return ext_px, None
    if seed_box is not None:
        bbox = [
            float(min(int(xs.min()), max(0.0, cx - r), seed_box[0])),
            float(min(int(ys.min()), max(0.0, cy - r), seed_box[1])),
            float(max(int(xs.max()), min(float(W), cx + r), seed_box[2])),
            float(max(int(ys.max()), min(float(H), cy + r), seed_box[3])),
        ]
    else:
        bbox = [
            float(min(int(xs.min()), max(0.0, cx - r))),
            float(min(int(ys.min()), max(0.0, cy - r))),
            float(max(int(xs.max()), min(float(W), cx + r))),
            float(max(int(ys.max()), min(float(H), cy + r))),
        ]
    return ext_px, bbox


def hole_crack_ext_bbox(image, hole_spot_delta, bh_ksize, bh_high, bh_low, min_ext_px, bridge_k=7, cap_params=None):
    """เฮเซลนัท: กรอบรวมรูเจาะ + รอยแตกร้าวเส้นผมที่ความละเอียดจริง สำหรับแต่ละจุดรูเจาะในภาพ"""
    spots = cached(hole_spots, image, hole_spot_delta)
    if not spots:
        return []
    bh_data = cached(_hole_bh_map, image, bh_ksize, bh_high, bh_low, bridge_k, cap_params)
    if bh_data is None:
        return []
    out = []
    for cx, cy, r, circ, fill in spots:
        ext_px, bbox = _trace_hole_hairline(bh_data, cx, cy, r, min_ext_px)
        if bbox is not None:
            out.append((cx, cy, r, circ, fill, ext_px, bbox))
    return out


def cap_mask(image, e_thr, e_max, l_max, s_max, size=384):
    """v7: ขั้วของเฮเซลนัท (ผิวหยาบเป็นเส้นใย) เป็นส่วนปกติของลูก ไม่ใช่จุดเสีย
    1) บริเวณผิวหยาบบนเปลือก = พลังงานรายละเอียดถี่สูงเฉลี่ยในหน้าต่าง 21 px เกิน e_thr
    2) แยกเป็นก้อน เก็บก้อนที่หยาบปานกลาง (< e_max), สว่างสม่ำเสมอ (std L < l_max)
       และสีหม่นกว่าเปลือก (ความอิ่มสี < s_max เท่า) · รอยแตก/รอยบาก/รู/ตัวพิมพ์ หยาบกว่าและมืดสว่างปนกัน
    ชุดฝึก: จับขั้วได้ 44/65 ก้อน จับจุดเสียผิด 1/33 ก้อน · ไม่ขึ้นกับการหมุนภาพ"""
    im = _shrink(image, size)
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 2)
    energy = np.sqrt(cv2.blur(hp * hp, (21, 21)))
    sh = cv2.erode(shell_mask(im), np.ones((7, 7), np.uint8)) > 0
    if not sh.any():
        return np.zeros(im.shape[:2], bool)
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).astype(np.float32)
    L = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    rough = ((cv2.GaussianBlur(energy, (0, 0), 2) > e_thr) & sh).astype(np.uint8)
    rough = cv2.morphologyEx(rough, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, cc, _, _ = cv2.connectedComponentsWithStats(rough)
    shell_s = np.median(hsv[..., 1][sh]) + 1e-6
    cap = np.zeros(im.shape[:2], bool)
    for j in range(1, n):
        comp = cc == j
        if comp.sum() < 0.01 * sh.sum():
            continue
        if energy[comp].mean() < e_max and L[comp].std() < l_max and np.median(hsv[..., 1][comp]) / shell_s < s_max:
            cap |= comp
    return cap


# --- แผนที่ความไม่สมมาตร (v3): เทียบชิ้นงานกับตัวมันเอง ไม่ต้องเทรน และไม่ขึ้นกับการหมุนภาพ
def nut_anomaly(image, size=512):
    """น็อต 4 ขาเหมือนกัน: หมุน 90/180/270° รอบจุดศูนย์กลางแล้วต้องทับตัวเอง
    ความผิดปกติ = ระยะสี Lab ที่น้อยที่สุดจาก 3 มุม (ต้องต่างจากทุกมุมถึงจะสว่าง)"""
    im = _shrink(image, size)
    filled, _ = _fill_largest(_otsu(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), 9))
    lab = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 2)
    c = _refine_center(lab[..., 0], _centroid(filled), cv2.erode(filled, np.ones((5, 5), np.uint8)) > 0, 90, (2, 1, 0.5))
    an = np.min([np.sqrt(((lab - _rot(lab, c, a)) ** 2).sum(-1)) for a in (90, 180, 270)], axis=0)
    union = filled > 0
    for a in (90, 180, 270):
        union |= _rot(filled, c, a) > 0
    an[~union] = 0
    return an


def dark_ink_mask(image, dl_min, da_min, size=512):
    """น็อต: คราบหมึกสีเข้ม/แดงเข้ม = มืดกว่าขาอื่นทุกมุม 90° เกิน dl_min และค่า a* สูงกว่าค่ากลางน็อตเกิน da_min"""
    im = _shrink(image, size)
    filled, _ = _fill_largest(_otsu(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), 9))
    inner = cv2.erode(filled, np.ones((5, 5), np.uint8)) > 0
    if not inner.any():
        return np.zeros(im.shape[:2], np.float32)
    lab = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 2)
    L, a_ch = lab[..., 0], lab[..., 1]
    c = _refine_center(L, _centroid(filled), inner, 90, (2, 1, 0.5))
    dl = np.min([_rot(L, c, ang) - L for ang in (90, 180, 270)], axis=0)
    med_a = float(np.median(a_ch[inner]))
    union = filled > 0
    for ang in (90, 180, 270):
        union |= _rot(filled, c, ang) > 0
    return ((dl > dl_min) & ((a_ch - med_a) > da_min) & union).astype(np.float32)


def nut_stain_bbox(image, dl_min, da_min, dab_min, min_px, size=512):
    """น็อต: กรอบรอบก้อนคราบหมึกเข้มหรือคราบสีที่ไม่สมมาตรทุกมุม 90° ที่ใหญ่สุด (พื้นที่ ≥ min_px ที่ขนาด size) หรือ None"""
    im = _shrink(image, size)
    filled, _ = _fill_largest(_otsu(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), 9))
    inner = cv2.erode(filled, np.ones((5, 5), np.uint8)) > 0
    if not inner.any():
        return None
    lab = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 2)
    L, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    c = _refine_center(L, _centroid(filled), inner, 90, (2, 1, 0.5))
    dl = np.min([_rot(L, c, ang) - L for ang in (90, 180, 270)], axis=0)
    med_a = float(np.median(a_ch[inner]))
    union = filled > 0
    for ang in (90, 180, 270):
        union |= _rot(filled, c, ang) > 0
    stain = (dl > dl_min) & ((a_ch - med_a) > da_min) & union
    if dab_min is not None:
        d_ab = np.min([np.hypot(a_ch - _rot(a_ch, c, ang), b_ch - _rot(b_ch, c, ang))
                       for ang in (90, 180, 270)], axis=0)
        stain |= (d_ab > dab_min) & inner
    if not stain.any():
        return None
    closed = cv2.morphologyEx(stain.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(closed)
    if n < 2:
        return None
    best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[best, cv2.CC_STAT_AREA] < min_px:
        return None
    x, y, w, h = st[best, :4]
    kx, ky = image.shape[1] / im.shape[1], image.shape[0] / im.shape[0]
    return [x * kx, y * ky, (x + w) * kx, (y + h) * ky]


def bottle_anomaly(image, size=384):
    """ขวดมองจากด้านบนเป็นวงซ้อนกัน: คลี่เป็นพิกัดเชิงขั้ว (มุม × รัศมี) แต่ละวงควรเหมือนกันทุกมุม
    ความผิดปกติ = ระยะจากค่ากลางของวง ÷ ความกระจาย (MAD) ของวง แล้วม้วนกลับเป็นภาพ"""
    im = _shrink(image, size)
    lab = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 1.5)
    g = lab[..., 0]
    h, w = g.shape
    ys, xs = np.mgrid[:h, :w]
    disk = (xs - w / 2) ** 2 + (ys - h / 2) ** 2 < (0.45 * w) ** 2
    c = _refine_center(g, np.array([w / 2, h / 2], float), disk, 33, (8, 4, 2, 1))
    R = size / 2
    pol = cv2.warpPolar(lab, (int(R), 720), (float(c[0]), float(c[1])), R, cv2.WARP_POLAR_LINEAR, dst=np.zeros((720, int(R)) + lab.shape[2:], lab.dtype))
    med = np.median(pol, axis=0, keepdims=True)
    mad = np.median(np.abs(pol - med), axis=0, keepdims=True) + 2
    d = np.sqrt((((pol - med) / mad) ** 2).sum(-1)).astype(np.float32)
    return cv2.warpPolar(d, (w, h), (float(c[0]), float(c[1])), R, cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP + cv2.WARP_FILL_OUTLIERS)


def _bottle_polar(image, size=384):
    """ขวด: คลี่เป็นพิกัดเชิงขั้ว (720 มุม × R รัศมี) → (สเกลย่อ s, จุดกลาง c, รัศมี R, แผนที่ความเบี่ยงเบน d)"""
    im = _shrink(image, size)
    s = im.shape[1] / image.shape[1]
    lab = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 1.5)
    g = lab[..., 0]
    h, w = g.shape
    ys, xs = np.mgrid[:h, :w]
    disk = (xs - w / 2) ** 2 + (ys - h / 2) ** 2 < (0.45 * w) ** 2
    c = _refine_center(g, np.array([w / 2, h / 2], float), disk, 33, (8, 4, 2, 1))
    R = size / 2
    pol = cv2.warpPolar(lab, (int(R), 720), (float(c[0]), float(c[1])), R, cv2.WARP_POLAR_LINEAR, dst=np.zeros((720, int(R)) + lab.shape[2:], lab.dtype))
    med = np.median(pol, axis=0, keepdims=True)
    mad = np.median(np.abs(pol - med), axis=0, keepdims=True) + 2
    d = np.sqrt((((pol - med) / mad) ** 2).sum(-1)).astype(np.float32)
    return s, c, R, d


def _bottle_polar_lab(image, size=384):
    """ขวด: คลี่ภาพ Lab เป็นพิกัดเชิงขั้ว (720 มุม × R รัศมี) → (สเกลย่อ s, จุดกลาง c, รัศมี R, pol)"""
    im = _shrink(image, size)
    s = im.shape[1] / image.shape[1]
    lab = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 1.5)
    g = lab[..., 0]
    h, w = g.shape
    ys, xs = np.mgrid[:h, :w]
    disk = (xs - w / 2) ** 2 + (ys - h / 2) ** 2 < (0.45 * w) ** 2
    c = _refine_center(g, np.array([w / 2, h / 2], float), disk, 33, (8, 4, 2, 1))
    R = size / 2
    pol = cv2.warpPolar(lab, (int(R), 720), (float(c[0]), float(c[1])), R, cv2.WARP_POLAR_LINEAR, dst=np.zeros((720, int(R)) + lab.shape[2:], lab.dtype))
    return s, c, R, pol


def bottle_amber_gap(image, r_band, amber_thr, l_min, size=384):
    """ขวด: หาช่วงมุมที่วงแก้วสีส้มรอบนอกขาดหายต่อเนื่องยาวที่สุด → (gap_deg, gap_mask_720, s, c)"""
    s, c, R, pol = cached(_bottle_polar_lab, image, size)
    r1 = max(0, int(round(r_band[0] * 2 * R)))
    r2 = min(int(R), int(round(r_band[1] * 2 * R)))
    if r2 <= r1:
        return 0.0, np.zeros(720, bool), s, c
    band = pol[:, r1:r2, :]
    warm = (band[..., 1] - 128.0) + (band[..., 2] - 128.0)
    amber = np.where(band[..., 0] > l_min, warm, -1e9).max(axis=1)
    missing = amber < amber_thr
    if not missing.any():
        return 0.0, np.zeros(720, bool), s, c
    if missing.all():
        return 360.0, np.ones(720, bool), s, c
    k0 = int(np.argmin(missing))
    m = np.roll(missing, -k0)
    diff = np.diff(np.concatenate(([False], m, [False])).astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    best = int(np.argmax(ends - starts))
    gap_mask = np.zeros(720, bool)
    gap_mask[starts[best]:ends[best]] = True
    return float((ends[best] - starts[best]) * 0.5), np.roll(gap_mask, k0), s, c


def bottle_bore_inversion(pol, R):
    """ขวด: วัดความสว่างและสีอุ่นของช่องในขวดเทียบวงขอบปากมืดและวงแก้วสีส้ม → (inv_dL, warm_ratio, std_bore)"""
    n_r = pol.shape[1]

    def _band(lo, hi):
        r1 = max(0, int(round(lo * 2 * R)))
        r2 = min(n_r, int(round(hi * 2 * R)))
        return pol[:, r1:r2, :]

    bore = _band(0.02, 0.15)
    lip = _band(0.22, 0.27)
    amber = _band(0.30, 0.36)
    if bore.size == 0 or lip.size == 0 or amber.size == 0:
        return -1e9, 0.0, 1e9
    L_bore = bore[..., 0]
    inv_dL = float(np.median(L_bore) - np.median(lip[..., 0]))
    std_bore = float(np.std(L_bore))
    a_lip = float(np.median(lip[..., 1]))
    b_lip = float(np.median(lip[..., 2]))
    warm_bore = (float(np.median(bore[..., 1])) - a_lip) + (float(np.median(bore[..., 2])) - b_lip)
    warm_amber = float(np.percentile((amber[..., 1] - a_lip) + (amber[..., 2] - b_lip), 75))
    warm_ratio = warm_bore / max(warm_amber, 15.0)
    return inv_dL, float(warm_ratio), std_bore


def bottle_bore_grad(image, size=384):
    """ขวด: ขนาดเกรเดียนต์ความสว่าง L (Scharr) และค่า inv_dL ของช่องในขวด → (grad, inv_dL)"""
    im = _shrink(image, size)
    L = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    gx = cv2.Scharr(L, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(L, cv2.CV_32F, 0, 1)
    grad = np.hypot(gx, gy) / 16.0
    _, _, R, pol = cached(_bottle_polar_lab, image, size)
    return grad, bottle_bore_inversion(pol, R)[0]


def bottle_shoulder_bridge(image, r_band, dl_thr, max_deg, size=384):
    """ขวด: หน้ากากเส้นสว่างแคบที่พาดข้ามไหล่ขวดด้านนอก (นอกวงสีส้ม) ตามแนวรัศมี → แผนที่ 0/1 ขนาดภาพย่อ"""
    s, c, R, pol = cached(_bottle_polar_lab, image, size)
    h, w = int(round(image.shape[0] * s)), int(round(image.shape[1] * s))
    r1 = max(0, int(round(r_band[0] * 2 * R)))
    r2 = min(int(R), int(round(r_band[1] * 2 * R)))
    if r2 <= r1:
        return np.zeros((h, w), np.float32)
    L_band = pol[:, r1:r2, 0]
    med = np.median(L_band, axis=0, keepdims=True)
    bright = L_band > (med + dl_thr)
    ang_any = bright.any(axis=1)
    if not ang_any.any() or ang_any.all():
        return np.zeros((h, w), np.float32)
    k0 = int(np.argmin(ang_any))
    m = np.roll(ang_any, -k0)
    b_roll = np.roll(bright, -k0, axis=0)
    diff = np.diff(np.concatenate(([False], m, [False])).astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    max_bins = max_deg * 2.0
    keep_roll = np.zeros_like(b_roll)
    for st, en in zip(starts, ends):
        if (en - st) <= max_bins and b_roll[st:en].any(axis=0).mean() >= 0.5:
            keep_roll[st:en] = b_roll[st:en]
    if not keep_roll.any():
        return np.zeros((h, w), np.float32)
    pol_mask = np.zeros((720, int(R)), np.float32)
    pol_mask[:, r1:r2] = np.roll(keep_roll, k0, axis=0).astype(np.float32)
    cart = cv2.warpPolar(pol_mask, (w, h), (float(c[0]), float(c[1])), R,
                         cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP + cv2.WARP_FILL_OUTLIERS)
    return (cart > 0.5).astype(np.float32)


def bottle_lip_fracture(image, lip_r_lo, lip_r_hi, dtheta_deg, bore_l_max, size=384):
    """ขวด: วัดอนุพันธ์ตามมุมบนวงขอบปากมืดและรอยเว้าขอบช่องในขวดออกด้านนอก → (edge_z_max, bore_excision_px, sector_bbox, sector_theta_span)"""
    s, c, R, pol = cached(_bottle_polar_lab, image, size)
    n_r = pol.shape[1]
    r1 = max(0, int(round(lip_r_lo * 2.0 * R)))
    r2 = min(n_r, int(round(lip_r_hi * 2.0 * R)))
    if r2 <= r1 + 1:
        return 0.0, 0.0, [0.0, 0.0, 0.0, 0.0], (0.0, 0.0)

    # 1) อนุพันธ์ตามมุม G_θ(θ): เบลอเบาๆ ตามแนวรัศมี (3 px) แล้วหาผลต่างแบบสมมาตรข้าม dtheta_deg องศา
    L_lip = cv2.blur(pol[:, r1:r2, 0], (3, 1))
    b_lip = cv2.blur(pol[:, r1:r2, 2], (3, 1))
    half = max(1, int(round(dtheta_deg)))
    dL = np.abs(np.roll(L_lip, -half, axis=0) - np.roll(L_lip, half, axis=0))
    db = np.abs(np.roll(b_lip, -half, axis=0) - np.roll(b_lip, half, axis=0))
    g = np.percentile(dL + db, 90, axis=1)
    med_g = float(np.median(g))
    mad_g = float(np.median(np.abs(g - med_g))) + 0.5
    edge_z = (g - med_g) / mad_g
    k_peak = int(np.argmax(edge_z))
    edge_z_max = float(edge_z[k_peak])

    # 2) รอยเว้าขอบช่องในขวดออกด้านนอก ΔR_out(θ): หารัศมีแรกจากกลางขวดที่ L ≥ เกณฑ์ แล้วกรองมัธยฐานตามมุม
    r_in = max(1, int(round(0.08 * 2.0 * R)))
    r_bore_hi = max(r_in + 1, int(round(0.14 * 2.0 * R)))
    r_scan_hi = min(n_r, max(r2, int(round((lip_r_hi + 0.05) * 2.0 * R))))
    L_bore_med = float(np.median(pol[:, r_in:r_bore_hi, 0]))
    L_lip_med = float(np.median(pol[:, r1:r2, 0]))
    thr = min(float(bore_l_max), 0.5 * (L_bore_med + L_lip_med)) if L_lip_med > L_bore_med + 4.0 else float(bore_l_max)
    above = pol[:, r_in:r_scan_hi, 0] >= thr
    has_above = above.any(axis=1)
    r_bore = np.where(has_above, r_in + np.argmax(above, axis=1), r_scan_hi).astype(np.float32)
    pad = 3
    rb_ext = np.concatenate((r_bore[-pad:], r_bore, r_bore[:pad]))
    rb_med = np.median(np.lib.stride_tricks.sliding_window_view(rb_ext, 2 * pad + 1), axis=1)
    dr_out = (rb_med - float(np.median(rb_med))) * (512.0 / size)

    # 3) ช่วงมุมรอยบิ่นรอบยอด G_θ (±30°) และกรอบ B_arc ในพิกัดภาพเดิม
    local_off = np.arange(-60, 61)
    idx = (k_peak + local_off) % 720
    bore_excision_px = float(dr_out[idx].max())
    active = (edge_z[idx] >= max(3.0, 0.35 * edge_z_max)) | (dr_out[idx] >= max(2.0, 0.4 * max(bore_excision_px, 0.0)))
    if active.any():
        o_lo = int(local_off[active][0])
        o_hi = int(local_off[active][-1])
    else:
        o_lo, o_hi = -20, 20
    o_lo = max(-60, o_lo - 10)
    o_hi = min(60, o_hi + 10)
    if o_hi - o_lo < 40:
        mid = int(round(0.5 * (o_lo + o_hi)))
        o_lo, o_hi = mid - 20, mid + 20
    sec_bins = (k_peak + np.arange(o_lo, o_hi + 1)) % 720
    angs = np.deg2rad(sec_bins * 0.5)
    r_lo_px = max(0.0, (lip_r_lo - 0.02) * 2.0 * R)
    r_hi_px = min(float(R), (lip_r_hi + 0.05) * 2.0 * R)
    cos_a, sin_a = np.cos(angs), np.sin(angs)
    xs = np.concatenate((c[0] + r_lo_px * cos_a, c[0] + r_hi_px * cos_a)) / s
    ys = np.concatenate((c[1] + r_lo_px * sin_a, c[1] + r_hi_px * sin_a)) / s
    H, W = image.shape[:2]
    sector_bbox = [
        float(np.clip(xs.min(), 0.0, W)),
        float(np.clip(ys.min(), 0.0, H)),
        float(np.clip(xs.max(), 0.0, W)),
        float(np.clip(ys.max(), 0.0, H)),
    ]
    sector_theta_span = (float(sec_bins[0] * 0.5), float(sec_bins[-1] * 0.5))
    return edge_z_max, bore_excision_px, sector_bbox, sector_theta_span


def bottle_wide_crescent(image, r_band, dl_min, close_deg, size=384):
    """ขวด: หารอยบิ่นเสี้ยวพระจันทร์กว้างต่อเนื่องบนวงขอบปากและร่องนอก (เทียบฐาน p35) → (arc_deg, arc_mask_720, arc_max_L, arc_bbox, s, c)"""
    s, c, R, pol = cached(_bottle_polar_lab, image, size)
    n_r = pol.shape[1]
    r1 = max(0, int(round(r_band[0] * 2.0 * R)))
    r2 = min(n_r, int(round(r_band[1] * 2.0 * R)))
    if r2 <= r1:
        return 0.0, np.zeros(720, bool), 0.0, [0.0, 0.0, 0.0, 0.0], s, c
    L_band = pol[:, r1:r2, 0]
    L_base = np.percentile(L_band, 35, axis=0, keepdims=True)
    ex = np.mean(np.maximum(0.0, L_band - L_base), axis=1)
    max_L = L_band.max(axis=1)
    damaged = ex >= dl_min
    if close_deg > 0.0 and damaged.any() and not damaged.all():
        half_deg = close_deg * 0.5
        closed = ~_pad_circular_mask(~_pad_circular_mask(damaged, half_deg), half_deg)
    else:
        closed = damaged
    if not closed.any():
        return 0.0, np.zeros(720, bool), 0.0, [0.0, 0.0, 0.0, 0.0], s, c
    if closed.all():
        arc_mask = np.ones(720, bool)
        arc_deg = 360.0
    else:
        k0 = int(np.argmin(closed))
        m = np.roll(closed, -k0)
        diff = np.diff(np.concatenate(([False], m, [False])).astype(np.int8))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        best = int(np.argmax(ends - starts))
        arc_mask = np.zeros(720, bool)
        arc_mask[starts[best]:ends[best]] = True
        arc_mask = np.roll(arc_mask, k0)
        arc_deg = float((ends[best] - starts[best]) * 0.5)
    arc_max_L = float(max_L[arc_mask].max())
    sec_bins = np.flatnonzero(arc_mask)
    angs = np.deg2rad(sec_bins * 0.5)
    cos_a, sin_a = np.cos(angs), np.sin(angs)
    xs = np.concatenate((c[0] + float(r1) * cos_a, c[0] + float(r2) * cos_a)) / s
    ys = np.concatenate((c[1] + float(r1) * sin_a, c[1] + float(r2) * sin_a)) / s
    H, W = image.shape[:2]
    arc_bbox = [
        float(np.clip(xs.min(), 0.0, W)),
        float(np.clip(ys.min(), 0.0, H)),
        float(np.clip(xs.max(), 0.0, W)),
        float(np.clip(ys.max(), 0.0, H)),
    ]
    return arc_deg, arc_mask, arc_max_L, arc_bbox, s, c


def _pad_circular_mask(mask, pad_deg):
    """ขยาย mask เชิงมุม 720 ช่อง (0.5°/ช่อง) ออกทั้งสองข้างแบบวนรอบ ±pad_deg องศา"""
    pad = int(round(pad_deg * 2))
    if pad <= 0 or not mask.any():
        return mask
    if pad >= 360:
        return np.ones(720, bool)
    ext = np.concatenate((mask[-pad:], mask, mask[:pad]))
    cs = np.concatenate(([0], np.cumsum(ext, dtype=np.int32)))
    return (cs[2 * pad + 1:] - cs[:-2 * pad - 1]) > 0


def _box_angle_bins(box, s, c):
    """ดัชนีมุม (0..719) ที่กรอบครอบคลุมรอบจุดศูนย์กลาง c (ในพิกัดภาพย่อสเกล s)"""
    x1, y1, x2, y2 = [v * s for v in box]
    if x1 <= c[0] <= x2 and y1 <= c[1] <= y2:
        return np.arange(720)
    gx, gy = np.meshgrid(np.linspace(x1, x2, 15), np.linspace(y1, y2, 15))
    ang = (np.degrees(np.arctan2(gy - c[1], gx - c[0])) % 360.0) * 2.0
    return np.unique(ang.astype(int) % 720)


def _sector_bins_mask(th1_deg, th2_deg):
    """หน้ากาก 720 ช่องมุม (0.5°/ช่อง) สำหรับช่วงมุมวนรอบ [th1_deg, th2_deg]"""
    b1 = int(round(th1_deg * 2.0)) % 720
    b2 = int(round(th2_deg * 2.0)) % 720
    mask = np.zeros(720, bool)
    if b1 <= b2:
        mask[b1:b2 + 1] = True
    else:
        mask[b1:] = True
        mask[:b2 + 1] = True
    return mask


def polar_z(d, box, s, c, R):
    """ความเด่นของยอดความเบี่ยงเบนตามมุม P(θ) ในช่วงรัศมีของกรอบเทียบค่ากลางทั้งวง (None ถ้าช่วงรัศมีว่าง)"""
    x1, y1, x2, y2 = [v * s for v in box]
    xs = np.linspace(x1, x2, 15)
    ys = np.linspace(y1, y2, 15)
    gx, gy = np.meshgrid(xs, ys)
    dx, dy = gx - c[0], gy - c[1]
    ang = (np.degrees(np.arctan2(dy, dx)) % 360) * 2
    rad = np.hypot(dx, dy)
    inside = x1 <= c[0] <= x2 and y1 <= c[1] <= y2
    a = np.arange(720) if inside else np.unique(ang.astype(int) % 720)
    r1, r2 = max(0, int(rad.min())), min(int(R) - 1, int(np.ceil(rad.max())))
    if r2 <= r1:
        return None
    P = d[:, r1:r2 + 1].mean(1)
    med = np.median(P)
    mad = np.median(np.abs(P - med)) + 1e-6
    return float((P[a].max() - med) / mad)


def hazelnut_anomaly(image, size=384):
    """เฮเซลนัทไม่สมมาตร: ใช้ "ต่างจากพื้นผิวรอบๆ" (ภาพ − median blur 31 px) บนส่วนที่สว่างพอ"""
    im = _shrink(image, size)
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
    bg = cv2.medianBlur(lab, 31).astype(np.float32)
    d = np.sqrt(((cv2.GaussianBlur(lab.astype(np.float32), (0, 0), 1.5) - bg) ** 2).sum(-1))
    fg = cv2.erode((lab[..., 0] > 50).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    d[~fg] = 0
    return d


def _anomaly256(image, part, mask_r):
    """แผนที่ความไม่สมมาตรของชิ้นงาน ย่อเป็น 256×256 ตัดนอกวงกลม แล้วหารด้วยค่ากลาง → 1 = ระดับปกติของภาพนี้"""
    an = {"metal_nut": nut_anomaly, "bottle": bottle_anomaly, "hazelnut": hazelnut_anomaly}[part](image)
    an = cv2.resize(an.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[:256, :256]
    an[(xx - 128) ** 2 + (yy - 128) ** 2 > (mask_r * 256) ** 2] = 0
    pos = an[an > 0]
    return an / (np.median(pos) + 1e-6) if pos.size else an


def silhouette_blobs(image, size=512, min_px=20):
    """v4: ขาน็อตงอ = รูปทรงเปลี่ยน: เทียบเงาน็อต (mask) กับตัวเองที่หมุน 90/180/270°
    น็อตปกติทับตัวเองพอดี (ต่าง = 0 ทุกภาพในชุดฝึก) → คืนกรอบรอบส่วนที่ต่าง ในพิกัดภาพเดิม"""
    im = _shrink(image, size)
    filled, _ = _fill_largest(_otsu(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), 5))
    f = filled.astype(np.float32) / 255
    c = _refine_center(f, _centroid(filled), np.ones_like(f, bool), 90, (2, 1, 0.5))
    d = np.min([np.abs(f - _rot(f, c, a, cv2.BORDER_CONSTANT)) for a in (90, 180, 270)], axis=0)
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))      # ลบเส้นบางตามขอบ
    d = cv2.resize(d, (256, 256), interpolation=cv2.INTER_AREA)
    differs = (d > 0.5).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(differs, np.ones((7, 7), np.uint8)))
    kx, ky = image.shape[1] / 256, image.shape[0] / 256
    return [[st[j][0] * kx, st[j][1] * ky, (st[j][0] + st[j][2]) * kx, (st[j][1] + st[j][3]) * ky]
            for j in range(1, n) if differs[cc == j].sum() >= min_px]


def nut_exterior_map(image, k_margin, size=512):
    """น็อต: แผนที่พื้นที่นอกตัวน็อต (ห่างจากเงา Otsu ด้วยเคอร์เนล k_margin ที่ขนาด size)
    → (สเกลย่อ, จุดกลางน็อต c, ความสว่างเหนือพื้นหลังขอบภาพ, mask ตัวน็อต, mask นอกตัวน็อต)"""
    im = _shrink(image, size)
    s = im.shape[1] / image.shape[1]
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    filled_u8, _ = _fill_largest(_otsu(gray, 5))
    f = filled_u8.astype(np.float32) / 255.0
    c = _refine_center(f, _centroid(filled_u8), np.ones_like(f, bool), 90, (2, 1, 0.5))
    gb = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    border = np.concatenate([gb[:8].ravel(), gb[-8:].ravel(), gb[:, :8].ravel(), gb[:, -8:].ravel()])
    bg_med = float(np.median(border))
    k = max(1, int(k_margin) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    ext_mask = cv2.dilate(filled_u8, kernel) == 0
    return s, c, gb - bg_med, filled_u8 > 0, ext_mask


def _band_map(image, size=512):
    """น็อต: (สเกลย่อ, mask ตัวน็อตหดขอบ, แผนที่ความเรียบผิวเทียบค่ากลางน็อต) ที่ขนาด size px"""
    im = _shrink(image, size)
    s = im.shape[1] / image.shape[1]
    filled, _ = _fill_largest(_otsu(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), 9))
    m = cv2.erode(filled, np.ones((11, 11), np.uint8)) > 0
    L = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    t = cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 2)), (0, 0), 4)
    if not m.any():
        return s, m, np.zeros_like(t)
    lit = L > 0.5 * np.median(L[m])     # รูกลางน็อตมืดและเรียบ ไม่ใช่แถบรอยขีด
    return s, m, (np.median(t[m]) / np.maximum(t, 1e-3)) * m * lit


def _band_region(shape, box, s, m):
    """mask พิกเซลบนตัวน็อตที่อยู่ในกรอบ (ในพิกัดแผนที่ความเรียบ)"""
    bm = np.zeros(shape, bool)
    x1, y1, x2, y2 = [int(round(v * s)) for v in box]
    bm[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = True
    return bm & m


def band_line(E, m, box, s, band_t, min_px):
    """แนวเส้นของแถบเรียบ (E > band_t) ในกรอบด้วย PCA → (จุดกลาง μ, เวกเตอร์ตั้งฉาก n, ความกว้าง w, อัตราส่วนยาว) หรือ None"""
    ys, xs = np.nonzero(_band_region(E.shape, box, s, m) & (E > band_t))
    if xs.size < max(2, min_px):
        return None
    p = np.stack([xs, ys], 1).astype(np.float64)
    mu = p.mean(0)
    lam, vec = np.linalg.eigh(np.cov((p - mu).T))
    return mu, vec[:, 0], float(np.sqrt(12 * max(lam[0], 1e-6))), float(np.sqrt(lam[1] / max(lam[0], 1e-6)))


def band_refine(E, m, line, band_t, span):
    """ปรับแนวเส้นด้วยแถบทั้งเส้นบนตัวน็อต (ฐานยาว): รอบแนว PCA หมุน ±span° ทีละ 1° และเลื่อน ±w
    เลือกเส้นที่แถบกว้าง w ตลอดตัวน็อตเป็นแถบเรียบมากที่สุด (ชิ้นสั้นในกรอบเดียวให้มุมคลาดได้ และคลาดมากขึ้นตามระยะ)"""
    mu, n, w, el = line
    ys, xs = np.nonzero(m)
    band = E[ys, xs] > band_t
    t0 = np.arctan2(n[1], n[0])
    best = (-1.0, n, mu)
    for dt in np.deg2rad(np.arange(-span, span + 1.0, 1.0)):
        nn = np.array([np.cos(t0 + dt), np.sin(t0 + dt)])
        d0 = (xs - mu[0]) * nn[0] + (ys - mu[1]) * nn[1]
        for off in np.arange(-w, w + 1, 2.0):
            on = np.abs(d0 - off) <= w / 2
            if on.any():
                f = float(band[on].mean())
                if f > best[0]:
                    best = (f, nn, mu + off * nn)
    return best[2], best[1], w, el


def line_support(E, m, line, box, s, band_t):
    """สัดส่วนพิกเซลในแถบ |n·(p − μ)| ≤ w/2 ภายในกรอบที่เป็นแถบเรียบ (None ถ้าแถบแทบไม่เข้ากรอบ)"""
    mu, n, w, _ = line
    ys, xs = np.nonzero(_band_region(E.shape, box, s, m))
    if xs.size == 0:
        return None
    on = np.abs((xs - mu[0]) * n[0] + (ys - mu[1]) * n[1]) <= w / 2
    x1, y1, x2, y2 = [v * s for v in box]
    if on.sum() < 0.25 * min(x2 - x1, y2 - y1) * w:
        return None
    return float((E[ys[on], xs[on]] > band_t).mean())


# =============================================================================
# cache ข้ามการกด Run
#   Colab รัน script.py ใหม่ทุกครั้งที่กด Run แต่ module cv2 ไม่ถูกโหลดใหม่ จึงฝากผลไว้ใน cv2
#   กุญแจ = ชื่อฟังก์ชัน + พารามิเตอร์ + ขนาดภาพ + ลายนิ้วมือภาพ + ลายนิ้วมือโค้ดของทั้งไฟล์
#   แก้โค้ดหรือค่า default ของฟังก์ชันใดก็ได้ → กุญแจเปลี่ยน → คำนวณใหม่เอง
#   ยกเว้น my_filter, my_draw และ _rule_* ซึ่งไม่ถูกเรียกในงานที่เก็บใน cache (แก้ได้โดย cache ยังใช้ได้)
#   ตั้ง CACHE = False เพื่อปิด
# =============================================================================
CACHE = True
_STORE = cv2.__dict__.setdefault("_siitec_team_cache", {})
_SIG = []                   # ลายนิ้วมือโค้ด คำนวณครั้งเดียวต่อการกด Run


def _code_hash(co):
    """ลายนิ้วมือของ code object รวมฟังก์ชันย่อยข้างใน (ไม่ใช้ repr ที่มีที่อยู่หน่วยความจำ ซึ่งเปลี่ยนทุก Run)"""
    parts = [co.co_code]
    for k in co.co_consts:
        parts.append(_code_hash(k) if hasattr(k, "co_code") else repr(k))
    return hash(tuple(parts))


def _code_sig():
    if not _SIG:
        here = _code_sig.__code__.co_filename
        fns = sorted((n, f) for n, f in globals().items()
                     if getattr(f, "__code__", None) is not None and f.__code__.co_filename == here
                     and n not in ("my_filter", "my_draw") and not n.startswith("_rule_"))
        _SIG.append(hash(tuple((n, _code_hash(f.__code__), repr(f.__defaults__)) for n, f in fns)))
    return _SIG[0]


def cached(fn, image, *params):
    """ผลของ fn(image, *params) ถ้าเคยคำนวณกับภาพนี้แล้วคืนผลเดิม"""
    if not CACHE:
        return fn(image, *params)
    key = (fn.__name__, params, image.shape, hash(image[::37, ::37].tobytes()), _code_sig())
    if key not in _STORE:
        if len(_STORE) > 2000:
            _STORE.clear()
        _STORE[key] = fn(image, *params)
    return _STORE[key]


# =============================================================================
# กฎตัดสินกรอบ (ใช้ใน my_filter)
# =============================================================================
def _rule_evidence(image, detections, part):
    """หลักฐานจากภาพที่กฎต่างๆ ใช้ คำนวณเฉพาะที่ชิ้นงานนี้ต้องใช้ ผ่าน cache"""
    ev = {"image": image, "color": None, "dark_ink": None, "anomaly": None, "polar": None, "amber": None, "shoulder": None, "cap": None, "shell": None, "background": {}}
    if part == "metal_nut":
        ev["color"] = cached(_colour, image, COLOR_S)
        if DARK_INK_FRAC:
            ev["dark_ink"] = cached(dark_ink_mask, image, DARK_INK_DL, DARK_INK_DA)
    if any(d["label"] in TWO_TIER for d in detections):
        ev["anomaly"] = cached(_anomaly256, image, part, ANOM_MASK_R.get(part, 0.5))
    if part == "bottle" and any(d["label"] in POLAR_TIER and d["score"] >= POLAR_TIER[d["label"]][0] for d in detections):
        ev["polar"] = cached(_bottle_polar, image, 384)
    if part == "bottle" and AMBER_R_BAND is not None and (BL_WEAK_MAX is not None or SHATTER_AMBER_DEG is not None):
        ev["amber"] = cached(bottle_amber_gap, image, tuple(AMBER_R_BAND), AMBER_THR, AMBER_L_MIN)
    if (part == "bottle" and CONTAM_SHLDR_LO is not None
            and any(d["label"] == "bottle_contamination" and d["score"] >= CONTAM_SHLDR_LO for d in detections)):
        ev["shoulder"] = cached(bottle_shoulder_bridge, image, tuple(SHLDR_R_BAND), SHLDR_DL, SHLDR_MAX_DEG)
        if ev["anomaly"] is None:
            ev["anomaly"] = cached(_anomaly256, image, part, ANOM_MASK_R.get(part, 0.5))
    if part == "hazelnut":
        if CAP_CLASSES:
            ev["cap"] = cached(cap_mask, image, *CAP_PARAMS)
        ev["shell"] = cached(shell_mask, image)
    for c in STANDOUT:
        rest = sorted([d["score"] for d in detections if d["label"] == c], reverse=True)[1:]
        ev["background"][c] = float(np.median(rest)) if rest else 0.0
    return ev


def _rule_wide_lip_crescent(by_class, detections, ev, w, h):
    """ขวด: รอยบิ่นเสี้ยวพระจันทร์กว้างบนวงขอบปากและร่องนอก → กู้กรอบปากขวดบิ่น (ทำงานได้เมื่อว่างหรือมีเฉพาะปนเปื้อนขอบปาก)"""
    if WIDE_ARC_MIN is None:
        return
    if ev["amber"] is not None and ev["amber"][0] >= BL_AMBER_MIN_DEG:
        return
    active_cls = {k for k, v in by_class.items() if v}
    if active_cls:
        if active_cls != {"bottle_contamination"}:
            return
        for d in by_class["bottle_contamination"]:
            x1, y1, x2, y2 = d["box"]
            r_center = np.hypot((x1 + x2) / (2.0 * w) - 0.5, (y1 + y2) / (2.0 * h) - 0.5)
            if r_center < WIDE_CONTAM_R_MIN or _rule_has_shoulder_bridge(d, ev, w, h):
                return
    img_area = float(w * h)
    a_lo, a_hi = WIDE_AREA_RANGE
    cands = []
    for d in detections:
        if d["label"] != "bottle_broken_small" or d["score"] < WIDE_BS_LO:
            continue
        x1, y1, x2, y2 = d["box"]
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1) / img_area
        if a_lo <= area <= a_hi:
            cands.append(d)
    if not cands:
        return
    arc_deg, arc_mask, arc_max_L, arc_bbox, s, c = cached(
        bottle_wide_crescent, ev["image"], tuple(WIDE_LIP_R), WIDE_DL_MIN, WIDE_CLOSE_DEG
    )
    if arc_deg < WIDE_ARC_MIN or arc_max_L < WIDE_GLINT_L:
        return
    arc_n = int(arc_mask.sum())
    if arc_n <= 0:
        return
    best, best_key = None, (-1.0, -1.0)
    for d in cands:
        bins = _box_angle_bins(d["box"], s, c)
        arc_cov = float(arc_mask[bins].sum()) / arc_n
        if arc_cov < WIDE_ARC_COV:
            continue
        key = (iou(d["box"], arc_bbox), d["score"])
        if key > best_key:
            best, best_key = d, key
    if best is not None:
        by_class["bottle_broken_small"] = [best]


def _rule_polar_fallback(by_class, detections, ev, w, h):
    """ขวดที่ไม่เหลือกรอบใดเลย: กรอบ OWLv2 คะแนนต่ำที่ตรงกับยอดความเบี่ยงเบนตามมุมของขอบที่คลี่แล้ว = ปากขวดบิ่น"""
    if ev["polar"] is None or any(by_class.values()):
        return
    s, cc, R, pol = ev["polar"]
    for d in sorted(detections, key=lambda d: -d["score"]):
        c = d["label"]
        if c not in POLAR_TIER or d["score"] < POLAR_TIER[c][0] or not _rule_plausible(d, ev, w, h):
            continue
        z = polar_z(pol, d["box"], s, cc, R)
        if z is not None and z >= POLAR_TIER[c][1]:
            by_class[c] = [d]
            return


def _rule_liquid_bore(by_class, detections, ev, w, h):
    """ขวดที่ไม่เหลือกรอบใดเลย: ช่องกลางสว่างกว่าวงขอบปากมืดอย่างสม่ำเสมอและมีสีอุ่น → รับกรอบปนเปื้อนที่คลุมช่องกลางขวด"""
    if LIQ_INV_DL is None or any(by_class.values()):
        return
    _, _, R, pol = cached(_bottle_polar_lab, ev["image"], 384)
    inv_dL, warm_ratio, std_bore = bottle_bore_inversion(pol, R)
    if inv_dL < LIQ_INV_DL or warm_ratio < LIQ_WARM_RATIO or std_bore > LIQ_STD_MAX:
        return
    for d in sorted(detections, key=lambda d: -d["score"]):
        if d["label"] != "bottle_contamination" or d["score"] < LIQ_SCORE_LO:
            continue
        x1, y1, x2, y2 = d["box"]
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        area = (bw * bh) / (w * h)
        r_center = np.hypot((x1 + x2) / (2 * w) - 0.5, (y1 + y2) / (2 * h) - 0.5)
        aspect = bw / bh
        if r_center <= 0.06 and 0.12 <= area <= 0.28 and 0.80 <= aspect <= 1.25:
            by_class["bottle_contamination"] = [d]
            return


def _rule_lip_fracture_fallback(by_class, detections, ev, w, h):
    """ขวดที่ไม่เหลือกรอบใดเลย: รอยบิ่นสีเข้มบนขอบปากมืด (อนุพันธ์ตามมุม G_θ + ช่องในขวดเว้าออก ΔR_out) → เลือกกรอบที่ตรงช่วงมุม"""
    if LIP_EDGE_Z is None or any(by_class.values()):
        return
    if ev["amber"] is not None and ev["amber"][0] >= BL_AMBER_MIN_DEG:
        return
    img_area = float(w * h)
    cands = [
        d for d in detections
        if d["label"] == "bottle_broken_small" and d["score"] >= LIP_CHIP_LO
        and (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) / img_area <= 0.15
        and _rule_plausible(d, ev, w, h)
    ]
    if not cands:
        return
    edge_z_max, bore_excision_px, sector_bbox, sector_theta_span = cached(
        bottle_lip_fracture, ev["image"], LIP_R_BAND[0], LIP_R_BAND[1], LIP_DTHETA_DEG, LIP_BORE_L_MAX
    )
    triggered = (edge_z_max >= LIP_EDGE_Z and bore_excision_px >= BORE_EXC_MIN) or (
        LIP_EDGE_STRONG is not None and edge_z_max >= LIP_EDGE_STRONG
    )
    if not triggered:
        return
    s, c, _, _ = cached(_bottle_polar_lab, ev["image"], 384)
    sec_mask = _sector_bins_mask(*sector_theta_span)
    sec_n = int(sec_mask.sum())
    best, best_key = None, (0.0, -1.0)
    for d in cands:
        box_iou = iou(d["box"], sector_bbox)
        if box_iou < LIP_CHIP_IOU:
            continue
        bins = _box_angle_bins(d["box"], s, c)
        inter = int(sec_mask[bins].sum())
        if inter <= 0:
            continue
        ang_ov = inter / max(1, sec_n + len(bins) - inter)
        key = (ang_ov * (0.5 + 0.5 * box_iou), d["score"])
        if key > best_key:
            best, best_key = d, key
    if best is not None:
        by_class["bottle_broken_small"] = [best]


def _rule_has_shoulder_bridge(d, ev, w, h):
    """ขวด: กรอบปนเปื้อนมีเส้นสว่างพาดข้ามไหล่ขวดด้านนอกและผิดปกติชัดตามเกณฑ์ไหม"""
    return (CONTAM_SHLDR_LO is not None and ev["shoulder"] is not None and ev["anomaly"] is not None
            and d["score"] >= CONTAM_SHLDR_LO
            and float(_box_region(ev["shoulder"], d["box"], w, h).sum()) >= SHLDR_MIN_PX
            and box_anomaly(ev["anomaly"], d["box"], w, h) >= SHLDR_ANOM_MIN)


def _rule_need(d, ev, w, h):
    """เกณฑ์ที่กรอบ d ต้องผ่าน: THRESHOLD (+ STANDOUT) ซึ่งลดลงได้ถ้าภาพมีหลักฐานตรงกรอบนั้น"""
    c, score = d["label"], d["score"]
    need = THRESHOLD[c] + STANDOUT.get(c, 0.0) * ev["background"].get(c, 0.0)
    if c == "metal_nut_color":
        col_frac = colour_in_box(ev["color"], d["box"]) if ev["color"] is not None else 0.0
        if (col_frac >= COLOR_BOX_FRAC
              or (ev["dark_ink"] is not None and box_mean(ev["dark_ink"], d["box"], w, h) >= DARK_INK_FRAC)):
            need = need * COLOR_BOOST                   # v2: กรอบมีสีจริง หรือคราบหมึกสีเข้ม
    if c == "hazelnut_crack" and score < need:
        lo, dark_min = CRACK_GATE
        dm = None
        if score >= lo:
            dm = box_mean(cached(dark_map, ev["image"], DARK_DELTA), d["box"], w, h)
            if dm >= dark_min:
                need = lo                               # v4: ในกรอบมีเนื้อในสีมืดที่เผยออก
        if score < need and CRACK_LOC_GATE_LO is not None and score >= CRACK_LOC_GATE_LO:
            if dm is None:
                dm = box_mean(cached(dark_map, ev["image"], DARK_DELTA), d["box"], w, h)
            if (dm >= (CRACK_DARK[2] if CRACK_DARK else 0.0)
                    and box_mean(cached(local_dark_map, ev["image"], LOC_DARK_DELTA, DEEP_DARK_DELTA),
                                 d["box"], w, h) >= CRACK_LOC_GATE_MIN):
                need = CRACK_LOC_GATE_LO                # สะพานเกณฑ์รอยแตก: เนื้อเมล็ดเผยออกพร้อมรอยแยกมืดเฉพาะที่ชัด
    if c == "hazelnut_hole" and HOLE_SPOT_DELTA and HOLE_SPOT_LO is not None and HOLE_SPOT_LO <= score < need:
        x1, y1, x2, y2 = d["box"]
        if (max(0.0, x2 - x1) * max(0.0, y2 - y1) / (w * h) >= HOLE_SPOT_MIN_AREA
                and _has_hole_spot(cached(hole_spots, ev["image"], HOLE_SPOT_DELTA), d["box"], *HOLE_SUPPRESS_SPOT)):
            need = HOLE_SPOT_LO                         # รูเจาะ: มีจุดมืดทรงกลมชัดเจนในกรอบที่ใหญ่พอ
    if c == "bottle_contamination" and score < need and _rule_has_shoulder_bridge(d, ev, w, h):
        need = CONTAM_SHLDR_LO                          # ขวด: เส้นสว่างพาดข้ามไหล่ขวดด้านนอก (วัตถุแปลกปลอม)
    if c in TWO_TIER and ev["anomaly"] is not None and score < need:
        lo, anomaly_min = TWO_TIER[c]
        if score >= lo and box_anomaly(ev["anomaly"], d["box"], w, h) >= anomaly_min:
            need = lo                                   # v3: กฎสองชั้น ตรงนั้นไม่สมมาตรชัด
    return need


def _rule_plausible(d, ev, w, h):
    """ขนาด ตำแหน่ง และพื้นผิวใต้กรอบเป็นไปได้สำหรับจุดเสียแบบนี้ไหม"""
    c = d["label"]
    x1, y1, x2, y2 = d["box"]
    area = (x2 - x1) * (y2 - y1) / (w * h)
    lo, hi = SIZE_RANGE.get(c, (MIN_SIZE, MAX_SIZE))
    if not lo <= area <= hi:
        return False
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    r_center = np.hypot(cx / w - 0.5, cy / h - 0.5)
    r_lo, r_hi = RADIUS.get(c, (0, 1))
    if not r_lo <= r_center <= r_hi:
        return False
    if ev["shell"] is not None and ev["shell"][min(h - 1, int(cy)), min(w - 1, int(cx))] == 0:
        return False                                    # จุดกลางกรอบอยู่บนพื้นหลัง
    if ev["cap"] is not None and c in CAP_CLASSES and box_mean(ev["cap"], d["box"], w, h) > CAP_MAX:
        return False                                    # v7: กรอบอยู่บนขั้วผิวหยาบเป็นส่วนใหญ่
    if c in ANOM_MIN and ev["anomaly"] is not None and box_anomaly(ev["anomaly"], d["box"], w, h) < ANOM_MIN[c]:
        return False                                    # DINO-VI: ตรงนั้นไม่ผิดปกติเลย
    if c == "hazelnut_crack" and CRACK_DARK:
        split, small_min, large_min = CRACK_DARK
        is_large = area > split
        dark_min = large_min if is_large else small_min
        if dark_min > 0 and box_mean(cached(dark_map, ev["image"], DARK_DELTA), d["box"], w, h) < dark_min:
            return False                                # DINO-VI: ไม่มีเนื้อในสีมืดที่เผยออก
        if is_large and CRACK_LOC_MIN is not None:
            if box_mean(cached(local_dark_map, ev["image"], LOC_DARK_DELTA, DEEP_DARK_DELTA), d["box"], w, h) < CRACK_LOC_MIN:
                return False                            # รอยแตกกรอบใหญ่ต้องมีรอยแยก/โพรงมืดเฉพาะที่ (กันเงาโค้งปกติ)
    if c == "hazelnut_hole" and HOLE_SPOT_DELTA and HOLE_FILL_MIN is not None:
        if not _has_hole_spot(cached(hole_spots, ev["image"], HOLE_SPOT_DELTA), d["box"], HOLE_RBOX_MIN, 0.0, HOLE_FILL_MIN):
            return False                                # รูเจาะจริงต้องมีจุดมืดทรงกลมในกรอบ
    if (c == "bottle_broken_large" and BL_WEAK_MAX is not None
            and ev["amber"] is not None and d["score"] < BL_WEAK_MAX
            and ev["amber"][0] < BL_AMBER_MIN_DEG):
        return False                                    # วงแก้วสีส้มยังครบ: กรอบแตกใหญ่คะแนนต่ำไม่ใช่คอขวดแตก
    if (c == "bottle_contamination" and CONTAM_BORE_GRAD_MIN is not None
            and d["score"] < CONTAM_BORE_HI and r_center < 0.14 and area < 0.10):
        grad, inv_dL = cached(bottle_bore_grad, ev["image"], 384)
        liq_thr = 1.0 if LIQ_INV_DL is None else LIQ_INV_DL
        if inv_dL < liq_thr:
            g_sub = _box_region(grad, d["box"], w, h)
            g_p98 = float(np.percentile(g_sub, 98)) if g_sub.size else 0.0
            if g_p98 < CONTAM_BORE_GRAD_MIN:
                anom = (ev["anomaly"] if ev["anomaly"] is not None
                        else cached(_anomaly256, ev["image"], "bottle", ANOM_MASK_R["bottle"]))
                if box_anomaly(anom, d["box"], w, h) < CONTAM_BORE_ANOM_MIN:
                    return False                        # ช่องในขวดว่างเรียบและสมมาตร: เงาสะท้อนก้นขวดไม่ใช่สิ่งปนเปื้อน
    return True


def _touches(box, b):
    """กรอบทับกัน หรือจุดกลางของ box อยู่ใน b"""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return iou(box, b) > 0 or (b[0] <= cx <= b[2] and b[1] <= cy <= b[3])


def _rule_drop_containers(by_class, detections, ev, w, h):
    """ตัดกรอบ metal_nut_scratch ขนาดใหญ่ที่ครอบกรอบย่อย ≥ 2 กรอบแยกกัน แล้วดันกรอบย่อยขึ้นแทน"""
    if not CONT_AREA:
        return
    kept = by_class.get("metal_nut_scratch")
    if not kept:
        return

    def area(b):
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    def contain(p, c):
        iw = min(p[2], c[2]) - max(p[0], c[0])
        ih = min(p[3], c[3]) - max(p[1], c[1])
        ca = area(c)
        return (iw * ih / ca) if (iw > 0 and ih > 0 and ca > 0) else 0.0

    img_area = w * h
    cands_all = None
    anom_map = None
    mask = None
    pool = []
    changed = False

    for p in kept:
        pa = area(p["box"])
        if pa / img_area < CONT_AREA:
            pool.append(p)
            continue
        if CONT_MAX_FILL is not None:
            if mask is None:
                mask = cached(object_mask, ev["image"])[0]
            if box_mean(mask, p["box"], w, h) / 255.0 >= CONT_MAX_FILL:
                pool.append(p)
                continue
        if anom_map is None:
            anom_map = (ev["anomaly"] if ev["anomaly"] is not None
                        else cached(_anomaly256, ev["image"], "metal_nut", ANOM_MASK_R.get("metal_nut", 0.5)))
        if cands_all is None:
            cands_all = sorted((d for d in detections if d["label"] == "metal_nut_scratch"),
                               key=lambda d: -d["score"])
        p_anom = box_anomaly(anom_map, p["box"], w, h)
        min_score = CONT_CHILD_FRAC * p["score"]
        max_area = CONT_CHILD_AREA * pa
        children = []
        for c in cands_all:
            if c["score"] < min_score:
                break
            if area(c["box"]) >= max_area or contain(p["box"], c["box"]) < CONT_CONTAIN:
                continue
            if not _rule_plausible(c, ev, w, h) or box_anomaly(anom_map, c["box"], w, h) < p_anom:
                continue
            if not any(iou(c["box"], ch["box"]) >= CONT_DISJOINT_IOU for ch in children):
                children.append(c)
        if len(children) >= 2:
            pool.extend(children)
            changed = True
        else:
            pool.append(p)

    if changed:
        new_kept = []
        k_max = TOP_K.get("metal_nut_scratch", 1)
        for d in sorted(pool, key=lambda d: -d["score"]):
            if len(new_kept) < k_max and not any(iou(d["box"], k["box"]) > DUP_IOU for k in new_kept):
                new_kept.append(d)
        by_class["metal_nut_scratch"] = new_kept


def _rule_stain_rescue(by_class, detections, ev):
    """น็อต: ถ้ายังไม่เจอกรอบสีเปื้อน ใช้ก้อนคราบหมึก/สีที่ไม่สมมาตรทุกมุม 90° เลือกกรอบ OWLv2 ที่ทับตรงนั้น"""
    if not STAIN_MIN_PX or by_class.get("metal_nut_color"):
        return
    sb = cached(nut_stain_bbox, ev["image"], DARK_INK_DL, DARK_INK_DA, CHROMA_SYM_MIN, STAIN_MIN_PX)
    if sb is None:
        return
    # คัดกรอบ OWLv2 ที่คะแนนถึงเกณฑ์ก่อน แล้วเลือกอันที่ทับก้อนคราบมากสุด (เลือกก่อนแล้วค่อยดูคะแนนจะได้กรอบคะแนนต่ำที่ทับมากกว่า)
    cands = [g for g in detections if g["score"] >= STAIN_MIN_SCORE]
    best = max(cands, key=lambda g: (iou(g["box"], sb), g["score"]), default=None)
    if best is not None and iou(best["box"], sb) >= STAIN_PICK_IOU:
        by_class["metal_nut_color"] = [dict(best, label="metal_nut_color")]


def _rule_bent_evidence(by_class, detections, ev):
    """v4: ขางอต้องมีหลักฐานจากรูปทรงน็อต (ส่วนที่หมุน 90° แล้วไม่ทับตัวเอง ไม่นับส่วนที่เป็นคราบสี)
    มีหลักฐาน: ถ้ามีกรอบ bent ของ OWLv2 ที่คะแนน ≥ เกณฑ์ × SIL_LOW และแตะหลักฐาน ใช้อันคะแนนสูงสุดอันเดียว
    ไม่มีหลักฐาน: ตัด bent ทิ้งทั้งหมด (v4: ใช้รูปทรงวาดกรอบเองแล้วไม่ตรงเฉลย จึงใช้เป็นหลักฐานเท่านั้น)"""
    h, w = ev["image"].shape[:2]
    pad = 0.02 * max(w, h)
    sil = [b for b in cached(silhouette_blobs, ev["image"])
           if (ev["color"] is None or colour_in_box(ev["color"], b) < COLOR_BOX_FRAC)
           and (ev["dark_ink"] is None or box_mean(ev["dark_ink"], _expand_box(b, pad, w, h), w, h) < DARK_INK_FRAC)]
    if not sil:
        by_class.pop("metal_nut_bent", None)
        return
    t = THRESHOLD["metal_nut_bent"]
    bent = sorted([d for d in detections if d["label"] == "metal_nut_bent"], key=lambda d: -d["score"])
    near = [d for d in bent if d["score"] >= t * SIL_LOW and any(_touches(d["box"], b) for b in sil)]
    if near:
        by_class["metal_nut_bent"] = near[:1]


def _rule_hole_suppresses_crack(by_class, detections, ev):
    """ถ้ามีกรอบรูเจาะที่มีจุดมืดทรงกลมชัดเจน ตัดกรอบรอยแตกทิ้ง (กันทักรูเจาะเป็นรอยแตก)"""
    if not HOLE_SPOT_DELTA or HOLE_SUPPRESS_SCORE is None or "hazelnut_crack" not in by_class:
        return
    spots = cached(hole_spots, ev["image"], HOLE_SPOT_DELTA)
    if any(d["label"] == "hazelnut_hole" and d["score"] >= HOLE_SUPPRESS_SCORE
           and _has_hole_spot(spots, d["box"], *HOLE_SUPPRESS_SPOT) for d in detections):
        by_class.pop("hazelnut_crack", None)


def _rule_hole_hairline_rescue(by_class, detections, ev, w, h):
    """เฮเซลนัทที่ไม่เหลือกรอบใดเลย: ลากรอยแตกร้าวเส้นผมที่ความละเอียดจริงจากรูเจาะที่ยืนยันแล้ว เพื่อเลือกกรอบรูเจาะที่คลุมรอยแตก"""
    if (HOLE_EXT_MIN_PX is None or not HOLE_SPOT_DELTA or HOLE_SUPPRESS_SCORE is None
            or any(by_class.values())):
        return
    hole_cands = [d for d in detections if d["label"] == "hazelnut_hole" and d["score"] >= HOLE_EXT_LO]
    if not hole_cands:
        return

    def _pick_ext(b_ext):
        best = max(hole_cands, key=lambda g: (iou(g["box"], b_ext), g["score"]), default=None)
        return best if (best is not None and iou(best["box"], b_ext) >= HOLE_EXT_IOU) else None

    cap_params = CAP_PARAMS if CAP_CLASSES else None
    rbox_min, circ_min, fill_min = HOLE_SUPPRESS_SPOT
    bh_data = None
    if any(d["score"] >= HOLE_SUPPRESS_SCORE for d in hole_cands):
        spots = cached(hole_spots, ev["image"], HOLE_SPOT_DELTA)
        if any(d["score"] >= HOLE_SUPPRESS_SCORE and _has_hole_spot(spots, d["box"], *HOLE_SUPPRESS_SPOT)
               for d in hole_cands):
            bh_data = cached(_hole_bh_map, ev["image"], HOLE_BH_K, HOLE_BH_HIGH, HOLE_BH_LOW,
                             HOLE_BRIDGE_K, cap_params)
            if bh_data is not None:
                for d in sorted(hole_cands, key=lambda d: -d["score"]):
                    if d["score"] < HOLE_SUPPRESS_SCORE:
                        break
                    x1, y1, x2, y2 = d["box"]
                    side = max(1.0, min(x2 - x1, y2 - y1))
                    sb = d["box"] if HOLE_SEED_BOX_PAD is not None else None
                    sp = HOLE_SEED_BOX_PAD or 0.0
                    for cx, cy, r, circ, fill in spots:
                        if (x1 <= cx <= x2 and y1 <= cy <= y2
                                and r / side >= rbox_min and circ >= circ_min and fill >= fill_min):
                            _, b_ext = _trace_hole_hairline(bh_data, cx, cy, r, HOLE_EXT_MIN_PX, sb, sp)
                            if b_ext is not None:
                                picked = _pick_ext(b_ext)
                                if picked is not None:
                                    by_class["hazelnut_hole"] = [picked]
                                    return

    if not HOLE_KERNEL_ANCHOR:
        return
    if HOLE_KERNEL_CRACK_MAX is not None and any(
            d["label"] == "hazelnut_crack" and d["score"] >= HOLE_KERNEL_CRACK_MAX for d in detections):
        return
    kernel_cands = [d for d in sorted(hole_cands, key=lambda d: -d["score"])
                    if d["score"] >= 0.14 and (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) / (w * h) >= 0.015]
    if not kernel_cands:
        return
    if bh_data is None:
        bh_data = cached(_hole_bh_map, ev["image"], HOLE_BH_K, HOLE_BH_HIGH, HOLE_BH_LOW,
                         HOLE_BRIDGE_K, cap_params)
    if bh_data is None:
        return
    L8, inner, _, _, _ = bh_data
    med = float(np.median(L8[inner]))
    L_small = cv2.resize(L8, (256, 256), interpolation=cv2.INTER_AREA)
    loc_med = cv2.resize(cv2.medianBlur(L_small, 31), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    for d in kernel_cands:
        bw = d["box"][2] - d["box"][0]
        bh = d["box"][3] - d["box"][1]
        if bw <= 0 or bh <= 0 or (HOLE_KERNEL_ASPECT is not None and max(bw / bh, bh / bw) > HOLE_KERNEL_ASPECT):
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        if ev["cap"] is not None and box_mean(ev["cap"], d["box"], w, h) > CAP_MAX:
            continue
        in_sub = inner[y1:y2, x1:x2]
        n_in = int(in_sub.sum())
        if n_in < 100:
            continue
        L_sub = L8[y1:y2, x1:x2].astype(np.float32)
        dark = (L_sub < med - 30.0) & in_sub
        pale = (L_sub > loc_med[y1:y2, x1:x2] + 22.0) & in_sub
        if int(dark.sum()) < 25 or float(pale.sum()) / n_in < 0.12:
            continue
        dys, dxs = np.nonzero(dark)
        cx = float(x1 + dxs.mean())
        cy = float(y1 + dys.mean())
        r = float(np.sqrt(dark.sum() / np.pi))
        sb = d["box"] if HOLE_SEED_BOX_PAD is not None else None
        sp = HOLE_SEED_BOX_PAD or 0.0
        _, b_ext = _trace_hole_hairline(bh_data, cx, cy, r, HOLE_KERNEL_EXT_MIN, sb, sp)
        if b_ext is not None:
            picked = _pick_ext(b_ext)
            if picked is not None:
                by_class["hazelnut_hole"] = [picked]
                return
def _rule_scratch_pair(by_class, detections, ev, w, h):
    """น็อตที่ไม่เหลือกรอบใดเลย: กู้คู่กรอบรอยขีดย่อยที่แยกกันในกรอบแม่และอยู่บนแถบเรียบแนวเดียวกัน"""
    if LINE_PAIR_LO is None or not CONT_AREA or any(by_class.values()):
        return
    img_area = w * h
    cands = sorted((d for d in detections if d["label"] == "metal_nut_scratch"), key=lambda d: -d["score"])
    if len(cands) < 3:
        return

    def area(b):
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    def contain(p, c):
        iw = min(p[2], c[2]) - max(p[0], c[0])
        ih = min(p[3], c[3]) - max(p[1], c[1])
        ca = area(c)
        return (iw * ih / ca) if (iw > 0 and ih > 0 and ca > 0) else 0.0

    anom_map = None
    band = None
    lines = {}

    def get_line(idx, box):
        if idx not in lines:
            s, m, E = band
            ln = band_line(E, m, box, s, LINE_BAND_T, LINE_MIN_PX)
            if ln is not None and LINE_REFINE:
                ln = band_refine(E, m, ln, LINE_BAND_T, LINE_REFINE)
            lines[idx] = ln
        return lines[idx]

    for p in cands:
        if p["score"] < LINE_PAIR_CONT_LO:
            break
        pa = area(p["box"])
        if pa / img_area < CONT_AREA or not _rule_plausible(p, ev, w, h):
            continue
        if anom_map is None:
            anom_map = (ev["anomaly"] if ev["anomaly"] is not None
                        else cached(_anomaly256, ev["image"], "metal_nut", ANOM_MASK_R.get("metal_nut", 0.5)))
        p_anom = box_anomaly(anom_map, p["box"], w, h)
        if p_anom < LINE_PAIR_CONT_ANOM:
            continue
        max_area = CONT_CHILD_AREA * pa
        children = []
        for idx, c in enumerate(cands):
            if c["score"] < LINE_PAIR_LO:
                break
            if area(c["box"]) >= max_area or contain(p["box"], c["box"]) < CONT_CONTAIN:
                continue
            if not _rule_plausible(c, ev, w, h) or box_anomaly(anom_map, c["box"], w, h) < p_anom:
                continue
            children.append((idx, c))
        if len(children) < 2:
            continue
        if band is None:
            band = cached(_band_map, ev["image"], 512)
        s, m, E = band
        for i in range(len(children)):
            idx1, c1 = children[i]
            for j in range(i + 1, len(children)):
                idx2, c2 = children[j]
                if iou(c1["box"], c2["box"]) >= CONT_DISJOINT_IOU:
                    continue
                for idx_seed, seed in ((idx1, c1), (idx2, c2)):
                    ln = get_line(idx_seed, seed["box"])
                    if ln is None:
                        continue
                    s1 = line_support(E, m, ln, c1["box"], s, LINE_BAND_T)
                    s2 = line_support(E, m, ln, c2["box"], s, LINE_BAND_T)
                    if s1 is not None and s2 is not None and s1 >= LINE_PAIR_SUP and s2 >= LINE_PAIR_SUP:
                        by_class["metal_nut_scratch"] = [c1, c2]
                        return


def _rule_scratch_line(by_class, detections, ev, w, h):
    """น็อต: ถ้ามีกรอบรอยขีด 1 กรอบ ใช้แนวแถบเรียบของกรอบนั้นรับรองกรอบรอยขีดที่สองในแนวเดียวกัน
    ถ้าทั้งภาพยังไม่มีกรอบเลย กู้คู่กรอบรอยขีดย่อยที่แยกกันในกรอบแม่บนแถบเรียบแนวเดียวกัน (LINE_PAIR_*)"""
    if not any(by_class.values()):
        _rule_scratch_pair(by_class, detections, ev, w, h)
        return
    if LINE_SUP is None:
        return
    kept = by_class.get("metal_nut_scratch")
    if not kept or len(kept) != 1:
        return
    anchor = kept[0]
    s, m, E = cached(_band_map, ev["image"], 512)
    line = band_line(E, m, anchor["box"], s, LINE_BAND_T, LINE_MIN_PX)
    if line is None:
        return
    if LINE_REFINE:
        line = band_refine(E, m, line, LINE_BAND_T, LINE_REFINE)
    min_score = THRESHOLD["metal_nut_scratch"] * LINE_MULT
    for d in sorted(detections, key=lambda d: -d["score"]):
        if d["label"] != "metal_nut_scratch":
            continue
        if d["score"] < min_score:
            break
        if iou(d["box"], anchor["box"]) >= 0.1 or not _rule_plausible(d, ev, w, h):
            continue
        sup = line_support(E, m, line, d["box"], s, LINE_BAND_T)
        if sup is not None and sup >= LINE_SUP:
            kept.append(d)
            return


def _rule_bent_exterior_fallback(by_class, detections, ev, w, h):
    """น็อตที่ไม่เหลือกรอบใดเลย: กู้กรอบขางอที่ยื่นออกนอกเงา Otsu ในร่องระหว่างขา (ไม่สมมาตรอย่างน้อย 2 ใน 3 มุม 90°)"""
    if EXT_DELTA is None or any(by_class.values()):
        return
    cands_first = sorted(
        (d for d in detections if d["label"] == "metal_nut_bent" and d["score"] >= EXT_BENT_LO
         and _rule_plausible(d, ev, w, h)),
        key=lambda d: -d["score"],
    )
    if not cands_first:
        return
    _, center_c, gray_above_bg, filled, ext_mask = cached(nut_exterior_map, ev["image"], EXT_K_MARGIN)
    if not filled.any():
        return
    bright_f = ((gray_above_bg > EXT_DELTA) & ext_mask).astype(np.float32)
    if bright_f.sum() < EXT_MIN_PX:
        return
    rot_bright = [_rot(bright_f, center_c, a, cv2.BORDER_CONSTANT) > 0.5 for a in (90, 180, 270)]

    def ok(d):
        if box_mean(filled, d["box"], w, h) > EXT_FILL_MAX:
            return False
        e_sub = _box_region(ext_mask, d["box"], w, h)
        if not e_sub.any():
            return False
        g_sub = _box_region(gray_above_bg, d["box"], w, h)[e_sub]
        ext_px = int((g_sub > EXT_DELTA).sum())
        if ext_px < EXT_MIN_PX or float(np.percentile(g_sub, 95)) < EXT_PEAK_MIN:
            return False
        return sum(int(_box_region(rb, d["box"], w, h)[e_sub].sum()) < EXT_SYM_RATIO * ext_px
                   for rb in rot_bright) >= 2

    first = next((d for d in cands_first if ok(d)), None)
    if first is None:
        return
    kept = [first]
    if EXT_SECOND_LO is not None:
        cands_second = sorted(
            (d for d in detections if d["label"] == "metal_nut_bent" and d["score"] >= EXT_SECOND_LO),
            key=lambda d: -d["score"],
        )
        for d in cands_second:
            if iou(d["box"], first["box"]) >= EXT_SECOND_IOU or not _rule_plausible(d, ev, w, h):
                continue
            if ok(d):
                kept.append(d)
                break
    by_class["metal_nut_bent"] = kept


def _rule_shoulder_bridge(by_class, ev, w, h):
    """ขวด: กรอบปนเปื้อนที่มีเส้นสว่างพาดข้ามไหล่ขวดตัดกรอบบิ่นคะแนนต่ำกว่าเกณฑ์ที่ทับกัน (เทียบคะแนนหารเกณฑ์)"""
    if CONTAM_SHLDR_LO is None or ev["shoulder"] is None or ev["anomaly"] is None:
        return
    contams = [d for d in by_class.get("bottle_contamination", ()) if _rule_has_shoulder_bridge(d, ev, w, h)]
    smalls = by_class.get("bottle_broken_small")
    if not contams or not smalls:
        return
    t_c, t_s = THRESHOLD["bottle_contamination"], THRESHOLD["bottle_broken_small"]
    kept = [d_s for d_s in smalls
            if not (d_s["score"] < t_s and any(
                iou(d_c["box"], d_s["box"]) > ARB_IOU and d_c["score"] / t_c > d_s["score"] / t_s
                for d_c in contams))]
    if kept:
        by_class["bottle_broken_small"] = kept
    else:
        del by_class["bottle_broken_small"]


def _rule_arbitrate(by_class, part):
    """เรียงกรอบทั้งหมดตามคะแนน · ขวด: กรอบต่างแบบที่ทับกันเกิน ARB_IOU เก็บเฉพาะอันที่คะแนนสูงกว่า"""
    final = []
    for d in sorted((d for kept in by_class.values() for d in kept), key=lambda d: -d["score"]):
        if part in ARB_PARTS and any(k["label"] != d["label"] and iou(d["box"], k["box"]) > ARB_IOU for k in final):
            continue
        final.append(d)
    out = {}
    for d in final:
        out.setdefault(d["label"], []).append(d)
    return out


def _rule_amber_prune(by_class, ev):
    """ขวด: เมื่อเก็บ broken_large และวงแก้วสีส้มขาดกว้าง ≥ SHATTER_AMBER_DEG ตัดกรอบบิ่น/ปนเปื้อนที่ทับช่วงมุมรอยแตก"""
    if SHATTER_AMBER_DEG is None or ev["amber"] is None or not by_class.get("bottle_broken_large"):
        return
    gap_deg, gap_mask, s, c = ev["amber"]
    if gap_deg < SHATTER_AMBER_DEG:
        return
    arc = _pad_circular_mask(gap_mask, AMBER_PAD_DEG)
    for cls in ("bottle_broken_small", "bottle_contamination"):
        if cls in by_class:
            kept = [d for d in by_class[cls] if not arc[_box_angle_bins(d["box"], s, c)].any()]
            if kept:
                by_class[cls] = kept
            else:
                del by_class[cls]


def wbf_refine(d, detections):
    """v5: Weighted Boxes Fusion (ผู้ชนะอันดับ 1 Kaggle Global Wheat Detection 2020)
    เฉลี่ยพิกัดของกรอบแบบเดียวกันที่ซ้อนกับกรอบที่เลือก (IoU > WBF_IOU, คะแนน ≥ WBF_MIN × คะแนนกรอบที่เลือก)
    ถ่วงด้วยคะแนน"""
    group = [g for g in detections if g["label"] == d["label"] and g["score"] >= WBF_MIN * d["score"]
             and iou(g["box"], d["box"]) > WBF_IOU]
    if not any(g["box"] == d["box"] for g in group):
        group.append(d)
    if len(group) < 2:
        return d
    wsum = sum(g["score"] for g in group)
    return dict(d, box=[sum(g["box"][i] * g["score"] for g in group) / wsum for i in range(4)])


def _rule_finish(d, detections, w, h):
    """ใช้กรอบอ้างอิงจาก WBF/ขยายกรอบ เพื่อเลือกกรอบ OWLv2 ที่คลุมจุดเสียดีที่สุด (ไม่สร้างพิกัดใหม่)"""
    ref = list(d["box"])
    if d["label"] in COVER_WBF:
        ref = wbf_refine(d, detections)["box"]
    k = COVER_SCALE.get(d["label"], 1.0)
    if k != 1.0:
        x1, y1, x2, y2 = ref
        cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2 * k, (y2 - y1) / 2 * k
        ref = [max(0, cx - hw), max(0, cy - hh), min(w, cx + hw), min(h, cy + hh)]
    if ref == d["box"]:
        return d
    min_score = COVER_MIN_SCORE * d["score"]
    cands = [g for g in detections if g["score"] >= min_score]
    best = max(cands, key=lambda g: iou(g["box"], ref), default=None)
    if best is None:
        return d
    base = iou(d["box"], ref)
    best_iou = iou(best["box"], ref)
    if best_iou > base and best_iou - base >= COVER_GAIN:
        return dict(best, label=d["label"])
    return d


# =============================================================================
# ฟังก์ชันที่ระบบของผู้จัดเรียก
# =============================================================================
def my_filter(image, detections):
    """คัดกรอบที่ OWLv2 เสนอ ให้เหลือเฉพาะจุดเสียจริง (ขั้นตอนอยู่ที่หัวไฟล์)"""
    if not detections:
        return []
    h, w = image.shape[:2]
    part = part_of(detections[0]["label"])          # ผู้จัดส่งมาเฉพาะแบบของชิ้นงานในภาพนี้

    # 1) น็อตคว่ำ: ถ้าคว่ำ ทั้งภาพมีแค่จุดเสียนี้
    if part == "metal_nut":
        flipped, region = is_flipped(image)
        if flipped:
            d = pick_owl(detections, region, "metal_nut_flip")
            return [d] if d else []

    # 2) หลักฐานจากภาพ
    ev = _rule_evidence(image, detections, part)

    # 3) ไล่กรอบจากคะแนนสูงไปต่ำ
    by_class = {}
    for d in sorted(detections, key=lambda d: -d["score"]):
        c = d["label"]
        if c in OPENCV_CLASSES or d["score"] < _rule_need(d, ev, w, h) or not _rule_plausible(d, ev, w, h):
            continue
        kept = by_class.setdefault(c, [])
        if len(kept) < TOP_K.get(c, 1) and not any(iou(d["box"], k["box"]) > DUP_IOU for k in kept):
            kept.append(d)

    # 3.5) น็อต: ตัดกรอบรอยขีดขนาดใหญ่ที่ครอบกรอบย่อย ≥ 2 กรอบ แล้วดันกรอบย่อยขึ้นแทน
    if part == "metal_nut":
        _rule_drop_containers(by_class, detections, ev, w, h)

    # 4) ตัวพิมพ์บนเฮเซลนัท: OpenCV หาพิกเซลขาว แล้วใช้กรอบ OWLv2 ที่ทับตรงนั้นมากสุด
    if part == "hazelnut":
        p = cached(_print, image, PRINT_WHITE)
        d = pick_owl(detections, p["box"], "hazelnut_print") if p is not None else None
        if d is not None:
            by_class["hazelnut_print"] = [d]

    # 4.5) น็อต: กู้สีเปื้อนด้วยก้อนคราบหมึก/สีไม่สมมาตรทุกมุม 90° + pick_owl
    if part == "metal_nut":
        _rule_stain_rescue(by_class, detections, ev)

    # 5) ขางอต้องมีหลักฐานจากรูปทรงน็อต
    if part == "metal_nut":
        _rule_bent_evidence(by_class, detections, ev)

    # 6) ขวด: เส้นสว่างพาดไหล่ขวดตัดสินกรอบทับกัน กรอบต่างแบบที่ทับกันเก็บอันคะแนนสูงกว่า ตัดเศษปลายรอยแตก แล้วขวดที่ไม่เหลือกรอบใช้ยอดเชิงขั้ว
    if part == "bottle":
        _rule_shoulder_bridge(by_class, ev, w, h)
    by_class = _rule_arbitrate(by_class, part)
    if part == "bottle":
        _rule_amber_prune(by_class, ev)
        _rule_wide_lip_crescent(by_class, detections, ev, w, h)
        _rule_polar_fallback(by_class, detections, ev, w, h)
        _rule_liquid_bore(by_class, detections, ev, w, h)
        _rule_lip_fracture_fallback(by_class, detections, ev, w, h)

    # 7) แบบที่ทักผิดบ่อย ยอมให้แบบที่แม่นในภาพเดียวกัน
    if part == "hazelnut":
        _rule_hole_suppresses_crack(by_class, detections, ev)
        _rule_hole_hairline_rescue(by_class, detections, ev, w, h)
    for weak, strong in YIELD_TO.items():
        if weak in by_class and any(by_class.get(s) for s in strong):
            del by_class[weak]

    # 7.5) น็อต: กรอบรอยขีดที่มั่นใจช่วยรับรองกรอบที่สองในแนวแถบเรียบเดียวกัน
    if part == "metal_nut":
        _rule_scratch_line(by_class, detections, ev, w, h)

    # 7.7) น็อตที่ไม่เหลือกรอบ: กู้กรอบขางอที่ยื่นออกนอกเงาตัวน็อตในร่องระหว่างขา
    if part == "metal_nut":
        _rule_bent_exterior_fallback(by_class, detections, ev, w, h)

    # 8) ปรับกรอบแล้วส่งคืน
    return [_rule_finish(d, detections, w, h) for kept in by_class.values() for d in kept]


def my_draw(image, found, answers):
    """ภาพสำหรับ Colab: กรอบเฉลย (เขียว), กรอบที่เก็บ (ส้ม) พร้อมชื่อแบบ และไฟ OK/NG มุมขวาบน"""
    img = image.copy()
    h, w = img.shape[:2]
    F = cv2.FONT_HERSHEY_SIMPLEX
    t = max(2, h // 300)
    for a in answers:
        x1, y1, x2, y2 = map(int, a["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (40, 200, 120), t)
    for d in found:
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 140, 0), t + 1)
        name = d["label"][len(part_of(d["label"])) + 1:]   # ตัดชื่อชิ้นงานออก เช่น bent, broken_large
        cv2.putText(img, name, (x1, max(25, y1 - 8)), F, t / 3, (255, 140, 0), max(1, t // 2), cv2.LINE_AA)
    ok = len(found) == 0
    r = max(20, w // 14)
    c = (w - r - 15, r + 15)
    cv2.circle(img, c, r + 4, (255, 255, 255), -1)
    cv2.circle(img, c, r, (40, 200, 90) if ok else (230, 40, 40), -1)
    s = r / 28
    (tw, th), _ = cv2.getTextSize("OK" if ok else "NG", F, s, 3)
    cv2.putText(img, "OK" if ok else "NG", (c[0] - tw // 2, c[1] + th // 2), F, s, (255, 255, 255), 3, cv2.LINE_AA)
    return img

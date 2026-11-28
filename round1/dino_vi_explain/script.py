"""SIITec Hackathon 2569 รอบคัดเลือก: ตัวกรองกรอบของ OWLv2
DINO-VI: DINO-V + กฎใหม่ 3 ข้อที่ไม่ขึ้นกับการหมุนภาพ (ดู NOTE.md)
  - รอยแตกกรอบใหญ่ต้องเห็นเนื้อในสีมืด (CRACK_DARK)
  - สีเปื้อน/รอยขีด ตรงนั้นต้องผิดปกติอย่างน้อยระดับหนึ่ง (ANOM_MIN)
  - ขางอยอมให้สีเปื้อน (YIELD_TO)
  ทุกกฎรับเมื่อชุดหมุนหรือชุดฝึกขึ้น และไม่มีชุดไหนรวมทั้ง cross-validation ลด
  + EXPLAIN: ภาพที่ตรวจผิด my_draw เขียนค่าที่ my_filter ใช้ตัดสินไว้บนภาพ (ผลลัพธ์เท่า DINO-VI ทุกกรอบ)

ระบบของผู้จัดเรียก my_filter(image, detections) ทีละภาพ
  image       ภาพ RGB ขนาดจริง (numpy H×W×3 uint8)
  detections  กรอบที่ OWLv2 เสนอ [{"label", "score", "box": [x1, y1, x2, y2]}, ...]
              มีเฉพาะแบบของชิ้นงานในภาพนั้น (น็อต / เฮเซลนัท / ขวด)
คืน list ของกรอบที่เก็บไว้ ในรูปแบบเดียวกัน ([] = ภาพปกติ)

ขั้นตอนใน my_filter
  1. น็อตคว่ำ: OWLv2 หาไม่ได้ จึงวัดความหยาบผิวด้วย OpenCV ถ้าคว่ำ คืนกรอบรอบน็อตแล้วจบ
  2. หลักฐานจากภาพ: พิกเซลสี (น็อต), แผนที่ความไม่สมมาตร, ขั้วผิวหยาบและเปลือก (เฮเซลนัท)
  3. ไล่กรอบจากคะแนนสูงไปต่ำ: ผ่านเกณฑ์ (หลักฐานช่วยลดเกณฑ์ได้) → ขนาด → ระยะจากกลางภาพ
     → อยู่บนเปลือก → ไม่อยู่บนขั้ว → เก็บไม่เกิน TOP_K กรอบต่อแบบ
  4. ตัวพิมพ์บนเฮเซลนัท: ใช้กรอบจาก OpenCV แทน OWLv2
  5. ขางอ: ต้องมีหลักฐานจากรูปทรงน็อต
  6. ขวด: กรอบต่างแบบที่ทับกัน เก็บอันที่คะแนนสูงกว่า
  7. แบบที่ทักผิดบ่อยยอมให้แบบที่แม่น (YIELD_TO)
  8. ปรับกรอบ: WBF (รอยแตก) และขยายกรอบ (BOX_SCALE)

ที่มาของทุกค่า: round1/EXPERIMENTS.md, v2–v5/EXPERIMENTS_v*.md, v6/NOTE.md, v7/NOTE.md, ALL_DATA.md,
               dino_v/NOTE.md, dino_vi/NOTE.md
"""
import zlib
import numpy as np
import cv2


# =============================================================================
# ค่าตั้ง: ค่าที่ใช้จริงทั้งหมดอยู่ที่นี่ที่เดียว ไม่มีส่วนไหนเขียนทับภายหลัง
# =============================================================================
PARTS = ("metal_nut", "hazelnut", "bottle")
OPENCV_CLASSES = ("metal_nut_flip", "hazelnut_print")   # ไม่ใช้กรอบของ OWLv2 (OpenCV หาเอง)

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

# สีเปื้อน (v2): กรอบที่มีพิกเซลสีจริงใช้เกณฑ์ต่ำลง
COLOR_S = 90                # ความอิ่มสี (S ใน HSV) เกินนี้ = มีสี (ผิวโลหะปกติ S ต่ำ)
COLOR_BOX_FRAC = 0.01       # สัดส่วนพิกเซลสีในกรอบ ที่ถือว่ากรอบมีสีจริง
COLOR_BOOST = 0.5           # กรอบที่มีสีจริงใช้เกณฑ์ × ค่านี้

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

# น็อต
FLIP_TEXTURE = 3.35         # ผิวเรียบกว่านี้ = คว่ำ (วัดหลังปรับให้น็อตกว้าง NUT_SIZE px)
NUT_SIZE = 600              # v2: ปรับขนาดก่อนวัด ทนภาพย่อ/ขยาย 0.6–1.5 เท่า
SIL_LOW = 0.8               # v4: มีหลักฐานรูปทรง → กรอบขางอที่แตะหลักฐานผ่านได้ที่เกณฑ์ × ค่านี้

# ขวด (v3): กรอบต่างแบบที่ทับกันเกิน ARB_IOU = จุดเสียเดียวกัน → เก็บอันคะแนนสูงกว่า
#           (ใช้กับน็อตและเฮเซลนัทแล้วคะแนนตก)
ARB_PARTS = ("bottle",)
ARB_IOU = 0.1

# แบบที่ทักผิดบ่อย ถูกตัดทิ้งเมื่อในภาพเดียวกันเจอแบบที่แม่นแล้ว (v2)
YIELD_TO = {
    "hazelnut_crack":       ["hazelnut_print", "hazelnut_hole", "hazelnut_cut"],
    "metal_nut_scratch":    ["metal_nut_bent", "metal_nut_color"],
    "bottle_contamination": ["bottle_broken_small"],   # ไม่ยอม broken_large (ทักผิดบนภาพสิ่งปนเปื้อนบ่อย)
    "metal_nut_bent":       ["metal_nut_color"],       # DINO-VI: บนภาพสีเปื้อน OWLv2 ทักขางอข้างคราบสี
}

# ปรับกรอบก่อนส่งคืน
WBF_CLASSES = ("hazelnut_crack",)   # v5: Weighted Boxes Fusion (ลองทุกแบบแล้ว ช่วยเฉพาะรอยแตก)
WBF_IOU = 0.1               # รวมกรอบที่ซ้อนกันเกินนี้ (ผู้จัดตัดกรอบที่ซ้อนกันเกิน 0.3 ไปก่อนแล้ว)
WBF_MIN = 0.5               # เฉพาะกรอบที่คะแนน ≥ ค่านี้ × คะแนนกรอบที่เลือก
BOX_SCALE = {"bottle_contamination": 1.4, "metal_nut_bent": 1.4}   # เฉลยคลุมทั้งชิ้น OWLv2 มักจับแค่บางส่วน

# ตัวช่วยดูเหตุผล: my_filter จดค่าที่ใช้ตัดสินทุกกรอบ แล้ว my_draw เขียนค่าเหล่านั้นบนภาพที่ตรวจผิด
# (ไม่มีผลกับกรอบที่ส่งคืน · บันทึกอ่านได้จาก notebook ที่ cv2._dino_explain)
EXPLAIN = True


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


def shell_mask(image, diff=25):
    """เฮเซลนัท: พิกเซลที่สีต่างจากพื้นหลัง (ค่ากลางของแถบขอบภาพ 8 px) เกิน diff แล้วถมเส้นรอบรูปที่ใหญ่สุด
    (ไม่ใช้ Otsu เพราะตัวพิมพ์สีขาวดึงเส้นแบ่งขึ้นจนเปลือกกลายเป็นพื้นหลัง)"""
    b = cv2.GaussianBlur(image, (9, 9), 0).astype(np.int16)
    border = np.concatenate([b[:8].reshape(-1, 3), b[-8:].reshape(-1, 3),
                             b[:, :8].reshape(-1, 3), b[:, -8:].reshape(-1, 3)])
    m = (np.abs(b - np.median(border, 0)).max(-1) > diff).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return _fill_largest(m)[0]


def white_pixels(image, shell):
    """พิกเซลขาว (S < 60, V > 170) บนเปลือกที่หดขอบ → (แผนที่ 0/255, สัดส่วนต่อพื้นที่เปลือก)"""
    inner = cv2.erode(shell, np.ones((15, 15), np.uint8)) > 0
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    white = ((hsv[..., 1] < 60) & (hsv[..., 2] > 170) & inner).astype(np.uint8) * 255
    return white, (white > 0).sum() / max(1, inner.sum())


def find_print(image, shell, white_frac):
    """ตัวพิมพ์ = พิกเซลขาว (S < 60, V > 170) บนเปลือกเกิน white_frac → กรอบรอบกลุ่มที่ใหญ่สุด หรือ None"""
    white, frac = white_pixels(image, shell)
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


def dark_map(image, delta, size=256):
    """บริเวณมืดกว่าค่ากลางของเปลือกเกิน delta (เนื้อในที่เผยออกจากรอยแตก) → แผนที่ size×size ค่า 0/1"""
    im = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    L = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    shell = cv2.resize(cached(shell_mask, image), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    inner = cv2.erode(shell.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    med = np.median(L[inner]) if inner.any() else 128
    return ((L < med - delta) & inner).astype(np.float32)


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
    pol = cv2.warpPolar(lab, (int(R), 720), (float(c[0]), float(c[1])), R, cv2.WARP_POLAR_LINEAR)
    med = np.median(pol, axis=0, keepdims=True)
    mad = np.median(np.abs(pol - med), axis=0, keepdims=True) + 2
    d = np.sqrt((((pol - med) / mad) ** 2).sum(-1)).astype(np.float32)
    return cv2.warpPolar(d, (w, h), (float(c[0]), float(c[1])), R, cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP)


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
    ev = {"image": image, "color": None, "anomaly": None, "cap": None, "shell": None, "background": {}}
    if part == "metal_nut":
        ev["color"] = cached(_colour, image, COLOR_S)
    if any(d["label"] in TWO_TIER for d in detections):
        ev["anomaly"] = cached(_anomaly256, image, part, ANOM_MASK_R.get(part, 0.5))
    if part == "hazelnut":
        if CAP_CLASSES:
            ev["cap"] = cached(cap_mask, image, *CAP_PARAMS)
        ev["shell"] = cached(shell_mask, image)
    for c in STANDOUT:
        rest = sorted([d["score"] for d in detections if d["label"] == c], reverse=True)[1:]
        ev["background"][c] = float(np.median(rest)) if rest else 0.0
    return ev


def _rule_need(d, ev, w, h, notes=None):
    """เกณฑ์ที่กรอบ d ต้องผ่าน: THRESHOLD (+ STANDOUT) ซึ่งลดลงได้ถ้าภาพมีหลักฐานตรงกรอบนั้น
    notes: list ที่จดว่าเกณฑ์ถูกปรับเพราะอะไร (ใช้ตอน EXPLAIN)"""
    c, score = d["label"], d["score"]
    need = THRESHOLD[c] + STANDOUT.get(c, 0.0) * ev["background"].get(c, 0.0)
    if c == "metal_nut_color" and ev["color"] is not None and colour_in_box(ev["color"], d["box"]) >= COLOR_BOX_FRAC:
        need = need * COLOR_BOOST                       # v2: กรอบมีสีจริง
        if notes is not None:
            notes.append(f"colour px>={COLOR_BOX_FRAC}: need x{COLOR_BOOST}")
    if c == "hazelnut_crack" and score < need:
        lo, dark_min = CRACK_GATE
        if score >= lo and box_mean(cached(dark_map, ev["image"], DARK_DELTA), d["box"], w, h) >= dark_min:
            need = lo                                   # v4: ในกรอบมีเนื้อในสีมืดที่เผยออก
            if notes is not None:
                notes.append(f"dark>={dark_min}: need {lo}")
    if c in TWO_TIER and ev["anomaly"] is not None and score < need:
        lo, anomaly_min = TWO_TIER[c]
        if score >= lo and box_anomaly(ev["anomaly"], d["box"], w, h) >= anomaly_min:
            need = lo                                   # v3: กฎสองชั้น ตรงนั้นไม่สมมาตรชัด
            if notes is not None:
                notes.append(f"two-tier anom>={anomaly_min}: need {lo:.4g}")
        elif notes is not None:
            notes.append(f"two-tier needs s>={lo:.4g} and anom>={anomaly_min}")
    return need


def _rule_reject(d, ev, w, h):
    """ขนาด ตำแหน่ง และพื้นผิวใต้กรอบเป็นไปได้สำหรับจุดเสียแบบนี้ไหม → None = ได้ หรือข้อความเหตุผลที่ตัด"""
    c = d["label"]
    x1, y1, x2, y2 = d["box"]
    lo, hi = SIZE_RANGE.get(c, (MIN_SIZE, MAX_SIZE))
    area = (x2 - x1) * (y2 - y1) / (w * h)
    if not lo <= area <= hi:
        return f"size {area:.3f} not in {lo}-{hi}"
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    r_lo, r_hi = RADIUS.get(c, (0, 1))
    rad = np.hypot(cx / w - 0.5, cy / h - 0.5)
    if not r_lo <= rad <= r_hi:
        return f"radius {rad:.2f} not in {r_lo}-{r_hi}"
    if ev["shell"] is not None and ev["shell"][min(h - 1, int(cy)), min(w - 1, int(cx))] == 0:
        return "centre is off the shell"                # จุดกลางกรอบอยู่บนพื้นหลัง
    if ev["cap"] is not None and c in CAP_CLASSES:
        cap = box_mean(ev["cap"], d["box"], w, h)
        if cap > CAP_MAX:
            return f"on rough cap {cap:.2f}>{CAP_MAX}"  # v7: กรอบอยู่บนขั้วผิวหยาบเป็นส่วนใหญ่
    if c in ANOM_MIN and ev["anomaly"] is not None:
        a = box_anomaly(ev["anomaly"], d["box"], w, h)
        if a < ANOM_MIN[c]:
            return f"anom {a:.1f}<{ANOM_MIN[c]}"         # DINO-VI: ตรงนั้นไม่ผิดปกติเลย
    if c == "hazelnut_crack" and CRACK_DARK:
        split, small_min, large_min = CRACK_DARK
        dark_min = large_min if area > split else small_min
        if dark_min > 0:
            dark = box_mean(cached(dark_map, ev["image"], DARK_DELTA), d["box"], w, h)
            if dark < dark_min:
                return f"dark {dark:.3f}<{dark_min}"     # DINO-VI: ไม่มีเนื้อในสีมืดที่เผยออก
    return None


def _touches(box, b):
    """กรอบทับกัน หรือจุดกลางของ box อยู่ใน b"""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return iou(box, b) > 0 or (b[0] <= cx <= b[2] and b[1] <= cy <= b[3])


def _rule_bent_evidence(by_class, detections, ev):
    """v4: ขางอต้องมีหลักฐานจากรูปทรงน็อต (ส่วนที่หมุน 90° แล้วไม่ทับตัวเอง ไม่นับส่วนที่เป็นคราบสี)
    มีหลักฐาน: ถ้ามีกรอบ bent ของ OWLv2 ที่คะแนน ≥ เกณฑ์ × SIL_LOW และแตะหลักฐาน ใช้อันคะแนนสูงสุดอันเดียว
    ไม่มีหลักฐาน: ตัด bent ทิ้งทั้งหมด (v4: ใช้รูปทรงวาดกรอบเองแล้วไม่ตรงเฉลย จึงใช้เป็นหลักฐานเท่านั้น)"""
    sil = [b for b in cached(silhouette_blobs, ev["image"])
           if ev["color"] is None or colour_in_box(ev["color"], b) < COLOR_BOX_FRAC]
    if not sil:
        by_class.pop("metal_nut_bent", None)
        return
    t = THRESHOLD["metal_nut_bent"]
    bent = sorted([d for d in detections if d["label"] == "metal_nut_bent"], key=lambda d: -d["score"])
    near = [d for d in bent if d["score"] >= t * SIL_LOW and any(_touches(d["box"], b) for b in sil)]
    if near:
        by_class["metal_nut_bent"] = near[:1]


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
    """WBF (รอยแตก) แล้วขยายกรอบรอบจุดกลางตาม BOX_SCALE ไม่ให้ล้นภาพ"""
    if d["label"] in WBF_CLASSES:
        d = wbf_refine(d, detections)
    k = BOX_SCALE.get(d["label"], 1.0)
    if k != 1.0:
        x1, y1, x2, y2 = d["box"]
        cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2 * k, (y2 - y1) / 2 * k
        d = dict(d, box=[max(0, cx - hw), max(0, cy - hh), min(w, cx + hw), min(h, cy + hh)])
    return d


# =============================================================================
# EXPLAIN: บันทึกค่าที่ my_filter ใช้ตัดสิน แล้ว my_draw เขียนบนภาพที่ตรวจผิด
#   บันทึกเก็บไว้ใน cv2 (เหมือน cache) กุญแจ = picture_key(ภาพ) · อ่านจาก notebook ได้ที่ cv2._dino_explain
# =============================================================================
_EXPLAIN = cv2.__dict__.setdefault("_dino_explain", {})
_ORANGE, _GREEN, _YELLOW, _GREY = (255, 140, 0), (40, 200, 120), (255, 230, 60), (210, 210, 210)


def picture_key(image):
    """กุญแจของภาพ: ขนาด + crc32 ของพิกเซลทุก 7 จุด (ค่าเดิมทุก Run และคำนวณซ้ำใน notebook ได้)"""
    return f"{image.shape[0]}x{image.shape[1]}:{zlib.crc32(np.ascontiguousarray(image[::7, ::7]).tobytes())}"


def _explain_values(d, ev, w, h, part):
    """ค่าหลักฐานตรงกรอบ d: สัดส่วนพื้นที่, ระยะจากกลาง, ค่าผิดปกติ, สัดส่วนมืด, ขั้ว, พิกเซลสี"""
    x1, y1, x2, y2 = d["box"]
    v = {"area": round((x2 - x1) * (y2 - y1) / (w * h), 4),
         "rad": round(float(np.hypot((x1 + x2) / 2 / w - 0.5, (y1 + y2) / 2 / h - 0.5)), 3)}
    if ev["anomaly"] is not None:
        v["anom"] = round(float(box_anomaly(ev["anomaly"], d["box"], w, h)), 2)
    if part == "hazelnut":
        v["dark"] = round(float(box_mean(cached(dark_map, ev["image"], DARK_DELTA), d["box"], w, h)), 3)
        if ev["cap"] is not None:
            v["cap"] = round(float(box_mean(ev["cap"], d["box"], w, h)), 2)
    if ev["color"] is not None:
        v["col"] = round(colour_in_box(ev["color"], d["box"]), 3)
    return v


def _explain_picture(image, part, ev):
    """ค่าระดับภาพ: ความหยาบผิว (น็อตคว่ำ), หลักฐานรูปทรง (ขางอ), พิกเซลสี, พิกเซลขาว (ตัวพิมพ์)"""
    p = {}
    if part == "metal_nut":
        p["texture"] = round(float(cached(_flip_info, image, NUT_SIZE)[0]), 2)
        p["flip_if_below"] = FLIP_TEXTURE
        p["shape_blobs"] = len(cached(silhouette_blobs, image))
        if ev is not None and ev["color"] is not None:
            p["colour_px"] = round(float(np.mean(ev["color"])), 4)
    if part == "hazelnut":
        p["white"] = round(float(white_pixels(image, cached(shell_mask, image))[1]), 4)
        p["print_if_above"] = PRINT_WHITE
    return p


def _explain_start(image, part, detections):
    """เริ่มบันทึกของภาพนี้: ทุกกรอบของ OWLv2 พร้อมอันดับในแบบเดียวกัน → (บันทึก, {id(กรอบ): บรรทัด})"""
    if len(_EXPLAIN) > 3000:
        _EXPLAIN.clear()
    log = {"part": part, "picture": {}, "boxes": []}
    _EXPLAIN[picture_key(image)] = log
    ent, rank = {}, {}
    for d in sorted(detections, key=lambda d: -d["score"]):
        rank[d["label"]] = rank.get(d["label"], 0) + 1
        e = {"label": d["label"], "score": round(float(d["score"]), 4), "box": [round(float(x), 1) for x in d["box"]],
             "rank": rank[d["label"]], "why": "not checked"}
        ent[id(d)] = e
        log["boxes"].append(e)
    return log, ent


# =============================================================================
# ฟังก์ชันที่ระบบของผู้จัดเรียก
# =============================================================================
def my_filter(image, detections):
    """คัดกรอบที่ OWLv2 เสนอ ให้เหลือเฉพาะจุดเสียจริง (ขั้นตอนอยู่ที่หัวไฟล์)"""
    if not detections:
        return []
    h, w = image.shape[:2]
    part = part_of(detections[0]["label"])          # ผู้จัดส่งมาเฉพาะแบบของชิ้นงานในภาพนี้
    log, ent = _explain_start(image, part, detections) if EXPLAIN else (None, {})

    def why(d, reason):                             # EXPLAIN: จดว่ากรอบ d ถูกตัดเพราะอะไร (None = เก็บ)
        if id(d) in ent:
            ent[id(d)]["why"] = reason

    # 1) น็อตคว่ำ: ถ้าคว่ำ ทั้งภาพมีแค่จุดเสียนี้
    if part == "metal_nut":
        flipped, box = is_flipped(image)
        if flipped:
            out = [{"label": "metal_nut_flip", "score": 1.0, "box": box}]
            if log is not None:
                log["picture"] = _explain_picture(image, part, None)
                for e in log["boxes"]:
                    e["why"] = "nut is flipped: only flip is returned"
                log["boxes"].append(dict(out[0], rank=0, why=None, source="OpenCV texture"))
            return out

    # 2) หลักฐานจากภาพ
    ev = _rule_evidence(image, detections, part)

    # 3) ไล่กรอบจากคะแนนสูงไปต่ำ
    by_class = {}
    for d in sorted(detections, key=lambda d: -d["score"]):
        c = d["label"]
        if c in OPENCV_CLASSES:
            why(d, "found by OpenCV instead")
            continue
        notes = [] if log is not None else None
        need = _rule_need(d, ev, w, h, notes)
        if id(d) in ent:
            ent[id(d)].update(need=round(float(need), 5), notes=notes)
        if d["score"] < need:
            why(d, "score < need")
            continue
        reject = _rule_reject(d, ev, w, h)
        if reject:
            why(d, reject)
            continue
        kept = by_class.setdefault(c, [])
        if len(kept) >= TOP_K.get(c, 1):
            why(d, f"TOP_K {TOP_K.get(c, 1)} already kept")
        elif any(iou(d["box"], k["box"]) > DUP_IOU for k in kept):
            why(d, "same place as a kept box")
        else:
            kept.append(d)
            why(d, None)

    # 4) ตัวพิมพ์บนเฮเซลนัท: กรอบจาก OpenCV แทน OWLv2 (v2: print 0.53 → 1.00)
    if part == "hazelnut":
        p = cached(_print, image, PRINT_WHITE)
        if p is not None:
            by_class["hazelnut_print"] = [p]
            if log is not None:
                log["boxes"].append(dict(p, rank=0, why=None, source="OpenCV white pixels"))

    # 5) ขางอต้องมีหลักฐานจากรูปทรงน็อต
    if part == "metal_nut":
        before = list(by_class.get("metal_nut_bent", []))
        _rule_bent_evidence(by_class, detections, ev)
        after = by_class.get("metal_nut_bent", [])
        for d in before:
            if not any(d is a for a in after):
                why(d, "bent: no shape evidence" if not after else "bent: box on shape evidence chosen")
        for d in after:
            if not any(d is b for b in before) and id(d) in ent:
                why(d, None)
                ent[id(d)]["notes"] = (ent[id(d)].get("notes") or []) + [f"on shape evidence: need x{SIL_LOW}"]

    # 6) ขวด: กรอบต่างแบบที่ทับกัน เก็บอันที่คะแนนสูงกว่า
    before = [d for kept in by_class.values() for d in kept]
    by_class = _rule_arbitrate(by_class, part)
    after = [d for kept in by_class.values() for d in kept]
    for d in before:
        if not any(d is a for a in after):
            win = next((a for a in after if a["label"] != d["label"] and iou(a["box"], d["box"]) > ARB_IOU), None)
            why(d, f"overlaps {win['label']} {win['score']:.3f}" if win else "overlap rule")

    # 7) แบบที่ทักผิดบ่อย ยอมให้แบบที่แม่นในภาพเดียวกัน
    for weak, strong in YIELD_TO.items():
        if weak in by_class and any(by_class.get(s) for s in strong):
            winner = next(s for s in strong if by_class.get(s))
            for d in by_class[weak]:
                why(d, f"yields to {winner}")
            del by_class[weak]

    # 8) ปรับกรอบแล้วส่งคืน
    kept_all = [d for kept in by_class.values() for d in kept]
    out = [_rule_finish(d, detections, w, h) for d in kept_all]
    if log is not None:
        for d, o in zip(kept_all, out):
            if id(d) in ent:
                ent[id(d)]["final_box"] = [round(float(x), 1) for x in o["box"]]
        for d in detections:
            if id(d) in ent:
                ent[id(d)]["values"] = _explain_values(d, ev, w, h, part)
        log["picture"] = _explain_picture(image, part, ev)
    return out


def _match(found, answers):
    """เหมือนโค้ดคิดคะแนนของผู้จัด: กรอบคะแนนสูงก่อน จับคู่กับเฉลยแบบเดียวกันที่ IoU ≥ 0.3"""
    f_hit, a_hit = [False] * len(found), [False] * len(answers)
    for i in sorted(range(len(found)), key=lambda i: -found[i].get("score", 0)):
        best, bj = 0.3, -1
        for j, a in enumerate(answers):
            if not a_hit[j] and a["label"] == found[i]["label"]:
                v = iou(found[i]["box"], a["box"])
                if v >= best:
                    best, bj = v, j
        if bj >= 0:
            f_hit[i] = a_hit[bj] = True
    return f_hit, a_hit


def _values_text(e):
    v = e.get("values") or {}
    return " ".join(f"{k} {v[k]}" for k in ("area", "rad", "anom", "dark", "cap", "col") if k in v)


def explain_lines(image, found, answers):
    """ภาพที่ตรวจผิด → [(ข้อความ, กรอบที่อ้างถึง, สี)] หนึ่งบรรทัดต่อทักผิด/พลาด จากบันทึกของ my_filter"""
    f_hit, a_hit = _match(found, answers)
    if all(f_hit) and all(a_hit):
        return []
    log = _EXPLAIN.get(picture_key(image))
    if log is None:
        return [("no my_filter record for this picture: press Run", None, _GREY)]
    out = [("picture: " + " ".join(f"{k} {v}" for k, v in log["picture"].items()), None, _GREY)] if log["picture"] else []
    n = 0
    for d, hit in zip(found, f_hit):
        if hit:
            continue
        n += 1
        name = d["label"][len(part_of(d["label"])) + 1:]
        head = f"{n} FA {name}" if answers else f"{n} KEPT {name} (good picture?)"
        e = next((e for e in log["boxes"] if e["label"] == d["label"] and e.get("why", 1) is None
                  and max(abs(a - b) for a, b in zip(e.get("final_box", e["box"]), d["box"])) < 2), None)
        if e is None:
            out.append((head + f" s {d['score']:.3f}", d["box"], _ORANGE))
            continue
        need = f" >= need {e['need']:.4g}" if "need" in e else f" ({e.get('source', '')})"
        notes = (" [" + "; ".join(e["notes"]) + "]") if e.get("notes") else ""
        out.append((f"{head} #{e['rank']} s {e['score']:.4g}{need}{notes} | {_values_text(e)}", d["box"], _ORANGE))
    for a, hit in zip(answers, a_hit):
        if hit:
            continue
        n += 1
        name = a["label"][len(part_of(a["label"])) + 1:]
        same = [e for e in log["boxes"] if e["label"] == a["label"]]
        near = [e for e in same if iou(e["box"], a["box"]) >= 0.3]
        if not near:
            best = max([iou(e["box"], a["box"]) for e in same], default=0.0)
            out.append((f"{n} MISS {name}: OWLv2 has no {name} box here (best IoU {best:.2f})", a["box"], _GREEN))
            continue
        e = max(near, key=lambda e: e["score"])
        reason = e.get("why") or "kept, but final box moved off the answer"
        need = f" need {e['need']:.4g}" if "need" in e else ""
        notes = (" [" + "; ".join(e["notes"]) + "]") if e.get("notes") else ""
        out.append((f"{n} MISS {name}: best box #{e['rank']} s {e['score']:.4g}{need} -> {reason}{notes} | {_values_text(e)}",
                    e["box"], _GREEN))
    return out


def _draw_explain(img, image, found, answers):
    """เขียนบรรทัดของ explain_lines บนแถบมืดล่างภาพ + เลขกำกับกรอบที่อ้างถึง และ print บรรทัดเดียวกัน"""
    lines = explain_lines(image, found, answers)
    if not lines:
        return img
    h, w = img.shape[:2]
    F = cv2.FONT_HERSHEY_SIMPLEX
    t = max(2, h // 300)
    for text, box, colour in lines:
        if box is None:
            continue
        x1, y1, x2, y2 = map(int, box)
        tag = text.split(" ", 1)[0]
        if colour == _GREEN:                            # กรอบของ OWLv2 ที่ใกล้เฉลยที่พลาดที่สุด
            cv2.rectangle(img, (x1, y1), (x2, y2), _YELLOW, max(1, t // 2))
        (tw, th), _ = cv2.getTextSize(tag, F, t / 3, max(1, t // 2))
        cv2.rectangle(img, (x1, y1), (x1 + tw + 8, y1 + th + 8), (20, 20, 20), -1)
        cv2.putText(img, tag, (x1 + 4, y1 + th + 4), F, t / 3, colour, max(1, t // 2), cv2.LINE_AA)
    scale = float(np.clip(w / 1300, 0.45, 0.85))
    rows = []
    for text, _, colour in lines:                   # ตัดบรรทัดให้พอดีความกว้างภาพ
        cur = ""
        for word in text.split(" "):
            nxt = (cur + " " + word).strip()
            if cur and cv2.getTextSize(nxt, F, scale, 1)[0][0] > w - 16:
                rows.append((cur, colour))
                cur = "   " + word
            else:
                cur = nxt
        rows.append((cur, colour))
    lh = int(cv2.getTextSize("Ag", F, scale, 1)[0][1] * 1.9)
    rows = rows[:max(1, int(h * 0.5) // lh)]
    top = h - lh * len(rows) - 8
    shade = img.copy()
    cv2.rectangle(shade, (0, top), (w, h), (0, 0, 0), -1)
    img = cv2.addWeighted(shade, 0.78, img, 0.22, 0)
    for k, (text, colour) in enumerate(rows):
        cv2.putText(img, text, (8, top + lh * (k + 1) - lh // 4), F, scale, colour, 1, cv2.LINE_AA)
    print("FA=ทักผิด MISS=พลาด s=คะแนน OWLv2 #=อันดับในแบบนั้น need=เกณฑ์ที่ต้องผ่าน anom=ค่าผิดปกติ dark=สัดส่วนมืด "
          "area=สัดส่วนพื้นที่ rad=ระยะจากกลาง col=สัดส่วนพิกเซลสี cap=สัดส่วนบนขั้ว")
    for text, _, _ in lines:
        print(text)
    return img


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
    if EXPLAIN:
        img = _draw_explain(img, image, found, answers)
    return img

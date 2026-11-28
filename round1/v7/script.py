import numpy as np
import cv2

# ---------------------------------------------------------------------------
# v5 (ดู EXPERIMENTS_v5.md) — Weighted Boxes Fusion จาก Kaggle Global Wheat Detection อันดับ 1
#   รอยแตก: เฉลี่ยกรอบที่ OWLv2 เสนอซ้อนกัน (ถ่วงคะแนน) แทนการใช้กรอบเดียว -> กรอบตรงเฉลยขึ้น
# v4 (ดู ../v4/EXPERIMENTS_v4.md) — รับการเปลี่ยนแปลงเฉพาะที่ cross-validation (จูนครึ่งหนึ่ง วัดอีกครึ่ง) ไม่ลด
#   · ขางอ: เทียบ "รูปทรง" (เงาขอบ) กับตัวเองที่หมุน 90° — น็อตปกติต่าง = 0 ทุกภาพ -> ใช้เป็นหลักฐานว่ามีขางอ
#   · รอยแตก: กรอบคะแนนต่ำแต่ในกรอบมีบริเวณมืด (เนื้อในที่เผยออก) -> รับ
#   · ขางอ: ขยายกรอบ 1.4 เท่า + กฎสองชั้นปรับใหม่
# v3 (ดู ../v3/EXPERIMENTS_v3.md) — วัดบนชุดฝึก + ชุดฝึกที่หมุน/กลับด้าน (เลียนแบบชุดทดสอบ) พร้อมกัน
#   · แผนที่ "ความไม่สมมาตร" ไม่ต้องเทรน: น็อตหมุน 90 องศาต้องทับตัวเอง, ขวดต้องเหมือนกันทุกมุม
#     -> กฎสองชั้น (TWO_TIER): OWLv2 ไม่มั่นใจ แต่ตรงนั้นผิดปกติชัด ก็รับ (ขางอ, ปากขวดบิ่น, รอยบาก, สีเปื้อน)
#   · คำค้นใหม่ (crack, scratch, bent) · TOP_K ของ cut/scratch (+แก้บั๊ก TOP_K) · รอยแตกขนาดขั้นต่ำ
#   · ขวด: กรอบต่างแบบทับกัน เก็บแค่อันที่คะแนนสูงกว่า (ARBITRATE)
# v2 (ดู ../v2/EXPERIMENTS_v2.md): + รอยพิมพ์ด้วย OpenCV · น็อตคว่ำทนต่อขนาดภาพ · สีช่วยรับกรอบสีเปื้อน
#     · แบบที่ทักผิดบ่อยยอมให้แบบที่แม่น (YIELD_TO) · รอยขีดขนาดขั้นต่ำ
# แนวคิด v1 (ดูรายละเอียดและตัวเลขใน ../EXPERIMENTS.md)
#  1) ส่วนใหญ่ภาพหนึ่งมีจุดเสียจุดเดียว -> แต่ละแบบเก็บแค่กรอบที่คะแนนสูงสุด (TOP_K)
#     + ตัดกรอบที่ขนาดหรือตำแหน่งผิดธรรมชาติของจุดเสียแบบนั้น (SIZE_RANGE, RADIUS, ON_OBJECT)
#  2) น็อตคว่ำ (metal_nut_flip) OWLv2 หาไม่ได้เลย -> ใช้ OpenCV วัด "ความหยาบของผิว"
#     ด้านล่างของน็อตเรียบกว่าด้านบนชัดเจน (เรียบ 2.3-3.1 vs ปกติ 4.4-7.6)
#     วัดแบบนี้ไม่ขึ้นกับการหมุน/กลับด้านภาพ
# ---------------------------------------------------------------------------

# เกณฑ์ความมั่นใจของแต่ละแบบ (ได้จากการไล่หาค่าที่ F1 ดีที่สุดของแต่ละแบบในชุดฝึก)
THRESHOLD = {
    "bottle_broken_large":  0.013,
    "bottle_broken_small":  0.176,
    "bottle_contamination": 0.027,
    "hazelnut_crack":       0.28,
    "hazelnut_cut":         0.28,
    "hazelnut_hole":        0.27,
    "hazelnut_print":       0.125,
    "metal_nut_bent":       0.0486,
    "metal_nut_color":      0.052,
    "metal_nut_flip":       1.0,     # ไม่ใช้กรอบจาก OWLv2 — ใช้ OpenCV แทน (ดู nut_texture)
    "metal_nut_scratch":    0.0762,
}

# แต่ละแบบเก็บได้กี่กรอบต่อภาพ (ชุดฝึก: ส่วนใหญ่ 1 จุด, รอยขีดข่วนมีได้ถึง 3)
ARBITRATE = "raw"          # v3: กรอบต่างแบบทับกัน เก็บอันที่คะแนนสูงกว่า ("raw") — ใช้กับขวดเท่านั้น
ARB_IOU = 0.1              #     (ลองกับน็อต/เฮเซลนัทแล้วคะแนนตก)
ARB_PARTS = ("bottle",)
ARB_PAIRS = []             # v3: คู่แบบอื่นๆ ที่ให้แข่งกันเมื่อทับกัน เช่น [("metal_nut_bent", "metal_nut_color")]


def _arbitrated(a, b):
    return a.split("_")[0] in [p.split("_")[0] for p in ARB_PARTS] or (a, b) in ARB_PAIRS or (b, a) in ARB_PAIRS
DARK_DELTA = 25            # v4: มืดกว่าเปลือกกี่หน่วย (L ใน Lab)
CRACK_GATE = (0.21, 0.1)  # v4: (เกณฑ์ต่ำ, สัดส่วนมืดขั้นต่ำในกรอบ) — รอยแตกคะแนนต่ำแต่ในกรอบมืดชัด -> รับ
SIL_MODE = "evidence"            # v4: None / "evidence" / "evidence+yield" — ใช้รูปทรงน็อตเป็นหลักฐานขางอ
SIL_LOW = 0.8              # v4: มีหลักฐาน -> กรอบขางอที่ทับบริเวณนั้นผ่านได้ที่เกณฑ์ x ค่านี้
SIL_GATE_MULT = 99        # v4: ไม่มีหลักฐานจากรูปทรง -> ไม่รับกรอบขางอเลย (99 = ปิด)
CAP_CLASSES = ("hazelnut_crack", "hazelnut_cut", "hazelnut_hole")   # v7: แบบที่ตัดกรอบบน "ขั้ว" ผิวหยาบของเฮเซลนัททิ้ง
CAP_PARAMS = (5.5, 8.5, 18, 0.95)   # v7: (เกณฑ์ผิวหยาบ, หยาบเฉลี่ยสูงสุด, std ความสว่างสูงสุด, ความอิ่มสีสัมพัทธ์สูงสุด)
CAP_MAX = 0.5              # v7: กรอบที่อยู่บนขั้วเกินสัดส่วนนี้ = ปกติ
STANDOUT = {}              # v6: {แบบ: k} เกณฑ์ = เกณฑ์ + k x ระดับคะแนนพื้นหลังของภาพ
ONE_CLASS_PARTS = ()       # v6: ชิ้นงานที่บังคับภาพละแบบเดียว
SIZE_RELABEL = None        # v6: (large ต่ำกว่านี้ -> small, small สูงกว่านี้ -> large)
HOLE_GROW = None           # v6: (คะแนนรอยแตกขั้นต่ำ, ขนาดสูงสุดของกรอบรอยแตก)
WBF_MODE = "avg"           # v5: Weighted Boxes Fusion (None / "avg" / "union")
WBF_IOU = 0.1              # v5: รวมกรอบที่ซ้อนกันเกินนี้ (ระบบของผู้จัดตัดกรอบซ้อน > 0.3 ไปแล้ว จึงต้องต่ำ)
WBF_MIN = 0.5              # v5: เฉพาะกรอบที่คะแนน >= ค่านี้ x คะแนนกรอบที่เลือก
WBF_CLASSES = ("hazelnut_crack",)   # v5: ลองทุกแบบแล้ว ช่วยเฉพาะรอยแตก
WBF_PER = {}               # v6: ค่า WBF แยกตามแบบ {แบบ: (IoU, คะแนนขั้นต่ำ)}
BOX_SCALE = {"bottle_contamination": 1.4, "metal_nut_bent": 1.4}   # ขยายกรอบ x เท่า — เฉลยคลุมทั้งชิ้นสิ่งปนเปื้อน/ทั้งขาที่งอ OWLv2 มักจับแค่บางส่วน
SECOND_MULT = {}           # v3: กรอบที่ 2+ ของแบบเดียวกันต้องได้คะแนน >= เกณฑ์ x ค่านี้
TOP_K = {"metal_nut_scratch": 3, "hazelnut_cut": 2}   # v3: แก้บั๊ก (เดิมค่าเพี้ยนเป็น 0.087 = เก็บแค่ 1)

# ขนาดกรอบที่เป็นไปได้ของแต่ละแบบ (สัดส่วนพื้นที่ภาพ) — จากเฉลยชุดฝึก เผื่อขอบไว้
SIZE_RANGE = {
    "hazelnut_crack":      (0.025, 0.5),  # v3: รอยแตกจริงเล็กสุด 3.4% · กรอบจิ๋วที่ "รูบนเปลือก" เจอคือรูเจาะ (ทักผิด)
    "bottle_broken_large": (0.03, 0.9),
    "bottle_contamination": (0.03, 0.5),  # v3: สิ่งปนเปื้อนจริงเล็กสุด 4% ของภาพ
    "metal_nut_color":     (0.01, 0.5),   # v3: สีเปื้อนจริงเล็กสุด 1.6% ของภาพ
    "metal_nut_scratch":   (0.02, 0.5),   # v2: รอยขีดในชุดฝึกเป็นเส้นยาว (เล็กสุด 0.026) — กรอบจิ๋วคือเงา/ขอบขา
}
MIN_SIZE = 0.0005
MAX_SIZE = 0.5

FLIP_TEXTURE = 3.35    # ผิวน็อตเรียบกว่านี้ = คว่ำ (วัดหลังย่อ/ขยายน็อตให้กว้าง NUT_SIZE พิกเซล)
NUT_SIZE = 600         # v2: ปรับขนาดก่อนวัด — ทนต่อภาพที่ย่อ/ขยาย 0.6-1.5 เท่า (v1 ทนได้แค่ ~0.85-1.15)

PRINT_WHITE = 0.004    # v2: สัดส่วนพิกเซลขาวบนเปลือกเฮเซลนัท เกินนี้ = มีรอยพิมพ์ (ชุดฝึก: print >= 0.71%, อื่นๆ <= 0.28%)

# ระยะจากกลางภาพถึงกลางกรอบ (หารด้วยความกว้างภาพ) ที่จุดเสียแต่ละแบบอยู่ได้ — จากเฉลยชุดฝึก
# ชิ้นงานอยู่กลางภาพเสมอ: ขาน็อตอยู่วงนอก, ปากขวดบิ่นอยู่ที่ขอบปาก, รูกลางน็อตไม่ใช่จุดเสีย
# ระยะจากศูนย์กลางไม่เปลี่ยนเมื่อหมุนหรือกลับด้านภาพ
RADIUS = {
    "bottle_broken_small": (0.12, 0.45),
    "metal_nut_bent":      (0.18, 0.50),
    "metal_nut_color":     (0.12, 0.50),
    "metal_nut_scratch":   (0.12, 0.50),
}
ON_OBJECT = ("hazelnut",)
YIELD_TO = {               # {แบบที่ทักผิดบ่อย: [แบบที่แม่น, ...]}
    "hazelnut_crack":       ["hazelnut_print", "hazelnut_hole", "hazelnut_cut"],
    "metal_nut_scratch":    ["metal_nut_bent", "metal_nut_color"],
    "bottle_contamination": ["bottle_broken_small"],   # v3: ไม่ยอม broken_large (large ทักผิดบนภาพสิ่งปนเปื้อนบ่อย)
}
PRINT_MODE = "cv"
COLOR_MODE = "boost"       # "owl" = แบบ v1 · "boost" = กรอบที่มีสีจริงใช้เกณฑ์ต่ำลง · "cv_add" = OWLv2 ไม่เจอ ใช้ OpenCV หา
COLOR_S = 90               # ค่าความอิ่มสี (S ใน HSV) เกินนี้ = "มีสี" (ผิวโลหะปกติ S ต่ำ)
COLOR_BOX_FRAC = 0.01      # สัดส่วนพิกเซลมีสีในกรอบ ที่ถือว่ากรอบนี้ "มีสีจริง"
COLOR_BOOST = 0.5          # กรอบที่มีสีจริง ใช้เกณฑ์ = THRESHOLD x ค่านี้
COLOR_MIN_PIX = 0.0005     # cv_add: กลุ่มสีต้องมีพิกเซลอย่างน้อยเท่านี้ (สัดส่วนของภาพ)          # "cv" = OpenCV อย่างเดียว · "both" = OWLv2 ก่อน ถ้าไม่เจอใช้ OpenCV · "owl" = แบบ v1   # ชิ้นงานที่กลางกรอบต้องอยู่บนตัวชิ้นงาน (ไม่ใช่พื้นหลัง)


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def object_mask(image):
    """แยกชิ้นงานออกจากพื้นหลังมืด (Otsu) -> (mask, mask แบบถมเต็ม, กรอบรอบชิ้นงาน)
    mask แบบถมเต็ม: ถมด้านในเส้นรอบรูปทั้งหมด — รูหรือรอยแตกสีเข้มก็ยังนับว่าอยู่บนชิ้นงาน"""
    g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, m = cv2.threshold(cv2.GaussianBlur(g, (9, 9), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = max(cs, key=cv2.contourArea)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, [big], -1, 255, -1)
    x, y, w, h = cv2.boundingRect(big)
    return m, filled, [x, y, x + w, y + h]


def nut_texture(image, mask):
    """ความหยาบของผิวน็อต = ค่าเฉลี่ยของรายละเอียดถี่สูง (ภาพ - ภาพเบลอ) ภายในตัวน็อต"""
    g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    inner = cv2.erode(mask, np.ones((25, 25), np.uint8)) > 0
    hf = np.abs(g - cv2.GaussianBlur(g, (0, 0), 3))
    return float(hf[inner].mean())


def shell_mask(image, diff=25):
    """v2: เฮเซลนัท — ชิ้นงาน = พิกเซลที่สีต่างจากพื้นหลัง (ค่ากลางของขอบภาพ) เกิน diff, ถมเต็มเส้นรอบรูป
    (Otsu เดิมพลาดเมื่อมีตัวอักษรสีขาว: เส้นแบ่งถูกดึงขึ้นไปจนเปลือกสีน้ำตาลกลายเป็นพื้นหลัง)"""
    b = cv2.GaussianBlur(image, (9, 9), 0).astype(np.int16)
    border = np.concatenate([b[:8].reshape(-1, 3), b[-8:].reshape(-1, 3),
                             b[:, :8].reshape(-1, 3), b[:, -8:].reshape(-1, 3)])
    m = (np.abs(b - np.median(border, 0)).max(-1) > diff).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, [max(cs, key=cv2.contourArea)], -1, 255, -1)
    return filled


def is_flipped(image):
    texture, box = cached(_flip_info, image, NUT_SIZE)
    return texture < FLIP_TEXTURE, box


def find_print(image, shell):
    """v2: หารอยหมึกพิมพ์ = พิกเซลสีขาว (S ต่ำ, V สูง) บนเปลือกสีน้ำตาล -> กรอบรอบกลุ่มที่ใหญ่สุด หรือ None"""
    inner = cv2.erode(shell, np.ones((15, 15), np.uint8)) > 0
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    white = ((hsv[..., 1] < 60) & (hsv[..., 2] > 170) & inner).astype(np.uint8) * 255
    frac = (white > 0).sum() / max(1, inner.sum())
    if frac < PRINT_WHITE:
        return None
    k = max(3, image.shape[0] // 40)                    # รวมตัวอักษรที่อยู่ใกล้กันเป็นกลุ่มเดียว
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(white, np.ones((k, k), np.uint8)))
    if n < 2:
        return None
    x, y, w, h = st[1 + np.argmax(st[1:, cv2.CC_STAT_AREA]), :4]
    return {"label": "hazelnut_print", "score": float(min(1.0, frac * 20)),
            "box": [x + k // 2, y + k // 2, x + w - k // 2, y + h - k // 2]}


def colour_pixels(image, mask):
    """v2: พิกเซลที่ "มีสี" บนน็อต (โลหะเกือบไม่มีสี: S ต่ำ) -> mask ของสีเปื้อน"""
    inner = cv2.erode(mask, np.ones((9, 9), np.uint8)) > 0
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    return (hsv[..., 1] > COLOR_S) & (hsv[..., 2] > 40) & inner


def colour_in_box(col, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    return float(col[max(0, y1):y2, max(0, x1):x2].mean()) if x2 > x1 and y2 > y1 else 0.0


def find_colour(image, col):
    """v2: กลุ่มพิกเซลมีสีที่ใหญ่ที่สุด -> กรอบ หรือ None"""
    k = max(3, image.shape[0] // 50)
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(col.astype(np.uint8) * 255, np.ones((k, k), np.uint8)))
    if n < 2:
        return None
    i = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    x, y, w, h = st[i, :4]
    if col[y:y + h, x:x + w].sum() < COLOR_MIN_PIX * image.shape[0] * image.shape[1]:
        return None
    return {"label": "metal_nut_color", "score": 1.0, "box": [x, y, x + w, y + h]}


# ---------------------------------------------------------------------------
# v3: แผนที่ "ความไม่สมมาตร" (ไม่ต้องเทรน — เทียบชิ้นงานกับตัวมันเอง)
#  - น็อต: หมุนรอบจุดศูนย์กลาง 90/180/270 องศา น็อตปกติทับตัวเองพอดี (4 ขาเหมือนกัน)
#          จุดที่ต่างจาก "ทุก" มุมที่หมุน = ผิดปกติ  (ขางอ เด่นมาก)
#  - ขวด : มองจากด้านบนเป็นวงกลม คลี่ออกเป็นพิกัดเชิงขั้ว (มุม x รัศมี)
#          แต่ละวงรัศมีควรเหมือนกันทุกมุม จุดที่ต่างจากค่ากลางของวง = ผิดปกติ
#  ไม่ขึ้นกับการหมุน/กลับด้านภาพ เพราะใช้แค่ความสมมาตรของชิ้นงานเอง
# ---------------------------------------------------------------------------
def _rot(img, c, ang):
    R = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, 1.0)
    return cv2.warpAffine(img, R, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _refine_center(g, c, mask, ang, steps):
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


def nut_anomaly(image, size=512):
    s = size / max(image.shape[:2])
    im = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g0 = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    _, m = cv2.threshold(cv2.GaussianBlur(g0, (9, 9), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, [max(cs, key=cv2.contourArea)], -1, 255, -1)
    M = cv2.moments(filled, True)
    c = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
    lab = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 2)
    c = _refine_center(lab[..., 0], c, cv2.erode(filled, np.ones((5, 5), np.uint8)) > 0, 90, (2, 1, 0.5))
    an = np.min([np.sqrt(((lab - _rot(lab, c, a)) ** 2).sum(-1)) for a in (90, 180, 270)], axis=0)
    union = filled > 0
    for a in (90, 180, 270):
        union |= _rot(filled, c, a) > 0
    an[~union] = 0
    return an


def bottle_anomaly(image, size=384):
    s = size / max(image.shape[:2])
    im = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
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
    """เฮเซลนัทไม่สมมาตร -> ใช้ "ต่างจากบริเวณรอบๆ" แทน (ภาพ - median blur ขนาดใหญ่) บนตัวเปลือก"""
    s = size / max(image.shape[:2])
    im = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
    bg = cv2.medianBlur(lab, 31).astype(np.float32)
    d = np.sqrt(((cv2.GaussianBlur(lab.astype(np.float32), (0, 0), 1.5) - bg) ** 2).sum(-1))
    fg = cv2.erode((lab[..., 0] > 50).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    d[~fg] = 0
    return d


def silhouette_blobs(image, size=512, min_px=20):
    """v4: ขาน็อตงอ = "รูปทรง" เปลี่ยน ไม่ใช่แค่ความสว่าง
    เทียบเงาขอบน็อต (mask) กับตัวมันเองที่หมุน 90/180/270° — น็อตปกติทับตัวเองพอดี (ต่าง = 0 ทุกภาพในชุดฝึก)
    คืนกรอบรอบส่วนที่ต่าง [x1, y1, x2, y2] ในพิกัดภาพเดิม"""
    s = size / max(image.shape[:2])
    im = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, [max(cs, key=cv2.contourArea)], -1, 255, -1)
    f = filled.astype(np.float32) / 255
    M = cv2.moments(filled, True)
    c = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
    c = _refine_center(f, c, np.ones_like(f, bool), 90, (2, 1, 0.5))
    rot = lambda a: cv2.warpAffine(f, cv2.getRotationMatrix2D((float(c[0]), float(c[1])), a, 1.0), (f.shape[1], f.shape[0]))
    d = np.min([np.abs(f - rot(a)) for a in (90, 180, 270)], axis=0)
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    d = cv2.resize(d, (256, 256), interpolation=cv2.INTER_AREA)
    a = (d > 0.5).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(a, np.ones((7, 7), np.uint8)))
    k = image.shape[1] / 256, image.shape[0] / 256
    return [[st[j][0] * k[0], st[j][1] * k[1], (st[j][0] + st[j][2]) * k[0], (st[j][1] + st[j][3]) * k[1]]
            for j in range(1, n) if a[cc == j].sum() >= min_px]


def dark_map(image, delta, size=256):
    """v4: บริเวณ "มืดกว่าเปลือก" ชัดเจน (รอยแตกเผยเนื้อในที่มืด) — 1 = มืดกว่าค่ากลางของเปลือกเกิน DARK_DELTA"""
    im = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    L = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    shell = cv2.resize(shell_mask(image), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    inner = cv2.erode(shell.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    med = np.median(L[inner]) if inner.any() else 128
    return ((L < med - delta) & inner).astype(np.float32)


def cap_mask(image, e_thr, e_max, l_max, s_max, size=384):
    """v7: ส่วน "ขั้ว" ของเฮเซลนัท (ผิวหยาบเป็นเส้นใย) = ส่วนปกติของลูก ไม่ใช่จุดเสีย
    1) หาบริเวณผิวหยาบบนเปลือก (พลังงานรายละเอียดถี่สูงเฉลี่ยในหน้าต่าง 21 px)
    2) แยกเป็นก้อน แล้วเก็บเฉพาะก้อนที่หน้าตาเป็นขั้ว: หยาบปานกลาง (< e_max), ความสว่างสม่ำเสมอ (std L < l_max),
       สีหม่นกว่าเปลือก (ความอิ่มสี < s_max เท่าของเปลือก)
       — รอยแตก/รอยบาก/รู/ตัวพิมพ์ หยาบกว่า และมีทั้งส่วนมืดและสว่างปนกัน (std L สูง)
    ในชุดฝึก: จับขั้วได้ 44/65 ก้อน จับจุดเสียผิด 1/33 ก้อน · ไม่ขึ้นกับการหมุนภาพ"""
    s = size / max(image.shape[:2])
    im = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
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


def box_frac(mask, box, W, H):
    """สัดส่วนพื้นที่กรอบที่อยู่บน mask (mask ขนาดใดก็ได้)"""
    mh, mw = mask.shape
    x1, y1, x2, y2 = box
    a = mask[max(0, int(y1 * mh / H)):int(y2 * mh / H) + 1, max(0, int(x1 * mw / W)):int(x2 * mw / W) + 1]
    return float(a.mean()) if a.size else 0.0


def _anomaly256(image, part, mask_r):
    """แผนที่ความผิดปกติขนาด 256x256 (ตัดนอกวงกลม) หารด้วยค่ากลาง -> 1 = ปกติทั่วไป"""
    an = {"metal_nut": nut_anomaly, "bottle": bottle_anomaly, "hazelnut": hazelnut_anomaly}[part](image)
    an = cv2.resize(an.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[:256, :256]
    an[(xx - 128) ** 2 + (yy - 128) ** 2 > (mask_r * 256) ** 2] = 0
    return an / (np.median(an[an > 0]) + 1e-6)


def box_mean(an, box, W, H):
    x1, y1, x2, y2 = box
    a = an[max(0, int(y1 * 256 / H)):int(y2 * 256 / H) + 1, max(0, int(x1 * 256 / W)):int(x2 * 256 / W) + 1]
    return float(a.mean()) if a.size else 0.0


def box_anomaly(an, box, W, H):
    """ค่าเปอร์เซ็นไทล์ที่ 90 ของความผิดปกติในกรอบ"""
    x1, y1, x2, y2 = box
    a = an[max(0, int(y1 * 256 / H)):int(y2 * 256 / H) + 1, max(0, int(x1 * 256 / W)):int(x2 * 256 / W) + 1]
    return float(np.percentile(a, 90)) if a.size else 0.0


ANOM_MASK_R = {"metal_nut": 0.5, "bottle": 0.48, "hazelnut": 0.5}
# แบบที่ใช้กฎสองชั้น: ผ่านเกณฑ์ปกติ  หรือ  ผ่านเกณฑ์ต่ำ + กรอบผิดปกติ (ไม่สมมาตร) มากพอ
#   แบบ: (เกณฑ์ต่ำ, ค่าความผิดปกติขั้นต่ำ)
TWO_TIER = {
    "metal_nut_bent":      (0.0146, 6),
    "bottle_broken_small": (0.119, 10.1),
    "hazelnut_cut":        (0.196, 6),
    "metal_nut_color":     (0.0364, 11),
}


# ---------------------------------------------------------------------------
# เร่งความเร็ว: ผลของ OpenCV ขึ้นกับ "ภาพ" อย่างเดียว ไม่ขึ้นกับ THRESHOLD หรือคำค้น
# จึงเก็บไว้ใช้ซ้ำข้ามการกด Run (ฝากไว้ใน cv2 ซึ่งไม่ถูกล้างเมื่อกด Run ใหม่)
# กุญแจรวม "โค้ดของฟังก์ชันช่วยทั้งหมด" ไว้ด้วย -> แก้โค้ดหรือค่าที่ส่งเข้าไป cache จะคำนวณใหม่เอง
# ตั้ง CACHE = False ถ้าต้องการปิด
# กติกา: ค่าคงที่ที่มีผลกับผลลัพธ์ต้องส่งเป็นพารามิเตอร์ของ cached(...) เสมอ (ห้ามอ่านตัวแปรนอกฟังก์ชัน)
# ---------------------------------------------------------------------------
CACHE = True
_STORE = cv2.__dict__.setdefault("_siitec_team_cache", {})
_HELPERS = ("object_mask", "nut_texture", "shell_mask", "find_print", "colour_pixels",
            "_flip_info", "_colour", "_shell", "_print", "_rot", "_refine_center", "nut_anomaly",
            "bottle_anomaly", "hazelnut_anomaly", "_anomaly256", "box_anomaly", "silhouette_blobs", "dark_map", "cap_mask", "box_frac")


def _code_hash(co):
    """ลายนิ้วมือของโค้ด (รวมฟังก์ชันย่อยข้างใน) — ไม่ใช้ repr ที่มีที่อยู่หน่วยความจำ ซึ่งเปลี่ยนทุกครั้งที่กด Run"""
    parts = [co.co_code]
    for k in co.co_consts:
        parts.append(_code_hash(k) if hasattr(k, "co_code") else repr(k))
    return hash(tuple(parts))


def _code_sig():
    g = globals()
    return hash(tuple(_code_hash(g[n].__code__) for n in _HELPERS if n in g))


def cached(fn, image, *params):
    if not CACHE:
        return fn(image, *params)
    key = (fn.__name__, params, image.shape, hash(image[::37, ::37].tobytes()), _code_sig())
    if key not in _STORE:
        if len(_STORE) > 2000:
            _STORE.clear()
        _STORE[key] = fn(image, *params)
    return _STORE[key]


def _flip_info(image, nut_size):
    """ความหยาบผิวน็อตหลังปรับขนาดให้เท่ากัน + กรอบรอบน็อต (คำนวณครั้งเดียวต่อภาพ)"""
    mask, _, box = object_mask(image)
    s = nut_size / max(box[2] - box[0], box[3] - box[1])
    img = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    msk = cv2.resize(mask, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    return nut_texture(img, msk), box


def _colour(image, color_s):
    return colour_pixels(image, object_mask(image)[0])


def _shell(image):
    return shell_mask(image)


def _print(image, print_white):
    return find_print(image, cached(_shell, image))


def wbf_refine(d, detections):
    """v5: Weighted Boxes Fusion (ไอเดียจาก Kaggle Global Wheat Detection อันดับ 1)
    รวมกรอบแบบเดียวกันที่ OWLv2 เสนอซ้อนกับกรอบที่เลือก (IoU > WBF_IOU, คะแนน >= WBF_MIN x คะแนนกรอบที่เลือก)
    "avg"   = เฉลี่ยพิกัดถ่วงด้วยคะแนน (WBF มาตรฐาน)
    "union" = กรอบรอบกลุ่มทั้งหมด (ใกล้วิธีวาดเฉลย: รวมจุดใกล้กันเป็นกรอบเดียว)"""
    wi, wm = WBF_PER.get(d["label"], (WBF_IOU, WBF_MIN))
    group = [g for g in detections if g["label"] == d["label"] and g["score"] >= wm * d["score"]
             and iou(g["box"], d["box"]) > wi]
    group = group + [d] if not any(g["box"] == d["box"] for g in group) else group
    if len(group) < 2:
        return d
    if WBF_MODE == "union":
        box = [min(g["box"][0] for g in group), min(g["box"][1] for g in group),
               max(g["box"][2] for g in group), max(g["box"][3] for g in group)]
    else:
        wsum = sum(g["score"] for g in group)
        box = [sum(g["box"][i] * g["score"] for g in group) / wsum for i in range(4)]
    return dict(d, box=box)


def my_filter(image, detections):
    h, w = image.shape[:2]
    labels = {d["label"] for d in detections}

    # --- 1) น็อตคว่ำ: ตัดสินด้วย OpenCV ก่อน ถ้าคว่ำ ทั้งภาพมีแค่จุดเสียนี้
    if any(l.startswith("metal_nut") for l in labels):
        flipped, box = is_flipped(image)
        if flipped:
            return [{"label": "metal_nut_flip", "score": 1.0, "box": box}]

    col = None
    if COLOR_MODE != "owl" and any(l.startswith("metal_nut") for l in labels):
        col = cached(_colour, image, COLOR_S)

    anom = None
    part = next(iter(labels)).split("_")[0] if labels else ""
    part = "metal_nut" if part == "metal" else part
    if any(c in labels for c in TWO_TIER):
        anom = cached(_anomaly256, image, part, ANOM_MASK_R.get(part, 0.5))

    cap = None
    if CAP_CLASSES and part == "hazelnut":
        cap = cached(cap_mask, image, *CAP_PARAMS)

    mask = None
    if any(l.startswith(ON_OBJECT) for l in labels):
        mask = cached(_shell, image)

    # --- 2) แต่ละแบบ: ผ่านเกณฑ์ + ขนาดสมเหตุสมผล แล้วเก็บ TOP_K กรอบคะแนนสูงสุด
    by_class = {}
    bg = {}
    for c_ in STANDOUT:     # v6: ระดับคะแนน "พื้นหลัง" ของแบบนั้นในภาพนี้ (ค่ากลางของกรอบที่เสนอ ยกเว้นอันดับ 1)
        sc_ = sorted([e["score"] for e in detections if e["label"] == c_], reverse=True)[1:]
        bg[c_] = float(np.median(sc_)) if sc_ else 0.0
    for d in sorted(detections, key=lambda d: -d["score"]):
        c = d["label"]
        need = THRESHOLD[c] + STANDOUT.get(c, 0.0) * bg.get(c, 0.0)
        if c == "metal_nut_color" and col is not None and COLOR_MODE == "boost":
            if colour_in_box(col, d["box"]) >= COLOR_BOX_FRAC:
                need = need * COLOR_BOOST      # กรอบที่มีสีจริง ยอมรับแม้ OWLv2 มั่นใจน้อยลง
        if c == "hazelnut_crack" and CRACK_GATE and d["score"] < need:
            lo, fmin = CRACK_GATE
            if d["score"] >= lo and box_mean(cached(dark_map, image, DARK_DELTA), d["box"], w, h) >= fmin:
                need = lo                      # v4: คะแนนต่ำ แต่ในกรอบมีบริเวณมืด (เนื้อในที่เผยออก) มากพอ
        if c in TWO_TIER and anom is not None and d["score"] < need:
            lo, amin = TWO_TIER[c]
            if d["score"] >= lo and box_anomaly(anom, d["box"], w, h) >= amin:
                need = lo                      # v3: OWLv2 ไม่ค่อยมั่นใจ แต่ตรงนั้นไม่สมมาตรชัดเจน -> รับ
        if c == "metal_nut_flip" or d["score"] < need:
            continue
        x1, y1, x2, y2 = d["box"]
        size = (x2 - x1) * (y2 - y1) / (w * h)
        lo, hi = SIZE_RANGE.get(c, (MIN_SIZE, MAX_SIZE))
        if not lo <= size <= hi:
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        r = np.hypot(cx / w - 0.5, cy / h - 0.5)
        r_lo, r_hi = RADIUS.get(c, (0, 1))
        if not r_lo <= r <= r_hi:
            continue
        if mask is not None and c.startswith(ON_OBJECT):
            if mask[min(h - 1, int(cy)), min(w - 1, int(cx))] == 0:
                continue
        if cap is not None and c in CAP_CLASSES and box_frac(cap, d["box"], w, h) > CAP_MAX:
            continue                           # v7: กรอบอยู่บนขั้วผิวหยาบเป็นส่วนใหญ่ = ส่วนปกติของลูก
        kept = by_class.setdefault(c, [])
        if kept and d["score"] < need * SECOND_MULT.get(c, 1.0):
            continue                           # v3: กรอบที่ 2 ขึ้นไปต้องมั่นใจกว่ากรอบแรก
        if len(kept) < TOP_K.get(c, 1) and not any(iou(d["box"], k["box"]) > 0.3 for k in kept):
            kept.append(d)
    if COLOR_MODE == "cv_add" and col is not None and not by_class.get("metal_nut_color"):
        p = find_colour(image, col)
        if p is not None:
            by_class["metal_nut_color"] = [p]

    # v2: รอยพิมพ์ใช้ OpenCV แทนกรอบของ OWLv2
    if PRINT_MODE != "owl" and mask is not None:
        p = cached(_print, image, PRINT_WHITE)
        if PRINT_MODE == "cv":
            by_class.pop("hazelnut_print", None)
        if p is not None and not by_class.get("hazelnut_print"):
            by_class["hazelnut_print"] = [p]

    # v2: แบบที่ทักผิดบ่อย ถูกตัดทิ้ง ถ้าในภาพเดียวกันมีแบบที่ "แม่น" เจออยู่แล้ว
    #     (ภาพหนึ่งมีจุดเสียแบบเดียว — ใช้เฉพาะเมื่อมั่นใจจริง ไม่บังคับทุกภาพแบบ v1 ข้อ 3)
    # v4: ขางอจากรูปทรง — ใช้เป็น "หลักฐาน" ว่ามีขางอ ไม่ใช่วาดกรอบเอง (กรอบจากรูปทรงไม่ตรงเฉลย)
    #     มีหลักฐาน: รับกรอบขางอของ OWLv2 ที่ทับบริเวณนั้นด้วยเกณฑ์ต่ำลง + รอยขีดยอมให้ขางอ
    #     ไม่มีหลักฐาน: กรอบขางอต้องมั่นใจมากขึ้น
    if SIL_MODE and part == "metal_nut":
        sil = [b for b in cached(silhouette_blobs, image)
               if col is None or colour_in_box(col, b) < COLOR_BOX_FRAC]
        t = THRESHOLD["metal_nut_bent"]
        cands = sorted([d for d in detections if d["label"] == "metal_nut_bent"], key=lambda d: -d["score"])
        if sil:
            near = [d for d in cands if d["score"] >= t * SIL_LOW
                    and any(iou(d["box"], b) > 0 or (b[0] <= (d["box"][0] + d["box"][2]) / 2 <= b[2]
                            and b[1] <= (d["box"][1] + d["box"][3]) / 2 <= b[3]) for b in sil)]
            if near:
                by_class["metal_nut_bent"] = near[:1]
            if SIL_MODE == "evidence+yield" and by_class.get("metal_nut_bent"):
                by_class.pop("metal_nut_scratch", None)
        else:
            keep = [d for d in by_class.get("metal_nut_bent", []) if d["score"] >= t * SIL_GATE_MULT]
            if keep:
                by_class["metal_nut_bent"] = keep
            else:
                by_class.pop("metal_nut_bent", None)

    # v6 (1): ภาพละแบบเดียว เฉพาะชิ้นงานใน ONE_CLASS_PARTS — เก็บแบบที่ "คะแนน/เกณฑ์" สูงสุด
    if part in ONE_CLASS_PARTS and len(by_class) > 1:
        keep_c = max(by_class, key=lambda c: by_class[c][0]["score"] / THRESHOLD[c])
        by_class = {keep_c: by_class[keep_c]}
    # v6 (2): ปากขวดแตก ใหญ่/เล็ก ตัดสินด้วยขนาดกรอบ
    if SIZE_RELABEL:
        lo_large, hi_small = SIZE_RELABEL
        for src_c, dst_c, test in (("bottle_broken_large", "bottle_broken_small", lambda a: a < lo_large),
                                   ("bottle_broken_small", "bottle_broken_large", lambda a: a > hi_small)):
            for d in list(by_class.get(src_c, [])):
                bx = d["box"]
                if test((bx[2] - bx[0]) * (bx[3] - bx[1]) / (w * h)) and not by_class.get(dst_c):
                    by_class[src_c].remove(d)
                    by_class[dst_c] = [dict(d, label=dst_c)]
            if src_c in by_class and not by_class[src_c]:
                del by_class[src_c]
    # v6 (3): รูเจาะ — ขยายกรอบให้คลุมกรอบรอยแตกที่ล้อมรูอยู่ (เฉลยรูวาดรวมรอยร้าวรอบๆ)
    if HOLE_GROW and by_class.get("hazelnut_hole"):
        hd = by_class["hazelnut_hole"][0]
        hx, hy = (hd["box"][0] + hd["box"][2]) / 2, (hd["box"][1] + hd["box"][3]) / 2
        cracks = [d for d in detections if d["label"] == "hazelnut_crack" and d["score"] >= HOLE_GROW[0]
                  and d["box"][0] <= hx <= d["box"][2] and d["box"][1] <= hy <= d["box"][3]]
        cracks = [d for d in cracks if (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) / (w * h) <= HOLE_GROW[1]]
        if cracks:
            cb = max(cracks, key=lambda d: d["score"])["box"]
            by_class["hazelnut_hole"] = [dict(hd, box=[min(hd["box"][0], cb[0]), min(hd["box"][1], cb[1]),
                                                       max(hd["box"][2], cb[2]), max(hd["box"][3], cb[3])])]

    # v3: กรอบต่างแบบที่อยู่ "จุดเดียวกัน" = จุดเสียเดียวกันถูกทักหลายชื่อ -> เก็บชื่อที่มั่นใจกว่า (เทียบกับเกณฑ์ของตัวเอง)
    if ARBITRATE:
        flat = sorted([d for kept in by_class.values() for d in kept],
                      key=lambda d: -(d["score"] / THRESHOLD[d["label"]]) if ARBITRATE == "ratio" else -d["score"])
        final = []
        for d in flat:
            if any(k["label"] != d["label"] and _arbitrated(k["label"], d["label"]) and iou(d["box"], k["box"]) > ARB_IOU
                   for k in final):
                continue
            final.append(d)
        by_class = {}
        for d in final:
            by_class.setdefault(d["label"], []).append(d)

    for weak, strong in YIELD_TO.items():
        if weak in by_class and any(by_class.get(s_) for s_ in strong):
            del by_class[weak]

    # ทดลองแล้ว: บังคับ "ภาพละแบบเดียว" ทำคะแนนตก (0.587 -> 0.492) จึงไม่ใช้
    out = []
    for d in [d for kept in by_class.values() for d in kept]:
        if WBF_MODE and d["label"] in WBF_CLASSES:
            d = wbf_refine(d, detections)
        k = BOX_SCALE.get(d["label"], 1.0)
        if k != 1.0:   # v3: ขยายกรอบรอบจุดกลาง ให้ขนาดใกล้กับวิธีวาดเฉลย (เฉลยรวมรอยร้าวรอบๆ รูด้วย)
            x1, y1, x2, y2 = d["box"]
            cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2 * k, (y2 - y1) / 2 * k
            d = dict(d, box=[max(0, cx - hw), max(0, cy - hh), min(w, cx + hw), min(h, cy + hh)])
        out.append(d)
    return out


def my_draw(image, found, answers):
    """ไฟสถานะ OK/NG + กรอบพร้อมชื่อแบบ"""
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
        text = d["label"].split("_", 1)[1] if d["label"].startswith("bottle") or d["label"].startswith("hazelnut") else d["label"][10:]
        cv2.putText(img, text, (x1, max(25, y1 - 8)), F, t / 3, (255, 140, 0), max(1, t // 2), cv2.LINE_AA)
    ok = len(found) == 0
    r = max(20, w // 14)
    c = (w - r - 15, r + 15)
    cv2.circle(img, c, r + 4, (255, 255, 255), -1)
    cv2.circle(img, c, r, (40, 200, 90) if ok else (230, 40, 40), -1)
    s = r / 28
    (tw, th), _ = cv2.getTextSize("OK" if ok else "NG", F, s, 3)
    cv2.putText(img, "OK" if ok else "NG", (c[0] - tw // 2, c[1] + th // 2), F, s, (255, 255, 255), 3, cv2.LINE_AA)
    return img

# ===== v6: ค่าที่จูนบนชุดฝึกอย่างเดียว (เวอร์ชันคะแนนชุดฝึกสูงสุด — overfit มากกว่า v5) =====
THRESHOLD.clear()
THRESHOLD.update({'bottle_broken_large': 0.013, 'bottle_broken_small': 0.176, 'bottle_contamination': 0.027, 'hazelnut_crack': 0.30800000000000005, 'hazelnut_cut': 0.28, 'hazelnut_hole': 0.27, 'hazelnut_print': 0.125, 'metal_nut_bent': 0.0544, 'metal_nut_color': 0.0442, 'metal_nut_flip': 1.0, 'metal_nut_scratch': 0.0762})
TWO_TIER.clear()
TWO_TIER.update({'metal_nut_bent': (0.01634238683127572, 6), 'bottle_broken_small': (0.119, 10.1), 'hazelnut_cut': (0.196, 6), 'metal_nut_color': (0.0364, 11), 'bottle_broken_large': (0.0039, 3)})
BOX_SCALE.clear()
BOX_SCALE.update({'bottle_contamination': 1.4, 'metal_nut_bent': 1.4})
TOP_K.clear()
TOP_K.update({'metal_nut_scratch': 2, 'hazelnut_cut': 2})
SECOND_MULT.clear()
SECOND_MULT.update({})
SIZE_RANGE.clear()
SIZE_RANGE.update({'hazelnut_crack': (0.025, 0.9), 'bottle_broken_large': (0.03, 0.9), 'bottle_contamination': (0.03, 0.5), 'metal_nut_color': (0.01, 0.5), 'metal_nut_scratch': (0.02, 0.5)})
RADIUS.clear()
RADIUS.update({'bottle_broken_small': (0.12, 0.45), 'metal_nut_bent': (0.18, 0.5), 'metal_nut_color': (0.12, 0.42), 'metal_nut_scratch': (0.12, 0.5)})
WBF_PER.clear()
WBF_PER.update({})
WBF_CLASSES = ('hazelnut_crack',)
STANDOUT.update({"metal_nut_color": 0.5})

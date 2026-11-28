import numpy as np
import cv2

# ---------------------------------------------------------------------------
# แนวคิด (ดูรายละเอียดและตัวเลขใน EXPERIMENTS.md)
#  1) ส่วนใหญ่ภาพหนึ่งมีจุดเสียจุดเดียว -> แต่ละแบบเก็บแค่กรอบที่คะแนนสูงสุด (TOP_K)
#     + ตัดกรอบที่ขนาดหรือตำแหน่งผิดธรรมชาติของจุดเสียแบบนั้น (SIZE_RANGE, RADIUS, ON_OBJECT)
#  2) น็อตคว่ำ (metal_nut_flip) OWLv2 หาไม่ได้เลย -> ใช้ OpenCV วัด "ความหยาบของผิว"
#     ด้านล่างของน็อตเรียบกว่าด้านบนชัดเจน (เรียบ 2.3-3.1 vs ปกติ 4.4-7.6)
#     วัดแบบนี้ไม่ขึ้นกับการหมุน/กลับด้านภาพ
# ---------------------------------------------------------------------------

# เกณฑ์ความมั่นใจของแต่ละแบบ (ได้จากการไล่หาค่าที่ F1 ดีที่สุดของแต่ละแบบในชุดฝึก)
THRESHOLD = {
    "bottle_broken_large":  0.013,
    "bottle_broken_small":  0.16,
    "bottle_contamination": 0.027,
    "hazelnut_crack":       0.031,
    "hazelnut_cut":         0.36,
    "hazelnut_hole":        0.27,
    "hazelnut_print":       0.125,
    "metal_nut_bent":       0.036,
    "metal_nut_color":      0.052,
    "metal_nut_flip":       1.0,     # ไม่ใช้กรอบจาก OWLv2 — ใช้ OpenCV แทน (ดู nut_texture)
    "metal_nut_scratch":    0.087,
}

# แต่ละแบบเก็บได้กี่กรอบต่อภาพ (ชุดฝึก: ส่วนใหญ่ 1 จุด, รอยขีดข่วนมีได้ถึง 3)
TOP_K = {"metal_nut_scratch": 0.087}

# ขนาดกรอบที่เป็นไปได้ของแต่ละแบบ (สัดส่วนพื้นที่ภาพ) — จากเฉลยชุดฝึก เผื่อขอบไว้
SIZE_RANGE = {
    "bottle_broken_large": (0.05, 0.9),
}
MIN_SIZE = 0.0005
MAX_SIZE = 0.5

FLIP_TEXTURE = 3.7     # ผิวน็อตเรียบกว่านี้ = คว่ำ

# ระยะจากกลางภาพถึงกลางกรอบ (หารด้วยความกว้างภาพ) ที่จุดเสียแต่ละแบบอยู่ได้ — จากเฉลยชุดฝึก
# ชิ้นงานอยู่กลางภาพเสมอ: ขาน็อตอยู่วงนอก, ปากขวดบิ่นอยู่ที่ขอบปาก, รูกลางน็อตไม่ใช่จุดเสีย
# ระยะจากศูนย์กลางไม่เปลี่ยนเมื่อหมุนหรือกลับด้านภาพ
RADIUS = {
    "bottle_broken_small": (0.12, 0.45),
    "metal_nut_bent":      (0.18, 0.50),
    "metal_nut_color":     (0.12, 0.50),
    "metal_nut_scratch":   (0.12, 0.50),
}
ON_OBJECT = ("hazelnut",)   # ชิ้นงานที่กลางกรอบต้องอยู่บนตัวชิ้นงาน (ไม่ใช่พื้นหลัง)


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


def my_filter(image, detections):
    h, w = image.shape[:2]
    labels = {d["label"] for d in detections}

    # --- 1) น็อตคว่ำ: ตัดสินด้วย OpenCV ก่อน ถ้าคว่ำ ทั้งภาพมีแค่จุดเสียนี้
    if any(l.startswith("metal_nut") for l in labels):
        mask, _, box = object_mask(image)
        if nut_texture(image, mask) < FLIP_TEXTURE:
            return [{"label": "metal_nut_flip", "score": 1.0, "box": box}]

    mask = None
    if any(l.startswith(ON_OBJECT) for l in labels):
        _, mask, _ = object_mask(image)

    # --- 2) แต่ละแบบ: ผ่านเกณฑ์ + ขนาดสมเหตุสมผล แล้วเก็บ TOP_K กรอบคะแนนสูงสุด
    by_class = {}
    for d in sorted(detections, key=lambda d: -d["score"]):
        c = d["label"]
        if c == "metal_nut_flip" or d["score"] < THRESHOLD[c]:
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
        kept = by_class.setdefault(c, [])
        if len(kept) < TOP_K.get(c, 1) and not any(iou(d["box"], k["box"]) > 0.3 for k in kept):
            kept.append(d)
    # ทดลองแล้ว: บังคับ "ภาพละแบบเดียว" ทำคะแนนตก (0.587 -> 0.492) จึงไม่ใช้
    return [d for kept in by_class.values() for d in kept]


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

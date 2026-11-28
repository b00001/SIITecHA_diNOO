"""Catalogue of every image transformation in round1/v7/script.py, with real example pictures from the
training set and the numbers each step produces. Output: page/transforms.json (second view of the page)."""
import sys, json, base64, numpy as np, cv2

V7 = "/home/user/siteckm/round1/v7/"
SRC = open(V7 + "script.py").read()
ns = {"np": np, "cv2": cv2}
exec(compile(SRC, "script.py", "exec"), ns)
OUT = sys.argv[1] if len(sys.argv) > 1 else "page/transforms.json"
IMG = "/home/user/work/siitec_round1_train/images/"

def rd(f): return cv2.cvtColor(cv2.imread(IMG + f), cv2.COLOR_BGR2RGB)
def fit(a, side=220):
    s = side / max(a.shape[:2])
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST
    return cv2.resize(a, (max(1, int(a.shape[1] * s)), max(1, int(a.shape[0] * s))), interpolation=interp)
def gray8(x):
    x = np.nan_to_num(np.asarray(x, np.float32)); lo, hi = float(x.min()), float(np.percentile(x, 99.7))
    return (np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
def heat(x, hi=None):
    x = np.nan_to_num(np.asarray(x, np.float32)); hi = hi or float(np.percentile(x[x > 0], 99.5) if (x > 0).any() else 1)
    u = (np.clip(x / hi, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(u, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
def uri(a, side=220):
    a = np.asarray(a)
    if a.dtype == bool: a = a.astype(np.uint8) * 255
    if a.dtype != np.uint8: a = gray8(a)
    a = fit(a, side)
    kind = "png" if a.ndim == 2 and len(np.unique(a[::3, ::3])) <= 3 else "jpg"
    b = cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if a.ndim == 3 else a
    ok, buf = cv2.imencode("." + kind, b, [cv2.IMWRITE_JPEG_QUALITY, 82] if kind == "jpg" else [])
    return f"data:image/{'png' if kind == 'png' else 'jpeg'};base64," + base64.b64encode(buf.tobytes()).decode()
def boxes_on(img, boxes, col=(255, 140, 0), t=None):
    o = img.copy(); t = t or max(2, img.shape[0] // 150)
    for b, c in boxes:
        cv2.rectangle(o, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), c or col, t)
    return o
GT_C, KEEP_C, EVID_C = (40, 200, 120), (255, 140, 0), (120, 100, 230)
def ncomp(m): return cv2.connectedComponentsWithStats((np.asarray(m) > 0).astype(np.uint8))[0] - 1
def labels_rgb(lbl, n):
    rng = np.random.default_rng(3); pal = (rng.integers(60, 255, (n + 1, 3))).astype(np.uint8); pal[0] = 0
    return pal[lbl]
def I(a, cap, side=220): return {"src": uri(a, side), "cap": cap}
def pct(x): return f"{x * 100:.2f}%"

NUT, FLIP, BENT, HZ, PR, CAP, BT = (rd(f) for f in ("train_0025.jpg", "train_0009.jpg", "train_0028.jpg", "train_0071.jpg",
                                                   "train_0015.jpg", "train_0011.jpg", "train_0082.jpg"))
E = []
def add(cat, title, code, where, what, use, imgs=(), facts=(), table=None):
    E.append({"id": f"t{len(E) + 1}", "cat": cat, "title": title, "code": code, "where": where, "what": what, "use": use,
              "imgs": list(imgs), "facts": list(facts), "table": table})

# ======================================================================= 1. colour spaces
g = cv2.cvtColor(NUT, cv2.COLOR_RGB2GRAY)
add("color", "RGB → สีเทา", "cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)",
    [["object_mask", 122], ["nut_texture", 135], ["nut_anomaly", 233], ["silhouette_blobs", 285], ["cap_mask", 324]],
    "รวม 3 ช่องสีเป็นความสว่างช่องเดียว (0.299 R + 0.587 G + 0.114 B)",
    "ใช้เมื่อสนใจแค่ \"สว่าง/มืด\" ไม่สนสี: แยกชิ้นงานด้วย Otsu, วัดความหยาบของผิว, หาจุดศูนย์กลางจากการหมุน",
    [I(NUT, "image (RGB)"), I(g, f"g = สีเทา · ค่า {g.min()}–{g.max()}")])
hsv = cv2.cvtColor(NUT, cv2.COLOR_RGB2HSV); hsvp = cv2.cvtColor(PR, cv2.COLOR_RGB2HSV)
add("color", "RGB → HSV", "cv2.cvtColor(image, cv2.COLOR_RGB2HSV)",
    [["find_print", 163], ["colour_pixels", 180], ["cap_mask", 330]],
    "แยกเป็น H (เฉดสี), S (ความอิ่มสี: สีจัดหรือหม่น), V (ความสว่าง) ทำให้ถาม \"มีสีไหม\" และ \"ขาวไหม\" ได้ตรงๆ",
    "S สูง = มีสี → สีเปื้อนบนโลหะ (colour_pixels) · S ต่ำและ V สูง = ขาว → ตัวพิมพ์บนเปลือก (find_print) · ค่ากลาง S ของก้อน ÷ ของเปลือก → ขั้วสีหม่น (cap_mask)",
    [I(hsv[..., 0], "H ของน็อตสีเปื้อน"), I(hsv[..., 1], "S: จุดสีเปื้อนสว่าง โลหะมืด"), I(hsv[..., 2], "V ความสว่าง"),
     I(hsvp[..., 1], "S ของเฮเซลนัทตัวพิมพ์: ตัวอักษรมืด (ไม่มีสี)"), I(hsvp[..., 2], "V: ตัวอักษรสว่าง")])
lab = cv2.cvtColor(HZ, cv2.COLOR_RGB2LAB)
add("color", "RGB → Lab", "cv2.cvtColor(image, cv2.COLOR_RGB2LAB)",
    [["nut_anomaly", 240], ["bottle_anomaly", 253], ["hazelnut_anomaly", 271], ["dark_map", 308], ["cap_mask", 331]],
    "L = ความสว่าง, a = เขียว↔แดง, b = น้ำเงิน↔เหลือง ระยะห่างระหว่างสองสีในระบบนี้ใกล้กับความต่างที่ตาเห็น",
    "แผนที่ความผิดปกติใช้ระยะ √(ΔL² + Δa² + Δb²) เทียบภาพกับตัวเองหรือกับพื้นผิวที่คาดไว้ · L ใช้หาบริเวณมืด (dark_map) และวัดความสม่ำเสมอของความสว่าง (cap_mask)",
    [I(HZ, "image"), I(lab[..., 0], "L ความสว่าง: เนื้อในที่แตกมืด"), I(lab[..., 1], "a"), I(lab[..., 2], "b")])
add("color", "uint8 → float32 / int16", "image.astype(np.float32)   ·   b.astype(np.int16)",
    [["nut_texture", 135], ["shell_mask", 144], ["nut_anomaly", 240], ["cap_mask", 324], ["dark_map", 308]],
    "เปลี่ยนชนิดตัวเลขก่อนลบกัน ภาพปกติเป็น uint8 (0–255) ซึ่งลบแล้วติดลบไม่ได้",
    "ทุกที่ที่มี \"ภาพ − อีกภาพ\": ความหยาบผิว, ต่างจากสีพื้นหลัง, แผนที่ความผิดปกติ",
    facts=[f"uint8: 10 − 20 = {int((np.array([10], np.uint8) - np.array([20], np.uint8))[0])} (วนรอบ ผิด)", "float32: 10 − 20 = −10 (ถูก)"])

# ======================================================================= 2. resize
m, filled, box = ns["object_mask"](FLIP)
rows = []
for sc in (0.7, 1.0, 1.3):
    for name, im in (("น็อตคว่ำ", FLIP), ("น็อตปกติ", NUT)):
        r = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
        mm = ns["object_mask"](r)[0]
        raw = ns["nut_texture"](r, mm); norm = ns["_flip_info"](r, 600)[0]
        rows.append([f"×{sc}", name, f"{raw:.2f}", f"{norm:.2f}"])
add("resize", "ปรับขนาดให้ชิ้นงานเท่ากันทุกภาพ", "s = nut_size / max(box[2] - box[0], box[3] - box[1])\nimg = cv2.resize(image, None, fx=s, fy=s, interpolation=...)",
    [["_flip_info", 428], ["_flip_info", 429]],
    "ย่อหรือขยายภาพให้น็อตกว้าง 600 px ก่อนวัด (ย่อใช้ INTER_AREA ขยายใช้ INTER_LINEAR)",
    "ความหยาบผิวขึ้นกับความละเอียดภาพ ถ้าไม่ปรับ ภาพย่อ/ขยายจะได้ค่าคนละช่วงจนเกณฑ์ 3.35 ใช้ไม่ได้ (v2 ข้อ 11–12)",
    table={"head": ["ย่อ/ขยายภาพ", "ภาพ", "ความหยาบ (ไม่ปรับขนาด)", "ความหยาบ (ปรับเป็น 600 px)"], "rows": rows},
    facts=["เกณฑ์ v7 = 3.35 · ไม่ปรับขนาด: น็อตคว่ำที่ย่อ ×0.7 ได้ 3.89 เกินเกณฑ์ จะถูกนับว่าไม่คว่ำ (พลาด)", "ปรับขนาดแล้ว: น็อตคว่ำ ≤ 2.47 และน็อตปกติ ≥ 4.88 ทุกขนาด ห่างจากเกณฑ์ทั้งสองฝั่ง"])
add("resize", "ย่อเป็นขนาดทำงาน", "s = size / max(image.shape[:2])\nim = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)",
    [["nut_anomaly", 232], ["silhouette_blobs", 284], ["bottle_anomaly", 252], ["hazelnut_anomaly", 270], ["cap_mask", 323], ["dark_map", 307]],
    "ย่อภาพ 700–1024 px เหลือ 512 (น็อต) 384 (ขวด เฮเซลนัท ขั้ว) หรือ 256 (บริเวณมืด) ด้วย INTER_AREA ซึ่งเฉลี่ยพิกเซลจึงไม่เกิดรอยหยัก",
    "ทำให้เร็วพอสำหรับขีดจำกัด 120 วินาทีของ Colab และทำให้ขนาด kernel (เช่น median 31 px, หน้าต่าง 21 px) มีความหมายเท่ากันทุกภาพ",
    [I(HZ, f"ภาพเดิม {HZ.shape[1]}×{HZ.shape[0]}"), I(cv2.resize(HZ, (384, 384), interpolation=cv2.INTER_AREA), "ย่อเป็น 384×384")])
a256 = ns["_anomaly256"](BT, "bottle", 0.48)
bb = [d for d in sorted(__import__("pickle").load(open("/home/user/work/explain_samples.pkl", "rb"))["small"]["cands"], key=lambda d: -d["score"]) if d["label"] == "bottle_broken_small"][0]["box"]
H, W = BT.shape[:2]
x1, y1, x2, y2 = bb; g256 = [int(x1 * 256 / W), int(y1 * 256 / H), int(x2 * 256 / W) + 1, int(y2 * 256 / H) + 1]
add("resize", "ย่อเป็นตาราง 256×256 ร่วม แล้วแปลงพิกัดกรอบตาม", "an = cv2.resize(an, (256, 256), interpolation=cv2.INTER_AREA)\na = an[int(y1 * 256 / H):int(y2 * 256 / H) + 1, int(x1 * 256 / W):int(x2 * 256 / W) + 1]",
    [["_anomaly256", 357], ["silhouette_blobs", 297], ["dark_map", 307], ["box_anomaly", 372], ["box_mean", 365], ["box_frac", 350]],
    "แผนที่ทุกแบบถูกย่อเป็นขนาดเดียว กรอบจาก OWLv2 (พิกัดภาพเดิม) จึงแปลงเป็นพิกัดแผนที่ได้ด้วยการคูณ 256/W",
    "เอาแผนที่ไปวัดค่าในกรอบ: ผิดปกติ (กฎสองชั้น), มืด (รอยแตก), ขั้ว (v7)",
    [I(boxes_on(BT, [(bb, KEEP_C)]), f"กรอบในภาพเดิม {W}×{H}: [{', '.join(str(int(v)) for v in bb)}]"),
     I(boxes_on(heat(a256, 20), [(g256, (255, 255, 255))], t=1), f"กรอบเดียวกันบนแผนที่ 256: [{', '.join(map(str, g256))}]")])
mk = ns["object_mask"](NUT)[0][300:420, 520:640]
up_a = cv2.resize(mk, (360, 360), interpolation=cv2.INTER_AREA if False else cv2.INTER_LINEAR); up_n = cv2.resize(mk, (360, 360), interpolation=cv2.INTER_NEAREST)
dn_a = cv2.resize(ns["object_mask"](NUT)[0], (90, 90), interpolation=cv2.INTER_AREA); dn_n = cv2.resize(ns["object_mask"](NUT)[0], (90, 90), interpolation=cv2.INTER_NEAREST)
add("resize", "ปรับขนาด mask ด้วย INTER_NEAREST", "msk = cv2.resize(mask, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)",
    [["_flip_info", 430], ["dark_map", 309]],
    "ปรับขนาด mask โดยหยิบพิกเซลที่ใกล้ที่สุด ไม่เฉลี่ย ค่าจึงยังเป็น 0 กับ 255 เท่านั้น",
    "mask ที่ได้ใช้เลือกพิกเซลต่อ (erode, mask[...] > 0) ถ้าเฉลี่ยจะเกิดค่ากลางที่ขอบ",
    [I(dn_a, f"ย่อแบบ INTER_AREA: {len(np.unique(dn_a))} ค่าที่ต่างกัน (ขอบเทา)"), I(dn_n, f"INTER_NEAREST: {len(np.unique(dn_n))} ค่า (0/255)")])

# ======================================================================= 3. blur & filters
_, o_noblur = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
_, o_blur = cv2.threshold(cv2.GaussianBlur(g, (9, 9), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
add("blur", "Gaussian blur ก่อนตัดเกณฑ์", "cv2.GaussianBlur(g, (9, 9), 0)",
    [["object_mask", 123], ["nut_anomaly", 234], ["shell_mask", 144], ["silhouette_blobs", 285]],
    "เฉลี่ยพิกเซลรอบข้างแบบถ่วงน้ำหนัก ลดจุดรบกวนเล็กๆ ก่อนแบ่งสว่าง/มืด",
    "mask ที่ได้ขอบเรียบและมีจุดหลุดน้อยลง จึงหาเส้นรอบรูปได้ตรง",
    [I(o_noblur, f"Otsu ไม่เบลอ: {ncomp(255 - o_noblur)} ก้อนดำ"), I(o_blur, f"เบลอ 9×9 ก่อน: {ncomp(255 - o_blur)} ก้อนดำ")])
gf = cv2.resize(NUT, None, fx=600 / 596, fy=600 / 596, interpolation=cv2.INTER_LINEAR)
gf = cv2.cvtColor(gf, cv2.COLOR_RGB2GRAY).astype(np.float32); bl = cv2.GaussianBlur(gf, (0, 0), 3); hf = np.abs(gf - bl)
add("blur", "ภาพ − ภาพเบลอ = รายละเอียดถี่สูง (high-pass)", "hf = np.abs(g - cv2.GaussianBlur(g, (0, 0), 3))",
    [["nut_texture", 137], ["cap_mask", 325]],
    "ภาพเบลอเก็บแค่ส่วนที่เปลี่ยนช้า (แสงเงา) ลบออกจากภาพจริงจะเหลือแต่รายละเอียดละเอียด เช่น รอยกลึงหรือเส้นใย",
    "ค่าเฉลี่ยในตัวน็อต = ความหยาบ → ตัดสินน็อตคว่ำ · ในขั้ว เอาไปยกกำลังสองแล้วเฉลี่ยเป็นพลังงานความหยาบ",
    [I(gf, "g"), I(bl, "เบลอ σ = 3 px"), I(heat(hf), "|g − เบลอ|")])
labh = cv2.cvtColor(cv2.resize(HZ, (384, 384), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)
bgm = cv2.medianBlur(labh, 31)
add("blur", "Median blur 31 px = พื้นผิวที่ควรเป็น", "bg = cv2.medianBlur(lab, 31)",
    [["hazelnut_anomaly", 272]],
    "แทนแต่ละพิกเซลด้วยค่ามัธยฐานในหน้าต่าง 31×31 จุดเสียเล็กๆ จะหายไปเพราะเป็นส่วนน้อยในหน้าต่าง เหลือแต่สีเปลือกปกติ",
    "ภาพจริง − พื้นผิวที่ควรเป็น = แผนที่ความผิดปกติของเฮเซลนัท (ใช้กับกฎสองชั้นของ cut) เพราะเฮเซลนัทไม่สมมาตรจึงเทียบกับตัวเองที่หมุนไม่ได้",
    [I(labh[..., 0], "L"), I(bgm[..., 0], "median 31: รอยแตกถูกกลบ"), I(heat(np.abs(labh[..., 0].astype(np.float32) - bgm[..., 0])), "|L − median|")])
cg = cv2.cvtColor(cv2.resize(CAP, (384, 384), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32)
hp = cg - cv2.GaussianBlur(cg, (0, 0), 2); en = np.sqrt(cv2.blur(hp * hp, (21, 21)))
add("blur", "Box blur ของ hp² = พลังงานความหยาบเฉพาะที่", "energy = np.sqrt(cv2.blur(hp * hp, (21, 21)))",
    [["cap_mask", 326]],
    "เฉลี่ยกำลังสองของรายละเอียดในหน้าต่าง 21×21 แล้วถอดราก ได้ \"ความหยาบตรงนี้\" ทุกพิกเซล แทนค่าเดียวทั้งภาพแบบ nut_texture",
    "ตัดที่ 5.5 = บริเวณผิวหยาบ → แยกเป็นก้อน → ตัดสินว่าก้อนไหนเป็นขั้ว (v7)",
    [I(CAP, "train_0011 (มีรอยบาก + ขั้ว)"), I(heat(np.abs(hp)), "|hp|"), I(heat(en), f"energy: {en.min():.1f}–{en.max():.1f}")])
add("blur", "Gaussian blur ก่อนเทียบสี", "lab = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 2)",
    [["nut_anomaly", 240], ["bottle_anomaly", 253], ["hazelnut_anomaly", 273], ["cap_mask", 332]],
    "เบลอเล็กน้อย (σ 1.5–2 px) ก่อนลบภาพกับตัวเองที่หมุน หรือก่อนตัดเกณฑ์พลังงาน",
    "ถ้าจุดศูนย์กลางเพี้ยนครึ่งพิกเซล ขอบคมๆ จะเป็นเส้นสว่างทั้งภาพ การเบลอลดเส้นพวกนี้ให้เหลือแต่ความต่างจริง")

# ======================================================================= 4. thresholds
T, _ = cv2.threshold(cv2.GaussianBlur(g, (9, 9), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
hist = np.bincount(cv2.GaussianBlur(g, (9, 9), 0).ravel(), minlength=256)
hv = np.zeros((120, 256, 3), np.uint8) + 255
hm = hist.max()
for i, v in enumerate(hist):
    cv2.line(hv, (i, 119), (i, 119 - int(v / hm * 115)), (70, 80, 100), 1)
cv2.line(hv, (int(T), 0), (int(T), 119), (255, 140, 0), 2)
add("thresh", "Otsu: เลือกเส้นแบ่งเอง", "cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)",
    [["object_mask", 123], ["nut_anomaly", 234], ["silhouette_blobs", 286]],
    "ดู histogram ของความสว่าง แล้วเลือกเส้นแบ่งที่ทำให้สองกลุ่ม (พื้นหลังมืด/ชิ้นงานสว่าง) แยกกันดีที่สุด ไม่ต้องตั้งค่าเอง",
    "mask ชิ้นงาน → กรอบ, ขนาด, เส้นรอบรูป, จุดศูนย์กลาง",
    [I(hv, f"histogram · เส้นส้ม = Otsu เลือก {T:.0f}", 256), I(o_blur, "ผล: สว่างกว่า 58 = ชิ้นงาน")])
pm_otsu = ns["object_mask"](PR)[1]; pm_shell = ns["shell_mask"](PR)
add("thresh", "ต่างจากสีพื้นหลัง (ขอบภาพ) เกินค่าที่กำหนด", "border = np.concatenate([b[:8]..., b[-8:]..., b[:, :8]..., b[:, -8:]...])\nm = np.abs(b - np.median(border, 0)).max(-1) > diff",
    [["shell_mask", 145], ["shell_mask", 147]],
    "เอาพิกเซลแถบขอบภาพกว้าง 8 px (ซึ่งเป็นพื้นหลังเสมอ) หาสีกลาง แล้วถือว่าพิกเซลที่สีต่างจากนี้เกิน 25 ในช่องใดช่องหนึ่งคือชิ้นงาน",
    "mask เปลือกเฮเซลนัท ใช้ต่อใน 4 ที่ (กลางกรอบบนเปลือก, ตัวพิมพ์, บริเวณมืด, ขั้ว) · แทน Otsu ที่พังเมื่อมีตัวพิมพ์สีขาว",
    [I(PR, "train_0015 ตัวพิมพ์"), I(pm_otsu, f"Otsu: ชิ้นงาน {pct((pm_otsu > 0).mean())} (พัง)"), I(pm_shell, f"ต่างจากขอบ: {pct((pm_shell > 0).mean())}")])
inner_p = cv2.erode(pm_shell, np.ones((15, 15), np.uint8)) > 0
white = (hsvp[..., 1] < 60) & (hsvp[..., 2] > 170) & inner_p
col = ns["colour_pixels"](NUT, ns["object_mask"](NUT)[0])
add("thresh", "ช่วงค่า HSV", "white = (hsv[..., 1] < 60) & (hsv[..., 2] > 170) & inner\ncolour = (hsv[..., 1] > 90) & (hsv[..., 2] > 40) & inner",
    [["find_print", 164], ["colour_pixels", 181]],
    "ตัดเกณฑ์หลายช่องพร้อมกันแล้ว AND กับ mask ชิ้นงาน: ขาว = หม่นและสว่าง · มีสี = อิ่มสีและไม่มืดเกินไป",
    "สัดส่วนขาวบนเปลือก > 0.4% = มีตัวพิมพ์ · สัดส่วนสีในกรอบ ≥ 1% = ลดเกณฑ์สีเปื้อนครึ่งหนึ่ง",
    [I(white, f"ขาวบนเปลือก {pct(white.sum() / inner_p.sum())} (เกณฑ์ 0.4%)"), I(col, f"มีสีบนน็อต {col.sum():,} พิกเซล")])
dm = ns["dark_map"](HZ, 25)
Lh = cv2.cvtColor(cv2.resize(HZ, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
sh256 = cv2.resize(ns["shell_mask"](HZ), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
inn = cv2.erode(sh256.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; med = float(np.median(Lh[inn]))
add("thresh", "มืดกว่าค่ากลางของชิ้นงาน", "med = np.median(L[inner])\n(L < med - delta) & inner",
    [["dark_map", 311], ["dark_map", 312]],
    "ไม่ใช้ค่าความมืดตายตัว แต่เทียบกับค่ากลางของเปลือกในภาพนั้น ภาพที่แสงต่างกันจึงยังใช้เกณฑ์เดียวกันได้",
    "สัดส่วนมืดในกรอบรอยแตก ≥ 10% → รับกรอบรอยแตกที่คะแนนต่ำ (CRACK_GATE)",
    [I(Lh, f"L · ค่ากลางเปลือก = {med:.0f}"), I(dm, f"มืดกว่า {med - 25:.0f} = {pct(dm.mean())} ของภาพ")])
add("thresh", "เกณฑ์คงที่บนแผนที่ (ผิวหยาบ, ส่วนสว่าง, รูปทรงต่าง)", "cv2.GaussianBlur(energy, (0, 0), 2) > e_thr   ·   lab[..., 0] > 50   ·   d > 0.5",
    [["cap_mask", 332], ["hazelnut_anomaly", 274], ["silhouette_blobs", 298]],
    "ตัดแผนที่ต่อเนื่องให้เป็นใช่/ไม่ใช่ ด้วยค่าที่ตั้งจากข้อมูลชุดฝึก",
    "ได้ mask ไปแยกเป็นก้อนหรือใช้ปิดส่วนที่ไม่ต้องการ (เช่น เนื้อในมืดถูกตัดออกจากแผนที่เฮเซลนัท)",
    [I(heat(en) , "energy (ขั้ว)"), I((cv2.GaussianBlur(en, (0, 0), 2) > 5.5), "energy > 5.5 = ผิวหยาบ")])

# ======================================================================= 5. morphology
m_raw = o_blur; m_close = cv2.morphologyEx(m_raw, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
add("morph", "Close: ปิดรูเล็ก", "cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))",
    [["object_mask", 124]],
    "ขยายแล้วหด (dilate → erode) ช่องมืดเล็กกว่า 15 px ในตัวชิ้นงานถูกปิด ขอบนอกกลับที่เดิม",
    "mask ต่อเนื่องเป็นก้อนเดียว เส้นรอบรูปจึงเป็นตัวน็อตจริง ไม่แตกเป็นหลายชิ้น",
    [I(m_raw, f"ก่อน: {ncomp(255 - m_raw) - 1} จุดดำในตัวน็อต"), I(m_close, f"หลัง: {ncomp(255 - m_close) - 1} จุด")])
s5 = 512 / max(BENT.shape[:2]); imb = cv2.resize(BENT, None, fx=s5, fy=s5, interpolation=cv2.INTER_AREA)
gb = cv2.GaussianBlur(cv2.cvtColor(imb, cv2.COLOR_RGB2GRAY), (5, 5), 0)
_, mb = cv2.threshold(gb, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
cs, _ = cv2.findContours(mb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
fb = np.zeros_like(mb); cv2.drawContours(fb, [max(cs, key=cv2.contourArea)], -1, 255, -1)
f = fb.astype(np.float32) / 255; Mm = cv2.moments(fb, True); c0 = np.array([Mm["m10"] / Mm["m00"], Mm["m01"] / Mm["m00"]])
c1 = ns["_refine_center"](f, c0, np.ones_like(f, bool), 90, (2, 1, 0.5))
rot = lambda a: cv2.warpAffine(f, cv2.getRotationMatrix2D((float(c1[0]), float(c1[1])), a, 1.0), (f.shape[1], f.shape[0]))
dd = np.min([np.abs(f - rot(a)) for a in (90, 180, 270)], axis=0)
do = cv2.morphologyEx(dd, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
add("morph", "Open: ลบจุดและเส้นบาง", "cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))",
    [["shell_mask", 148], ["silhouette_blobs", 296], ["cap_mask", 333]],
    "หดแล้วขยาย (erode → dilate) อะไรที่บางหรือเล็กกว่า 5 px หายไป ก้อนใหญ่คงรูป",
    "รูปทรงน็อตที่หมุนแล้วต่างกันเล็กน้อยตามขอบ (เส้นบาง) ถูกลบ เหลือแต่ขาที่งอจริง",
    [I(dd, f"ความต่างของรูปทรง: {(dd > 0.5).sum()} px"), I(do, f"หลัง open: {(do > 0.5).sum()} px")])
mn = ns["object_mask"](NUT)[0]
add("morph", "Erode: หดขอบออก", "cv2.erode(mask, np.ones((25, 25), np.uint8)) > 0",
    [["nut_texture", 136], ["find_print", 162], ["colour_pixels", 179], ["hazelnut_anomaly", 274], ["dark_map", 310], ["cap_mask", 327], ["nut_anomaly", 241]],
    "หด mask เข้ามาจากขอบ 5–25 px",
    "ไม่ให้ขอบชิ้นงานปนในการวัด เพราะขอบมีเงา แสงสะท้อน (ขาว) และการเปลี่ยนสีแรง ซึ่งจะทำให้ความหยาบ สีขาว หรือความมืดสูงเกินจริง",
    [I(mn, f"mask {pct((mn > 0).mean())}"), I(cv2.erode(mn, np.ones((25, 25), np.uint8)), f"หด 25 px: {pct((cv2.erode(mn, np.ones((25, 25), np.uint8)) > 0).mean())}")])
k = max(3, PR.shape[0] // 40); wd = cv2.dilate(white.astype(np.uint8) * 255, np.ones((k, k), np.uint8))
add("morph", "Dilate: รวมจุดใกล้กันเป็นก้อนเดียว", "cv2.dilate(white, np.ones((k, k), np.uint8))   # k = ภาพ ÷ 40",
    [["find_print", 169], ["find_colour", 192], ["silhouette_blobs", 299]],
    "ขยายทุกจุดออก k px ตัวอักษรที่อยู่ห่างกันไม่เกิน k จะติดกัน",
    "แยกก้อนแล้วได้ \"ข้อความทั้งก้อน\" เป็นกรอบเดียว แทนกรอบละตัวอักษร (เฉลยวาดคลุมทั้งข้อความ)",
    [I(white, f"ก่อน: {ncomp(white)} ก้อน"), I(wd, f"ขยาย {k} px: {ncomp(wd)} ก้อน")])

# ======================================================================= 6. contours & shape
cs2, _ = cv2.findContours(m_close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv_img = cv2.cvtColor(m_close, cv2.COLOR_GRAY2RGB); cv2.drawContours(cv_img, cs2, -1, (255, 140, 0), 4)
filled_n = ns["object_mask"](NUT)[1]
add("shape", "เส้นรอบรูปที่ใหญ่สุด แล้วถมด้านใน", "cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, ...)\nbig = max(cs, key=cv2.contourArea)\ncv2.drawContours(filled, [big], -1, 255, -1)",
    [["object_mask", 125], ["shell_mask", 149], ["nut_anomaly", 235], ["silhouette_blobs", 287]],
    "หาเส้นรอบรูปด้านนอกทุกเส้น เลือกเส้นที่ล้อมพื้นที่มากที่สุด (= ตัวชิ้นงาน ไม่ใช่ฝุ่น) แล้วระบายทึบข้างใน",
    "mask ทึบไม่มีรู: รูเจาะสีเข้มหรือรอยแตกยังนับว่า \"อยู่บนชิ้นงาน\" (บทเรียน v1: hole ตก 0.80 → 0.20 เพราะใช้ mask ที่มีรู)",
    [I(cv_img, f"{len(cs2)} เส้นรอบรูป (ส้ม)"), I(filled_n, "ถมเส้นใหญ่สุด: รูกลางหายไป")])
add("shape", "กรอบรอบเส้นรอบรูป", "x, y, w, h = cv2.boundingRect(big)",
    [["object_mask", 129], ["_flip_info", 431], ["is_flipped", 157]],
    "สี่เหลี่ยมเล็กสุดที่ครอบเส้นรอบรูป",
    "เป็นคำตอบของน็อตคว่ำโดยตรง (IoU กับเฉลย ≥ 0.96) และใช้คำนวณอัตราปรับขนาดเป็น 600 px",
    [I(boxes_on(FLIP, [(ns["object_mask"](FLIP)[2], KEEP_C)]), f"น็อตคว่ำ: กรอบ [{', '.join(map(str, ns['object_mask'](FLIP)[2]))}]")])
viz = cv2.cvtColor(fb, cv2.COLOR_GRAY2RGB)
cv2.circle(viz, (int(c0[0]), int(c0[1])), 7, (255, 60, 60), -1); cv2.circle(viz, (int(c1[0]), int(c1[1])), 7, (255, 140, 0), 2)
add("shape", "โมเมนต์ → จุดศูนย์กลางมวล", "M = cv2.moments(filled, True)\nc = np.array([M['m10'] / M['m00'], M['m01'] / M['m00']])",
    [["nut_anomaly", 238], ["silhouette_blobs", 291]],
    "ค่าเฉลี่ยพิกัดของทุกพิกเซลใน mask = จุดถ่วงของรูปร่าง",
    "จุดเริ่มต้นสำหรับค้นหาจุดศูนย์กลางที่หมุนแล้วทับตัวเองดีที่สุด (ขางอทำให้จุดถ่วงเพี้ยนเล็กน้อย)",
    [I(viz, f"แดง = จุดถ่วง ({c0[0]:.1f}, {c0[1]:.1f}) · ส้ม = หลังค้นหา ({c1[0]:.1f}, {c1[1]:.1f})")])

# ======================================================================= 7. connected components
n, lbl, st, _ = cv2.connectedComponentsWithStats(wd)
big = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]); pb = ns["find_print"](PR, pm_shell)["box"]
add("blob", "แยกก้อน → เลือกก้อนใหญ่สุด → กรอบ", "n, _, st, _ = cv2.connectedComponentsWithStats(...)\nx, y, w, h = st[1 + np.argmax(st[1:, cv2.CC_STAT_AREA]), :4]",
    [["find_print", 169], ["find_print", 172], ["find_colour", 192], ["find_colour", 195]],
    "ติดป้ายเลขให้แต่ละก้อนที่ต่อกัน ได้สถิติแต่ละก้อน (กรอบ พื้นที่) แล้วเลือกก้อนที่ใหญ่ที่สุด",
    "กรอบตัวพิมพ์ใช้เป็นคำตอบ hazelnut_print แทนกรอบของ OWLv2 (print 0.53 → 1.00)",
    [I(labels_rgb(lbl, n), f"{n - 1} ก้อน (สีละก้อน)"), I(boxes_on(PR, [(pb, KEEP_C)] + [(b["box"], GT_C) for b in __import__("pickle").load(open("/home/user/work/explain_samples.pkl", "rb"))["print"]["answers"]]), "ส้ม = กรอบก้อนใหญ่สุด · เขียว = เฉลย")])
dsil = cv2.resize(do, (256, 256), interpolation=cv2.INTER_AREA); asil = (dsil > 0.5).astype(np.uint8)
n2, cc2, st2, _ = cv2.connectedComponentsWithStats(cv2.dilate(asil, np.ones((7, 7), np.uint8)))
sizes = [int(asil[cc2 == j].sum()) for j in range(1, n2)]
sil = ns["silhouette_blobs"](BENT)
add("blob", "แยกก้อน → กรองตามขนาด → หลายกรอบ", "[box(j) for j in range(1, n) if a[cc == j].sum() >= min_px]",
    [["silhouette_blobs", 299], ["silhouette_blobs", 301]],
    "เก็บทุกก้อนที่ใหญ่พอ (≥ 20 px บนตาราง 256) แปลงกรอบกลับเป็นพิกัดภาพเดิม",
    "กรอบ \"รูปทรงต่าง\" ใช้เป็นหลักฐานขางอ: กรอบ bent ของ OWLv2 ที่ทับบริเวณนี้ผ่านได้ที่เกณฑ์ ×0.8 ไม่มีหลักฐาน = ไม่รับ bent",
    [I(labels_rgb(cc2, n2), f"{n2 - 1} ก้อน ขนาด {sizes} px"), I(boxes_on(BENT, [(b, EVID_C) for b in sil] + [(b["box"], GT_C) for b in __import__("pickle").load(open("/home/user/work/explain_samples.pkl", "rb"))["bent"]["answers"]]), "ม่วง = หลักฐานรูปทรง · เขียว = เฉลย")])
# cap components with decisions
sc = 384 / max(CAP.shape[:2]); imc = cv2.resize(CAP, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
gcap = cv2.cvtColor(imc, cv2.COLOR_RGB2GRAY).astype(np.float32); hpc = gcap - cv2.GaussianBlur(gcap, (0, 0), 2)
enc = np.sqrt(cv2.blur(hpc * hpc, (21, 21))); shc = cv2.erode(ns["shell_mask"](imc), np.ones((7, 7), np.uint8)) > 0
hsvc = cv2.cvtColor(imc, cv2.COLOR_RGB2HSV).astype(np.float32); Lc = cv2.cvtColor(imc, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
rough = ((cv2.GaussianBlur(enc, (0, 0), 2) > 5.5) & shc).astype(np.uint8)
rough = cv2.morphologyEx(rough, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
n3, cc3, _, _ = cv2.connectedComponentsWithStats(rough); shell_s = np.median(hsvc[..., 1][shc]) + 1e-6
vis = imc.copy(); trows = []
for j in range(1, n3):
    comp = cc3 == j
    if comp.sum() < 0.01 * shc.sum(): continue
    e_, l_, s_ = enc[comp].mean(), Lc[comp].std(), np.median(hsvc[..., 1][comp]) / shell_s
    ok = e_ < 8.5 and l_ < 18 and s_ < 0.95
    vis[comp] = (0.45 * vis[comp] + 0.55 * np.array((60, 140, 255) if ok else (230, 60, 60))).astype(np.uint8)
    trows.append([str(j), f"{comp.sum()}", f"{e_:.1f}", f"{l_:.1f}", f"{s_:.2f}", "ขั้ว (ตัดกรอบที่อยู่บนนี้)" if ok else "ไม่ใช่ขั้ว"])
add("blob", "แยกก้อน → วัดสถิติแต่ละก้อน → ตัดสินทีละก้อน", "for j in range(1, n):\n    comp = cc == j\n    if energy[comp].mean() < e_max and L[comp].std() < l_max and np.median(S[comp]) / shell_s < s_max: cap |= comp",
    [["cap_mask", 334], ["cap_mask", 337], ["cap_mask", 341]],
    "ก้อนผิวหยาบแต่ละก้อนถูกวัด 3 ค่า: หยาบเฉลี่ย, ความสม่ำเสมอของความสว่าง (std L), ความอิ่มสีเทียบเปลือก ผ่านครบ 3 ข้อ = ขั้ว",
    "กรอบ crack/cut/hole ที่อยู่บนขั้วเกินครึ่ง = ทักขั้วผิวหยาบ ตัดทิ้ง (v7)",
    [I(CAP, "train_0011"), I(vis, "ฟ้า = ขั้ว · แดง = ผิวหยาบที่ไม่ใช่ขั้ว (รอยบาก)")],
    table={"head": ["ก้อน", "พิกเซล", "หยาบเฉลี่ย (< 8.5)", "std L (< 18)", "สี/เปลือก (< 0.95)", "ผล"], "rows": trows})

# ======================================================================= 8. geometry
Lb = cv2.cvtColor(imb, cv2.COLOR_RGB2LAB)[..., 0]
r90 = ns["_rot"](Lb, c1, 90)
ovl = np.dstack([Lb, r90, Lb])
add("geom", "หมุนภาพรอบจุดศูนย์กลาง", "R = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)\ncv2.warpAffine(img, R, (w, h), borderMode=cv2.BORDER_REPLICATE)",
    [["_rot", 211], ["_rot", 212], ["silhouette_blobs", 294]],
    "สร้างเมทริกซ์หมุนรอบจุด (cx, cy) แล้วย้ายทุกพิกเซลตามนั้น ขอบที่โผล่เติมด้วยสีขอบเดิม",
    "น็อตปกติหมุน 90° แล้วทับตัวเองพอดี ส่วนที่ไม่ทับ = ผิดปกติ",
    [I(Lb, "L น็อตขางอ"), I(r90, "หมุน 90°"), I(ovl, "ซ้อนกัน: ส่วนที่ไม่ทับเป็นสีม่วง/เขียว")])
cost = lambda cc: float(np.abs(f - ns["_rot"](f, cc, 90)).mean())
_lb = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(BT, (384, 384), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 1.5)
_yy, _xx = np.mgrid[:384, :384]
CB = ns["_refine_center"](_lb[..., 0], np.array([192.0, 192.0]), (_xx - 192) ** 2 + (_yy - 192) ** 2 < (0.45 * 384) ** 2, 33, (8, 4, 2, 1))
def bottle_d(c):
    pl = cv2.warpPolar(_lb, (192, 720), (float(c[0]), float(c[1])), 192, cv2.WARP_POLAR_LINEAR)
    md = np.median(pl, axis=0, keepdims=True); ma = np.median(np.abs(pl - md), axis=0, keepdims=True) + 2
    dd_ = np.sqrt((((pl - md) / ma) ** 2).sum(-1)).astype(np.float32)
    return cv2.warpPolar(dd_, (384, 384), (float(c[0]), float(c[1])), 192, cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP)
BHI = float(np.percentile(bottle_d(CB), 99.5))
add("geom", "ค้นหาจุดศูนย์กลางที่หมุนแล้วทับดีที่สุด", "for s in (2, 1, 0.5):\n    while improved: ลอง (±s, 0), (0, ±s) ถ้า cost ลดลงก็ย้าย",
    [["_refine_center", 215], ["cost", 217]],
    "ค้นหาทีละขั้น (coordinate descent): ขยับจุด 4 ทิศ ถ้าหมุนรอบจุดใหม่แล้วภาพต่างน้อยลงก็ย้าย ทำจนไม่ดีขึ้นแล้วลดขนาดขั้น",
    "จุดศูนย์กลางที่แม่นทำให้แผนที่ความไม่สมมาตรเงียบในน็อตปกติ ถ้าเพี้ยน 1–2 px ขอบทุกขาจะสว่าง",
    imgs=[I(heat(bottle_d(np.array([192.0, 192.0])), BHI), f"ขวด: ใช้กลางภาพ (192, 192) · ค่าเฉลี่ยแผนที่ {bottle_d(np.array([192.0, 192.0])).mean():.2f}"),
          I(heat(bottle_d(CB), BHI), f"หลังค้นหา ({CB[0]:.0f}, {CB[1]:.0f}) ย้าย {np.hypot(*(CB - 192)):.1f} px · ค่าเฉลี่ย {bottle_d(CB).mean():.2f}")],
    facts=[f"น็อตขางอ: จุดถ่วง ({c0[0]:.1f}, {c0[1]:.1f}) → หลังค้นหา ({c1[0]:.1f}, {c1[1]:.1f}) ความต่างเฉลี่ย {cost(c0):.4f} → {cost(c1):.4f}",
           f"ขวด: ศูนย์กลางเพี้ยน {np.hypot(*(CB - 192)):.1f} px วงไม่ตรงกับค่ากลางของวง แผนที่สว่างเป็นวงทั้งภาพ (ค่าเฉลี่ย {bottle_d(np.array([192.0, 192.0])).mean():.2f} เทียบ {bottle_d(CB).mean():.2f} หลังค้นหา)"])
labb = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(BT, (384, 384), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 1.5)
cb = ns["_refine_center"](labb[..., 0], np.array([192.0, 192.0]), ((np.mgrid[:384, :384][1] - 192) ** 2 + (np.mgrid[:384, :384][0] - 192) ** 2) < (0.45 * 384) ** 2, 33, (8, 4, 2, 1))
pol = cv2.warpPolar(labb, (192, 720), (float(cb[0]), float(cb[1])), 192, cv2.WARP_POLAR_LINEAR)
back = cv2.warpPolar(pol[..., 0], (384, 384), (float(cb[0]), float(cb[1])), 192, cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP)
add("geom", "คลี่เป็นพิกัดเชิงขั้ว และม้วนกลับ", "pol = cv2.warpPolar(lab, (R, 720), center, R, cv2.WARP_POLAR_LINEAR)\ncv2.warpPolar(d, (w, h), center, R, cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP)",
    [["bottle_anomaly", 260], ["bottle_anomaly", 264]],
    "แปลงวงกลมรอบจุดศูนย์กลางให้เป็นแถบตรง: แถวละ 1 มุม (720 มุม) คอลัมน์ละ 1 รัศมี",
    "ขวดมองจากด้านบนเป็นวงซ้อนกัน หลังคลี่ \"วงเดียวกัน\" กลายเป็นคอลัมน์เดียวกัน จึงหาค่ากลางของวงได้ด้วย np.median ตามแกนมุม",
    [I(BT, "ขวด"), I(cv2.resize(gray8(pol[..., 0]).T, (440, 160), interpolation=cv2.INTER_AREA), "คลี่: แนวนอน = มุม, แนวตั้ง = รัศมี", 440), I(back, "ม้วนกลับ")])

# ======================================================================= 9. self-comparison & combining
s2 = 512 / max(BENT.shape[:2]); im2 = cv2.resize(BENT, None, fx=s2, fy=s2, interpolation=cv2.INTER_AREA)
lab2 = cv2.GaussianBlur(cv2.cvtColor(im2, cv2.COLOR_RGB2LAB).astype(np.float32), (0, 0), 2)
g0 = cv2.cvtColor(im2, cv2.COLOR_RGB2GRAY); _, m2 = cv2.threshold(cv2.GaussianBlur(g0, (9, 9), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
cs3, _ = cv2.findContours(m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); fl2 = np.zeros_like(m2); cv2.drawContours(fl2, [max(cs3, key=cv2.contourArea)], -1, 255, -1)
M2 = cv2.moments(fl2, True); cc = np.array([M2["m10"] / M2["m00"], M2["m01"] / M2["m00"]])
cc = ns["_refine_center"](lab2[..., 0], cc, cv2.erode(fl2, np.ones((5, 5), np.uint8)) > 0, 90, (2, 1, 0.5))
ds = [np.sqrt(((lab2 - ns["_rot"](lab2, cc, a)) ** 2).sum(-1)) for a in (90, 180, 270)]
dmin = np.min(ds, axis=0); hi = float(np.percentile(dmin, 99.5)) * 1.6
add("self", "ต่างจากตัวเองที่หมุนทุกมุม แล้วเอาค่าน้อยสุด", "an = np.min([np.sqrt(((lab - _rot(lab, c, a)) ** 2).sum(-1)) for a in (90, 180, 270)], axis=0)",
    [["nut_anomaly", 242]],
    "คำนวณแผนที่ความต่าง 3 ใบ (หมุน 90, 180, 270°) แล้วเอาค่าน้อยที่สุดต่อพิกเซล จุดที่สว่างได้ต้องต่างจาก \"ทุก\" มุม",
    "ขาที่งอต่างจากขาอื่นทั้ง 3 ขา → สว่าง · จุดที่บังเอิญต่างจากมุมเดียว (เช่น แสงสะท้อนเฉพาะมุม) ถูกกด → แผนที่ใช้กับกฎสองชั้นของ bent และ color",
    [I(heat(ds[0], hi), "หมุน 90°"), I(heat(ds[1], hi), "หมุน 180°"), I(heat(ds[2], hi), "หมุน 270°"), I(heat(dmin, hi), "ค่าน้อยสุด: จุดที่ต่างแค่บางมุมหายไป")])
union = fl2 > 0
for a in (90, 180, 270): union |= ns["_rot"](fl2, cc, a) > 0
add("self", "รวม mask ที่หมุนทุกมุม แล้วศูนย์นอกนั้น", "union = filled > 0\nfor a in (90, 180, 270): union |= _rot(filled, c, a) > 0\nan[~union] = 0",
    [["nut_anomaly", 243], ["nut_anomaly", 246]],
    "พื้นที่ที่น็อตหรือน็อตที่หมุนแล้วครอบอยู่ ส่วนนอกนั้นเป็นพื้นหลังทั้งสองภาพ",
    "ตัดค่ารบกวนจากพื้นหลังออกจากแผนที่ ก่อนวัดค่าในกรอบ",
    [I(fl2, "mask น็อต"), I(union, "รวม 4 มุม")])
add("self", "รูปทรงต่างจากตัวเอง (ไม่สนสี)", "d = np.min([np.abs(f - rot(a)) for a in (90, 180, 270)], axis=0)",
    [["silhouette_blobs", 295]],
    "ทำแบบเดียวกับข้างบน แต่ใช้ mask (0/1) แทนสี จึงเห็นเฉพาะรูปร่างที่เปลี่ยน",
    "น็อตปกติและรอยขีดได้ 0 ทุกภาพ ขางอได้ก้อน → หลักฐานขางอ (v4 ข้อ 41)",
    [I(f, "mask น็อตขางอ"), I(dd, "ส่วนที่รูปทรงต่าง")])
med_p = np.median(pol, axis=0, keepdims=True); mad = np.median(np.abs(pol - med_p), axis=0, keepdims=True) + 2
dpol = np.sqrt((((pol - med_p) / mad) ** 2).sum(-1))
add("self", "เทียบแต่ละวงกับค่ากลางของวง (median / MAD)", "med = np.median(pol, axis=0, keepdims=True)\nmad = np.median(np.abs(pol - med), axis=0, keepdims=True) + 2\nd = np.sqrt((((pol - med) / mad) ** 2).sum(-1))",
    [["bottle_anomaly", 261], ["bottle_anomaly", 263]],
    "ค่ากลาง (median) ของแต่ละรัศมี = สีปกติของวงนั้น · MAD = วงนั้นปกติแปรปรวนแค่ไหน · หารด้วย MAD ทำให้วงที่ลายเยอะไม่ถูกนับว่าผิดปกติง่าย",
    "หลังม้วนกลับได้แผนที่ขวด ใช้กับกฎสองชั้นของ broken_small (และ broken_large ใน v6)",
    [I(cv2.resize(heat(dpol).transpose(1, 0, 2), (440, 160), interpolation=cv2.INTER_AREA), "d บนภาพคลี่: ปากบิ่นสว่าง", 440)])
an_raw = cv2.resize(ns["bottle_anomaly"](BT).astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
add("self", "ตัดนอกวงกลม แล้วหารด้วยค่ากลาง", "an[(xx - 128) ** 2 + (yy - 128) ** 2 > (mask_r * 256) ** 2] = 0\nan / (np.median(an[an > 0]) + 1e-6)",
    [["_anomaly256", 359], ["_anomaly256", 360]],
    "ศูนย์ทุกอย่างนอกวงกลมรัศมี 0.48–0.5 ของภาพ แล้วหารด้วยค่ากลาง ให้ 1 = ระดับปกติของภาพนั้น",
    "ค่าขั้นต่ำของกฎสองชั้น (6, 10.1, 11) จึงหมายถึง \"ผิดปกติกว่าทั่วไปกี่เท่า\" ใช้ได้กับทุกภาพแม้แสงต่างกัน",
    [I(heat(an_raw), f"ก่อน: ค่ากลาง {np.median(an_raw[an_raw > 0]):.2f}"), I(heat(a256, 20), "หลัง: 1 = ปกติ")])

# ======================================================================= 10. map → number in a box
import pickle
SM = pickle.load(open("/home/user/work/explain_samples.pkl", "rb"))
trow = []
for nm, sm, fn_, mp in (("ขวด: box_anomaly (p90)", "small", "box_anomaly", a256), ("เฮเซลนัท: box_mean (บริเวณมืด)", "crack", "box_mean", dm)):
    smp = SM[sm]; img = rd(smp["file"]); Hh, Ww = img.shape[:2]
    lab_ = "bottle_broken_small" if sm == "small" else "hazelnut_crack"
    for d in sorted([d for d in smp["cands"] if d["label"] == lab_], key=lambda d: -d["score"])[:3]:
        trow.append([nm, f"{d['score']:.4f}", f"{ns[fn_](mp, d['box'], Ww, Hh):.3f}"])
col_box = [d for d in SM["color"]["cands"] if d["label"] == "metal_nut_color"]
for d in sorted(col_box, key=lambda d: -d["score"])[:3]:
    trow.append(["น็อต: colour_in_box", f"{d['score']:.4f}", f"{ns['colour_in_box'](col, d['box']):.3f}"])
add("measure", "วัดค่าในกรอบ: p90, ค่าเฉลี่ย, สัดส่วน", "np.percentile(a, 90)   ·   a.mean()   (a = ส่วนของแผนที่ในกรอบ)",
    [["box_anomaly", 373], ["box_mean", 366], ["box_frac", 351], ["colour_in_box", 186]],
    "ย่อแผนที่ทั้งใบเหลือตัวเลขเดียวต่อกรอบ: p90 = ค่าสูงที่ไม่ใช่จุดเดียว (จุดเสียมักเล็กกว่ากรอบ ค่าเฉลี่ยจะจางลง), ค่าเฉลี่ยของ mask 0/1 = สัดส่วน",
    "ตัวเลขนี้คือสิ่งที่ my_filter ใช้ตัดสิน: ผ่านกฎสองชั้น (≥ 10.1), ผ่าน CRACK_GATE (≥ 0.1), ลดเกณฑ์สี (≥ 0.01), อยู่บนขั้ว (> 0.5)",
    table={"head": ["แผนที่", "คะแนน OWLv2 ของกรอบ", "ค่าที่วัดได้ในกรอบ"], "rows": trow})
inner_n = cv2.erode(cv2.resize(mn, None, fx=600 / 596, fy=600 / 596, interpolation=cv2.INTER_NEAREST), np.ones((25, 25), np.uint8)) > 0
add("measure", "ย่อทั้งภาพเหลือตัวเลขเดียว", "float(hf[inner].mean())   ·   (white > 0).sum() / inner.sum()",
    [["nut_texture", 138], ["find_print", 165], ["dark_map", 311], ["cap_mask", 335]],
    "เฉลี่ยหรือนับเฉพาะพิกเซลใน mask: ความหยาบเฉลี่ย, สัดส่วนพิกเซลขาว, ค่ากลางความสว่างของเปลือก, ค่ากลางความอิ่มสีของเปลือก",
    "เทียบกับเกณฑ์ตรงๆ (3.35, 0.4%) หรือใช้เป็นค่าอ้างอิงของภาพนั้น (ค่ากลางเปลือก)",
    facts=[f"ความหยาบน็อตสีเปื้อน = {float(hf[inner_n].mean()):.2f} (> 3.35 = ไม่คว่ำ)", f"พิกเซลขาวบนเปลือกภาพตัวพิมพ์ = {pct(white.sum() / inner_p.sum())} (> 0.4% = มีตัวพิมพ์)",
           f"ค่ากลาง L ของเปลือกเฮเซลนัทแตก = {med:.0f}"])
bimg = BT.copy(); Hb, Wb = BT.shape[:2]
cv2.circle(bimg, (Wb // 2, Hb // 2), int(0.12 * Wb), (255, 255, 255), 2); cv2.circle(bimg, (Wb // 2, Hb // 2), int(0.45 * Wb), (255, 255, 255), 2)
cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
cv2.rectangle(bimg, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), KEEP_C, 4); cv2.circle(bimg, (int(cx), int(cy)), 8, KEEP_C, -1)
rr = float(np.hypot(cx / Wb - .5, cy / Hb - .5)); sz = (bb[2] - bb[0]) * (bb[3] - bb[1]) / (Wb * Hb)
add("measure", "เรขาคณิตของกรอบ: ขนาด, ระยะจากกลางภาพ, จุดกลางบน mask", "size = (x2 - x1) * (y2 - y1) / (w * h)\nr = np.hypot(cx / w - 0.5, cy / h - 0.5)\nmask[int(cy), int(cx)] == 0",
    [["my_filter", 517], ["my_filter", 522], ["my_filter", 527]],
    "สามคำถามกับทุกกรอบ: ใหญ่แค่ไหน (สัดส่วนของภาพ), อยู่ห่างกลางภาพแค่ไหน (ไม่เปลี่ยนเมื่อหมุนภาพ), จุดกลางอยู่บนชิ้นงานไหม",
    "ตัดกรอบที่ขนาดหรือตำแหน่งไม่ใช่ธรรมชาติของจุดเสียแบบนั้น เช่น ปากขวดบิ่นต้องอยู่ที่ระยะ 0.12–0.45",
    [I(bimg, f"วงขาว = ระยะ 0.12 และ 0.45 · กรอบ: ขนาด {pct(sz)}, ระยะ {rr:.3f}")])
wb = SM["crack"]; crk = sorted([d for d in wb["cands"] if d["label"] == "hazelnut_crack"], key=lambda d: -d["score"]); top = crk[0]
wf = ns["wbf_refine"](top, wb["cands"]); gtc = wb["answers"][0]["box"]
sys.path.insert(0, "/home/user/work")
from harness import RECS as _R, candidates as _cands, parse as _parse
_cd = _cands(_parse(open(V7 + "prompts.txt").read()))
scale_rows, ex = [], None
for r_, ds_ in zip(_R, _cd):
    gts_ = [g_ for g_ in r_["boxes"] if g_["label"] in ("metal_nut_bent", "bottle_contamination")]
    if not gts_: continue
    im_ = rd(r_["file"])
    for o_ in ns["my_filter"](im_, [dict(d, box=list(d["box"])) for d in ds_]):
        if o_["label"] not in ("metal_nut_bent", "bottle_contamination"): continue
        x1, y1, x2, y2 = o_["box"]; cxx, cyy = (x1 + x2) / 2, (y1 + y2) / 2
        guess = [cxx - (x2 - x1) / 2.8, cyy - (y2 - y1) / 2.8, cxx + (x2 - x1) / 2.8, cyy + (y2 - y1) / 2.8]
        cand_ = min((d for d in ds_ if d["label"] == o_["label"]), key=lambda d: sum(abs(a - b) for a, b in zip(d["box"], guess)))
        g_ = max(gts_, key=lambda g: ns["iou"](cand_["box"], g["box"]))
        a_, b_ = ns["iou"](cand_["box"], g_["box"]), ns["iou"](o_["box"], g_["box"])
        scale_rows.append((r_["file"], o_["label"], a_, b_))
        if a_ < 0.3 <= b_ and (ex is None or o_["label"] == "bottle_contamination"):
            ex = (im_, cand_["box"], o_["box"], g_["box"], a_, b_, r_["file"])
n_fix = sum(a < 0.3 <= b for *_, a, b in scale_rows); n_keep = sum(a >= 0.3 and b >= 0.3 for *_, a, b in scale_rows); n_lost = sum(a >= 0.3 > b for *_, a, b in scale_rows)
add("measure", "ปรับกรอบ: เฉลี่ยกรอบที่ซ้อนกัน (WBF) และขยายรอบจุดกลาง", "box = [sum(g['box'][i] * g['score'] for g in group) / wsum for i in range(4)]\ncx, cy, hw, hh = ..., (x2 - x1) / 2 * k, (y2 - y1) / 2 * k",
    [["wbf_refine", 462], ["my_filter", 628], ["my_filter", 629]],
    "WBF: พิกัดแต่ละด้าน = ค่าเฉลี่ยของกรอบที่ซ้อนกันถ่วงด้วยคะแนน · BOX_SCALE: ขยายกรอบ 1.4 เท่ารอบจุดกลาง (ไม่ให้ล้นภาพ)",
    "ทำให้กรอบใกล้กับวิธีวาดเฉลย ซึ่งคลุมทั้งบริเวณ เพราะเกณฑ์การแข่งคือ IoU ≥ 0.3",
    [I(boxes_on(HZ, [(top["box"], (255, 60, 60)), (wf["box"], KEEP_C), (gtc, GT_C)]), f"แดง = เดิม IoU {ns['iou'](top['box'], gtc):.3f} · ส้ม = WBF IoU {ns['iou'](wf['box'], gtc):.3f}"),
     I(boxes_on(ex[0], [(ex[1], (255, 60, 60)), (ex[2], KEEP_C), (ex[3], GT_C)]), f"{ex[6]}: แดง = เดิม IoU {ex[4]:.3f} (พลาด) · ส้ม = ×1.4 IoU {ex[5]:.3f} (ถูก)")],
    facts=[f"ขยาย ×1.4 ในชุดฝึก ({len(scale_rows)} กรอบของ bent และ contamination): พลาดกลายเป็นถูก {n_fix} กรอบ · ถูกอยู่แล้วและยังถูก {n_keep} กรอบ · ถูกกลายเป็นพลาด {n_lost} กรอบ",
           f"IoU ของกรอบที่ถูกอยู่แล้วลดลง (มัธยฐาน {np.median([a for *_, a, b in scale_rows if a >= 0.3]):.2f} → {np.median([b for *_, a, b in scale_rows if a >= 0.3]):.2f}) แต่ยังเกิน 0.3 · การแข่งนับแค่ว่าข้าม 0.3 หรือไม่ ไม่ได้ให้คะแนนตาม IoU"])

# ======================================================================= 11. other
fp = NUT[::37, ::37]
add("other", "ลายนิ้วมือภาพสำหรับ cache", "hash(image[::37, ::37].tobytes())",
    [["cached", 417]],
    f"หยิบทุก 37 พิกเซล ได้ภาพ {fp.shape[1]}×{fp.shape[0]} แล้ว hash เป็นตัวเลข เร็วกว่า hash ทั้งภาพมาก แต่ภาพต่างกันแทบไม่มีทางได้ค่าเดียวกัน",
    "เป็นส่วนหนึ่งของกุญแจ cache: ภาพเดิมที่กด Run ซ้ำได้ผลเดิมทันที (Run ที่ 2 จาก ~15 วินาทีเหลือ ~1 วินาที)",
    [I(cv2.resize(fp, (190, 190), interpolation=cv2.INTER_NEAREST), f"{fp.shape[1]}×{fp.shape[0]} พิกเซลที่ใช้ hash")])
drawn = ns["my_draw"](HZ, [wf], wb["answers"])
add("other", "วาดผลลงภาพ", "cv2.rectangle(...) · cv2.putText(...) · cv2.circle(...)",
    [["my_draw", 642], ["my_draw", 645], ["my_draw", 652]],
    "วาดกรอบเฉลย (เขียว) กรอบที่เก็บ (ส้ม) ชื่อแบบ และไฟ OK/NG บนสำเนาของภาพ",
    "แสดงใน Colab ให้ตรวจด้วยตา ไม่มีผลกับคะแนน",
    [I(drawn, "ผลของ my_draw")])

CATS = [("color", "แปลงระบบสี"), ("resize", "ปรับขนาด"), ("blur", "เบลอและกรอง"), ("thresh", "ตัดเกณฑ์เป็น mask"),
        ("morph", "Morphology"), ("shape", "เส้นรอบรูปและรูปร่าง"), ("blob", "แยกก้อน"), ("geom", "หมุนและคลี่"),
        ("self", "เทียบกับตัวเองและรวมแผนที่"), ("measure", "จากแผนที่เป็นตัวเลข"), ("other", "อื่นๆ")]
json.dump({"cats": [{"id": a, "name": b} for a, b in CATS], "items": E}, open(OUT, "w"), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
import os
print(len(E), "transforms ·", os.path.getsize(OUT), "bytes")

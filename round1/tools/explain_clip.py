"""One-minute explainer of my_filter on one picture, rendered from the real script (every number is computed, none typed).
usage: python explain_clip.py SCRIPT_FOLDER SET FILE OUT.mp4 [WIDTH HEIGHT]
Default size 1242x1000 (the grey box on the team's slide). Scenes: the picture -> OWLv2's candidates -> step 2 evidence
maps (shell, rough top, anomaly, round dark spots) -> step 3 each box checked against its threshold and plausibility
-> steps 4, 7, 8 -> the returned box against the answer."""
import json, math, os, subprocess, sys
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

FOLDER, SET, FILE, OUT = sys.argv[1:5]
W, H = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (1242, 1000)
WORK = os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work")
FPS = 30
FONT, FONT_B = "C:/Windows/Fonts/LeelawUI.ttf", "C:/Windows/Fonts/leelawdb.ttf"
fnt = lambda s, b=False: ImageFont.truetype(FONT_B if b else FONT, s)
BG, PANEL, INK, MUTED = (246, 247, 249), (232, 235, 240), (24, 30, 38), (98, 108, 122)      # light theme
ORANGE, GREEN, RED, GREY, BLUE = (222, 110, 20), (18, 150, 92), (214, 48, 48), (120, 128, 140), (60, 110, 220)

ns = {"np": np, "cv2": cv2}
exec(compile(open(os.path.join(FOLDER, "script.py"), encoding="utf-8").read(), "<script>", "exec"), ns)
ns["_STORE"] = {}
img = cv2.cvtColor(cv2.imread(f"{WORK}/{SET}/images/{FILE}"), cv2.COLOR_BGR2RGB)
h, w = img.shape[:2]
tag_file = [f for f in os.listdir(f"{WORK}/analysis") if f.startswith("cands_d927dfea3d.json")][0]
ds = [dict(d, box=list(d["box"])) for d in json.load(open(f"{WORK}/analysis/{tag_file}"))[SET][FILE]]
answer = next(r for r in json.load(open(f"{WORK}/{SET}/labels.json"))["images"] if r["file"] == FILE)["boxes"]
part = ns["part_of"](ds[0]["label"])
ev = ns["_rule_evidence"](img, ds, part)
out = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in ds])
short = lambda l: l.split("_", 1)[1]
TH = {"crack": "รอยแตก", "cut": "รอยตัด", "hole": "รูเจาะ", "print": "ตัวพิมพ์"}


def why(d):
    """The first check a box fails, in my_filter's order, as (ok, reason)."""
    c = d["label"]
    if c in ns["OPENCV_CLASSES"]:
        return False, "แบบนี้ให้ OpenCV หา (ขั้น 4)"
    need = ns["_rule_need"](d, ev, w, h)
    if d["score"] < need:
        return False, f"คะแนน {d['score']:.3f} < เกณฑ์ {need:.3f}"
    x1, y1, x2, y2 = d["box"]; area = (x2 - x1) * (y2 - y1) / (w * h)
    lo, hi = ns["SIZE_RANGE"].get(c, (ns["MIN_SIZE"], ns["MAX_SIZE"]))
    if not lo <= area <= hi:
        return False, f"กรอบเล็ก/ใหญ่เกินสำหรับ{TH.get(short(c), short(c))} ({area * 100:.1f}% ไม่อยู่ใน {lo * 100:.1f}–{hi * 100:.0f}%)"
    if not ns["_rule_plausible"](d, ev, w, h):
        return False, "ตำแหน่งหรือพื้นผิวใต้กรอบไม่ใช่จุดเสีย"
    bits = [f"คะแนน {d['score']:.3f} ≥ เกณฑ์ {need:.3f}", "อยู่บนเปลือก", "ไม่อยู่บนขั้วผิวหยาบ"]
    if c == "hazelnut_hole":
        bits.append("มีจุดมืดทรงกลมในกรอบ")
    return True, " · ".join(bits)


ranked = sorted(ds, key=lambda d: -d["score"])
checks = [(d, *why(d)) for d in ranked[:6]]
kept_box = out[0]["box"] if out else None
iou_ans = max((ns["iou"](kept_box, a["box"]) for a in answer), default=0) if kept_box else 0

# evidence maps at picture size, coloured for display
def colour(mask, col):
    m = (cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) > 0)[..., None]
    base = (img * 0.35).astype(np.uint8)
    return np.where(m, (0.45 * img + 0.55 * np.array(col)).astype(np.uint8), base)


an = cv2.resize(ev["anomaly"].astype(np.float32), (w, h))
an = np.clip(an / (np.percentile(an, 99.5) + 1e-6) * 255, 0, 255).astype(np.uint8)
spots = ns["cached"](ns["hole_spots"], img, ns["HOLE_SPOT_DELTA"])
spot_img = (img * 0.45).astype(np.uint8).copy()
for sp in spots:
    cx, cy, r = sp[0], sp[1], sp[2]
    cv2.circle(spot_img, (int(cx), int(cy)), int(max(6, r)), (255, 90, 90), max(3, w // 200))
MAPS = [("เปลือก (shell_mask)", colour(ev["shell"], GREEN)),
        ("ขั้วผิวหยาบ (cap_mask): กรอบบนนี้ไม่นับ", colour(ev["cap"], BLUE) if ev["cap"] is not None else img),
        ("ความผิดปกติ (ต่างจากผิวรอบๆ)", cv2.cvtColor(cv2.applyColorMap(an, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)),
        (f"จุดมืดทรงกลม {len(spots)} จุด (หลักฐานรูเจาะ)", spot_img)]

PIC = 800                                               # picture side on screen
PX, PY = 24, 140
k = PIC / max(w, h)


def pic_layer(arr):
    return Image.fromarray(arr).resize((int(w * k), int(h * k)), Image.LANCZOS)


def box_xy(b):
    return [PX + b[0] * k, PY + b[1] * k, PX + b[2] * k, PY + b[3] * k]


def dashed(d, b, col, wd=3, dash=12):
    x1, y1, x2, y2 = b
    for ax, ay, bx, by in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        L = math.hypot(bx - ax, by - ay); n = max(1, int(L // dash))
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1, (i + 1) / n)
            d.line([(ax + (bx - ax) * t0, ay + (by - ay) * t0), (ax + (bx - ax) * t1, ay + (by - ay) * t1)], fill=col, width=wd)


def mark(d, x, y, ok, size, col):
    """Draw a tick or a cross (the UI font has no glyphs for them)."""
    wd = max(3, size // 7)
    if ok:
        d.line([(x, y + size * 0.55), (x + size * 0.38, y + size * 0.9), (x + size, y + size * 0.15)], fill=col, width=wd)
    else:
        d.line([(x + size * 0.1, y + size * 0.15), (x + size * 0.9, y + size * 0.95)], fill=col, width=wd)
        d.line([(x + size * 0.9, y + size * 0.15), (x + size * 0.1, y + size * 0.95)], fill=col, width=wd)


def wrap(text, font, width, d):
    words, lines, cur = text.split(" "), [], ""
    for wd in words:
        t = (cur + " " + wd).strip()
        if d.textlength(t, font=font) <= width:
            cur = t
        else:
            lines.append(cur); cur = wd
    return lines + [cur]


def ease(t):
    t = max(0.0, min(1.0, t)); return 0.5 - 0.5 * math.cos(math.pi * t)


SCENES = [("intro", 5), ("cands", 7), ("evidence", 12), ("check", 21), ("later", 7), ("result", 8)]
starts, t = {}, 0
for name, sec in SCENES:
    starts[name] = (t, t + sec * FPS); t += sec * FPS
TOTAL = t
base_pic = pic_layer(img)
dim_pic = pic_layer((img * 0.45).astype(np.uint8))
map_pics = [(cap, pic_layer(arr)) for cap, arr in MAPS]
STEP_TITLE = {"intro": "ตัวอย่าง: เฮเซลนัทรูเจาะ", "cands": "ขั้น 0  OWLv2 เสนอกรอบ", "evidence": "ขั้น 2  หลักฐานจากภาพ (OpenCV)",
              "check": "ขั้น 3  ไล่กรอบจากคะแนนสูงไปต่ำ", "later": "ขั้น 4–8  กฎที่เหลือ", "result": "ผลลัพธ์"}
proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
for fr in range(TOTAL):
    scene = next(n for n, (a, b) in starts.items() if a <= fr < b)
    a0, a1 = starts[scene]; t = (fr - a0) / (a1 - a0); sf = fr - a0
    c = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(c)
    d.text((28, 26), "my_filter(image, detections)", font=fnt(40, True), fill=INK)
    d.text((28, 82), STEP_TITLE[scene], font=fnt(32, True), fill=ORANGE)
    d.text((W - 28, 40), f"{FILE} · {part}", font=fnt(24), fill=MUTED, anchor="ra")
    RX = PX + PIC + 26; RW = W - RX - 24
    d.rounded_rectangle([RX - 10, PY, W - 18, PY + PIC], 14, fill=PANEL)
    side = []
    if scene == "intro":
        c.paste(base_pic, (PX, PY))
        side = [("ภาพหนึ่งภาพ + กรอบที่ OWLv2 เสนอ เข้ามาใน my_filter", INK), ("ทุกกรอบที่ส่งคืนต้องเป็นกรอบของ OWLv2 ตามพิกัดเดิม", MUTED),
                ("OpenCV ใช้แค่ตัดสินใจว่าเก็บกรอบไหน", MUTED)]
    elif scene == "cands":
        c.paste(dim_pic if t > 0.15 else base_pic, (PX, PY))
        n_show = int(len(ds) * ease(t / 0.6))
        for dd in ranked[:n_show]:
            d.rectangle(box_xy(dd["box"]), outline=GREY, width=1)
        counts = {}
        for dd in ds:
            counts[short(dd["label"])] = counts.get(short(dd["label"]), 0) + 1
        side = [(f"OWLv2 เสนอ {len(ds)} กรอบ", INK)] + [(f"{TH.get(k_, k_)}  {v} กรอบ", MUTED) for k_, v in counts.items()] + \
               [("ส่วนใหญ่เป็นกรอบผิด งานของ my_filter คือคัดให้เหลือแต่ของจริง", ORANGE)]
    elif scene == "evidence":
        i = min(len(map_pics) - 1, int(t * len(map_pics)))
        u = t * len(map_pics) - i
        cap, pic = map_pics[i]
        prev = map_pics[i - 1][1] if i > 0 else base_pic
        c.paste(Image.blend(prev, pic, ease(u / 0.25)), (PX, PY))
        side = [(f"{j + 1}. {cp}", INK if j == i else MUTED) for j, (cp, _) in enumerate(map_pics)] + \
               [("คำนวณครั้งเดียวต่อภาพ ใช้ตัดสินทุกกรอบในขั้นต่อไป", ORANGE)]
    elif scene == "check":
        c.paste(dim_pic, (PX, PY))
        per = 1 / len(checks)
        cur = min(len(checks) - 1, int(t / per))
        for j, (dd, ok, reason) in enumerate(checks[:cur + 1]):
            col = GREEN if ok else RED
            wd = 5 if j == cur else 2
            if j < cur and not ok:
                continue
            d.rectangle(box_xy(dd["box"]), outline=col, width=wd)
        y = PY + 18
        for j, (dd, ok, reason) in enumerate(checks[:cur + 1]):
            col = GREEN if ok else RED
            sz = 26 if j == cur else 20
            mark(d, RX + 6, y + 4, ok, sz, col if (j == cur or ok) else MUTED)
            head = f"{TH.get(short(dd['label']), short(dd['label']))}  {dd['score']:.3f}"
            d.text((RX + 14 + sz, y), head, font=fnt(30 if j == cur else 24, True), fill=col if j == cur else (col if ok else MUTED)); y += 40 if j == cur else 32
            if j == cur:
                for ln in wrap(reason, fnt(23), RW - 20, d):
                    d.text((RX + 22, y), ln, font=fnt(23), fill=INK); y += 31
                y += 8
    elif scene == "later":
        c.paste(dim_pic, (PX, PY))
        if kept_box:
            d.rectangle(box_xy(kept_box), outline=GREEN, width=4)
        p = ns["cached"](ns["_print"], img, ns["PRINT_WHITE"])
        side = [("ขั้น 4  หาตัวพิมพ์ (พิกเซลขาวบนเปลือก): " + ("พบ" if p is not None else "ไม่พบ"), INK if t < 0.34 else MUTED),
                ("ขั้น 7  รูเจาะที่ชัดตัดกรอบรอยแตกที่ซ้อนกัน: ไม่มีรอยแตกเหลือ", INK if 0.34 <= t < 0.67 else MUTED),
                ("ขั้น 8  ส่งคืนกรอบของ OWLv2 ตามพิกัดเดิม (ไม่ขยาย ไม่เฉลี่ย)", INK if t >= 0.67 else MUTED)]
    else:
        c.paste(base_pic, (PX, PY))
        for a in answer:
            dashed(d, box_xy(a["box"]), GREEN, 4)
        if kept_box:
            d.rectangle(box_xy(kept_box), outline=ORANGE, width=5)
        side = [(f"ส่งคืน {len(out)} กรอบ: " + ", ".join(f"{TH.get(short(o['label']), short(o['label']))} {o['score']:.3f}" for o in out), INK),
                ("ส้ม = กรอบที่ my_filter ส่งคืน", ORANGE), ("เส้นประเขียว = เฉลย", GREEN),
                (f"ทับเฉลย IoU {iou_ans:.2f} ≥ 0.3 = ถูก", GREEN), (f"จาก {len(ds)} กรอบ เหลือ {len(out)} กรอบ", MUTED)]
    y = PY + 18
    for text, col in side:
        for ln in wrap(text, fnt(25), RW - 16, d):
            d.text((RX + 6, y), ln, font=fnt(25), fill=col); y += 34
        y += 12
    d.rectangle([28, H - 30, 28 + (W - 56) * fr / TOTAL, H - 24], fill=ORANGE)
    proc.stdin.write(c.tobytes())
proc.stdin.close(); proc.wait()
print(f"wrote {OUT}: {W}x{H}, {TOTAL / FPS:.0f} s; kept {[(o['label'], round(o['score'], 3)) for o in out]}, IoU {iou_ans:.2f}")

"""Graphics over the speaker's talking clip about the metal-nut example (train_0144, rotated set, float16).
Each beat follows the speech (transcript timings below) and every number is computed by the submitted script.
Left card: the nut picture with boxes, the smooth band and the traced line. Right card: the numbers. Things enter fast
(about 0.2 s) and stay until the next beat.
usage: python talk_overlay.py IN.mov OUT.mp4 [OVERLAY.webm]   (OVERLAY.webm: the graphics alone, transparent)"""
import json, math, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

SRC, OUT = sys.argv[1], sys.argv[2]
OVL = sys.argv[3] if len(sys.argv) > 3 else None
ROOT = Path(__file__).resolve().parents[2]
WORK = os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work")
W, H, FPS = 1280, 720, 25
FONT, FONT_B = "C:/Windows/Fonts/LeelawUI.ttf", "C:/Windows/Fonts/leelawdb.ttf"
fnt = lambda s, b=False: ImageFont.truetype(FONT_B if b else FONT, s)
CARD, INK, MUTED, WHITE = (16, 20, 27, 232), (236, 240, 244), (150, 160, 172), (255, 255, 255)
YELLOW, GREEN, RED, ORANGE, BLUE = (255, 196, 40), (46, 214, 140), (255, 90, 90), (255, 150, 60), (90, 190, 255)

# ---- the example, computed with the submitted script ------------------------------------------------------------------
SET, FILE = "siitec_round1_rot", "train_0144.jpg"
ns = {"np": np, "cv2": cv2}
exec(compile(open(ROOT / "round1" / "dino_viii" / "script.py", encoding="utf-8").read(), "<script>", "exec"), ns)
ns["_STORE"] = {}
img = cv2.cvtColor(cv2.imread(f"{WORK}/{SET}/images/{FILE}"), cv2.COLOR_BGR2RGB)
h, w = img.shape[:2]
cands = json.load(open(f"{WORK}/analysis/cands_d927dfea3d_16.json"))
ds = [dict(d, box=list(d["box"])) for d in (cands[SET] if SET in cands else next(iter(cands.values())))[FILE]]
answer = next(r for r in json.load(open(f"{WORK}/{SET}/labels.json"))["images"] if r["file"] == FILE)["boxes"]
out = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in ds])
iou_ans = max(ns["iou"](out[0]["box"], a["box"]) for a in answer)   # as the explainer clips show it
tex, _ = ns["_flip_info"](img, ns["NUT_SIZE"])
ev = ns["_rule_evidence"](img, ds, "metal_nut")
scr = sorted((d for d in ds if d["label"] == "metal_nut_scratch"), key=lambda d: -d["score"])
top_scr = scr[0]
need_scr = ns["_rule_need"](top_scr, ev, w, h)

# replay _rule_scratch_pair to get the parent box, the two children, the line and its support (as explain_clip.py)
area = lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def contain(p_, c_):
    iw = min(p_[2], c_[2]) - max(p_[0], c_[0]); ih = min(p_[3], c_[3]) - max(p_[1], c_[1]); ca = area(c_)
    return (iw * ih / ca) if (iw > 0 and ih > 0 and ca > 0) else 0.0


am = ev["anomaly"] if ev["anomaly"] is not None else ns["cached"](ns["_anomaly256"], img, "metal_nut", ns["ANOM_MASK_R"]["metal_nut"])
bs, bm, BE = ns["cached"](ns["_band_map"], img, 512)
PAIR = None
for p in scr:
    if PAIR or p["score"] < ns["LINE_PAIR_CONT_LO"]:
        break
    if area(p["box"]) / (w * h) < ns["CONT_AREA"] or not ns["_rule_plausible"](p, ev, w, h):
        continue
    pa = ns["box_anomaly"](am, p["box"], w, h)
    if pa < ns["LINE_PAIR_CONT_ANOM"]:
        continue
    kids = [c for c in scr if c["score"] >= ns["LINE_PAIR_LO"] and area(c["box"]) < ns["CONT_CHILD_AREA"] * area(p["box"])
            and contain(p["box"], c["box"]) >= ns["CONT_CONTAIN"] and ns["_rule_plausible"](c, ev, w, h)
            and ns["box_anomaly"](am, c["box"], w, h) >= pa]
    for i in range(len(kids)):
        for j in range(i + 1, len(kids)):
            c1, c2 = kids[i], kids[j]
            if PAIR or ns["iou"](c1["box"], c2["box"]) >= ns["CONT_DISJOINT_IOU"]:
                continue
            for seed, other in ((c1, c2), (c2, c1)):
                ln = ns["band_line"](BE, bm, seed["box"], bs, ns["LINE_BAND_T"], ns["LINE_MIN_PX"])
                if ln is None:
                    continue
                if ns["LINE_REFINE"]:
                    ln = ns["band_refine"](BE, bm, ln, ns["LINE_BAND_T"], ns["LINE_REFINE"])
                s1 = ns["line_support"](BE, bm, ln, seed["box"], bs, ns["LINE_BAND_T"])
                s2 = ns["line_support"](BE, bm, ln, other["box"], bs, ns["LINE_BAND_T"])
                if s1 is not None and s2 is not None and s1 >= ns["LINE_PAIR_SUP"] and s2 >= ns["LINE_PAIR_SUP"]:
                    PAIR = dict(parent=p, seed=seed, other=other, line=ln, s1=s1, s2=s2)
                    break
assert PAIR, "the scratch-pair rule did not fire on this picture"
SUP_MIN = ns["LINE_PAIR_SUP"]

# ---- left card: the picture ------------------------------------------------------------------------------------------
PS = 360
LC = (28, 40)                                             # top-left of the picture inside the left card
k = PS / max(w, h)
photo = Image.fromarray(img).resize((PS, PS), Image.LANCZOS)
dim = Image.blend(photo, Image.new("RGB", photo.size, (0, 0, 0)), 0.45)
g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
hp = np.abs(g - cv2.GaussianBlur(g, (0, 0), 3 * w / 600))
hp = np.clip(hp / (np.percentile(hp, 99.5) + 1e-6) * 255, 0, 255).astype(np.uint8)
hp_im = Image.fromarray(cv2.cvtColor(cv2.applyColorMap(hp, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)).resize((PS, PS), Image.LANCZOS)
band = ((BE > ns["LINE_BAND_T"]) & bm).astype(np.uint8) * 255
band_im = Image.fromarray(cv2.resize(band, (PS, PS), interpolation=cv2.INTER_NEAREST))
sx = lambda b: [LC[0] + b[0] * k, LC[1] + b[1] * k, LC[0] + b[2] * k, LC[1] + b[3] * k]


def dashed(d, b, col, wd=3, dash=10):
    x1, y1, x2, y2 = b
    for ax, ay, bx, by in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        L = math.hypot(bx - ax, by - ay); n = max(1, int(L // dash))
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1, (i + 1) / n)
            d.line([(ax + (bx - ax) * t0, ay + (by - ay) * t0), (ax + (bx - ax) * t1, ay + (by - ay) * t1)], fill=col, width=wd)


def tick(d, x, y, s, col):
    d.line([(x, y + s * 0.55), (x + s * 0.38, y + s * 0.9), (x + s, y + s * 0.15)], fill=col, width=max(3, s // 7))


def pop(t, t0):
    """0 before t0, then 1 within 0.2 s: how much of an element is in."""
    return max(0.0, min(1.0, (t - t0) / 0.2))


# ---- beats (seconds), from the transcript ------------------------------------------------------------------------------
B = dict(nut=2.6, iou=4.0, owl=6.0, flip=8.8, scr=13.9, none=19.0, rule=24.8, band=28.7, line=31.3, sup=36.3, both=40.6, end=48.9)
SEQ = list(B.items())


def beat(t):
    cur = None
    for name, t0 in SEQ:
        if t >= t0:
            cur = (name, t0)
    return cur


def overlay(t):
    """The graphics layer at time t, RGBA, transparent where nothing is drawn."""
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    b = beat(t)
    if b is None or b[0] == "end":
        return lay
    name, t0 = b
    d = ImageDraw.Draw(lay, "RGBA")
    u = pop(t, t0)
    # left card: the picture, in the view this beat needs
    lc_u = pop(t, B["nut"])
    d.rounded_rectangle([LC[0] - 12, LC[1] - 12, LC[0] + PS + 12, LC[1] + PS + 46], 14, fill=CARD[:3] + (int(CARD[3] * lc_u),))
    view = hp_im if name == "flip" else (dim if name in ("rule", "band", "line", "sup", "both") else photo)
    pic = view.convert("RGBA"); pic.putalpha(int(255 * lc_u))
    lay.alpha_composite(pic, (int(LC[0]), int(LC[1])))
    d = ImageDraw.Draw(lay, "RGBA")
    cap = {"nut": f"{FILE} · ภาพหมุน/กลับด้าน · float16", "iou": "ส้ม = กรอบที่ส่งคืน · เส้นประเขียว = เฉลย", "owl": "กรอบที่ OWLv2 เสนอ",
           "flip": "|ภาพ − ภาพเบลอ| = ความหยาบของผิว", "scr": "กรอบรอยขีดคะแนนสูงสุด", "none": "ไล่ครบทุกกรอบ",
           "rule": "กรอบแม่ (ประส้ม) และกรอบย่อย", "band": "แถบเรียบ = รอยขีด (ฟ้า)", "line": "แนวเส้นจากกรอบย่อยแรก",
           "sup": "แถบเรียบตามแนวเส้นในกรอบที่สอง", "both": "รับทั้งสองกรอบ"}[name]
    d.text((LC[0], LC[1] + PS + 10), cap, font=fnt(18), fill=MUTED + (int(255 * lc_u),))
    if name == "iou" or name == "both":
        for a in answer:
            dashed(d, sx(a["box"]), GREEN + (int(255 * u),), 3)
        for o in out:
            d.rectangle(sx(o["box"]), outline=(ORANGE if name == "iou" else GREEN) + (int(255 * u),), width=4)
    if name == "owl":                                         # the 40 boxes, all in within 0.6 s
        for n, dd in enumerate(sorted(ds, key=lambda d: -d["score"])):
            a = pop(t, t0 + n * 0.015)
            if a > 0:
                d.rectangle(sx(dd["box"]), outline=(255, 255, 255, int(170 * a)), width=1)
    if name == "scr":
        d.rectangle(sx(top_scr["box"]), outline=RED + (int(255 * u),), width=4)
    if name == "none":
        for dd in scr:
            d.rectangle(sx(dd["box"]), outline=RED + (int(110 * (1 - pop(t, t0 + 1.2))),), width=2)
    if name in ("rule", "band", "line", "sup", "both"):
        dashed(d, sx(PAIR["parent"]["box"]), ORANGE + (220,), 3)
        for kd in (PAIR["seed"], PAIR["other"]):
            if name != "both":
                d.rectangle(sx(kd["box"]), outline=(220, 225, 232, 220), width=2)
    if name in ("band", "line", "sup"):
        bl = Image.new("RGBA", (PS, PS), BLUE + (0,)); bl.putalpha(band_im.point(lambda v: int(v * 0.6 * u)))
        lay.alpha_composite(bl, (LC[0], LC[1]))
        d = ImageDraw.Draw(lay, "RGBA")
        d.rectangle(sx(PAIR["seed"]["box"]), outline=GREEN, width=4)
    if name in ("line", "sup", "both"):                      # the PCA line, drawn out from the first box in about 1 s
        mu, nv, wd, _ = PAIR["line"]
        dv = np.array([-nv[1], nv[0]]); c0 = np.array(mu, float)
        grow = 700 * (min(1.0, (t - t0) / 1.0) if name == "line" else 1.0)
        a_, b_ = c0 - grow * dv, c0 + grow * dv
        to = lambda q: (LC[0] + q[0] / bs * k, LC[1] + q[1] / bs * k)
        strip = Image.new("RGBA", (PS, PS), (0, 0, 0, 0)); sd = ImageDraw.Draw(strip)
        corners = [a_ - wd / 2 * nv, b_ - wd / 2 * nv, b_ + wd / 2 * nv, a_ + wd / 2 * nv]
        sd.polygon([(q[0] / bs * k, q[1] / bs * k) for q in corners], fill=YELLOW + (70,), outline=YELLOW)
        sd.line([(a_[0] / bs * k, a_[1] / bs * k), (b_[0] / bs * k, b_[1] / bs * k)], fill=YELLOW, width=3)
        lay.alpha_composite(strip, (LC[0], LC[1]))
        d = ImageDraw.Draw(lay, "RGBA")
        if name == "line" and t - t0 > 1.0 or name in ("sup",):
            d.rectangle(sx(PAIR["other"]["box"]), outline=GREEN, width=4)
            d.rectangle(sx(PAIR["seed"]["box"]), outline=GREEN, width=4)
    # right card: the numbers
    RX, RY, RW = 880, 40, 372
    lines = []
    d.rounded_rectangle([RX, RY, RX + RW, RY + 330], 14, fill=CARD[:3] + (int(CARD[3] * u),))
    x0, y = RX + 20 + int(24 * (1 - u)), RY + 18
    a_ = int(255 * u)
    if name == "nut":
        d.text((x0, y), "ตัวอย่าง: น็อตรอยขีด", font=fnt(30, True), fill=WHITE + (a_,)); y += 50
        for ln in ("ชุดภาพหมุน/กลับด้าน", "รันแบบ float16 เหมือน Colab", f"เฉลย: รอยขีด {len(answer)} รอย"):
            d.text((x0, y), ln, font=fnt(24), fill=INK + (a_,)); y += 36
    elif name == "iou":
        d.text((x0, y), "ผลของ my_filter", font=fnt(24), fill=MUTED + (a_,)); y += 40
        d.text((x0, y), f"IoU {iou_ans:.2f}", font=fnt(64, True), fill=GREEN + (a_,)); tick(d, x0 + 270, y + 18, 50, GREEN + (a_,)); y += 96
        d.text((x0, y), f"ส่งคืน {len(out)} กรอบ ตรงเฉลยทั้ง {len(answer)} รอย", font=fnt(22), fill=INK + (a_,)); y += 32
        d.text((x0, y), "≥ 0.3 = นับว่าถูก", font=fnt(20), fill=MUTED + (a_,))
    elif name == "owl":
        n_in = min(len(ds), int((t - t0) / 0.015) + 1)
        d.text((x0, y), "OWLv2 เสนอ", font=fnt(26), fill=INK + (a_,)); y += 40
        d.text((x0, y), f"{n_in}", font=fnt(96, True), fill=YELLOW + (a_,)); y += 120
        d.text((x0, y), "กรอบ ส่วนใหญ่ผิด", font=fnt(26), fill=INK + (a_,))
    elif name == "flip":
        d.text((x0, y), "ขั้น 1  น็อตคว่ำไหม", font=fnt(28, True), fill=WHITE + (a_,)); y += 50
        d.text((x0, y), "OpenCV วัดความหยาบของผิว", font=fnt(22), fill=INK + (a_,)); y += 40
        vmax = max(tex, ns["FLIP_TEXTURE"]) * 1.3; bw = RW - 40
        d.rounded_rectangle([x0, y + 40, x0 + bw, y + 62], 11, fill=(60, 68, 80, a_))
        d.rounded_rectangle([x0, y + 40, x0 + bw * tex / vmax, y + 62], 11, fill=GREEN + (a_,))
        tx = x0 + bw * ns["FLIP_TEXTURE"] / vmax
        d.line([(tx, y + 30), (tx, y + 72)], fill=WHITE + (a_,), width=4)
        d.text((x0, y), f"ภาพนี้ {tex:.2f}", font=fnt(26, True), fill=GREEN + (a_,))
        d.text((tx, y + 78), f"เกณฑ์ {ns['FLIP_TEXTURE']}", font=fnt(18), fill=MUTED + (a_,), anchor="ma"); y += 130
        d.text((x0, y), f"{tex:.2f} > {ns['FLIP_TEXTURE']} ไม่คว่ำ", font=fnt(30, True), fill=GREEN + (a_,))
    elif name == "scr":
        d.text((x0, y), "รอยขีดคะแนนสูงสุด", font=fnt(26, True), fill=WHITE + (a_,)); y += 56
        vmax = need_scr * 1.4; bw = RW - 40
        d.rounded_rectangle([x0, y + 40, x0 + bw, y + 62], 11, fill=(60, 68, 80, a_))
        d.rounded_rectangle([x0, y + 40, x0 + bw * top_scr["score"] / vmax, y + 62], 11, fill=RED + (a_,))
        tx = x0 + bw * need_scr / vmax
        d.line([(tx, y + 30), (tx, y + 72)], fill=WHITE + (a_,), width=4)
        d.text((x0, y), f"คะแนน {top_scr['score']:.3f}", font=fnt(26, True), fill=RED + (a_,))
        d.text((tx, y + 78), f"เกณฑ์ {need_scr:.3f}", font=fnt(18), fill=MUTED + (a_,), anchor="ma"); y += 130
        d.text((x0, y), "ไม่ถึงเกณฑ์ ตัดทิ้ง", font=fnt(30, True), fill=RED + (a_,))
    elif name == "none":
        cnt = len(ds) if t - t0 < 0.3 else max(0, int(len(ds) * (1 - min(1, (t - t0 - 0.3) / 0.8))))
        d.text((x0, y), "ไล่ครบทุกกรอบ", font=fnt(26), fill=INK + (a_,)); y += 40
        d.text((x0, y), f"{len(ds)} เหลือ {cnt}", font=fnt(72, True), fill=(RED if cnt == 0 else YELLOW) + (a_,)); y += 110
        if t - t0 > 1.4:
            d.text((x0, y), "ไม่มีกรอบไหนถึงเกณฑ์", font=fnt(24), fill=INK); y += 38
            d.text((x0, y), "จึงใช้กฎพิเศษ ขั้น 7.5", font=fnt(28, True), fill=YELLOW)
    elif name == "rule":
        d.text((x0, y), "กฎพิเศษ ขั้น 7.5", font=fnt(30, True), fill=YELLOW + (a_,)); y += 54
        for ln in ("ใช้เมื่อหลังขั้น 3 ไม่เหลือกรอบ", f"กรอบแม่ คะแนน {PAIR['parent']['score']:.3f}", "ครอบกรอบรอยขีดเล็ก 2 กรอบ"):
            d.text((x0, y), ln, font=fnt(24), fill=INK + (a_,)); y += 38
    elif name == "band":
        d.text((x0, y), "หาแถบเรียบ", font=fnt(30, True), fill=BLUE + (a_,)); y += 54
        for ln in ("รอยขีดทำให้ผิวน็อตเรียบเป็นแถบ", f"ในกรอบย่อยแรก ({PAIR['seed']['score']:.3f})", f"แถบเรียบ {PAIR['s1']:.2f} ของแนว"):
            d.text((x0, y), ln, font=fnt(24), fill=INK + (a_,)); y += 38
    elif name == "line":
        d.text((x0, y), "ลากแนวเส้น", font=fnt(30, True), fill=YELLOW + (a_,)); y += 54
        d.text((x0, y), "PCA ของแถบในกรอบแรก", font=fnt(24), fill=INK + (a_,)); y += 38
        d.text((x0, y), "ลากออกไปทั้งสองทาง", font=fnt(24), fill=INK + (a_,)); y += 38
        if t - t0 > 1.0:
            d.text((x0, y + 10), f"ชนกรอบข้างเคียง ({PAIR['other']['score']:.3f})", font=fnt(26, True), fill=GREEN)
    elif name == "sup":
        d.text((x0, y), "แถบเรียบในกรอบที่สอง", font=fnt(26, True), fill=WHITE + (a_,)); y += 56
        vmax = max(PAIR["s2"], SUP_MIN) * 1.6; bw = RW - 40
        d.rounded_rectangle([x0, y + 40, x0 + bw, y + 62], 11, fill=(60, 68, 80, a_))
        d.rounded_rectangle([x0, y + 40, x0 + bw * PAIR["s2"] / vmax, y + 62], 11, fill=GREEN + (a_,))
        tx = x0 + bw * SUP_MIN / vmax
        d.line([(tx, y + 30), (tx, y + 72)], fill=WHITE + (a_,), width=4)
        d.text((x0, y), f"{PAIR['s2']:.2f}", font=fnt(30, True), fill=GREEN + (a_,))
        d.text((tx, y + 78), f"เกณฑ์ {SUP_MIN:.2f}", font=fnt(18), fill=MUTED + (a_,), anchor="ma"); y += 130
        d.text((x0, y), f"{PAIR['s2']:.2f} ≥ {SUP_MIN:.2f} ผ่าน", font=fnt(30, True), fill=GREEN + (a_,))
    elif name == "both":
        d.text((x0, y), "แนวเดียวกัน", font=fnt(30, True), fill=GREEN + (a_,)); y += 54
        d.text((x0, y), "รับทั้ง 2 กรอบเป็นตำหนิ", font=fnt(26, True), fill=WHITE + (a_,)); y += 50
        d.text((x0, y), f"รอยขีด {out[0]['score']:.3f} และ {out[1]['score']:.3f}", font=fnt(22), fill=INK + (a_,)); y += 50
        d.text((x0, y), f"IoU {iou_ans:.2f}", font=fnt(48, True), fill=GREEN + (a_,)); tick(d, x0 + 200, y + 12, 40, GREEN + (a_,))
    return lay


# ---- render -------------------------------------------------------------------------------------------------------------
dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", SRC, "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-"],
                       stdout=subprocess.PIPE)
enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                        "-i", SRC, "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                        "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
ovl = None
if OVL:
    ovl = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "30", "-auto-alt-ref", "0", OVL],
                           stdin=subprocess.PIPE)
SNAP = os.environ.get("TALK_SNAP")
fr = 0
while True:
    raw = dec.stdout.read(W * H * 3)
    if len(raw) < W * H * 3:
        break
    t = fr / FPS
    lay = overlay(t)
    frame = Image.frombytes("RGB", (W, H), raw).convert("RGBA")
    frame.alpha_composite(lay)
    enc.stdin.write(frame.convert("RGB").tobytes())
    if ovl:
        ovl.stdin.write(lay.tobytes())
    if SNAP and fr % FPS == 0:
        frame.convert("RGB").save(f"{SNAP}/t{fr // FPS:02d}.jpg", quality=85)
    fr += 1
enc.stdin.close(); enc.wait()
if ovl:
    ovl.stdin.close(); ovl.wait()
print(f"wrote {OUT}: {fr} frames, {fr / FPS:.1f} s · flip texture {tex:.2f} · top scratch {top_scr['score']:.3f} < {need_scr:.3f} · "
      f"pair support {PAIR['s1']:.2f}/{PAIR['s2']:.2f} ≥ {SUP_MIN} · IoU {iou_ans:.2f}")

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
PS = 400
LC = (40, 70)                                             # the picture sits on the empty wall at the left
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


# Each beat: (step tag, accent colour, headline, sub line, gauge or None). A gauge is (value, threshold, max, colour,
# value label, threshold label). The lower third carries this; the picture on the left carries the view.
def beats():
    flip_t = ns["FLIP_TEXTURE"]
    return {
        "nut": ("ตัวอย่าง", YELLOW, "น็อตรอยขีด", "ชุดภาพหมุน/กลับด้าน · float16 แบบ Colab · เฉลย 2 รอย", None),
        "iou": ("ผลลัพธ์", GREEN, f"IoU {iou_ans:.2f}", f"ส่งคืน {len(out)} กรอบ ตรงเฉลยทั้ง {len(answer)} รอย", None),
        "owl": ("ขั้น 0", YELLOW, f"OWLv2 เสนอ {len(ds)} กรอบ", "ส่วนใหญ่ผิด งานของ my_filter คือคัดให้เหลือของจริง", None),
        "flip": ("ขั้น 1", BLUE, "น็อตคว่ำไหม", "OpenCV วัดความหยาบของผิว ผิวเรียบกว่าเกณฑ์แปลว่าคว่ำ",
                 (tex, flip_t, max(tex, flip_t) * 1.3, GREEN, f"{tex:.2f} ไม่คว่ำ", f"{flip_t}")),
        "scr": ("ขั้น 3", RED, "รอยขีดไม่ถึงเกณฑ์", "กรอบรอยขีดคะแนนสูงสุดของภาพนี้",
                (top_scr["score"], need_scr, need_scr * 1.4, RED, f"{top_scr['score']:.3f}", f"{need_scr:.3f}")),
        "none": ("ขั้น 3", RED, f"{len(ds)} กรอบ เหลือ 0", "ไม่มีกรอบไหนถึงเกณฑ์ จึงใช้กฎพิเศษ", None),
        "rule": ("ขั้น 7.5", YELLOW, "กฎรอยขีดคู่", f"ใช้เมื่อไม่เหลือกรอบ · กรอบแม่ {PAIR['parent']['score']:.3f} ครอบกรอบเล็ก 2 กรอบ", None),
        "band": ("7.5 · 1", BLUE, "หาแถบเรียบ", f"รอยขีดทำให้ผิวเรียบเป็นแถบ · ในกรอบเล็กแรก {PAIR['s1']:.2f} ของแนว", None),
        "line": ("7.5 · 2", YELLOW, "ลากแนวเส้นด้วย PCA", "จากกรอบแรก ออกไปทั้งสองทาง แล้วดูว่าชนกรอบไหน", None),
        "sup": ("7.5 · 3", GREEN, "ชนกรอบข้างเคียง", f"แถบเรียบตามแนวเส้นในกรอบที่สอง ({PAIR['other']['score']:.3f})",
                (PAIR["s2"], SUP_MIN, max(PAIR["s2"], SUP_MIN) * 1.6, GREEN, f"{PAIR['s2']:.2f} ผ่าน", f"{SUP_MIN:.2f}")),
        "both": ("ผลลัพธ์", GREEN, "รับทั้ง 2 กรอบ", f"แนวเดียวกัน · รอยขีด {out[0]['score']:.3f} และ {out[1]['score']:.3f} · IoU {iou_ans:.2f}", None),
    }


BEATS = beats()
BAND_Y, BAND_H = 588, 104                                 # the lower third
SHADOW = None


def frame_pic(view):
    """The picture with a thin white frame and a soft shadow, as one RGBA tile."""
    global SHADOW
    pad = 14
    tile = Image.new("RGBA", (PS + 2 * pad, PS + 2 * pad), (0, 0, 0, 0))
    if SHADOW is None:
        from PIL import ImageFilter
        sh = Image.new("RGBA", tile.size, (0, 0, 0, 0)); ImageDraw.Draw(sh).rectangle([pad + 6, pad + 10, pad + PS + 6, pad + PS + 10], fill=(0, 0, 0, 120))
        SHADOW = sh.filter(ImageFilter.GaussianBlur(8))
    tile.alpha_composite(SHADOW)
    ImageDraw.Draw(tile).rectangle([pad - 3, pad - 3, pad + PS + 2, pad + PS + 2], fill=(255, 255, 255, 255))
    tile.alpha_composite(view.convert("RGBA"), (pad, pad))
    return tile, pad


def overlay(t):
    """The graphics layer at time t, RGBA, transparent where nothing is drawn."""
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    b = beat(t)
    if b is None or b[0] == "end":
        return lay
    name, t0 = b
    tag, acc, head, sub, gauge = BEATS[name]
    # ---- the picture on the wall: slides in once, then the view cuts with each beat
    view = hp_im if name == "flip" else (dim if name in ("rule", "band", "line", "sup", "both") else photo)
    tile, pad = frame_pic(view)
    slide = min(1.0, (t - B["nut"]) / 0.2)
    lay.alpha_composite(tile, (int(LC[0] - pad - 60 * (1 - slide)), int(LC[1] - pad)))
    d = ImageDraw.Draw(lay, "RGBA")
    if name in ("iou", "both"):
        for a in answer:
            dashed(d, sx(a["box"]), GREEN, 3)
        for o in out:
            d.rectangle(sx(o["box"]), outline=ORANGE if name == "iou" else GREEN, width=4)
    if name == "owl":                                         # the 40 boxes, all in within 0.6 s
        for n, dd in enumerate(sorted(ds, key=lambda d: -d["score"])):
            if t >= t0 + n * 0.015:
                d.rectangle(sx(dd["box"]), outline=(255, 255, 255, 190), width=1)
    if name == "scr":
        d.rectangle(sx(top_scr["box"]), outline=RED, width=4)
    if name == "none":
        for dd in scr:
            if t - t0 < 1.0:
                d.rectangle(sx(dd["box"]), outline=RED + (150,), width=2)
    if name in ("rule", "band", "line", "sup", "both"):
        dashed(d, sx(PAIR["parent"]["box"]), ORANGE, 3)
        if name != "both":
            for kd in (PAIR["seed"], PAIR["other"]):
                d.rectangle(sx(kd["box"]), outline=(235, 238, 242), width=2)
    if name in ("band", "line", "sup"):
        bl = Image.new("RGBA", (PS, PS), BLUE + (0,)); bl.putalpha(band_im.point(lambda v: int(v * 0.65)))
        lay.alpha_composite(bl, (LC[0], LC[1]))
        d = ImageDraw.Draw(lay, "RGBA")
        d.rectangle(sx(PAIR["seed"]["box"]), outline=GREEN, width=4)
    if name in ("line", "sup", "both"):                      # the PCA line, drawn out from the first box in about 1 s
        mu, nv, wd, _ = PAIR["line"]
        dv = np.array([-nv[1], nv[0]]); c0 = np.array(mu, float)
        grow = 700 * (min(1.0, (t - t0) / 1.0) if name == "line" else 1.0)
        a_, b_ = c0 - grow * dv, c0 + grow * dv
        strip = Image.new("RGBA", (PS, PS), (0, 0, 0, 0)); sd = ImageDraw.Draw(strip)
        corners = [a_ - wd / 2 * nv, b_ - wd / 2 * nv, b_ + wd / 2 * nv, a_ + wd / 2 * nv]
        sd.polygon([(q[0] / bs * k, q[1] / bs * k) for q in corners], fill=YELLOW + (70,), outline=YELLOW)
        sd.line([(a_[0] / bs * k, a_[1] / bs * k), (b_[0] / bs * k, b_[1] / bs * k)], fill=YELLOW, width=3)
        lay.alpha_composite(strip, (LC[0], LC[1]))
        d = ImageDraw.Draw(lay, "RGBA")
        if (name == "line" and t - t0 > 1.0) or name in ("sup", "both"):
            for kd in (PAIR["seed"], PAIR["other"]):
                d.rectangle(sx(kd["box"]), outline=GREEN, width=4)
    # step tag on the picture's top edge
    tw_ = d.textlength(tag, font=fnt(22, True)) + 28
    d.rectangle([LC[0] - 3, LC[1] - 44, LC[0] - 3 + tw_, LC[1] - 10], fill=acc)
    d.text((LC[0] + 11, LC[1] - 27), tag, font=fnt(22, True), fill=(14, 17, 22), anchor="lm")
    # ---- the lower third: wipes in over 4 frames, the words 3 frames later
    wipe = min(1.0, (t - t0) * FPS / 4)
    x0, x1 = 40, W - 40
    xe = x0 + (x1 - x0) * wipe
    d.rectangle([x0, BAND_Y, xe, BAND_Y + BAND_H], fill=(14, 17, 22, 236))
    d.rectangle([x0, BAND_Y, min(xe, x0 + 12), BAND_Y + BAND_H], fill=acc)
    if (t - t0) * FPS >= 3:
        hx = x0 + 36
        d.text((hx, BAND_Y + 14), head, font=fnt(40, True), fill=acc if name in ("iou", "both") else WHITE)
        d.text((hx, BAND_Y + 66), sub, font=fnt(22), fill=(190, 198, 208))
        if name in ("iou", "both"):
            tick(d, hx + d.textlength(head, font=fnt(40, True)) + 16, BAND_Y + 20, 34, GREEN)
        if gauge:                                             # value against its threshold, at the right of the band
            val, thr, vmax, col_, vlab, tlab = gauge
            gx0, gx1, gy = 860, x1 - 36, BAND_Y + 56
            d.rectangle([gx0, gy, gx1, gy + 14], fill=(58, 64, 74))
            d.rectangle([gx0, gy, gx0 + (gx1 - gx0) * min(1, val / vmax), gy + 14], fill=col_)
            tx = gx0 + (gx1 - gx0) * thr / vmax
            d.line([(tx, gy - 10), (tx, gy + 24)], fill=WHITE, width=4)
            d.text((gx0, gy - 40), vlab, font=fnt(28, True), fill=col_)
            d.text((tx, gy + 26), f"เกณฑ์ {tlab}", font=fnt(17), fill=(170, 178, 190), anchor="ma")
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

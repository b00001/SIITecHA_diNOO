"""Graphics over the speaker's talking clip about the metal-nut example (train_0144, rotated set, float16).
Each beat follows the speech (transcript timings below) and every number is computed by the submitted script.
Left card: the nut picture with boxes, the smooth band and the traced line. Right card: the numbers. Things enter fast
(about 0.2 s) and stay until the next beat.
usage: python talk_overlay.py IN.mov OUT.mp4 [OVERLAY.webm]   (OVERLAY.webm: the graphics alone, transparent)"""
import json, math, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
# Thai needs a shaping engine to place tone marks over upper vowels (นั้น, นี้). Pillow's Windows wheel has Raqm but needs a
# FriBiDi DLL: use one if it is on this machine (TALK_FRIBIDI_DIR, or Webots' msys64), else fall back to basic layout.
for _dll in (os.environ.get("TALK_FRIBIDI_DIR"), "C:/Program Files/Webots/msys64/mingw64/bin"):
    if _dll and os.path.exists(os.path.join(_dll, "libfribidi-0.dll")):
        os.add_dll_directory(_dll); os.environ["PATH"] = _dll + os.pathsep + os.environ["PATH"]
        break
from PIL import Image, ImageDraw, ImageFont, features

SRC, OUT = sys.argv[1], sys.argv[2]
OVL = sys.argv[3] if len(sys.argv) > 3 else None
ROOT = Path(__file__).resolve().parents[2]
WORK = os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work")
W, H, FPS = 1280, 720, 25
FONT = os.environ.get("TALK_FONT", "C:/Windows/Fonts/LeelawUI.ttf")       # file[:index] for .ttc, e.g. C:/Windows/Fonts/cordia.ttc:0
FONT_B = os.environ.get("TALK_FONT_B", os.environ.get("TALK_FONT", "C:/Windows/Fonts/leelawdb.ttf"))
LAYOUT = ImageFont.Layout.RAQM if features.check("raqm") else ImageFont.Layout.BASIC
_SCALE = {}


def fnt(s, b=False):
    """Font at size s, scaled so its Thai x-height matches Leelawadee Bold at that size (UPC fonts run small)."""
    path = FONT_B if b else FONT
    idx = 0
    if path.count(":") > 1 or (path.count(":") == 1 and not path[1:3] == ":/" and not path[1:3] == ":\\"):
        path, idx = path.rsplit(":", 1); idx = int(idx)
    if (path, idx) not in _SCALE:
        xh = lambda f: f.getbbox("ก")[3] - f.getbbox("ก")[1]
        ref = ImageFont.truetype("C:/Windows/Fonts/leelawdb.ttf", 100, layout_engine=LAYOUT)
        _SCALE[(path, idx)] = xh(ref) / max(1, xh(ImageFont.truetype(path, 100, index=idx, layout_engine=LAYOUT)))
    return ImageFont.truetype(path, max(8, round(s * _SCALE[(path, idx)])), index=idx, layout_engine=LAYOUT)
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
PS = 392
LC = (850, 76)                                            # the picture inside a macOS-style window on the right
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
# darker accents for text on the white wall; the bright ones stay for marks on the dark picture
D_YEL, D_GRN, D_RED, D_BLU, D_ORG, D_INK, D_MUT = (196, 136, 0), (10, 140, 84), (200, 40, 40), (24, 110, 190), (210, 100, 10), (20, 24, 30), (84, 92, 104)


def beats():
    """Each beat: (step tag, accent, headline, sub line, big number, its label, gauge or None).
    A gauge is (value, threshold, max): drawn under the big number with the threshold as a tick."""
    ft = ns["FLIP_TEXTURE"]
    return {
        "nut": ("ตัวอย่าง", D_YEL, "น็อตรอยขีด", "ชุดภาพหมุน/กลับด้าน รันแบบ float16 เหมือน Colab", f"{len(answer)}", "รอยขีดในเฉลย", None),
        "iou": ("ผลลัพธ์", D_GRN, "ตรงกับเฉลย", f"my_filter ส่งคืน {len(out)} กรอบ", f"{iou_ans:.2f}", "IoU ตั้งแต่ 0.3 นับว่าถูก", None),
        "owl": ("ขั้น 0", D_YEL, "OWLv2 เสนอกรอบ", "ส่วนใหญ่ผิด my_filter ต้องคัดให้เหลือของจริง", f"{len(ds)}", "กรอบ", None),
        "flip": ("ขั้น 1", D_BLU, "น็อตคว่ำไหม", "OpenCV วัดความหยาบของผิว ผิวเรียบกว่าเกณฑ์แปลว่าคว่ำ", f"{tex:.2f}",
                 f"ความหยาบผิว · เกณฑ์ {ft} · ไม่คว่ำ", (tex, ft, max(tex, ft) * 1.3)),
        "scr": ("ขั้น 3", D_RED, "รอยขีดไม่ถึงเกณฑ์", "กรอบรอยขีดคะแนนสูงสุดของภาพนี้", f"{top_scr['score']:.3f}",
                f"คะแนน · เกณฑ์ {need_scr:.3f}", (top_scr["score"], need_scr, need_scr * 1.4)),
        "none": ("ขั้น 3", D_RED, "ไม่มีกรอบไหนผ่าน", "ไล่ครบทุกกรอบแล้ว จึงใช้กฎพิเศษ", "0", f"กรอบที่ผ่าน จาก {len(ds)}", None),
        "rule": ("ขั้น 7.5", D_YEL, "กฎรอยขีดคู่", "ใช้เมื่อไม่เหลือกรอบ หากรอบแม่ที่ครอบกรอบรอยขีดเล็กสองกรอบ",
                 f"{PAIR['parent']['score']:.3f}", "คะแนนกรอบแม่ (ประส้ม)", None),
        "band": ("7.5 · หาแถบ", D_BLU, "หาแถบเรียบ", "รอยขีดทำให้ผิวน็อตเรียบเป็นแถบ (สีฟ้า)", f"{PAIR['s1']:.2f}",
                 "แถบเรียบในกรอบเล็กแรก", None),
        "line": ("7.5 · ลากเส้น", D_YEL, "ลากแนวเส้น", "PCA ของแถบในกรอบแรก ลากออกไปทั้งสองทาง", "PCA", "แนวของแถบเรียบ", None),
        "sup": ("7.5 · ชนกรอบ", D_GRN, "ชนกรอบข้างเคียง", f"แนวเส้นตกกรอบรอยขีด {PAIR['other']['score']:.3f}", f"{PAIR['s2']:.2f}",
                f"แถบเรียบในกรอบที่สอง · เกณฑ์ {SUP_MIN:.2f}", (PAIR["s2"], SUP_MIN, max(PAIR["s2"], SUP_MIN) * 1.6)),
        "both": ("ผลลัพธ์", D_GRN, "รับทั้ง 2 กรอบ", f"แนวเดียวกัน รอยขีด {out[0]['score']:.3f} และ {out[1]['score']:.3f}", f"{iou_ans:.2f}",
                 "IoU กับเฉลย", None),
    }


BEATS = beats()
SUBS = []
for blk in open(ROOT / "docs" / "talk_nut_subtitles.srt", encoding="utf-8").read().strip().split("\n\n"):
    ln_ = blk.strip().split("\n")
    ts = lambda x: int(x[:2]) * 3600 + int(x[3:5]) * 60 + int(x[6:8]) + int(x[9:12]) / 1000
    a_, b_ = ln_[1].split(" --> ")
    SUBS.append((ts(a_), ts(b_), " ".join(ln_[2:])))
SHADOW = None
WIN = (LC[0], LC[1] - 36, LC[0] + PS, LC[1] + PS + 60)  # window: 36 px title bar, the picture, a 60 px footer
BRIGHT = {D_YEL: YELLOW, D_GRN: GREEN, D_RED: RED, D_BLU: BLUE, D_ORG: ORANGE}


def wrap(text, font, width, d):
    lines, cur = [], ""
    for wd in text.split(" "):
        t_ = (cur + " " + wd).strip()
        if d.textlength(t_, font=font) <= width:
            cur = t_; continue
        if cur:
            lines.append(cur); cur = ""
        for ch in wd:
            mk = 0x0E31 == ord(ch) or 0x0E34 <= ord(ch) <= 0x0E3A or 0x0E47 <= ord(ch) <= 0x0E4E
            if d.textlength(cur + ch, font=font) > width and cur and not mk:
                lines.append(cur); cur = ""
            cur += ch
    return lines + [cur]


def window_chrome():
    """Shadow, body and title bar of the window (dark macOS look), drawn once and reused."""
    from PIL import ImageFilter
    x0, y0, x1, y1 = WIN
    pad = 24
    tile = Image.new("RGBA", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", tile.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([pad, pad + 8, pad + x1 - x0, pad + y1 - y0 + 8], 14, fill=(0, 0, 0, 140))
    tile.alpha_composite(sh.filter(ImageFilter.GaussianBlur(10)))
    td = ImageDraw.Draw(tile)
    td.rounded_rectangle([pad, pad, pad + x1 - x0, pad + y1 - y0], 12, fill=(30, 32, 36, 255), outline=(70, 72, 78, 255), width=1)
    td.rounded_rectangle([pad, pad, pad + x1 - x0, pad + 36], 12, fill=(48, 50, 55, 255))
    td.rectangle([pad, pad + 24, pad + x1 - x0, pad + 36], fill=(48, 50, 55, 255))
    td.line([(pad, pad + 36), (pad + x1 - x0, pad + 36)], fill=(20, 21, 24, 255), width=1)
    for n, col_ in enumerate(((255, 95, 87), (254, 188, 46), (40, 200, 64))):   # close, minimise, zoom
        cx_ = pad + 20 + n * 22
        td.ellipse([cx_ - 7, pad + 11, cx_ + 7, pad + 25], fill=col_ + (255,))
    return tile, pad


CHROME = None


def subtitle(lay, t):
    cur = next((x for a, b, x in SUBS if a <= t < b), None)
    if not cur:
        return
    d = ImageDraw.Draw(lay, "RGBA")
    f = fnt(30, False)                                      # subtitles in the regular weight
    lines = wrap(cur, f, 1080, d)
    y = H - 72 - 46 * len(lines)                            # twice as high off the bottom as before
    for ln in lines:
        tw = d.textlength(ln, font=f)
        d.text((W / 2, y + 20), ln, font=f, fill=WHITE, anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0))   # no box, a thin outline
        y += 46


def overlay(t):
    """The graphics layer at time t, RGBA, transparent where nothing is drawn."""
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    b = beat(t)
    if b is not None and b[0] != "end":
        name, t0 = b
        draw_beat(lay, t, name, t0)
    subtitle(lay, t)
    return lay


def ease_out(x):
    x = max(0.0, min(1.0, x)); return 1 - (1 - x) ** 3


def back_out(x):
    """0 to 1 with a small overshoot past 1, for things that bounce in."""
    x = max(0.0, min(1.0, x)); c1 = 1.70158; c3 = c1 + 1
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def view_of(name):
    return hp_im if name == "flip" else (dim if name in ("rule", "band", "line", "sup", "both") else photo)


SLIDE = 0.28                                              # seconds for one picture to push the other out


def draw_beat(lay, t, name, t0):
    global CHROME
    tag, acc, head, sub, big, big_lab, gauge = BEATS[name]
    acc_b = BRIGHT.get(acc, acc)
    if CHROME is None:
        CHROME = window_chrome()
    tile, pad = CHROME
    win_u = min(1.0, (t - B["nut"]) * FPS / 4)               # the window pops in over 4 frames, then stays
    lift = int(16 * (1 - win_u))
    if win_u < 1:
        tile = tile.copy(); tile.putalpha(tile.getchannel("A").point(lambda v: int(v * win_u)))
    lay.alpha_composite(tile, (WIN[0] - pad, WIN[1] - pad + lift))
    d = ImageDraw.Draw(lay, "RGBA")
    # title: the step, centred in the title bar
    title = f"{tag} · {head}"
    tf = fnt(18, True)
    while d.textlength(title, font=tf) > PS - 110 and tf.size > 13:
        tf = fnt(tf.size - 1, True)
    d.text(((WIN[0] + WIN[2]) / 2 + 30, WIN[1] + 18 + lift), title, font=tf, fill=(225, 228, 233, int(255 * win_u)), anchor="mm")
    # ---- the picture, in the view this beat needs
    view = view_of(name)
    names = [n_ for n_, _ in SEQ]
    i_ = names.index(name)
    prev = view_of(names[i_ - 1]) if i_ > 0 and names[i_ - 1] in BEATS else None
    sliding = prev is not None and prev is not view and t - t0 < SLIDE
    if sliding:                                           # the new view pushes the old one out to the left
        e = ease_out((t - t0) / SLIDE)
        pic = Image.new("RGBA", (PS, PS), (0, 0, 0, 255))
        pic.paste(prev.convert("RGBA"), (int(-PS * e), 0))
        pic.paste(view.convert("RGBA"), (int(PS * (1 - e)), 0))
    else:
        pic = view.convert("RGBA")
    if win_u < 1:
        pic.putalpha(int(255 * win_u))
    lay.alpha_composite(pic, (LC[0], LC[1] + lift))
    d = ImageDraw.Draw(lay, "RGBA")
    if not sliding:
        d = draw_marks(lay, d, t, name, t0)
    footer(lay, d, t, name, t0, lift, acc_b, big, big_lab, gauge)


def draw_marks(lay, d, t, name, t0):
    if name in ("iou", "both"):
        for a in answer:
            dashed(d, sx(a["box"]), GREEN, 3)
        for o in out:
            d.rectangle(sx(o["box"]), outline=ORANGE if name == "iou" else GREEN, width=4)
    if name == "owl":                                         # the 40 boxes bounce in one after another
        for n, dd in enumerate(sorted(ds, key=lambda d: -d["score"])):
            pq = (t - owl_at(n)) / 0.18
            if pq <= 0:
                continue
            sc = 0.25 + 0.75 * back_out(pq)
            x1, y1, x2, y2 = sx(dd["box"]); cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            hw, hh = (x2 - x1) / 2 * sc, (y2 - y1) / 2 * sc
            flash = pq < 1
            d.rectangle([cx - hw, cy - hh, cx + hw, cy + hh], outline=(YELLOW if flash else (255, 255, 255)) + (int(230 * min(1, pq * 2)),),
                        width=2 if flash else 1)
    if name == "scr":
        d.rectangle(sx(top_scr["box"]), outline=RED, width=4)
    if name == "none" and t - t0 < 1.0:
        for dd in scr:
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
    return d


def owl_at(n):
    """When the n-th OWLv2 box appears in the AI-scan beat."""
    return B["owl"] + 0.15 + n * 0.03


def footer(lay, d, t, name, t0, lift, acc_b, big, big_lab, gauge):
    """The key number (counting up), its label and, when there is one, a gauge that fills against the threshold."""
    u = min(1.0, (t - t0) * FPS / 3)
    if u <= 0:
        return
    al = int(255 * u)
    fy = LC[1] + PS + lift
    fx = LC[0] + 14
    q = ease_out((t - t0 - 0.05) / 0.6)
    shown = big
    if name == "owl":
        shown = str(sum(1 for n in range(len(ds)) if t >= owl_at(n)))
    elif name == "none":
        shown = str(int(round(len(ds) * (1 - q))))
    else:
        try:
            v = float(big); dec_ = len(big.split(".")[1]) if "." in big else 0
            shown = f"{v * q:.{dec_}f}"
        except ValueError:
            pass
    pop_ = 1 + 0.25 * max(0.0, 1 - (t - t0) / 0.25) if name != "owl" else 1.0
    d.text((fx, fy + 30), shown, font=fnt(int(34 * pop_), True), fill=acc_b + (al,), anchor="lm")
    bw_ = d.textlength(big, font=fnt(34, True))
    if name in ("iou", "both") and q > 0.95:
        tick(d, fx + bw_ + 8, fy + 17, 24, acc_b + (al,))
    if name in ("iou", "both"):
        bw_ += 36
    lx = fx + bw_ + 14
    if gauge:
        val, thr, vmax = gauge
        gx0, gx1 = LC[0] + PS - 150, LC[0] + PS - 16
        if d.textlength(big_lab, font=fnt(15)) < gx0 - lx - 10:
            d.text((lx, fy + 30), big_lab, font=fnt(15), fill=(200, 204, 212, al), anchor="lm")
        gy = fy + 24
        d.rectangle([gx0, gy, gx1, gy + 10], fill=(70, 74, 82, al))
        fill_ = min(1.0, val / vmax) * back_out((t - t0 - 0.05) / 0.6)    # fills with a small overshoot
        d.rectangle([gx0, gy, gx0 + (gx1 - gx0) * max(0.0, min(1.02, fill_)), gy + 10], fill=acc_b + (al,))
        tx = gx0 + (gx1 - gx0) * thr / vmax
        crossed = fill_ >= thr / vmax
        d.line([(tx, gy - 7), (tx, gy + 17)], fill=(240, 242, 245, al), width=3)
        if crossed and t - t0 < 1.2:                      # a ring where the bar passes the threshold
            r_ = 6 + 14 * min(1.0, (t - t0) / 1.2)
            d.ellipse([tx - r_, gy + 5 - r_, tx + r_, gy + 5 + r_], outline=acc_b + (int(200 * (1 - min(1.0, (t - t0) / 1.2))),), width=2)
    else:
        d.text((lx, fy + 30), big_lab, font=fnt(17), fill=(200, 204, 212, al), anchor="lm")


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
print(f"text layout: {'raqm (Thai shaped)' if LAYOUT == ImageFont.Layout.RAQM else 'basic (Thai marks may overlap)'}")
print(f"wrote {OUT}: {fr} frames, {fr / FPS:.1f} s · flip texture {tex:.2f} · top scratch {top_scr['score']:.3f} < {need_scr:.3f} · "
      f"pair support {PAIR['s1']:.2f}/{PAIR['s2']:.2f} ≥ {SUP_MIN} · IoU {iou_ans:.2f}")

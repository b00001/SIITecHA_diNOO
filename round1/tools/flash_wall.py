"""Opening clip: the flipping picture pulls back into the centre of a 3x3 wall while eight more flipping panels (each its
own group: bottles, hazelnuts, nuts, pictures with an error, ...) fly in and lock around it, then all speed up and freeze
on the DINO-VIII v3 title. Pictures carry their boxes (answer dashed green, kept box orange when right, red when wrong).
usage: python flash_wall.py EXACT_OUTPUTS.json OUT.mp4"""
import importlib.util, json, math, os, random, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw

EXACT, OUT = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("fb", Path(__file__).with_name("flashback_video.py"))
src = Path(spec.origin).read_text(encoding="utf-8")
ns = {"__name__": "fb_lib"}
exec(compile(src.split("\nthumbs, minis, ok_flags, cats = [], [], [], []")[0].replace("EXACT, OUT = sys.argv[1], sys.argv[2]",
     f"EXACT, OUT = {EXACT!r}, {OUT!r}"), "flashback_video", "exec"), ns)       # reuse its loading and box drawing
pics, labels, boxed, f = ns["pics"], ns["labels"], ns["boxed"], ns["f"]


def ease(t):
    t = max(0.0, min(1.0, t)); return 0.5 - 0.5 * math.cos(math.pi * t)


def paste(canvas, im, cx, cy, scale, alpha, rot=0.0):
    w, h = max(1, int(im.width * scale)), max(1, int(im.height * scale))
    tile = im.resize((w, h), Image.BILINEAR)
    if rot:
        tile = tile.rotate(rot, expand=True, resample=Image.BILINEAR)
    if alpha < 1:
        tile.putalpha(tile.getchannel("A").point(lambda v: int(v * alpha)))
    canvas.alpha_composite(tile, (int(cx - tile.width / 2), int(cy - tile.height / 2)))
W, H, FPS, BG = 1920, 1080, 30, (8, 10, 14)
rnd = random.Random(11)

info = []
for name, file, kept in pics:
    r = labels[name][file]
    info.append({"set": name, "cat": r["category"]})
GROUPS = [("ทุกภาพ", lambda i: True), ("ขวด", lambda i: info[i]["cat"] == "bottle"), ("เฮเซลนัท", lambda i: info[i]["cat"] == "hazelnut"),
          ("น็อต", lambda i: info[i]["cat"] == "metal_nut"), ("ชุดฝึก", lambda i: info[i]["set"] == "train"),
          ("ชุดหมุน/กลับด้าน", lambda i: info[i]["set"] == "rot"), ("ชุดทดสอบเพิ่ม", lambda i: info[i]["set"] == "var"),
          ("ภาพปกติ", lambda i: not labels[pics[i][0]][pics[i][1]]["boxes"]), ("ภาพที่มีตำหนิ", lambda i: bool(labels[pics[i][0]][pics[i][1]]["boxes"]))]
CENTER = 4                                            # slot of the panel that starts full screen
order = [GROUPS[0]] + GROUPS[1:]
slots = [1, 2, 3, 5, 6, 7, 8, 0]                       # where the eight incoming groups land
CW, CH = W / 3, H / 3
IMG_H = CH - 22
cell = lambda s: (CW * (s % 3) + CW / 2, CH * (s // 3) + CH / 2)
seqs = []
for gi, (gname, pred) in enumerate(order):
    idx = [i for i in range(len(pics)) if pred(i)]; rnd.shuffle(idx); seqs.append((gname, idx))

thumb_cache = {}
def thumb(i, side):
    key = (i, side)
    if key not in thumb_cache:
        if len(thumb_cache) > 400:
            thumb_cache.clear()
        thumb_cache[key] = boxed(*pics[i], side, text=False)[0]
    return thumb_cache[key]


def flip_index(fr, start, speed0, speed1, t_full):
    """Picture shown by a panel at frame fr: one picture every `dur` frames, dur easing from speed0 to speed1."""
    t, k = start, 0
    while True:
        dur = max(1, round(speed0 + (speed1 - speed0) * min(1, (t - start) / t_full)))
        if t + dur > fr:
            return k
        t += dur; k += 1


TOTAL, FREEZE, TITLE = 330, 250, 268
proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
for fr in range(TOTAL):
    c = Image.new("RGBA", (W, H), BG + (255,))
    ff = min(fr, FREEZE)                              # pictures stop changing at the freeze
    wall = 1 - 0.06 * ease((fr - 200) / 50)            # the whole wall pulls back a little before the freeze
    # incoming panels
    for n, slot in enumerate(slots):
        gname, idx = seqs[n + 1]
        t0 = 55 + n * 14
        u = ease((fr - t0) / 34)
        if u <= 0:
            continue
        tx, ty = cell(slot)
        ang = math.atan2(ty - H / 2, tx - W / 2) if slot != CENTER else 0
        sx, sy = W / 2 + math.cos(ang) * 1500, H / 2 + math.sin(ang) * 1100
        x, y = sx + (tx - sx) * u, sy + (ty - sy) * u
        x, y = W / 2 + (x - W / 2) * wall, H / 2 + (y - H / 2) * wall
        k = idx[flip_index(ff, t0, 5, 1, 150) % len(idx)]
        im = thumb(k, 340)
        paste(c, im, x, y, IMG_H / im.height * wall * (0.6 + 0.4 * u), u, (1 - u) * (12 if n % 2 else -12))
    # the first panel: full screen, then pulls back into the centre slot
    gname, idx = seqs[0]
    k = idx[flip_index(ff, 0, 6, 1, 200) % len(idx)]
    back = ease((fr - 30) / 45)
    side = 1000 if back < 0.5 else 340
    im = thumb(k, side)
    full = (H - 40) / im.height; small = IMG_H / im.height
    tx, ty = cell(CENTER)
    paste(c, im, W / 2 + (tx - W / 2) * back, H / 2 + (ty - H / 2) * back, (full + (small - full) * back) * (1 - (1 - wall) * back), 1)
    if 150 <= fr < FREEZE and (fr // 2) % 9 == 0:     # flashes while everything flips fastest
        c.alpha_composite(Image.new("RGBA", (W, H), (255, 255, 255, 45)))
    if fr >= FREEZE:                                  # freeze, dim, title
        a = ease((fr - FREEZE) / 25)
        c.alpha_composite(Image.new("RGBA", (W, H), BG + (int(200 * a),)))
        if fr >= TITLE:
            b = int(255 * ease((fr - TITLE) / 22)); d = ImageDraw.Draw(c)
            d.text((W / 2, H / 2 - 50), "DINO-VIII v3", font=f(120, True), fill=(255, 255, 255, b), anchor="mm")
            d.text((W / 2, H / 2 + 60), "ชุดฝึก 0.9479 · ชุดหมุน 0.9436 · fp16 0.9460 / 0.9415 · CV 0.9046", font=f(40), fill=(220, 226, 232, b), anchor="mm")
            d.text((W / 2, H / 2 + 125), "ทุกกรอบจาก OWLv2", font=f(34, True), fill=(255, 159, 67, b), anchor="mm")
    proc.stdin.write(c.convert("RGB").tobytes())
proc.stdin.close(); proc.wait()
print(f"wrote {OUT}: {TOTAL} frames, {TOTAL / FPS:.1f} s")

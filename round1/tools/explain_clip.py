"""One-minute explainer of my_filter on one picture, rendered from the real script (every number is computed, none typed).
usage: python explain_clip.py SCRIPT_FOLDER SET FILE OUT.mp4|OUT.webm [WIDTH HEIGHT]   (.webm or .mov = transparent background, writes both)
Default size 1242x1000 (the grey box on the team's slide). Scenes: the picture -> OWLv2's candidates -> step 2 evidence
maps (shell, rough top, anomaly, round dark spots) -> step 3 each box checked against its threshold and plausibility
-> steps 4, 7, 8 -> the returned box against the answer."""
import json, math, os, subprocess, sys
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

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
TH = {"crack": "รอยแตก", "cut": "รอยตัด", "hole": "รูเจาะ", "print": "ตัวพิมพ์",
      "broken_small": "ปากบิ่นเล็ก", "broken_large": "ปากแตกใหญ่", "contamination": "ปนเปื้อน",
      "bent": "ขางอ", "color": "สีเปื้อน", "flip": "คว่ำ", "scratch": "รอยขีด"}
PART_TH = {"bottle": "ขวด", "hazelnut": "เฮเซลนัท", "metal_nut": "น็อต"}
nm = lambda c: TH.get(short(c), short(c))


def implausible_reason(d):
    """Which part of _rule_plausible turns box d down, in the same order (wording for the clip)."""
    c = d["label"]
    x1, y1, x2, y2 = d["box"]; area = (x2 - x1) * (y2 - y1) / (w * h)
    lo, hi = ns["SIZE_RANGE"].get(c, (ns["MIN_SIZE"], ns["MAX_SIZE"]))
    if not lo <= area <= hi:
        return f"กรอบเล็ก/ใหญ่เกินสำหรับ{nm(c)} ({area * 100:.1f}% ไม่อยู่ใน {lo * 100:.1f}–{hi * 100:.0f}%)"
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    r = float(np.hypot(cx / w - 0.5, cy / h - 0.5)); r_lo, r_hi = ns["RADIUS"].get(c, (0, 1))
    if not r_lo <= r <= r_hi:
        return f"ระยะจากกลางภาพ {r:.2f} ไม่อยู่ในช่วงที่{nm(c)}เกิดได้ ({r_lo:.2f}–{r_hi:.2f})"
    if ev["shell"] is not None and ev["shell"][min(h - 1, int(cy)), min(w - 1, int(cx))] == 0:
        return "จุดกลางกรอบอยู่บนพื้นหลัง ไม่ใช่บนเปลือก"
    if ev["cap"] is not None and c in ns["CAP_CLASSES"] and ns["box_mean"](ev["cap"], d["box"], w, h) > ns["CAP_MAX"]:
        return "กรอบอยู่บนขั้วผิวหยาบเป็นส่วนใหญ่"
    if c in ns["ANOM_MIN"] and ev["anomaly"] is not None and ns["box_anomaly"](ev["anomaly"], d["box"], w, h) < ns["ANOM_MIN"][c]:
        return "ตรงนั้นไม่ผิดปกติเลย"
    if c == "hazelnut_crack":
        return "ไม่มีเนื้อในสีมืดหรือรอยแยกมืดในกรอบ"
    if c == "hazelnut_hole":
        return "ไม่มีจุดมืดทรงกลมในกรอบ"
    if c == "bottle_broken_large":
        return f"วงแก้วสีส้มขาดแค่ {ev['amber'][0]:.0f}° (< {ns['BL_AMBER_MIN_DEG']:.1f}°): คอขวดไม่ได้แตก"
    if c == "bottle_contamination":
        return "ช่องในขวดเรียบและสมมาตร: เป็นเงาสะท้อนก้นขวด ไม่ใช่สิ่งปนเปื้อน"
    return "ตำแหน่งหรือพื้นผิวใต้กรอบไม่ใช่จุดเสีย"


def why(d):
    """The first check a box fails, in my_filter's order, as (ok, reason)."""
    c = d["label"]
    if c in ns["OPENCV_CLASSES"]:
        return False, "แบบนี้ให้ OpenCV หา (ขั้น 4)"
    need = ns["_rule_need"](d, ev, w, h)
    if d["score"] < need:
        return False, f"คะแนน {d['score']:.3f} < เกณฑ์ {need:.3f}"
    if not ns["_rule_plausible"](d, ev, w, h):
        return False, implausible_reason(d)
    bits = [f"คะแนน {d['score']:.3f} ≥ เกณฑ์ {need:.3f}"]
    if part == "hazelnut":
        bits += ["อยู่บนเปลือก", "ไม่อยู่บนขั้วผิวหยาบ"]
    else:
        bits.append(f"ขนาดและระยะจากกลางภาพเข้ากับ{nm(c)}")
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


def heat(m):
    m = cv2.resize(m.astype(np.float32), (w, h))
    m = np.clip(m / (np.percentile(m, 99.5) + 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(m, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


amber_ring = None
if part == "hazelnut":
    spots = ns["cached"](ns["hole_spots"], img, ns["HOLE_SPOT_DELTA"])
    spot_img = (img * 0.45).astype(np.uint8).copy()
    for sp in spots:
        cv2.circle(spot_img, (int(sp[0]), int(sp[1])), int(max(6, sp[2])), (255, 90, 90), max(3, w // 200))
    MAPS = [("เปลือก (shell_mask)", colour(ev["shell"], GREEN)),
            ("ขั้วผิวหยาบ (cap_mask): กรอบบนนี้ไม่นับ", colour(ev["cap"], BLUE) if ev["cap"] is not None else img),
            ("ความผิดปกติ (ต่างจากผิวรอบๆ)", heat(ev["anomaly"])),
            (f"จุดมืดทรงกลม {len(spots)} จุด (หลักฐานรูเจาะ)", spot_img)]
elif part == "bottle":
    s_, c_, R_, pol = ns["cached"](ns["_bottle_polar_lab"], img, 384)
    pol_ = np.clip(pol, 0, 255).astype(np.uint8); pol_[pol_.sum(-1) == 0] = (255, 128, 128)   # outside the picture: white
    unwrap = cv2.cvtColor(pol_, cv2.COLOR_LAB2RGB).transpose(1, 0, 2)   # radius down, angle across
    unwrap = cv2.resize(unwrap, (w, h), interpolation=cv2.INTER_LINEAR)
    for y_ in range(0, h, max(1, h // 8)):
        cv2.line(unwrap, (0, y_), (w, y_), (255, 255, 255), 1)
    dev = ns["cached"](ns["_bottle_polar"], img, 384)[3].T                  # deviation from each ring's median, unwrapped
    anom = ev["anomaly"] if ev["anomaly"] is not None else ns["cached"](ns["bottle_anomaly"], img, 384)
    ring_img = (img * 0.45).astype(np.uint8).copy()
    if ev["amber"] is not None:
        gap_deg, gap_mask, s_a, c_a = ev["amber"]
        cx_, cy_ = c_a[0] / s_a, c_a[1] / s_a
        r_in, r_out = [b * 384 / s_a for b in ns["AMBER_R_BAND"]]
        rm, th_ = int((r_in + r_out) / 2), max(4, int(r_out - r_in))
        over = ring_img.copy()
        cv2.circle(over, (int(cx_), int(cy_)), rm, (240, 160, 40), th_)
        for b_ in np.flatnonzero(gap_mask):                                # angle bins where the amber glass is missing
            a_ = math.radians(b_ * 0.5)
            cv2.circle(over, (int(cx_ + rm * math.cos(a_)), int(cy_ + rm * math.sin(a_))), th_ // 2 + 4, (230, 50, 50), -1)
        ring_img = cv2.addWeighted(ring_img, 0.35, over, 0.65, 0)
        amber_ring = (cx_, cy_, rm, gap_deg)
    gap_txt = f"ขาด {ev['amber'][0]:.0f}°" if ev["amber"] is not None else "ไม่ได้ใช้"
    MAPS = [("คลี่ขวดเป็นพิกัดเชิงขั้ว: แนวนอน = มุม 0–360°, แนวตั้ง = รัศมี", unwrap),
            ("ทุกวงควรเหมือนกันทุกมุม: ความต่างจากค่ากลางของวง (ภาพคลี่)", heat(cv2.resize(dev, (w, h)))),
            ("ม้วนกลับเป็นภาพ: ความผิดปกติ (สว่าง = ต่างจากวงเดียวกัน)", heat(anom)),
            (f"วงแก้วสีส้มรอบปาก ({gap_txt}; แดง = ช่วงที่ขาด)", ring_img)]
else:
    MAPS = [("ความผิดปกติ (ต่างจากผิวรอบๆ)", heat(ev["anomaly"]))] if ev["anomaly"] is not None else [("ภาพต้นฉบับ", img)]

PIC = H - 200                                           # picture side on screen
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
    """Split text into lines that fit width: at spaces first, then inside long Thai runs that have no spaces."""
    lines, cur = [], ""
    for wd in text.split(" "):
        t = (cur + " " + wd).strip()
        if d.textlength(t, font=font) <= width:
            cur = t; continue
        if cur:
            lines.append(cur); cur = ""
        for ch in wd:
            mark_ = 0x0E31 == ord(ch) or 0x0E34 <= ord(ch) <= 0x0E3A or 0x0E47 <= ord(ch) <= 0x0E4E   # Thai vowel/tone mark
            if d.textlength(cur + ch, font=font) > width and cur and not mark_:
                lines.append(cur); cur = ""
            cur += ch
    return lines + [cur]


def ease(t):
    t = max(0.0, min(1.0, t)); return 0.5 - 0.5 * math.cos(math.pi * t)


SCENES = [("intro", 4), ("cands", 6), ("evidence", 10), ("check", 18), ("later", 14), ("result", 8)]
starts, t = {}, 0
for name, sec in SCENES:
    starts[name] = (t, t + sec * FPS); t += sec * FPS
TOTAL = t
def step3(detections):
    """by_class after step 3, exactly as my_filter builds it."""
    by = {}
    for d in sorted(detections, key=lambda d: -d["score"]):
        c = d["label"]
        if c in ns["OPENCV_CLASSES"] or d["score"] < ns["_rule_need"](d, ev, w, h) or not ns["_rule_plausible"](d, ev, w, h):
            continue
        kept = by.setdefault(c, [])
        if len(kept) < ns["TOP_K"].get(c, 1) and not any(ns["iou"](d["box"], k["box"]) > ns["DUP_IOU"] for k in kept):
            kept.append(d)
    return by


flat = lambda by: [d for v in by.values() for d in v]
after3 = step3(ds)
after7 = {k: list(v) for k, v in after3.items()}
if part == "hazelnut":
    ns["_rule_hole_suppresses_crack"](after7, ds, ev)
after71 = {k: list(v) for k, v in after7.items()}
if part == "hazelnut":
    ns["_rule_hole_hairline_rescue"](after71, ds, ev, w, h)
removed7 = [d for d in flat(after3) if d not in flat(after7)]
added71 = [d for d in flat(after71) if d not in flat(after7)]
spot_list = ns["cached"](ns["hole_spots"], img, ns["HOLE_SPOT_DELTA"]) if part == "hazelnut" else []
hair = None
if added71:
    cap_params = ns["CAP_PARAMS"] if ns["CAP_CLASSES"] else None
    bh = ns["cached"](ns["_hole_bh_map"], img, ns["HOLE_BH_K"], ns["HOLE_BH_HIGH"], ns["HOLE_BH_LOW"], cap_params)
    ext = ns["cached"](ns["hole_crack_ext_bbox"], img, ns["HOLE_SPOT_DELTA"], ns["HOLE_BH_K"], ns["HOLE_BH_HIGH"], ns["HOLE_BH_LOW"],
                       ns["HOLE_EXT_MIN_PX"], cap_params)
    hair = {"mask": bh[2] if bh is not None else None, "ext": [e[-1] for e in ext if e[-1] is not None]}
pr = ns["cached"](ns["_print"], img, ns["PRINT_WHITE"]) if part == "hazelnut" else None
lab = lambda d: f"{TH.get(short(d['label']), short(d['label']))} {d['score']:.3f}"
STAGE = {}                                              # key -> (boxes before, boxes after) for the generic drawing
if part == "hazelnut":
    EVENTS = [("p4", "ขั้น 4  หาตัวพิมพ์ (พิกเซลขาวบนเปลือก): " + ("พบ" if pr is not None else "ไม่พบ"))]
    if removed7:
        EVENTS.append(("s7", "ขั้น 7  รูเจาะที่ชัด (มีจุดมืดกลม) ตัดกรอบรอยแตก: ตัด " + ", ".join(lab(d) for d in removed7)))
    else:
        EVENTS.append(("s7", "ขั้น 7  รูเจาะที่ชัด ตัดกรอบรอยแตก ที่ซ้อนกัน: ไม่มีรอยแตกให้ตัด"))
    if added71:
        EVENTS.append(("s71", "ขั้น 7.1  ไม่เหลือกรอบ: ลากรอยแตกเส้นผมจากจุดรูเจาะ (black-hat ความละเอียดจริง) แล้วเลือกกรอบรูเจาะของ OWLv2 ที่ทับบริเวณนั้นมากสุด: " + ", ".join(lab(d) for d in added71)))
    final_by = after71
else:                                                   # replay my_filter's later rules one by one on copies
    cur_by = {k_: list(v) for k_, v in after3.items()}
    EVENTS = []

    def stage(key, text, fn):
        global cur_by
        before = flat(cur_by)
        nxt = {k_: list(v) for k_, v in cur_by.items()}
        res = fn(nxt)
        nxt = res if isinstance(res, dict) else nxt
        after = flat(nxt)
        gone = [d for d in before if d not in after]; new = [d for d in after if d not in before]
        what = ("ตัด " + ", ".join(lab(d) for d in gone) if gone else "") + (("; " if gone else "") + "เพิ่ม " + ", ".join(lab(d) for d in new) if new else "")
        EVENTS.append((key, f"{text}: {what or 'ไม่เปลี่ยน'}"))
        STAGE[key] = (before, after)
        cur_by = nxt

    if part == "bottle":
        stage("b_sh", "ขั้น 6  เส้นสว่างพาดไหล่ขวด ตัดสินกรอบปนเปื้อน/บิ่นที่ทับกัน", lambda b: ns["_rule_shoulder_bridge"](b, ev, w, h))
    stage("b_arb", "ขั้น 6  กรอบต่างแบบที่ทับกัน เก็บอันคะแนนสูงกว่า", lambda b: ns["_rule_arbitrate"](b, part))
    if part == "bottle":
        gap = f" (ขาด {ev['amber'][0]:.0f}° ต้อง ≥ {ns['SHATTER_AMBER_DEG']:.1f}° และมีกรอบแตกใหญ่)" if ev["amber"] is not None else ""
        stage("b_amb", "ขั้น 6  วงแก้วสีส้มขาดกว้าง ตัดเศษกรอบปลายรอยแตก" + gap, lambda b: ns["_rule_amber_prune"](b, ev))

        def fallbacks(b):
            for f_ in ("_rule_wide_lip_crescent", "_rule_polar_fallback", "_rule_liquid_bore", "_rule_lip_fracture_fallback"):
                ns[f_](b, ds, ev, w, h)
        stage("b_fb", "ขั้น 6  ขวดที่ยังไม่เหลือกรอบ: กู้ด้วยหลักฐานเชิงขั้ว (ปากบิ่นเสี้ยว, ยอดตามมุม, ช่องในขวด, ขอบปากร้าว)"
              + (" ไม่ต้องใช้เพราะมีกรอบแล้ว" if flat(cur_by) else ""), fallbacks)

    def yield_(b):
        for weak, strong in ns["YIELD_TO"].items():
            if weak in b and any(b.get(s) for s in strong):
                del b[weak]
    stage("b_y", "ขั้น 7  แบบที่ทักผิดบ่อย ยอมให้แบบที่แม่นในภาพเดียวกัน", yield_)
    final_by = cur_by
fin = [(d, ns["_rule_finish"](d, ds, w, h)) for d in flat(final_by)]
swapped = [(a, b) for a, b in fin if b["box"] != a["box"]]
EVENTS.append(("s8", "ขั้น 8  ส่งคืนกรอบของ OWLv2 ตามพิกัดเดิม (ไม่ขยาย ไม่เฉลี่ย)" +
               (": เปลี่ยนเป็นกรอบ OWLv2 ที่คลุมจุดเสียกว่า" if swapped else "")))
after71 = final_by if part != "hazelnut" else after71
overflow = []


def note_y(y, scene):
    if y > PY + PIC - 8:
        overflow.append((scene, int(y)))


base_pic = pic_layer(img)
dim_pic = pic_layer((img * 0.45).astype(np.uint8))
map_pics = [(cap, pic_layer(arr)) for cap, arr in MAPS]
example = PART_TH.get(part, part) + (nm(answer[0]["label"]) if answer else "ปกติ")
STEP_TITLE = {"intro": f"ตัวอย่าง: {example}", "cands": "ขั้น 0  OWLv2 เสนอกรอบ", "evidence": "ขั้น 2  หลักฐานจากภาพ (OpenCV)",
              "check": "ขั้น 3  ไล่กรอบจากคะแนนสูงไปต่ำ", "later": ("ขั้น 4–8" if part == "hazelnut" else "ขั้น 6–8") + "  กฎที่เหลือ",
              "result": "ผลลัพธ์"}
CLEAR = OUT.lower().endswith((".webm", ".mov"))          # transparent background: only the picture, panel and title card are opaque
def mark_partial(d, x, y, ok, size, col, prog):
    """A tick or cross drawn up to `prog` (0..1) of its strokes, so it looks hand-drawn."""
    wd = max(3, size // 7)
    if ok:
        pts = [(x, y + size * 0.55), (x + size * 0.38, y + size * 0.9), (x + size, y + size * 0.15)]
        segs = [(pts[0], pts[1], 0.35), (pts[1], pts[2], 0.65)]
    else:
        segs = [((x + size * 0.1, y + size * 0.15), (x + size * 0.9, y + size * 0.95), 0.5),
                ((x + size * 0.9, y + size * 0.15), (x + size * 0.1, y + size * 0.95), 0.5)]
    done = 0.0
    for a, b, part_ in segs:
        u = max(0.0, min(1.0, (prog - done) / part_)); done += part_
        if u > 0:
            d.line([a, (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)], fill=col, width=wd)


def spotlight(base, b, strength):
    """Darken the picture outside box b (screen coords) by `strength` (0..1), with a soft edge."""
    if strength <= 0:
        return base
    m = Image.new("L", base.size, 0); md = ImageDraw.Draw(m)
    pad = 18
    md.rounded_rectangle([b[0] - PX - pad, b[1] - PY - pad, b[2] - PX + pad, b[3] - PY + pad], 14, fill=255)
    m = m.filter(ImageFilter.GaussianBlur(12))
    dark = Image.blend(base, Image.new("RGB", base.size, (0, 0, 0)), 0.62 * strength)
    return Image.composite(base, dark, m)


def inset(c, b_img, b_scr, alpha):
    """Magnified copy of the box region in a corner of the picture, joined to the box by two lines."""
    if alpha <= 0:
        return
    x1, y1, x2, y2 = b_img
    cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 0.85
    crop = Image.fromarray(img).crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))).resize((250, 250), Image.LANCZOS)
    right_side = b_scr[2] < PX + PIC - 290
    ox = PX + PIC - 258 - 16 if right_side else PX + 16
    oy = PY + 16 if b_scr[1] > PY + 300 else PY + PIC - 258 - 16
    frame = Image.new("RGB", (258, 258), ORANGE); frame.paste(crop, (4, 4))
    d = ImageDraw.Draw(c)
    near_x = ox if right_side else ox + 258
    box_x = b_scr[2] if right_side else b_scr[0]
    d.line([(near_x, oy), (box_x, b_scr[1])], fill=ORANGE, width=2)
    d.line([(near_x, oy + 258), (box_x, b_scr[3])], fill=ORANGE, width=2)
    c.paste(frame, (int(ox), int(oy)), Image.new("L", frame.size, int(255 * alpha)))


def pulse_ring(d, b, k_, col):
    """An outline that grows outwards and fades, k_ in 0..1."""
    g = 6 + 26 * k_
    d.rectangle([b[0] - g, b[1] - g, b[2] + g, b[3] + g], outline=col + (int(255 * (1 - k_)),), width=4)


def side_lines(c, items, sf, x, y, width, start=0, stagger=7):
    """Side-panel lines that slide in from the right and fade up one after another."""
    d = ImageDraw.Draw(c, "RGBA")
    for n, (text, col) in enumerate(items):
        u = ease((sf - start - n * stagger) / 12)
        dx = int(40 * (1 - u))
        for ln in wrap(text, fnt(25), width - 16, d):
            if u > 0:
                d.text((x + 6 + dx, y), ln, font=fnt(25), fill=col + (int(255 * u),))
            y += 34
        y += 12
    return y


if CLEAR:                                               # VP9 .webm (browsers, Canva) and ProRes 4444 .mov (video editors), both with alpha
    stem = os.path.splitext(OUT)[0]
    enc = ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "28", "-auto-alt-ref", "0", "-row-mt", "1", stem + ".webm",
           "-c:v", "prores_ks", "-profile:v", "4444", "-qscale:v", "9", "-pix_fmt", "yuva444p10le", "-vendor", "apl0", stem + ".mov"]
else:
    enc = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", OUT]
proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS),
                         "-i", "-"] + enc, stdin=subprocess.PIPE)
CARDS = Image.new("L", (W, H), 0); _cd = ImageDraw.Draw(CARDS)
_cd.rounded_rectangle([12, 12, W - 12, PY - 14], 16, fill=255)                      # title card
_cd.rectangle([PX, PY, PX + PIC, PY + PIC], fill=255)                              # picture
_cd.rounded_rectangle([PX + PIC + 16, PY, W - 18, PY + PIC], 14, fill=255)         # side panel
CARDS = np.asarray(CARDS)
SNAP = os.environ.get("EXPLAIN_SNAP")                    # folder: save one PNG per second for checking
RX = PX + PIC + 26; RW = W - RX - 24
for fr in range(TOTAL):
    scene = next(n for n, (a, b) in starts.items() if a <= fr < b)
    a0, a1 = starts[scene]; t = (fr - a0) / (a1 - a0); sf = fr - a0
    c = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(c, "RGBA")
    d.text((28, 26), "my_filter(image, detections)", font=fnt(40, True), fill=INK)
    tu = ease(sf / 10)                                       # the step title slides in at each scene change
    d.text((28 - int(30 * (1 - tu)), 82), STEP_TITLE[scene], font=fnt(32, True), fill=ORANGE + (int(255 * tu),))
    d.text((W - 28, 40), f"{FILE} · {part}", font=fnt(24), fill=MUTED, anchor="ra")
    d.rounded_rectangle([RX - 10, PY, W - 18, PY + PIC], 14, fill=PANEL)
    if scene == "intro":
        z = 1.0 + 0.05 * ease(t)                             # gentle push in on the picture
        big = base_pic.resize((int(PIC * z), int(PIC * z)), Image.LANCZOS)
        off = (big.width - PIC) // 2
        pic = big.crop((off, off, off + PIC, off + PIC))
        c.paste(pic, (PX, PY), Image.new("L", pic.size, int(255 * ease(sf / 15))))
        side_lines(c, [("ภาพหนึ่งภาพ + กรอบที่ OWLv2 เสนอ เข้ามาใน my_filter", INK), ("ทุกกรอบที่ส่งคืนต้องเป็นกรอบของ OWLv2 ตามพิกัดเดิม", ORANGE),
                       ("OpenCV ใช้แค่ตัดสินใจว่าเก็บกรอบไหน", MUTED)], sf, RX, PY + 18, RW, start=12, stagger=14)
    elif scene == "cands":
        c.paste(Image.blend(base_pic, dim_pic, ease(sf / 20)), (PX, PY))
        d = ImageDraw.Draw(c, "RGBA")
        per = (a1 - a0 - 60) / len(ranked)
        shown = 0
        for j, dd in enumerate(ranked):
            u = (sf - 10 - j * per) / 8
            if u <= 0:
                continue
            shown += 1
            sc = 1 + 0.5 * (1 - ease(u))                     # each box pops in slightly large and settles
            x1, y1, x2, y2 = box_xy(dd["box"]); cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            hw, hh = (x2 - x1) / 2 * sc, (y2 - y1) / 2 * sc
            d.rectangle([cx - hw, cy - hh, cx + hw, cy + hh], outline=(255, 255, 255, int(110 + 120 * (1 - ease(u)))), width=2)
        counts = {}
        for dd in ds:
            counts[short(dd["label"])] = counts.get(short(dd["label"]), 0) + 1
        d.text((RX + 6, PY + 18), f"OWLv2 เสนอ {shown}/{len(ds)} กรอบ", font=fnt(30, True), fill=INK)
        side_lines(c, [(f"{TH.get(k_, k_)}  {v} กรอบ", MUTED) for k_, v in counts.items()] +
                   [("ส่วนใหญ่เป็นกรอบผิด งานของ my_filter คือคัดให้เหลือแต่ของจริง", ORANGE)], sf, RX, PY + 70, RW, start=30, stagger=10)
    elif scene == "evidence":
        i = min(len(map_pics) - 1, int(t * len(map_pics)))
        u = t * len(map_pics) - i
        cap, pic = map_pics[i]
        prev = map_pics[i - 1][1] if i > 0 else base_pic
        wipe = int(PIC * ease(u / 0.3))                      # the new map wipes in from the left
        frame = prev.copy(); frame.paste(pic.crop((0, 0, max(1, wipe), PIC)), (0, 0))
        c.paste(frame, (PX, PY))
        d = ImageDraw.Draw(c, "RGBA")
        if 0 < wipe < PIC:
            d.line([(PX + wipe, PY), (PX + wipe, PY + PIC)], fill=ORANGE, width=4)
        y = PY + 18
        for j, (cp, _) in enumerate(map_pics):
            active = j == i
            lines = wrap(f"{j + 1}. {cp}", fnt(25, active), RW - 30, d)
            if active:
                bar = ease(u / 0.2)
                d.rounded_rectangle([RX - 2, y - 6, RX - 2 + (RW - 4) * bar, y + 34 * len(lines) + 2], 8, fill=ORANGE + (45,))
                d.rectangle([RX - 2, y - 6, RX + 4, y + 34 * len(lines) + 2], fill=ORANGE)
            for ln in lines:
                d.text((RX + 14, y), ln, font=fnt(25, active), fill=INK if active else MUTED); y += 34
            y += 14
        d.text((RX + 6, y + 6), "คำนวณครั้งเดียวต่อภาพ ใช้ตัดสินทุกกรอบในขั้นต่อไป", font=fnt(22), fill=ORANGE)
    elif scene == "check":
        per = (a1 - a0) / len(checks)
        cur = min(len(checks) - 1, int(sf / per))
        cf = sf - cur * per                                  # frame inside the current box's slot
        dd, ok, reason = checks[cur]
        b = box_xy(dd["box"])
        col = GREEN if ok else RED
        fade_out = 0 if ok else ease((cf - per + 14) / 12)
        c.paste(spotlight(base_pic, b, ease(cf / 12) * (1 - fade_out)), (PX, PY))
        d = ImageDraw.Draw(c, "RGBA")
        for dj, okj, _ in checks[:cur]:                      # earlier kept boxes stay, earlier rejected ones are gone
            if okj:
                d.rectangle(box_xy(dj["box"]), outline=GREEN, width=3)
        d.rectangle(b, outline=col + (int(255 * (1 - fade_out)),), width=5)
        if cf < 40:
            pulse_ring(d, b, (cf % 20) / 20, col)
        inset(c, dd["box"], b, ease((cf - 6) / 10) * (1 - fade_out))
        d = ImageDraw.Draw(c, "RGBA")
        y = PY + 18
        for j, (dj, okj, rj) in enumerate(checks[:cur + 1]):
            cj = GREEN if okj else RED
            sz = 26 if j == cur else 20
            prog = ease((cf - 14) / 16) if j == cur else 1
            mark_partial(d, RX + 6, y + 4, okj, sz, cj if (j == cur or okj) else MUTED, prog)
            head = f"{TH.get(short(dj['label']), short(dj['label']))}  {dj['score']:.3f}"
            d.text((RX + 14 + sz, y), head, font=fnt(30 if j == cur else 24, True), fill=cj if (j == cur or okj) else MUTED)
            y += 40 if j == cur else 32
            if j == cur:
                ru = ease((cf - 22) / 12)
                for ln in wrap(rj, fnt(23), RW - 20, d):
                    d.text((RX + 22 + int(30 * (1 - ru)), y), ln, font=fnt(23), fill=INK + (int(255 * ru),)); y += 31
                y += 8
            note_y(y, scene)
    elif scene == "later":
        n_ev = len(EVENTS)
        act = min(n_ev - 1, int(t * n_ev))
        ef = sf - act * (a1 - a0) / n_ev                         # frame inside the current event
        key = EVENTS[act][0]
        pic = dim_pic.copy()
        if key == "s71" and hair and hair["mask"] is not None:   # the traced hairline cracks spread out from the hole
            m = cv2.resize(hair["mask"].astype(np.uint8) * 255, (pic.width, pic.height), interpolation=cv2.INTER_NEAREST)
            m = cv2.dilate(m, np.ones((3, 3), np.uint8))
            keep = np.zeros_like(m)                             # only the cracks inside the traced hole region
            for b_ext in hair["ext"]:
                x1_, y1_, x2_, y2_ = [int(round(v * k)) for v in b_ext]
                keep[max(0, y1_):y2_, max(0, x1_):x2_] = 1
            m = m * keep
            grow = ease(ef / 30)
            if spot_list:
                cxs, cys = spot_list[0][0] * k, spot_list[0][1] * k
                yy, xx = np.mgrid[:pic.height, :pic.width]
                m = np.where(np.hypot(xx - cxs, yy - cys) <= grow * pic.width, m, 0).astype(np.uint8)
            col_layer = Image.new("RGB", pic.size, ORANGE)
            pic = Image.composite(col_layer, pic, Image.fromarray(m))
        c.paste(pic, (PX, PY))
        d = ImageDraw.Draw(c, "RGBA")
        if key == "s7":
            for sp in spot_list[:1]:                            # the round dark spot that proves the hole
                r_ = max(10, sp[2] * k) * (1 + 0.15 * math.sin(sf / 4))
                cx_, cy_ = PX + sp[0] * k, PY + sp[1] * k
                d.ellipse([cx_ - r_, cy_ - r_, cx_ + r_, cy_ + r_], outline=GREEN, width=4)
            for dd in removed7:                                 # the crack box flashes red and fades away
                fade = ease((ef - 25) / 25)
                d.rectangle(box_xy(dd["box"]), outline=RED + (int(255 * (1 - fade)),), width=5)
                if fade < 1 and int(ef / 4) % 2 == 0:
                    d.rectangle(box_xy(dd["box"]), fill=RED + (int(50 * (1 - fade)),))
            for dd in flat(after7):
                d.rectangle(box_xy(dd["box"]), outline=GREEN, width=4)
        elif key == "s71":
            for b_ext in (hair["ext"] if hair else []):          # region of hole + cracks, then the OWLv2 box that fits it
                if ef > 30:
                    dashed(d, box_xy(b_ext), ORANGE, 3)
            for dd in added71:
                if ef > 55:
                    b = box_xy(dd["box"]); d.rectangle(b, outline=GREEN, width=5)
                    pulse_ring(d, b, ((ef - 55) % 20) / 20, GREEN)
        elif key in STAGE:
            before, after = STAGE[key]
            if key == "b_amb" and amber_ring:                    # the amber glass ring, its missing arc in red
                cx_, cy_, rm, _ = amber_ring
                r_ = rm * k * (1 + 0.02 * math.sin(sf / 4))
                d.ellipse([PX + cx_ * k - r_, PY + cy_ * k - r_, PX + cx_ * k + r_, PY + cy_ * k + r_], outline=ORANGE + (200,), width=3)
            for dd in before:
                if dd not in after:                             # removed boxes flash red and fade away
                    fade = ease((ef - 25) / 25)
                    d.rectangle(box_xy(dd["box"]), outline=RED + (int(255 * (1 - fade)),), width=5)
            for dd in after:
                b = box_xy(dd["box"]); d.rectangle(b, outline=GREEN, width=4)
                if dd not in before or ef < 36:
                    pulse_ring(d, b, (ef % 18) / 18, GREEN)
        else:
            for dd in flat(after71 if key == "s8" else (after3 if key == "p4" else after7)):
                b = box_xy(dd["box"]); d.rectangle(b, outline=GREEN, width=4)
                if key == "s8":
                    pulse_ring(d, b, (ef % 18) / 18, GREEN)
        y = PY + 18
        for j_, (_, text) in enumerate(EVENTS):
            if j_ > act:
                break
            on = j_ == act
            if on:                                               # an arrow points at the step being explained
                ax = RX + 2 + 4 * math.sin(sf / 3)
                d.polygon([(ax, y + 6), (ax, y + 28), (ax + 14, y + 17)], fill=ORANGE)
            fnt_ = fnt(24, on) if on else fnt(21)
            for ln in wrap(text, fnt_, RW - 34, d):
                d.text((RX + 24, y), ln, font=fnt_, fill=INK if on else MUTED); y += 32 if on else 28
            y += 12
        note_y(y, scene)
    else:
        c.paste(base_pic, (PX, PY))
        d = ImageDraw.Draw(c, "RGBA")
        draw_u = ease(sf / 30)                                # the dashed answer box draws itself round its edge
        for a in answer:
            bx = box_xy(a["box"])
            perim = [(bx[0], bx[1], bx[2], bx[1]), (bx[2], bx[1], bx[2], bx[3]), (bx[2], bx[3], bx[0], bx[3]), (bx[0], bx[3], bx[0], bx[1])]
            for k_, (ax, ay, bx2, by2) in enumerate(perim):
                u = max(0.0, min(1.0, draw_u * 4 - k_))
                if u > 0:
                    dashed(d, [ax, ay, ax + (bx2 - ax) * u, ay + (by2 - ay) * u], GREEN, 4)
        if kept_box:
            b = box_xy(kept_box)
            d.rectangle(b, outline=ORANGE, width=5)
            pulse_ring(d, b, (sf % 24) / 24, ORANGE)
        iou_now = iou_ans * ease((sf - 30) / 30)
        head = f"ส่งคืน {len(out)} กรอบ: " + ", ".join(f"{TH.get(short(o['label']), short(o['label']))} {o['score']:.3f}" for o in out)
        d.text((RX + 6, PY + 18), head, font=fnt(26, True), fill=INK)
        d.text((RX + 6, PY + 70), "ส้ม = กรอบที่ my_filter ส่งคืน", font=fnt(24), fill=ORANGE)
        d.text((RX + 6, PY + 106), "เส้นประเขียว = เฉลย", font=fnt(24), fill=GREEN)
        d.text((RX + 6, PY + 160), f"IoU {iou_now:.2f}", font=fnt(56, True), fill=GREEN if iou_now >= 0.3 else INK)
        mark_partial(d, RX + 236, PY + 172, True, 52, GREEN, ease((sf - 60) / 18))
        d.text((RX + 6, PY + 240), "≥ 0.3 = นับว่าถูก", font=fnt(24), fill=MUTED)
        side_lines(c, [(f"จาก {len(ds)} กรอบ เหลือ {len(out)} กรอบ", INK)], sf, RX, PY + 300, RW, start=70)
    d = ImageDraw.Draw(c)
    d.rectangle([28, H - 30, 28 + (W - 56) * fr / TOTAL, H - 24], fill=ORANGE)
    arr = np.asarray(c)
    if CLEAR:                                           # opaque: title card, picture, panel, and anything drawn outside them
        alpha = np.maximum(CARDS, np.where(np.abs(arr.astype(np.int16) - BG).sum(-1) > 6, 255, 0).astype(np.uint8))
    else:
        alpha = np.full((H, W), 255, np.uint8)
    frame_ = np.dstack([arr, alpha])
    if SNAP and fr % FPS == 0:
        Image.fromarray(frame_, "RGBA").save(f"{SNAP}/f{fr // FPS:02d}.png")
    proc.stdin.write(frame_.tobytes())
proc.stdin.close(); proc.wait()
print("TEXT OVERFLOW:", sorted(set(overflow))[:5] if overflow else "none")
print(f"wrote {OUT}: {W}x{H}, {TOTAL / FPS:.0f} s; kept {[(o['label'], round(o['score'], 3)) for o in out]}, IoU {iou_ans:.2f}")

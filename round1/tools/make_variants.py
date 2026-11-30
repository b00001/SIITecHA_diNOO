"""Held-out test set made from the train pictures: each picture gets one photometric change and one rotation/mirror,
both cycled so every kind appears, with the answer boxes moved to match. For testing only, never for tuning.
usage: python make_variants.py SRC_SET DST_SET [SEED]   (sets are folders with images/ and labels.json)"""
import json, os, sys
import cv2, numpy as np

src, dst = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 7)
os.makedirs(os.path.join(dst, "images"), exist_ok=True)
d = json.load(open(os.path.join(src, "labels.json")))

# rotations/mirrors as (k quarter turns clockwise, mirror first); the rot set used rot90/180/270, mirror, mirror+rot90
GEOM = [(0, True), (1, True), (2, True), (3, True), (1, False), (2, False), (3, False), (0, False)]


def lut(f):
    return np.clip(np.array([f(v) for v in range(256)]), 0, 255).astype(np.uint8)


PHOTO = [
    ("bright0.85", lambda im: cv2.LUT(im, lut(lambda v: v * 0.85))),
    ("bright1.15", lambda im: cv2.LUT(im, lut(lambda v: v * 1.15))),
    ("gamma0.8", lambda im: cv2.LUT(im, lut(lambda v: 255 * (v / 255) ** 0.8))),
    ("gamma1.25", lambda im: cv2.LUT(im, lut(lambda v: 255 * (v / 255) ** 1.25))),
    ("contrast0.85", lambda im: cv2.LUT(im, lut(lambda v: 128 + (v - 128) * 0.85))),
    ("jpeg60", lambda im: cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], cv2.IMREAD_COLOR)),
    ("blur1.0", lambda im: cv2.GaussianBlur(im, (0, 0), 1.0)),
    ("noise4", lambda im: np.clip(im + rng.normal(0, 4, im.shape), 0, 255).astype(np.uint8)),
    ("scale0.8", None),
]


def geom_img(im, k, mirror):
    if mirror:
        im = cv2.flip(im, 1)
    for _ in range(k):
        im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
    return im


def geom_box(b, W, H, k, mirror):
    x1, y1, x2, y2 = b
    if mirror:
        x1, x2 = W - x2, W - x1
    for _ in range(k):                      # clockwise: (x, y) -> (H - y, x), and W/H swap
        x1, y1, x2, y2 = H - y2, x1, H - y1, x2
        W, H = H, W
    return [x1, y1, x2, y2], W, H


out = []
for n, r in enumerate(d["images"]):
    im = cv2.imread(os.path.join(src, "images", r["file"]))
    name, fn = PHOTO[n % len(PHOTO)]
    k, mirror = GEOM[(n // len(PHOTO) + n) % len(GEOM)]
    W, H, s = r["width"], r["height"], 1.0
    if fn is None:
        s = 0.8
        im = cv2.resize(im, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    else:
        im = fn(im)
    im = geom_img(im, k, mirror)
    boxes = []
    for b in r["boxes"]:
        nb, _, _ = geom_box([v * s for v in b["box"]], W * s, H * s, k, mirror)
        boxes.append(dict(b, box=[round(v, 1) for v in nb]))
    cv2.imwrite(os.path.join(dst, "images", r["file"]), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    out.append(dict(r, width=im.shape[1], height=im.shape[0], boxes=boxes, variant=f"{name}+rot{90 * k}{'+mirror' if mirror else ''}"))
json.dump(dict(d, images=out), open(os.path.join(dst, "labels.json"), "w"), indent=1)
print(f"wrote {len(out)} pictures to {dst}")

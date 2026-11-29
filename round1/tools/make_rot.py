# Rotated/mirrored copy of the train set: each picture gets one transform (cycled), boxes transformed too
import json, cv2, numpy as np, os, shutil
import sys
src = sys.argv[1] if len(sys.argv) > 1 else "siitec_round1_train"; dst = sys.argv[2] if len(sys.argv) > 2 else "siitec_round1_rot"
os.makedirs(dst + "/images", exist_ok=True)
d = json.load(open(src + "/labels.json"))
T = ["rot90", "rot180", "rot270", "mirror", "mirror_rot90"]
def tf_pt(x, y, W, H, t):
    if t == "rot90":  return H - y, x            # clockwise
    if t == "rot180": return W - x, H - y
    if t == "rot270": return y, W - x
    if t == "mirror": return W - x, y
    if t == "mirror_rot90": x2, y2 = W - x, y; return H - y2, x2
def tf_img(im, t):
    if t == "rot90":  return cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
    if t == "rot180": return cv2.rotate(im, cv2.ROTATE_180)
    if t == "rot270": return cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if t == "mirror": return cv2.flip(im, 1)
    if t == "mirror_rot90": return cv2.rotate(cv2.flip(im, 1), cv2.ROTATE_90_CLOCKWISE)
out = []
for i, r in enumerate(d["images"]):
    t = T[i % len(T)]
    im = cv2.imread(f"{src}/images/{r['file']}")
    cv2.imwrite(f"{dst}/images/{r['file']}", tf_img(im, t), [cv2.IMWRITE_JPEG_QUALITY, 95])
    W, H = r["width"], r["height"]; boxes = []
    for b in r["boxes"]:
        x1, y1, x2, y2 = b["box"]
        a = tf_pt(x1, y1, W, H, t); c = tf_pt(x2, y2, W, H, t)
        boxes.append({"label": b["label"], "box": [min(a[0], c[0]), min(a[1], c[1]), max(a[0], c[0]), max(a[1], c[1])]})
    out.append(dict(r, boxes=boxes, transform=t))
json.dump({"classes": d["classes"], "images": out}, open(dst + "/labels.json", "w"))
print("ok", len(out))

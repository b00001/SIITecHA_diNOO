#@title ส่งออกค่าที่ my_filter ใช้ตัดสิน เฉพาะภาพที่ตรวจผิด → dino_explain.json
# วางเป็นเซลล์ใหม่ใต้เซลล์ "เริ่ม" · กด Run ในหน้าจอก่อน แล้วค่อยกด ▶ ที่เซลล์นี้
import sys, json, zlib
from pathlib import Path
import numpy as np, cv2
from PIL import Image

if "app" not in globals():
    raise SystemExit("ยังไม่มีหน้าจอ: กด ▶ ที่เซลล์ \"เริ่ม\" แล้วกด Run ในหน้าจอก่อน")
ds = app.train
if getattr(ds, "marks", None) is None:
    raise SystemExit("ยังไม่ได้กด Run ในหน้าจอ")

def read_rgb(path):              # เหมือน siitec_owl.read_rgb: ภาพที่ my_filter ได้รับ
    return np.ascontiguousarray(np.asarray(Image.open(path).convert("RGB")))

def picture_key(image):          # ต้องตรงกับ picture_key ใน script.py
    return f"{image.shape[0]}x{image.shape[1]}:{zlib.crc32(np.ascontiguousarray(image[::7, ::7]).tobytes())}"

log = cv2.__dict__.get("_dino_explain", {})
rows = []
for r, found, (f_hit, a_hit) in zip(ds.records, ds.found, ds.marks):
    if all(f_hit) and all(a_hit):
        continue
    im = read_rgb(Path(ds.dir) / r["file"])
    rows.append({"file": r["file"], "category": r["category"], "answers": r["boxes"], "found": found,
                 "false_alarms": f_hit.count(False), "misses": a_hit.count(False),
                 "explain": log.get(picture_key(im))})
finder = getattr(app, "finder", None)
info = {"score": ds.score, "device": str(getattr(finder, "device", "?")), "dtype": str(getattr(finder, "dtype", "?")),
        "per_class": {c: ds.per[c] for c in ds.classes}, "wrong_pictures": rows}
Path("dino_explain.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=float))
print(f"score {ds.score:.4f} · {len(rows)} wrong pictures · records found for {sum(r['explain'] is not None for r in rows)}")
if rows and not any(r["explain"] for r in rows):
    print("ไม่เจอบันทึก: script.py ในหน้าจอต้องเป็น DINO-VI explain (EXPLAIN = True) แล้วกด Run ใหม่")
try:
    from google.colab import files
    files.download("dino_explain.json")
except ImportError:
    print("saved dino_explain.json")

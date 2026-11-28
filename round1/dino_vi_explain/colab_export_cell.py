#@title ส่งออกค่าที่ my_filter ใช้ตัดสิน เฉพาะภาพที่ตรวจผิด → dino_explain.json
# วางเป็นเซลล์ใหม่ใต้เซลล์ "เริ่ม" แล้วกด ▶ หลังจากกด Run ในหน้าจอแล้ว (script.py ต้องเป็น DINO-VI explain)
import cv2, json, zlib, numpy as np
from pathlib import Path
import siitec_owl as so

def picture_key(image):          # ต้องตรงกับ picture_key ใน script.py
    return f"{image.shape[0]}x{image.shape[1]}:{zlib.crc32(np.ascontiguousarray(image[::7, ::7]).tobytes())}"

ds, log = app.train, cv2.__dict__.get("_dino_explain", {})
rows = []
for r, found, cands, (f_hit, a_hit) in zip(ds.records, ds.found, ds.candidates, ds.marks):
    if all(f_hit) and all(a_hit):
        continue
    im = so.read_rgb(Path(ds.dir) / r["file"])
    rows.append({"file": r["file"], "category": r["category"], "answers": r["boxes"], "found": found,
                 "false_alarms": f_hit.count(False), "misses": a_hit.count(False),
                 "explain": log.get(picture_key(im))})
info = {"score": ds.score, "device": str(app.finder.device), "dtype": str(app.finder.dtype),
        "per_class": {c: ds.per[c] for c in ds.classes}, "wrong_pictures": rows}
Path("dino_explain.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=float))
print(f"score {ds.score:.4f} · {len(rows)} wrong pictures · records found for {sum(r['explain'] is not None for r in rows)}")
try:
    from google.colab import files
    files.download("dino_explain.json")
except ImportError:
    print("saved dino_explain.json")

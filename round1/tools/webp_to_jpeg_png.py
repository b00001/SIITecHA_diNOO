"""Re-encode every embedded data:image/webp in a page as PNG (masks, few colours, alpha) or JPEG (photos), because the
artifact share check would not verify a page with WebP images. usage: python webp_to_jpeg_png.py IN.html OUT.html"""
import base64, re, sys
import cv2, numpy as np

src, dst = sys.argv[1], sys.argv[2]
page = open(src, encoding="utf-8").read()
counts = {"png": 0, "jpeg": 0}


def convert(m):
    img = cv2.imdecode(np.frombuffer(base64.b64decode(m.group(1)), np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit("a WebP image could not be decoded")
    few = img.ndim == 2 or (img.shape[2] == 3 and len(np.unique(img.reshape(-1, 3), axis=0)) <= 64)
    if (img.ndim == 3 and img.shape[2] == 4) or few:
        ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        kind = "png"
    else:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        kind = "jpeg"
    counts[kind] += 1
    return f"data:image/{kind};base64," + base64.b64encode(buf.tobytes()).decode()


page = re.sub(r"data:image/webp;base64,([A-Za-z0-9+/=]+)", convert, page)
assert "image/webp" not in page
open(dst, "w", encoding="utf-8", newline="").write(page)
print(f"wrote {dst}: {len(page.encode()) / 1e6:.2f} MB, re-encoded {counts}")

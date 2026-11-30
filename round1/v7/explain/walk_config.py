"""Which walkthrough the build scripts make: WALK=vii (default, DINO-VII) or WALK=viii (DINO-VIII).
Each walkthrough has its own script, explanation module, sample file, page folder and docs folder, so building one
never touches the other's files. DINO-VIII uses smaller thumbnails (phones failed to download DINO-VII's 4.5 MB
trace.json) as JPEG q85 / PNG: WebP made the artifact fail the share check ("images must be JPEG, PNG, GIF or WebP" was
shown for the WebP page), so v3 was republished converted with round1/tools/webp_to_jpeg_png.py. DINO-VII keeps the JPEG
settings its published files were built with."""
import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
R1 = HERE.parents[1]
ROOT = R1.parent

CONFIGS = {
    "vii": dict(name="DINO-VII", tag=" · v6", script=R1 / "dino_vii", explain="explain_dino7", page=HERE / "page",
                docs=ROOT / "docs", pkl="explain_samples.pkl", trace_data=HERE / "trace_data.json",
                thumb_side=200, thumb_fmt="jpg", thumb_q=72, img_fmt="jpg", img_q=80, tf_side=220, tf_fmt="jpg", tf_q=82),
    "viii": dict(name="DINO-VIII", tag="", script=R1 / "dino_viii", explain="explain_dino8", page=HERE / "page_viii",
                 docs=ROOT / "docs" / "dino_viii", pkl="explain_samples_viii.pkl", trace_data=HERE / "trace_data_viii.json",
                 thumb_side=160, thumb_fmt="jpg", thumb_q=85, img_fmt="jpg", img_q=85, tf_side=200, tf_fmt="jpg", tf_q=85),
}
WALK = os.environ.get("WALK", "vii")
C = CONFIGS[WALK]


def encode(bgr_or_gray, fmt, quality):
    """picture → data: URI (png for masks, else jpg or webp at the given quality)"""
    import base64
    import cv2
    ext, mime, flag = {"png": (".png", "png", None), "jpg": (".jpg", "jpeg", cv2.IMWRITE_JPEG_QUALITY),
                       "webp": (".webp", "webp", cv2.IMWRITE_WEBP_QUALITY)}[fmt]
    ok, buf = cv2.imencode(ext, bgr_or_gray, [flag, quality] if flag is not None else [])
    assert ok, fmt
    return buf.tobytes(), f"data:image/{mime};base64," + base64.b64encode(buf.tobytes()).decode()

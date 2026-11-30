"""Which walkthrough the build scripts make: WALK=vii (default, DINO-VII) or WALK=viii (DINO-VIII).
Each walkthrough has its own script, explanation module, sample file, page folder and docs folder, so building one
never touches the other's files. DINO-VII keeps the JPEG settings its published files were built with (pictures inside
trace.json / transforms.json as data URIs).
DINO-VIII writes its pictures as files (files=True): every picture is encoded straight from its array at about twice
the earlier size, JPEG q90 (PNG for masks), into <page>/img/; variable thumbnails go into one sprite sheet per sample
(an artifact version holds at most 511 files). The same arrays are also encoded at q_inline for the one-file fallback
page (images inline), so no picture is ever re-encoded from an earlier lossy file. WebP is not used: the artifact share
check would not verify the WebP page."""
import hashlib
import json
import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
R1 = HERE.parents[1]
ROOT = R1.parent

CONFIGS = {
    "vii": dict(name="DINO-VII", tag=" · v6", script=R1 / "dino_vii", explain="explain_dino7", page=HERE / "page",
                docs=ROOT / "docs", pkl="explain_samples.pkl", trace_data=HERE / "trace_data.json", files=False,
                thumb_side=200, thumb_fmt="jpg", thumb_q=72, img_side=420, img_fmt="jpg", img_q=80,
                tf_side=220, tf_fmt="jpg", tf_q=82),
    "viii": dict(name="DINO-VIII", tag="", script=R1 / "dino_viii", explain="explain_dino8", page=HERE / "page_viii",
                 docs=ROOT / "docs" / "dino_viii", pkl="explain_samples_viii.pkl", trace_data=HERE / "trace_data_viii.json",
                 files=True, q_inline=85,
                 thumb_side=320, thumb_fmt="jpg", thumb_q=90, img_side=840, img_fmt="jpg", img_q=90,
                 tf_side=400, tf_fmt="jpg", tf_q=90),
}
WALK = os.environ.get("WALK", "vii")
C = CONFIGS[WALK]
IMG = C["page"] / "img"                       # picture files of a files=True build (not in git; build_docs copies them)
INLINE = {}                                   # "img/<name>" → data URI at q_inline, for the one-file page


def encode(bgr_or_gray, fmt, quality):
    """picture → (bytes, data: URI) (png for masks, else jpg or webp at the given quality)"""
    import base64
    import cv2
    ext, mime, flag = {"png": (".png", "png", None), "jpg": (".jpg", "jpeg", cv2.IMWRITE_JPEG_QUALITY),
                       "webp": (".webp", "webp", cv2.IMWRITE_WEBP_QUALITY)}[fmt]
    ok, buf = cv2.imencode(ext, bgr_or_gray, [flag, quality] if flag is not None else [])
    assert ok, fmt
    return buf.tobytes(), f"data:image/{mime};base64," + base64.b64encode(buf.tobytes()).decode()


def put(bgr_or_gray, fmt, quality):
    """files=False: the data URI. files=True: write img/<md5>.<ext> at `quality`, remember the q_inline encoding of the
    same array for the one-file page, and return the relative path."""
    data, uri = encode(bgr_or_gray, fmt, quality)
    if not C["files"]:
        return uri
    return put_bytes(data, "png" if fmt == "png" else "jpg",
                     uri if fmt == "png" else encode(bgr_or_gray, fmt, C["q_inline"])[1])


def put_bytes(data, ext, inline_uri):
    """an already encoded picture as a file, unchanged (used for the DINO-VI transform pictures kept in git)"""
    IMG.mkdir(parents=True, exist_ok=True)
    name = f"img/{hashlib.md5(data).hexdigest()[:12]}.{ext}"
    (C["page"] / name).write_bytes(data)
    INLINE[name] = inline_uri
    return name


def save_inline(stage):
    """the q_inline data URIs of this build step, for build_docs.py's one-file page"""
    work = pathlib.Path(os.environ.get("SIITEC_WORK", "."))
    json.dump(INLINE, open(work / f"inline_{WALK}_{stage}.json", "w", encoding="utf-8"))


def load_inline():
    work = pathlib.Path(os.environ.get("SIITEC_WORK", "."))
    out = {}
    for p in sorted(work.glob(f"inline_{WALK}_*.json")):
        out.update(json.load(open(p, encoding="utf-8")))
    return out

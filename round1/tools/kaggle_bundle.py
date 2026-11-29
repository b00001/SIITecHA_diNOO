"""Build the Kaggle notebook script for fp16 candidates with the needed repo files packed inside it (the repo is private,
so the notebook cannot clone it). Only the organizer's public repo is cloned on Kaggle.
usage: python kaggle_bundle.py [--template FILE] OUT_DIR FOLDER [FOLDER ...]   (folders relative to the repo root, e.g. round1/dino_vii)
  The first folder's prompts.txt is used for the candidate dump; every folder gets an fp16 score."""
import base64, io, json, sys, tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
args = sys.argv[1:]
TEMPLATE = "kaggle_fp16_kernel.py"
if args[0] == "--template":
    TEMPLATE, args = args[1], args[2:]
OUT, FOLDERS = Path(args[0]), args[1:]
TOOLS = ["h2.py", "embed.py", "make_rot.py", "errors.py", "sweep2.py", "cv.py"]
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for t in TOOLS:
        tar.add(REPO / "round1" / "tools" / t, arcname=f"round1/tools/{t}")
    for f in FOLDERS:
        for name in ("script.py", "prompts.txt"):
            tar.add(REPO / f / name, arcname=f"{f}/{name}")
blob = base64.b64encode(buf.getvalue()).decode()
template = (Path(__file__).with_name(TEMPLATE)).read_text(encoding="utf-8")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "kernel.py").write_text(template.replace("@@BLOB@@", blob).replace("@@FOLDERS@@", json.dumps(FOLDERS)), encoding="utf-8")
print(f"wrote {OUT / 'kernel.py'}: {len(blob) // 1024} KB packed, folders {FOLDERS}")

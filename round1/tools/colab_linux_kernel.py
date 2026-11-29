# SIITec Hackathon 2569: float32 scores and 2-fold CV on Linux (Colab/Kaggle T4), to check the Windows numbers.
# JPEG decoding differs slightly between machines; Colab (where the judges run) is Linux. Built by kaggle_bundle.py
# with --template colab_linux_kernel.py: the repo is private, so the needed files are packed below.
import base64, io, json, os, subprocess, sys, tarfile, time

FOLDERS = @@FOLDERS@@
BLOB = "@@BLOB@@"
T0 = time.time()
OUT = os.environ.get("FP16_OUT", "/kaggle/working/out")
os.makedirs(OUT, exist_ok=True)
LOG = open(f"{OUT}/linux_log.txt", "w")


def say(*a):
    msg = f"[{time.time() - T0:6.0f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOG.write(msg + "\n"); LOG.flush()


def sh(cmd, cwd=None, env=None):
    say("$", " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    for line in (r.stdout + r.stderr).strip().splitlines()[-6:]:
        say("   ", line)
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {cmd}")
    return r.stdout


import torch, transformers, PIL
say("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-",
    "transformers", transformers.__version__, "Pillow", PIL.__version__)
R, ORG, WORK = "/tmp/repo", "/tmp/org", "/tmp/work"
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BLOB)), mode="r:gz") as tar:
    tar.extractall(R)
if not os.path.exists(ORG):
    sh(["git", "clone", "-q", "--depth", "1", "https://github.com/SIITec-Hackathon-2026/round1", ORG])
os.makedirs(WORK, exist_ok=True)
env = dict(os.environ, SIITEC_ORG=ORG, SIITEC_WORK=WORK, PYTHONPATH=f"{R}/round1/tools", PYTHONUTF8="1", H2_FP32_GPU="1")
T = f"{R}/round1/tools"
if not os.path.exists(f"{WORK}/siitec_round1_train"):
    sh([sys.executable, "-c", f"import sys; sys.path.insert(0, '{ORG}'); import siitec_owl as so; so.get_data('train', '.')"], cwd=WORK, env=env)
if not os.path.exists(f"{WORK}/siitec_round1_rot"):
    sh([sys.executable, f"{T}/make_rot.py", "siitec_round1_train", "siitec_round1_rot"], cwd=WORK, env=env)
for s, c in [("siitec_round1_train", "cache.pt"), ("siitec_round1_rot", "cache_rot.pt")]:
    if not os.path.exists(f"{WORK}/{c}"):
        sh([sys.executable, f"{T}/embed.py", s, c], cwd=WORK, env=env)          # float32 on the GPU (H2_FP32_GPU)
res = {}
for f in FOLDERS:
    line = sh([sys.executable, f"{T}/sweep2.py", f"{R}/{f}"], cwd=WORK, env=env).strip().splitlines()[-1]
    cvl = sh([sys.executable, f"{T}/cv.py", f"{R}/{f}/"], cwd=WORK, env=env).strip().splitlines()
    res[f] = {"fp32": line, "cv": [l for l in cvl if "CV" in l]}
    say("LINUX fp32", f, line)
    for l in res[f]["cv"]:
        say("LINUX CV  ", f, l)
json.dump(res, open(f"{OUT}/linux_scores.json", "w"), indent=1)
say("done")

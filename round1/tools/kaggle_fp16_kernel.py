# SIITec Hackathon 2569: float16 OWLv2 candidates on a T4 (Kaggle or Colab), for the local hillclimb loop.
# Built by kaggle_bundle.py: the repo is private, so the needed files are packed below instead of cloned.
# Output (/kaggle/working/out): cands_<prompts sha1>_16.json, <folder>_errors_16.json, fp16_scores.json, log.txt
import base64, io, json, os, subprocess, sys, tarfile, time

FOLDERS = @@FOLDERS@@
BLOB = "@@BLOB@@"
T0 = time.time()
OUT = os.environ.get("FP16_OUT", "/kaggle/working/out")   # Colab: a folder in the mounted Drive
os.makedirs(OUT, exist_ok=True)
LOG = open(f"{OUT}/log.txt", "w")


def say(*a):
    msg = f"[{time.time() - T0:6.0f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOG.write(msg + "\n"); LOG.flush()


def sh(cmd, cwd=None, env=None):
    say("$", " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    for line in (r.stdout + r.stderr).strip().splitlines()[-15:]:
        say("   ", line)
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {cmd}")
    return r.stdout


import torch, transformers
say("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available(),
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-", "transformers", transformers.__version__)
R, ORG, WORK = "/tmp/repo", "/tmp/org", "/tmp/work"
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BLOB)), mode="r:gz") as tar:
    tar.extractall(R)
sh(["git", "clone", "-q", "--depth", "1", "https://github.com/SIITec-Hackathon-2026/round1", ORG])
os.makedirs(WORK, exist_ok=True)
env = dict(os.environ, SIITEC_ORG=ORG, SIITEC_WORK=WORK, PYTHONPATH=f"{R}/round1/tools", PYTHONUTF8="1")
T = f"{R}/round1/tools"
sh([sys.executable, "-c", f"import sys; sys.path.insert(0, '{ORG}'); import siitec_owl as so; so.get_data('train', '.')"], cwd=WORK, env=env)
sh([sys.executable, f"{T}/make_rot.py", "siitec_round1_train", "siitec_round1_rot"], cwd=WORK, env=env)
for s, c in [("siitec_round1_train", "cache16.pt"), ("siitec_round1_rot", "cache16_rot.pt")]:
    sh([sys.executable, f"{T}/embed.py", s, c, "--fp16"], cwd=WORK, env=env)
env16 = dict(env, H2_FP16="1")
for f in FOLDERS:                                                      # one candidate file per distinct prompts.txt
    sh([sys.executable, f"{T}/errors.py", f"{R}/{f}"], cwd=WORK, env=env16)
for name in os.listdir(f"{WORK}/analysis"):
    if name.startswith("cands_") or name.endswith("_errors_16.json"):
        sh(["cp", f"{WORK}/analysis/{name}", OUT])
scores = {}
for f in FOLDERS:
    line = sh([sys.executable, f"{T}/sweep2.py", f"{R}/{f}"], cwd=WORK, env=env16).strip().splitlines()[-1]
    scores[f] = line
    say("fp16", f, line)
json.dump({"scores": scores, "torch": torch.__version__, "transformers": transformers.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
          open(f"{OUT}/fp16_scores.json", "w"), indent=1)
say("done")

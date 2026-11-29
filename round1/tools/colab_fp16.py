# Colab (T4 GPU) cell: float16 scores for script folders, the same way Colab's own Run computes them.
# Paste into one cell of a GPU notebook and run. About 5 minutes: clone, data, 2 caches on the GPU, then each folder.
FOLDERS = ["round1/dino_vi", "round1/dino_vii"]          # folders in the repo to measure
BRANCH = "claude/pensive-meitner-0gkq09"

import os, subprocess, sys, json
os.chdir("/content")
for url, d, extra in [("https://github.com/b00001/SIITecHA_diNOO.git", "repo", ["-b", BRANCH]),
                      ("https://github.com/SIITec-Hackathon-2026/round1", "org", [])]:
    if not os.path.exists(d):
        subprocess.run(["git", "clone", "-q", "--depth", "1", *extra, url, d], check=True)
subprocess.run(["git", "-C", "repo", "pull", "-q"], check=True)
W = "/content/work"
os.makedirs(W, exist_ok=True)
env = dict(os.environ, SIITEC_ORG="/content/org", SIITEC_WORK=W, PYTHONPATH="/content/repo/round1/tools", H2_FP16="1")
T = "/content/repo/round1/tools"
def run(*cmd, cwd=W):
    subprocess.run([sys.executable, *cmd], cwd=cwd, env=env, check=True)
run("-c", "import sys; sys.path.insert(0, '/content/org'); import siitec_owl as so; so.get_data('train', '.')")
if not os.path.exists(f"{W}/siitec_round1_rot"):
    run(f"{T}/make_rot.py", "siitec_round1_train", "siitec_round1_rot")
for s, c in [("siitec_round1_train", "cache16.pt"), ("siitec_round1_rot", "cache16_rot.pt")]:
    if not os.path.exists(f"{W}/{c}"):
        run(f"{T}/embed.py", s, c, "--fp16")       # on the GPU, Finder already runs OWLv2 in float16
for f in FOLDERS:
    out = subprocess.run([sys.executable, f"{T}/sweep2.py", f"/content/repo/{f}"], cwd=W, env=env,
                         capture_output=True, text=True)
    print(f, (out.stdout.strip().splitlines() or [out.stderr[-1500:]])[-1])

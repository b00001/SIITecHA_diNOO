"""Robustness to tiny pixel changes. JPEG decoding differs slightly between machines (the cloud run of v2 on Linux
scored train16 0.8698 vs 0.8628 here on the same candidates, while DINO-VI matched), so rules that sit on a threshold
edge can flip in Colab. Each picture gets uniform integer noise in [-A, A] (fixed seed), the OWLv2 candidates stay
the same, and the score spread over seeds is compared between versions.
usage: python pixel_noise.py A SEEDS FOLDER [FOLDER ...]"""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np, cv2

W = Path(os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work"))
sys.path.insert(0, os.environ.get("SIITEC_ORG", "C:/Users/zcban/siitec-org"))
import siitec_owl as so

A, SEEDS, FOLDERS = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
SETS = ("siitec_round1_train", "siitec_round1_rot")
CLASSES = json.load(open(W / SETS[0] / "labels.json"))["classes"]
recs = {st: json.load(open(W / st / "labels.json"))["images"] for st in SETS}
base = {st: [cv2.cvtColor(cv2.imread(str(W / st / "images" / r["file"])), cv2.COLOR_BGR2RGB) for r in recs[st]] for st in SETS}


def score(folder, imgs):
    src = open(Path(folder) / "script.py", encoding="utf-8").read()
    tag = hashlib.sha1((Path(folder) / "prompts.txt").read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:10]
    cands = json.load(open(W / "analysis" / f"cands_{tag}.json"))
    ns = {"np": np, "cv2": cv2}
    exec(compile(src, "<script>", "exec"), ns)
    if "_STORE" in ns:
        ns["_STORE"] = {}
    out = []
    for st in SETS:
        found = [so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in cands[st].get(r["file"], [])]), r["file"])
                 for r, im in zip(recs[st], imgs[st])]
        out.append(so.evaluate(recs[st], found, CLASSES)[0])
    return out


rows = {f: [] for f in FOLDERS}
for seed in range(SEEDS):
    rng = np.random.default_rng(seed)
    imgs = {st: [np.clip(im.astype(np.int16) + rng.integers(-A, A + 1, im.shape, dtype=np.int16), 0, 255).astype(np.uint8)
                 for im in base[st]] for st in SETS}
    for f in FOLDERS:
        rows[f].append(score(f, imgs))
        print(f"seed {seed} {Path(f).name:14s} train={rows[f][-1][0]:.4f} rot={rows[f][-1][1]:.4f}", flush=True)
for f in FOLDERS:
    a = np.array(rows[f])
    print(f"{Path(f).name:14s} train mean {a[:, 0].mean():.4f} min {a[:, 0].min():.4f} max {a[:, 0].max():.4f} | "
          f"rot mean {a[:, 1].mean():.4f} min {a[:, 1].min():.4f} max {a[:, 1].max():.4f}")

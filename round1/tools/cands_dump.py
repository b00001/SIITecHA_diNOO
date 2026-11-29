"""OWLv2 candidates (float32, CPU) for one or more prompt folders, light on RAM: the 1.3 GB picture caches are memory-
mapped (torch.load(mmap=True)), so only the slices a prompt set touches are read. Writes the same file names as
errors.py: $SIITEC_WORK/analysis/cands_<prompts sha1[:10]>.json, which offline_sim.py and offline_cv.py read.
usage: python cands_dump.py FOLDER [FOLDER ...]"""
import hashlib, json, os, sys
from pathlib import Path
import torch

W = Path(os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work"))
ORG = os.environ.get("SIITEC_ORG", "C:/Users/zcban/siitec-org")
sys.path.insert(0, ORG)
import siitec_owl as so, siitec_ui as ui

SETS = {"siitec_round1_train": "cache.pt", "siitec_round1_rot": "cache_rot.pt"}
CLASSES = json.load(open(W / "siitec_round1_train" / "labels.json"))["classes"]
F = so.Finder(device="cpu")
todo = []
for folder in sys.argv[1:]:
    raw = (Path(folder) / "prompts.txt").read_bytes()
    tag = hashlib.sha1(raw.replace(b"\r\n", b"\n")).hexdigest()[:10]
    out = W / "analysis" / f"cands_{tag}.json"
    if out.exists():
        print(f"{folder}: {out.name} already there")
        continue
    todo.append((folder, out, ui.parse_prompts(raw.decode("utf-8"), CLASSES)[0]))
dumps = {out: {} for _, out, _ in todo}
for st, cache in SETS.items():
    if not todo:
        break
    recs = json.load(open(W / st / "labels.json"))["images"]
    c = torch.load(W / cache, mmap=True)
    for folder, out, prompts in todo:
        cd = F.find(c, recs, prompts)
        dumps[out][st] = {r["file"]: ds for r, ds in zip(recs, cd)}
        print(f"{folder}: {st} {sum(len(x) for x in cd)} candidates", flush=True)
    del c
for out, d in dumps.items():
    json.dump(d, open(out, "w"))
    print("wrote", out)

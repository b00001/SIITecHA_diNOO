"""Add the pictures that run DINO-VII v2/v3's new rules to explain_samples.pkl (made by samples_dino7.py), so the
walkthrough can play them: scratch line (train_0120), polar fallback for bottles (train_0124), crack dark fissure
(train_0070, the good hazelnut whose whole-nut crack box v3 removes). Candidates come from the saved OWLv2 dump
(analysis/cands_<prompts sha1>.json, the same prompts). Rerunnable: it only (re)writes these three keys."""
import hashlib, json, os, pickle
from pathlib import Path

WORK = Path(os.environ["SIITEC_WORK"])
R1 = Path(__file__).resolve().parents[2]
tag = hashlib.sha1((R1 / "dino_vii" / "prompts.txt").read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:10]
cands = json.load(open(WORK / "analysis" / f"cands_{tag}.json"))["siitec_round1_train"]
recs = json.load(open(WORK / "siitec_round1_train" / "labels.json"))["images"]
S = pickle.load(open(WORK / "explain_samples.pkl", "rb"))
for key, name in (("line", "train_0120.jpg"), ("polar", "train_0124.jpg"), ("fissure", "train_0070.jpg")):
    i = next(k for k, r in enumerate(recs) if r["file"] == name)
    r = recs[i]
    S[key] = {"i": i, "file": name, "cat": r["category"], "gt": [g["label"] for g in r["boxes"]],
              "cands": cands[name], "answers": [{"label": g["label"], "box": g["box"]} for g in r["boxes"]]}
    print(key, name, r["category"], len(cands[name]), "candidates")
pickle.dump(S, open(WORK / "explain_samples.pkl", "wb"))

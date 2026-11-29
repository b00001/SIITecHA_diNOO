"""Two-set harness: train (upright) + rot (rotated/mirrored copy). Objective = pooled score over both."""
import os
WORK = os.environ.get("SIITEC_WORK", "/home/user/work")          # folder with the picture sets and caches
ORG = os.environ.get("SIITEC_ORG", "/home/user/siitec-hackathon-2026/round1")   # organizer code (siitec_owl.py)
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, json, torch, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, ORG)
import siitec_owl as so, siitec_ui as ui
torch.set_num_threads(4)
import os
FP16 = os.environ.get("H2_FP16") == "1"   # Colab GPU path: OWLv2 in float16 (caches from embed16.py)
F = so.Finder()
if FP16:
    F.dtype = torch.float16; F.model = F.model.to(torch.float16)
elif os.environ.get("H2_FP32_GPU") == "1":   # float32 on a GPU (Finder picks float16 on CUDA by itself)
    F.dtype = torch.float32; F.model = F.model.to(torch.float32)
W = Path(WORK)
def _load(name, cache):
    top = W / name
    recs = json.load(open(top / "labels.json"))["images"]
    return {"name": name, "recs": recs, "cache": torch.load(W / cache),
            "imgs": [so.read_rgb(top / "images" / r["file"]) for r in recs]}
SETS = ([_load("siitec_round1_train", "cache16.pt"), _load("siitec_round1_rot", "cache16_rot.pt")] if FP16 else
        [_load("siitec_round1_train", "cache.pt"), _load("siitec_round1_rot", "cache_rot.pt")])
CLASSES = json.load(open(W / "siitec_round1_train/labels.json"))["classes"]
def parse(text): return ui.parse_prompts(text, CLASSES)[0]
def load_script(src):
    ns = {"np": np, "cv2": cv2}; exec(compile(src, "<script>", "exec"), ns); return ns
def cands(prompts): return [F.find(S["cache"], S["recs"], prompts) for S in SETS]
def run(ns, cds):
    return [[so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), r["file"])
             for im, r, ds in zip(S["imgs"], S["recs"], cd)] for S, cd in zip(SETS, cds)]
def scores(founds):
    out = [so.evaluate(S["recs"], f, CLASSES)[:2] for S, f in zip(SETS, founds)]
    pooled = so.evaluate(SETS[0]["recs"] + SETS[1]["recs"], founds[0] + founds[1], CLASSES)[:2]
    return out[0], out[1], pooled
def show(res, title=""):
    (s0, p0), (s1, p1), (sp, pp) = res
    print(f"{title}  train={s0:.4f}  rot={s1:.4f}  pooled={sp:.4f}")
    for c in CLASSES:
        v = pp[c]; print(f"   {c:22s} {p0[c]['f1']:.2f} {p1[c]['f1']:.2f} | pooled {v['f1']:.2f} tp={v['tp']} fp={v['fp']} fn={v['fn']}")
def evaluate_files(prompts_path, script_path, title=""):
    ns = load_script(open(script_path).read()); cds = cands(parse(open(prompts_path).read()))
    res = scores(run(ns, cds)); show(res, title); return ns, cds, res
if __name__ == "__main__":
    evaluate_files(sys.argv[1] + "prompts.txt", sys.argv[1] + "script.py", sys.argv[1])

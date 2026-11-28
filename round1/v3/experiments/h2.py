"""Two-set harness: train (upright) + rot (rotated/mirrored copy). Objective = pooled score over both."""
import sys, json, torch, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, "/home/user/siitec-hackathon-2026/round1")
import siitec_owl as so, siitec_ui as ui
torch.set_num_threads(4)
F = so.Finder()
W = Path("/home/user/work")
def _load(name, cache):
    top = W / name
    recs = json.load(open(top / "labels.json"))["images"]
    return {"name": name, "recs": recs, "cache": torch.load(W / cache),
            "imgs": [so.read_rgb(top / "images" / r["file"]) for r in recs]}
SETS = [_load("siitec_round1_train", "cache.pt"), _load("siitec_round1_rot", "cache_rot.pt")]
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

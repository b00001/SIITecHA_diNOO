"""Noise-robust evaluation: 4 base sets (train/rot x float32/float16) and K jittered copies of each
(every candidate score x exp(sigma * z), same seeds for every config). Objective = mean F1 over all of them.
Import: robust.Bench(prompts_text) ; bench.score(ns) -> dict."""
import os
WORK = os.environ.get("SIITEC_WORK", "/home/user/work")          # folder with the picture sets and caches
ORG = os.environ.get("SIITEC_ORG", "/home/user/siitec-hackathon-2026/round1")   # organizer code (siitec_owl.py)
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, json, copy, torch, numpy as np, cv2
sys.path.insert(0, ORG)
import siitec_owl as so, siitec_ui as ui
torch.set_num_threads(4)
W = WORK.rstrip("/") + "/"
CL = json.load(open(W + "siitec_round1_train/labels.json"))["classes"]
def _set(name):
    recs = json.load(open(W + name + "/labels.json"))["images"]
    return recs, [so.read_rgb(W + name + "/images/" + r["file"]) for r in recs]
SETS = {"train": _set("siitec_round1_train"), "rot": _set("siitec_round1_rot")}
CACHES = {("train", "fp32"): "cache.pt", ("rot", "fp32"): "cache_rot.pt", ("train", "fp16"): "cache16.pt", ("rot", "fp16"): "cache16_rot.pt"}
FINDERS = {}
def finder(prec):
    if prec not in FINDERS:
        dt = torch.float16 if prec == "fp16" else torch.float32
        F = so.Finder(device="cpu"); F.dtype = dt; F.model = F.model.to(dt); FINDERS[prec] = F
    return FINDERS[prec]
class Bench:
    def __init__(self, prompts_text, K=12, sigma=0.03, seed=0):
        prompts = ui.parse_prompts(prompts_text, CL)[0]
        self.base = {}
        for (s, prec), cache in CACHES.items():
            recs, _ = SETS[s]
            self.base[(s, prec)] = finder(prec).find(torch.load(W + cache), recs, prompts)
        rng = np.random.default_rng(seed); self.jit = {}
        for key, cd in self.base.items():
            self.jit[key] = []
            for k in range(K):
                self.jit[key].append([[dict(d, score=float(d["score"] * np.exp(sigma * rng.standard_normal()))) for d in ds] for ds in cd])
    def _f1(self, ns, s, cd):
        recs, imgs = SETS[s]
        found = [so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), r["file"]) for im, r, ds in zip(imgs, recs, cd)]
        return so.evaluate(recs, found, CL)[:2]
    def score(self, ns, per_class=False):
        out = {}
        for key in self.base:
            s, prec = key
            out[f"{s}_{prec}"], pc = self._f1(ns, s, self.base[key])
            js = [self._f1(ns, s, cd) for cd in self.jit[key]]
            out[f"{s}_{prec}_noisy"] = float(np.mean([j[0] for j in js]))
            if per_class: out[f"{s}_{prec}_cls"] = {c: float(np.mean([j[1][c]["f1"] for j in js])) for c in CL}
        out["objective"] = float(np.mean([out[f"{s}_{p}_noisy"] for s, p in self.base]))
        return out
if __name__ == "__main__":
    import time
    for P in sys.argv[1:]:
        P = P.rstrip("/") + "/"; t = time.time()
        b = Bench(open(P + "prompts.txt").read())
        ns = {"np": np, "cv2": cv2}; exec(compile(open(P + "script.py").read(), "<s>", "exec"), ns)
        r = b.score(ns)
        print(P, " ".join(f"{k}={v:.4f}" for k, v in r.items()), f"({time.time()-t:.0f}s)", flush=True)

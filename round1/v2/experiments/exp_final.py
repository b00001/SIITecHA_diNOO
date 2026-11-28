import sys, json, torch
from pathlib import Path
import harness as H
from harness import *
which = sys.argv[1]           # "train" or "rot"
if which == "rot":
    top = Path("/home/user/work/siitec_round1_rot")
    H.RECS[:] = json.load(open(top / "labels.json"))["images"]
    H.CACHE = torch.load("/home/user/work/cache_rot.pt")
    H.IMGS[:] = [so.read_rgb(top / "images" / r["file"]) for r in H.RECS]
    RECS_, CACHE_ = H.RECS, H.CACHE
def run(P, label):
    prompts = parse(open(P + "prompts.txt").read())
    cd = so.Finder.find(H.F, H.CACHE, H.RECS, prompts)
    ns = load_script(open(P + "script.py").read())
    memo = {}; om = ns["object_mask"]; ns["object_mask"] = lambda im: memo.setdefault(id(im), om(im))
    s, per = score(run_filter(cd, ns["my_filter"]))
    print(f"{label} [{which}] SCORE {s:.4f}"); report(per)
    return cd, ns, per
run("/home/user/siteckm/round1/", "v1")
cd, ns, per = run("/home/user/siteckm/round1/v2/", "v2")
if len(sys.argv) > 2:
    base = dict(ns["THRESHOLD"]); print("sensitivity (F1 at thr x0.8 / x1.0 / x1.25)")
    for c in CLASSES:
        if c in ("metal_nut_flip",): continue
        row = []
        for m in (0.8, 1.0, 1.25):
            ns["THRESHOLD"].update(base); ns["THRESHOLD"][c] = base[c] * m
            row.append(score(run_filter(cd, ns["my_filter"]))[1][c]["f1"])
        print(f"  {c:22s} " + " / ".join(f"{x:.2f}" for x in row))
    ns["THRESHOLD"].update(base)
    for m in (0.85, 1.18):
        for c in base: ns["THRESHOLD"][c] = base[c] * m
        print(f"  all thresholds x{m}: SCORE {score(run_filter(cd, ns['my_filter']))[0]:.4f}")

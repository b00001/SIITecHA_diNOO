"""Score script folders on a held-out picture set from saved candidates (set_cands.py). Prints the work done and the
errors so a number is never silently partial. usage: python test_set.py SET_FOLDER CANDS.json FOLDER [FOLDER ...]"""
import json, os, sys
import cv2, numpy as np

sys.path.insert(0, os.environ.get("SIITEC_ORG", "C:/Users/zcban/siitec-org"))
import siitec_owl as so

folder, cfile, folders = sys.argv[1], sys.argv[2], sys.argv[3:]
d = json.load(open(os.path.join(folder, "labels.json")))
cands = next(iter(json.load(open(cfile)).values()))
imgs = [cv2.cvtColor(cv2.imread(os.path.join(folder, "images", r["file"])), cv2.COLOR_BGR2RGB) for r in d["images"]]
for f in folders:
    ns = {"np": np, "cv2": cv2}
    exec(compile(open(os.path.join(f, "script.py"), encoding="utf-8").read(), "<script>", "exec"), ns)
    ns["_STORE"] = {}
    found, errs, invented = [], 0, 0
    for r, img in zip(d["images"], imgs):
        ds = cands.get(r["file"], [])
        given = {tuple(round(float(v), 3) for v in x["box"]) for x in ds}
        try:
            out = so.check_detections(ns["my_filter"](img, [dict(x, box=list(x["box"])) for x in ds]), r["file"])
        except Exception:
            errs += 1
            out = []
        invented += sum(tuple(round(float(v), 3) for v in x["box"]) not in given for x in out)
        found.append(out)
    total, per, _ = so.evaluate(d["images"], found, d["classes"])
    low = ", ".join(f"{k.split('_', 1)[1]} {v['f1']:.2f}" for k, v in sorted(per.items(), key=lambda kv: kv[1]["f1"])[:4])
    print(f"{os.path.basename(f.rstrip('/')):12s} score={total:.4f}  pictures {len(found)}/{len(d['images'])} errors {errs} "
          f"invented {invented}  lowest: {low}", flush=True)

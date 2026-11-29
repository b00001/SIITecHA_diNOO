"""Offline simulation of the scratch-line rule on top of DINO-VII v1 (no OWLv2 caches needed: my_filter only needs
the picture and the candidates, which tools/errors.py saved). Uses v1's real kept anchor, the band map with the
dark hole excluded, and optionally the long-baseline refit. Prints scratch F1 and the 11-class score per setting.
usage: python line_sim.py"""
import json, os, sys, itertools
from pathlib import Path
import numpy as np, cv2

W = Path(os.environ.get("SIITEC_WORK", "/home/user/work"))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("SIITEC_ORG", "/c/Users/zcban/siitec-org"))
import siitec_owl as so
import scratch_line as sl

ns = {"np": np, "cv2": cv2}
exec(open(HERE.parent / "script.py", encoding="utf-8").read(), ns)
cands = json.load(open(W / "analysis" / "dino_vii_cands.json"))
SETS = ("siitec_round1_train", "siitec_round1_rot")
CLASSES = json.load(open(W / SETS[0] / "labels.json"))["classes"]

base, info = {}, {}
for st in SETS:
    recs = json.load(open(W / st / "labels.json"))["images"]
    base[st] = []
    for r in recs:
        ds = cands[st].get(r["file"], [])
        img = cv2.cvtColor(cv2.imread(str(W / st / "images" / r["file"])), cv2.COLOR_BGR2RGB)
        out = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in ds])
        base[st].append(out)
        kept = [d for d in out if d["label"] == "metal_nut_scratch"]
        if r["category"] == "metal_nut" and len(kept) == 1:
            h, w = img.shape[:2]
            ev = ns["_rule_evidence"](img, ds, "metal_nut")
            s, m, E = sl.band_map(img)
            line0 = sl.band_line(E, m, kept[0]["box"], s)
            lines = {False: line0, True: sl.refine(E, m, line0) if line0 is not None else None}
            rows = []
            for d in sorted((d for d in ds if d["label"] == "metal_nut_scratch"), key=lambda d: -d["score"]):
                if ns["iou"](d["box"], kept[0]["box"]) >= 0.1 or not ns["_rule_plausible"](d, ev, w, h):
                    continue
                rows.append((d, {k: (None if ln is None else sl.support(E, m, ln, d["box"], s)) for k, ln in lines.items()}))
            info[(st, r["file"])] = rows
    print(st, "v1 score", round(so.evaluate(recs, base[st], CLASSES)[0], 4), flush=True)

thr = ns["THRESHOLD"]["metal_nut_scratch"]
for refine, sup, mult in itertools.product((False, True), (0.10, 0.15, 0.20, 0.25, 0.30), (0.55, 0.65, 0.75)):
    res = []
    for st in SETS:
        recs = json.load(open(W / st / "labels.json"))["images"]
        found = []
        for r, out in zip(recs, base[st]):
            add = next((d for d, sp in info.get((st, r["file"]), [])
                        if d["score"] >= thr * mult and sp[refine] is not None and sp[refine] >= sup), None)
            found.append(out + [add] if add else out)
        total, per, _ = so.evaluate(recs, found, CLASSES)
        res.append(f"{total:.4f} (scratch {per['metal_nut_scratch']['f1']:.3f})")
    print(f"refine={int(refine)} sup={sup:.2f} mult={mult:.2f}  train {res[0]}  rot {res[1]}", flush=True)

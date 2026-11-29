"""Frozen hillclimb harness without the 2.6 GB caches: runs a folder's real my_filter on the saved OWLv2 candidates
(they depend only on prompts.txt, found by its fingerprint) and scores train / rot (float32) and train16 / rot16
(float16, if those candidates exist). Prints the work done and the errors so a number is never silently partial.
usage: python offline_sim.py FOLDER ['NAME=value;NAME2=value' ...]   ('' = as is; specs as in sweep2.py)
  candidates: $SIITEC_WORK/analysis/cands_<prompts sha1[:10]>[_16].json, made by errors.py (H2_FP16=1 for _16)"""
import ast, hashlib, json, os, sys, time, traceback
from pathlib import Path
import numpy as np, cv2

W = Path(os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work"))
sys.path.insert(0, os.environ.get("SIITEC_ORG", "C:/Users/zcban/siitec-org"))
import siitec_owl as so

FOLDER = Path(sys.argv[1])
SPECS = [s.strip() for s in sys.argv[2:]] or [""]
SETS = ("siitec_round1_train", "siitec_round1_rot")
CLASSES = json.load(open(W / SETS[0] / "labels.json"))["classes"]
src = open(FOLDER / "script.py", encoding="utf-8").read()
tag = hashlib.sha1((FOLDER / "prompts.txt").read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:10]
cands = {}
for suf in ("", "_16"):
    f = W / "analysis" / f"cands_{tag}{suf}.json"
    if f.exists():
        cands[suf] = json.load(open(f))
if "" not in cands:
    sys.exit(f"no candidates for these prompts (cands_{tag}.json): run tools/errors.py {FOLDER} first")
recs = {st: json.load(open(W / st / "labels.json"))["images"] for st in SETS}
imgs = {st: [cv2.cvtColor(cv2.imread(str(W / st / "images" / r["file"])), cv2.COLOR_BGR2RGB) for r in recs[st]] for st in SETS}
store = {}


def run(spec, suf):
    ns = {"np": np, "cv2": cv2}
    exec(compile(src, "<script>", "exec"), ns)
    if "_STORE" in ns:
        ns["_STORE"] = store
    for part in filter(None, spec.split(";")):
        k, v = part.split("=", 1)
        ns[k.strip()] = ast.literal_eval(v.strip())
    res, work, errs, invented = {}, 0, 0, 0
    for st in SETS:
        found = []
        for r, img in zip(recs[st], imgs[st]):
            ds = cands[suf][st].get(r["file"], [])
            given = {tuple(round(float(v), 3) for v in d["box"]) for d in ds}
            try:
                out = so.check_detections(ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in ds]), r["file"])
            except Exception:
                errs += 1
                if errs == 1:
                    traceback.print_exc()
                out = []
            invented += sum(tuple(round(float(v), 3) for v in d["box"]) not in given for d in out)
            found.append(out)
            work += 1
        total, per, _ = so.evaluate(recs[st], found, CLASSES)
        res[st] = (total, per)
    return res, work, errs, invented


for spec in SPECS:
    t0 = time.time()
    row, info = [], []
    for suf in [s for s in ("", "_16") if s in cands]:
        res, work, errs, inv = run(spec, suf)
        name = "16" if suf else ""
        row += [f"train{name}={res[SETS[0]][0]:.4f}", f"rot{name}={res[SETS[1]][0]:.4f}"]
        flip = min(res[st][1]["metal_nut_flip"]["f1"] for st in SETS)
        prn = min(res[st][1]["hazelnut_print"]["f1"] for st in SETS)
        info.append(f"{'fp16' if suf else 'fp32'}: pictures {work}/{2 * len(recs[SETS[0]])} errors {errs} "
                    f"invented {inv} flip {flip:.2f} print {prn:.2f}")
    print(f"{spec or '(as is)':55s} {' '.join(row)}  | {' | '.join(info)} | {time.time() - t0:.0f}s", flush=True)

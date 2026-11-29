"""2-fold CV of the tuning procedure, like cv.py, but from the saved OWLv2 candidates (no 2.6 GB caches in RAM).
Same folds, grid, plateau-middle choice and pooled held-out score as cv.py. One speed-up that changes nothing:
a class's F1 only depends on pictures of its own part (detections never cross parts), so each threshold is tuned
on those pictures only.
usage: python offline_cv.py FOLDER ['NAME=value;...']   (candidates as in offline_sim.py; optional overrides)"""
import ast, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, cv2

W = Path(os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work"))
sys.path.insert(0, os.environ.get("SIITEC_ORG", "C:/Users/zcban/siitec-org"))
import siitec_owl as so

FOLDER = Path(sys.argv[1])
SETS = ("siitec_round1_train", "siitec_round1_rot")
CLASSES = json.load(open(W / SETS[0] / "labels.json"))["classes"]
GRID = sorted(set(np.round(np.geomspace(0.005, 0.6, 30), 4)))
src = open(FOLDER / "script.py", encoding="utf-8").read()
tag = hashlib.sha1((FOLDER / "prompts.txt").read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:10]
cands = json.load(open(W / "analysis" / f"cands_{tag}.json"))
recs = {st: json.load(open(W / st / "labels.json"))["images"] for st in SETS}
imgs = {st: [cv2.cvtColor(cv2.imread(str(W / st / "images" / r["file"])), cv2.COLOR_BGR2RGB) for r in recs[st]] for st in SETS}
R0 = recs[SETS[0]]
order = sorted(range(len(R0)), key=lambda i: (R0[i]["category"], R0[i]["boxes"][0]["label"] if R0[i]["boxes"] else "good", R0[i]["file"]))
FOLD = [0] * len(R0)
for j, i in enumerate(order):
    FOLD[i] = j % 2
store = {}


def load():
    ns = {"np": np, "cv2": cv2}
    exec(compile(src, "<script>", "exec"), ns)
    if "_STORE" in ns:
        ns["_STORE"] = store
    for part in filter(None, (sys.argv[2] if len(sys.argv) > 2 else "").split(";")):
        k, v = part.split("=", 1)
        ns[k.strip()] = ast.literal_eval(v.strip())
    return ns


def run_idx(ns, idx):
    out_r, out_f = [], []
    for st in SETS:
        for i in idx:
            r = recs[st][i]
            ds = cands[st].get(r["file"], [])
            out_r.append(r)
            out_f.append(so.check_detections(ns["my_filter"](imgs[st][i], [dict(d, box=list(d["box"])) for d in ds]), r["file"]))
    return out_r, out_f


def tune(ns, idx):
    for c in CLASSES:
        if c in ("metal_nut_flip", "hazelnut_print"):
            continue
        part = so.CLASS_INFO[c][0]
        sub = [i for i in idx if R0[i]["category"] == part]
        base = ns["THRESHOLD"][c]; tt = ns.get("TWO_TIER", {}).get(c); res = []
        for t in GRID:
            ns["THRESHOLD"][c] = t
            if tt:
                ns["TWO_TIER"][c] = (tt[0] * t / base, tt[1])
            r, f = run_idx(ns, sub)
            res.append(so.evaluate(r, f, CLASSES)[1][c]["f1"])
        best = max(res); good = [v >= best - 0.01 for v in res]
        runs, i = [], 0
        while i < len(res):
            if good[i]:
                j = i
                while j + 1 < len(res) and good[j + 1]:
                    j += 1
                runs.append((i, j)); i = j + 1
            else:
                i += 1
        i, j = max(runs, key=lambda r: r[1] - r[0]); t = GRID[(i + j) // 2]
        ns["THRESHOLD"][c] = t
        if tt:
            ns["TWO_TIER"][c] = (tt[0] * t / base, tt[1])


t0 = time.time()
allr, allf = [], []
for k in (0, 1):
    tr = [i for i, f in enumerate(FOLD) if f == k]; te = [i for i, f in enumerate(FOLD) if f != k]
    ns = load(); tune(ns, tr)
    r, f = run_idx(ns, te); allr += r; allf += f
    print(f"  fold {k}: held-out {so.evaluate(r, f, CLASSES)[0]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
s, per, _ = so.evaluate(allr, allf, CLASSES)
print(f"CV={s:.4f}  " + " ".join(f"{c.split('_', 1)[1][:8]}={per[c]['f1']:.2f}" for c in CLASSES) + f"  ({time.time() - t0:.0f}s)")

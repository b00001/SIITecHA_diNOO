"""For each CV half k: tune DINO-VI's thresholds on half k only (cv.tune), then record every picture with those
thresholds. Gives leak-free features for the stacked model's cross-validation.  usage: python extract_fold.py OUT.pkl"""
import sys, copy, pickle
sys.path.insert(0, "/home/user/work")
import h2, cv, siitec_owl as so
P = "/home/user/siteckm/round1/dino_vi_explain/"
src = open(P + "script.py").read(); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
out = {}
for k in (0, 1):
    ns = h2.load_script(src); tr = [i for i, f in enumerate(cv.FOLD) if f == k]; cv.tune(ns, cds, tr)
    rows = []
    for si, (S, cd) in enumerate(zip(h2.SETS, cds)):
        for i, (r, im, ds) in enumerate(zip(S["recs"], S["imgs"], cd)):
            o = so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), r["file"])
            rows.append(dict(set=si, idx=i, file=r["file"], category=r["category"], answers=r["boxes"], out=o,
                             log=copy.deepcopy(ns["_EXPLAIN"][ns["picture_key"](im)]), wh=im.shape[1::-1]))
    out[k] = rows; print("fold", k, "thresholds", {c[:12]: round(v, 4) for c, v in ns["THRESHOLD"].items()}, flush=True)
pickle.dump(out, open(sys.argv[1], "wb"))

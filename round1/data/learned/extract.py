"""Run DINO-VI explain on train + rotated and save, per picture, the record (every OWLv2 box with its values and
DINO-VI's decision), the answers and DINO-VI's output.  usage: [H2_FP16=1] python extract.py OUT.pkl"""
import sys, copy, pickle
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = "/home/user/siteckm/round1/dino_vi_explain/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
rows = []
for si, (S, cd) in enumerate(zip(h2.SETS, cds)):
    for i, (r, im, ds) in enumerate(zip(S["recs"], S["imgs"], cd)):
        out = so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), r["file"])
        log = copy.deepcopy(ns["_EXPLAIN"][ns["picture_key"](im)])
        rows.append(dict(set=si, idx=i, file=r["file"], category=r["category"], answers=r["boxes"], out=out, log=log, wh=im.shape[1::-1]))
pickle.dump(rows, open(sys.argv[1], "wb")); print("pictures", len(rows))

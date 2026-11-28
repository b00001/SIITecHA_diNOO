"""Measure a script folder: train / rotated / pooled F1, per-class F1, and 2-fold cross-validation.
usage: python measure.py FOLDER [--no-cv]"""
import sys, json
sys.path.insert(0, "/home/user/work")
import h2, cv
P = sys.argv[1].rstrip("/") + "/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
(s0, p0), (s1, p1), (sp, pp) = h2.scores(h2.run(ns, cds))
out = dict(train=round(s0, 4), rot=round(s1, 4), pooled=round(sp, 4),
           cls={c: [round(p0[c]["f1"], 3), round(p1[c]["f1"], 3)] for c in h2.CLASSES})
if "--no-cv" not in sys.argv:
    cvs, full, per = cv.cv_score(P, verbose=False)
    out["cv"] = round(cvs, 4); out["cv_cls"] = {c: round(per[c]["f1"], 3) for c in h2.CLASSES}
print(json.dumps(out, ensure_ascii=False, indent=1))

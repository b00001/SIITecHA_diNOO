"""Remaining errors: which happen on both the upright and the rotated copy of a picture (not caused by rotation)?"""
import sys
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = sys.argv[1].rstrip("/") + "/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
fd = h2.run(ns, cds)
def errs(si):
    out = set()
    for r, f in zip(h2.SETS[si]["recs"], fd[si]):
        for c in h2.CLASSES:
            fc = [d for d in f if d["label"] == c]; gc = [g for g in r["boxes"] if g["label"] == c]
            fh, ah = so.match(fc, gc)
            out |= {(r["file"], c, "FP", i) for i in range(len(fh) - sum(fh))} | {(r["file"], c, "FN", i) for i in range(len(ah) - sum(ah))}
    return out
e0, e1 = errs(0), errs(1)
print(f"errors upright {len(e0)} · rotated {len(e1)} · on both {len(e0 & e1)} · rotated only {len(e1 - e0)} · upright only {len(e0 - e1)}")
for x in sorted(e1 - e0): print("  rotated only", x)

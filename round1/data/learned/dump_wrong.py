"""Explain lines of every wrongly checked picture, train (set0) and rotated (set1)."""
import sys, io, contextlib
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = sys.argv[1].rstrip("/") + "/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
for si, (S, cd) in enumerate(zip(h2.SETS, cds)):
    for r, im, ds in zip(S["recs"], S["imgs"], cd):
        f = so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), r["file"])
        for text, _, _ in ns["explain_lines"](im, f, r["boxes"]):
            print(f"set{si} {r['file'][6:10]} {r['category'][:6]:6s} {text}")

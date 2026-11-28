import sys
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = "/home/user/siteckm/round1/v6/"
S = h2.SETS[0]; ns = h2.load_script(open(P + "script.py").read())
cd = h2.F.find(S["cache"], S["recs"], h2.parse(open(P + "prompts.txt").read()))
def ev():
    f = [so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), r["file"]) for im, r, ds in zip(S["imgs"], S["recs"], cd)]
    s, per, _ = so.evaluate(S["recs"], f, h2.CLASSES); return s, per
s0, p0 = ev(); print("base", round(s0, 4))
for parts in (("bottle",), ("hazelnut",), ("metal_nut",)):
    ns["ONE_CLASS_PARTS"] = parts; s, p = ev(); print("one-class", parts, round(s, 4))
ns["ONE_CLASS_PARTS"] = ()
for lo in (0.05, 0.08, 0.1, 0.15):
    for hi in (0.12, 0.18, 0.25, 0.35):
        ns["SIZE_RELABEL"] = (lo, hi); s, p = ev()
        if s > s0: print("relabel", (lo, hi), round(s, 4), "large", round(p["bottle_broken_large"]["f1"], 2), "small", round(p["bottle_broken_small"]["f1"], 2))
ns["SIZE_RELABEL"] = None
for sc in (0.1, 0.2, 0.3, 0.4):
    for mx in (0.05, 0.1, 0.2, 0.4):
        ns["HOLE_GROW"] = (sc, mx); s, p = ev()
        if s > s0: print("hole_grow", (sc, mx), round(s, 4), "hole", round(p["hazelnut_hole"]["f1"], 2), "crack", round(p["hazelnut_crack"]["f1"], 2))

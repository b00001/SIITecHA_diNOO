import sys
sys.path.insert(0, "/home/user/work")
import h2, numpy as np
P = "/home/user/siteckm/round1/v7/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
# 1) does the mask fire? count candidate boxes (above 0.5 x threshold) that sit on the cap
S = h2.SETS[0]; tot = on = 0
for r, im, ds in zip(S["recs"], S["imgs"], cds[0]):
    if r["category"] != "hazelnut": continue
    cap = ns["cap_mask"](im, *ns["CAP_PARAMS"])
    for d in ds:
        if d["label"] in ("hazelnut_crack", "hazelnut_cut", "hazelnut_hole") and d["score"] >= 0.5 * ns["THRESHOLD"][d["label"]]:
            tot += 1; on += ns["box_frac"](cap, d["box"], r["width"], r["height"]) > 0.5
print(f"hazelnut candidates >= 0.5 x threshold: {tot}, on the cap: {on}", flush=True)
def ev(): return h2.scores(h2.run(ns, cds))
H = ["hazelnut_crack", "hazelnut_cut", "hazelnut_hole"]; base = {c: ns["THRESHOLD"][c] for c in H}
for cap_on in (False, True):
    ns["CAP_CLASSES"] = tuple(H) if cap_on else ()
    for c in H:
        row = []
        for m in (0.5, 0.65, 0.8, 1.0):
            ns["THRESHOLD"].update(base); ns["THRESHOLD"][c] = base[c] * m
            (a, pa), (b, pb), (sp, pp) = ev(); row.append(f"x{m}: {pp[c]['f1']:.2f} fp{pp[c]['fp']} pool={sp:.4f}")
        ns["THRESHOLD"].update(base)
        print(("CAP ON " if cap_on else "cap off"), f"{c[9:]:6s}", " | ".join(row), flush=True)

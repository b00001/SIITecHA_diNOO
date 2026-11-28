import sys, json
sys.path.insert(0, "/home/user/work")
import h2
R = "/home/user/siteckm/round1/v7/"
src = open(R + "script.py").read(); cd = h2.cands(h2.parse(open(R + "prompts.txt").read()))
out = {}
for m in (0.85, 1.0, 1.18):
    ns = h2.load_script(src)
    for c in list(ns["THRESHOLD"]):
        if c in ("metal_nut_flip", "hazelnut_print"): continue
        ns["THRESHOLD"][c] *= m
        if c in ns["TWO_TIER"]: lo, a = ns["TWO_TIER"][c]; ns["TWO_TIER"][c] = (lo * m, a)
    (s0, _), (s1, _), (sp, _) = h2.scores(h2.run(ns, cd))
    out[m] = [round(s0, 4), round(s1, 4), round(sp, 4)]; print(m, out[m], flush=True)
json.dump(out, open(sys.argv[1], "w"))

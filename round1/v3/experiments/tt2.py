import sys
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v3/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
c = sys.argv[1]; los = [float(x) for x in sys.argv[2].split(",")]; ams = [float(x) for x in sys.argv[3].split(",")]
orig = ns["TWO_TIER"].get(c); res = []
for lo in los:
    for am in ams:
        ns["TWO_TIER"][c] = (lo, am)
        (a, pa), (b, pb), (sp, pp) = h2.scores(h2.run(ns, cds)); v = pp[c]
        res.append((round(v["f1"], 3), lo, am, round(pa[c]["f1"], 2), round(pb[c]["f1"], 2), v["tp"], v["fp"], round(sp, 4)))
print("orig", orig)
for r in sorted(res, reverse=True)[:10]: print("  ", r)

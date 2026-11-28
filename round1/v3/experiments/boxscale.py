import sys
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v3/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
c = sys.argv[1]; ths = [float(x) for x in sys.argv[2].split(",")]; t0 = ns["THRESHOLD"][c]; res = []
for k in (1.0, 1.3, 1.6, 2.0, 2.5):
    for t in ths:
        ns["BOX_SCALE"][c] = k; ns["THRESHOLD"][c] = t
        (a, pa), (b, pb), (sp, pp) = h2.scores(h2.run(ns, cds)); v = pp[c]
        res.append((round(v["f1"], 3), k, t, round(pa[c]["f1"], 2), round(pb[c]["f1"], 2), v["tp"], v["fp"], round(sp, 4)))
for r in sorted(res, reverse=True)[:8]: print(r)
print("k=1 at current thr:", [r for r in res if r[1] == 1.0 and abs(r[2] - t0) < 1e-9])

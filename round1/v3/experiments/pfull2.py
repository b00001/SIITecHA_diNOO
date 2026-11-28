import sys
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v3/"
src = open(P + "script.py").read(); base_prompts = h2.parse(open(P + "prompts.txt").read())
C = {
 "bottle_broken_small": ["a chipped glass edge", "a crack in glass", "a small piece of broken glass", "a bright glass fragment", "a chipped rim",
     "a broken rim of a glass bottle", "a small chip on a glass rim", "shiny broken glass", "a glass splinter", "a cracked glass edge",
     "a missing chip of glass", "a jagged glass edge"],
 "hazelnut_crack": ["a hole in a shell", "a split shell", "a cracked open shell", "a large hole in a nut", "a broken open hazelnut",
     "a gap in a shell", "a shell with a big crack", "an opening in a shell", "a cavity", "a broken area of a shell"],
 "metal_nut_scratch": ["a scraped mark on a metal surface", "scratch marks on metal", "a scraped surface", "a scuffed metal surface",
     "a scraped area", "abrasion marks", "a dark scraped mark", "a rubbed mark on metal", "a worn scratch", "a long dark scratch"],
 "metal_nut_bent": ["a deformed tab", "a crooked tab", "a bent tab", "a misshapen tab", "a deformed metal tab", "a folded tab",
     "a deformed edge", "a deformed corner", "a warped tab", "a dented tab"],
}
for c in sys.argv[1].split(","):
    t0 = h2.load_script(src)["THRESHOLD"][c]; res = []
    for p in C[c]:
        pr = dict(base_prompts); pr[c] = [p]; cds = h2.cands(pr); ns = h2.load_script(src); tt = ns["TWO_TIER"].get(c)
        for m in (0.5, 0.65, 0.8, 0.9, 1.0, 1.12, 1.25, 1.5, 2.0, 3.0):
            ns["THRESHOLD"][c] = t0 * m
            if tt: ns["TWO_TIER"][c] = (tt[0] * m, tt[1])
            (a, pa), (b, pb), (sp, pp) = h2.scores(h2.run(ns, cds))
            res.append((round(pp[c]["f1"], 3), p, round(t0 * m, 4), round(pa[c]["f1"], 2), round(pb[c]["f1"], 2), round(sp, 4)))
    res.sort(reverse=True); cur = [r for r in res if r[1] == C[c][0] and abs(r[2] - t0) < 1e-6]
    print(c, "current:", cur); [print("   ", r) for r in res[:6]]

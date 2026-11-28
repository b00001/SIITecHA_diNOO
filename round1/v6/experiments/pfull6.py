import sys, itertools
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = "/home/user/siteckm/round1/v6/"
S = h2.SETS[0]; src = open(P + "script.py").read(); base_prompts = h2.parse(open(P + "prompts.txt").read())
def ev(ns, cd):
    f = [so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), r["file"]) for im, r, ds in zip(S["imgs"], S["recs"], cd)]
    s, per, _ = so.evaluate(S["recs"], f, h2.CLASSES); return s, per
C = {
 "bottle_broken_small": ["a chipped glass edge", "a crack in glass", "a small piece of broken glass", "a bright glass fragment", "a cracked glass edge",
     "a jagged glass edge", "a glass shard", "broken glass", "a chip", "a white glass chip", "a shiny broken edge", "a damaged rim", "a notch in the rim"],
 "metal_nut_scratch": ["a rubbed mark on metal", "a scraped mark on a metal surface", "scratch marks on metal", "a scratch", "a dark scratch",
     "a long scratch", "a scraped surface", "a scuffed metal surface", "abrasion marks", "a worn mark", "a streak", "a scratched tab"],
 "hazelnut_hole": ["a drilled hole", "a dark round hole", "a round hole", "a bore hole", "a hole", "a small hole", "a puncture hole", "a worm hole",
     "a hole with cracks", "a damaged hole", "a burrow hole", "a dark pit"],
 "hazelnut_crack": ["a hole in a shell", "a split shell", "an opening in a shell", "a cracked open shell", "a large hole in a nut", "a broken area of a shell",
     "a gap in a shell", "a broken nut shell", "a cracked shell"],
 "metal_nut_bent": ["a deformed tab", "a folded tab", "a dented tab", "a crooked tab", "a bent tab", "a deformed metal tab", "a misshapen tab", "a damaged tab"],
}
for c in sys.argv[1].split(","):
    ns0 = h2.load_script(src); t0 = ns0["THRESHOLD"][c]; tt0 = ns0["TWO_TIER"].get(c)
    def trial(plist):
        pr = dict(base_prompts); pr[c] = plist; cd = h2.F.find(S["cache"], S["recs"], pr); out = []
        for m in (0.5, 0.65, 0.8, 0.9, 1.0, 1.12, 1.25, 1.5, 2.0, 3.0, 4.0):
            ns = h2.load_script(src); ns["THRESHOLD"][c] = t0 * m
            if tt0: ns["TWO_TIER"][c] = (tt0[0] * m, tt0[1])
            s, per = ev(ns, cd); out.append((round(s, 4), round(per[c]["f1"], 3), round(t0 * m, 4)))
        return max(out)
    singles = sorted(((trial([p]), p) for p in C[c]), reverse=True)
    print(c, "current prompt:", base_prompts[c]); [print("   ", r, p) for r, p in singles[:5]]
    top = [p for _, p in singles[:4]]
    pairs = sorted(((trial(list(q)), q) for q in itertools.combinations(top, 2)), reverse=True)
    [print("   pair", r, q) for r, q in pairs[:3]]

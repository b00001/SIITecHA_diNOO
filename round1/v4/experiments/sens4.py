import sys
sys.path.insert(0, "/home/user/work")
import h2
for P in ("/home/user/siteckm/round1/v3/", "/home/user/siteckm/round1/v4/"):
    ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
    base = dict(ns["THRESHOLD"]); tt = dict(ns.get("TWO_TIER", {}))
    row = []
    for m in (0.85, 1.0, 1.18):
        for c in base:
            if c != "metal_nut_flip": ns["THRESHOLD"][c] = base[c] * m
        for c, (lo, a) in tt.items(): ns["TWO_TIER"][c] = (lo * m, a)
        (a, _), (b, _), (sp, _) = h2.scores(h2.run(ns, cds)); row.append(f"x{m}: {sp:.4f} ({a:.3f}/{b:.3f})")
    print(P.split("/")[-2], " | ".join(row), flush=True)

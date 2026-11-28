import sys
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v4/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
(a0, pa0), (b0, pb0), (s0, p0) = h2.scores(h2.run(ns, cds))
for c in h2.CLASSES:
    if c in ("metal_nut_flip", "hazelnut_print") or ns["TOP_K"].get(c, 1) != 1: continue
    row = [f"base {p0[c]['f1']:.2f}({pa0[c]['f1']:.2f}/{pb0[c]['f1']:.2f})"]
    for al in (0.3, 0.5, 0.7, 0.85):
        ns["RERANK"] = {c: al}; (a, pa), (b, pb), (sp, pp) = h2.scores(h2.run(ns, cds))
        row.append(f"a{al}: {pp[c]['f1']:.2f}({pa[c]['f1']:.2f}/{pb[c]['f1']:.2f}) pool={sp:.4f}")
    ns["RERANK"] = {}; print(f"{c:22s}", " | ".join(row), flush=True)

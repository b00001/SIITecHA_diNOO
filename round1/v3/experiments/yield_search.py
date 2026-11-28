import sys, copy, itertools
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v3/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
def pooled(): return h2.scores(h2.run(ns, cds))[2][0]
cur = pooled(); print("start", round(cur, 4), dict(ns["YIELD_TO"]), flush=True)
parts = {"bottle": ["bottle_broken_large", "bottle_broken_small", "bottle_contamination"],
         "hazelnut": ["hazelnut_crack", "hazelnut_cut", "hazelnut_hole", "hazelnut_print"],
         "metal_nut": ["metal_nut_bent", "metal_nut_color", "metal_nut_scratch"]}
pairs = [(w, s) for cl in parts.values() for w, s in itertools.permutations(cl, 2) if w != "hazelnut_print"]
for it in range(3):
    best = (cur, None)
    for w, s in pairs:
        Y = ns["YIELD_TO"]; saved = copy.deepcopy(Y)
        lst = Y.setdefault(w, [])
        if s in lst: lst.remove(s); op = "remove"
        else: lst.append(s); op = "add"
        # forbid cycles: strong must not yield to weak
        if op == "add" and w in Y.get(s, []): ns["YIELD_TO"] = saved; continue
        v = pooled()
        if v > best[0] + 0.002: best = (v, (op, w, s))
        ns["YIELD_TO"].clear(); ns["YIELD_TO"].update(saved)
    if best[1] is None: break
    op, w, s = best[1]; lst = ns["YIELD_TO"].setdefault(w, [])
    (lst.remove(s) if op == "remove" else lst.append(s)); cur = best[0]
    print("step", it + 1, best[1], round(cur, 4), flush=True)
print("final", {k: v for k, v in ns["YIELD_TO"].items() if v})

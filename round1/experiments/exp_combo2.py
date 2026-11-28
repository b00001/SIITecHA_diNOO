from lib2 import *
tests = {
 "bottle_contamination": [["a foreign object"], ["a foreign object", "a dark object"], ["a foreign object", "a white thread"],
                          ["a foreign object", "a dark object", "a white thread"]],
 "metal_nut_scratch": [["scratch marks on metal"], ["scratch marks on metal", "a scratch"], ["scratch marks on metal", "a dark scratch"]],
}
for c, ls in tests.items():
    for ps in ls:
        pr = dict(base); pr[c] = ps
        print(c, best_f1(pr, c), ps, flush=True)
# shared negatives per part (apply to all classes of that part): report the mean F1 of the part
for part, negs in {"hazelnut": ["a whole hazelnut", "a smooth hazelnut shell"], "metal_nut": ["a clean metal surface"], "bottle": ["a clean bottle"]}.items():
    for n in negs:
        pr = {c: list(v) for c, v in base.items()}
        first = [c for c in CLASSES if c.startswith(part)][0]
        pr[first] = pr[first] + ["- " + n]
        s, per = score(run_filter(candidates(pr), ns["my_filter"]))
        s0, per0 = score(run_filter(candidates(base), ns["my_filter"]))
        print("NEG", part, n, round(s0,4), "->", round(s,4))

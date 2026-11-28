"""Train-only greedy coordinate search over every per-class knob of the script (v6 = max train score)."""
import sys, copy, json
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = sys.argv[1]; rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
S = h2.SETS[0]
ns = h2.load_script(open(P + "script.py").read())
prompts = h2.parse(open(P + "prompts.txt").read())
cd = h2.F.find(S["cache"], S["recs"], prompts)
def ev():
    f = [so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), r["file"]) for im, r, ds in zip(S["imgs"], S["recs"], cd)]
    s, per, _ = so.evaluate(S["recs"], f, h2.CLASSES); return s, per
cur, per = ev(); print("start train", round(cur, 4), flush=True)
OWL = [c for c in h2.CLASSES if c not in ("metal_nut_flip", "hazelnut_print")]
def knobs(c):
    t = ns["THRESHOLD"][c]
    for m in (0.7, 0.8, 0.9, 0.95, 1.05, 1.1, 1.2, 1.35):
        yield f"thr x{m}", ("THRESHOLD", c, t * m)
    tt = ns["TWO_TIER"].get(c)
    for lo in (0.3, 0.5, 0.7, 0.85):
        for am in (3, 4, 6, 8, 11, 15):
            yield f"two_tier ({lo}t,{am})", ("TWO_TIER", c, (t * lo, am))
    if tt: yield "two_tier off", ("TWO_TIER", c, None)
    for b in (0.8, 0.9, 1.1, 1.2, 1.4, 1.6):
        yield f"box_scale {b}", ("BOX_SCALE", c, b)
    for k in (1, 2, 3):
        yield f"top_k {k}", ("TOP_K", c, k)
    for sm in (1.0, 1.3, 2.0):
        yield f"second_mult {sm}", ("SECOND_MULT", c, sm)
    lo0, hi0 = ns["SIZE_RANGE"].get(c, (ns["MIN_SIZE"], ns["MAX_SIZE"]))
    for lo in (0.0005, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05):
        yield f"size_lo {lo}", ("SIZE_RANGE", c, (lo, hi0))
    for hi in (0.2, 0.3, 0.5, 0.9):
        yield f"size_hi {hi}", ("SIZE_RANGE", c, (lo0, hi))
    rl, rh = ns["RADIUS"].get(c, (0, 1))
    for lo in (0, 0.06, 0.12, 0.18, 0.24):
        yield f"rad_lo {lo}", ("RADIUS", c, (lo, rh))
    for hi in (0.35, 0.42, 0.5, 1.0):
        yield f"rad_hi {hi}", ("RADIUS", c, (rl, hi))
    for wi in (0.0, 0.1, 0.2):
        for wm in (0.3, 0.5, 0.7):
            yield f"wbf ({wi},{wm})", ("WBF", c, (wi, wm))
def apply(kind, c, v):
    if kind == "WBF":
        wc = set(ns["WBF_CLASSES"]); wc.add(c); ns["WBF_CLASSES"] = tuple(wc)
        ns.setdefault("WBF_PER", {})[c] = v; return
    d = ns[kind]
    if v is None: d.pop(c, None)
    else: d[c] = v
def snapshot():
    return {k: copy.deepcopy(ns[k]) for k in ("THRESHOLD", "TWO_TIER", "BOX_SCALE", "TOP_K", "SECOND_MULT", "SIZE_RANGE", "RADIUS", "WBF_CLASSES")} | {"WBF_PER": copy.deepcopy(ns.get("WBF_PER", {}))}
def restore(sn):
    for k, v in sn.items():
        if isinstance(ns.get(k), dict): ns[k].clear(); ns[k].update(v)
        else: ns[k] = v
log = []
for rnd in range(rounds):
    changed = False
    for c in OWL:
        best = (cur, None, None)
        for name, (kind, cc, v) in list(knobs(c)):
            sn = snapshot(); apply(kind, cc, v); s, _ = ev(); restore(sn)
            if s > best[0] + 1e-9: best = (s, name, (kind, cc, v))
        if best[1] and best[0] >= cur + 0.0005:
            apply(*best[2]); cur = best[0]; changed = True
            log.append((rnd + 1, c, best[1], round(cur, 4))); print("  ", rnd + 1, c, best[1], round(cur, 4), flush=True)
    print("round", rnd + 1, "train", round(cur, 4), flush=True)
    if not changed: break
sn = snapshot()
json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in sn.items()}, open("/home/user/work/opt6_state.json", "w"), indent=1, default=list)
print("LOG", log)

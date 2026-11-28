"""Prove the cleaned script gives exactly the same answers as v7.
usage: python check_same.py OLD_script.py NEW_script.py prompts.txt
Runs both the way the Colab UI does (exec in a namespace holding only np and cv2) on the training set and its
rotated/mirrored copy, and compares every returned box (label, score, box, and order)."""
import sys, time, numpy as np, cv2
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so

OLD, NEW = open(sys.argv[1]).read(), open(sys.argv[2]).read()
cds = h2.cands(h2.parse(open(sys.argv[3]).read()))

def load(src):
    ns = {"np": np, "cv2": cv2}
    exec(compile(src, "<script>", "exec"), ns)
    return ns

def clear_cache():
    cv2.__dict__.setdefault("_siitec_team_cache", {}).clear()

def run(ns):
    return h2.run(ns, cds)                 # my_filter on every picture + organizer's check_detections

# 1) same answers, picture by picture, on 356 pictures (fresh cache for each script)
clear_cache(); t = time.time(); old = run(load(OLD)); t_old = time.time() - t
clear_cache(); t = time.time(); new = run(load(NEW)); t_new = time.time() - t
new_cached = run(load(NEW))                # second Run: answers come from the cache
flat_old = [x for s in old for x in s]; flat_new = [x for s in new for x in s]; flat_cached = [x for s in new_cached for x in s]
same = sum(a == b for a, b in zip(flat_old, flat_new))
print(f"pictures: {len(flat_old)} · identical answers (label, score, box, order): {same}")
print(f"cached second run identical to first: {sum(a == b for a, b in zip(flat_new, flat_cached))}/{len(flat_new)}")
print(f"boxes returned: old {sum(map(len, flat_old))} · new {sum(map(len, flat_new))}")
for name, res in (("old", old), ("new", new)):
    (s0, _), (s1, _), (sp, _) = h2.scores(res)
    print(f"{name}: train={s0:.4f} rot={s1:.4f} pooled={sp:.4f}")
print(f"time over 356 pictures, empty cache: old {t_old:.1f}s · new {t_new:.1f}s")

# 2) Colab-like timing on the training set: first Run (empty cache) and second Run
S = h2.SETS[0]
for name, src in (("old", OLD), ("new", NEW)):
    clear_cache()
    for k in (1, 2):
        ns = load(src); t = time.time()
        for im, ds in zip(S["imgs"], cds[0]):
            ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds])
        print(f"{name} Run {k} on 178 training pictures: {time.time() - t:.1f}s")

# 3) my_draw gives the same picture
ns_o, ns_n = load(OLD), load(NEW); diff = 0
for im, r, f in list(zip(S["imgs"], S["recs"], old[0]))[:40]:
    diff += not np.array_equal(ns_o["my_draw"](im, f, r["boxes"]), ns_n["my_draw"](im, f, r["boxes"]))
print(f"my_draw: {40 - diff}/40 pictures pixel-identical")

# 4) pictures where no object can be found (all black / flat grey / noise) with real candidate lists
first = {}
for r, ds in zip(S["recs"], cds[0]):
    first.setdefault(r["category"], ds)
rng = np.random.default_rng(0)
odd = {"black": np.zeros((700, 700, 3), np.uint8), "grey": np.full((700, 700, 3), 128, np.uint8),
       "noise": rng.integers(0, 256, (700, 700, 3), dtype=np.uint8)}
for part, ds in first.items():
    for oname, im in odd.items():
        row = []
        for name, ns in (("old", ns_o), ("new", ns_n)):
            clear_cache()
            try:
                out = ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds])
                so.check_detections(out, "x"); row.append(f"{name}: {len(out)} boxes")
            except Exception as e:
                row.append(f"{name}: CRASH {type(e).__name__}")
        print(f"  {part:9s} {oname:5s} | " + " | ".join(row))
print(f"  no candidates at all | old: {len(ns_o['my_filter'](S['imgs'][0], []))} boxes | new: {len(ns_n['my_filter'](S['imgs'][0], []))} boxes")

# 5) the cache notices an edited default value
def sig(src):
    ns = load(src); return ns["_code_sig"]()
for name, src in (("old", OLD), ("new", NEW)):
    edited = src.replace("def dark_map(image, delta, size=256):", "def dark_map(image, delta, size=128):")
    print(f"{name}: editing dark_map's default size changes the cache key: {sig(src) != sig(edited)}")

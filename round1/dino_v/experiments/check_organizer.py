"""Run DINO-V exactly the way the organizer's Colab does (siitec_owl.apply_filter + evaluate) on the training set:
first Run (empty cache) and second Run, plus the score; also checks prompts.txt parses without errors,
and pictures where no object can be found do not crash my_filter.
usage: python check_organizer.py FOLDER"""
import sys, time, json, numpy as np, cv2
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so, siitec_ui as ui
P = sys.argv[1].rstrip("/") + "/"
src, ptxt = open(P + "script.py").read(), open(P + "prompts.txt").read()
prompts, errors = ui.parse_prompts(ptxt, h2.CLASSES)
print("prompts parse errors:", errors or "none", "· classes with prompts:", sum(bool(v) for v in prompts.values()))
S = h2.SETS[0]; cd = h2.cands(prompts)[0]
cv2.__dict__.setdefault("_siitec_team_cache", {}).clear()
for k in (1, 2):
    ns = h2.load_script(src); t = time.time()
    found = [so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), r["file"])
             for im, r, ds in zip(S["imgs"], S["recs"], cd)]
    dt = time.time() - t; s, per, _ = so.evaluate(S["recs"], found, h2.CLASSES)
    print(f"Run {k}: {dt:.1f}s · training score {s:.4f}")
first = {}
for r, ds in zip(S["recs"], cd): first.setdefault(r["category"], ds)
rng = np.random.default_rng(0)
odd = {"black": np.zeros((700, 700, 3), np.uint8), "grey": np.full((700, 700, 3), 128, np.uint8),
       "noise": rng.integers(0, 256, (700, 700, 3), dtype=np.uint8)}
ns = h2.load_script(src); bad = 0
for part, ds in first.items():
    for name, im in odd.items():
        try: so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), "x")
        except Exception as e: bad += 1; print("CRASH", part, name, e)
print("odd pictures:", "no crash" if not bad else f"{bad} crashes")

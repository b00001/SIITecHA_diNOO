import time, sys
sys.path.insert(0, "/home/user/work")
from harness import *
P = "/home/user/siteckm/round1/v3/"
cd = candidates(parse(open(P + "prompts.txt").read()))
for i in range(2):
    ns = load_script(open(P + "script.py").read())
    t = time.time(); found = so.apply_filter(ns["my_filter"], FOLDER, RECS, cd); dt = time.time() - t
    print(f"run {i+1}: {dt:.1f}s  score={score(found)[0]:.4f}")
import cv2
ns = load_script(open(P + "script.py").read())
for part, idx in (("metal_nut", [i for i, r in enumerate(RECS) if r["category"] == "metal_nut"][:5]), ("bottle", [i for i, r in enumerate(RECS) if r["category"] == "bottle"][:5]), ("hazelnut", [i for i, r in enumerate(RECS) if r["category"] == "hazelnut"][:5])):
    t = time.time()
    for i in idx: ns["_anomaly256"](IMGS[i], part)
    print(part, f"{(time.time()-t)/len(idx)*1000:.0f} ms/img anomaly")

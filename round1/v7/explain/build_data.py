"""Merge the trace with the Thai explanations into page/trace.json."""
import json, collections, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from explain_text import GROUPS, EXPL
D = json.load(open("trace_data.json"))
assert set(EXPL) == set(D["funcs"]), (set(D["funcs"]) - set(EXPL), set(EXPL) - set(D["funcs"]))
callers = collections.defaultdict(set)
for f, per in D["calls"].items():
    for smp, c in per.items():
        for st in c["steps"]:
            for g in list(st["calls"]) + list(st.get("skipCalls", {})):
                callers[g].add(f)
PREF = {"my_filter": "bent", "my_draw": "crack", "is_flipped": "flip", "_flip_info": "flip", "object_mask": "flip",
        "nut_texture": "flip", "_colour": "color", "colour_pixels": "color", "colour_in_box": "color", "find_colour": "color",
        "_shell": "print", "shell_mask": "print", "_print": "print", "find_print": "print", "dark_map": "crack",
        "cap_mask": "crack", "hazelnut_anomaly": "crack", "_anomaly256": "bent", "nut_anomaly": "bent",
        "bottle_anomaly": "small", "_refine_center": "bent", "cost": "bent", "_rot": "bent", "silhouette_blobs": "bent",
        "iou": "crack", "box_mean": "crack", "box_anomaly": "bent", "box_frac": "crack", "wbf_refine": "crack",
        "_arbitrated": "bent", "cached": "bent", "_code_sig": "bent", "_code_hash": "bent"}
for f, e in EXPL.items():
    D["funcs"][f].update(e)
    D["funcs"][f]["lines"] = {str(k): v for k, v in e["lines"].items()}
    D["funcs"][f]["callers"] = sorted(callers.get(f, []))
    pref = PREF.get(f)
    D["funcs"][f]["pref"] = pref if pref in D["calls"][f] else next(iter(D["calls"][f]))
D["groups"] = [{"id": g, "name": n, "note": t} for g, n, t in GROUPS]
D["sampleNames"] = {"bent": "น็อตขางอ", "color": "น็อตสีเปื้อน", "flip": "น็อตคว่ำ", "crack": "เฮเซลนัทแตก",
                     "print": "เฮเซลนัทมีตัวพิมพ์", "good": "เฮเซลนัทปกติ", "small": "ขวดปากบิ่นเล็ก"}
os.makedirs("page", exist_ok=True)
json.dump(D, open("page/trace.json", "w"), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
print("ok", os.path.getsize("page/trace.json"), "bytes;", len(D["funcs"]), "functions")

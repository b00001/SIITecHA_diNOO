import sys, json
sys.path.insert(0, "/home/user/work")
import h2
ns = h2.load_script(open("/home/user/siteckm/round1/v7/script.py").read())
D = json.load(open("/home/user/media/detections_all_versions.json"))
S = h2.SETS[0]; caps = {}
for r, im in zip(S["recs"], S["imgs"]):
    if r["category"] == "hazelnut": caps[r["file"]] = ns["cap_mask"](im, *ns["CAP_PARAMS"])
print("version   hazelnut FP | FP on rough cap | TP on cap (would be lost)")
for v, data in D.items():
    fp = fpc = tpc = 0
    for rec in data["images"]:
        if rec["category"] != "hazelnut": continue
        cap = caps[rec["file"]]; W = H = None
        from PIL import Image
        for d, hit in zip(rec["found"], rec["found_hit"]):
            if d["label"] == "hazelnut_print": continue
            on = ns["box_frac"](cap, d["box"], 1, 1) if False else None
            w = h = {"hazelnut": None}.get("x")
            W = H = __import__("json") and None
            wid = S["recs"][[x["file"] for x in S["recs"]].index(rec["file"])]["width"]
            on = ns["box_frac"](cap, d["box"], wid, wid) > 0.5
            if not hit: fp += 1; fpc += on
            else: tpc += on
    print(f"{v:12s} {fp:5d}      | {fpc:5d}           | {tpc}")

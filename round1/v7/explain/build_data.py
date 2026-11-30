"""Merge the trace with the Thai explanations into <page>/trace.json (page folder from walk_config: WALK=vii / viii)."""
import json, collections, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib
from walk_config import C
_ex = importlib.import_module(C["explain"])
GROUPS, EXPL = _ex.GROUPS, _ex.EXPL
D = json.load(open(C["trace_data"], encoding="utf-8"))
assert set(EXPL) == set(D["funcs"]), (set(D["funcs"]) - set(EXPL), set(EXPL) - set(D["funcs"]))
callers = collections.defaultdict(set)
for f, per in D["calls"].items():
    for smp, c in per.items():
        for st in c["steps"]:
            for g in list(st["calls"]) + list(st.get("skipCalls", {})):
                callers[g].add(f)
PREF = {"my_filter": "bent", "my_draw": "crack", "is_flipped": "flip", "_flip_info": "flip", "object_mask": "flip",
        "nut_texture": "flip", "_colour": "color", "colour_pixels": "color", "colour_in_box": "color",
        "shell_mask": "print", "_print": "print", "find_print": "print", "dark_map": "crack",
        "cap_mask": "crack", "hazelnut_anomaly": "crack", "_anomaly256": "bent", "nut_anomaly": "bent",
        "bottle_anomaly": "small", "_refine_center": "bent", "cost": "bent", "_rot": "bent", "silhouette_blobs": "bent",
        "iou": "crack", "box_mean": "crack", "box_anomaly": "bent", "wbf_refine": "crack", "cached": "bent",
        "_code_sig": "bent", "_code_hash": "bent", "_rule_evidence": "bent", "_rule_need": "color", "_rule_plausible": "bent",
        "_rule_bent_evidence": "bent", "_rule_arbitrate": "small", "_rule_finish": "crack", "_touches": "bent",
        "part_of": "bent", "_shrink": "bent", "_otsu": "flip", "_fill_largest": "flip", "_centroid": "bent", "_box_region": "crack",
        "pick_owl": "flip", "hole_spots": "hole", "_has_hole_spot": "hole", "_rule_hole_suppresses_crack": "hole",
        "_rule_drop_containers": "scratch",
        "_band_map": "line", "_band_region": "line", "band_line": "line", "band_refine": "line", "line_support": "line",
        "_rule_scratch_line": "line", "_bottle_polar": "polar", "polar_z": "polar", "_rule_polar_fallback": "polar",
        "local_dark_map": "fissure", "dark_ink_mask": "ink", "_expand_box": "ink",
        "nut_stain_bbox": "stain", "_rule_stain_rescue": "stain", "_bottle_polar_lab": "amber", "bottle_amber_gap": "amber",
        "_pad_circular_mask": "shatter", "_box_angle_bins": "shatter", "_rule_amber_prune": "shatter",
        "bottle_shoulder_bridge": "shoulder", "_rule_has_shoulder_bridge": "shoulder", "_rule_shoulder_bridge": "shoulder",
        "nut_exterior_map": "notch", "_rule_bent_exterior_fallback": "notch", "ok": "notch",
        "bottle_bore_inversion": "liquid", "_band": "liquid", "_rule_liquid_bore": "liquid",
        "bottle_lip_fracture": "lipchip", "_sector_bins_mask": "lipchip", "_rule_lip_fracture_fallback": "lipchip",
        "_hole_bh_map": "hairline", "_trace_hole_hairline": "hairline", "hole_crack_ext_bbox": "hairline",
        "_rule_hole_hairline_rescue": "hairline", "_pick_ext": "hairline", "_rule_scratch_pair": "pair",
        "_rule_scratch_pair.area": "pair", "_rule_scratch_pair.contain": "pair", "get_line": "pair",
        "bottle_wide_crescent": "wide", "_rule_wide_lip_crescent": "wide", "bottle_bore_grad": "bore"}
for f, e in EXPL.items():
    D["funcs"][f].update(e)
    D["funcs"][f]["lines"] = {str(k): v for k, v in e["lines"].items()}
    D["funcs"][f]["callers"] = sorted(callers.get(f, []))
    pref = PREF.get(f)
    D["funcs"][f]["pref"] = pref if pref in D["calls"][f] else next(iter(D["calls"][f]))
D["groups"] = [{"id": g, "name": n, "note": t} for g, n, t in GROUPS]
D["sampleNames"] = {"bent": "น็อตขางอ", "color": "น็อตสีเปื้อน", "flip": "น็อตคว่ำ", "crack": "เฮเซลนัทแตก",
                     "print": "เฮเซลนัทมีตัวพิมพ์", "good": "เฮเซลนัทปกติ", "small": "ขวดปากบิ่นเล็ก",
                     "hole": "เฮเซลนัทรูเจาะ", "scratch": "น็อตรอยขีดสองเส้น",
                     "line": "น็อตรอยขีดแนวเดียวกัน (v2)", "polar": "ขวดบิ่นในพิกัดเชิงขั้ว (v3)",
                     "fissure": "เฮเซลนัทปกติ เงาโค้งไม่ใช่รอยแตก (v3)",
                     "ink": "น็อตคราบหมึกเข้ม (v4)", "stain": "น็อตคราบสีที่ OWLv2 ให้คะแนนต่ำ (v5)",
                     "amber": "ขวดบิ่น วงแก้วสีส้มยังครบ (v5)", "shatter": "คอขวดแตกใหญ่ ตัดเศษปลายรอยแตก (v5)",
                     "shoulder": "ขวดมีเส้นพาดไหล่ขวด ปนเปื้อนไม่ใช่บิ่น (v6)",
                     "notch": "น็อตขางอในร่องขา (VIII)", "liquid": "ขวดมีของเหลว (VIII)",
                     "lipchip": "ขวดบิ่นบนขอบปากมืด (VIII v2)", "holelo": "รูเจาะเกณฑ์ต่ำเมื่อมีจุดมืด (VIII v2)",
                     "hairline": "รูเจาะกับรอยร้าวเส้นผม (VIII v2)", "pair": "รอยขีดคู่ในกรอบแม่ (VIII v2)",
                     "wide": "ขวดบิ่นเสี้ยวกว้าง (VIII v3)", "crackgate": "รอยแตกเห็นเนื้อในชัด (VIII v3)",
                     "bore": "เงาก้นขวดไม่ใช่สิ่งปนเปื้อน (VIII v3)"}
for k, smp in D["samples"].items():                  # same file names in both sets: say when a picture is the rotated copy
    if smp.get("set") == "siitec_round1_rot":
        D["sampleNames"][k] += " · ภาพหมุน/กลับด้าน"
    if smp.get("fp16"):                               # candidates as Colab's GPU (float16) gives them
        D["sampleNames"][k] += " · float16"
os.makedirs(C["page"], exist_ok=True)
json.dump(D, open(C["page"] / "trace.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
print("ok", os.path.getsize(C["page"] / "trace.json"), "bytes;", len(D["funcs"]), "functions")

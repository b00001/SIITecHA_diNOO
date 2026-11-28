from exp_v2 import *
Y = {
 "crack<print": {"hazelnut_crack": ["hazelnut_print"]},
 "crack<print,hole,cut": {"hazelnut_crack": ["hazelnut_print", "hazelnut_hole", "hazelnut_cut"]},
 "scratch<bent,color": {"metal_nut_scratch": ["metal_nut_bent", "metal_nut_color"]},
 "contam<broken": {"bottle_contamination": ["bottle_broken_small", "bottle_broken_large"]},
}
ev("base", src)
for k, v in Y.items():
    ev(k, src.replace("YIELD_TO = {}", "YIELD_TO = " + repr(v)))
for lo in [0.015, 0.02, 0.03]:
    ev(f"scratch min size {lo}", src.replace('    "bottle_broken_large": (0.05, 0.9),', f'    "bottle_broken_large": (0.05, 0.9),\n    "metal_nut_scratch": ({lo}, 0.5),'))
for k in [1, 3]:
    ev(f"scratch TOP_K {k}", src.replace('TOP_K = {"metal_nut_scratch": 2}', f'TOP_K = {{"metal_nut_scratch": {k}}}'))

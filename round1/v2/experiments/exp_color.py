from exp_v2 import *
for mode, extra in [("owl", {}), ("boost", {}), ("boost", {"COLOR_BOOST = 0.5": "COLOR_BOOST = 0.3"}),
                    ("boost", {"COLOR_BOX_FRAC = 0.01": "COLOR_BOX_FRAC = 0.03"}),
                    ("cv_add", {}), ("cv_add", {"COLOR_MIN_PIX = 0.0005": "COLOR_MIN_PIX = 0.001"}),
                    ("cv_add", {"COLOR_MIN_PIX = 0.0005": "COLOR_MIN_PIX = 0.0002"})]:
    s_ = src.replace('COLOR_MODE = "owl"', f'COLOR_MODE = "{mode}"')
    for a, b in extra.items(): s_ = s_.replace(a, b)
    ev(f"{mode} {extra}"[:34], s_)

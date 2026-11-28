import sys, pickle
sys.path.insert(0, "/home/user/work")
import boxan2
from boxan2 import rows_for
from twotier import search
import h2
boxan2.CDS = h2.cands(h2.parse(open("/home/user/siteckm/round1/v4/prompts.txt").read()))
for name, pkl in (("intensity-sym", "nut_anom.pkl"), ("line", "line_anom.pkl")):
    A = pickle.load(open("/home/user/work/" + pkl, "rb"))
    rows = rows_for("metal_nut_scratch", A, "metal_nut", radius=(0.12, 0.5), size_rng=(0.02, 0.5), mask_r=0.5)
    print(name, "top3:", search(rows, 3), flush=True)

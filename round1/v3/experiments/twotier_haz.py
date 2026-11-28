import sys, pickle
sys.path.insert(0, "/home/user/work")
from boxan2 import rows_for
from twotier import search
A = pickle.load(open("/home/user/work/haz_anom.pkl", "rb"))
for c in ["hazelnut_crack", "hazelnut_cut", "hazelnut_hole"]:
    rows = rows_for(c, A, "hazelnut", size_rng=(0.0005, 0.5), mask_r=0.5); print(c, search(rows, 1), flush=True)

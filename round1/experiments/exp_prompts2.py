from harness import *
P = "/home/user/siteckm/round1/"
base = parse(open(P + "prompts.txt").read())
ns = load_script(open(P + "script.py").read())
memo = {}; om = ns["object_mask"]; ns["object_mask"] = lambda im: memo.setdefault(id(im), om(im))
import numpy as np
grid = sorted(set(np.round(np.geomspace(0.004, 0.6, 40), 3)))
def best_f1(prompts, c):
    cd = candidates(prompts); out = []
    t0 = ns["THRESHOLD"][c]
    for t in grid:
        ns["THRESHOLD"][c] = t
        s, per = score(run_filter(cd, ns["my_filter"])); out.append((round(per[c]["f1"],3), t, per[c]["tp"], per[c]["fp"], per[c]["fn"]))
    ns["THRESHOLD"][c] = t0
    return max(out)
if __name__ == "__main__":
  TRY = {
 "bottle_contamination": ["a stain inside a glass bottle", "a dark object", "a foreign object", "a piece of plastic", "a brown liquid stain",
     "a white thread", "something inside the bottle", "a smudge on glass", "a dark blob", "dust"],
 "metal_nut_scratch": ["a dark scratch", "a scratch", "scratch marks on metal", "a dark scuff", "a black line", "a worn spot",
     "a dark mark on a metal tab", "abrasion", "a scratched tab", "a dull patch"],
 "hazelnut_crack": ["a broken nut shell", "a cracked shell", "a hazelnut kernel", "an open shell", "a crack in a shell",
     "broken shell fragments", "a nut with broken shell", "exposed nut kernel", "a hole in a shell", "a damaged nut"],
}
  for c, ps in TRY.items():
    print(c, flush=True)
    for p in ps:
        pr = dict(base); pr[c] = [p]
        print("   ", best_f1(pr, c), p, flush=True)

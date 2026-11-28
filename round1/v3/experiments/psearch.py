import sys, numpy as np
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
RAD = {"metal_nut_scratch": (0.12, 0.5), "metal_nut_bent": (0.18, 0.5), "metal_nut_color": (0.12, 0.5), "bottle_broken_small": (0.12, 0.45)}
SZ = {"metal_nut_scratch": (0.02, 0.5), "bottle_broken_large": (0.05, 0.9)}
def proxy(c, prompts_list, topk=1):
    cds = h2.cands({c: prompts_list})
    pts = []; ngt = 0
    for S, cd in zip(h2.SETS, cds):
        for r, ds in zip(S["recs"], cd):
            if not c.startswith(r["category"]): continue
            W = r["width"]; gts = [b for b in r["boxes"] if b["label"] == c]; ngt += len(gts)
            mine = []
            for d in ds:
                x1, y1, x2, y2 = d["box"]; rr = np.hypot((x1+x2)/2/W-.5, (y1+y2)/2/W-.5); sz = (x2-x1)*(y2-y1)/W/W
                lo, hi = RAD.get(c, (0, 1)); a, b = SZ.get(c, (0.0005, 0.5))
                if lo <= rr <= hi and a <= sz <= b: mine.append(d)
            sel = sorted(mine, key=lambda d: -d["score"])[:topk]
            fh, _ = so.match(sel, gts); pts += [(d["score"], h) for d, h in zip(sel, fh)]
    pts.sort(key=lambda x: -x[0]); tp = fp = 0; best = (0, 1, 0, 0, ngt)
    for s, h in pts:
        tp += h; fp += not h; f = 2*tp/(2*tp+fp+ngt-tp)
        if f > best[0]: best = (round(f, 3), round(s, 4), tp, fp, ngt-tp)
    return best
C = {
 "hazelnut_hole": ["a drilled hole", "a hole", "a dark round hole", "a small hole", "a round hole", "a black hole", "a pit", "a puncture hole",
   "a worm hole", "a bore hole", "a dark spot", "a tiny hole in a shell"],
 "metal_nut_bent": ["a dark bent tab", "a bent tab", "a damaged tab", "a bent prong of a metal nut", "a deformed tab", "a bent corner",
   "a crooked tab", "a twisted tab", "a dark shadow on a tab", "a bent metal piece", "a broken tab", "a shiny bent edge"],
 "metal_nut_color": ["a stain", "a dark stain", "a black paint spot", "paint", "a colored spot", "a blue mark", "an ink stain",
   "a discolored area", "a smudge", "a purple stain", "a dark spot", "a dirty mark"],
 "hazelnut_crack": ["a broken nut shell", "a cracked shell", "a crack", "a broken hazelnut", "a split shell", "a shell fragment",
   "a hole in a shell", "an open shell", "a broken edge", "the inside of a nut", "a peeled shell", "a jagged crack",
   "a fractured surface", "a chipped shell", "broken pieces", "a missing piece of shell", "a nut kernel", "a rough broken area"],
 "metal_nut_scratch": ["scratch marks on metal", "a dark scratch", "a scratch", "scratches", "a scraped mark on a metal surface",
   "a thin scratch line on metal", "a long scratch", "a black streak", "a dark streak", "a groove", "a gouge", "a scuffed area",
   "parallel scratch lines", "a damaged surface", "a rough patch", "a dent", "a scratched surface", "wear marks"],
 "bottle_contamination": ["a foreign object", "a dark object", "a white thread", "a piece of debris", "a stick", "a hair", "a leaf",
   "dirt", "a blob", "an object", "a smear", "a fragment", "something", "a stain"],
 "bottle_broken_small": ["a chipped glass edge", "a small piece of broken glass", "a glass shard", "a chip", "a small chip",
   "a crack in glass", "broken glass", "a bright glass fragment", "a sharp edge", "a notch"],
}
for c in sys.argv[1].split(","):
    res = sorted(((proxy(c, [p]), p) for p in C[c]), reverse=True)
    print(c); [print("   ", r, p) for r, p in res[:8]]
    top = [p for _, p in res[:4]]
    for i in range(len(top)):
        for j in range(i+1, len(top)):
            print("   pair", proxy(c, [top[i], top[j]]), [top[i], top[j]])

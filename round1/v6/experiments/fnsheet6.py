import sys, cv2, numpy as np
sys.path.insert(0, "/home/user/work")
import h2, siitec_owl as so
P = "/home/user/siteckm/round1/v6/"
cds = h2.cands(h2.parse(open(P + "prompts.txt").read())); ns = h2.load_script(open(P + "script.py").read()); fd = h2.run(ns, cds)
for c in sys.argv[1].split(","):
    tiles = []
    for S, cd, found in list(zip(h2.SETS, cds, fd))[:1]:
        for r, im, ds, f in zip(S["recs"], S["imgs"], cd, found):
            gts = [g for g in r["boxes"] if g["label"] == c]
            if not gts: continue
            if all(any(d["label"] == c and so._iou(d["box"], g["box"]) >= .3 for d in f) for g in gts): continue
            v = cv2.cvtColor(im, cv2.COLOR_RGB2BGR).copy(); t = max(2, r["width"] // 200)
            for g in gts: cv2.rectangle(v, tuple(map(int, g["box"][:2])), tuple(map(int, g["box"][2:])), (0, 255, 0), t * 2)
            mine = sorted([d for d in ds if d["label"] == c], key=lambda d: -d["score"])[:3]
            for j, d in enumerate(mine):
                col = [(0, 0, 255), (0, 165, 255), (255, 0, 255)][j]
                cv2.rectangle(v, tuple(map(int, d["box"][:2])), tuple(map(int, d["box"][2:])), col, t)
                cv2.putText(v, f"{d['score']:.3f} iou{max(so._iou(d['box'], g['box']) for g in gts):.2f}", (int(d["box"][0]), max(30, int(d["box"][1]) - 5)), 0, t / 2.5, col, t)
            others = sorted([d for d in f if d["label"] != c], key=lambda d: -d["score"])[:1]
            for d in others:
                cv2.putText(v, "kept:" + d["label"].split("_", 1)[1][:12], (10, r["height"] - 20), 0, t / 2, (255, 255, 0), t)
            tiles.append(cv2.resize(v, (300, 300)))
    while len(tiles) % 4: tiles.append(np.zeros((300, 300, 3), np.uint8))
    cv2.imwrite(f"/home/user/work/fn6_{c}.jpg", np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, min(len(tiles), 16), 4)]))
    print(c, len(tiles))

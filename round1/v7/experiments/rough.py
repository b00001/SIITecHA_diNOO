import sys, json, numpy as np, cv2
sys.path.insert(0, "/home/user/work")
def shell_mask(image, diff=25):
    b = cv2.GaussianBlur(image, (9, 9), 0).astype(np.int16)
    border = np.concatenate([b[:8].reshape(-1, 3), b[-8:].reshape(-1, 3), b[:, :8].reshape(-1, 3), b[:, -8:].reshape(-1, 3)])
    m = (np.abs(b - np.median(border, 0)).max(-1) > diff).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    f = np.zeros_like(m); cv2.drawContours(f, [max(cs, key=cv2.contourArea)], -1, 255, -1); return f
def rough_map(image, size=384, win=21):
    s = size / max(image.shape[:2])
    im = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 2)
    energy = np.sqrt(cv2.blur(hp * hp, (win, win)))
    shell = cv2.erode(shell_mask(im), np.ones((7, 7), np.uint8)) > 0
    return energy, shell, im
if __name__ == "__main__":
    d = json.load(open("siitec_round1_train/labels.json"))
    recs = [r for r in d["images"] if r["category"] == "hazelnut"]
    pick = [r for r in recs if not r["boxes"]][:3] + [r for r in recs if r["boxes"] and r["boxes"][0]["label"] == c][:0] if False else None
    pick = []
    for c in ("good", "hazelnut_crack", "hazelnut_cut", "hazelnut_hole", "hazelnut_print"):
        pick += [r for r in recs if (r["boxes"][0]["label"] if r["boxes"] else "good") == c][:3]
    tiles = []; stats = {}
    for r in recs:
        im = cv2.cvtColor(cv2.imread("siitec_round1_train/images/" + r["file"]), cv2.COLOR_BGR2RGB)
        e, sh, small = rough_map(im)
        stats.setdefault(r["boxes"][0]["label"] if r["boxes"] else "good", []).append(np.percentile(e[sh], [50, 90, 99]))
    for k, v in stats.items(): print(k, np.round(np.mean(v, 0), 1))
    for r in pick:
        im = cv2.cvtColor(cv2.imread("siitec_round1_train/images/" + r["file"]), cv2.COLOR_BGR2RGB)
        e, sh, small = rough_map(im)
        thr = float(sys.argv[1]) if len(sys.argv) > 1 else 5.5
        m = (e > thr) & sh
        vis = small.copy(); vis[m] = (0.5 * vis[m] + 0.5 * np.array([0, 255, 255])).astype(np.uint8)
        k = 384 / r["width"]
        for b in r["boxes"]:
            x1, y1, x2, y2 = [int(v * k) for v in b["box"]]; cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis, (r["boxes"][0]["label"][9:] if r["boxes"] else "good"), (8, 24), 0, 0.7, (255, 255, 0), 2)
        tiles.append(cv2.resize(vis, (256, 256)))
    rows = [np.hstack(tiles[i:i + 5]) for i in range(0, 15, 5)]
    cv2.imwrite("/tmp/claude-0/rough_vis.jpg", cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))

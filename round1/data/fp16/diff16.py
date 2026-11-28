"""DINO-VI on the training set: errors that appear only in float16 (Colab GPU) or only in float32, with the scores involved."""
import sys, json, torch, numpy as np, cv2
sys.path.insert(0, "/home/user/siitec-hackathon-2026/round1")
import siitec_owl as so, siitec_ui as ui
torch.set_num_threads(4)
W = "/home/user/work/siitec_round1_train/"
recs = json.load(open(W + "labels.json"))["images"]; CL = json.load(open(W + "labels.json"))["classes"]
imgs = [so.read_rgb(W + "images/" + r["file"]) for r in recs]
P = sys.argv[1].rstrip("/") + "/"
src = open(P + "script.py").read(); prompts = ui.parse_prompts(open(P + "prompts.txt").read(), CL)[0]
res = {}
for name, dt, cache in (("fp32", torch.float32, "cache.pt"), ("fp16", torch.float16, "cache16.pt")):
    F = so.Finder(device="cpu"); F.dtype = dt; F.model = F.model.to(dt)
    cd = F.find(torch.load("/home/user/work/" + cache), recs, prompts)
    ns = {"np": np, "cv2": cv2}; exec(compile(src, "<s>", "exec"), ns)
    found = [so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), r["file"]) for im, r, ds in zip(imgs, recs, cd)]
    errs = set()
    for r, f, ds in zip(recs, found, cd):
        for c in CL:
            fc = [d for d in f if d["label"] == c]; gc = [g for g in r["boxes"] if g["label"] == c]
            fh, ah = so.match(fc, gc)
            for d, h in zip(fc, fh):
                if not h: errs.add((r["file"], c, "FP"))
            for g, h in zip(gc, ah):
                if not h:
                    best = max([d["score"] for d in ds if d["label"] == c and so._iou(d["box"], g["box"]) >= 0.3], default=None)
                    errs.add((r["file"], c, "FN"))
    res[name] = (errs, {r["file"]: (f, ds) for r, f, ds in zip(recs, found, cd)}, ns)
    print(name, so.evaluate(recs, found, CL)[0], len(errs), flush=True)
e32, e16 = res["fp32"][0], res["fp16"][0]
for tag, s in (("only fp16", e16 - e32), ("only fp32", e32 - e16)):
    for f, c, k in sorted(s):
        info = []
        for name in ("fp32", "fp16"):
            out, ds = res[name][1][f]
            r = next(r for r in recs if r["file"] == f)
            gt = [g for g in r["boxes"] if g["label"] == c]
            cands = sorted([d for d in ds if d["label"] == c], key=lambda d: -d["score"])[:3]
            info.append(name + ":" + ",".join(f"{d['score']:.3f}{'*' if any(so._iou(d['box'], g['box']) >= 0.3 for g in gt) else ''}" for d in cands)
                        + " kept=" + ",".join(f"{d['score']:.3f}" for d in out if d["label"] == c))
        print(f"{tag:9s} {f} {c:22s} {k} | " + " | ".join(info))

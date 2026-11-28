"""How much do OWLv2 scores move between float32 and float16? Match each candidate box across the two runs (same picture,
same class, IoU > 0.9) and report the relative score change for candidates scored >= 0.5 x the class threshold."""
import sys, json, torch, numpy as np
sys.path.insert(0, "/home/user/siitec-hackathon-2026/round1"); sys.path.insert(0, "/home/user/work")
import siitec_owl as so, siitec_ui as ui
W = "/home/user/work/siitec_round1_train/"
recs = json.load(open(W + "labels.json"))["images"]; CL = json.load(open(W + "labels.json"))["classes"]
P = sys.argv[1].rstrip("/") + "/"
prompts = ui.parse_prompts(open(P + "prompts.txt").read(), CL)[0]
ns = {"np": np, "cv2": __import__("cv2")}; exec(compile(open(P + "script.py").read(), "<s>", "exec"), ns)
cds = {}
for name, dt, cache in (("fp32", torch.float32, "cache.pt"), ("fp16", torch.float16, "cache16.pt")):
    F = so.Finder(device="cpu"); F.dtype = dt; F.model = F.model.to(dt)
    cds[name] = F.find(torch.load("/home/user/work/" + cache), recs, prompts)
rel = {}
for a, b in zip(cds["fp32"], cds["fp16"]):
    for d in a:
        t = ns["THRESHOLD"].get(d["label"])
        if not t or d["score"] < 0.5 * t: continue
        m = [e for e in b if e["label"] == d["label"] and so._iou(e["box"], d["box"]) > 0.9]
        if m: rel.setdefault(d["label"], []).append(m[0]["score"] / d["score"] - 1)
allv = np.concatenate([np.array(v) for v in rel.values()])
print(f"all classes: n={len(allv)}  std={allv.std():.3f}  |p90|={np.percentile(np.abs(allv), 90):.3f}  |max|={np.abs(allv).max():.3f}")
for c, v in rel.items():
    v = np.array(v); print(f"  {c:22s} n={len(v):4d} std={v.std():.3f} |p90|={np.percentile(np.abs(v), 90):.3f}")

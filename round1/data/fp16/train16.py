"""Training score as Colab's GPU sees it: OWLv2 in float16 (cache16.pt), every version listed."""
import sys, json, torch, numpy as np, cv2
sys.path.insert(0, "/home/user/siitec-hackathon-2026/round1")
import siitec_owl as so, siitec_ui as ui
torch.set_num_threads(4)
F = so.Finder(device="cpu"); F.dtype = torch.float16; F.model = F.model.to(torch.float16)
W = "/home/user/work/siitec_round1_train/"
recs = json.load(open(W + "labels.json"))["images"]; CL = json.load(open(W + "labels.json"))["classes"]
imgs = [so.read_rgb(W + "images/" + r["file"]) for r in recs]
cache = torch.load("/home/user/work/cache16.pt")
R = "/home/user/siteckm/round1/"
for v in sys.argv[1:]:
    src = open(R + v + "/script.py").read(); cd = F.find(cache, recs, ui.parse_prompts(open(R + v + "/prompts.txt").read(), CL)[0])
    ns = {"np": np, "cv2": cv2}; exec(compile(src, "<s>", "exec"), ns)
    found = [so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), r["file"]) for im, r, ds in zip(imgs, recs, cd)]
    s, per, _ = so.evaluate(recs, found, CL)
    print(f"{v:10s} fp16 train = {s:.4f}   " + " ".join(f"{c.split('_',1)[1][:6]}={per[c]['f1']:.2f}" for c in CL), flush=True)

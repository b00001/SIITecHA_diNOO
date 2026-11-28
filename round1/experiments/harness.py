import sys, torch, numpy as np, cv2
sys.path.insert(0, "/home/user/siitec-hackathon-2026/round1")
import siitec_owl as so, siitec_ui as ui
torch.set_num_threads(4)
FOLDER, RECS, CLASSES = so.load_set("train", "/home/user/work")
CACHE = torch.load("/home/user/work/cache.pt")
F = so.Finder()
IMGS = [so.read_rgb(FOLDER / r["file"]) for r in RECS]

def candidates(prompts):
    return F.find(CACHE, RECS, prompts)

def run_filter(cands, fn):
    return [so.check_detections(fn(img, [dict(d, box=list(d["box"])) for d in ds]), r["file"])
            for img, r, ds in zip(IMGS, RECS, cands)]

def score(found):
    s, per, _ = so.evaluate(RECS, found, CLASSES)
    return s, per

def load_script(src):
    ns = {"np": np, "cv2": cv2}
    exec(compile(src, "<script>", "exec"), ns)
    return ns

def report(per):
    for c in CLASSES:
        v = per[c]; print(f"  {c:22s} F1={v['f1']:.3f} tp={v['tp']:3d} fp={v['fp']:4d} fn={v['fn']:3d}")

def parse(text):
    return ui.parse_prompts(text, CLASSES)[0]

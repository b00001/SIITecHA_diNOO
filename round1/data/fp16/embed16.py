"""Embed a picture set the way Colab does on a GPU: OWLv2 in float16 (here on CPU), saved as <name>.pt."""
import sys, json, torch
sys.path.insert(0, "/home/user/siitec-hackathon-2026/round1")
import siitec_owl as so
torch.set_num_threads(4)
F = so.Finder(device="cpu"); F.dtype = torch.float16; F.model = F.model.to(torch.float16)
folder, out = sys.argv[1], sys.argv[2]
recs = json.load(open(f"/home/user/work/{folder}/labels.json"))["images"]
c = F.embed_pictures(f"/home/user/work/{folder}/images", recs, batch=4, progress=lambda a, b: print(a, b, flush=True) if a % 40 == 0 else None)
torch.save(c, out); print("saved", out, flush=True)

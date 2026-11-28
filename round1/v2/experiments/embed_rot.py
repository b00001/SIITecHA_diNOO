import sys, time, torch
sys.path.insert(0, "/home/user/siitec-hackathon-2026/round1")
import siitec_owl as so, json
from pathlib import Path
torch.set_num_threads(4)
top = Path("/home/user/work/siitec_round1_rot")
recs = json.load(open(top / "labels.json"))["images"]
f = so.Finder(); t = time.time()
cache = f.embed_pictures(top / "images", recs, batch=4, progress=lambda i, n: print(i, n, round(time.time()-t), flush=True))
torch.save(cache, "/home/user/work/cache_rot.pt"); print("done", time.time()-t)
